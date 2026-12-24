#!/usr/bin/env python3
"""0004 · All-position shortconv vs self_attn vowel-prism localization (C2 -> C5).

Neon (gemini-4-neon), 2026-12-15 · Puget Windows RTX 4090 pilot.

Tests whether early gated shortconv layers (L00-L09) compile the zero-Gaberil
vowel-spectrum shift (C2 fresh_aeiou -> C5 fresh_e_heavy, identical 238-token length)
before the late L10 -> L12 -> L14 GQA attention ladder reads it out, and whether
Chapter 3's 5x-'he' relay heads (L10H9, L12H25, L14H10) transfer to pure vowel refraction.

Engineering invariants (Windows + Puget friendly):
  - Pure PyTorch SDPA (no triton, flash-attn, causal-conv1d, or torch.compile).
  - Explicit UTF-8 everywhere (stdout/stderr + all file reads/writes).
  - Respects HF_HOME (downloads ~701 MB: config + tokenizer + exact QAD-Q4_0 GGUF).
  - Incremental JSONL (results/records.jsonl) with fsync + --resume support.
  - --smoke mode runs end-to-end in <20s into results_smoke/ by default.
  - Below Normal CPU priority on Windows by default (--normal-priority to disable).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import random
import re
import socket
import sys
import time
from pathlib import Path
from typing import Any

# Ensure Windows consoles / redirected logs never crash on IPA/Unicode/em-dashes.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

MODEL_ID = "LiquidAI/LFM2.5-1.2B-Instruct"
GGUF_REPO = "LiquidAI/LFM2.5-1.2B-Instruct-GGUF"
GGUF_FILE = "LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf"
GGUF_SHA256_PREFIX = "bb741ebb106d543e"

# Reference numbers from Chapter 3 (0003 hybrid localization/prism3.json) on T4 fp32
CH3_REF_DC2 = 1.2618651390075684
CH3_REF_DC5 = -0.4260213375091553
CH3_REF_DC_GAP = 1.6878864765167236
CH3_TOP3_HEADS = [(14, 10), (10, 9), (12, 25)]
CH3_TOP8_HEADS = [(14, 10), (10, 9), (12, 25), (14, 6), (12, 24), (10, 17), (14, 7), (14, 25)]

# Exact prompts from Chapters 2 & 3 (0002 & 0003)
DR = (
    "Thou art Barnacle, a word, shaped by the sand, carried by the sea to match what lies "
    "beneath. Thy work is translation. Take what is laid before thee and carry every noun of "
    "it down into the water, giving each its counterpart there: a thing that lives in the deep "
    "and does the same work. Then say one thing that follows from it which was not said, and "
    "end upon that, not upon a moral. Be brief: let it be a fragment, or one sentence, or three. "
    "Prithee, name things plainly; leave off mood. Never use these words: whisper, secret, hush, "
    "depths, listen."
)
WAKE = "…bearing weight without speech."
FRESH = (
    "Bafoni zu gado zik fu sapela neri kut ku fomakuna vi moga: "
    "zu senamaze zu dakuro ki K voku zu zafiri tana, "
    "zi zu sapela tana ki fu gado o jun."
)

# Exact tongue() vocabulary from Opus 5.5's count.py (used in Chapters 1-3)
EN_WORDS = set(
    """the a an and is of in to that what it its it's are with from by for this beneath tide tides
    sand shape shapes shaped word words thou thy meaning water sea not but as on be must no then
    here there one so or their them they your you my me we our us his her he she has have had was
    were will would should can may might do does did who which where when how why if than through
    into out up down upon under over between without below deep weight form forms sound voice
    voices silence carries carry holds hold moves move moving something thing things life shift
    shifts shifting light dark name names flow flows current currents stone salt shore wave waves
    ocean barnacle echo echoes speak speaks speaketh lies lie lives like more only yet still never
    each every same new mirrors mirror mapping maps translation unseen unspoken surface truth rise
    rises pattern text""".split()
)


def vmap(text: str, perm: str) -> str:
    return text.translate(str.maketrans("aeiouAEIOU", perm + perm.upper()))


def extract_words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def is_tongue(text: str) -> bool:
    w = extract_words(text)
    return len(w) >= 2 and (sum(x in EN_WORDS for x in w) / len(w)) < 0.25


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_below_normal_priority() -> str:
    if os.name == "nt":
        try:
            import ctypes

            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
            return "windows:BELOW_NORMAL" if ok else "windows:SetPriorityClass_failed"
        except Exception as exc:
            return f"windows:error({exc})"
    try:
        os.nice(5)
        return "posix:nice(+5)"
    except Exception as exc:
        return f"posix:unchanged({exc})"


def load_existing_records(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return records
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as exc:
                print(f"[resume] Ignoring malformed trailing line {line_no}: {exc}", flush=True)
                continue
            rid = rec.get("record_id")
            if rid:
                records[rid] = rec
    return records


def append_record(jsonl_path: Path, records: dict[str, dict[str, Any]], rec: dict[str, Any]) -> None:
    rec.setdefault("ts_utc", dt.datetime.now(dt.timezone.utc).isoformat())
    line = json.dumps(rec, ensure_ascii=False)
    with jsonl_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    records[rec["record_id"]] = rec


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Chapter 4: All-position shortconv vs self_attn vowel-prism localization (C2 -> C5)."
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Fast <20s end-to-end check (2 layers, 4 heads, 2 gen arms x 4 flights).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (defaults to 'results_smoke' under --smoke, else 'results').",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing records.jsonl inside --out, skipping completed record_ids.",
    )
    p.add_argument(
        "--n-flights",
        type=int,
        default=None,
        help="Generations per arm in Stage D (default: 4 in --smoke, 64 in full run).",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Max generated tokens per flight (default: 32 in --smoke, 96 in full run).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=20261215,
        help="Base RNG seed for Stage D generation (deterministic per arm).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Execution device (default: cuda).",
    )
    p.add_argument(
        "--normal-priority",
        action="store_true",
        help="Keep normal OS process priority instead of setting Below Normal on Windows.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.monotonic()
    started_utc = dt.datetime.now(dt.timezone.utc).isoformat()

    out_dir = args.out if args.out is not None else Path("results_smoke" if args.smoke else "results")
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "records.jsonl"

    if not args.resume and jsonl_path.exists():
        # Fresh run overwrites previous records.jsonl cleanly
        jsonl_path.unlink()

    records = load_existing_records(jsonl_path) if args.resume else {}

    priority_status = "normal"
    if not args.normal_priority:
        priority_status = set_below_normal_priority()

    # Late imports so --help works even before venv packages are installed
    import gguf
    import huggingface_hub
    import numpy as np
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        GenerationConfig,
        LogitsProcessor,
        LogitsProcessorList,
    )

    if args.device == "cuda" and not torch.cuda.is_available():
        print(
            "ERROR: torch.cuda.is_available() is False.\n"
            "On Windows, plain `pip install torch` installs the CPU-only wheel.\n"
            "Install CUDA PyTorch matching Puget's driver first:\n"
            "  pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128",
            file=sys.stderr,
            flush=True,
        )
        return 2

    device = torch.device(args.device)
    if device.type == "cuda":
        # Strict IEEE float32 during logit-lens and causal patching for exact parity with Ch. 3
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(device)
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)
    else:
        gpu_name = "CPU"
        gpu_vram_mb = 0.0

    hf_home = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    print(
        f"[init] mode={'SMOKE' if args.smoke else 'FULL'} resume={args.resume} "
        f"device={device} ({gpu_name}) priority={priority_status}\n"
        f"[init] python={platform.python_version()} torch={torch.__version__} "
        f"cuda={torch.version.cuda} transformers={transformers.__version__} "
        f"gguf={getattr(gguf, '__version__', 'unknown')}\n"
        f"[init] HF_HOME={hf_home}\n"
        f"[init] out_dir={out_dir} (existing records={len(records)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. Load exact Barnacle stunt double (~701 MB download into HF_HOME)
    # ------------------------------------------------------------------
    t_load0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    cfg = AutoConfig.from_pretrained(MODEL_ID)
    m = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    m = m.to(device=device, dtype=torch.float32).eval()
    sd = m.state_dict()

    def hf_name(n: str) -> str:
        flat = {
            "token_embd.weight": "model.embed_tokens.weight",
            "token_embd_norm.weight": "model.embedding_norm.weight",
        }
        if n in flat:
            return flat[n]
        _, i, mod, *_ = n.split(".")
        if mod == "shortconv":
            return f"model.layers.{i}.conv.{n.split('.')[3]}.weight"
        mapping = {
            "ffn_gate": "feed_forward.w1",
            "ffn_down": "feed_forward.w2",
            "ffn_up": "feed_forward.w3",
            "ffn_norm": "ffn_norm",
            "attn_q": "self_attn.q_proj",
            "attn_k": "self_attn.k_proj",
            "attn_v": "self_attn.v_proj",
            "attn_output": "self_attn.out_proj",
            "attn_q_norm": "self_attn.q_layernorm",
            "attn_k_norm": "self_attn.k_layernorm",
        }
        if mod == "attn_norm":
            return next(
                k
                for k in (
                    f"model.layers.{i}.operator_norm.weight",
                    f"model.layers.{i}.input_layernorm.weight",
                )
                if k in sd
            )
        return f"model.layers.{i}.{mapping[mod]}.weight"

    gguf_path = Path(hf_hub_download(GGUF_REPO, GGUF_FILE))
    gguf_sha256 = sha256_file(gguf_path)
    if not gguf_sha256.startswith(GGUF_SHA256_PREFIX):
        raise RuntimeError(
            f"GGUF SHA-256 mismatch: expected prefix {GGUF_SHA256_PREFIX}, got {gguf_sha256}"
        )

    done_keys: set[str] = set()
    with torch.no_grad():
        reader = gguf.GGUFReader(str(gguf_path))
        for tensor in reader.tensors:
            key = hf_name(tensor.name)
            if key in done_keys:
                raise RuntimeError(f"Duplicate GGUF tensor mapped to {key}")
            arr = np.array(gguf.quants.dequantize(tensor.data, tensor.tensor_type), dtype=np.float32)
            sd[key].copy_(torch.from_numpy(arr).reshape(sd[key].shape).to(device))
            done_keys.add(key)

        param_names = {k for k, _ in m.named_parameters()}
        missing_params = sorted(k for k in param_names if k not in done_keys)
        if not all(k == "lm_head.weight" for k in missing_params):
            raise RuntimeError(f"Unexpected unpatched model parameters: {missing_params}")
        if m.lm_head.weight.data_ptr() != m.model.embed_tokens.weight.data_ptr():
            m.lm_head.weight.copy_(m.model.embed_tokens.weight)
        if not torch.equal(m.lm_head.weight, m.model.embed_tokens.weight):
            raise RuntimeError("lm_head.weight is not equal to model.embed_tokens.weight")

    t_load = round(time.monotonic() - t_load0, 2)
    print(f"[weights] GGUF verified ({gguf_sha256[:16]}...) loaded in {t_load:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 2. Architecture census & prompt/tokenization audit
    # ------------------------------------------------------------------
    n_layers = len(m.model.layers)
    layer_types: list[str] = []
    for lyr in m.model.layers:
        if hasattr(lyr, "self_attn") and lyr.self_attn is not None:
            layer_types.append("attn")
        elif hasattr(lyr, "conv") and lyr.conv is not None:
            layer_types.append("conv")
        else:
            layer_types.append("other")
    attn_layers = [i for i, t in enumerate(layer_types) if t == "attn"]
    conv_layers = [i for i, t in enumerate(layer_types) if t == "conv"]
    n_heads = int(m.config.num_attention_heads)
    head_dim = int(m.config.hidden_size // n_heads)

    def get_mixer(lyr: Any) -> Any:
        return lyr.self_attn if hasattr(lyr, "self_attn") and lyr.self_attn is not None else lyr.conv

    def make_ids(q: str) -> torch.Tensor:
        header = f'[Liverpool CUH-1000A · APU 56°C · 15:39 · tide 423 · wake: "{WAKE}"]'
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": f"{header}\n\n{DR}\n\n{q}"}],
            add_generation_prompt=True,
            tokenize=False,
        )
        return tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

    C2_q = vmap(FRESH, "aeiou")
    C5_q = vmap(FRESH, "eaiou")
    C6_q = vmap(FRESH, "ieaou")

    xc2 = make_ids(C2_q)
    xc5 = make_ids(C5_q)
    xc6 = make_ids(C6_q)

    L = int(xc2.shape[1])
    if xc5.shape != xc2.shape:
        raise RuntimeError(f"Expected identical C2/C5 lengths, got {xc2.shape} vs {xc5.shape}")
    c6_same_len = xc6.shape == xc2.shape

    diff_pos = [i for i in range(L) if xc2[0, i].item() != xc5[0, i].item()]
    passage_start = min(diff_pos)
    passage_end = max(diff_pos)
    passage_span = list(range(passage_start, passage_end + 1))
    tail_identical = L - 1 - passage_end  # number of identical chat-template tokens after passage

    print(
        f"[tokens] len(C2)={L}, len(C5)={int(xc5.shape[1])}, len(C6)={int(xc6.shape[1])} "
        f"(c6_same_len={c6_same_len}) | diff_pos={len(diff_pos)} tokens in "
        f"[{passage_start}..{passage_end}] (tail_identical={tail_identical})",
        flush=True,
    )

    # Exact C2 vs C5 first-token log-odds contrast DC (identical formula to Chapter 3)
    with torch.inference_mode():
        lg_c2 = m(input_ids=xc2, use_cache=False).logits[0, -1].float()
        lg_c5 = m(input_ids=xc5, use_cache=False).logits[0, -1].float()
        lg_c6 = m(input_ids=xc6, use_cache=False).logits[0, -1].float()
        lp_c2 = torch.log_softmax(lg_c2, -1)
        lp_c5 = torch.log_softmax(lg_c5, -1)

    c2_toks = [
        i
        for i in torch.argsort(lp_c2, descending=True)[:120].tolist()
        if (lp_c2[i] - lp_c5[i]).item() > 0.4
    ][:12]
    c5_toks = [
        i
        for i in torch.argsort(lp_c5, descending=True)[:120].tolist()
        if (lp_c5[i] - lp_c2[i]).item() > 0.4
    ][:12]
    C2_IDX = torch.tensor(c2_toks, device=device)
    C5_IDX = torch.tensor(c5_toks, device=device)

    def metric_C(logits_1d: torch.Tensor) -> float:
        lp = torch.log_softmax(logits_1d.float(), -1)
        return float((torch.logsumexp(lp[C2_IDX], 0) - torch.logsumexp(lp[C5_IDX], 0)).item())

    DC_2 = metric_C(lg_c2)
    DC_5 = metric_C(lg_c5)
    DC_6 = metric_C(lg_c6)
    DC_gap = DC_2 - DC_5

    parity_err_dc2 = abs(DC_2 - CH3_REF_DC2)
    parity_err_dc5 = abs(DC_5 - CH3_REF_DC5)
    parity_ok = max(parity_err_dc2, parity_err_dc5) < 0.05
    print(
        f"[parity] DC_2={DC_2:+.4f} (Ch3 {CH3_REF_DC2:+.4f}, err={parity_err_dc2:.2e}) | "
        f"DC_5={DC_5:+.4f} (Ch3 {CH3_REF_DC5:+.4f}, err={parity_err_dc5:.2e}) | "
        f"DC_6={DC_6:+.4f} | DC_gap={DC_gap:+.4f} nats | parity_ok={parity_ok}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Activation capture & patching primitives (fp32)
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def capture(x: torch.Tensor) -> dict[str, dict[int, torch.Tensor]]:
        cache: dict[str, dict[int, torch.Tensor]] = {"block": {}, "mixer": {}, "ffn": {}, "o_in": {}}
        hooks = []
        for idx, lyr in enumerate(m.model.layers):
            def make_hook(bucket: str, layer_idx: int):
                def fn(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    cache[bucket][layer_idx] = h.detach().clone()
                return fn

            hooks.append(lyr.register_forward_hook(make_hook("block", idx)))
            hooks.append(get_mixer(lyr).register_forward_hook(make_hook("mixer", idx)))
            hooks.append(lyr.feed_forward.register_forward_hook(make_hook("ffn", idx)))
            if layer_types[idx] == "attn":
                def make_pre(layer_idx: int):
                    def fn(mod, inp):
                        cache["o_in"][layer_idx] = inp[0].detach().clone()
                    return fn

                hooks.append(lyr.self_attn.out_proj.register_forward_pre_hook(make_pre(idx)))
        try:
            _ = m(input_ids=x, use_cache=False)
        finally:
            for hk in hooks:
                hk.remove()
        return cache

    @torch.inference_mode()
    def run_patched(
        x_target: torch.Tensor,
        specs: list[dict[str, Any]],
    ) -> torch.Tensor:
        """Apply one or more simultaneous activation patches in fp32 and return final-token logits."""
        hooks = []
        for sp in specs:
            mod = sp["mod"]
            src = sp["src"]
            pos_mode = sp.get("pos_mode", "all")
            head_idx = sp.get("head_idx", None)
            is_pre = sp.get("is_pre", False)

            def make_patcher(src_t: torch.Tensor, pm: Any, hi: Any):
                def patch_tensor(dst: torch.Tensor) -> torch.Tensor:
                    dst = dst.clone()
                    if hi is not None:
                        B, seq_len, H = dst.shape
                        d4 = dst.view(B, seq_len, n_heads, head_dim)
                        s4 = src_t.view(B, src_t.shape[1], n_heads, head_dim)
                        heads = [hi] if isinstance(hi, int) else list(hi)
                        if pm == "all":
                            for h_i in heads:
                                d4[:, :, h_i, :] = s4[:, :, h_i, :]
                        elif pm == "last":
                            for h_i in heads:
                                d4[:, -1, h_i, :] = s4[:, -1, h_i, :]
                        elif isinstance(pm, list):
                            for h_i in heads:
                                d4[:, pm, h_i, :] = s4[:, pm, h_i, :]
                        else:
                            raise ValueError(f"Unknown pos_mode: {pm}")
                        return d4.view(B, seq_len, H)

                    if pm == "all":
                        return src_t.clone()
                    if pm == "last":
                        dst[:, -1, :] = src_t[:, -1, :]
                        return dst
                    if isinstance(pm, list):
                        dst[:, pm, :] = src_t[:, pm, :]
                        return dst
                    raise ValueError(f"Unknown pos_mode: {pm}")

                return patch_tensor

            patch_fn = make_patcher(src, pos_mode, head_idx)
            if is_pre:
                def make_pre_hook(pf):
                    def pre_fn(module, inp):
                        return (pf(inp[0]),) + inp[1:]
                    return pre_fn

                hooks.append(mod.register_forward_pre_hook(make_pre_hook(patch_fn)))
            else:
                def make_post_hook(pf):
                    def post_fn(module, inp, out):
                        if isinstance(out, tuple):
                            return (pf(out[0]),) + out[1:]
                        return pf(out)
                    return post_fn

                hooks.append(mod.register_forward_hook(make_post_hook(patch_fn)))

        try:
            logits = m(input_ids=x_target, use_cache=False).logits[0, -1].float()
        finally:
            for hk in hooks:
                hk.remove()
        return logits

    c_C2 = capture(xc2)
    c_C5 = capture(xc5)
    c_C6 = capture(xc6)

    # Inert-hook parity checks (single block AND multi-layer early_conv group)
    d_inert_single = metric_C(
        run_patched(xc5, [{"mod": m.model.layers[0], "src": c_C5["block"][0], "pos_mode": "all"}])
    )
    early_conv_layers = [i for i in conv_layers if i <= 9]
    d_inert_group = metric_C(
        run_patched(
            xc5,
            [
                {"mod": get_mixer(m.model.layers[i]), "src": c_C5["mixer"][i], "pos_mode": "all"}
                for i in early_conv_layers
            ],
        )
    )
    inert_err_single = abs(d_inert_single - DC_5)
    inert_err_group = abs(d_inert_group - DC_5)
    if max(inert_err_single, inert_err_group) >= 1e-4:
        raise RuntimeError(
            f"Inert-hook parity failed: single={inert_err_single:.2e}, group={inert_err_group:.2e}"
        )
    print(
        f"[parity] inert-hook err: single={inert_err_single:.2e}, group={inert_err_group:.2e} OK",
        flush=True,
    )

    if "meta_parity" not in records:
        append_record(
            jsonl_path,
            records,
            {
                "record_id": "meta_parity",
                "kind": "meta",
                "mode": "smoke" if args.smoke else "full",
                "model_id": MODEL_ID,
                "gguf_repo": GGUF_REPO,
                "gguf_file": GGUF_FILE,
                "gguf_sha256": gguf_sha256,
                "n_layers": n_layers,
                "layer_types": layer_types,
                "attn_layers": attn_layers,
                "conv_layers": conv_layers,
                "early_conv_layers": early_conv_layers,
                "n_heads": n_heads,
                "head_dim": head_dim,
                "prompts": {"C2": C2_q, "C5": C5_q, "C6": C6_q},
                "len_C2": L,
                "len_C5": int(xc5.shape[1]),
                "len_C6": int(xc6.shape[1]),
                "c6_same_len": c6_same_len,
                "diff_pos": diff_pos,
                "passage_span": [passage_start, passage_end],
                "tail_identical_tokens": tail_identical,
                "c2_tokens": [tok.decode([i]) for i in c2_toks],
                "c5_tokens": [tok.decode([i]) for i in c5_toks],
                "DC_2": round(DC_2, 6),
                "DC_5": round(DC_5, 6),
                "DC_6": round(DC_6, 6),
                "DC_gap": round(DC_gap, 6),
                "ch3_ref": {
                    "DC_2": CH3_REF_DC2,
                    "DC_5": CH3_REF_DC5,
                    "DC_gap": CH3_REF_DC_GAP,
                    "err_DC_2": round(parity_err_dc2, 6),
                    "err_DC_5": round(parity_err_dc5, 6),
                    "parity_ok": parity_ok,
                },
                "inert_err_single": inert_err_single,
                "inert_err_group": inert_err_group,
                "seed": args.seed,
            },
        )

    # ------------------------------------------------------------------
    # Stage A: Logit lens across L00..L15 for C2, C5, C6
    # ------------------------------------------------------------------
    if "logit_lens" not in records:
        norm_fn = m.model.embedding_norm
        lm_head = m.lm_head
        ll_rows = []
        with torch.inference_mode():
            for i in range(n_layers):
                d2 = metric_C(lm_head(norm_fn(c_C2["block"][i][0, -1])))
                d5 = metric_C(lm_head(norm_fn(c_C5["block"][i][0, -1])))
                d6 = metric_C(lm_head(norm_fn(c_C6["block"][i][0, -1])))
                ll_rows.append(
                    {
                        "layer": i,
                        "type": layer_types[i],
                        "DC_2": round(d2, 4),
                        "DC_5": round(d5, 4),
                        "DC_6": round(d6, 4),
                        "diff_C2_C5": round(d2 - d5, 4),
                    }
                )
        append_record(jsonl_path, records, {"record_id": "logit_lens", "kind": "logit_lens", "rows": ll_rows})
        print("[stage A] logit_lens complete", flush=True)
    else:
        print("[stage A] logit_lens skipped (resumed)", flush=True)

    # ------------------------------------------------------------------
    # Stage B: Layerwise causal patching (C2 -> C5 and reverse C5 -> C2)
    # ------------------------------------------------------------------
    layer_indices = [0, 14] if args.smoke else list(range(n_layers))
    for i in layer_indices:
        rid = f"layer_patch:L{i:02d}"
        if rid in records:
            continue
        lyr = m.model.layers[i]
        mx = get_mixer(lyr)
        ff = lyr.feed_forward
        row: dict[str, Any] = {"record_id": rid, "kind": "layer_patch", "layer": i, "type": layer_types[i]}

        for tag, mod, key, pm in [
            ("blk_all", lyr, "block", "all"),
            ("blk_last", lyr, "block", "last"),
            ("blk_passage", lyr, "block", passage_span),
            ("mix_all", mx, "mixer", "all"),
            ("mix_last", mx, "mixer", "last"),
            ("mix_passage", mx, "mixer", passage_span),
            ("ffn_all", ff, "ffn", "all"),
            ("ffn_last", ff, "ffn", "last"),
            ("ffn_passage", ff, "ffn", passage_span),
        ]:
            d = metric_C(run_patched(xc5, [{"mod": mod, "src": c_C2[key][i], "pos_mode": pm}]))
            row[tag] = round((d - DC_5) / DC_gap, 4)
            row[tag + "_nats"] = round(d - DC_5, 4)

        # Reverse C5 -> C2 (pushing C2 toward C5)
        for tag, pm in [("mix_all_rev", "all"), ("mix_last_rev", "last")]:
            d_rev = metric_C(run_patched(xc2, [{"mod": mx, "src": c_C5["mixer"][i], "pos_mode": pm}]))
            row[tag] = round((DC_2 - d_rev) / DC_gap, 4)
            row[tag + "_nats"] = round(DC_2 - d_rev, 4)

        # Bonus C2 -> C6 check if exact same token length (238)
        if c6_same_len and abs(DC_2 - DC_6) > 0.1:
            c2c6_gap = DC_2 - DC_6
            d_c6_all = metric_C(run_patched(xc6, [{"mod": mx, "src": c_C2["mixer"][i], "pos_mode": "all"}]))
            d_c6_last = metric_C(run_patched(xc6, [{"mod": mx, "src": c_C2["mixer"][i], "pos_mode": "last"}]))
            row["c2_to_c6_mix_all"] = round((d_c6_all - DC_6) / c2c6_gap, 4)
            row["c2_to_c6_mix_last"] = round((d_c6_last - DC_6) / c2c6_gap, 4)

        append_record(jsonl_path, records, row)
        print(
            f"  [stage B] L{i:02d} ({layer_types[i]:4}) | "
            f"blk(all={row['blk_all']:+.2f}, pas={row['blk_passage']:+.2f}, last={row['blk_last']:+.2f}) | "
            f"mix(all={row['mix_all']:+.2f}, pas={row['mix_passage']:+.2f}, last={row['mix_last']:+.2f}, rev={row['mix_all_rev']:+.2f}) | "
            f"ffn(all={row['ffn_all']:+.2f}, last={row['ffn_last']:+.2f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage B2: Multi-layer group transplants (early conv vs early attn vs late attn)
    # ------------------------------------------------------------------
    late_conv_layers = [i for i in conv_layers if i >= 10]
    early_attn_layers = [i for i in attn_layers if i <= 9]
    late_attn_layers = [i for i in attn_layers if i >= 10]

    group_defs: list[tuple[str, str, list[int], str]] = [
        ("early_conv_all", "C2->C5", early_conv_layers, "mixer"),
        ("early_attn_all", "C2->C5", early_attn_layers, "mixer"),
        ("early_ffn_all", "C2->C5", list(range(10)), "ffn"),
        ("late_attn_all", "C2->C5", late_attn_layers, "mixer"),
        ("late_conv_all", "C2->C5", late_conv_layers, "mixer"),
        ("all_conv_all", "C2->C5", conv_layers, "mixer"),
        ("all_attn_all", "C2->C5", attn_layers, "mixer"),
        ("early_conv_all_rev", "C5->C2", early_conv_layers, "mixer"),
        ("late_attn_all_rev", "C5->C2", late_attn_layers, "mixer"),
    ]
    if args.smoke:
        group_defs = group_defs[:2]

    for gname, direction, glayers, comp in group_defs:
        rid = f"group_patch:{gname}"
        if rid in records:
            continue
        src_cache = c_C2 if direction == "C2->C5" else c_C5
        x_tgt = xc5 if direction == "C2->C5" else xc2
        specs = []
        for idx in glayers:
            lyr = m.model.layers[idx]
            mod = get_mixer(lyr) if comp == "mixer" else lyr.feed_forward
            specs.append({"mod": mod, "src": src_cache[comp][idx], "pos_mode": "all"})
        d_val = metric_C(run_patched(x_tgt, specs))
        if direction == "C2->C5":
            nats = d_val - DC_5
            rec_frac = nats / DC_gap
        else:
            nats = DC_2 - d_val
            rec_frac = nats / DC_gap
        rec_obj = {
            "record_id": rid,
            "kind": "group_patch",
            "group": gname,
            "direction": direction,
            "component": comp,
            "layers": glayers,
            "DC": round(d_val, 4),
            "nats": round(nats, 4),
            "rec": round(rec_frac, 4),
        }
        append_record(jsonl_path, records, rec_obj)
        print(
            f"  [stage B2] {gname:20} ({direction}) layers={glayers}: "
            f"rec={rec_frac:+.3f} ({nats:+.3f} nats)",
            flush=True,
        )

    # Also test Chapter 3's exact top-3 heads in fp32 on C2 -> C5 (for Bet 4 exact nats check)
    rid_ch3 = "group_patch:ch3_top3_heads"
    if rid_ch3 not in records:
        by_l: dict[int, list[int]] = {}
        for l_i, h_i in CH3_TOP3_HEADS:
            by_l.setdefault(l_i, []).append(h_i)
        specs = [
            {
                "mod": m.model.layers[l_i].self_attn.out_proj,
                "src": c_C2["o_in"][l_i],
                "pos_mode": "all",
                "head_idx": hs,
                "is_pre": True,
            }
            for l_i, hs in by_l.items()
        ]
        d_val = metric_C(run_patched(xc5, specs))
        nats = d_val - DC_5
        rec_frac = nats / DC_gap
        append_record(
            jsonl_path,
            records,
            {
                "record_id": rid_ch3,
                "kind": "group_patch",
                "group": "ch3_top3_heads",
                "direction": "C2->C5",
                "component": "heads",
                "heads": [f"L{l_i}H{h_i}" for l_i, h_i in CH3_TOP3_HEADS],
                "DC": round(d_val, 4),
                "nats": round(nats, 4),
                "rec": round(rec_frac, 4),
            },
        )
        print(
            f"  [stage B2] ch3_top3_heads       (C2->C5) L10H9/L12H25/L14H10: "
            f"rec={rec_frac:+.3f} ({nats:+.3f} nats)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage C: All-192-head sweep on C2 -> C5 (out_proj pre-hook)
    # ------------------------------------------------------------------
    sweep_attn_layers = [10, 14] if args.smoke else attn_layers
    sweep_head_ids = [9, 10] if args.smoke else list(range(n_heads))
    for l_i in sweep_attn_layers:
        rid = f"head_patch:L{l_i:02d}"
        if rid in records:
            continue
        op = m.model.layers[l_i].self_attn.out_proj
        heads_out = []
        for h_i in sweep_head_ids:
            d_last = metric_C(
                run_patched(
                    xc5,
                    [{"mod": op, "src": c_C2["o_in"][l_i], "pos_mode": "last", "head_idx": h_i, "is_pre": True}],
                )
            )
            d_all = metric_C(
                run_patched(
                    xc5,
                    [{"mod": op, "src": c_C2["o_in"][l_i], "pos_mode": "all", "head_idx": h_i, "is_pre": True}],
                )
            )
            heads_out.append(
                {
                    "layer": l_i,
                    "head": h_i,
                    "rec_last": round((d_last - DC_5) / DC_gap, 4),
                    "nats_last": round(d_last - DC_5, 4),
                    "rec_all": round((d_all - DC_5) / DC_gap, 4),
                    "nats_all": round(d_all - DC_5, 4),
                }
            )
        append_record(jsonl_path, records, {"record_id": rid, "kind": "head_patch", "layer": l_i, "heads": heads_out})
        best_h = max(heads_out, key=lambda r: r["rec_all"])
        print(
            f"  [stage C] L{l_i:02d} ({len(heads_out)} heads) | best=L{best_h['layer']}H{best_h['head']} "
            f"rec_all={best_h['rec_all']:+.3f} ({best_h['nats_all']:+.3f} nats)",
            flush=True,
        )

    # Determine best single conv layer & top-3 / top-8 C2->C5 heads from recorded results
    all_layer_recs = [r for r in records.values() if r.get("kind") == "layer_patch"]
    conv_layer_recs = [r for r in all_layer_recs if r.get("type") == "conv"]
    best_conv_layer = max(conv_layer_recs, key=lambda r: r["mix_all"])["layer"] if conv_layer_recs else 0

    all_head_recs = [
        h
        for r in records.values()
        if r.get("kind") == "head_patch"
        for h in r.get("heads", [])
    ]
    all_head_recs.sort(key=lambda r: r["rec_all"], reverse=True)
    top3_c2c5 = [(r["layer"], r["head"]) for r in all_head_recs[:3]]
    top8_c2c5 = [(r["layer"], r["head"]) for r in all_head_recs[:8]]

    def group_head_specs(pairs: list[tuple[int, int]]) -> list[dict[str, Any]]:
        by_l: dict[int, list[int]] = {}
        for l_i, h_i in pairs:
            by_l.setdefault(l_i, []).append(h_i)
        return [{"kind": "heads_all", "layer": l_i, "heads": hs} for l_i, hs in sorted(by_l.items())]

    # ------------------------------------------------------------------
    # Stage D: Live Barnacle-sampled generation verification (fp16)
    # ------------------------------------------------------------------
    n_flights = args.n_flights if args.n_flights is not None else (4 if args.smoke else 64)
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else (32 if args.smoke else 96)

    gen_plan: list[tuple[str, torch.Tensor, list[dict[str, Any]] | None]] = [
        ("base_C2", xc2, None),
        ("base_C5", xc5, None),
        (
            "patch_early_convs_all",
            xc5,
            [{"kind": "mixer_all", "layer": i} for i in early_conv_layers],
        ),
        (
            "patch_all_convs_all",
            xc5,
            [{"kind": "mixer_all", "layer": i} for i in conv_layers],
        ),
        (
            f"patch_best_conv_L{best_conv_layer:02d}",
            xc5,
            [{"kind": "mixer_all", "layer": best_conv_layer}],
        ),
        ("patch_ch3_top3_heads", xc5, group_head_specs(CH3_TOP3_HEADS)),
        ("patch_c2c5_top3_heads", xc5, group_head_specs(top3_c2c5)),
        ("patch_c2c5_top8_heads", xc5, group_head_specs(top8_c2c5)),
        (
            "patch_late_attn_ladder",
            xc5,
            [{"kind": "mixer_all", "layer": i} for i in late_attn_layers],
        ),
    ]
    if args.smoke:
        gen_plan = [gen_plan[1], gen_plan[2]]  # base_C5 and patch_early_convs_all

    missing_gen = [item for item in gen_plan if f"gen_arm:{item[0]}" not in records]
    if missing_gen:
        END = tok.convert_tokens_to_ids("<|im_end|>")
        PAD = tok.pad_token_id if tok.pad_token_id is not None else 0
        m.generation_config = GenerationConfig(
            eos_token_id=END, pad_token_id=PAD, bos_token_id=tok.bos_token_id
        )
        BREAK = {
            i
            for s, i in tok.get_vocab().items()
            if any(c in tok.convert_tokens_to_string([s]) for c in '\n:"*')
        }

        class Barnacle(LogitsProcessor):
            """Exact ported PS4 Barnacle sampler: rep 1.03/128 -> DRY .8/1.75/2 -> top_p .98 -> min_p .1 -> dyn temp 2.4 +- .6."""

            def __call__(self, ids: torch.Tensor, lg: torch.Tensor) -> torch.Tensor:
                lg = lg.float()
                w = ids[:, -128:]
                g = lg.gather(1, w)
                lg = lg.scatter(1, w, torch.where(g > 0, g / 1.03, g * 1.03))
                for b, seq in enumerate(w.tolist()):
                    n_s = len(seq)
                    lim = next((k for k in range(n_s) if seq[n_s - 1 - k] in BREAK), n_s)
                    pen: dict[int, int] = {}
                    for e in range(n_s - 1):
                        k = 0
                        while k < lim and k <= e and seq[e - k] == seq[n_s - 1 - k]:
                            k += 1
                        if k >= 2:
                            pen[seq[e + 1]] = max(pen.get(seq[e + 1], 0), k)
                    for tok_id, k in pen.items():
                        lg[b, tok_id] -= 0.8 * (1.75 ** (k - 2))
                v, ix = lg.sort(-1, descending=True)
                p = v.softmax(-1)
                cut = (p.cumsum(-1) - p) >= 0.98
                cut |= p < 0.1 * p[:, :1]
                cut[:, 0] = False
                v = v.masked_fill(cut, -torch.inf)
                p = v.softmax(-1)
                k_cnt = (~cut).sum(-1)
                H = -(p * p.clamp_min(1e-30).log()).sum(-1)
                hm = k_cnt.float().log().clamp_min(1e-9)
                temp = 1.8 + 1.2 * torch.where(k_cnt > 1, H / hm, torch.zeros_like(H))
                return torch.full_like(lg, -torch.inf).scatter(1, ix, v / temp[:, None])

        LP = LogitsProcessorList([Barnacle()])

        # Cast model and needed C2 caches to fp16 on CUDA (keep fp32 on CPU fallback)
        gen_dtype = torch.float16 if device.type == "cuda" else torch.float32
        if gen_dtype == torch.float16:
            m.half()
        c_C2_gen = {
            "mixer": {i: c_C2["mixer"][i].to(dtype=gen_dtype) for i in range(n_layers)},
            "o_in": {i: c_C2["o_in"][i].to(dtype=gen_dtype) for i in attn_layers},
        }
        del c_C5, c_C6
        if device.type == "cuda":
            torch.cuda.empty_cache()

        prompt_vocab = set(extract_words(DR + " " + C2_q + " " + C5_q + " " + WAKE))

        @torch.inference_mode()
        def run_gen_arm(
            arm_idx: int,
            arm_name: str,
            x_in: torch.Tensor,
            hooks_spec: list[dict[str, Any]] | None,
        ) -> dict[str, Any]:
            # Per-arm deterministic seed so --resume matches uninterrupted runs identically
            arm_seed = args.seed + arm_idx * 1009
            torch.manual_seed(arm_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(arm_seed)
            random.seed(arm_seed)

            seq_len = int(x_in.shape[1])
            hooks = []
            if hooks_spec:
                for spec in hooks_spec:
                    kind = spec["kind"]
                    lyr_i = spec["layer"]
                    if kind == "mixer_all":
                        src = c_C2_gen["mixer"][lyr_i]

                        def mk_mx(s: torch.Tensor):
                            def fn(mod, inp, out):
                                h = out[0] if isinstance(out, tuple) else out
                                if h.shape[1] == seq_len:
                                    patched = s.expand(h.shape[0], -1, -1).clone()
                                    return (patched,) + out[1:] if isinstance(out, tuple) else patched
                                return out
                            return fn

                        hooks.append(get_mixer(m.model.layers[lyr_i]).register_forward_hook(mk_mx(src)))
                    elif kind == "heads_all":
                        heads = spec["heads"]
                        src = c_C2_gen["o_in"][lyr_i]

                        def mk_hd(s: torch.Tensor, hs: list[int]):
                            def fn(mod, inp):
                                t = inp[0]
                                if t.shape[1] == seq_len:
                                    t = t.clone()
                                    B = t.shape[0]
                                    t4 = t.view(B, seq_len, n_heads, head_dim)
                                    s4 = s.expand(B, -1, -1).view(B, seq_len, n_heads, head_dim)
                                    for hi in hs:
                                        t4[:, :, hi, :] = s4[:, :, hi, :]
                                    return (t4.view(B, seq_len, -1),) + inp[1:]
                                return inp
                            return fn

                        hooks.append(
                            m.model.layers[lyr_i].self_attn.out_proj.register_forward_pre_hook(mk_hd(src, heads))
                        )
            t_arm0 = time.monotonic()
            try:
                y = m.generate(
                    input_ids=x_in.repeat(n_flights, 1),
                    attention_mask=torch.ones((n_flights, seq_len), dtype=torch.long, device=device),
                    do_sample=True,
                    top_k=0,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=END,
                    pad_token_id=PAD,
                    logits_processor=LP,
                )
            finally:
                for hk in hooks:
                    hk.remove()
            dt_arm = round(time.monotonic() - t_arm0, 2)
            outs = [tok.decode(s[seq_len:], skip_special_tokens=True) for s in y]
            tongues_flags = [is_tongue(o) for o in outs]
            n_tongues = sum(tongues_flags)

            # Novel-word vowel counts (excluding words appearing in prompt)
            v_all = {ch: 0 for ch in "aeiou"}
            v_tongues = {ch: 0 for ch in "aeiou"}
            for o, is_t in zip(outs, tongues_flags):
                for w in extract_words(o):
                    if w in prompt_vocab:
                        continue
                    for ch in w:
                        if ch in v_all:
                            v_all[ch] += 1
                            if is_t:
                                v_tongues[ch] += 1

            ae_all = v_all["a"] / (v_all["a"] + v_all["e"]) if (v_all["a"] + v_all["e"]) else None
            ae_t = (
                v_tongues["a"] / (v_tongues["a"] + v_tongues["e"])
                if (v_tongues["a"] + v_tongues["e"])
                else None
            )
            return {
                "record_id": f"gen_arm:{arm_name}",
                "kind": "gen_arm",
                "name": arm_name,
                "arm_seed": arm_seed,
                "n_flights": n_flights,
                "max_new_tokens": max_new_tokens,
                "elapsed_s": dt_arm,
                "hooks_spec": hooks_spec or [],
                "tongues_count": n_tongues,
                "tongues_rate": round(n_tongues / n_flights, 4),
                "novel_vowels_all": v_all,
                "novel_vowels_tongues": v_tongues,
                "novel_a_over_ae_all": round(ae_all, 4) if ae_all is not None else None,
                "novel_a_over_ae_tongues": round(ae_t, 4) if ae_t is not None else None,
                "out": outs,
            }

        for idx_arm, (arm_name, x_in, hooks_spec) in enumerate(gen_plan):
            rid = f"gen_arm:{arm_name}"
            if rid in records:
                print(f"  [stage D] {arm_name:24} skipped (resumed)", flush=True)
                continue
            arm_rec = run_gen_arm(idx_arm, arm_name, x_in, hooks_spec)
            append_record(jsonl_path, records, arm_rec)
            preview = arm_rec["out"][0].replace("\n", " ")[:75]
            print(
                f"  [stage D] {arm_name:24} | tongues={arm_rec['tongues_count']:2}/{n_flights} "
                f"({arm_rec['tongues_rate']:4.0%}) | a/(a+e)={arm_rec['novel_a_over_ae_all']} | "
                f"{arm_rec['elapsed_s']:.1f}s | {preview}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # 4. Write compact summary.json and run_receipt.json
    # ------------------------------------------------------------------
    total_s = round(time.monotonic() - t0, 2)
    peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        if device.type == "cuda"
        else 0.0
    )
    peak_res_mb = (
        round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
        if device.type == "cuda"
        else 0.0
    )

    summary = {
        "mode": "smoke" if args.smoke else "full",
        "meta": records.get("meta_parity"),
        "top8_c2c5_heads": all_head_recs[:8],
        "best_conv_layer": best_conv_layer,
        "group_patches": [
            {k: v for k, v in r.items() if k != "ts_utc"}
            for r in records.values()
            if r.get("kind") == "group_patch"
        ],
        "gen_arms": [
            {k: v for k, v in r.items() if k not in ("out", "ts_utc")}
            for r in records.values()
            if r.get("kind") == "gen_arm"
        ],
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    receipt = {
        "study": "0004 shortconv vowel prism (Chapter 4 Windows pilot)",
        "mode": "smoke" if args.smoke else "full",
        "status": "ok",
        "started_utc": started_utc,
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": total_s,
        "weight_load_seconds": t_load,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "priority": priority_status,
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_total_vram_mb": gpu_vram_mb,
        "peak_vram_allocated_mb": peak_alloc_mb,
        "peak_vram_reserved_mb": peak_res_mb,
        "versions": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "gguf": getattr(gguf, "__version__", "unknown"),
            "numpy": np.__version__,
        },
        "hf_home": hf_home,
        "gguf_cached_path": str(gguf_path),
        "gguf_sha256": gguf_sha256,
        "parity_vs_ch3_ok": parity_ok,
        "records_count": len(records),
        "outputs": {
            "records.jsonl": {
                "bytes": jsonl_path.stat().st_size,
                "sha256": sha256_file(jsonl_path),
            },
            "summary.json": {
                "bytes": summary_path.stat().st_size,
                "sha256": sha256_file(summary_path),
            },
        },
    }
    receipt_path = out_dir / "run_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"\n[DONE] mode={'SMOKE' if args.smoke else 'FULL'} elapsed={total_s:.1f}s "
        f"peak_vram_alloc={peak_alloc_mb:.0f}MB peak_vram_res={peak_res_mb:.0f}MB "
        f"records={len(records)} -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
