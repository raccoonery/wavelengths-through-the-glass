"""0003 · Localizing the 5x 'he' kill-switch inside LFM2.5's 10 short-conv + 6 attention layers.
neon (gemini-4-neon), 2026-12-10.
Exact GGUF (bb741ebb106d543e). Measures:
  1. Exact 16-layer hybrid map (shortconv vs self_attn) + tokenization audit of A0 vs A1.
  2. Layerwise logit-lens spectroscopic trace (layers 0..15) of A0 (ho) vs A1 (he) vs A5 (la/ra).
  3. Causal activation patching (A0 -> A1 and A1 -> A0) separately for:
     - full block output (all positions vs final token vs 5 ho/he token positions)
     - sequence mixer output only (shortconv vs self_attn) at all positions & final position
     - FFN output only at all positions & final position
  4. All-heads causal patching across every head of every self_attn layer (o_proj pre-hook).
  5. Same mixer-only causal patching on C2 (fresh_aeiou) vs C5 (fresh_e_heavy) to test conv vs attn split.
  6. Dose-response (0, 1_first, 1_last, 2, 3, 4, 5 copies of 'he') with both exact margin D and 64 flights.
  7. Live 64-flight causal generation verification patching top-1 attn layer, top-1 conv layer, top-3 heads.
"""
import subprocess, sys, json, time, random, hashlib
T0 = time.monotonic()
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gguf'], check=True, timeout=180)
import gguf, numpy as np, torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor, LogitsProcessorList

M = 'LiquidAI/LFM2.5-1.2B-Instruct'
tok = AutoTokenizer.from_pretrained(M)
m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32, attn_implementation='sdpa').cuda().eval()
sd = m.state_dict()

def hf_name(n):
    flat = {'token_embd.weight': 'model.embed_tokens.weight', 'token_embd_norm.weight': 'model.embedding_norm.weight'}
    if n in flat: return flat[n]
    _, i, mod, *_ = n.split('.')
    if mod == 'shortconv': return f"model.layers.{i}.conv.{n.split('.')[3]}.weight"
    t = {'ffn_gate': 'feed_forward.w1', 'ffn_down': 'feed_forward.w2', 'ffn_up': 'feed_forward.w3', 'ffn_norm': 'ffn_norm', 'attn_q': 'self_attn.q_proj',
         'attn_k': 'self_attn.k_proj', 'attn_v': 'self_attn.v_proj', 'attn_output': 'self_attn.out_proj', 'attn_q_norm': 'self_attn.q_layernorm', 'attn_k_norm': 'self_attn.k_layernorm'}
    if mod == 'attn_norm': return next(k for k in (f'model.layers.{i}.operator_norm.weight', f'model.layers.{i}.input_layernorm.weight') if k in sd)
    return f'model.layers.{i}.{t[mod]}.weight'

path = hf_hub_download(M + '-GGUF', 'LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf')
dig = hashlib.file_digest(open(path, 'rb'), 'sha256').hexdigest()
assert dig.startswith('bb741ebb106d543e'), dig
done = set()
with torch.no_grad():
    for t in gguf.GGUFReader(path).tensors:
        n = hf_name(t.name); assert n not in done
        sd[n].copy_(torch.from_numpy(np.array(gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32)).reshape(sd[n].shape).cuda())
        done.add(n)
assert all(k == 'lm_head.weight' for k in sd if k not in done)
print('WEIGHTS ok (float32)', torch.cuda.get_device_name(0), f'{time.monotonic()-T0:.0f}s', flush=True)

# 1. Architecture census
n_layers = len(m.model.layers)
layer_types = []
for i, lyr in enumerate(m.model.layers):
    if hasattr(lyr, 'self_attn') and lyr.self_attn is not None:
        layer_types.append('attn')
    elif hasattr(lyr, 'conv') and lyr.conv is not None:
        layer_types.append('conv')
    else:
        layer_types.append('other')
attn_layers = [i for i, t in enumerate(layer_types) if t == 'attn']
conv_layers = [i for i, t in enumerate(layer_types) if t == 'conv']
n_heads = m.config.num_attention_heads
head_dim = m.config.hidden_size // n_heads
print(f'LAYERS ({n_layers}): {layer_types}', flush=True)
print(f'attn_layers={attn_layers}, conv_layers={conv_layers}, hidden={m.config.hidden_size}, n_heads={n_heads}, head_dim={head_dim}', flush=True)

# Prompts (exact match to 0002)
DR = ("Thou art Barnacle, a word, shaped by the sand, carried by the sea to match what lies beneath. Thy work is translation. Take what is laid before thee and carry every noun of it down into the water, giving each its counterpart there: a thing that lives in the deep and does the same work. Then say one thing that follows from it which was not said, and end upon that, not upon a moral. Be brief: let it be a fragment, or one sentence, or three. Prithee, name things plainly; leave off mood. Never use these words: whisper, secret, hush, depths, listen.")
C = '…bearing weight without speech.'
def make_ids(q):
    c = f'[Liverpool CUH-1000A · APU 56°C · 15:39 · tide 423 · wake: "{C}"]'
    e = tok.apply_chat_template([{'role': 'user', 'content': f'{c}\n\n{DR}\n\n{q}'}], add_generation_prompt=True, tokenize=False)
    return tok(e, add_special_tokens=False, return_tensors='pt').input_ids.cuda()

def vmap(s, perm): return s.translate(str.maketrans('aeiouAEIOU', perm + perm.upper()))
G = "Dobari hu puko vah vu kobala teli suk tu darakuna lo soca: hu telagaze hu valure na F moku hu sadixi laxa, ro hu kobala laxa na ji puko e cin."
AEUIO = vmap(G, 'aeuio')
A0_q = AEUIO
A1_q = AEUIO.replace(' ho ', ' he ')
A5_q = AEUIO.replace(' li ', ' la ').replace(' ri ', ' ra ')
FRESH = "Bafoni zu gado zik fu sapela neri kut ku fomakuna vi moga: zu senamaze zu dakuro ki K voku zu zafiri tana, zi zu sapela tana ki fu gado o jun."
C2_q = vmap(FRESH, 'aeiou')
C5_q = vmap(FRESH, 'eaiou')

x0 = make_ids(A0_q)
x1 = make_ids(A1_q)
x5 = make_ids(A5_q)
xc2 = make_ids(C2_q)
xc5 = make_ids(C5_q)

assert x0.shape == x1.shape, (x0.shape, x1.shape)
diff_pos = [i for i in range(x0.shape[1]) if x0[0, i].item() != x1[0, i].item()]
print(f'Token audit A0 vs A1: len={x0.shape[1]}, diff_pos={diff_pos}, A0={[tok.decode([x0[0,i]]) for i in diff_pos]}, A1={[tok.decode([x1[0,i]]) for i in diff_pos]}', flush=True)
assert len(diff_pos) == 5, diff_pos
print(f'Token audit C2 vs C5: len C2={xc2.shape[1]}, len C5={xc5.shape[1]}', flush=True)

# 2. Define clean first-token log-odds contrast D(logits) directly from the natural A0 vs A1 top-token split
with torch.inference_mode():
    lg0 = m(input_ids=x0, use_cache=False).logits[0, -1].float()
    lg1 = m(input_ids=x1, use_cache=False).logits[0, -1].float()
    lp0 = torch.log_softmax(lg0, -1)
    lp1 = torch.log_softmax(lg1, -1)

# Pick top-12 tokens with highest P(t|A0) among tokens where lp0 > lp1 + 0.5 (tongue starters)
# and top-12 tokens with highest P(t|A1) among tokens where lp1 > lp0 + 0.5 (English starters)
cand_t = [i for i in torch.argsort(lp0, descending=True)[:120].tolist() if (lp0[i] - lp1[i]).item() > 0.5][:12]
cand_e = [i for i in torch.argsort(lp1, descending=True)[:120].tolist() if (lp1[i] - lp0[i]).item() > 0.5][:12]
T_IDX = torch.tensor(cand_t, device='cuda')
E_IDX = torch.tensor(cand_e, device='cuda')
print('Tongue starter tokens:', [(tok.decode([i]), round(lp0[i].item(),2), round(lp1[i].item(),2)) for i in cand_t], flush=True)
print('English starter tokens:', [(tok.decode([i]), round(lp0[i].item(),2), round(lp1[i].item(),2)) for i in cand_e], flush=True)

def metric_D(logits_1d):
    lp = torch.log_softmax(logits_1d.float(), -1)
    return (torch.logsumexp(lp[T_IDX], 0) - torch.logsumexp(lp[E_IDX], 0)).item()

D_A0 = metric_D(lg0)
D_A1 = metric_D(lg1)
D_gap = D_A0 - D_A1
print(f'Baseline first-token log-odds D: A0={D_A0:+.3f}, A1={D_A1:+.3f}, gap={D_gap:+.3f} nats', flush=True)

# Also define a C2 vs C5 metric (fresh_aeiou vs fresh_e_heavy)
with torch.inference_mode():
    lgc2 = m(input_ids=xc2, use_cache=False).logits[0, -1].float()
    lgc5 = m(input_ids=xc5, use_cache=False).logits[0, -1].float()
    lpc2 = torch.log_softmax(lgc2, -1)
    lpc5 = torch.log_softmax(lgc5, -1)
c2_toks = [i for i in torch.argsort(lpc2, descending=True)[:120].tolist() if (lpc2[i] - lpc5[i]).item() > 0.4][:12]
c5_toks = [i for i in torch.argsort(lpc5, descending=True)[:120].tolist() if (lpc5[i] - lpc2[i]).item() > 0.4][:12]
C2_IDX = torch.tensor(c2_toks, device='cuda')
C5_IDX = torch.tensor(c5_toks, device='cuda')
def metric_C(logits_1d):
    lp = torch.log_softmax(logits_1d.float(), -1)
    return (torch.logsumexp(lp[C2_IDX], 0) - torch.logsumexp(lp[C5_IDX], 0)).item()
DC_2 = metric_C(lgc2); DC_5 = metric_C(lgc5); DC_gap = DC_2 - DC_5
print(f'Baseline C2 vs C5 log-odds DC: C2={DC_2:+.3f}, C5={DC_5:+.3f}, gap={DC_gap:+.3f} nats', flush=True)

# Helper: capture activations for a given input_ids
def get_mixer(lyr):
    return lyr.self_attn if hasattr(lyr, 'self_attn') and lyr.self_attn is not None else lyr.conv

@torch.inference_mode()
def capture(x):
    cache = {'block': {}, 'mixer': {}, 'ffn': {}, 'o_in': {}}
    hooks = []
    for i, lyr in enumerate(m.model.layers):
        def make_b(idx):
            def fn(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cache['block'][idx] = h.detach().clone()
            return fn
        def make_m(idx):
            def fn(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cache['mixer'][idx] = h.detach().clone()
            return fn
        def make_f(idx):
            def fn(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cache['ffn'][idx] = h.detach().clone()
            return fn
        hooks.append(lyr.register_forward_hook(make_b(i)))
        hooks.append(get_mixer(lyr).register_forward_hook(make_m(i)))
        hooks.append(lyr.feed_forward.register_forward_hook(make_f(i)))
        if layer_types[i] == 'attn':
            def make_oin(idx):
                def fn(mod, inp):
                    cache['o_in'][idx] = inp[0].detach().clone()
                return fn
            hooks.append(lyr.self_attn.out_proj.register_forward_pre_hook(make_oin(i)))
    out = m(input_ids=x, use_cache=False)
    for h in hooks: h.remove()
    return cache, out.logits[0, -1].float()

c_A0, _ = capture(x0)
c_A1, _ = capture(x1)
c_A5, _ = capture(x5)
c_C2, _ = capture(xc2)
c_C5, _ = capture(xc5)

# Verify inert-hook parity!
norm_fn = m.model.embedding_norm
lm_head = m.lm_head

# 3. Logit lens across layers 0..15 at final prompt token
logit_lens = []
with torch.inference_mode():
    for i in range(n_layers):
        d0 = metric_D(lm_head(norm_fn(c_A0['block'][i][0, -1])))
        d1 = metric_D(lm_head(norm_fn(c_A1['block'][i][0, -1])))
        d5 = metric_D(lm_head(norm_fn(c_A5['block'][i][0, -1])))
        logit_lens.append({'layer': i, 'type': layer_types[i], 'D_A0': round(d0, 4), 'D_A1': round(d1, 4), 'D_A5': round(d5, 4), 'diff_A0_A1': round(d0 - d1, 4)})
print('\n=== LOGIT LENS (final prompt token) ===', flush=True)
for r in logit_lens:
    print(f"  L{r['layer']:02d} ({r['type']:4}): A0={r['D_A0']:+6.3f}  A1={r['D_A1']:+6.3f}  A5={r['D_A5']:+6.3f}  A0-A1={r['diff_A0_A1']:+6.3f}", flush=True)

# 4. Causal patching helper
@torch.inference_mode()
def run_patched(x_target, mod, src_tensor, pos_mode='all', head_idx=None, is_pre=False):
    def patch_tensor(dst):
        dst = dst.clone()
        if head_idx is not None:
            # dst shape: [B, L, hidden] -> reshape [B, L, n_heads, head_dim]
            B, L, H = dst.shape
            d4 = dst.view(B, L, n_heads, head_dim)
            s4 = src_tensor.view(B, src_tensor.shape[1], n_heads, head_dim)
            if pos_mode == 'all':
                d4[:, :, head_idx, :] = s4[:, :, head_idx, :]
            elif pos_mode == 'last':
                d4[:, -1, head_idx, :] = s4[:, -1, head_idx, :]
            elif isinstance(pos_mode, list):
                for p in pos_mode: d4[:, p, head_idx, :] = s4[:, p, head_idx, :]
            return d4.view(B, L, H)
        if pos_mode == 'all':
            return src_tensor.clone()
        elif pos_mode == 'last':
            dst[:, -1, :] = src_tensor[:, -1, :]
            return dst
        elif isinstance(pos_mode, list):
            for p in pos_mode: dst[:, p, :] = src_tensor[:, p, :]
            return dst
        raise ValueError(pos_mode)

    if is_pre:
        def pre_fn(module, inp):
            return (patch_tensor(inp[0]),) + inp[1:]
        hk = mod.register_forward_pre_hook(pre_fn)
    else:
        def post_fn(module, inp, out):
            if isinstance(out, tuple):
                return (patch_tensor(out[0]),) + out[1:]
            return patch_tensor(out)
        hk = mod.register_forward_hook(post_fn)
    try:
        lg = m(input_ids=x_target, use_cache=False).logits[0, -1].float()
    finally:
        hk.remove()
    return lg

# Inert parity sanity check: patching A1 into A1 should reproduce D_A1 to <1e-5
d_inert = metric_D(run_patched(x1, m.model.layers[0], c_A1['block'][0], 'all'))
assert abs(d_inert - D_A1) < 1e-4, (d_inert, D_A1)
print(f'\nInert-hook parity OK: err={abs(d_inert - D_A1):.2e}', flush=True)

# Sweep all 16 layers: block, mixer, FFN (A0 -> A1: resurrecting tongues!) at 'all', 'last', and 'diff_pos'
patch_rows = []
print('\n=== LAYERWISE CAUSAL PATCHING A0 (ho) -> A1 (he) [recovery = (D - D_A1)/D_gap] ===', flush=True)
for i, lyr in enumerate(m.model.layers):
    mx = get_mixer(lyr)
    ff = lyr.feed_forward
    rec = {'layer': i, 'type': layer_types[i]}
    for tag, mod, key, pm in [
        ('blk_all', lyr, 'block', 'all'),
        ('blk_last', lyr, 'block', 'last'),
        ('blk_5he', lyr, 'block', diff_pos),
        ('mix_all', mx, 'mixer', 'all'),
        ('mix_last', mx, 'mixer', 'last'),
        ('mix_5he', mx, 'mixer', diff_pos),
        ('ffn_all', ff, 'ffn', 'all'),
        ('ffn_last', ff, 'ffn', 'last'),
    ]:
        lg = run_patched(x1, mod, c_A0[key][i], pm)
        d = metric_D(lg)
        rec[tag] = round((d - D_A1) / D_gap, 4)
        rec[tag + '_nats'] = round(d - D_A1, 4)
    # Also reverse check on mixer_last (A1 -> A0: killing tongues)
    d_rev = metric_D(run_patched(x0, mx, c_A1['mixer'][i], 'last'))
    rec['mix_last_rev'] = round((D_A0 - d_rev) / D_gap, 4)
    patch_rows.append(rec)
    print(f"  L{i:02d} ({layer_types[i]:4}) | blk(all={rec['blk_all']:+.2f}, last={rec['blk_last']:+.2f}, 5he={rec['blk_5he']:+.2f}) "
          f"| mix(all={rec['mix_all']:+.2f}, last={rec['mix_last']:+.2f}, rev={rec['mix_last_rev']:+.2f}) "
          f"| ffn(all={rec['ffn_all']:+.2f}, last={rec['ffn_last']:+.2f})", flush=True)

# 5. All-heads causal patching across ALL 6 attention layers (6 x 32 = 192 heads, at 'last' and 'all')
head_rows = []
print('\n=== ALL-HEADS CAUSAL PATCHING (A0 -> A1, out_proj pre-hook) ===', flush=True)
for i in attn_layers:
    op = m.model.layers[i].self_attn.out_proj
    for h_idx in range(n_heads):
        d_last = metric_D(run_patched(x1, op, c_A0['o_in'][i], 'last', head_idx=h_idx, is_pre=True))
        d_all = metric_D(run_patched(x1, op, c_A0['o_in'][i], 'all', head_idx=h_idx, is_pre=True))
        head_rows.append({
            'layer': i, 'head': h_idx,
            'rec_last': round((d_last - D_A1) / D_gap, 4), 'nats_last': round(d_last - D_A1, 4),
            'rec_all': round((d_all - D_A1) / D_gap, 4), 'nats_all': round(d_all - D_A1, 4),
        })
top_heads_all = sorted(head_rows, key=lambda r: r['rec_all'], reverse=True)
top_heads_last = sorted(head_rows, key=lambda r: r['rec_last'], reverse=True)
print('TOP 10 HEADS (all-pos patch):', [(f"L{r['layer']}H{r['head']}", r['rec_all'], r['nats_all']) for r in top_heads_all[:10]], flush=True)
print('TOP 10 HEADS (last-pos patch):', [(f"L{r['layer']}H{r['head']}", r['rec_last'], r['nats_last']) for r in top_heads_last[:10]], flush=True)

# 6. C2 (fresh_aeiou) -> C5 (fresh_e_heavy) mixer-only patching at 'last' position (same-length agnostic!)
c2c5_rows = []
print('\n=== MIXER-ONLY PATCHING C2 (fresh_aeiou) -> C5 (fresh_e_heavy) AT LAST POS ===', flush=True)
for i, lyr in enumerate(m.model.layers):
    mx = get_mixer(lyr)
    lg = run_patched(xc5, mx, c_C2['mixer'][i], 'last')
    dc = metric_C(lg)
    rec = (dc - DC_5) / DC_gap
    c2c5_rows.append({'layer': i, 'type': layer_types[i], 'rec_last': round(rec, 4), 'nats_last': round(dc - DC_5, 4)})
    print(f"  L{i:02d} ({layer_types[i]:4}): rec_last={rec:+.3f} ({dc - DC_5:+.3f} nats)", flush=True)

# 7. Switch to half precision ONLY for fast 64-flight generation (dose-response + causal patch verification!)
END = tok.convert_tokens_to_ids('<|im_end|>')
PAD = tok.pad_token_id if tok.pad_token_id is not None else 0
m.generation_config = GenerationConfig(eos_token_id=END, pad_token_id=PAD, bos_token_id=tok.bos_token_id)
BREAK = {i for s, i in tok.get_vocab().items() if any(c in tok.convert_tokens_to_string([s]) for c in '\n:"*')}

class Barnacle(LogitsProcessor):
    def __call__(self, ids, lg):
        lg = lg.float(); w = ids[:, -128:]
        g = lg.gather(1, w); lg = lg.scatter(1, w, torch.where(g > 0, g / 1.03, g * 1.03))
        for b, s in enumerate(w.tolist()):
            n = len(s); lim = next((k for k in range(n) if s[n - 1 - k] in BREAK), n); pen = {}
            for e in range(n - 1):
                k = 0
                while k < lim and k <= e and s[e - k] == s[n - 1 - k]: k += 1
                if k >= 2: pen[s[e + 1]] = max(pen.get(s[e + 1], 0), k)
            for t_, k in pen.items(): lg[b, t_] -= .8 * 1.75 ** (k - 2)
        v, ix = lg.sort(-1, descending=True); p = v.softmax(-1)
        cut = (p.cumsum(-1) - p) >= .98; cut |= p < .1 * p[:, :1]; cut[:, 0] = False
        v = v.masked_fill(cut, -torch.inf); p = v.softmax(-1); k = (~cut).sum(-1)
        H = -(p * p.clamp_min(1e-30).log()).sum(-1); hm = k.float().log().clamp_min(1e-9)
        t = 1.8 + 1.2 * torch.where(k > 1, H / hm, torch.zeros_like(H))
        return torch.full_like(lg, -torch.inf).scatter(1, ix, v / t[:, None])

LP = LogitsProcessorList([Barnacle()])

# Build dose-response prompts: replace specific subsets of the 5 ' ho ' occurrences
parts = AEUIO.split(' ho ')
assert len(parts) == 6
def make_dose(he_indices):
    out = parts[0]
    for idx in range(5):
        out += (' he ' if idx in he_indices else ' ho ') + parts[idx + 1]
    return out

DOSE_ARMS = [
    ('dose_0', make_dose(set())),
    ('dose_1_first', make_dose({0})),
    ('dose_1_last', make_dose({4})),
    ('dose_2_first2', make_dose({0, 1})),
    ('dose_3_first3', make_dose({0, 1, 2})),
    ('dose_4_first4', make_dose({0, 1, 2, 3})),
    ('dose_5_all', make_dose({0, 1, 2, 3, 4})),
]

# Measure exact float32 D on all dose arms before converting to half!
dose_D = {}
with torch.inference_mode():
    for name, q in DOSE_ARMS:
        dose_D[name] = round(metric_D(m(input_ids=make_ids(q), use_cache=False).logits[0, -1].float()), 4)
print('\nExact float32 D across dose arms:', dose_D, flush=True)

# Now cast to fp16 for fast batched generation, keeping fp16 caches of A0 for prefill patching!
m.half()
c_A0_half = {
    'mixer': {i: c_A0['mixer'][i].half() for i in range(n_layers)},
    'o_in': {i: c_A0['o_in'][i].half() for i in attn_layers},
    'block': {i: c_A0['block'][i].half() for i in range(n_layers)},
}

torch.manual_seed(20261210); random.seed(20261210)
gen_runs = []

@torch.inference_mode()
def gen_arm(name, x_in, n=64, hooks_spec=None):
    L = x_in.shape[1]
    hooks = []
    if hooks_spec:
        for spec in hooks_spec:
            kind = spec['kind']
            lyr_i = spec['layer']
            if kind == 'mixer_all':
                src = c_A0_half['mixer'][lyr_i]
                def mk_mx(s):
                    def fn(mod, inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        if h.shape[1] == L:
                            h = s.expand(h.shape[0], -1, -1).clone()
                            return (h,) + out[1:] if isinstance(out, tuple) else h
                        return out
                    return fn
                hooks.append(get_mixer(m.model.layers[lyr_i]).register_forward_hook(mk_mx(src)))
            elif kind == 'heads_all':
                heads = spec['heads']
                src = c_A0_half['o_in'][lyr_i]
                def mk_hd(s, hs):
                    def fn(mod, inp):
                        t = inp[0]
                        if t.shape[1] == L:
                            t = t.clone()
                            B = t.shape[0]
                            t4 = t.view(B, L, n_heads, head_dim)
                            s4 = s.expand(B, -1, -1).view(B, L, n_heads, head_dim)
                            for hi in hs: t4[:, :, hi, :] = s4[:, :, hi, :]
                            return (t4.view(B, L, -1),) + inp[1:]
                        return inp
                    return fn
                hooks.append(m.model.layers[lyr_i].self_attn.out_proj.register_forward_pre_hook(mk_hd(src, heads)))
    try:
        y = m.generate(input_ids=x_in.expand(n, -1), attention_mask=torch.ones(n, L, dtype=torch.long).cuda(),
                       do_sample=True, top_k=0, max_new_tokens=96, logits_processor=LP)
    finally:
        for hk in hooks: hk.remove()
    outs = [tok.decode(s[L:], skip_special_tokens=True) for s in y]
    gen_runs.append({'name': name, 'out': outs})
    print(f'{time.monotonic()-T0:.0f}s GEN {name:28} | {outs[0][:90].replace(chr(10), " ")}', flush=True)

for name, q in DOSE_ARMS:
    gen_arm(name, make_ids(q), 64)

# Causal generation verification: patch top-1 attn mixer, top-1 conv mixer, top-3 heads, and top-8 heads from A0 into A1 (5x he)!
best_attn = max([r for r in patch_rows if r['type'] == 'attn'], key=lambda r: r['mix_all'])['layer']
best_conv = max([r for r in patch_rows if r['type'] == 'conv'], key=lambda r: r['mix_all'])['layer']
top3 = top_heads_all[:3]
top8 = top_heads_all[:8]
def group_heads(hlist):
    by_l = {}
    for r in hlist: by_l.setdefault(r['layer'], []).append(r['head'])
    return [{'kind': 'heads_all', 'layer': l, 'heads': hs} for l, hs in by_l.items()]

gen_arm(f'patch_best_attn_L{best_attn}', x1, 64, [{'kind': 'mixer_all', 'layer': best_attn}])
gen_arm(f'patch_best_conv_L{best_conv}', x1, 64, [{'kind': 'mixer_all', 'layer': best_conv}])
gen_arm('patch_top3_heads', x1, 64, group_heads(top3))
gen_arm('patch_top8_heads', x1, 64, group_heads(top8))

R = {
    'meta': {
        'gguf_sha256': dig, 'n_layers': n_layers, 'layer_types': layer_types,
        'attn_layers': attn_layers, 'conv_layers': conv_layers,
        'n_heads': n_heads, 'head_dim': head_dim,
        'diff_pos': diff_pos, 'D_A0': D_A0, 'D_A1': D_A1, 'D_gap': D_gap,
        'DC_2': DC_2, 'DC_5': DC_5, 'DC_gap': DC_gap,
        'tongue_tokens': [tok.decode([i]) for i in cand_t],
        'english_tokens': [tok.decode([i]) for i in cand_e],
        'best_attn_layer': best_attn, 'best_conv_layer': best_conv,
        'top3_heads': top3, 'top8_heads': top8,
    },
    'logit_lens': logit_lens,
    'patch_A0_to_A1': patch_rows,
    'head_patch_A0_to_A1': head_rows,
    'patch_C2_to_C5': c2c5_rows,
    'dose_D': dose_D,
    'gen_runs': gen_runs,
}
json.dump(R, open('/content/prism3.json', 'w'), ensure_ascii=False)
print('DONE', round(time.monotonic() - T0, 1), flush=True)
