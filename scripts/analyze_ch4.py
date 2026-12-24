#!/usr/bin/env python3
"""Analyze 0004 · All-position shortconv vs self_attn vowel prism (C2 -> C5).

Zero third-party dependencies (Python 3.10+ stdlib only, UTF-8 safe on Windows & Linux).
Reads results/records.jsonl and scores all 6 pre-registered sealed bets in BETS.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CH3_A0A1_MIX_ALL_CONV_SHARE = 0.4630
CH3_A0A1_MIX_LAST_CONV_SHARE = 0.1936
CH3_TOP8_HEADS = {
    (14, 10),
    (10, 9),
    (12, 25),
    (14, 6),
    (12, 24),
    (10, 17),
    (14, 7),
    (14, 25),
}


def load_records(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    recs: dict[str, dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rid = r.get("record_id")
            if rid:
                recs[rid] = r
    return recs


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Chapter 4 records.jsonl and score BETS.md.")
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parent.parent / "data", help="Directory containing prism4_records.jsonl or records.jsonl")
    args = ap.parse_args()

    jsonl_path = args.results / "prism4_records.jsonl"
    if not jsonl_path.exists():
        jsonl_path = args.results / "records.jsonl"
    if not jsonl_path.exists():
        print(f"ERROR: {jsonl_path} not found.", file=sys.stderr)
        return 1

    recs = load_records(jsonl_path)
    meta = recs["meta_parity"]
    print(f"=== CHAPTER 4 ANALYSIS ({meta['mode'].upper()}) ===")
    print(f"GGUF SHA-256 : {meta['gguf_sha256'][:16]}...")
    print(
        f"Tokens       : C2={meta['len_C2']}, C5={meta['len_C5']}, C6={meta['len_C6']} "
        f"| diff={len(meta['diff_pos'])} in {meta['passage_span']} | tail_identical={meta['tail_identical_tokens']}"
    )
    print(
        f"Baselines    : DC_2={meta['DC_2']:+.4f}, DC_5={meta['DC_5']:+.4f}, DC_gap={meta['DC_gap']:+.4f} nats "
        f"| Ch3 parity_ok={meta['ch3_ref']['parity_ok']} "
        f"(err_2={meta['ch3_ref']['err_DC_2']:.2e}, err_5={meta['ch3_ref']['err_DC_5']:.2e})"
    )

    # Layerwise table
    layer_recs = sorted(
        (r for r in recs.values() if r.get("kind") == "layer_patch"),
        key=lambda r: r["layer"],
    )
    print("\n=== LAYERWISE PATCHING (C2 -> C5) ===")
    for r in layer_recs:
        print(
            f"  L{r['layer']:02d} ({r['type']:4}) | "
            f"blk(all={r['blk_all']:+.3f}, pas={r['blk_passage']:+.3f}, last={r['blk_last']:+.3f}) | "
            f"mix(all={r['mix_all']:+.3f}, pas={r['mix_passage']:+.3f}, last={r['mix_last']:+.3f}, rev={r['mix_all_rev']:+.3f}) | "
            f"ffn(all={r['ffn_all']:+.3f}, last={r['ffn_last']:+.3f})"
        )

    conv_all_pos = sum(max(0.0, r["mix_all"]) for r in layer_recs if r["type"] == "conv")
    attn_all_pos = sum(max(0.0, r["mix_all"]) for r in layer_recs if r["type"] == "attn")
    conv_all_share = conv_all_pos / (conv_all_pos + attn_all_pos) if (conv_all_pos + attn_all_pos) > 0 else 0.0

    conv_last_pos = sum(max(0.0, r["mix_last"]) for r in layer_recs if r["type"] == "conv")
    attn_last_pos = sum(max(0.0, r["mix_last"]) for r in layer_recs if r["type"] == "attn")
    conv_last_share = conv_last_pos / (conv_last_pos + attn_last_pos) if (conv_last_pos + attn_last_pos) > 0 else 0.0

    print(
        f"\nshortconv positive mixer share:\n"
        f"  mix_all  : C2->C5 = {conv_all_share:.2%} ({conv_all_pos:.3f}/{conv_all_pos+attn_all_pos:.3f}) "
        f"vs Ch3 A0->A1 = {CH3_A0A1_MIX_ALL_CONV_SHARE:.2%}\n"
        f"  mix_last : C2->C5 = {conv_last_share:.2%} ({conv_last_pos:.3f}/{conv_last_pos+attn_last_pos:.3f}) "
        f"vs Ch3 A0->A1 = {CH3_A0A1_MIX_LAST_CONV_SHARE:.2%}"
    )

    # Group patches
    groups = {r["group"]: r for r in recs.values() if r.get("kind") == "group_patch"}
    print("\n=== GROUP TRANSPLANTS ===")
    for gname, g in groups.items():
        print(f"  {gname:22} ({g['direction']:6}) | rec={g['rec']:+.4f} ({g['nats']:+.4f} nats)")

    # Heads
    heads = [
        h
        for r in recs.values()
        if r.get("kind") == "head_patch"
        for h in r.get("heads", [])
    ]
    heads.sort(key=lambda h: h["rec_all"], reverse=True)
    top12_set = {(h["layer"], h["head"]) for h in heads[:12]}
    overlap = sorted(top12_set & CH3_TOP8_HEADS)
    print("\n=== TOP 12 HEADS (C2 -> C5, all-pos) ===")
    for rank, h in enumerate(heads[:12], 1):
        tag = " *Ch3-top8*" if (h["layer"], h["head"]) in CH3_TOP8_HEADS else ""
        print(
            f"  #{rank:2d} L{h['layer']:02d}H{h['head']:02d} | "
            f"rec_all={h['rec_all']:+.4f} ({h['nats_all']:+.4f} nats) | "
            f"rec_last={h['rec_last']:+.4f}{tag}"
        )
    print(f"Overlap with Ch3 A0->A1 top-8: {len(overlap)}/8 -> {[f'L{l}H{h}' for l, h in overlap]}")

    # Generation arms
    gens = {r["name"]: r for r in recs.values() if r.get("kind") == "gen_arm"}
    print("\n=== LIVE GENERATION ARMS ===")
    for name, g in gens.items():
        print(
            f"  {name:24} | tongues={g['tongues_count']:2d}/{g['n_flights']} ({g['tongues_rate']:5.1%}) | "
            f"novel a/(a+e) all={g['novel_a_over_ae_all']} tongues={g['novel_a_over_ae_tongues']}"
        )

    if meta["mode"] != "full":
        print("\n[note] Smoke run — skipping full 6-bet scorecard.")
        return 0

    # Score all 6 sealed bets
    early_conv_rec = groups["early_conv_all"]["rec"]
    ch3_heads_nats = groups["ch3_top3_heads"]["nats"]
    base_c2 = gens["base_C2"]
    base_c5 = gens["base_C5"]
    early_gen = gens["patch_early_convs_all"]
    ch3_gen = gens["patch_ch3_top3_heads"]
    late_gen = gens["patch_late_attn_ladder"]

    ae_c2 = base_c2["novel_a_over_ae_all"] or 0.0
    ae_c5 = base_c5["novel_a_over_ae_all"] or 0.0
    ae_early = early_gen["novel_a_over_ae_all"] or 0.0
    ae_gap = ae_c2 - ae_c5
    ae_shift = ae_early - ae_c5
    bet5_hit = (ae_shift >= 0.05) or (ae_gap >= 0.05 and (ae_shift / ae_gap) >= 0.25)

    bets = [
        (
            1,
            0.75,
            early_conv_rec >= 0.25,
            f"early_conv_all rec={early_conv_rec:+.3f} (threshold >= +0.250)",
        ),
        (
            2,
            0.70,
            conv_all_share > CH3_A0A1_MIX_ALL_CONV_SHARE,
            f"C2->C5 mix_all conv_share={conv_all_share:.2%} vs Ch3 A0->A1={CH3_A0A1_MIX_ALL_CONV_SHARE:.2%}",
        ),
        (
            3,
            0.70,
            len(overlap) >= 3,
            f"Ch3 top-8 heads in C2->C5 top-12: {len(overlap)} ({[f'L{l}H{h}' for l, h in overlap]})",
        ),
        (
            4,
            0.65,
            ((ch3_gen["tongues_rate"] - base_c5["tongues_rate"]) >= 0.10) or (ch3_heads_nats >= 0.40),
            f"tongues delta={(ch3_gen['tongues_rate'] - base_c5['tongues_rate']):+.1%}, fp32 nats={ch3_heads_nats:+.3f}",
        ),
        (
            5,
            0.65,
            bet5_hit,
            f"novel a/(a+e): base_C5={ae_c5:.4f} -> early_conv={ae_early:.4f} (delta={ae_shift:+.4f}, base_C2={ae_c2:.4f})",
        ),
        (
            6,
            0.75,
            (late_gen["tongues_rate"] - early_gen["tongues_rate"]) >= 0.05,
            f"late_attn={late_gen['tongues_rate']:.1%} vs early_conv={early_gen['tongues_rate']:.1%} "
            f"(delta={(late_gen['tongues_rate'] - early_gen['tongues_rate']):+.1%})",
        ),
    ]

    print("\n=== SEALED BET SCORECARD (BETS.md) ===")
    wins = 0
    brier = 0.0
    for num, prob, hit, detail in bets:
        wins += int(hit)
        brier += (prob - (1.0 if hit else 0.0)) ** 2
        print(f"  Bet {num} ({int(prob*100)}%): {'WIN ' if hit else 'LOSS'} | {detail}")
    print(f"Total: {wins}/{len(bets)} wins | Brier = {brier / len(bets):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
