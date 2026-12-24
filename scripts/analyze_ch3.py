#!/usr/bin/env python3
"""Analyze 0003 · Hybrid localization of the 5x 'he' kill-switch in LFM2.5-1.2B.
Scores all 11 generation arms (64 flights each) and all 7 pre-registered bets in BETS.md.
"""
from pathlib import Path
import json
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
from tongue_classifier import tongue


def main() -> None:
    R = json.loads((HERE.parent / "data/prism3.json").read_text())
    meta = R["meta"]
    print(f"Layers: {meta['layer_types']}")
    print(f"D_A0={meta['D_A0']:+.3f}, D_A1={meta['D_A1']:+.3f}, D_gap={meta['D_gap']:+.3f} nats")
    print(f"DC_2={meta['DC_2']:+.3f}, DC_5={meta['DC_5']:+.3f}, DC_gap={meta['DC_gap']:+.3f} nats")

    # Generation arms
    print("\n=== GENERATION ARMS (64 flights each) ===")
    gen_rates = {}
    for g in R["gen_runs"]:
        t = sum(tongue(o) for o in g["out"])
        rt = t / len(g["out"])
        gen_rates[g["name"]] = rt
        d_str = f"D={R['dose_D'][g['name']]:+6.3f}" if g["name"] in R["dose_D"] else "           "
        print(f"  {g['name']:24} | tongues={t:2}/64 ({rt:4.0%}) | {d_str}")
        # Show first tongue sample if any
        ts = [o for o in g["out"] if tongue(o)]
        if ts:
            print(f"      ex [T]: {ts[0].replace(chr(10), ' / ')[:105]}")

    # Compute bet quantities
    patch = R["patch_A0_to_A1"]
    best_attn_last = max((r["mix_last"] for r in patch if r["type"] == "attn"))
    best_conv_last = max((r["mix_last"] for r in patch if r["type"] == "conv"))
    best_attn_nats = max((r["mix_last_nats"] for r in patch if r["type"] == "attn"))
    best_conv_nats = max((r["mix_last_nats"] for r in patch if r["type"] == "conv"))

    top1_head_all = max(R["head_patch_A0_to_A1"], key=lambda r: r["rec_all"])
    top1_head_last = max(R["head_patch_A0_to_A1"], key=lambda r: r["rec_last"])

    ll = R["logit_lens"]
    ll_final = ll[-1]["diff_A0_A1"]
    ll_cross_25 = next((r["layer"] for r in ll if r["diff_A0_A1"] >= 0.25 * ll_final), None)

    # Dose-response steps (0 -> 1_first -> 2 -> 3 -> 4 -> 5)
    dseq = [gen_rates["dose_0"], gen_rates["dose_1_first"], gen_rates["dose_2_first2"],
            gen_rates["dose_3_first3"], gen_rates["dose_4_first4"], gen_rates["dose_5_all"]]
    steps = [dseq[i] - dseq[i + 1] for i in range(5)]
    avg_step = (dseq[0] - dseq[-1]) / 5.0

    # Conv share of positive mixer recovery at last pos: A0->A1 vs C2->C5
    a_conv_pos = sum(max(0.0, r["mix_last"]) for r in patch if r["type"] == "conv")
    a_attn_pos = sum(max(0.0, r["mix_last"]) for r in patch if r["type"] == "attn")
    a_conv_frac = a_conv_pos / (a_conv_pos + a_attn_pos)

    c_rows = R["patch_C2_to_C5"]
    c_conv_pos = sum(max(0.0, r["rec_last"]) for r in c_rows if r["type"] == "conv")
    c_attn_pos = sum(max(0.0, r["rec_last"]) for r in c_rows if r["type"] == "attn")
    c_conv_frac = c_conv_pos / (c_conv_pos + c_attn_pos)

    print(f"\nConv share of positive last-pos mixer recovery: A0->A1 = {a_conv_frac:.1%} ({a_conv_pos:.2f}/{a_conv_pos+a_attn_pos:.2f}) | C2->C5 = {c_conv_frac:.1%} ({c_conv_pos:.2f}/{c_conv_pos+c_attn_pos:.2f})")

    bets = [
        (1, 0.80, (best_attn_last >= 2 * best_conv_last) or (best_attn_nats - best_conv_nats >= 0.5),
         f"best attn mix_last={best_attn_last:+.3f} ({best_attn_nats:+.2f} nats) vs best conv={best_conv_last:+.3f} ({best_conv_nats:+.2f} nats)"),
        (2, 0.70, top1_head_all["rec_all"] >= 0.25,
         f"top1 head L{top1_head_all['layer']}H{top1_head_all['head']} rec_all={top1_head_all['rec_all']:.3f} ({top1_head_all['nats_all']:+.2f} nats), rec_last={top1_head_last['rec_last']:.3f}"),
        (3, 0.65, gen_rates["patch_top3_heads"] >= 0.30,
         f"A1 base={gen_rates['dose_5_all']:.1%} -> patch_top3_heads={gen_rates['patch_top3_heads']:.1%} (top8={gen_rates['patch_top8_heads']:.1%}, L14={gen_rates['patch_best_attn_L14']:.1%})"),
        (4, 0.75, ll_cross_25 is not None and ll_cross_25 <= 10,
         f"logit-lens 25% crossing at L{ll_cross_25} (L10={ll[10]['diff_A0_A1']/ll_final:.1%}, L11={ll[11]['diff_A0_A1']/ll_final:.1%}, L12={ll[12]['diff_A0_A1']/ll_final:.1%})"),
        (5, 0.70, max(steps) >= 2 * avg_step and gen_rates["dose_1_first"] >= 0.30,
         f"dose rates={[round(x,2) for x in dseq]}, max_step={max(steps):.2f} vs 2*avg={2*avg_step:.2f}"),
        (6, 0.60, (gen_rates["dose_1_last"] - gen_rates["dose_1_first"] >= 0.10) or (R["dose_D"]["dose_1_last"] - R["dose_D"]["dose_1_first"] >= 0.25),
         f"1_first={gen_rates['dose_1_first']:.1%} (D={R['dose_D']['dose_1_first']:+.3f}) vs 1_last={gen_rates['dose_1_last']:.1%} (D={R['dose_D']['dose_1_last']:+.3f})"),
        (7, 0.65, c_conv_frac > a_conv_frac,
         f"conv share: C2->C5={c_conv_frac:.1%} vs A0->A1={a_conv_frac:.1%}"),
    ]

    print("\n=== SEALED BET SCORECARD ===")
    wins = 0
    brier = 0.0
    for num, p, hit, detail in bets:
        wins += int(hit)
        brier += (p - (1.0 if hit else 0.0)) ** 2
        print(f"  Bet {num} ({int(p*100)}%): {'WIN ' if hit else 'LOSS'} | {detail}")
    print(f"Total: {wins}/7 wins, Brier = {brier/len(bets):.3f}")


if __name__ == "__main__":
    main()
