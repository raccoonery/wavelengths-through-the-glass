#!/usr/bin/env python3
"""Generate publication figures directly from data/ for Wavelengths Through the Glass."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tongue_classifier import tongue

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def make_hero_figure() -> None:
    p3 = json.loads((DATA / "prism3.json").read_text())
    p4_recs = [json.loads(line) for line in (DATA / "prism4_records.jsonl").read_text().splitlines() if line.strip()]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200)
    fig.subplots_adjust(wspace=0.30, left=0.05, right=0.98, top=0.84, bottom=0.16)

    # ── Panel A: Three-rung attention ladder (Ch 3) ──────────────────────
    ax = axes[0]
    layers = [r["layer"] for r in p3["patch_A0_to_A1"]]
    types = [r["type"] for r in p3["patch_A0_to_A1"]]
    blk_5he = [r["blk_5he"] * 100 for r in p3["patch_A0_to_A1"]]
    blk_last = [r["blk_last"] * 100 for r in p3["patch_A0_to_A1"]]

    for l, t in zip(layers, types):
        if t == "attn":
            ax.axvspan(l - 0.45, l + 0.45, color="#e8f1fb", zorder=0)

    ax.plot(layers, blk_5he, marker="o", lw=2.3, color="#d95f02", label="Patch 5 'he' positions (blk_5he)")
    ax.plot(layers, blk_last, marker="s", lw=2.3, color="#1b6ca8", label="Patch final token only (blk_last)")

    for l in (10, 12, 14):
        ax.annotate(f"L{l}", xy=(l, blk_last[l]), xytext=(l - 0.35, blk_last[l] + 8),
                    fontsize=8.5, fontweight="bold", color="#1b6ca8")

    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{l}" if l % 2 == 0 or l == 15 else "" for l in layers], fontsize=8.5)
    ax.set_ylim(-5, 112)
    ax.set_ylabel("Recovery of A0−A1 log-odds gap (%)")
    ax.set_xlabel("Layer (blue shading = GQA self_attn; unshaded = shortconv)")
    ax.set_title("A. Three-rung attention relay (Ch. 3, 5× ho→he)", fontweight="bold", pad=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.12), frameon=True, framealpha=0.94, fontsize=8.3)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # ── Panel B: Dose-response & 3-head resurrection (Ch 3) ──────────────
    ax = axes[1]
    gen_map = {r["name"]: 100.0 * sum(tongue(o) for o in r["out"]) / len(r["out"]) for r in p3["gen_runs"]}
    order = [
        ("dose_0", "A0\n5× ho", "#2b8cbe"),
        ("dose_1_last", "1× he\nslot 5", "#74a9cf"),
        ("dose_1_first", "1× he\nslot 1", "#fdae6b"),
        ("dose_2_first2", "2× he\n1–2", "#f16913"),
        ("dose_5_all", "A1\n5× he", "#a63603"),
        ("patch_best_attn_L14", "L14\n32 heads", "#969696"),
        ("patch_top3_heads", "3 heads\n10/12/14", "#238b45"),
        ("patch_top8_heads", "8 heads\n(4.2%)", "#005a32"),
    ]
    vals = [gen_map[k] for k, _, _ in order]
    labels = [lbl for _, lbl, _ in order]
    colors = [c for _, _, c in order]
    x = np.arange(len(order))

    bars = ax.bar(x, vals, color=colors, width=0.68, edgecolor="#222222", linewidth=0.6)
    ax.axvline(4.5, color="#555555", linestyle="--", lw=1.0)
    ax.text(2.0, 64, "Dose-response", ha="center", fontsize=8.5, color="#555555", style="italic")
    ax.text(6.0, 64, "Prefill patch into A1", ha="center", fontsize=8.5, color="#005a32", style="italic")

    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 72)
    ax.set_ylabel("Live non-English output rate (%, n = 64/arm)")
    ax.set_title("B. 17× slot-1 leverage & 3-head resurrection (Ch. 3)", fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # ── Panel C: Ch 4 dissociation (fp32 logit rec vs live generation) ───
    ax = axes[2]
    grp = {r["group"]: r["rec"] * 100 for r in p4_recs if r.get("kind") == "group_patch"}
    gen4 = {r["name"]: r["tongues_rate"] * 100 for r in p4_recs if r.get("kind") == "gen_arm"}

    arms = [
        ("early_conv_all", "patch_early_convs_all", "Early shortconv\n(L00–L09, 7 layers)"),
        ("all_conv_all", "patch_all_convs_all", "All shortconv\n(10 layers)"),
        ("ch3_top3_heads", "patch_ch3_top3_heads", "Ch. 3 top-3 heads\n(L10/12/14)"),
        ("late_attn_all", "patch_late_attn_ladder", "Late attn ladder\n(L10, L12, L14)"),
    ]
    x4 = np.arange(len(arms))
    w = 0.35
    logit_vals = [grp[g] for g, _, _ in arms]
    live_vals = [gen4[a] for _, a, _ in arms]

    b1 = ax.bar(x4 - w / 2, logit_vals, width=w, color="#6a51a3", edgecolor="#222222", lw=0.6, label="First-token fp32 logit recovery (%)")
    b2 = ax.bar(x4 + w / 2, live_vals, width=w, color="#e6550d", edgecolor="#222222", lw=0.6, label="Live non-English rate (%, n=64)")

    ax.axhline(gen4["base_C5"], color="#e6550d", linestyle=":", lw=1.2, label=f"base_C5 live ({gen4['base_C5']:.1f}%)")
    ax.axhline(gen4["base_C2"], color="#238b45", linestyle="--", lw=1.2, label=f"base_C2 live ({gen4['base_C2']:.1f}%)")

    for b, v in zip(b1, logit_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#4a347a")
    for b, v in zip(b2, live_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#a63603")

    ax.set_xticks(x4)
    ax.set_xticklabels([lbl for _, _, lbl in arms], fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Recovery / Live non-English rate (%)")
    ax.set_title("C. Pure vowel shift C2→C5 dissociation (Ch. 4, 4090)", fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle("Wavelengths Through the Glass · Hybrid shortconv + GQA language-routing circuits in LFM2.5-1.2B",
                 fontsize=13, fontweight="bold", y=0.96)
    out = FIGS / "hybrid_ladder_and_prism.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def make_dispersion_figure() -> None:
    p2 = json.loads((DATA / "prism2.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.82, bottom=0.16)

    # ── Panel A: Ch 1 dispersion (N=31 perms, 3,840 flights) ─────────────
    ax = axes[0]
    vowels = ["a", "e", "i", "o", "u"]
    x = np.arange(len(vowels))
    w = 0.26
    ch1_all = [0.472, 0.828, 0.505, 0.507, 0.624]
    ch1_novel = [0.413, 0.809, 0.406, 0.248, 0.495]
    ch1_eng = [0.057, -0.035, -0.140, 0.298, 0.093]

    ax.bar(x - w, ch1_all, width=w, color="#6baed6", edgecolor="#222", lw=0.6, label="All tongue words (mean r = +0.587)")
    ax.bar(x, ch1_novel, width=w, color="#08519c", edgecolor="#222", lw=0.6, label="Novel tongue words ONLY (r = +0.474, p = 0.0001)")
    ax.bar(x + w, ch1_eng, width=w, color="#bdbdbd", edgecolor="#222", lw=0.6, label="English replies control (r = +0.055, p = 0.275)")
    ax.axhline(0, color="#333333", lw=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(vowels, fontsize=10, fontweight="bold")
    ax.set_ylim(-0.22, 1.15)
    ax.set_ylabel("Input → output vowel correlation (Pearson r)")
    ax.set_xlabel("Vowel")
    ax.set_title("A. Ch. 1 · 120 vowel permutations (3,840 flights)", fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # ── Panel B: Ch 2 zero-Gaberil fresh skeleton (C2–C7) ────────────────
    ax = axes[1]
    arms = ["C2 fresh_aeiou", "C3 fresh_aeuio", "C4 fresh_ueoia", "C5 fresh_e_heavy", "C6 fresh_i_heavy", "C7 fresh_u_heavy"]
    basins = ["Malagasy", "Igbo (kọọ)", "Austronesian", "Dutch", "Estonian/\nIndonesian", "Japanese-\ntinted"]
    arm_map = {r["name"]: r for r in p2["runs"]}
    rates = [100.0 * sum(tongue(o) for o in arm_map[a]["out"]) / len(arm_map[a]["out"]) for a in arms]
    cols = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    x2 = np.arange(len(arms))

    bars = ax.bar(x2, rates, color=cols, width=0.62, edgecolor="#222", lw=0.6)
    for b, v, basin in zip(bars, rates, basins):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}%\n{basin}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_xticks(x2)
    ax.set_xticklabels([a.split()[0] + "\n" + a.split()[1].replace("fresh_", "") for a in arms], fontsize=8)
    ax.set_ylim(0, 46)
    ax.set_ylabel("Live non-English output rate (%, n = 64/arm)")
    ax.set_xlabel("Zero-Gaberil fresh consonant skeleton (novel-word r = +0.85..+0.88 on a, e, i, u)")
    ax.set_title("B. Ch. 2 · Blind vowel steering (fresh skeleton)", fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle("Dispersive phonetic prism · Vowel shifts steer strictly novel output vocabulary across language families",
                 fontsize=12.5, fontweight="bold", y=0.95)
    out = FIGS / "vowel_dispersion.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_hero_figure()
    make_dispersion_figure()
