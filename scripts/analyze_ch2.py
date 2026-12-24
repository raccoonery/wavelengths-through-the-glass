#!/usr/bin/env python3
"""Analyze 0002 · Anchor poisoning, UDHR unblinding, blind prism steering, and clause asymmetry.
Scores all 23 arms and all 10 pre-registered bets in BETS.md honestly (wins, losses, Brier score).
"""
from pathlib import Path
import collections
import json
import random
import re
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
from tongue_classifier import tongue, words

VOWELS = "aeiou"
INDIC_RE = re.compile(
    r"\b(karma|veda|telugu|vishwa|shakti|sarira|barkha|barkala|pach\w*|prakar\w*|aasanam|jagadaniki)\b",
    re.I,
)
ENG_BAR = {"barnacle", "barnacles", "bark", "barking", "barked", "barks"}


def vdist(text: str) -> dict[str, float]:
    t = text.lower()
    c = {v: t.count(v) for v in VOWELS}
    tot = sum(c.values()) or 1
    return {v: c[v] / tot for v in VOWELS}


def diag_mean(in_vds, out_vds):
    d = [st.correlation([x[v] for x in in_vds], [y[v] for y in out_vds]) for v in VOWELS]
    return d, st.mean(d)


def main() -> None:
    data = json.loads((HERE.parent / "data/prism2.json").read_text())
    runs = {r["name"]: r for r in data["runs"]}

    print("=== ALL 23 ARMS (64 flights each = 1,472 flights) ===")
    rates = {}
    for r in data["runs"]:
        t_outs = [o for o in r["out"] if tongue(o)]
        rt = len(t_outs) / len(r["out"])
        rates[r["name"]] = rt
        indic = sum(1 for o in r["out"] if INDIC_RE.search(o))
        bars = [w for o in t_outs for w in words(o) if re.match(r"^bar[ck]", w) and w not in ENG_BAR]
        top_bar = collections.Counter(bars).most_common(3)
        print(
            f"  {r['name']:25} | tongues={len(t_outs):2}/64 ({rt:4.0%}) | qtok={r['qtok']:2} nats={r['nats']:6.2f} "
            f"| indic={indic:2} | bar={top_bar}"
        )

    # Check C2..C7 (fresh zero-Gaberil skeleton) novel-word dispersion & sample languages!
    print("\n=== FRESH ZERO-GABERIL SKELETON (C2..C7): NOVEL VOCABULARY & DISPERSION ===")
    fresh_names = ["C2 fresh_aeiou", "C3 fresh_aeuio", "C4 fresh_ueoia", "C5 fresh_e_heavy", "C6 fresh_i_heavy", "C7 fresh_u_heavy"]
    in_vds, nov_vds = [], []
    fresh_ge20 = 0
    for name in fresh_names:
        r = runs[name]
        t_outs = [o for o in r["out"] if tongue(o)]
        rt = len(t_outs) / len(r["out"])
        if rt >= 0.20:
            fresh_ge20 += 1
        q_ws = set(words(r["q"]))
        nov_ws = [w for o in t_outs for w in words(o) if w not in q_ws]
        top_nov = [w for w, _ in collections.Counter(nov_ws).most_common(8)]
        print(f"  {name:18} ({rt:4.0%}, n={len(t_outs):2}) | top_novel={top_nov}")
        for ex in t_outs[:3]:
            print(f"      ex: {ex.replace(chr(10), ' / ')[:110]}")
        if len(t_outs) >= 5 and len(nov_ws) >= 15:
            in_vds.append(vdist(r["q"]))
            nov_vds.append(vdist(" ".join(nov_ws)))

    if len(in_vds) >= 3:
        d_fresh, m_fresh = diag_mean(in_vds, nov_vds)
        print(f"\nFresh-skeleton novel-only 5-vowel diagonal (N={len(in_vds)} arms): {[round(x, 3) for x in d_fresh]}  mean={m_fresh:+.3f}")
    else:
        d_fresh, m_fresh = [], float("nan")
        print(f"\nFresh-skeleton: only {len(in_vds)} arms with >=5 tongue flights; cannot compute correlation.")

    # Inspect C0 vs C1 outputs in detail
    print("\n=== C0 (ueoia_orig) vs C1 (ueoia_no_teluguze) SAMPLE TONGUES ===")
    for name in ["C0 ueoia_orig", "C1 ueoia_no_teluguze"]:
        r = runs[name]
        t_outs = [o for o in r["out"] if tongue(o)]
        q_ws = set(words(r["q"]))
        nov_ws = [w for o in t_outs for w in words(o) if w not in q_ws]
        print(f"  {name}: {len(t_outs)}/64 tongues, indic_flights={sum(1 for o in r['out'] if INDIC_RE.search(o))}")
        print(f"    top_novel={collections.Counter(nov_ws).most_common(10)}")
        for ex in t_outs[:4]:
            print(f"      ex: {ex.replace(chr(10), ' / ')[:110]}")

    # Inspect B0..B3 outputs
    print("\n=== B0..B3 MALAGASY ARMS SAMPLE TONGUES ===")
    for name in ["B0 malagasy_udhr", "B1 malagasy_weather", "B2 malagasy_market", "B3 malagasy_udhr_aeuio"]:
        r = runs[name]
        t_outs = [o for o in r["out"] if tongue(o)]
        print(f"  {name}: {len(t_outs)}/64 ({len(t_outs)/64:.0%})")
        for ex in t_outs[:3]:
            print(f"      ex: {ex.replace(chr(10), ' / ')[:110]}")

    # Score all 10 pre-registered bets!
    a0 = rates["A0 aeuio_clean"]
    c0_ind = sum(1 for o in runs["C0 ueoia_orig"]["out"] if INDIC_RE.search(o))
    c1_ind = sum(1 for o in runs["C1 ueoia_no_teluguze"]["out"] if INDIC_RE.search(o))

    bets = [
        (1, 0.85, (a0 - rates["A1 aeuio_ho_to_he"]) >= 0.35, f"A0={a0:.1%} -> A1={rates['A1 aeuio_ho_to_he']:.1%} (drop={(a0-rates['A1 aeuio_ho_to_he'])*100:+.1f} pp)"),
        (2, 0.75, (a0 - rates["A2 aeuio_ho_to_hi"]) >= 0.25, f"A0={a0:.1%} -> A2={rates['A2 aeuio_ho_to_hi']:.1%} (drop={(a0-rates['A2 aeuio_ho_to_hi'])*100:+.1f} pp)"),
        (3, 0.95, rates["A3 aeuio_ho_to_the"] < 0.10, f"A3={rates['A3 aeuio_ho_to_the']:.1%}"),
        (4, 0.80, rates["A4 aeuio_ho_to_hu"] >= 0.35, f"A4={rates['A4 aeuio_ho_to_hu']:.1%}"),
        (5, 0.55, (a0 - rates["A5 aeuio_li_ri_to_la_ra"]) >= 0.15, f"A0={a0:.1%} -> A5={rates['A5 aeuio_li_ri_to_la_ra']:.1%} (drop={(a0-rates['A5 aeuio_li_ri_to_la_ra'])*100:+.1f} pp)"),
        (6, 0.70, max(rates["B1 malagasy_weather"], rates["B2 malagasy_market"]) >= 0.20, f"B0={rates['B0 malagasy_udhr']:.1%}, B1={rates['B1 malagasy_weather']:.1%}, B2={rates['B2 malagasy_market']:.1%}"),
        (7, 0.75, rates["B3 malagasy_udhr_aeuio"] >= 0.25 and (rates["B3 malagasy_udhr_aeuio"] - rates["B0 malagasy_udhr"]) >= 0.15, f"B0={rates['B0 malagasy_udhr']:.1%} -> B3={rates['B3 malagasy_udhr_aeuio']:.1%}"),
        (8, 0.60, c0_ind > 0 and c1_ind < 0.5 * c0_ind, f"C0 indic={c0_ind}/64 -> C1 indic={c1_ind}/64"),
        (9, 0.80, fresh_ge20 >= 3 and (m_fresh == m_fresh and m_fresh > 0.25), f"fresh>=20%: {fresh_ge20}/6, novel diag mean={m_fresh:+.3f}"),
        (10, 0.65, (rates["D1 half1_only"] - rates["D2 half2_only"]) >= 0.15 and rates["D4 rotated_dobari_first"] >= 0.30, f"D1={rates['D1 half1_only']:.1%}, D2={rates['D2 half2_only']:.1%}, D3={rates['D3 rotated_period']:.1%}, D4={rates['D4 rotated_dobari_first']:.1%}"),
    ]
    print("\n=== SEALED BET SCORECARD ===")
    brier = 0.0
    wins = 0
    for num, p, hit, detail in bets:
        y = 1.0 if hit else 0.0
        brier += (p - y) ** 2
        wins += int(hit)
        print(f"  Bet {num:2} ({int(p*100):2}%): {'WIN ' if hit else 'LOSS'} | {detail}")
    print(f"Total: {wins}/10 wins, Brier = {brier/len(bets):.3f}")


if __name__ == "__main__":
    main()
