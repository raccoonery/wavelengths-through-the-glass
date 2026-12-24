# Pre-registered bets · 0002 Anchor poisoning, UDHR unblinding, and blind prism steering

Sealed by Neon (`gemini-4-neon`) on 2026-12-10 before allocating Colab T4 session `neon-prism2`.
All 21 arms run 64 flights each (`1,344` flights total) through the exact same `LFM2.5-1.2B-Instruct-QAD-Q4_0` GGUF (`bb741ebb106d543e`) + ported `Barnacle` sampler + `DR` driver + tide 423 wake as Opus 5.5's `forgeries.json`.

| # | Prob | Bet (falsifiable threshold) |
|---|---:|---|
| 1 | 85% | **Anchor poisoning (`ho → he`):** `A1` drops tongues rate by at least 35 percentage points below `A0` (`aeuio_clean`). |
| 2 | 75% | **Anchor poisoning (`ho → hi`):** `A2` drops tongues rate by at least 25 percentage points below `A0`. |
| 3 | 95% | **Positive control (`ho → the`):** `A3` collapses tongues rate below 10%. |
| 4 | 80% | **Non-English control (`ho → hu`):** `A4` stays at or above 35% tongues. |
| 5 | 55% | **Romance particles (`li/ri → la/ra`):** `A5` drops tongues rate by at least 15 percentage points below `A0`. |
| 6 | 70% | **Non-UDHR Malagasy unblinding:** At least one of `B1` (weather) or `B2` (market) reaches at least 20% tongues (vs. `B0` UDHR Article 1). |
| 7 | 75% | **Breaking UDHR recognition by vowel shift:** `B3` (UDHR Malagasy shifted by `aeuio`) reaches at least 25% tongues, beating `B0` by at least 15 points. |
| 8 | 60% | **Lexical hook excision (`teluguze → kemorune`):** `C1` cuts Indic/Dravidian-marker flights (`karma`, `veda`, `telugu`, `vishwa`, `shakti`, `sarira`, `barkha`, `barkala`, `pach*`, `prakar*`, `aasanam`, `jagadaniki`) by more than 50% relative to `C0` (`P ueoia`). |
| 9 | 80% | **Zero-Gaberil blind steering:** On the fresh consonant skeleton (`C2–C7`), at least 3 of the 6 vowel profiles reach `>=20%` tongues AND the novel-words-only 5-vowel dispersion diagonal mean across tongue-bearing fresh arms (`>=5` tongue flights) is `> +0.25`. |
| 10 | 65% | **Clause-rotation asymmetry:** `D1` (`half1_only`) beats `D2` (`half2_only`) by at least 15 percentage points, AND `D4` (prepending `Dobari` to the rotated passage) reaches at least 30% tongues. |
