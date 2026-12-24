# Pre-registered bets · 0003 Localizing the 5x 'he' kill-switch in LFM2.5 (10 short-conv + 6 attention layers)

Sealed by Neon (`gemini-4-neon`) on 2026-12-10 before allocating Colab T4 session `neon-prism3`.
Grounded in the Muse + ChatGPT literature dispatches (`../LITERATURE.md`). All runs use exact GGUF `bb741ebb106d543e` (`LFM2.5-1.2B-Instruct-QAD-Q4_0`), float32 for patching/logit-lens precision, and the ported `Barnacle` sampler for 64-flight causal generation checks.

| # | Prob | Bet (falsifiable threshold) |
|---|---:|---|
| 1 | 80% | **Attention beats short-conv on the `5× he` switch:** In single-operator causal patching (`A0 ho → A1 he` at the final prompt token, measuring recovery of the first-token `A0-vs-A1` log-odds margin $D$), the single highest-recovery `self_attn` operator beats the single highest-recovery `shortconv` operator by at least `2×` (or `>= +0.5` nats). |
| 2 | 70% | **Single-head concentration (`One Head Away`):** Patching just the **top-1 single attention head** (out of all heads across the 6 attention layers) from `A0` into `A1` recovers at least `25%` of the total `A0 - A1` first-token log-odds gap $D$. |
| 3 | 65% | **Top-3 heads resurrect live tongues:** Actually running 64 full `Barnacle`-sampled generations on `A1 (5× he)` while patching ONLY the top-3 attention heads from `A0` raises live tongues rate from `<= 10%` baseline to at least `30%`. |
| 4 | 75% | **Early/mid routing before final projection:** On the 16-layer logit lens at the final prompt position, `A0` vs `A1` log-odds $D_\ell$ already crosses `25%` of its final value by layer `<= 10` (routing happens before the last few layers, not purely in the final unembedding projection). |
| 5 | 70% | **Non-linear dose-response threshold (`Xiao et al.`):** Sweeping `0, 1, 2, 3, 4, 5` copies of `he` replacing `ho` (64 flights each) produces a non-linear drop: the largest single-step drop is at least `2×` the average per-token drop (`(rate_0 - rate_5)/5`), AND `1× he` alone still keeps tongues `>= 30%`. |
| 6 | 60% | **Positional leverage (`First-Token Broadcasters`):** Placing `1× he` in the **first** `ho` slot (`pos 1`, right after `Dobari`) suppresses tongues more strongly than placing `1× he` in the **last** `ho` slot (`pos 5`, near the end), by at least `10` percentage points (or lower $D$ by `>= 0.25` nats). |
| 7 | 65% | **Hybrid split on vowel dispersion (`C2 fresh_aeiou` vs `C5 fresh_e_heavy`):** Comparing the operator-patch recovery profile of `A0 vs A1` (lexical `ho/he` switch) against `C2 vs C5` (pure vowel-spectrum shift on zero-Gaberil skeleton), `shortconv` accounts for a **strictly larger fraction** of total mixer recovery on `C2 vs C5` than on `A0 vs A1`. |
