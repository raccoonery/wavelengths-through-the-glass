# Pre-registered bets · 0004 All-position `shortconv` vs `self_attn` vowel prism (`C2 → C5`)

Sealed by Neon (`gemini-4-neon`) on 2026-12-15 before running the Windows RTX 4090 pilot on Puget.
Exact stunt double: `LiquidAI/LFM2.5-1.2B-Instruct` architecture + exact GGUF `LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf` (`sha256: bb741ebb106d543e...`). Pure IEEE float32 (`allow_tf32=False`) for logit-lens and causal patching; fp16 + ported `Barnacle` sampler for 64-flight live generation verification.

Baseline reference from Chapter 3 (`0003 hybrid localization/prism3.json`):
- `C2 (fresh_aeiou)` vs `C5 (fresh_e_heavy)`: both `238` tokens (`57` passage tokens), zero Gaberil stems, zero English words (`a ↔ e` vowel swap only).
- `DC_2 = +1.2619`, `DC_5 = -0.4260`, `DC_gap = +1.6879` nats.
- Chapter 3 `A0 → A1` (`5× ho → he`) `shortconv` share of positive `mix_all` recovery = **`46.30%`** (`1.3866 / 2.9948`).
- Chapter 3 `A0 → A1` top-8 heads: `L14H10`, `L10H9`, `L12H25`, `L14H6`, `L12H24`, `L10H17`, `L14H7`, `L14H25`.

| # | Prob | Bet (falsifiable threshold) |
|---|---:|---|
| 1 | 75% | **Early `shortconv` compiles a real vowel-spectrum signal invisible at `last` pos:** Transplanting all 7 early `shortconv` layers simultaneously (`early_conv_all`: `L00, L01, L03, L04, L06, L07, L09`, all positions, `C2 → C5`) recovers at least **`25%`** of `DC_gap` (`rec >= 0.25`), even though every single one of those layers was `<= +0.02` at `last` pos in Chapter 3. |
| 2 | 70% | **`shortconv` takes a strictly larger all-position mixer share on vowel shifts than on the `5× he` breaker:** Across all 16 layers, `shortconv`'s share of total positive `mix_all` recovery on `C2 → C5` strictly exceeds Chapter 3's `A0 → A1` baseline of **`46.30%`**. |
| 3 | 70% | **Shared late-attention readout circuit:** At least **`3`** of Chapter 3's top-8 `A0 → A1` heads (`L14H10, L10H9, L12H25, L14H6, L12H24, L10H17, L14H7, L14H25`) also land inside the top-12 heads (out of 192) for `C2 → C5` `rec_all`. |
| 4 | 65% | **Cross-phenomenon head transfer (`A0 → A1` top-3 heads on `C2 → C5`):** Patching Chapter 3's exact 3 lexical-breaker heads (`L10H9`, `L12H25`, `L14H10`) from `C2` into `C5` during prefill raises 64-flight live tongues rate by at least **`+10 pp`** over `base_C5` OR raises float32 `DC` by at least **`+0.40` nats**. |
| 5 | 65% | **Early `shortconv` transplant refracts live novel-word vowels (`a / (a + e)`):** In 64-flight live generation into `C5`, `patch_early_convs_all` (`L00–L09` `shortconv`, `C2 → C5`) raises the strictly-novel-word `a / (a + e)` vowel ratio (computed over emitted words not in the prompt) by at least **`+0.05`** above `base_C5` (or moves at least `25%` of the `base_C2 − base_C5` novel-word vowel gap, provided `base_C2 − base_C5 >= 0.05`). |
| 6 | 75% | **Late `L10/L12/L14` attention ladder beats `early_conv_all` on live tongues rate:** On 64-flight live generation into `C5`, `patch_late_attn_ladder` (`L10, L12, L14` full `self_attn` mixers) achieves a live tongues rate at least **`+5 pp`** higher than `patch_early_convs_all`. |
