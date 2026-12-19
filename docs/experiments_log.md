# Experiment log

## Day 1 – 2026-11-24
| File | Model | frac | CV F (sim) | Public |
|---|---|---|---|---|
| day1_A_ridge_f0625.csv | Ridge TF-IDF+meta+authors | 0.625 | 0.5942 | 0.62958 |
| day1_B_ridge_f0750.csv | same | 0.75 | 0.5859 | 0.61754 |
| day1_C_blend_f0650.csv | rank blend ridge+LGB stack | 0.65 | 0.5936 | 0.62491 |

- Public ≈ CV + 0.031–0.035 for all three; ordering A > C > B matches CV.
- Simulated single-split sd of F = 0.021; paired sd of differences ≈ 0.007–0.008.
  A−B: observed 0.012 vs simulated 0.008 ± 0.008. A−C: observed 0.005 vs 0.001 ± 0.007 (noise).
- Conclusion: CV is a reliable guide; frac ≈ 0.6–0.65 is right; metadata-only models plateau at CV ≈ 0.594.
  Target Public 0.67 ⇒ CV ≈ 0.635–0.64 ⇒ need new information (abstracts/topics/citations, pretrained embeddings).

## Day 1b – 2026-11-24 (after enabling network access)
External data: OpenAlex (CC0) via `src/fetch_openalex.py` → 2,827/3,090 papers matched (DOI 1,806; exact title 1,010; fuzzy title 11),
abstracts for 76% of train and test. Citation count is NOT predictive (corr with label −0.04).
Pretrained title embeddings via sentence-transformers (`src/embed.py`).

All numbers: 3-seed CV, test-like pseudo-splits.
| Model | CV F | frac |
|---|---|---|
| day-1 ridge (reference, Public 0.6296) | 0.5957 | 0.65 |
| sparse ridge + OpenAlex abstract/tags/citations (sparseX) | 0.6010 | 0.625 |
| RBF kernel ridge on MiniLM title embedding | 0.6055 | 0.65 |
| kernel ridge, best single embedding (bge-small) | 0.6105 | 0.60 |
| SPECTER title+abstract embedding | 0.587 | 0.70 |
| 0.5 KRR-MiniLM + 0.5 sparseX (file D) | 0.6152 | 0.625 |
| avg of KRR on 6 title embeddings | 0.6170 | 0.65 |
| 0.7 × avg 6 KRR + 0.3 sparseX (file E) | 0.6201 | 0.65 |

Findings: the rating behaves like a topical persona judged from the title (neural / learning / probabilistic /
answer set programming / explainable / knowledge representation ↑; quantum / LTL / games / automata / SMT /
security / proceedings ↓). Abstract embeddings hurt; title semantics carry the signal.
Expected Public for E ≈ 0.6201 + 0.033 ≈ 0.65.

### Public results day 1b
| File | CV F (3 seeds) | Public |
|---|---|---|
| day1_D_krrminilm_sparseX_f0625.csv | 0.6152 | 0.64760 |
| day1_E_ens6emb_sparseX_f0650.csv | 0.6201 | 0.64871 |
Public − CV offset now +0.029…+0.032 (was +0.031…+0.035 on day 1). CV still ranks files correctly.

## Day 2 – 2026-11-25
| Experiment | CV F | Note |
|---|---|---|
| Select by P(y>1) (binary KRR), order by E[gain] | 0.6181 | no gain vs E 0.6201 |
| E + out-of-fold author target-encoding residual | 0.593–0.614 | hurts |
| KRR on bge-large / mxbai-large title embeddings | 0.6077 / 0.6080 | no better than small models |
| Fine-tuned bge-small ("VENUE: title" → rating, MSE, 4 epochs, lr 4e-5), seed-0 folds | 0.6218 | best single model (E on same folds 0.6188) |
| 0.75 E + 0.25 FT (seed-0 folds) | 0.6246 | file F, frac 0.60 |
| 0.50 E + 0.50 FT (seed-0 folds) | 0.6232 | file G, frac 0.625 |
Cutoff curve is flat for frac 0.575–0.675 (±0.003).
Fine-tuning cost on 2 CPU cores: ~210 s per fold, ~260 s per full fit. Test predictions average 3 seeds.
Expected Public for F ≈ 0.655.
Note: `trust_remote_code` models were not used (blocked by policy; not needed for the chosen models).

### Public result day 2
| File | CV F | Public |
|---|---|---|
| day2_F_E075_FT025_f0600.csv | 0.6246 (1 seed) | 0.65509 (predicted 0.655) |
Daily limit is 3 submissions (confirmed by Huy). day2_G not submitted.

## Day 2 (afternoon) – more fine-tuned models (seed-0 folds; E on same folds = 0.6188)
| Model | CV F | frac |
|---|---|---|
| FT bge-small | 0.6218 | 0.60 |
| FT all-MiniLM-L12-v2 | 0.6197 | 0.65 |
| FT e5-small-v2 | 0.6178 | 0.65 |
| avg of 3 FT | 0.6241 | 0.625 |
| 0.6 E + 0.4 avg3FT | 0.6280 (peak at 0.55; 0.6226 at 0.60) | 0.55 |
| 0.5 E + 0.5 avg3FT | 0.6272 (0.6244 at 0.60) | 0.55 |
The 0.55 peak is a single spike (neighbours ≈ 0.6235), so on the plateau the 3-FT blend ≈ file F.
Expected gain is mostly robustness (variance reduction), not level. Candidates for 26/11:
day3_H (0.5E + 0.5 FT3, frac 0.60) and day3_I (0.6E + 0.4 FT3, frac 0.55).

### Public results 26/11
| File | CV F (1 seed) | Public | Public − CV |
|---|---|---|---|
| day2_G_E050_FT050_f0625.csv | 0.6232 | 0.65920 | +0.036 |
| day3_H_E050_FT3_050_f0600.csv | 0.6244 | 0.66243 | +0.038 |
| day3_I_E060_FT3_040_f0550.csv | 0.6280 | 0.66601 | +0.038 |
Leaderboard 26/11 08:57: team "SukaMura" rank 14/33 (0.66601); #10 = 0.66918, #1 = 0.68281.
Public trend: more fine-tune weight and 3 FT models > 1 FT model > none (F 0.655 → G 0.659 → H 0.662);
fewer recommendations (0.55) slightly better. Each step is within ~1 paired sd (0.007) but the direction is consistent.
Offset grew from +0.03 to +0.038, plausibly because full fits average 2–3 seeds while CV used 1 seed.
CV over FT weight w∈[0.4,0.8] is flat (0.624–0.628), FT alone 0.620–0.624.

## Day 3 work (26/11) – more fine-tuned models (seed-0 folds; E on same folds = 0.6188)
| Model | CV F | frac |
|---|---|---|
| FT all-MiniLM-L6-v2 (lr 5e-5) | 0.6207 | 0.65 |
| FT paraphrase-MiniLM-L6-v2 (lr 5e-5) | 0.6189 | 0.575 |
| avg of 5 FT (bge-small, MiniLM-L12, e5-small, MiniLM-L6, paraphrase-MiniLM-L6) | **0.6307** | 0.575 |
| 0.3 E + 0.7 avg5FT | 0.6297 | 0.55 |
| 0.5 E + 0.5 avg5FT | 0.6279 | 0.55 |
FT ensemble keeps improving with more members (1 → 3 → 5 models: 0.622 → 0.624 → 0.631), matching the public trend.
Region frac 0.55–0.575 is consistently best for FT-heavy blends.
Candidates for 27/11: day4_J (0.3E+0.7FT5, 0.55), day4_K (FT5 only, 0.575), day4_L (0.5E+0.5FT5, 0.55).

### Public results 27/11
| File | FT weight | CV F (1 seed) | Public | offset |
|---|---|---|---|---|
| day4_J_E030_FT5_070_f0550.csv | 0.7 | 0.6297 | 0.66355 | +0.034 |
| day4_K_FT5_f0575.csv | 1.0 | 0.6307 | 0.65434 | +0.024 |
| day4_L_E050_FT5_050_f0550.csv | 0.5 | 0.6279 | **0.66675** | +0.039 |
Public peaks at FT weight 0.4–0.5 (I 0.666, L 0.667) and drops for FT-only (K 0.654, −0.012 vs L ≈ 1.7 paired sd).
The 1-seed CV over-rated FT-heavy blends: fine-tuned predictions are high-variance and the 1-seed OOF happened
to favour them. Blending two different model families (KRR on frozen embeddings + sparse ridge vs fine-tuned
encoders) is the robust choice. Public is now on a plateau ≈ 0.662–0.667 for 40–60% FT weight.
Lesson for the report: decisions should rest on multi-seed CV; differences < ~0.007 on Public are noise.

### Public results 28/11
| File | Public |
|---|---|
| day5_M_E050_FT5s3_050_f0550.csv (L recipe, 3 seeds per FT model) | 0.66379 |
| day5_N_E060_FT5s3_040_f0550.csv | 0.66482 |
| day5_O_E050_FT5s3_050_f0575.csv | 0.66265 |
All within 0.004 of L (0.66675) — the plateau is ~0.662–0.667; small variants only move by noise.
Next: a genuinely new model (fine-tuned bge-base) rather than re-weighting.

## 29/11 – last modelling attempts (seed-0 folds unless noted; plateau = mean F over frac 0.525–0.625)
| Experiment | Result | Verdict |
|---|---|---|
| Fine-tuned bge-base (110M, lr 3e-5, 4 epochs; ~11 min/fold on CPU) | alone 0.6185 vs bge-small 0.6199; 0.5E+0.5FT6 0.6266 vs L 0.6263 | no gain — capacity is not the bottleneck |
| Level-2 ridge stacking (positive weights, second CV) over 6 KRR + sparseX + 5 FT | 0.6277 vs fixed 0.5/0.5 0.6258 | +0.002, within noise; learned weights favour FT (~0.63), the same 1-seed bias that made file K fail on Public → not adopted |
| KRR with iclp papers down-weighted (0.5 / 0.2), 3 seeds | 0.6073 / 0.6079 vs 0.6068 | +0.001, noise |
Conclusion: the pipeline is at its ceiling (CV ≈ 0.626, Public ≈ 0.662–0.667). No new submission is justified by evidence.
Final selection proposal: L (0.66675; 50/50, 5 FT, frac 0.55), I (0.66601; 60/40, 3 FT, frac 0.55), H (0.66243; 50/50, 3 FT, frac 0.60) — different weights, FT sets and cutoffs to hedge the private split.
