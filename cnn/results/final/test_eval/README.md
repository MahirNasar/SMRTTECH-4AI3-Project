# M9: BPM hidden-clue test on the test split (run once)

`python scripts/final_evaluation.py --final`, run once on 2026-11-30 at commit `e7842fa` (clean tree), following the plan
fixed beforehand in `../README.md`. Input file SHA-256s are in `test_results.json → provenance`. These numbers are
final: nothing is changed to improve them.

**Score** per test player = mean |BPM difference| to their 5 neighbours at the ages both played; model score = mean over
the 182 test players. **Lower is better.** 95% CIs are bootstrap over players (2,000 resamples).

![scores](test_scores.png)

## Scores

| Model | Score | 95% CI | Pair coverage |
|---|---|---|---|
| **CNN, 5 seeds (main result)** | **2.00 ± 0.10** (mean ± std over seeds) | | 0.86–0.88 |
| CNN seed 0 / 1 / 2 / 3 / 4 | 2.03 / 1.90 / 2.16 / 1.98 / 1.93 | | |
| CNN ensemble (extra row) | 1.99 | 1.88–2.10 | 0.88 |
| KNN | 2.10 | 2.00–2.21 | 0.93 |
| Same-position baseline | 2.74 | 2.61–2.89 | |
| Random baseline | 2.77 | 2.64–2.91 | |

## Paired comparisons (same 182 players; negative = first model better)

| Comparison | Difference | 95% CI |
|---|---|---|
| CNN seed-average − random | −0.77 | −0.87 to −0.67 |
| KNN − random | −0.68 | −0.79 to −0.56 |
| CNN seed-average − same-position | −0.74 | −0.85 to −0.64 |
| KNN − same-position | −0.65 | −0.76 to −0.53 |
| **CNN seed-average − KNN** | **−0.10** | **−0.18 to −0.01** |
| CNN ensemble − KNN | −0.11 | −0.21 to −0.01 |
| CNN seed 0 / 1 / 2 / 3 / 4 − KNN | −0.07 / −0.19 / +0.06 / −0.11 / −0.17 | CI below 0 for seeds 1, 3, 4; includes 0 for seeds 0, 2 |
| CNN − KNN, over seeds | −0.09 ± 0.10 (mean ± std) | 3 of 5 seeds clearly better, 0 clearly worse |

Every comparison is in `test_results.json → paired`; every player's score is in `test_per_query.csv`.

## What it shows

1. **Both models find meaningful comparisons.** Neither ever saw BPM, yet both models' matches have BPM-by-age curves
   much closer to the query player's than random players do: −0.77 for the CNN and −0.68 for the KNN.
2. **Position alone says almost nothing about BPM.** The same-position baseline (2.74) is barely better than random (2.77),
   so both models go well beyond the obvious fan shortcut.
3. **The CNN is better than the KNN on average, by a small margin.** The seed-averaged CNN's matches are about
   **0.10 BPM closer** than the KNN's (5% of the KNN's score; CI −0.18 to −0.01), and the ensemble gives the same
   answer (−0.11, CI −0.21 to −0.01). Both CIs exclude 0, but only just. Measured as improvement over random, the CNN
   gains about 14% more than the KNN (0.77 vs 0.68).
4. **The advantage depends on the seed.** Three of the five CNN seeds beat the KNN clearly, two are statistically tied,
   and one (seed 2) is slightly worse on average. The spread across seeds (std 0.10) is as large as the CNN–KNN gap, so
   the result holds for the CNN as a method (averaged over seeds) but not for every individually trained model. This
   matches the seed-stability finding that a single seed's top-5 is one draw from a fairly wide neighbourhood
   (`../../diagnostics/README.md`).

**Answer to the research question:** yes, modestly. On average, the contrastive CNN's comparisons match players with more
similar BPM careers than the KNN's, and the difference is statistically distinguishable from zero for the seed-averaged
CNN and the ensemble. The margin is small relative to how much both models improve on the baselines, and it varies by seed.

## Caveats

- **Coverage differs.** A neighbour pair is only scored if the two players share at least one qualified age. The CNN's
  pairs overlap in age less often (86–88% of pairs) than the KNN's (93%), probably because the KNN uses debut age as a
  feature while the CNN is built to ignore career timing (masked pooling). The CNN is therefore scored on somewhat fewer
  pairs, and the direction of any resulting bias is unknown. A coverage-matched comparison could only be an exploratory,
  clearly labelled follow-up; it would not replace the result above.
- **BPM isn't fully independent of the inputs.** It is computed from box-score stats, so the hidden clue isn't a fully
  separate measure; the baselines and the head-to-head comparison put the numbers in context.
- **Test players are a sample of 182.** The CIs reflect that, and they are wide relative to the CNN–KNN gap.
