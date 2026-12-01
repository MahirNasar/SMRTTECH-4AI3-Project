# M8: final training, 5 seeds (MA-7)

Date 2026-11-29, Apple M2, MPS, torch 2.14.1. Config chosen in M6 (`results/study/README.md`), saved here as `config.yaml`:
lr 3e-4, 400 epochs (warmup 5, cosine to 0), batch 128, τ 0.1, weight decay 1e-4, early stopping off, all shortcut
controls on (`chart_mode: drop_one`), embedding method `halves`. Only the seed differs between runs.

```bash
for s in 0 1 2 3 4; do caffeinate -dims python scripts/train.py --live none --set seed=$s run_name=final_s$s; done
python scripts/collect_final.py
for s in 0 1 2 3 4; do python scripts/export_embeddings.py --checkpoint results/final/last_seed$s.pt --tag seed$s --out_dir results/final; done
```

## Results (shortcut-free validation two-halves, 181 players; random top-1 ≈ 0.006; no BPM used)

| Seed | Val top-1 | Val top-5 | Val loss (norm.) | Train top-1 | Max loss gap | Target 0.65 first reached | Alarms |
|---|---|---|---|---|---|---|---|
| 0 | 0.724 | 0.890 | 0.283 | 0.895 | 0.040 | epoch 59 | none |
| 1 | 0.746 | 0.912 | 0.282 | 0.912 | 0.026 | epoch 35 | none |
| 2 | 0.696 | 0.884 | 0.301 | 0.851 | 0.056 | epoch 90 | none |
| 3 | 0.724 | 0.901 | 0.274 | 0.901 | 0.024 | epoch 64 | none |
| 4 | 0.707 | 0.862 | 0.300 | 0.818 | 0.041 | epoch 54 | none |
| **Mean ± std** | **0.719 ± 0.019** | 0.890 ± 0.019 | 0.288 ± 0.012 | 0.875 ± 0.040 | 0.037 | | |

- Every seed clears the 0.65 target; the stretch target 0.75 is not reached (best seed 0.746).
- No GAP or too-good alarm in any seed (largest validation − train loss gap 0.056, against the 0.30 alarm).
- Training is deterministic on MPS: seeds 0–2 reproduce the M6 study's `lr0.0003_ep400` runs exactly (every metric, every epoch), so the study's choice was made on these same models.
- Compared with the prototype (0.71 / 0.70 / 0.62) and the M4 baseline (0.72, 1 seed), the final config is about as good on average and more consistent across seeds.

## Files

| File | What it is |
|---|---|
| `last_seed{0..4}.pt` | Final checkpoints (the model after epoch 400, ~79 KB each). **`last.pt`, not `best.pt`**: the study selected on last-epoch top-1, so this is the model it measured. Each one, reloaded, reproduces its logged val top-1 exactly. |
| `config.yaml` | The shared run config. `scripts/export_embeddings.py` reads it automatically for any checkpoint in this folder. |
| `training_summary.csv` | The table above. |
| `runs/seed{s}/` | Each run's `metrics.csv` (every epoch) and `summary.json`. |
| `embeddings_seed{s}.csv` | 1,207 × 34: `player_id, split, e0 … e31` (halves method). |
| `neighbours_seed{s}.csv` | Top-5 for all 1,207 players in the shared format (`docs/NEIGHBOURS_FORMAT.md`); each passes `scripts/evaluate.py --check_only`. |

## Ensemble (decided 2026-11-30, before any test-set evaluation)
Seed stability (`results/diagnostics/README.md`) showed that two seeds share only about 2 of each player's 5 neighbours,
so an ensemble is added as **one extra row**. Each player's summary is the renormalized mean of the 5 seeds' unit-length
summaries (`python scripts/make_ensemble.py`, `src/nbacnn/embed.py: ensemble`).

| File | What it is |
|---|---|
| `embeddings_ensemble.csv` | 1,207 × 34 ensemble summaries |
| `neighbours_ensemble.csv` | Top-5 from the ensemble, shared format (passes `--check_only`) |
| `ensemble.json` | For reference only: ensemble validation two-halves top-1 **0.740** (per-seed mean 0.719) |

The ensemble was decided on stability grounds and was not tuned. No BPM has been used for anything.

## M9 evaluation plan (fixed before the test split is scored)
Run once, on the **test** split, with `--final`:
1. **Main CNN result:** each of `neighbours_seed{0..4}.csv` scored separately, reported as **mean ± std over the 5 seeds**.
2. **Extra row:** `neighbours_ensemble.csv`.
3. **KNN:** `../knn/results/neighbours.csv`.
4. **Baselines:** random and same-position (the evaluator's built-in baselines, 20 draws each).
5. **Paired comparisons** on the same test players with bootstrap 95% CIs: CNN − KNN (per seed, and summarised over seeds), ensemble − KNN, each model − random, each model − same-position.

Nothing is changed after the test scores are seen.

**Exact definitions** (`src/nbacnn/evaluate.py: final_evaluation`, committed before the run):
- Score per test player = mean |BPM difference| to their 5 neighbours at the ages both played (lower is better);
  model score = mean over test players, with a bootstrap 95% CI (2,000 resamples of players).
- Main CNN result = mean ± std (n − 1) of the 5 per-seed scores.
- CNN − KNN "summarised over seeds" is reported two ways: (a) the mean ± std of the 5 per-seed paired differences,
  plus how many seeds' CIs lie entirely below or above 0; (b) `cnn_seed_mean − knn`, where `cnn_seed_mean` is each
  test player's score averaged over the 5 seeds, with a paired bootstrap CI.
- Every input file is format-checked against all 1,207 players **before** any BPM is read.

**Command (run once):** `python scripts/final_evaluation.py --final` → `test_eval/test_results.json` (all numbers,
plus provenance: commit and SHA-256 of every input file), `test_eval/test_per_query.csv`, `test_eval/test_scores.png`.
The script refuses to run without `--final` and refuses to run again once `test_results.json` exists.
`--plot_only` redraws the figure from the saved results without re-scoring.
