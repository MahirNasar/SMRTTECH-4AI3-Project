# Diagnostics (VI-6)

What the 32-number player summaries `h` learned, and whether the model avoided the shortcuts.
Produced by `notebooks/05_diagnostics.ipynb`.

**Embeddings used:** `results/first_run/embeddings_baseline.csv` (the M4 integration run, default
config). Rerun on the final M8 seeds before the report.

## Files

| File                      | What it is                                                   |
| ------------------------- | ------------------------------------------------------------ |
| `probes.csv`              | Linear probes: fit on train embeddings, scored on validation |
| `umap_position.png`       | UMAP map of all 1,207 players, coloured by primary position  |
| `umap_x3p_ar_z.png`       | Same map, coloured by career 3-point attempt rate            |
| `umap_first_age.png`      | Same map, coloured by age of first qualified season          |
| `neighbours_examples.csv` | Top-5 neighbours for 12 well-known train/val players         |

## Linear probes

A linear model is fitted from the 32 numbers to a known trait on train players and scored on
validation players. A high score means the trait is clearly present in the summary.

| Trait                | Metric   | Score              | Prototype |
| -------------------- | -------- | ------------------ | --------- |
| 3-point attempt rate | R²       | 0.93               | 0.89      |
| Assist %             | R²       | 0.88               | 0.87      |
| Block %              | R²       | 0.87               | 0.85      |
| Weight               | R²       | 0.67               | 0.60      |
| Position             | accuracy | 0.68 (chance 0.24) | 0.66      |
| First age            | R²       | 0.18               | 0.16      |

**Reading:** style traits (shooting, passing, rim protection) are recovered almost perfectly, so the
summary knows how a player plays. Weight sits in the middle, which is expected because size relates
to role, but it doesn't dominate. If the model had taken the weight shortcut, weight R² would be
near 1.0 and the style traits low. First age is low, so the summary isn't encoding when a career started.

## UMAP maps

- **Position:** point guards sit at one end of the map and centres at the other, with wings in between.
  The summary orders players along a guard-to-big axis without ever being told positions.
- **3PA rate:** a smooth gradient that mostly follows the guard-to-big axis: low 3-point rates in the centre/power-forward lobe,
  high ones on the guard/wing side. It is not just position, though: within the wings, a band of high-volume shooters
  sits apart from slashing wings, and the point-guard lobe has high-rate shooters on its outer edge and low-rate
  playmakers further in. The summary separates shooting style within a position.
- **First age:** mixed throughout, with no clusters or gradient; the few late debuts (age 28+) are scattered across
  every region. This is what we want: the summary isn't organised by when a career started (probe R² 0.18),
  so the season z-scoring and masked pooling are doing their job.

Distances between far-apart clusters in a UMAP plot aren't meaningful; only local structure is.

## Neighbour tables

Top-5 matches by cosine similarity, searching all 1,207 players. Query players are train or
validation only; test players aren't studied before M9 (they can still appear as neighbours).
Examples:

- **Paul Pierce** → Paul George, Jayson Tatum, Kobe Bryant, Kevin Durant, Tracy McGrady
- **Dwight Howard** → Rudy Gobert, DeAndre Jordan, Tyson Chandler, Evan Mobley, Anthony Randolph
- **Ben Wallace** → Nic Claxton, Kwame Brown, Willie Cauley-Stein, Precious Achiuwa, Lou Amundson
- **Steve Nash** → Mo Williams, José Calderón, Greivis Vásquez, Deron Williams, Jameer Nelson

These are an eye test, not an evaluation; the BPM hidden-clue test (VI-5) is the actual score.

## Ablation probes: what each training setup put into the summary

`python scripts/run_probes.py --runs "outputs/ablations_final/*_s*" --out results/diagnostics/probes_ablations`
→ `probes_ablations.csv` (mean and std over seeds) and `probes_ablations_runs.csv` (every run).
The 12 shortcut-ablation models (`results/ablations/`, final config: lr 3e-4, 400 epochs), 3 seeds each, fully trained (`last.pt`),
embedded with the halves method and each run's own views config (so `career_only` never sees a chart).
The same probes as above, plus the 10 career **shot-zone** features from the shared processed data
(share of attempts and efficiency at the rim, in the paint, mid-range, corner 3, above-the-break 3). Probes fit on train, scored on validation; no BPM.

| Trait (R² unless noted) | default | career_only (no chart) | identical_chart | no_controls |
|---|---|---|---|---|
| Weight | 0.68 | 0.69 | 0.60 | **0.90** |
| 3-point attempt rate | 0.93 | 0.92 | 0.86 | 0.81 |
| Assist % | 0.90 | 0.88 | 0.81 | 0.77 |
| Block % | 0.87 | 0.87 | 0.86 | 0.77 |
| Position (accuracy, chance 0.24) | 0.66 | 0.68 | 0.67 | 0.71 |
| First age | 0.19 | 0.17 | 0.20 | 0.19 |
| Rim share | **0.84** | 0.77 | 0.81 | 0.76 |
| Mid-range share | **0.53** | 0.40 | 0.44 | 0.37 |
| Above-the-break 3 share | 0.89 | 0.87 | 0.82 | 0.75 |
| Paint efficiency | 0.42 | **0.24** | 0.51 | 0.52 |
| Mid-range efficiency | 0.39 | **0.24** | 0.43 | 0.42 |

(Full table with all 16 targets and standard deviations: `probes_ablations.csv`.)

**1. The shot chart adds shot-profile information the stats can't supply.** Default minus `career_only`, seed by seed:
mid-range share +0.06 / +0.15 / +0.18, paint efficiency +0.13 / +0.22 / +0.17, mid-range efficiency +0.08 / +0.21 / +0.15,
rim share +0.05 / +0.07 / +0.10. 9 of the 10 zone targets are higher in every seed (the exception, rim efficiency, is higher on average). Style traits the stats grid
already holds (3-point rate, assists, blocks) are about equal. This answers the question the ablation table left
open (`results/ablations/`, point 4): two-halves accuracy can't credit the chart because validation half B never has it,
but the summary clearly carries it. Whether this makes the comparisons *better* is for the M9 BPM test.

**2. `no_controls` shows the shortcut signature the guide predicted.** Weight R² jumps to 0.90 (+0.22 over default, every seed)
and position accuracy rises, while every style trait drops (3-point rate −0.12, assists −0.12, blocks −0.09, every seed).
Without the controls, the model identifies players by body size and listed position instead of how they play.

**3. Showing the same chart to both views makes the summary memorise it.** The two runs that do this (`identical_chart`,
`no_controls`) have the highest zone-efficiency probes (paint 0.51–0.52, mid-range 0.42–0.43, against 0.42 / 0.39 for default)
while their style traits fall: matching by the chart alone is enough, so the summary stores chart detail at the expense of
the season-by-season stats. The default's random chart dropout keeps the chart as supporting evidence instead.

**4. First age stays low (0.17–0.20) in every setup**: no model organises players by when their career started.

## Still to do (after M8)

- Rerun the probes, UMAP maps and neighbour tables on the 5 final seeds (`results/final/`).
- Seed stability: how many of each player's top-5 are shared across the 5 final seeds.
