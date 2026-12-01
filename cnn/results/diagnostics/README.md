# Diagnostics (VI-6)

What the 32-number player summaries `h` learned, and whether the model avoided the shortcuts.
**Models:** the 5 final seeds and their ensemble (`results/final/`, M8: lr 3e-4, 400 epochs, all shortcut controls).
Probes and UMAP maps: `python scripts/final_diagnostics.py`. Seed stability: `python scripts/seed_stability.py`.
The earlier versions made from the M4 checkpoint (with `notebooks/05_diagnostics.ipynb`) are kept in `m4_baseline/` for comparison.

## Files

| File | What it is |
| --- | --- |
| `probes_final.csv` | Linear probes on the final models: mean ± std over the 5 seeds, the ensemble, and the M4 checkpoint |
| `probes_final_runs.csv` | The same probes for every seed and the ensemble |
| `umap_position.png` | UMAP map of all 1,207 players (final ensemble), coloured by primary position |
| `umap_x3p_ar_z.png` | Same map, coloured by career 3-point attempt rate |
| `umap_first_age.png` | Same map, coloured by age of first qualified season |
| `seed_stability*` | Seed stability of the final top-5 lists (section below) |
| `probes_ablations*.csv` | Probes for the shortcut-ablation models (section below) |
| `m4_baseline/` | Probes, UMAP maps and 12-player neighbour table from the M4 checkpoint |

## Linear probes (final models)

A linear model is fitted from the 32 numbers to a known trait on train players and scored on validation players.
A high score means the trait is clearly present in the summary. No BPM is used.

| Trait | Metric | Final, 5 seeds (mean ± std) | Final ensemble | M4 checkpoint | Prototype |
| --- | --- | --- | --- | --- | --- |
| 3-point attempt rate | R² | 0.92 ± 0.02 | 0.95 | 0.93 | 0.89 |
| Assist % | R² | 0.90 ± 0.01 | 0.89 | 0.88 | 0.87 |
| Block % | R² | 0.85 ± 0.05 | 0.90 | 0.87 | 0.85 |
| Weight | R² | 0.68 ± 0.01 | 0.70 | 0.67 | 0.60 |
| Position | accuracy (chance 0.24) | 0.67 ± 0.01 | 0.69 | 0.68 | 0.66 |
| First age | R² | 0.19 ± 0.01 | 0.21 | 0.18 | 0.16 |
| Rim share | R² | 0.85 ± 0.01 | 0.85 | | |
| Mid-range share | R² | 0.54 ± 0.05 | 0.58 | | |
| Above-the-break 3 share | R² | 0.88 ± 0.01 | 0.91 | | |
| Mid-range efficiency | R² | 0.40 ± 0.02 | 0.43 | | |

(All 16 targets, including the other shot-zone shares and efficiencies: `probes_final.csv`.)

**Reading:** style traits (shooting, passing, rim protection) are recovered almost perfectly, so the summary knows how
a player plays, and the shot-zone profile is clearly present too. Weight sits in the middle, as expected because size
relates to role, but it doesn't dominate: if the model had taken the weight shortcut, weight R² would be near 1.0
and the style traits low (that is what the `no_controls` ablation looks like, below). First age stays low, so the
summary isn't organised by when a career started. The final models are on a par with the single M4 checkpoint (every
difference is within the seed spread) and match or beat the prototype on every style trait. The ensemble scores at least
as high as the seed average on 12 of the 16 traits (the exceptions are three zone efficiencies and assists).

## UMAP maps (final ensemble)

The maps use the ensemble summaries, the most stable single picture of the final model (one seed's map is one draw;
see Seed stability below).

- **Position:** a clean guard-to-big ordering. Centres and power forwards share one lobe, wings (SF, then SG) run
  along the arch in the middle, and point guards form their own island at the other end. The summary orders players
  by role without ever being told positions as a target.
- **3PA rate:** low in the centre/power-forward lobe and high at the top of the wing arch and the top of the
  point-guard island. Within both the wings and the point guards there is a clear top-to-bottom gradient from
  high-volume shooters to players who rarely shoot threes, so the summary separates shooting style within a position.
- **First age:** mixed throughout, with no clusters or gradient; the few late debuts (age 28+) are scattered across
  every region. The summary isn't organised by when a career started (probe R² 0.19), so the season z-scoring and
  masked pooling are doing their job.

Distances between far-apart clusters in a UMAP plot aren't meaningful; only local structure is.

## Neighbour tables

For the final models, the table under **Seed stability** (below) lists the neighbours that most of the 5 seeds agree on
for 10 well-known train/validation players. The earlier single-checkpoint table (M4) is in `m4_baseline/neighbours_examples.csv`,
for example:

- **Paul Pierce** → Paul George, Jayson Tatum, Kobe Bryant, Kevin Durant, Tracy McGrady
- **Dwight Howard** → Rudy Gobert, DeAndre Jordan, Tyson Chandler, Evan Mobley, Anthony Randolph
- **Ben Wallace** → Nic Claxton, Kwame Brown, Willie Cauley-Stein, Precious Achiuwa, Lou Amundson
- **Steve Nash** → Mo Williams, José Calderón, Greivis Vásquez, Deron Williams, Jameer Nelson

Test players aren't used as query players before M9 (they can still appear as neighbours). These are an eye test, not
an evaluation; the BPM hidden-clue test is the actual score.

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

## Seed stability (final models, M8)

`python scripts/seed_stability.py` → `seed_stability.json` (headline numbers), `seed_stability_players.csv` (every player),
`seed_stability_pairs.csv` (every seed pair), `seed_stability_by_career.csv`, `seed_stability.png`.
The 5 final models (`results/final/`, identical except for the seed), all 1,207 players. Embeddings and neighbour files only; no BPM.

| Measure | Value |
|---|---|
| Shared top-5 neighbours between two seeds (mean over players and the 10 seed pairs) | **2.04 of 5** (chance 0.02) |
| Seed pairs giving the identical top-5 list | 0.5% of players |
| Players sharing ≥ 3 of 5 on average / ≤ 1 of 5 | 9% / 6% |
| One seed's top-5 found in another seed's **top-20** | **76%** |
| Neighbours that a majority of seeds (3+ of 5) put in the top-5 | **3.2 per player** |
| Correlation of all pairwise similarities between two seeds | 0.79–0.91 |
| Shared top-5 by career length (2–3 seasons → 13+ seasons) | 1.97 → 2.20 |
| For context: one CNN seed's top-5 vs the KNN's top-5 | 0.87–0.94 of 5 |

**Reading.** The exact top-5 list depends substantially on the seed: two models trained the same way agree on about
2 of 5 neighbours. That's about 100 times chance, and the disagreement is mostly reshuffling among close candidates
rather than different answers. Three-quarters of one seed's top-5 sit in another seed's top-20 (out of 1,206 candidates),
the overall similarity structure correlates at 0.79–0.91, and about 3 neighbours per player are agreed by a majority of
seeds. Longer careers are slightly more stable. Each seed's lists are still much closer to the other seeds than to KNN's
(2.0 vs 0.9 shared).

Majority neighbours (in the top-5 of at least 3 of the 5 seeds; train/validation players only):

| Player | Shared top-5 between seeds | Neighbours in 3+ of 5 seeds |
|---|---|---|
| Stephen Curry | 3.3 | Kyrie Irving 5/5, Damian Lillard 5/5, Ray Allen 5/5 |
| Tim Duncan | 3.4 | Anthony Davis 5/5, Pau Gasol 5/5, Elton Brand 5/5, Evan Mobley 3/5 |
| LeBron James | 3.0 | Luka Dončić 5/5, Tracy McGrady 5/5, Russell Westbrook 4/5, Dwyane Wade 3/5 |
| Dwight Howard | 2.7 | Rudy Gobert 5/5, Jarrett Allen 5/5, DeAndre Jordan 3/5, Jamaal Magloire 3/5 |
| Paul Pierce | 2.4 | Jayson Tatum 5/5, Paul George 4/5, James Harden 3/5, Kobe Bryant 3/5 |
| Steve Nash | 2.3 | José Calderón 5/5, Deron Williams 4/5, Greivis Vásquez 3/5, J.J. Barea 3/5 |
| Dirk Nowitzki | 2.2 | Kevin Durant 5/5, Lauri Markkanen 4/5 |
| Kawhi Leonard | 2.2 | Tracy McGrady 5/5, Rudy Gay 4/5 |
| Nikola Jokić | 2.1 | Luka Dončić 4/5, Domantas Sabonis 4/5, LeBron James 3/5, Russell Westbrook 3/5 |
| Ben Wallace | 0.9 | Kwame Brown 3/5, Anderson Varejão 3/5 (18 different players across the 5 seeds) |

**Consequence for M9.** Any single seed's top-5 is one draw from a fairly wide neighbourhood, so M9 has to report the
CNN as mean ± std over the 5 seeds (as planned), and single-seed examples in the report should be labelled as such.
An ensemble (averaging the 5 seeds' summaries before searching) would give one more stable list. Whether to use one
must be decided **before** M9, and not by looking at BPM.

## Status
Complete for the final models (probes, UMAP maps, seed stability, majority-neighbour tables). Nothing left before M9.