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
- **3PA rate:** TODO: describe what you see (e.g. is there a smooth gradient, and does it line up with position?)
- **First age:** TODO: describe what you see. It should look mixed, with no clear clusters. If it
  separated by first age, the season z-scoring wouldn't be doing its job.

Distances between far-apart clusters in a UMAP plot aren't meaningful; only local structure is.

## Neighbour tables

Top-5 matches by cosine similarity, searching all 1,207 players. Query players are train or
validation only; test players aren't studied before M9 (they can still appear as neighbours).
Examples:

- **Paul Pierce** → Paul George, Jayson Tatum, Kobe Bryant, Kevin Durant, Tracy McGrady
- **Dwight Howard** → Rudy Gobert, DeAndre Jordan, Tyson Chandler, Evan Mobley, Andre Randolph
- **Ben Wallace** → Nic Claxton, Kwame Brown, Willie Cauley-Stein, Precious Achiuwa, Lonnie Amundsen
- **Steve Nash** → Mo Williams, José Calderón, Greivis Vasquez, Deron Williams, Jameer Nelson

These are an eye test, not an evaluation; the BPM hidden-clue test (VI-5) is the actual score.

## Still to do

- Probes on the `career_only` and `no_controls` ablation embeddings, to compare with the default.
- Seed stability across the 5 final seeds (after M8).
