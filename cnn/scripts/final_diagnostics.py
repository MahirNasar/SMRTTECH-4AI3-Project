"""Probes and UMAP maps for the final models (VI-6 rerun after M8).
   python scripts/final_diagnostics.py
   Probes: each of the 5 final seeds (mean ± std) and the ensemble; fit on train players, scored on validation.
   UMAP: the ensemble summaries (the most stable single picture; one seed's lists are one draw). No BPM is read."""
import argparse, glob
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
from nbacnn.diagnostics import player_traits, zone_traits, probe_table, umap_map, BASE_TARGETS, ZONE_COLS

p = argparse.ArgumentParser()
p.add_argument("--final_dir", default="results/final")
p.add_argument("--data_dir", default="../data/processed")
p.add_argument("--out_dir", default="results/diagnostics")
a = p.parse_args()
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
traits = player_traits(a.data_dir).join(zone_traits(a.data_dir))
targets = BASE_TARGETS + ZONE_COLS

rows = []
for f in sorted(glob.glob(f"{a.final_dir}/embeddings_seed*.csv")):
    t = probe_table(pd.read_csv(f), traits, targets)
    t.insert(0, "model", Path(f).stem.replace("embeddings_", ""))
    rows.append(t)
ens = pd.read_csv(f"{a.final_dir}/embeddings_ensemble.csv")
t = probe_table(ens, traits, targets); t.insert(0, "model", "ensemble"); rows.append(t)
runs = pd.concat(rows, ignore_index=True)
seeds = runs[runs.model != "ensemble"]
summary = pd.DataFrame({
    "metric": seeds.groupby("target", sort=False).metric.first(),
    "chance": seeds.groupby("target", sort=False).chance.mean(),
    "seeds_mean": seeds.groupby("target", sort=False).score.mean(),
    "seeds_std": seeds.groupby("target", sort=False).score.std(),
    "ensemble": runs[runs.model == "ensemble"].set_index("target").score,
}).reindex(targets).round(3)
m4 = Path(a.out_dir) / "m4_baseline" / "probes.csv"
if m4.exists():
    summary["m4_baseline"] = pd.read_csv(m4).set_index("target").score.reindex(targets)
runs.round(4).to_csv(out / "probes_final_runs.csv", index=False)
summary.to_csv(out / "probes_final.csv")
print(summary.to_string())

for c in ["position", "x3p_ar_z", "first_age"]:
    umap_map(ens, traits, c, out / f"umap_{c}.png", label=" of the final 5-seed ensemble")
    print("saved", out / f"umap_{c}.png")
