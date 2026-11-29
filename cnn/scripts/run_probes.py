"""Linear probes for several trained checkpoints (VI-6), e.g. the shortcut ablations.
   python scripts/run_probes.py --runs "outputs/ablations_final/*_s*" --out results/diagnostics/probes_ablations
   Each run folder needs config.yaml and the checkpoint; runs are grouped by name without the _s<seed> suffix.
   Probes are fit on train players and scored on validation players. No BPM is read."""
import argparse, glob, re
from pathlib import Path
import pandas as pd, torch
from nbacnn.config import load_config
from nbacnn.data import load_split
from nbacnn.model import PlayerEncoder
from nbacnn.embed import embed_all
from nbacnn.diagnostics import player_traits, zone_traits, probe_table, BASE_TARGETS, ZONE_COLS

p = argparse.ArgumentParser()
p.add_argument("--runs", required=True, help="glob of run folders")
p.add_argument("--checkpoint", default="last.pt", help="last.pt = the fully trained model (see results/ablations)")
p.add_argument("--data_dir", default="../data/processed")
p.add_argument("--out", required=True, help="output prefix: writes <out>_runs.csv and <out>.csv")
a = p.parse_args()

runs = sorted(d for d in glob.glob(a.runs) if (Path(d) / a.checkpoint).exists())
assert runs, f"no run folders with {a.checkpoint} match {a.runs}"
splits = {s: load_split(s, a.data_dir) for s in ("train", "val")}
traits = player_traits(a.data_dir).join(zone_traits(a.data_dir))
targets = BASE_TARGETS + ZONE_COLS
rows = []
for d in runs:
    cfg = load_config(Path(d) / "config.yaml")
    model = PlayerEncoder(**cfg["model"])
    model.load_state_dict(torch.load(Path(d) / a.checkpoint, map_location="cpu"))
    emb = embed_all(model, splits, cfg["views"], cfg.get("embed", {}).get("method", "halves"))
    t = probe_table(emb, traits, targets)
    name = Path(d).name
    t.insert(0, "seed", int(re.search(r"_s(\d+)$", name).group(1)))
    t.insert(0, "run", re.sub(r"_s\d+$", "", name))
    rows.append(t)
    print(f"{name}: done", flush=True)
per_run = pd.concat(rows, ignore_index=True)
order = list(dict.fromkeys(per_run.run))
summary = (per_run.groupby(["target", "run"], sort=False).score.agg(["mean", "std"]).round(3)
           .unstack("run").swaplevel(axis=1).reindex(columns=order, level=0))
summary.columns = [f"{r}_{s}" for r, s in summary.columns]
summary = summary.reindex(targets)
summary.insert(0, "metric", per_run.groupby("target").metric.first().reindex(targets))
summary.insert(1, "chance", per_run.groupby("target").chance.mean().round(3).reindex(targets))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
per_run.round(4).to_csv(f"{a.out}_runs.csv", index=False)
summary.to_csv(f"{a.out}.csv")
print(summary.to_string())
