"""Ensemble of the final seeds (decided 2026-11-30, before M9: an extra row next to the per-seed mean ± std).
   python scripts/make_ensemble.py
   Each player's summary = normalize(mean over seeds of that seed's unit-length h); neighbours by cosine as usual.
   Also prints the ensemble's shortcut-free validation two-halves top-1 for reference. No BPM is read."""
import argparse, glob, json
from pathlib import Path
import pandas as pd, torch
import torch.nn.functional as F
from nbacnn.config import load_config
from nbacnn.data import load_split
from nbacnn.model import PlayerEncoder
from nbacnn.views import make_views
from nbacnn.embed import ensemble, top_k

p = argparse.ArgumentParser()
p.add_argument("--final_dir", default="results/final")
a = p.parse_args()
d = Path(a.final_dir)
emb_files = sorted(glob.glob(str(d / "embeddings_seed*.csv")))
assert len(emb_files) == 5, emb_files
emb = ensemble([pd.read_csv(f) for f in emb_files])
nb = top_k(emb, emb.player_id.tolist(), k=5)
emb.to_csv(d / "embeddings_ensemble.csv", index=False)
nb.to_csv(d / "neighbours_ensemble.csv", index=False)

# Reference only (not used to choose anything): two-halves top-1 when each half is the seed-averaged summary.
cfg = load_config(d / "config.yaml")
va = load_split("val", cfg["data_dir"])
A, B = make_views(va, cfg["views"], train=False)
ha, hb, per_seed = 0, 0, []
with torch.no_grad():
    for ck in sorted(glob.glob(str(d / "last_seed*.pt"))):
        m = PlayerEncoder(**cfg["model"]); m.load_state_dict(torch.load(ck, map_location="cpu")); m.eval()
        a_, b_ = m(*A)[0], m(*B)[0]
        ha, hb = ha + a_, hb + b_
        s = a_ @ b_.T; per_seed.append(((s >= s.diag()[:, None]).sum(1) == 1).float().mean().item())
s = F.normalize(ha, dim=1) @ F.normalize(hb, dim=1).T
top1 = ((s >= s.diag()[:, None]).sum(1) == 1).float().mean().item()
info = {"seeds": [Path(f).name for f in emb_files], "players": len(emb),
        "val_two_halves_top1_ensemble": round(top1, 4), "val_two_halves_top1_per_seed": [round(x, 4) for x in per_seed]}
json.dump(info, open(d / "ensemble.json", "w"), indent=2)
print(json.dumps(info, indent=2))
