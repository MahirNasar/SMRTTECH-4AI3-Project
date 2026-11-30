"""Seed stability of the final comparisons (VI-6): do models trained with different seeds give the same top-5?
   python scripts/seed_stability.py
   Uses only embeddings and neighbour files (no BPM). Named examples are train/validation players only."""
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nbacnn.diagnostics import seed_stability, table_overlap, top_k_index, _unit

p = argparse.ArgumentParser()
p.add_argument("--final_dir", default="results/final")
p.add_argument("--knn", default="../knn/results/neighbours.csv")
p.add_argument("--data_dir", default="../data/processed")
p.add_argument("--out_dir", default="results/diagnostics")
a = p.parse_args()
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

emb_files = sorted(glob.glob(f"{a.final_dir}/embeddings_seed*.csv"))
embs = [pd.read_csv(f) for f in emb_files]
nbs = [pd.read_csv(f.replace("embeddings_", "neighbours_")) for f in emb_files]
ids = list(embs[0].player_id)
for e, nb, f in zip(embs, nbs, emb_files):                       # the analysis must match the shipped files
    t = top_k_index(_unit(e, ids), 5)
    mine = {ids[i]: {ids[j] for j in t[i]} for i in range(len(ids))}
    shipped = nb.groupby("query_id").neighbour_id.apply(set)
    agree = np.mean([mine[q] == shipped[q] for q in ids])
    assert agree > 0.99, f"{f}: recomputed top-5 matches the neighbours file for only {agree:.1%} of players"

per_player, per_pair = seed_stability(embs, k=5, loose=20)
P, k = len(ids), 5
chance = k * k / (P - 1)

splits = pd.read_csv(f"{a.data_dir}/player_splits.csv").set_index("player_id").split
stats = pd.concat([pd.read_csv(f"{a.data_dir}/cnn/cnn_stats_{s}.csv", usecols=["player_id", "played_mask"])
                   for s in ("train", "val", "test")])
per_player["seasons"] = per_player.player_id.map(stats.groupby("player_id").played_mask.sum()).astype(int)
per_player["split"] = per_player.player_id.map(splits)
names = pd.concat([pd.read_csv(f"{a.data_dir}/knn/knn_{s}.csv", usecols=["player_id", "player"])
                   for s in ("train", "val", "test")]).set_index("player_id").player
per_player.insert(1, "player", per_player.player_id.map(names))

bins = pd.cut(per_player.seasons, [1, 3, 5, 8, 12, 23], labels=["2-3", "4-5", "6-8", "9-12", "13-23"])
by_career = per_player.groupby(bins, observed=True).agg(players=("overlap", "size"), overlap=("overlap", "mean"),
                                                         in_top20=("in_top_loose", "mean"), consensus=("consensus", "mean"))
knn = pd.read_csv(a.knn) if Path(a.knn).exists() else None
cnn_knn = [table_overlap(nb, knn) for nb in nbs] if knn is not None else []

summary = {
    "seeds": len(embs), "players": P, "k": k,
    "mean_overlap_of_5": round(float(per_player.overlap.mean()), 3),
    "chance_overlap_of_5": round(chance, 3),
    "share_identical_lists_per_pair": round(float(per_pair.identical_lists.mean()), 3),
    "share_players_overlap_ge_3": round(float((per_player.overlap >= 3).mean()), 3),
    "share_players_overlap_le_1": round(float((per_player.overlap <= 1).mean()), 3),
    "top5_found_in_other_seed_top20": round(float(per_player.in_top_loose.mean()), 3),
    "mean_consensus_neighbours_majority_of_seeds": round(float(per_player.consensus.mean()), 3),
    "similarity_correlation_between_seeds": [round(float(per_pair.sim_corr.min()), 3), round(float(per_pair.sim_corr.max()), 3)],
    "overlap_spearman_with_career_length": round(float(per_player[["overlap", "seasons"]].corr("spearman").iloc[0, 1]), 3),
    "cnn_seed_vs_knn_overlap_of_5": [round(x, 3) for x in cnn_knn],
}
per_player.round(3).to_csv(out / "seed_stability_players.csv", index=False)
per_pair.round(4).to_csv(out / "seed_stability_pairs.csv", index=False)
by_career.round(3).to_csv(out / "seed_stability_by_career.csv")
json.dump(summary, open(out / "seed_stability.json", "w"), indent=2)

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(per_player.overlap, bins=np.arange(-0.05, 5.1, 0.2), color="#4c72b0", edgecolor="white")   # values step by 0.1
ax.axvline(per_player.overlap.mean(), color="k", ls="--", label=f"mean {per_player.overlap.mean():.2f}")
ax.axvline(chance, color="grey", ls=":", label=f"chance {chance:.2f}")
ax.set(xlabel="shared top-5 neighbours between two seeds (mean over 10 seed pairs)", ylabel="players",
       title=f"Seed stability of the top-5 ({len(embs)} final seeds, {P} players)")
ax.legend(); fig.tight_layout(); fig.savefig(out / "seed_stability.png", dpi=150); plt.close(fig)

print(json.dumps(summary, indent=2)); print(by_career.round(2).to_string()); print(per_pair.round(3).to_string(index=False))
