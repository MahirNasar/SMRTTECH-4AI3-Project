"""Score a neighbours file on the BPM hidden-clue test.
   python scripts/evaluate.py --neighbours results/final/neighbours_seed0.csv --split val
   Test split only with --final, once, together (roadmap M9)."""
import argparse, json, sys
import pandas as pd
from nbacnn.evaluate import bpm_table, primary_position, score_neighbours, baseline_scores, bootstrap_ci, compare

p = argparse.ArgumentParser()
p.add_argument("--neighbours", required=True, help="CSV with query_id, rank, neighbour_id (CNN or KNN)")
p.add_argument("--split", choices=["val", "test"], default="val")
p.add_argument("--data_dir", default="../data/processed")
p.add_argument("--final", action="store_true", help="required for the one-time test evaluation")
p.add_argument("--out", default=None)
a = p.parse_args()
if a.split == "test" and not a.final:
    sys.exit("Test evaluation runs once, together, with --final (roadmap M9).")

splits = pd.read_csv(f"{a.data_dir}/player_splits.csv")
queries = splits.loc[splits.split == a.split, "player_id"].tolist()
pool = splits.player_id.tolist()
nb = pd.read_csv(a.neighbours)
nb = nb[nb.query_id.isin(queries)]
assert set(nb.query_id) == set(queries), "neighbours file is missing some query players"
assert not (nb.query_id == nb.neighbour_id).any(), "a player was returned as his own neighbour"

bpm, pos = bpm_table(a.data_dir), primary_position(a.data_dir)
model = score_neighbours(nb, bpm)
rand = baseline_scores(queries, pool, bpm)
same_pos = baseline_scores(queries, pool, bpm, groups=pos)
res = {
    "split": a.split, "n_queries": len(queries), "coverage": float(model.coverage.mean()),
    "model": bootstrap_ci(model.score), "random": bootstrap_ci(rand), "same_position": bootstrap_ci(same_pos),
    "model_minus_random": compare(model.score, rand), "model_minus_same_position": compare(model.score, same_pos),
}
print(json.dumps(res, indent=2))
if a.out:
    json.dump(res, open(a.out, "w"), indent=2)