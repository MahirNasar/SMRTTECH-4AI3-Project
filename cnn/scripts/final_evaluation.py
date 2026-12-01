"""M9: the one-time BPM hidden-clue evaluation on the TEST split (plan: results/final/README.md).
   python scripts/final_evaluation.py --final
Scores the 5 CNN seeds (main result: mean ± std), the 5-seed ensemble (extra row), the KNN, and the random and
same-position baselines, with bootstrap 95% CIs and paired comparisons (src/nbacnn/evaluate.py: final_evaluation).
Refuses to run without --final, and refuses to run again once results exist: the test split is scored once.
   python scripts/final_evaluation.py --plot_only    # redraw the figure from the saved results"""
import argparse, datetime, hashlib, json, subprocess, sys
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
from nbacnn.evaluate import final_evaluation, plot_final

p = argparse.ArgumentParser()
p.add_argument("--final", action="store_true", help="required: this scores the test split, once")
p.add_argument("--final_dir", default="results/final", help="folder with neighbours_seed*.csv and neighbours_ensemble.csv")
p.add_argument("--knn", default="../knn/results/neighbours.csv")
p.add_argument("--data_dir", default="../data/processed")
p.add_argument("--out_dir", default="results/final/test_eval")
p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
p.add_argument("--plot_only", action="store_true", help="redraw test_scores.png from saved results; scores nothing")
a = p.parse_args()
out = Path(a.out_dir)
if a.plot_only:
    plot_final(json.load(open(out / "test_results.json")), out / "test_scores.png")
    print(f"redrew {out / 'test_scores.png'} from the saved results (nothing re-scored)")
    sys.exit(0)
if not a.final:
    sys.exit("This scores the TEST split and runs once (roadmap M9). Re-run with --final when you mean it.")
if (out / "test_results.json").exists():
    sys.exit(f"{out / 'test_results.json'} already exists: the test split has been scored. It is not re-run.")

files = {f"cnn_seed{s}": Path(a.final_dir) / f"neighbours_seed{s}.csv" for s in a.seeds}
files["ensemble"] = Path(a.final_dir) / "neighbours_ensemble.csv"
files["knn"] = Path(a.knn)
missing = [str(f) for f in files.values() if not f.exists()]
if missing:
    sys.exit(f"missing input files: {missing}")
models = {name: pd.read_csv(f) for name, f in files.items()}
try:
    summary, per_query = final_evaluation(models, a.data_dir, split="test")
except ValueError as e:                                    # a format problem: nothing has been scored
    sys.exit(f"format check failed, nothing scored:\n{e}")

def git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None
summary["provenance"] = {
    "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "git_commit": git("rev-parse", "HEAD"),
    "git_dirty": bool(git("status", "--porcelain", "--", ".", "../knn")),
    "inputs_sha256": {name: hashlib.sha256(f.read_bytes()).hexdigest() for name, f in files.items()},
}
out.mkdir(parents=True, exist_ok=True)
per_query.to_csv(out / "test_per_query.csv")
with open(out / "test_results.json", "w") as f:            # written last: its existence is the run-once lock
    json.dump(summary, f, indent=2)

s, c = summary["scores"], summary["cnn_main"]
order = [*c["seeds"], "cnn_seed_mean", "ensemble", "knn", "same_position", "random"]
table = pd.DataFrame([{"model": m, "score": s[m]["mean"], "ci_lo": s[m]["ci_lo"], "ci_hi": s[m]["ci_hi"],
                       "coverage": s[m]["coverage"], "n": s[m]["n"]} for m in order])
print(f"TEST split, {summary['n_queries']} players; score = mean |BPM gap| to the top-5 (lower is better)\n")
print(table.round(3).to_string(index=False))
print(f"\nCNN (main result): {c['mean']:.3f} ± {c['std']:.3f} over {len(c['seeds'])} seeds")
for k, v in summary["paired"].items():
    print(f"  {k:28s} {v['mean_diff']:+.3f}  [{v['ci_lo']:+.3f}, {v['ci_hi']:+.3f}]")
k = summary["cnn_vs_knn"]
print(f"\nCNN - KNN over seeds: {k['mean']:+.3f} ± {k['std']:.3f}; CI below 0 in {k['seeds_ci_below_0']} seeds, "
      f"above 0 in {k['seeds_ci_above_0']} seeds")
plot_final(summary, out / "test_scores.png")                 # after saving: a plotting error loses nothing
print(f"\nsaved {out / 'test_results.json'}, {out / 'test_per_query.csv'} and {out / 'test_scores.png'}")
