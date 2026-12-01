"""M9 evaluation on a FAKE world (its own player_splits, BPM and stats files in a temp folder).
No test reads the real hidden_clue_bpm.csv or scores the real test split."""
import json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
from nbacnn.data import POS_COLS
from nbacnn.evaluate import final_evaluation

N, AGES = 60, range(22, 28)
IDS = [f"p{i:02d}" for i in range(N)]
LEVEL = np.linspace(-6, 6, N)                     # each fake player's BPM level; neighbours in level = similar BPM

def fake_world(root):
    rng = np.random.default_rng(0)
    split = ["train"] * 36 + ["val"] * 12 + ["test"] * 12
    order = rng.permutation(N)
    splits = pd.DataFrame({"player_id": [IDS[i] for i in order], "split": split})
    (root / "cnn").mkdir(parents=True)
    splits.to_csv(root / "player_splits.csv", index=False)
    pd.DataFrame([(p, a, LEVEL[i] + rng.normal(0, 0.5)) for i, p in enumerate(IDS) for a in AGES],
                 columns=["player_id", "age", "bpm"]).to_csv(root / "hidden_clue_bpm.csv", index=False)
    rows = []
    for i, p in enumerate(IDS):
        pos = POS_COLS[min(4, i * 5 // N)]           # position follows level, so same-position beats random
        for a in AGES:
            rows.append({"player_id": p, "age": a, **{c: float(c == pos) for c in POS_COLS},
                         "mp_scaled": 0.6, "played_mask": 1.0})
    st = pd.DataFrame(rows)
    for s in ("train", "val", "test"):
        st[st.player_id.isin(splits.player_id[splits.split == s])].to_csv(root / "cnn" / f"cnn_stats_{s}.csv", index=False)
    return root

def neighbours(good, seed):
    rng = np.random.default_rng(seed); rows = []
    for i, q in enumerate(IDS):
        if good:                                      # the 5 closest levels, lightly shuffled per seed
            near = np.argsort(np.abs(LEVEL - LEVEL[i]) + rng.normal(0, 0.05, N))
            picks = [j for j in near if j != i][:5]
        else:
            picks = rng.choice([j for j in range(N) if j != i], 5, replace=False)
        rows += [(q, r + 1, IDS[j], round(0.9 - 0.1 * r, 2)) for r, j in enumerate(picks)]
    return pd.DataFrame(rows, columns=["query_id", "rank", "neighbour_id", "similarity"])

def models():
    m = {f"cnn_seed{s}": neighbours(True, s) for s in range(5)}
    m["ensemble"], m["knn"] = neighbours(True, 99), neighbours(False, 7)
    return m

def test_good_model_beats_random_knn_and_baselines(tmp_path):
    summary, per_q = final_evaluation(models(), fake_world(tmp_path), split="test", n_boot=500)
    assert summary["n_queries"] == 12 and len(per_q) == 12
    s, c, p = summary["scores"], summary["cnn_main"], summary["paired"]
    assert s["cnn_seed0"]["mean"] < s["same_position"]["mean"] < s["random"]["mean"]
    assert abs(c["mean"] - np.mean([per_q[f"cnn_seed{i}"].mean() for i in range(5)])) < 1e-9 and c["std"] > 0
    assert p["cnn_seed_mean - random"]["ci_hi"] < 0 and p["ensemble - knn"]["ci_hi"] < 0
    assert summary["cnn_vs_knn"]["seeds_ci_below_0"] == 5 and summary["cnn_vs_knn"]["seeds_ci_above_0"] == 0
    assert np.allclose(per_q.cnn_seed_mean, per_q[[f"cnn_seed{i}" for i in range(5)]].mean(axis=1))
    assert s["knn"]["coverage"] == 1.0                # every fake pair shares ages

def test_format_problems_stop_before_any_bpm_is_read(tmp_path):
    world = fake_world(tmp_path)
    (world / "hidden_clue_bpm.csv").unlink()           # if BPM were read first, this would be FileNotFoundError
    bad = models(); bad["knn"] = bad["knn"].drop(index=0)
    with pytest.raises(ValueError, match="knn"):
        final_evaluation(bad, world, split="test")

def run_cli(*args):
    return subprocess.run([sys.executable, "scripts/final_evaluation.py", *args], capture_output=True, text=True)

def write_inputs(tmp_path):
    world = fake_world(tmp_path / "data"); final = tmp_path / "final"; final.mkdir()
    for name, nb in models().items():
        path = tmp_path / "knn.csv" if name == "knn" else final / (f"neighbours_{name.replace('cnn_', '')}.csv")
        nb.to_csv(path, index=False)
    return ["--data_dir", str(world), "--final_dir", str(final), "--knn", str(tmp_path / "knn.csv"),
            "--out_dir", str(tmp_path / "out")]

def test_cli_needs_final_runs_once_and_records_provenance(tmp_path):
    args = write_inputs(tmp_path)
    r = run_cli(*args)
    assert r.returncode != 0 and "--final" in r.stderr and not (tmp_path / "out").exists()
    r = run_cli(*args, "--final")
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "out" / "test_results.json").read_text())
    assert set(res["provenance"]["inputs_sha256"]) == {f"cnn_seed{s}" for s in range(5)} | {"ensemble", "knn"}
    assert len(pd.read_csv(tmp_path / "out" / "test_per_query.csv")) == 12
    assert (tmp_path / "out" / "test_scores.png").stat().st_size > 10_000
    again = run_cli(*args, "--final")
    assert again.returncode != 0 and "already exists" in again.stderr
    stamp = (tmp_path / "out" / "test_results.json").stat().st_mtime
    redraw = run_cli(*args, "--plot_only")                       # redraws the figure, never re-scores
    assert redraw.returncode == 0 and "nothing re-scored" in redraw.stdout and (tmp_path / "out" / "test_results.json").stat().st_mtime == stamp
