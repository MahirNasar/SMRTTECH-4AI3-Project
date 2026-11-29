"""Evaluator tests on small hand-built BPM tables: no test reads hidden_clue_bpm.csv."""
import subprocess, sys
import numpy as np, pandas as pd, pytest
from nbacnn.evaluate import (pair_gap, score_neighbours, random_neighbours, baseline_scores, bootstrap_ci, compare,
                             check_neighbours)

BPM = {"a": {20: 1.0, 21: 3.0}, "b": {21: 0.0, 22: 5.0}, "c": {30: 2.0}, "d": {20: -1.0, 21: 1.0}}

def test_pair_gap_uses_shared_ages_only():
    assert pair_gap(BPM, "a", "b") == 3.0                      # only age 21 is shared: |3 - 0|
    assert pair_gap(BPM, "a", "d") == 2.0                      # ages 20 and 21: (2 + 2) / 2
    assert pair_gap(BPM, "a", "c") is None                     # no shared ages

def test_score_skips_pairs_without_shared_ages_and_reports_coverage():
    nb = pd.DataFrame({"query_id": ["a", "a", "a"], "neighbour_id": ["b", "c", "d"]})
    s = score_neighbours(nb, BPM).loc["a"]
    assert s.score == 2.5 and s.coverage == pytest.approx(2 / 3)

def test_identical_curves_score_zero():
    bpm = {"x": {20: 1.0, 21: 2.0}, "y": {20: 1.0, 21: 2.0}}
    assert score_neighbours(pd.DataFrame({"query_id": ["x"], "neighbour_id": ["y"]}), bpm).score["x"] == 0

def test_random_neighbours_never_self_and_respect_groups():
    pool = [f"p{i}" for i in range(40)]
    groups = {p: i % 2 for i, p in enumerate(pool)}
    nb = random_neighbours(pool[:10], pool, k=5, seed=1, groups=groups)
    assert len(nb) == 50 and not (nb.query_id == nb.neighbour_id).any()
    assert (nb.query_id.map(groups) == nb.neighbour_id.map(groups)).all()
    assert not nb.duplicated(["query_id", "neighbour_id"]).any()
    assert nb.equals(random_neighbours(pool[:10], pool, k=5, seed=1, groups=groups))   # reproducible

def test_baseline_averages_draws():
    pool = [f"p{i}" for i in range(30)]
    bpm = {p: {20: float(i)} for i, p in enumerate(pool)}
    s = baseline_scores(pool[:5], pool, bpm, draws=4)
    assert len(s) == 5 and s.notna().all() and (s > 0).all()

def test_bootstrap_ci_brackets_the_mean_and_compare_sign():
    x = np.random.default_rng(0).normal(3, 1, 400)
    m, lo, hi = bootstrap_ci(x)
    assert lo < m < hi and abs(m - 3) < 0.2
    better = pd.Series(x - 1, index=range(400)); worse = pd.Series(x, index=range(400))
    d, lo, hi = compare(better, worse)                         # model 1 lower = better -> negative difference
    assert d == pytest.approx(-1) and hi < 0

IDS = [f"p{i}" for i in range(8)]

def good_file(k=5):
    rows = [(q, r + 1, IDS[(i + r + 1) % len(IDS)], 0.9 - 0.1 * r) for i, q in enumerate(IDS) for r in range(k)]
    return pd.DataFrame(rows, columns=["query_id", "rank", "neighbour_id", "similarity"])

def test_check_neighbours_accepts_a_valid_file():
    check_neighbours(good_file(), IDS)

@pytest.mark.parametrize("breakage, message", [
    (lambda nb: nb[nb.query_id != "p3"], "players missing"),
    (lambda nb: nb.drop(index=0), "exactly 5 rows"),
    (lambda nb: nb.assign(neighbour_id=np.where(nb.index == 0, nb.query_id, nb.neighbour_id)), "own neighbour"),
    (lambda nb: nb.assign(neighbour_id=np.where(nb.index == 0, "zzz", nb.neighbour_id)), "unknown ids"),
    (lambda nb: nb.assign(rank=np.where(nb.index == 0, 7, nb["rank"])), "ranks 1..5"),
    (lambda nb: nb.assign(similarity=np.where(nb.index == 4, 0.99, nb.similarity)), "increasing"),
    (lambda nb: nb.drop(columns="similarity"), "missing columns"),
])
def test_check_neighbours_rejects_broken_files(breakage, message):
    with pytest.raises(ValueError, match=message):
        check_neighbours(breakage(good_file()), IDS)

def run_cli(*args):
    return subprocess.run([sys.executable, "scripts/evaluate.py", *args], capture_output=True, text=True)

def test_cli_refuses_test_split_without_final():
    r = run_cli("--neighbours", "does_not_matter.csv", "--split", "test")
    assert r.returncode != 0 and "--final" in r.stderr

def test_cli_check_only_accepts_the_committed_cnn_file():
    r = run_cli("--neighbours", "results/first_run/neighbours_baseline.csv", "--check_only")
    assert r.returncode == 0 and "format OK (1207 players x 5 neighbours)" in r.stdout
