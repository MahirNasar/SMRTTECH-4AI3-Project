"""BPM hidden-clue test: do a player's 5 matches have similar BPM at the same ages?"""
from pathlib import Path
import numpy as np, pandas as pd
from .data import POS_COLS

def bpm_table(data_dir="data/processed"):
    """{player_id: {age: bpm}} for qualified seasons. The ONLY place hidden_clue_bpm.csv is read."""
    clue = pd.read_csv(Path(data_dir) / "hidden_clue_bpm.csv")
    return {pid: dict(zip(g.age, g.bpm)) for pid, g in clue.groupby("player_id")}

def primary_position(data_dir="data/processed"):
    """Each player's main position: minutes-weighted over his qualified seasons."""
    frames = [pd.read_csv(Path(data_dir) / "cnn" / f"cnn_stats_{s}.csv") for s in ("train", "val", "test")]
    st = pd.concat(frames)
    w = st.mp_scaled * st.played_mask
    pos = st[POS_COLS].mul(w, axis=0).groupby(st.player_id).sum()
    return pos.idxmax(axis=1).str.replace("pos_", "").to_dict()

def pair_gap(bpm, a, b):
    """Mean |BPM_a - BPM_b| over ages both players had a qualified season; None if no shared ages."""
    shared = bpm[a].keys() & bpm[b].keys()
    return float(np.mean([abs(bpm[a][x] - bpm[b][x]) for x in shared])) if shared else None

def score_neighbours(nb, bpm):
    """nb: DataFrame with query_id, neighbour_id. Returns one row per query: score (lower = better), coverage."""
    nb = nb.assign(gap=[pair_gap(bpm, q, n) for q, n in zip(nb.query_id, nb.neighbour_id)])
    g = nb.groupby("query_id").gap
    return pd.DataFrame({"score": g.mean(), "coverage": g.apply(lambda x: x.notna().mean())})

def random_neighbours(query_ids, pool_ids, k=5, seed=0, groups=None):
    """Baseline: k random players (optionally from the same group, e.g. position), never the query."""
    rng = np.random.default_rng(seed); rows = []
    pool = np.array(pool_ids)
    for q in query_ids:
        cand = pool[(pool != q) & (np.array([groups[p] == groups[q] for p in pool]) if groups else (pool != q))]
        rows += [(q, r + 1, n) for r, n in enumerate(rng.choice(cand, size=k, replace=False))]
    return pd.DataFrame(rows, columns=["query_id", "rank", "neighbour_id"])

def baseline_scores(query_ids, pool_ids, bpm, groups=None, draws=20, k=5):
    """Average the random baseline over several draws so it isn't one lucky/unlucky sample."""
    runs = [score_neighbours(random_neighbours(query_ids, pool_ids, k, seed=d, groups=groups), bpm).score
            for d in range(draws)]
    return pd.concat(runs, axis=1).mean(axis=1)

def bootstrap_ci(x, n=2000, seed=0):
    """Mean and 95% confidence interval by resampling queries."""
    rng = np.random.default_rng(seed); x = np.asarray(pd.Series(x).dropna())
    means = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def compare(model_scores, baseline, n=2000, seed=0):
    """Paired comparison on the same queries: mean(model - baseline) with 95% CI. Negative = model better."""
    d = (model_scores - baseline).dropna()
    return bootstrap_ci(d, n, seed)