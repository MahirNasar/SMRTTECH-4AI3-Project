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

NB_COLS = ["query_id", "rank", "neighbour_id", "similarity"]

def check_neighbours(nb, player_ids, k=5):
    """Check a neighbours table against the shared format (docs/NEIGHBOURS_FORMAT.md); raise ValueError
    listing every problem. player_ids: all 1,207 players (player_splits.csv). Reads no BPM."""
    problems = []
    missing_cols = [c for c in NB_COLS if c not in nb.columns]
    if missing_cols:
        raise ValueError(f"missing columns {missing_cols}; expected {NB_COLS}")
    ids = set(player_ids)
    if set(nb.query_id) != ids:
        problems.append(f"query_id: {len(ids - set(nb.query_id))} players missing, "
                        f"{len(set(nb.query_id) - ids)} unknown ids (every one of the {len(ids)} players must be a query)")
    if not set(nb.neighbour_id) <= ids:
        problems.append(f"neighbour_id: {len(set(nb.neighbour_id) - ids)} unknown ids")
    sizes = nb.groupby("query_id").size()
    if (sizes != k).any():
        problems.append(f"{int((sizes != k).sum())} queries do not have exactly {k} rows")
    ranks = nb.groupby("query_id")["rank"].apply(lambda r: sorted(r.tolist()) == list(range(1, k + 1)))
    if not ranks.all():
        problems.append(f"{int((~ranks).sum())} queries do not have ranks 1..{k}")
    if (nb.query_id == nb.neighbour_id).any():
        problems.append(f"{int((nb.query_id == nb.neighbour_id).sum())} rows return the player as his own neighbour")
    if nb.duplicated(["query_id", "neighbour_id"]).any():
        problems.append(f"{int(nb.duplicated(['query_id', 'neighbour_id']).sum())} repeated (query, neighbour) pairs")
    if not pd.api.types.is_numeric_dtype(nb.similarity) or nb.similarity.isna().any():
        problems.append("similarity must be numeric with no missing values")
    else:
        rising = nb.sort_values(["query_id", "rank"]).groupby("query_id").similarity.apply(
            lambda s: bool((s.diff().dropna() > 1e-9).any()))
        if rising.any():
            problems.append(f"{int(rising.sum())} queries have similarity increasing with rank")
    if problems:
        raise ValueError("neighbours file does not match the shared format:\n  - " + "\n  - ".join(problems))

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