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

def final_evaluation(models, data_dir="data/processed", split="test", k=5, draws=20, n_boot=2000):
    """The M9 evaluation plan (results/final/README.md), fixed before the test split is scored.

    models: {name: neighbours DataFrame}. CNN seeds are the names starting with "cnn_seed"; "ensemble" and "knn"
    are the other two models. Every file is format-checked against all players BEFORE any BPM is read.
    Score per query = mean |BPM gap| to its k neighbours at shared ages (lower = better).
    Returns (summary dict, per_query DataFrame):
      scores        mean + bootstrap 95% CI and coverage for every model, both baselines and cnn_seed_mean
      cnn_main      the main CNN result: mean ± std (ddof 1) over seeds of each seed's mean score
      paired        mean difference (row - reference) on the same queries, bootstrap 95% CI; negative = row better.
                    Rows: each seed, cnn_seed_mean, ensemble, knn vs random and same_position; each seed,
                    cnn_seed_mean and ensemble vs knn.
      cnn_vs_knn    summary over seeds: mean ± std of the 5 per-seed differences, and how many seeds' CIs lie
                    entirely below / above 0
    cnn_seed_mean is, for each query, the average of the 5 seeds' scores (the seed-averaged CNN)."""
    splits = pd.read_csv(Path(data_dir) / "player_splits.csv")
    pool = splits.player_id.tolist()
    for name, nb in models.items():
        try:
            check_neighbours(nb, pool, k)
        except ValueError as e:
            raise ValueError(f"{name}: {e}") from None
    seeds = [m for m in models if m.startswith("cnn_seed")]
    assert seeds and "knn" in models, "need the CNN seeds and the KNN"
    queries = splits.loc[splits.split == split, "player_id"].tolist()
    bpm, pos = bpm_table(data_dir), primary_position(data_dir)       # first BPM read: after every format check

    per_q = pd.DataFrame(index=pd.Index(queries, name="query_id"))
    coverage = {}
    for name, nb in models.items():
        s = score_neighbours(nb[nb.query_id.isin(queries)], bpm)
        per_q[name], coverage[name] = s.score, float(s.coverage.mean())
    per_q["cnn_seed_mean"] = per_q[seeds].mean(axis=1)
    per_q["random"] = baseline_scores(queries, pool, bpm, draws=draws, k=k)
    per_q["same_position"] = baseline_scores(queries, pool, bpm, groups=pos, draws=draws, k=k)

    def ci(x):
        m, lo, hi = bootstrap_ci(x, n_boot)
        return {"mean": m, "ci_lo": lo, "ci_hi": hi, "n": int(pd.Series(x).notna().sum())}

    def paired(a, b):
        m, lo, hi = compare(per_q[a], per_q[b], n_boot)
        return {"mean_diff": m, "ci_lo": lo, "ci_hi": hi, "n": int((per_q[a] - per_q[b]).notna().sum())}

    scores = {c: {**ci(per_q[c]), "coverage": coverage.get(c)} for c in per_q.columns}
    seed_means = [float(per_q[s].mean()) for s in seeds]
    rows = seeds + ["cnn_seed_mean"] + [m for m in ("ensemble", "knn") if m in models]
    pairs = {f"{r} - {ref}": paired(r, ref) for ref in ("random", "same_position") for r in rows}
    vs_knn = [r for r in rows if r != "knn"]
    pairs.update({f"{r} - knn": paired(r, "knn") for r in vs_knn})
    seed_diffs = [pairs[f"{s} - knn"] for s in seeds]
    summary = {
        "split": split, "n_queries": len(queries), "k": k, "baseline_draws": draws, "bootstrap_resamples": n_boot,
        "lower_is_better": True, "scores": scores,
        "cnn_main": {"seeds": seeds, "per_seed_mean": seed_means,
                     "mean": float(np.mean(seed_means)), "std": float(np.std(seed_means, ddof=1))},
        "paired": pairs,
        "cnn_vs_knn": {"per_seed_mean_diff": [d["mean_diff"] for d in seed_diffs],
                       "mean": float(np.mean([d["mean_diff"] for d in seed_diffs])),
                       "std": float(np.std([d["mean_diff"] for d in seed_diffs], ddof=1)),
                       "seeds_ci_below_0": sum(d["ci_hi"] < 0 for d in seed_diffs),
                       "seeds_ci_above_0": sum(d["ci_lo"] > 0 for d in seed_diffs)},
    }
    return summary, per_q


def plot_final(summary, out_path):
    """Dot-and-interval chart of the M9 scores (lower is better), one row per model, bootstrap 95% CIs.
    Colour = model family (CNN blue, KNN orange, baselines grey); every row is also named on the axis."""
    import matplotlib.pyplot as plt
    s, c = summary["scores"], summary["cnn_main"]
    BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666", "#e7e7e7"
    rows = [("cnn_seed_mean", f"CNN, mean of {len(c['seeds'])} seeds (main)", BLUE, "o", 9, True),
            *[(sd, f"CNN seed {sd.replace('cnn_seed', '')}", BLUE, "o", 6, True) for sd in c["seeds"]],
            ("ensemble", "CNN ensemble (extra row)", BLUE, "o", 9, False),
            ("knn", "KNN", ORANGE, "o", 9, True),
            ("same_position", "Same-position baseline", GREY, "s", 8, True),
            ("random", "Random baseline", GREY, "s", 8, True)]
    rows = [r for r in rows if r[0] in s]
    gaps = {"ensemble": 0.4, "knn": 0.4, "same_position": 0.4}        # space between model families
    y, ys = 0.0, []
    for key, *_ in rows:
        y += gaps.get(key, 0) + 1; ys.append(-y)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.6), dpi=150)
    for yy, (key, label, col, mk, ms, filled) in zip(ys, rows):
        m, lo, hi = s[key]["mean"], s[key]["ci_lo"], s[key]["ci_hi"]
        ax.plot([lo, hi], [yy, yy], color=col, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(m, yy, mk, ms=ms, color=col, mfc=col if filled else "white", mec=col, mew=1.8, zorder=3)
        if key not in c["seeds"]:                                      # selective value labels, in text ink
            text = f"{c['mean']:.2f} ± {c['std']:.2f} (seeds)" if key == "cnn_seed_mean" else f"{m:.2f}"
            ax.text(hi, yy, f"  {text}", va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_yticks(ys, [r[1] for r in rows], fontsize=9, color=INK)
    ax.set_xlabel("mean |BPM difference| to the top-5 neighbours at shared ages  (lower is better)",
                  fontsize=9, color=INK2)
    ax.set_title(f"BPM hidden-clue test, {summary['split']} split ({summary['n_queries']} players), 95% bootstrap CIs",
                 fontsize=10.5, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(axis="x", colors=INK2, labelsize=8.5); ax.tick_params(axis="y", length=0)
    lo_all, hi_all = min(s[r[0]]["ci_lo"] for r in rows), max(s[r[0]]["ci_hi"] for r in rows)
    span = hi_all - lo_all                                             # dot plot: fit the data, no zero baseline
    ax.set_xlim(lo_all - 0.06 * span, hi_all + 0.30 * span)           # right margin for the value labels
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, marker="o", lw=1.6, label="CNN"),
               Line2D([], [], color=ORANGE, marker="o", lw=1.6, label="KNN"),
               Line2D([], [], color=GREY, marker="s", lw=1.6, label="Baselines")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False,
              fontsize=8.5, labelcolor=INK)
    fig.tight_layout(); fig.savefig(out_path, facecolor="white"); plt.close(fig)
