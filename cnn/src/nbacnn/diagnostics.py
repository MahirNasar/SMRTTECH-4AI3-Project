"""What did the summaries learn? UMAP map, linear probes, and neighbour tables."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from .data import STAT_COLS

def player_traits(data_dir="data/processed"):
    """Career-average traits per player (minutes-weighted over qualified seasons) + primary position + first age."""
    st = pd.concat([pd.read_csv(Path(data_dir) / "cnn" / f"cnn_stats_{s}.csv") for s in ("train", "val", "test")])
    st = st[st.played_mask == 1]
    w = st.mp_scaled
    avg = st[STAT_COLS].mul(w, axis=0).groupby(st.player_id).sum().div(w.groupby(st.player_id).sum(), axis=0)
    pos = st[["pos_PG", "pos_SG", "pos_SF", "pos_PF", "pos_C"]].mul(w, axis=0).groupby(st.player_id).sum()
    avg["position"] = pos.idxmax(axis=1).str.replace("pos_", "")
    avg["first_age"] = st.groupby("player_id").age.min()
    return avg

ZONE_COLS = [f"zone_{kind}_{z}" for kind in ("share", "eff") for z in ("ra", "paint", "mid", "corner3", "atb3")]
BASE_TARGETS = ["weight_z", "x3p_ar_z", "blk_percent_z", "ast_percent_z", "position", "first_age"]

def zone_traits(data_dir="data/processed"):
    """Career shot-zone profile per player (share of attempts and efficiency in 5 zones), from the shared
    processed data. Descriptive only (no BPM): used to test whether h carries shot-chart information."""
    frames = [pd.read_csv(Path(data_dir) / "knn" / f"knn_{s}.csv", usecols=["player_id"] + ZONE_COLS)
              for s in ("train", "val", "test")]
    return pd.concat(frames).set_index("player_id")

def probe_table(emb, traits, targets):
    """One probe per target -> DataFrame (target, metric, score, chance)."""
    return pd.DataFrame([probe(emb, traits, t) for t in targets])

def probe(emb, traits, target):
    """Fit a simple linear model on TRAIN embeddings, score on VAL. High score = h contains that information."""
    cols = [c for c in emb.columns if c.startswith("e") and c[1:].isdigit()]
    df = emb.set_index("player_id").join(traits[[target]])
    tr, va = df[df.split == "train"], df[df.split == "val"]
    if not pd.api.types.is_numeric_dtype(df[target]):       # categorical -> accuracy
        m = LogisticRegression(max_iter=2000).fit(tr[cols], tr[target])
        chance = va[target].value_counts(normalize=True).max()
        return {"target": target, "metric": "accuracy", "score": accuracy_score(va[target], m.predict(va[cols])),
                "chance": chance}
    m = Ridge(alpha=1.0).fit(tr[cols], tr[target])          # numeric -> R^2 (0 = no information, 1 = perfect)
    return {"target": target, "metric": "R2", "score": r2_score(va[target], m.predict(va[cols])), "chance": 0.0}

def _unit(emb, ids):
    """Embedding rows in the order of ids, L2-normalized (numpy)."""
    cols = [c for c in emb.columns if c.startswith("e") and c[1:].isdigit()]
    E = emb.set_index("player_id").loc[ids, cols].to_numpy(np.float64)
    return E / np.linalg.norm(E, axis=1, keepdims=True)

def top_k_index(E, k):
    """(P, k) indices of each row's k most cosine-similar other rows, best first (E unit-length)."""
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, idx, 1), axis=1)
    return np.take_along_axis(idx, order, 1)

def seed_stability(embs, k=5, loose=20):
    """How much do models trained with different seeds agree on each player's top-k?
    embs: list of embedding DataFrames (same players). Returns (per_player, per_pair) DataFrames:
      overlap      mean |top-k(a) ∩ top-k(b)| over seed pairs (k = identical lists; chance ≈ k²/(P-1))
      in_top_loose mean fraction of seed a's top-k found in seed b's top-`loose` (rank shuffles vs real changes)
      consensus    number of players in the top-k of a majority of seeds
      sim_corr     (per pair) Pearson correlation of all pairwise cosine similarities between the two seeds"""
    ids = list(embs[0].player_id)
    Es = [_unit(e, ids) for e in embs]
    tops = [top_k_index(E, k) for E in Es]
    wide = [top_k_index(E, loose) for E in Es]
    P, n = len(ids), len(embs)
    sets = [[set(t[i]) for i in range(P)] for t in tops]
    wsets = [[set(w[i]) for i in range(P)] for w in wide]
    pairs = [(a, b) for a in range(n) for b in range(n) if a < b]
    ov = np.array([[len(sets[a][i] & sets[b][i]) for i in range(P)] for a, b in pairs])          # (pairs, P)
    loose_hit = np.array([[len(sets[a][i] & wsets[b][i]) / k for i in range(P)]
                          for a in range(n) for b in range(n) if a != b])
    counts = [np.bincount(np.concatenate([t[i] for t in tops]), minlength=P) for i in range(P)]
    consensus = np.array([(c > n / 2).sum() for c in counts])
    off = ~np.eye(P, dtype=bool)
    sims = [(E @ E.T)[off] for E in Es]
    per_pair = pd.DataFrame([dict(seed_a=a, seed_b=b, overlap=ov[j].mean(), identical_lists=(ov[j] == k).mean(),
                                  sim_corr=np.corrcoef(sims[a], sims[b])[0, 1]) for j, (a, b) in enumerate(pairs)])
    per_player = pd.DataFrame({"player_id": ids, "overlap": ov.mean(0), "in_top_loose": loose_hit.mean(0),
                               "consensus": consensus})
    return per_player, per_pair

def table_overlap(nb_a, nb_b):
    """Mean number of shared neighbours per query between two neighbours tables (e.g. CNN vs KNN)."""
    a, b = nb_a.groupby("query_id").neighbour_id.apply(set), nb_b.groupby("query_id").neighbour_id.apply(set)
    return float(np.mean([len(a[q] & b[q]) for q in a.index]))

def umap_map(emb, traits, color_by, out_path, seed=0, label=""):
    import umap, matplotlib.pyplot as plt
    cols = [c for c in emb.columns if c.startswith("e") and c[1:].isdigit()]
    xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(emb[cols].to_numpy())
    c = emb.player_id.map(traits[color_by])
    fig, ax = plt.subplots(figsize=(7, 6))
    if not pd.api.types.is_numeric_dtype(c):
        for lab in sorted(c.dropna().unique()):
            k = (c == lab).to_numpy(); ax.scatter(xy[k, 0], xy[k, 1], s=8, label=lab)
        ax.legend(markerscale=2)
    else:
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=c, s=8, cmap="viridis"); fig.colorbar(sc, label=color_by)
    title = f"Player summaries{label} (UMAP)\ncoloured by {color_by}" if label else f"Player summaries (UMAP), coloured by {color_by}"
    ax.set(title=title, xticks=[], yticks=[])
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    return xy