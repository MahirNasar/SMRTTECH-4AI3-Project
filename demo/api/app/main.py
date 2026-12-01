"""Demo API: pick a player, get the frozen CNN's and the KNN's top-5, plus BPM hidden-clue metrics for both.
   uvicorn app.main:app --port 8000        (env: DATA_DIR, MODEL_DIR)"""
import os, time
from contextlib import asynccontextmanager
from typing import Literal
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from .store import Store, CNN_MODELS

STORE: Store | None = None

@asynccontextmanager
async def lifespan(app):
    global STORE
    STORE = Store(os.environ.get("DATA_DIR", "/data"), os.environ.get("MODEL_DIR", "/app/model"))
    print(f"ready: {len(STORE.ids)} players, CNN bank in {STORE.embed_seconds}s, "
          f"self-check {'OK' if STORE.self_check_ok else 'FAILED'} (max diff {max(STORE.self_check.values()):.1e})", flush=True)
    yield

app = FastAPI(title="NBA player comparison demo: CNN vs KNN", lifespan=lifespan)

@app.get("/api/health")
def health():
    s = STORE
    return {"status": "ok" if s.self_check_ok else "degraded", "players": len(s.ids),
            "cnn_self_check_max_abs_diff": s.self_check, "cnn_self_check_ok": s.self_check_ok,
            "startup_seconds": s.startup_seconds}

@app.get("/api/players")
def players():
    s = STORE
    return [s.player_card(i) for i in range(len(s.ids))]

@app.get("/api/about")
def about():
    s, m, t = STORE, STORE.cnn.manifest, STORE.test_results
    pick = lambda k: {kk: round(v, 3) for kk, v in t["scores"][k].items() if kk in ("mean", "ci_lo", "ci_hi")}
    d = t["paired"]["cnn_seed_mean - knn"]
    return {
        "cnn": {"seeds": len(m["seeds"]), "weights_per_seed": m["weights_per_seed"], "frozen_at": m["created"],
                "source_commit": (m.get("git_commit") or "")[:7],
                "checkpoints_sha256": {k: v[:12] for k, v in m["sources_sha256"].items()},
                "self_check_max_abs_diff": max(s.self_check.values()), "embed_all_players_seconds": s.embed_seconds},
        "knn": {"features": 32, "similarity": "cosine", "parameters": 0},
        "test_set": {"players": t["n_queries"], "cnn_mean": round(t["cnn_main"]["mean"], 3),
                     "cnn_std": round(t["cnn_main"]["std"], 3), "ensemble": pick("ensemble"), "knn": pick("knn"),
                     "random": pick("random"), "same_position": pick("same_position"),
                     "cnn_minus_knn": {"mean": round(d["mean_diff"], 3), "ci_lo": round(d["ci_lo"], 3),
                                       "ci_hi": round(d["ci_hi"], 3)}},
    }

def _model_block(s, i, hits, gaps, shared, label, votes=None):
    rows = []
    for rank, (j, sim) in enumerate(hits, 1):
        g = gaps[j]
        rows.append({**s.player_card(j), "rank": rank, "similarity": round(sim, 4),
                     "bpm_gap": None if np.isnan(g) else round(float(g), 3), "shared_ages": int(shared[j]),
                     "career_bpm": s.bpm.career_mean(j), "bpm_curve": s.bpm.curve(j),
                     **({"seed_votes": votes[j]} if votes is not None else {})})
    scored = [r["bpm_gap"] for r in rows if r["bpm_gap"] is not None]
    return {"label": label, "neighbours": rows,
            "mean_bpm_gap": round(float(np.mean(scored)), 3) if scored else None,
            "coverage": round(len(scored) / len(rows), 3)}

@app.get("/api/compare/{player_id}")
def compare(player_id: str, cnn: Literal[tuple(CNN_MODELS)] = Query("ensemble"), k: int = Query(5, ge=1, le=10)):
    s = STORE
    if player_id not in s.index:
        raise HTTPException(404, f"unknown player_id {player_id!r}")
    i = s.index[player_id]
    t0 = time.perf_counter()
    q, per_seed = s.cnn_query_embedding(i, cnn)                       # frozen CNN, run on this player now
    cnn_hits = s.neighbours(s.cnn_E[cnn], q, i, k)
    t_cnn = (time.perf_counter() - t0) * 1000
    votes = None
    if cnn == "ensemble":                                             # how many single seeds agree on each pick
        votes = {}
        for name, e in per_seed.items():
            for j, _ in s.neighbours(s.cnn_E[name], e[0], i, k):
                votes[j] = votes.get(j, 0) + 1
        votes = {j: votes.get(j, 0) for j, _ in cnn_hits}
    t1 = time.perf_counter()
    knn_hits = s.neighbours(s.knn_E, s.knn_E[i], i, k)                # KNN: cosine on its 32 features
    t_knn = (time.perf_counter() - t1) * 1000

    gaps, shared = s.bpm.gaps_to_all(i)                               # BPM: evaluation/display only
    same_pos = np.array([p == s.position[i] for p in s.position])
    rand, n_rand = s.bpm.baseline(gaps, np.ones(len(s.ids), bool))
    pos, n_pos = s.bpm.baseline(gaps, same_pos)
    label = "CNN · 5-seed ensemble" if cnn == "ensemble" else f"CNN · {cnn.replace('seed', 'seed ')}"
    cnn_ids, knn_ids = {j for j, _ in cnn_hits}, {j for j, _ in knn_hits}
    return {
        "player": {**s.player_card(i), "career_bpm": s.bpm.career_mean(i), "bpm_curve": s.bpm.curve(i)},
        "cnn": {**_model_block(s, i, cnn_hits, gaps, shared, label, votes), "model": cnn, "ms": round(t_cnn, 1)},
        "knn": {**_model_block(s, i, knn_hits, gaps, shared, "KNN · 32 features"), "ms": round(t_knn, 2)},
        "baselines": {"random": {"mean_bpm_gap": rand, "players": n_rand},
                      "same_position": {"mean_bpm_gap": pos, "players": n_pos}},
        "shared_picks": [s.ids[j] for j in cnn_ids & knn_ids],
    }
