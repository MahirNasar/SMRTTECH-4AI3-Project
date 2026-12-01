"""Demo API: endpoints behave, and both live models reproduce the committed final neighbour lists."""
import numpy as np, pandas as pd
from conftest import ROOT

def test_health_and_self_check(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["players"] == 1207 and h["cnn_self_check_ok"]
    assert max(h["cnn_self_check_max_abs_diff"].values()) < 1e-5

def test_players_list(client):
    p = client.get("/api/players").json()
    assert len(p) == 1207 and len({x["id"] for x in p}) == 1207
    pierce = next(x for x in p if x["id"] == "piercpa01")
    assert pierce["name"] == "Paul Pierce" and pierce["split"] == "val" and pierce["seasons"] == 18

def test_compare_shape_and_errors(client):
    r = client.get("/api/compare/piercpa01").json()
    for m in ("cnn", "knn"):
        nb = r[m]["neighbours"]
        assert [n["rank"] for n in nb] == [1, 2, 3, 4, 5] and "piercpa01" not in {n["id"] for n in nb}
        assert all(a["similarity"] >= b["similarity"] for a, b in zip(nb, nb[1:]))
    assert all(0 <= n["seed_votes"] <= 5 for n in r["cnn"]["neighbours"])
    assert client.get("/api/compare/piercpa01?cnn=seed2").json()["cnn"]["model"] == "seed2"
    assert client.get("/api/compare/nobody").status_code == 404
    assert client.get("/api/compare/piercpa01?cnn=seed9").status_code == 422

def committed(path):
    nb = pd.read_csv(path).sort_values(["query_id", "rank"])
    return nb.groupby("query_id").neighbour_id.apply(set).to_dict()

def live_sets(store, E):
    out = {}
    for i, pid in enumerate(store.ids):
        out[pid] = {store.ids[j] for j, _ in store.neighbours(E, E[i], i, 5)}
    return out

def test_live_models_reproduce_the_committed_final_results():
    from app import main
    s = main.STORE
    assert live_sets(s, s.knn_E) == committed(ROOT / "knn" / "results" / "neighbours.csv")
    assert live_sets(s, s.cnn_E["ensemble"]) == committed(ROOT / "cnn" / "results" / "final" / "neighbours_ensemble.csv")
    assert live_sets(s, s.cnn_E["seed1"]) == committed(ROOT / "cnn" / "results" / "final" / "neighbours_seed1.csv")

def test_query_inference_equals_the_bank_row():
    from app import main
    s = main.STORE
    i = s.index["curryst01"]
    q, _ = s.cnn_query_embedding(i, "ensemble")
    assert np.abs(q - s.cnn_E["ensemble"][i]).max() < 1e-6

def test_bpm_gap_matches_the_evaluator_definition(client):
    clue = pd.read_csv(ROOT / "data" / "processed" / "hidden_clue_bpm.csv")
    bpm = {pid: dict(zip(g.age, g.bpm)) for pid, g in clue.groupby("player_id")}
    def pair_gap(a, b):                                          # as in cnn/src/nbacnn/evaluate.py
        shared = bpm[a].keys() & bpm[b].keys()
        return float(np.mean([abs(bpm[a][x] - bpm[b][x]) for x in shared])) if shared else None
    r = client.get("/api/compare/duncati01").json()
    for m in ("cnn", "knn"):
        for n in r[m]["neighbours"]:
            ref = pair_gap("duncati01", n["id"])
            assert (n["bpm_gap"] is None and ref is None) or abs(n["bpm_gap"] - ref) < 1e-3
