import numpy as np, pandas as pd
from nbacnn.diagnostics import probe_table, zone_traits, ZONE_COLS

def fake_emb(n_train=200, n_val=100, seed=0):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(n_train + n_val, 32))
    emb = pd.DataFrame(E, columns=[f"e{i}" for i in range(32)])
    emb.insert(0, "split", ["train"] * n_train + ["val"] * n_val)
    emb.insert(0, "player_id", [f"p{i}" for i in range(n_train + n_val)])
    return emb, E

def test_probe_recovers_a_linear_trait_and_not_noise():
    emb, E = fake_emb()
    traits = pd.DataFrame({"signal": E[:, 0] - 2 * E[:, 5], "noise": np.random.default_rng(1).normal(size=len(E)),
                           "group": np.where(E[:, 3] > 0, "big", "small")}, index=emb.player_id)
    t = probe_table(emb, traits, ["signal", "noise", "group"]).set_index("target")
    assert t.loc["signal", "score"] > 0.95 and t.loc["noise", "score"] < 0.1
    assert t.loc["group", "metric"] == "accuracy" and t.loc["group", "score"] > 0.9

def test_zone_traits_cover_every_player():
    z = zone_traits("../data/processed")
    assert z.shape == (1207, len(ZONE_COLS)) and z.index.is_unique and not z.isna().any().any()

def test_seed_stability_identical_vs_independent_embeddings():
    from nbacnn.diagnostics import seed_stability
    emb, _ = fake_emb(150, 50)
    same, pairs = seed_stability([emb, emb.sample(frac=1, random_state=1)], k=5, loose=10)   # same model, rows shuffled
    assert (same.overlap == 5).all() and (same.consensus == 5).all() and pairs.sim_corr.iloc[0] > 0.999
    other, _ = fake_emb(150, 50, seed=7)
    diff, pairs = seed_stability([emb, other], k=5, loose=10)
    assert diff.overlap.mean() < 0.5 and abs(pairs.sim_corr.iloc[0]) < 0.1     # chance = 25/199 = 0.13
