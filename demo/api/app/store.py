"""Everything the demo API needs, loaded once at start-up.

Both models run live: the frozen CNN (NumPy, weights from cnn/scripts/freeze_model.py) and the KNN (cosine
similarity on its 32 features, exactly as knn/nba_knn_baseline.py). BPM is loaded by bpm.py for DISPLAY only:
neither model ever sees it."""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from nbacnn.frozen import FrozenCNN, load_players
from nbacnn.schema import POS_COLS
from .bpm import BpmTable

CNN_MODELS = ["ensemble", "seed0", "seed1", "seed2", "seed3", "seed4"]
POS_NAMES = {"PG": "Point guard", "SG": "Shooting guard", "SF": "Small forward", "PF": "Power forward", "C": "Centre"}

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

class Store:
    def __init__(self, data_dir, model_dir):
        t0 = time.time()
        data_dir, model_dir = Path(data_dir), Path(model_dir)
        self.pl = load_players(data_dir)
        self.ids = self.pl["ids"]
        self.index = {pid: i for i, pid in enumerate(self.ids)}

        # names, positions, career length (no BPM here)
        knn = pd.concat([pd.read_csv(data_dir / "knn" / f"knn_{s}.csv") for s in ("train", "val", "test")])
        knn = knn.set_index("player_id").loc[self.ids]
        self.names = knn.player.tolist()
        feats = [c for c in knn.columns if c not in ("player", "split")]
        assert len(feats) == 32, feats
        self.knn_E = unit(knn[feats].to_numpy(np.float64))
        st = pd.concat([pd.read_csv(data_dir / "cnn" / f"cnn_stats_{s}.csv") for s in ("train", "val", "test")])
        w = st.mp_scaled * st.played_mask
        pos = st[POS_COLS].mul(w, axis=0).groupby(st.player_id).sum().loc[self.ids]
        self.position = pos.idxmax(axis=1).str.replace("pos_", "").tolist()
        q = st[st.played_mask == 1].groupby("player_id").age
        self.first_age, self.last_age = q.min().loc[self.ids].tolist(), q.max().loc[self.ids].tolist()
        self.n_seasons = self.pl["mask"].sum(1).astype(int).tolist()

        # the frozen CNN, run on every player now (the search pool), and checked against the PyTorch reference
        self.cnn = FrozenCNN(model_dir)
        t1 = time.time()
        self.cnn_E = self.cnn.embed_all_seeds(self.pl["grid"], self.pl["mask"], self.pl["chart"])
        self.cnn_E["ensemble"] = FrozenCNN.ensemble(self.cnn_E)
        self.embed_seconds = round(time.time() - t1, 2)
        ref = np.load(model_dir / "bank_reference.npz")
        assert list(ref["ids"]) == self.ids, "reference bank is for a different player order"
        self.self_check = {s: float(np.abs(self.cnn_E[s] - ref[s]).max()) for s in self.cnn.seeds}
        self.self_check_ok = max(self.self_check.values()) < 1e-5

        self.bpm = BpmTable(data_dir / "hidden_clue_bpm.csv", self.ids)
        self.test_results = json.loads((model_dir / "test_results.json").read_text())
        self.startup_seconds = round(time.time() - t0, 2)

    # ------------------------------------------------------------------------------------------- queries
    def player_card(self, i):
        lo, hi = self.bpm.years(i)
        return {"id": self.ids[i], "name": self.names[i], "split": self.pl["split"][i],
                "position": self.position[i], "position_name": POS_NAMES[self.position[i]],
                "seasons": self.n_seasons[i], "first_age": self.first_age[i], "last_age": self.last_age[i],
                "first_season": lo, "last_season": hi}

    def cnn_query_embedding(self, i, model):
        """Run the frozen CNN on this one player now (the 'live' inference shown in the demo)."""
        sl = slice(i, i + 1)
        g, m, c = self.pl["grid"][sl], self.pl["mask"][sl], self.pl["chart"][sl]
        per_seed = {name: enc.embed(g, m, c) for name, enc in self.cnn.seeds.items()}
        return (FrozenCNN.ensemble(per_seed) if model == "ensemble" else per_seed[model])[0], per_seed

    def neighbours(self, E, q, i, k):
        s = E @ q
        s[i] = -np.inf                                    # never the player himself
        top = np.argsort(-s, kind="stable")[:k]
        return [(int(j), float(s[j])) for j in top]
