"""The frozen CNN: the final models' weights run with NumPy only (no torch, no training code).

Used by the demo (demo/api). The weights come from scripts/freeze_model.py, which exports the 5 final checkpoints
(results/final/last_seed*.pt) and checks this engine against PyTorch for all 1,207 players.
Inference only: dropout is off and the training-only projection head is not included (it never affects h).

Embedding (as in src/nbacnn/embed.py, method "halves"): h(player) = normalize(h(odd seasons) + h(even seasons)),
each half with full information; the ensemble = normalize(mean over seeds of each seed's unit-length h)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from .schema import CHANNELS, N_AGES, N_ROWS, N_COLS, MASK_CH

SPLITS = ("train", "val", "test")
LAYERS = ["career.0", "career.2", "shots.0", "shots.3", "combine.1"]   # PlayerEncoder state_dict prefixes (h path)

def load_players(data_dir):
    """All players (train, val, test in that order, each sorted like data.load_split) as NumPy arrays:
    ids, split, grid (P,23,26), mask (P,26), chart (P,2,24,25) standardized with the TRAIN scaler."""
    d = Path(data_dir) / "cnn"
    scaler = pd.read_csv(d / "cnn_shots_train_scaler.csv", index_col=0)
    ids, split, grids, masks, charts = [], [], [], [], []
    for s in SPLITS:
        st = pd.read_csv(d / f"cnn_stats_{s}.csv").sort_values(["player_id", "age"])
        sh = pd.read_csv(d / f"cnn_shots_{s}.csv").sort_values(["player_id", "row", "col"])
        pid = st.player_id.unique().tolist()
        assert pid == sh.player_id.unique().tolist(), f"{s}: stats and shots players differ"
        P = len(pid)
        grids.append(st[CHANNELS].to_numpy(np.float32).reshape(P, N_AGES, len(CHANNELS)).transpose(0, 2, 1))
        masks.append(st["played_mask"].to_numpy(np.float32).reshape(P, N_AGES))
        for c in ("freq_rel", "eff_rel"):
            sh[c] = (sh[c] - scaler.loc[c, "mean"]) / scaler.loc[c, "std"]
        charts.append(sh[["freq_rel", "eff_rel"]].to_numpy(np.float32).reshape(P, N_ROWS, N_COLS, 2).transpose(0, 3, 1, 2))
        ids += pid; split += [s] * P
    return {"ids": ids, "split": split, "grid": np.ascontiguousarray(np.concatenate(grids)),
            "mask": np.concatenate(masks), "chart": np.ascontiguousarray(np.concatenate(charts))}

def odd_even_masks(mask):
    """(odd, even) masks: qualified seasons numbered 1, 2, 3, ...; odd ones in the first half (views.season_split)."""
    order = np.cumsum(mask, axis=1) * mask
    return (mask * (order % 2 == 1)).astype(np.float32), (mask * ((order % 2 == 0) & (order > 0))).astype(np.float32)

def view_grid(grid, m):
    """Hide every channel outside the view and set the played flag to the view mask (views.apply_view, no augmentation)."""
    g = grid * m[:, None, :]
    g[:, MASK_CH, :] = m
    return g

def _conv1d(x, w, b):                       # x (B,C,L), w (O,C,3), padding 1
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1)))
    win = sliding_window_view(xp, 3, axis=2)                                   # (B,C,L,3)
    return np.einsum("bclk,ock->bol", win, w, optimize=True) + b[None, :, None]

def _conv2d(x, w, b):                       # x (B,C,H,W), w (O,C,3,3), padding 1
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = sliding_window_view(xp, (3, 3), axis=(2, 3))                         # (B,C,H,W,3,3)
    return np.einsum("bchwij,ocij->bohw", win, w, optimize=True) + b[None, :, None, None]

def _maxpool2(x):                           # 2x2, stride 2, floor (like nn.MaxPool2d(2))
    B, C, H, W = x.shape
    H2, W2 = H // 2, W // 2
    return x[:, :, :H2 * 2, :W2 * 2].reshape(B, C, H2, 2, W2, 2).max(axis=(3, 5))

relu = lambda x: np.maximum(x, 0)

def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

class FrozenEncoder:
    """One seed's frozen weights. h(grid, mask, chart) -> unit-length (B, 32), as PlayerEncoder in eval mode."""
    def __init__(self, params):
        self.p = {k: np.asarray(v, np.float32) for k, v in params.items()}

    def career(self, grid, mask):
        p = self.p
        c = relu(_conv1d(grid, p["career.0.weight"], p["career.0.bias"]))
        c = relu(_conv1d(c, p["career.2.weight"], p["career.2.bias"]))         # (B,64,26)
        m = mask[:, None, :]
        return (c * m).sum(-1) / np.maximum(m.sum(-1), 1)                      # mean over played ages only

    def shots(self, chart):
        p = self.p
        s = _maxpool2(relu(_conv2d(chart, p["shots.0.weight"], p["shots.0.bias"])))
        s = _maxpool2(relu(_conv2d(s, p["shots.3.weight"], p["shots.3.bias"])))
        return s.mean(axis=(2, 3))                                             # (B,32)

    def h(self, grid, mask, chart, shots=None):
        s = self.shots(chart) if shots is None else shots
        x = np.concatenate([self.career(grid, mask), s], axis=1)              # (B,96)
        return _unit(x @ self.p["combine.1.weight"].T + self.p["combine.1.bias"])

    def embed(self, grid, mask, chart, batch=256):
        """Halves embedding for many players: normalize(h(odd half) + h(even half))."""
        out = []
        for i in range(0, len(grid), batch):
            g, m, c = grid[i:i + batch], mask[i:i + batch], chart[i:i + batch]
            odd, even = odd_even_masks(m)
            s = self.shots(c)                                                  # both halves keep the same chart
            out.append(_unit(self.h(view_grid(g, odd), odd, c, s) + self.h(view_grid(g, even), even, c, s)))
        return np.concatenate(out).astype(np.float32)

class FrozenCNN:
    """All frozen seeds + the manifest. embed(..., model="ensemble" | "seed0" ... "seed4")."""
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.manifest = json.loads((model_dir / "manifest.json").read_text())
        w = np.load(model_dir / "cnn_frozen.npz")
        self.seeds = {f"seed{s}": FrozenEncoder({k: w[f"seed{s}/{k}"] for k in self._keys()})
                      for s in self.manifest["seeds"]}
        assert self.manifest["views"]["chart_mode"] == "drop_one" and self.manifest["embed_method"] == "halves"

    @staticmethod
    def _keys():
        return [f"{layer}.{t}" for layer in LAYERS for t in ("weight", "bias")]

    def embed_all_seeds(self, grid, mask, chart):
        return {name: enc.embed(grid, mask, chart) for name, enc in self.seeds.items()}

    @staticmethod
    def ensemble(per_seed):
        return _unit(np.mean([_unit(e) for e in per_seed.values()], axis=0)).astype(np.float32)
