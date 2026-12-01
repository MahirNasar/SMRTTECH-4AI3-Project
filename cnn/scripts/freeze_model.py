"""Freeze the final CNN (5 seeds) for the demo: export the weights to NumPy and prove the frozen engine matches.
   python scripts/freeze_model.py            (run from cnn/, nbacnn env)
Writes ../demo/api/model/: cnn_frozen.npz (weights), bank_reference.npz (PyTorch embeddings of all players, for the
API's start-up self-check), manifest.json (sources, SHA-256s, config, checks) and test_results.json (M9 summary).
Fails if the frozen engine differs from PyTorch, or no longer reproduces the committed embeddings/neighbours."""
import argparse, datetime, hashlib, json, shutil, subprocess
from pathlib import Path
import numpy as np, pandas as pd, torch
from nbacnn.config import load_config
from nbacnn.data import load_split
from nbacnn.model import PlayerEncoder
from nbacnn.embed import embed_all
from nbacnn.frozen import FrozenCNN, load_players, LAYERS

p = argparse.ArgumentParser()
p.add_argument("--final_dir", default="results/final")
p.add_argument("--out_dir", default="../demo/api/model")
p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
p.add_argument("--tol", type=float, default=1e-5)
a = p.parse_args()
final, out = Path(a.final_dir), Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
cfg = load_config(final / "config.yaml")
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()

# 1. export the h-path weights of every seed (inference only: no projection head, dropout off)
weights, torch_models = {}, {}
for s in a.seeds:
    m = PlayerEncoder(**cfg["model"]); m.load_state_dict(torch.load(final / f"last_seed{s}.pt", map_location="cpu"))
    m.eval()
    for prm in m.parameters():
        prm.requires_grad_(False)                                   # frozen
    torch_models[s] = m
    sd = m.state_dict()
    for layer in LAYERS:
        for t in ("weight", "bias"):
            weights[f"seed{s}/{layer}.{t}"] = sd[f"{layer}.{t}"].numpy().astype(np.float32)
np.savez(out / "cnn_frozen.npz", **weights)
n_weights = sum(v.size for k, v in weights.items() if k.startswith(f"seed{a.seeds[0]}/"))

# 2. PyTorch reference embeddings for every player, and the frozen engine on the same players
splits = {s: load_split(s, cfg["data_dir"]) for s in ("train", "val", "test")}
ref = {f"seed{s}": embed_all(torch_models[s], splits, cfg["views"], "halves") for s in a.seeds}
ids = list(ref[f"seed{a.seeds[0]}"].player_id)
cols = [f"e{i}" for i in range(cfg["model"]["emb"])]
np.savez(out / "bank_reference.npz", ids=np.array(ids), **{k: v[cols].to_numpy(np.float32) for k, v in ref.items()})

manifest = {
    "created": datetime.datetime.now().isoformat(timespec="seconds"),
    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None,
    "seeds": a.seeds, "weights_per_seed": int(n_weights), "model": cfg["model"], "views": cfg["views"],
    "embed_method": cfg.get("embed", {}).get("method", "halves"),
    "sources_sha256": {f"last_seed{s}.pt": sha(final / f"last_seed{s}.pt") for s in a.seeds},
    "files_sha256": {"cnn_frozen.npz": sha(out / "cnn_frozen.npz")},
}
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))

frozen = FrozenCNN(out)
pl = load_players(cfg["data_dir"])
assert pl["ids"] == ids, "frozen data loader orders players differently from data.load_split"
mine = frozen.embed_all_seeds(pl["grid"], pl["mask"], pl["chart"])
checks = {}
for name in mine:
    vs_torch = float(np.abs(mine[name] - ref[name][cols].to_numpy()).max())
    committed = pd.read_csv(final / f"embeddings_{name}.csv").set_index("player_id").loc[ids, cols].to_numpy()
    vs_committed = float(np.abs(mine[name] - committed).max())
    checks[name] = {"max_abs_diff_vs_torch": vs_torch, "max_abs_diff_vs_committed_embeddings": vs_committed}
    assert vs_torch < a.tol and vs_committed < a.tol, f"{name}: frozen engine differs ({vs_torch:.2e}, {vs_committed:.2e})"

def top5(E):
    S = E @ E.T; np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, axis=1, kind="stable")[:, :5]

def agreement(E, nb_file):
    nb = pd.read_csv(nb_file)
    shipped = nb.sort_values(["query_id", "rank"]).groupby("query_id").neighbour_id.apply(list)
    t = top5(E)
    lists = [[ids[j] for j in t[i]] for i in range(len(ids))]
    return {"same_top5_players_as_committed": float(np.mean([set(l) == set(shipped[q]) for l, q in zip(lists, ids)])),
            "same_top5_order_as_committed": float(np.mean([l == shipped[q] for l, q in zip(lists, ids)]))}
    # order can differ only where two similarities tie to ~1e-7 (float32 rounding), never the set of players

for name in mine:
    checks[name].update(agreement(mine[name], final / f"neighbours_{name}.csv"))
ens = FrozenCNN.ensemble(mine)
checks["ensemble"] = agreement(ens, final / "neighbours_ensemble.csv")
for name, c in checks.items():
    assert c["same_top5_players_as_committed"] == 1.0 and c["same_top5_order_as_committed"] > 0.995, f"{name}: {c}"

manifest["checks"] = checks
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
shutil.copy(final / "test_eval" / "test_results.json", out / "test_results.json")
print(json.dumps(checks, indent=2))
print(f"frozen {len(a.seeds)} seeds ({n_weights:,} weights each) -> {out}")
