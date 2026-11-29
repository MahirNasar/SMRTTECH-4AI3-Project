"""Collect the final 5-seed training runs (MA-7) into results/final/.
   python scripts/collect_final.py            (after: scripts/train.py --live none --set seed=$s run_name=final_s$s)
   Ships last.pt (the model the M6 study measured), writes training_summary.csv, and saves the run config as
   results/final/config.yaml so scripts/export_embeddings.py finds it next to every checkpoint."""
import argparse, json, shutil
from pathlib import Path
import pandas as pd
from nbacnn.config import load_config

p = argparse.ArgumentParser()
p.add_argument("--runs_dir", default="outputs/runs")
p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
p.add_argument("--out_dir", default="results/final")
a = p.parse_args()
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

rows, configs = [], []
for s in a.seeds:
    run = Path(a.runs_dir) / f"final_s{s}"
    cfg, summ = load_config(run / "config.yaml"), json.load(open(run / "summary.json"))
    m = pd.read_csv(run / "metrics.csv")
    assert len(m) == cfg["train"]["epochs"], f"{run}: {len(m)} epochs logged, expected {cfg['train']['epochs']}"
    shutil.copy(run / "last.pt", out / f"last_seed{s}.pt")
    (out / "runs" / f"seed{s}").mkdir(parents=True, exist_ok=True)
    for f in ("metrics.csv", "summary.json"):
        shutil.copy(run / f, out / "runs" / f"seed{s}" / f)
    last = m.iloc[-1]
    rows.append(dict(seed=s, val_top1=last.val_top1, val_top5=last.val_top5, val_loss_norm=last.val_loss_norm,
                     train_top1=last.train_top1, train_loss_norm=last.train_loss_norm,
                     max_gap=(m.val_loss_norm - m.train_loss_norm).max(), target_epoch=summ["target_epoch"],
                     alarms="; ".join(summ["alarms"]), minutes=round(last.seconds / 60, 2), checkpoint=f"last_seed{s}.pt"))
    configs.append({k: v for k, v in cfg.items() if k not in ("seed", "run_name")})

assert all(c == configs[0] for c in configs), "final runs differ in more than seed/run_name"
shared = dict(configs[0], seed="per checkpoint: see training_summary.csv", run_name="final_s<seed>")
with open(out / "config.yaml", "w") as f:
    import yaml; yaml.safe_dump(shared, f, sort_keys=False)

df = pd.DataFrame(rows)
num = ["val_top1", "val_top5", "val_loss_norm", "train_top1", "train_loss_norm", "max_gap"]
stats = pd.DataFrame([dict(seed="mean", **df[num].mean().to_dict()), dict(seed="std", **df[num].std().to_dict())])
pd.concat([df, stats], ignore_index=True).round(4).to_csv(out / "training_summary.csv", index=False)
print(pd.concat([df, stats], ignore_index=True)[["seed"] + num + ["target_epoch", "alarms"]].round(3).to_string(index=False))
