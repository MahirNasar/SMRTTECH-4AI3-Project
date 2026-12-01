"""Explanatory figures for the CNN vs KNN guide (docs/report/). Run from cnn/ with the nbacnn env:
   python docs/report/make_figures.py
Uses only committed results and input data (no BPM)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from nbacnn.data import STAT_COLS

OUT = Path("docs/report/figures"); OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 10, "axes.titlecolor": INK})
NICE = ["Points per 100", "Usage %", "True shooting %", "3-pt attempt rate", "Free-throw rate", "2-pt % (adj.)",
        "FT % (adj.)", "3-pt % (adj.)", "Assist %", "Turnover %", "Off. rebound %", "Def. rebound %", "Steal %",
        "Block %", "Fouls per 100", "Weight"]

def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

# 1. A real career grid (Paul Pierce, a validation player) and its odd/even split
st = pd.read_csv("../data/processed/cnn/cnn_stats_val.csv")
p = st[st.player_id == "piercpa01"].sort_values("age")
ages, mask = p.age.to_numpy(), p.played_mask.to_numpy()
Z = p[STAT_COLS].to_numpy().T
Zm = np.ma.masked_where(np.tile(mask == 0, (len(STAT_COLS), 1)), np.clip(Z, -2.5, 2.5))
order = np.cumsum(mask) * mask
fig = plt.figure(figsize=(7.4, 4.3), dpi=200)
gs = fig.add_gridspec(2, 1, height_ratios=[1, 11], hspace=0.06)
ax0, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
for x, (m, o) in enumerate(zip(mask, order)):
    if m:
        col = BLUE if o % 2 == 1 else ORANGE
        ax0.add_patch(plt.Rectangle((x - 0.45, 0.1), 0.9, 0.8, color=col))
        ax0.text(x, 0.5, "A" if o % 2 == 1 else "B", ha="center", va="center", color="white", fontsize=7, weight="bold")
ax0.set_xlim(-0.5, len(ages) - 0.5); ax0.set_ylim(0, 1); ax0.axis("off")
ax0.set_title("Paul Pierce's career grid: 16 season stats (rows) by age (columns).  Top strip: odd seasons = half A, even = half B",
              fontsize=8.5, loc="left")
cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("#f2f2f2")
im = ax.imshow(Zm, aspect="auto", cmap=cmap, vmin=-2.5, vmax=2.5)
ax.set_yticks(range(len(NICE)), NICE, fontsize=7.5)
ax.set_xticks(range(len(ages)), ages, fontsize=7); ax.set_xlabel("age (grey = no qualified season at that age)")
cb = fig.colorbar(im, ax=[ax0, ax], fraction=0.025, pad=0.01); cb.set_label("z-score (0 = league average that season)", color=INK2)
fig.savefig(OUT / "career_grid.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# 2. CNN architecture diagram
fig, ax = plt.subplots(figsize=(7.6, 3.5), dpi=200); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 46)
def box(x, y, w, h, text, fc="#eef4fd", ec=BLUE, fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")
def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
top, bot, h = 30, 6, 10
box(0, top, 15, h, "Career grid\n23 channels\nx 26 ages", fc="#f6f6f6", ec=GREY)
box(20, top, 15, h, "1D convolution\n32 filters, 3 ages\nwide, then ReLU")
box(40, top, 15, h, "1D convolution\n64 filters, 3 ages\nwide, then ReLU")
box(60, top, 15, h, "Average over the\nseasons played\n-> 64 numbers")
box(0, bot, 15, h, "Shot chart\n2 channels\nx 24 x 25 cells", fc="#f6f6f6", ec=GREY)
box(20, bot, 15, h, "2D convolution\n16 filters (3x3),\nReLU, max-pool")
box(40, bot, 15, h, "2D convolution\n32 filters (3x3),\nReLU, max-pool")
box(60, bot, 15, h, "Average over the\nwhole court\n-> 32 numbers")
box(80, 18, 19.5, 10, "Join (96 numbers)\n-> dropout -> linear\n= h: 32-number\nplayer summary", fc="#fff3ec", ec=ORANGE, bold=True)
for y in (top, bot):
    for x in (15, 35, 55):
        arrow(x + 0.6, y + h / 2, x + 4.4, y + h / 2)
arrow(75.6, top + h / 2, 79.5, 25); arrow(75.6, bot + h / 2, 79.5, 21)
ax.text(89.75, 13.5, "used to compare players\n(cosine similarity)", ha="center", va="top", fontsize=6.8, color=INK2)
ax.text(89.75, 33, "training only: a small\n'projection head' turns h\ninto z for the loss", ha="center", va="bottom", fontsize=6.8, color=INK2)
ax.text(0, 44, "Top row: how a career unfolds season by season.   Bottom row: where on the court the player shoots.",
        fontsize=7.5, color=INK2)
fig.savefig(OUT / "architecture.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# 3. Cosine similarity in two dimensions
fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=200)
vecs = {"Player A": (3.0, 1.0, BLUE), "Player B": (2.4, 1.2, BLUE), "Player C": (0.7, 2.7, ORANGE)}
for name, (x, y, c) in vecs.items():
    ax.annotate("", (x, y), (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8, mutation_scale=12))
    ax.text(x + 0.06, y + 0.06, name, fontsize=8, color=INK)
def cos(u, v): return np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)
a, b, c_ = np.array(vecs["Player A"][:2]), np.array(vecs["Player B"][:2]), np.array(vecs["Player C"][:2])
ax.text(1.7, 0.25, f"A vs B: small angle\ncosine = {cos(a, b):.2f} (similar)", fontsize=7.2, color=INK)
ax.text(0.15, 2.95, f"A vs C: large angle, cosine = {cos(a, c_):.2f} (different)", fontsize=7.2, color=INK)
ax.set_xlim(0, 3.6); ax.set_ylim(0, 3.4); clean(ax)
ax.set_xlabel("feature 1 (e.g. 3-point attempt rate)"); ax.set_ylabel("feature 2 (e.g. block %)")
fig.tight_layout(); fig.savefig(OUT / "cosine.png", facecolor="white"); plt.close(fig)

# 4. Final training curves (5 seeds)
runs = [pd.read_csv(f"results/final/runs/seed{s}/metrics.csv") for s in range(5)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.8), dpi=200)
for i, m in enumerate(runs):
    a1.plot(m.epoch, m.train_loss_norm, color=GREY, lw=0.8, alpha=0.8, label="training" if i == 0 else None)
    a1.plot(m.epoch, m.val_loss_norm, color=BLUE, lw=0.8, alpha=0.9, label="validation" if i == 0 else None)
    a2.plot(m.epoch, m.val_top1, color=BLUE, lw=0.8, alpha=0.9, label="validation top-1 (each seed)" if i == 0 else None)
a1.axhline(1, color=INK2, ls=":", lw=0.8); a1.text(400, 1.0, "random guessing ", ha="right", va="bottom", fontsize=7, color=INK2)
a1.set(xlabel="epoch", ylabel="loss / ln(2N-1)", title="Normalized loss, 5 seeds", ylim=(0, 1.08))
a2.axhline(0.65, color=ORANGE, ls="--", lw=1, label="target 0.65")
a2.set(xlabel="epoch", ylabel="top-1 accuracy", title="Two-halves matching accuracy, 5 seeds", ylim=(0, 1))
for ax in (a1, a2):
    clean(ax); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT / "training_curves.png", facecolor="white"); plt.close(fig)

# 5. Ablation results (3 seeds each, final config)
ab = pd.read_csv("results/ablations/ablations_runs.csv")
rows = [("default", "Default (all shortcut controls on)", BLUE), ("career_only", "No shot chart at all", BLUE),
        ("identical_chart", "Same shot chart in both halves", ORANGE), ("no_controls", "No shortcut controls", ORANGE)]
fig, ax = plt.subplots(figsize=(6.6, 2.4), dpi=200)
for i, (key, label, col) in enumerate(rows):
    v = ab[ab.name == key].final_val_top1.to_numpy(); y = -i
    ax.plot([v.mean() - v.std(ddof=1), v.mean() + v.std(ddof=1)], [y, y], color=col, lw=1.6)
    ax.plot(v, [y] * len(v), "o", ms=4, mfc="white", mec=col, mew=1)
    ax.plot(v.mean(), y, "o", ms=8, color=col)
    ax.text(v.mean() + v.std(ddof=1) + 0.015, y, f"{v.mean():.3f} ± {v.std(ddof=1):.3f}", va="center", fontsize=7.5, color=INK)
ax.set_yticks([-i for i in range(len(rows))], [r[1] for r in rows], fontsize=8)
ax.set_xlim(0, 0.95); ax.set_xlabel("validation two-halves top-1 accuracy (higher is better; random = 0.006)")
ax.set_title("Ablations, 3 seeds each", loc="left", fontsize=9)
clean(ax); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0); ax.grid(axis="x", color=GRID, lw=0.6)
fig.tight_layout(); fig.savefig(OUT / "ablations.png", facecolor="white"); plt.close(fig)
print("figures ->", sorted(p.name for p in OUT.iterdir()))
