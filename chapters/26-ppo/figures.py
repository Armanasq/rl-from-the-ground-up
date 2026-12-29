"""Figures of chapter 26. runs.py and validate.py have to run before.   python figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY, LIGHT = "#1c4f80", "#b0601a", "#636363", "#a0a0a0"
minus = lambda x, _=None: f"{x:g}".replace("-", "−")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- four cases
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")
r = np.linspace(0, 2, 201)
for ax, gain, name in zip(axes, (1, -1), ("good move, advantage +1", "bad move, advantage −1")):
    ax.axvspan(0.8, 1.2, color=GREY, alpha=0.15, lw=0)
    ax.plot(r, r * gain, color=LIGHT, ls="--", lw=1.4)
    ax.plot(r, np.minimum(r * gain, r.clip(0.8, 1.2) * gain), color=BLUE, lw=2.6)
    ax.plot(1, gain, "o", color=BLUE)
    ax.set(title=name, xlabel="ratio, new / old", xticks=[0, 0.8, 1.2, 2], yticks=[0, 1, 2] if gain > 0 else [-2, -1, 0])
    ax.title.set_fontsize(11)
    ax.yaxis.set_major_formatter(minus)
axes[0].set_ylabel("adds to the objective")
for ax, x, y, slope, color in ((axes[0], 0.42, 0.62, "+1", ORANGE), (axes[0], 1.6, 1.3, "0", GREY), (axes[1], 0.4, -0.7, "0", GREY), (axes[1], 1.72, -1.5, "−1", ORANGE)):
    ax.text(x, y, slope, color=color, fontsize=14, ha="center", weight="bold")
save(fig, "cases")

# ---------------------------------------------------------------- step sizes
runs = json.loads((here / "data/runs.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")
for ax, task in zip(axes, ("CartPole", "Acrobot")):
    for variant, color, style, name in (("all", BLUE, "-", "with clipping"), ("no clipping", ORANGE, "--", "without")):
        rows = [r for r in runs[task]["tuning"] if r["variant"] == variant]
        lrs = sorted({r["lr"] for r in rows})
        area = np.array([[r["area"] for r in rows if r["lr"] == lr] for lr in lrs])
        ax.errorbar(range(len(lrs)), area.mean(1), area.std(1, ddof=1) / area.shape[1] ** 0.5, color=color, ls=style, lw=2, marker="o", ms=4, label=name)
    ax.set(title=task, xlabel="step size", xticks=range(len(lrs)), xticklabels=[f"{lr:g}" for lr in lrs])
    ax.title.set_fontsize(11)
    ax.yaxis.set_major_formatter(minus)
axes[0].set_ylabel("average return in the training")
axes[0].legend(frameon=False, fontsize=10)
save(fig, "sizes")
