"""Figures of chapter 30. validate.py has to run before, it writes data/figures.npz.   python figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY, LIGHT = "#1c4f80", "#b0601a", "#636363", "#a0a0a0"
data = np.load(here / "data/figures.npz")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the flat
fig, axes = plt.subplots(2, 1, figsize=(6.6, 5.0), layout="constrained", sharex=True)
for ax, column, name, limits in ((axes[0], 1, "reward of a run", (-52, 7)), (axes[1], 3, "moves of a run", (0, 62))):
    ax.plot(data["fine"], data["hot"][:, column], color=BLUE, lw=2)
    ax.axvline(0.7776, color=ORANGE, lw=1.5, ls="--")
    ax.set(ylabel=name, ylim=limits, xlim=(0, 0.8))
axes[0].text(0.68, -40, "beyond this line it never leaves", color=ORANGE, ha="right")
axes[1].set_xlabel("temperature")
save(fig, "flat")

# ---------------------------------------------------------------- the rail
rail = data["rail_auto"]
fig, axes = plt.subplots(3, 1, figsize=(6.6, 6.4), layout="constrained", sharex=True)
spread = 2 * np.exp(-1) / np.sqrt(2 * np.pi * np.e)
for ax, column, name, best, limits in zip(axes, range(3), ("push per metre", "spread", "temperature"), (0.5, spread, 1.6 * spread ** 2), ((0, 1.05), (0, 0.85), (0, 0.16))):
    ax.plot(100 * np.arange(len(rail)), rail[:, column], color=BLUE, lw=1, alpha=0.6)
    ax.axhline(best, color=ORANGE, lw=1.5, ls="--")
    ax.set(ylabel=name, ylim=limits, xlim=(0, 100 * (len(rail) - 1)))
axes[2].set_xlabel("moves")
save(fig, "rail")

# ---------------------------------------------------------------- the pendulum
fig, axes = plt.subplots(2, 1, figsize=(6.8, 6.0), layout="constrained", sharex=True)
for name, color, style, label in (("automatic", BLUE, "-", "automatic"), ("wrong way", BLUE, ":", "automatic, wrong sign"), ("automatic, rewards a tenth", ORANGE, "-", "automatic, rewards a tenth"), ("fixed at 1", GREY, "-", "fixed at 1"), ("no correction", LIGHT, "-", "without the correction")):
    y = data[f"pendulum {name}"]
    x, mean, error = 0.5 * np.arange(len(y)), y.mean(axis=2), y.std(axis=2, ddof=1) / y.shape[2] ** 0.5
    axes[0].plot(x, mean[:, 0], color=color, lw=2, ls=style, label=label)
    axes[0].fill_between(x, mean[:, 0] - error[:, 0], mean[:, 0] + error[:, 0], color=color, alpha=0.2, lw=0)
    axes[1].plot(x, np.exp(np.log(y[:, 1]).mean(axis=1)), color=color, lw=2, ls=style)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, loc="outside upper center", ncols=2)
axes[0].set(ylabel="reward of a run", ylim=(-1700, 0))
axes[1].set(ylabel="temperature", yscale="log", xlabel="moves, in thousands", xlim=(0, None))
save(fig, "pendulum")
