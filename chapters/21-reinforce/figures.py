"""Figures of chapter 21. validate.py has to run before, it writes data/figures.npz.   python figures.py"""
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


# ---------------------------------------------------------------- learning in the flat
fig, ax = plt.subplots(figsize=(6.8, 3.6), layout="constrained")
for name, color in (("whole return", GREY), ("return to go", ORANGE), ("table of averages", BLUE)):
    mean, error = data[f"flat {name}"]
    x = 10 * np.arange(len(mean))
    ax.plot(x, mean, color=color, lw=2, label={"table of averages": "return to go minus a learned table"}.get(name, name))
    ax.fill_between(x, mean - error, mean + error, color=color, alpha=0.25, lw=0)
ax.legend(frameon=False, loc="lower right")
ax.set(xlabel="runs", ylabel="value of A", ylim=(-13, 3))
save(fig, "flat")

# ---------------------------------------------------------------- CartPole
fig, ax = plt.subplots(figsize=(6.8, 3.8), layout="constrained")
for name, color, style, text in (("none", ORANGE, "-", "no baseline"), ("average", LIGHT, "-", "one average"), ("value", BLUE, "-", "learned value"), ("within run", GREY, "--", "within the run")):
    rows = data[f"cart {name}"]
    x = (np.arange(rows.shape[1]) + 0.5) * 2
    mean, error = np.nanmean(rows, axis=0), np.nanstd(rows, axis=0, ddof=1) / len(rows) ** 0.5
    ax.plot(x, mean, color=color, ls=style, lw=2, label=text)
    ax.fill_between(x, mean - error, mean + error, color=color, alpha=0.2, lw=0)
ax.axhline(500, color=GREY, lw=0.8, ls=":")
ax.legend(frameon=False, loc="lower right")
ax.set(xlabel="moves used, in thousands", ylabel="moves until the pole falls", ylim=(0, 520), xlim=(0, 50))
save(fig, "cartpole")
