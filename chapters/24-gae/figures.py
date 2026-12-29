"""Figures of chapter 24. validate.py has to run before, it writes data/figures.npz.   python figures.py"""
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


# ---------------------------------------------------------------- error of the slope for every lambda
lam, bias, noise = data["lam"], data["bias"], data["noise"]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained")
for ax, runs, top in zip(axes, (10, 1000), (1.0, 0.3)):
    total = bias + noise / runs
    ax.plot(lam, bias, color=ORANGE, lw=2, label="bias")
    ax.plot(lam, noise / runs, color=BLUE, lw=2, label="noise")
    ax.plot(lam, total, color="black", lw=1.5, ls="--", label="both")
    ax.plot(lam[total.argmin()], total.min(), "o", color="black", ms=6)
    ax.set(xlabel="λ", ylim=(0, top), xlim=(0, 1.01))
    ax.set_title(f"{runs} runs", fontsize=11)
axes[0].set_ylabel("in multiples of the squared slope")
axes[0].legend(frameon=False, loc="upper left")
save(fig, "dial")


# ---------------------------------------------------------------- learning with the dial
fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.3), layout="constrained")
for ax, x, y, color in ((a, data["grid"], data["flat"], BLUE), (b, data["lams"], data["cart"], ORANGE)):
    ax.errorbar(x, y[:, 0], y[:, 1], color=color, marker="o", ms=5, lw=2, capsize=3)
    ax.set(xlabel="λ", xlim=(-0.03, 1.03))
a.set(ylabel="average return from A", ylim=(0, 2))
b.set(ylabel="moves until the pole falls", ylim=(0, 500))
a.set_title("the flat, tables", fontsize=11)
b.set_title("CartPole, networks", fontsize=11)
save(fig, "learning")
