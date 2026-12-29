"""Figures of chapter 68. validate.py has to run before, it writes data/figures.npz.   python figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
data = np.load(here / "data/figures.npz")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None}, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- all plans on one plane
points, line = data["points"], data["line"]
fig, ax = plt.subplots(figsize=(7, 3.9), layout="constrained")
ax.axvspan(0, 50, color="#e3efe6", lw=0)
ax.scatter(1000 * points[:, 1], points[:, 0], s=7, color=GREY, alpha=0.45, lw=0, rasterized=True)
ax.plot(1000 * line[:, 1], line[:, 0], "-o", color=ORANGE, lw=2, ms=6)
ax.plot(50, 3.046, "o", color=BLUE, ms=9)
ax.annotate("best under the rule,\nneeds a coin", (50, 3.046), (55, 3.75), color=BLUE, arrowprops={"arrowstyle": "-", "color": BLUE})
for (total, falls), text, dx, dy, side in zip(line, ("short way", "long way", "never falls"), (3, 2, 2.5), (0.0, 0.42, -0.22), ("left",) * 3):
    ax.text(1000 * falls + dx, total + dy, text, color=ORANGE, ha=side)
ax.set(xlim=(-2, 160), ylim=(-3, 4.4), xlabel="falls in 1000 runs", ylabel="average total")
save(fig, "plane")

# ---------------------------------------------------------------- forty learners
fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.9), layout="constrained", sharey=True)
for ax, (name, title) in zip(axes, (("right price", "right price, fixed"), ("price, rate 5", "learned price, rate 5"), ("price, rate 300", "learned price, rate 300"), ("ruled step", "ruled step"))):
    runs = 1000 * data[f"noisy {name}"]
    ax.plot(runs.T, color=GREY, lw=0.4, alpha=0.5, rasterized=True)
    ax.plot(runs.mean(axis=0), color=BLUE, lw=2)
    ax.axhline(50, color=ORANGE, ls="--", lw=1.2)
    ax.set_title(title, fontsize=11)
    ax.set(ylim=(0, 125), xlim=(0, 300), xlabel="step")
axes[0].set_ylabel("falls in 1000 runs")
save(fig, "learners")

# ---------------------------------------------------------------- the totals of two plans
fig, axes = plt.subplots(2, 1, figsize=(7, 4.2), layout="constrained", sharex=True)
for ax, name, title in zip(axes, ("mean_totals", "tail_totals"), ("best average, 3.46", "best worst tenth, average 1.67")):
    left = 0.1
    for total, p in data[name]:
        bad = min(p, left)
        left -= bad
        ax.bar(total, 100 * bad, color=ORANGE, width=0.8)
        ax.bar(total, 100 * (p - bad), bottom=100 * bad, color=BLUE, width=0.8)
    ax.set(xlim=(-18.6, 10.6), ylim=(0, 68), ylabel="% of the runs")
    ax.text(-18.3, 58, title, color=BLUE)
axes[0].annotate("the worst tenth\naverages −12.9", (-11, 8), (-16, 27), color=ORANGE, arrowprops={"arrowstyle": "-", "color": ORANGE})
axes[1].annotate("here −1.31", (-0.6, 5), (-6, 27), color=ORANGE, arrowprops={"arrowstyle": "-", "color": ORANGE})
axes[1].set_xlabel("total of a run")
save(fig, "totals")
