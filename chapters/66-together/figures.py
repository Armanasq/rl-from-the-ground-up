"""Figures of chapter 66. validate.py has to run before, it writes data/figures.npz.   python figures.py"""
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


# ---------------------------------------------------------------- indifference
fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
p = np.linspace(0, 1, 50)
for ax, lines, best, text, x in ((axes[0], (2 - 3 * p, 2 * p - 1), np.maximum, "cat sits left with this chance", 0.6), (axes[1], (1 - 2 * p, 3 * p - 1), np.minimum, "robot goes left with this chance", 0.4)):
    ax.plot(p, best(*lines), color=ORANGE, lw=6, alpha=0.35)
    ax.plot(p, lines[0], color=BLUE, lw=2)
    ax.plot(p, lines[1], color=BLUE, lw=2, ls="--")
    ax.plot(x, 0.2, "o", color="k", ms=6)
    ax.set(xlabel=text, ylabel="average pay of the robot", ylim=(-1.15, 2.1), xlim=(0, 1))
axes[0].text(0.09, 1.86, "robot left", color=BLUE)
axes[0].text(0.2, -0.95, "robot right", color=BLUE)
axes[1].text(0.62, -0.98, "cat left", color=BLUE)
axes[1].text(0.62, 1.62, "cat right", color=BLUE)
save(fig, "indifferent")

# ---------------------------------------------------------------- who lifts
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
pays = data["pays"]
ax.step([0, 6.97, 6.97, 21], [0, 0, 100, 100], color=ORANGE, lw=2)
ax.plot(pays, 100 * data["small"], "-o", color=BLUE, lw=2)
ax.plot(pays, 100 * data["large"], "--s", color=GREY, lw=1.5, ms=5)
ax.axvline(12, color="k", lw=0.8, ls=":")
ax.text(1.2, 88, "nearest\nrising table", color=ORANGE)
ax.text(14, 104, "small starting numbers", color=BLUE)
ax.text(13.6, 55, "large starting numbers", color=GREY)
ax.text(12.15, 3, "average pay\nof lifting = 12", fontsize=9.5)
ax.set(xlim=(1, 20.6), ylim=(-3, 112), xticks=range(2, 21, 2), xlabel="pay for lifting together", ylabel="% of learners that lift")
save(fig, "lift")
