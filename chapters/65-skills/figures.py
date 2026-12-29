"""Figures of chapter 65. validate.py has to run before, it writes data/figures.npz.   python figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY, LIGHT = "#1c4f80", "#b0601a", "#636363", "#a8a8a8"
data = np.load(here / "data/figures.npz")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None}, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- four learners, two goals
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True, layout="constrained")
looks = {"steps": ("moves", GREY, "-"), "look": ("look", BLUE, "-"), "plans": ("plans", ORANGE, "-"), "both": ("both", ORANGE, "--")}
for ax, goal, title in zip(axes, ("door", "corner"), ("goal: the bottom door", "goal: the far corner")):
    for how, (name, color, style) in looks.items():
        runs = data[f"{goal} {how}"]
        x, mean, se = 100 * np.arange(runs.shape[1]) / 1000, runs.mean(axis=0), runs.std(axis=0, ddof=1) / len(runs)**0.5
        ax.plot(x, mean, color=color, ls=style, lw=1.8, label=name)
        ax.fill_between(x, mean - se, mean + se, color=color, alpha=0.15, lw=0)
    ax.set(title=title, xlabel="moves, in thousands", xlim=(0, 40), ylim=(0, 1.02))
axes[0].set_ylabel("value, as a part of the best")
axes[1].legend(frameon=False, loc="lower right")
save(fig, "learners")

# ---------------------------------------------------------------- how useful the skills are
count, info, mean, near, *_ = data["useful"].T
fig, ax = plt.subplots(figsize=(6.6, 3.4), layout="constrained")
ax.plot(count, mean, "-o", color=BLUE, label="best skill for a place, as a part of the best value")
ax.plot(count, near, "-s", color=ORANGE, label="places where a skill has 90 % of the best value")
ax.axhline(float(data["aimless"]), color=GREY, ls="--", lw=1)
ax.text(32, float(data["aimless"]) - 0.02, "random moves, value", ha="right", va="top", color=GREY)
ax.set(xscale="log", xticks=count, xticklabels=[f"{c:.0f}" for c in count], xlabel="number of skills", ylim=(0, 1.02))
ax.minorticks_off()
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.18))
save(fig, "useful")
