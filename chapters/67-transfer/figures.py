"""Figures of chapter 67. validate.py has to run before, it writes results.json and data/figures.npz.   python figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None}, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- how many old plans
library = {int(k): v for k, v in json.loads((here / "results.json").read_text())["library"].items()}
sizes, (share, mixed, single) = list(library), np.array(list(library.values())).T
fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
axes[0].plot(sizes, 100 * share, "-o", color=BLUE, lw=2)
axes[0].set(ylim=(0, 104), xlabel="number of old plans", ylabel="% of new prices", xticks=sizes, title="combined plan is the best")
axes[1].plot(sizes, mixed, "-o", color=BLUE, lw=2)
axes[1].plot(sizes, single, "--s", color=ORANGE, lw=2)
axes[1].text(2.6, 0.85, "best old plan", color=ORANGE)
axes[1].annotate("combined plan", (3, mixed[2]), (4.2, 0.47), color=BLUE, arrowprops={"arrowstyle": "-", "color": BLUE, "lw": 0.8})
axes[1].set(ylim=(0, None), xlabel="number of old plans", ylabel="lost against the best plan", xticks=sizes, title="average total that is missing")
save(fig, "library")

# ---------------------------------------------------------------- the race
data = np.load(here / "data/figures.npz")
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
for name, text, colour, line, at in (("equal chances", "equal chances", GREY, "-", (7.5, 2.0)), ("0 steps", "best single policy", "k", "--", (21, 1.15)), ("1 step", "start for one step", ORANGE, "-.", (20, 2.85)), ("3 steps", "start for three steps", BLUE, "-", (5.2, 3.72))):
    mean, se = data[f"runs {name}"], data[f"se {name}"]
    ax.plot(mean, color=colour, ls=line, lw=2)
    ax.fill_between(range(len(mean)), mean - 2 * se, mean + 2 * se, color=colour, alpha=0.18, lw=0)
    ax.text(*at, text, color=colour)
ax.axhline(float(data["told"]), color="k", lw=1, ls=":")
ax.text(0.3, 5.3, "told the job", fontsize=10)
ax.set(xlim=(0, 30), ylim=(-5, 5.8), xlabel="steps, each from 20 runs", ylabel="average total after the step")
save(fig, "race")
