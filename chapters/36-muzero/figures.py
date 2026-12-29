"""Figures and the film of chapter 36. validate.py has to run before.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#737373"
r = json.loads((here / "results.json").read_text())


def save(fig, name):
    (here / "figures").mkdir(exist_ok=True)
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def line(ax, x, rows, colour, text, style="o-"):
    """Mean over the learners, with a standard error."""
    y = 100 * np.array(rows, float)
    ax.errorbar(x, y.mean(0), y.std(0, ddof=1) / len(y) ** 0.5, fmt=style, ms=4, capsize=2, color=colour, label=text)


def ladder(ax, group, way, colour, text, style="o-"):
    steps = r[group]["ladder"][way]
    line(ax, [int(n) for n in steps], np.array(list(steps.values())).T, colour, text, style)


def curve(ax, group, way, column, colour, text, style="o-"):
    line(ax, [50 * row[0] for row in r[group]["curve"][0]], [[row[column][way] for row in learner] for learner in r[group]["curve"]], colour, text, style)


def simulations(ax):
    ax.set(xscale="log", xlabel="simulations for a decision", xticks=[1, 3, 10, 30, 100, 300], xticklabels=[1, 3, 10, 30, 100, 300])
    ax.minorticks_off()


# ---------------------------------------------------------------- learning with the rules
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained", sharey=True)
curve(axes[0], "opening", "rules", 1, ORANGE, "first hunch")
curve(axes[0], "opening", "rules", 2, BLUE, "25 simulations")
axes[0].set(xlabel="games played against itself", ylabel="wrong decisions in %", ylim=(0, 72))
axes[0].legend(frameon=False)
for key, colour, text in (("blank", GREY, "a judge that knows nothing"), ("chance", "black", "random games (chapter 33)")):
    axes[1].plot([int(n) for n in r[key]], [100 * v for v in r[key].values()], "s--", ms=4, color=colour, label=text)
ladder(axes[1], "opening", "rules", BLUE, "network, after 3000 games")
simulations(axes[1])
axes[1].legend(frameon=False, loc="upper right", fontsize=9.5)
save(fig, "learning")

# ---------------------------------------------------------------- with and without the rules
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained", sharey=True)
curve(axes[0], "muzero", "imagined", 2, ORANGE, "imagined games")
curve(axes[0], "opening", "rules", 2, BLUE, "with the rules")
axes[0].set(xlabel="games played against itself", ylabel="wrong decisions in %", ylim=(0, 72))
axes[0].legend(frameon=False)
ladder(axes[1], "muzero", "imagined", ORANGE, "learned without rules, thinks without rules")
ladder(axes[1], "muzero", "rules", GREY, "learned without rules, thinks with rules", "s--")
ladder(axes[1], "opening", "rules", BLUE, "learned and thinks with rules")
simulations(axes[1])
axes[1].legend(frameon=False, fontsize=9.5)
save(fig, "imagined")

# ---------------------------------------------------------------- what the imagined state contains
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
inner = r["muzero"]["inside"]
line(axes[0], range(5), [[row["wrong"] for row in x["depth"]] for x in inner], ORANGE, "learned from its own games")
axes[0].plot(range(5), [100 * row["wrong"] for row in r["taught"]["inside"]["depth"]], "s--", ms=4, color=BLUE, label="told the exact answers")
axes[0].set(xlabel="imagined moves before the decision", ylabel="wrong first hunches in %", ylim=(0, None), xticks=range(5))
axes[0].legend(frameon=False)
for name, colour, text, style in (("trained", ORANGE, "learned from its own games", "o-"), ("untrained", GREY, "untrained", "s--")):
    line(axes[1], range(6), [[row[0] for row in x["read"][name]] for x in inner], colour, text, style)
axes[1].plot(range(6), [100 * row[0] for row in r["taught"]["inside"]["read"]["trained"]], "s--", ms=4, color=BLUE, label="told the exact answers")
axes[1].plot(range(6), [100 * row[1] for row in r["taught"]["inside"]["read"]["trained"]], ":", color="black", label="always the most common content")
axes[1].set(xlabel="imagined moves", ylabel="cells read correctly in %", ylim=(0, 104))
axes[1].legend(frameon=False, fontsize=9.5)
save(fig, "inside")

# ---------------------------------------------------------------- film: the hunch runs after the search
if "--no-film" not in sys.argv:
    (here / "media").mkdir(exist_ok=True)
    frames = r["film"]["opening"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.3), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=5, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "25", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/hunch.mp4", dpi=100):
        for k, pair in enumerate(frames):
            for ax, shares, title in zip(axes, pair, ("first hunch of the network", "visits of 25 simulations")):
                ax.clear()
                ax.set(xlim=(0, 3), ylim=(3, 0), aspect="equal", title=title)
                ax.axis("off")
                for cell, share in enumerate(shares):
                    y, x = divmod(cell, 3)
                    ax.add_patch(Rectangle((x, y), 1, 1, fc=plt.cm.Blues(0.8 * share), ec="black", lw=1))
                    ax.text(x + .5, y + .5, "X" if cell == 0 else f"{100 * share:.0f} %", ha="center", va="center", fontsize=26 if cell == 0 else 13, color="white" if share > 0.6 else "black")
            fig.suptitle(f"after {50 * (k + 1)} games. O to move, only the centre holds the draw")
            for _ in range(12 if k == len(frames) - 1 else 1):
                writer.grab_frame()
    plt.close(fig)
