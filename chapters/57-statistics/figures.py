"""Draws the figures and the film of chapter 57 from data/runs.json and results.json. Needs matplotlib, and ffmpeg for the film."""
import json
import runpy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#8a8a8a"
page, results = json.loads((here / "data/runs.json").read_text()), json.loads((here / "results.json").read_text())
s = runpy.run_path(str(here / "scratch.py"))
runs = {k: np.repeat(v, c) for k, (v, c) in page["runs"].items()}
NS = [3, 5, 10, 30]


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- what the seed decides
fig, axes = plt.subplots(2, 1, figsize=(6.6, 3.6), sharex=True)
for ax, key, name, colour in zip(axes, ("flat, q-learning", "flat, sarsa"), ("Q-learning", "Sarsa"), (BLUE, ORANGE)):
    x = runs[key]
    ax.hist(x, np.linspace(-0.65, 1.0, 67), weights=np.full(len(x), 100 / len(x)), color=colour)
    ax.axvline(x.mean(), color="black", lw=1, ls="--")
    ax.set(ylabel="% of runs", ylim=(0, 42))
    ax.set_title(f"{name}, mean {x.mean():.2f}", loc="left", fontsize=11)
axes[1].set_xlabel("score of a run, 0 = random robot, 1 = best policy")
fig.tight_layout()
save(fig, "seeds")

# ---------------------------------------------------------------- coverage
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
for ax, key, name in zip(axes, ("normal", "flat, q-learning", "maze, q-learning"), ("normal numbers", "Q-learning, flat", "Q-learning, maze")):
    for method, colour, mark in (("t", BLUE, "o"), ("bootstrap", ORANGE, "s")):
        ax.plot(range(4), [100 * page["coverage"][key][method][str(n)] for n in NS], color=colour, marker=mark, label={"t": "t interval", "bootstrap": "bootstrap"}[method])
    ax.axhline(95, color=GREY, lw=1, ls="--")
    ax.set(xticks=range(4), xticklabels=NS, xlabel="runs", ylim=(0, 100))
    ax.set_title(name, fontsize=11)
axes[0].set_ylabel("intervals with the truth, %")
axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout()
save(fig, "coverage")

# ---------------------------------------------------------------- the profile
fig, ax = plt.subplots(figsize=(6.2, 3.1))
levels = np.linspace(-0.2, 1.0, 601)
for key, name, colour in (("flat, q-learning 0.2", "α = 0.2", BLUE), ("flat, q-learning", "α = 0.5", ORANGE)):
    ax.plot(levels, 100 * s["profile"](runs[key], levels), color=colour, label=name)
ax.set(xlabel="score τ", ylabel="runs above τ, %", ylim=(0, 102), xlim=(-0.2, 1.0))
ax.legend(frameon=False, loc="lower left")
save(fig, "profile")

# ---------------------------------------------------------------- the film: a hundred experiments with five runs
rng = np.random.default_rng(5)
x = runs["flat, q-learning"]
draws = rng.choice(x, size=(100, 5))
low, high = s["t_interval"](draws)
hit = (low <= x.mean()) & (x.mean() <= high)
fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=120)
ax.axhline(x.mean(), color="black", lw=1)
ax.set(xlim=(-1, 100), ylim=(-0.4, 1.6), xlabel="experiment with five runs", ylabel="score")
text = ax.set_title("0 of 0", loc="left", fontsize=11)
fig.tight_layout()
writer = FFMpegWriter(fps=10, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart"])
with writer.saving(fig, str(here / "media/hundred.mp4"), 120):
    for i in range(100):
        colour = BLUE if hit[i] else ORANGE
        ax.plot([i, i], [max(low[i], -.4), min(high[i], 1.6)], color=colour, lw=2.2)
        ax.plot(np.full(5, i), draws[i], ".", color="black", ms=2.5)
        text.set_text(f"{hit[:i + 1].sum()} of {i + 1} intervals contain the true mean {x.mean():.2f}")
        writer.grab_frame()
    for _ in range(25):
        writer.grab_frame()
print("film:", hit.sum(), "of 100")
