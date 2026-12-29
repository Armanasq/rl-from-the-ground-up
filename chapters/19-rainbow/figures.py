"""Figures and the film of chapter 19, from data/runs.json and results.json.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
runs, perfect = json.loads((here / "data/runs.json").read_text()), json.loads((here / "results.json").read_text())["perfect"]
PARTS = ("double", "priority", "dueling", "steps", "bins", "noisy")
tests = {k: np.array(v["tests"]) for k, v in runs.items() if k != "film"}


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def curve(ax, name, colour, style="-", text=None):
    y = 100 * np.vstack([np.full((1, tests[name].shape[1]), 0.1), tests[name]])
    x, middle, error = 250 * np.arange(len(y)), y.mean(1), y.std(1, ddof=1) / y.shape[1] ** 0.5
    ax.plot(x, middle, color=colour, ls=style, lw=1.8, label=text or name)
    ax.fill_between(x, middle - error, middle + error, color=colour, alpha=0.18, lw=0)


# ---------------------------------------------------------------- one picture or two
fig, ax = plt.subplots(figsize=(6.2, 3.2), layout="constrained")
curve(ax, "plain", BLUE, text="two pictures")
curve(ax, "one picture", ORANGE)
ax.axhline(100 * perfect, color="black", lw=0.8, ls="--")
ax.text(3000, 100 * perfect + 1.5, "best possible", ha="right", fontsize=10)
ax.set(xlabel="updates", ylabel="balls caught, %", ylim=(0, 95))
ax.legend(frameon=False, loc="lower right")
save(fig, "stack")

# ---------------------------------------------------------------- all, plain, and all without one part
fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.9), sharex=True, sharey=True, layout="constrained")
for ax, part in zip(axes.flat, PARTS):
    curve(ax, "plain", GREY, ":")
    curve(ax, "all", BLUE)
    curve(ax, f"all without {part}", ORANGE)
    ax.axhline(100 * perfect, color="black", lw=0.6, ls="--")
    ax.set_title(f"without {part.capitalize()}", fontsize=11)
for ax in axes[1]:
    ax.set_xlabel("updates")
for ax in axes[:, 0]:
    ax.set_ylabel("balls caught, %")
save(fig, "parts")

# ---------------------------------------------------------------- film: the same network at three moments
if "--no-film" not in sys.argv:
    frames, fps = runs["film"]["frames"], 5
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.6), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    names, caught = [f"after {250 * k} updates" for k in (1, 4, 12)], [0, 0, 0]
    with writer.saving(fig, here / "media/learning.mp4", dpi=100):
        for t in range(len(frames[0])):
            for i, ax in enumerate(axes):
                picture, q = np.array(frames[i][t][0]).reshape(10, 10), frames[i][t][1]
                caught[i] += picture[9].max() == 3                                 # 1 for the paddle and 2 for a ball
                ax.clear()
                shown = np.ones((10, 10, 3))
                shown[picture == 1] = matplotlib.colors.to_rgb(BLUE)
                shown[picture >= 2] = matplotlib.colors.to_rgb(ORANGE)
                ax.imshow(shown, extent=(0, 10, 10, 0))
                ax.set(xticks=[], yticks=[], title=names[i], xlabel=f"caught {caught[i]}\nleft {q[0]:.2f}, stay {q[1]:.2f}, right {q[2]:.2f}")
                ax.spines[["top", "right"]].set_visible(True)
            writer.grab_frame()
    plt.close(fig)
