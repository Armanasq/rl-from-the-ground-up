"""Draws the figures and the film of chapter 61 from results.json and data/film.json. Needs matplotlib, and ffmpeg for the film."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#8a8a8a"
r, film = json.loads((here / "results.json").read_text()), {k: np.array(v) for k, v in json.loads((here / "data/film.json").read_text()).items()}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- one run against two halves
split = {float(k): v for k, v in r["split"].items()}
fig, ax = plt.subplots(figsize=(6.6, 3.4))
for i, (colour, style, word) in enumerate(((BLUE, "-", "one run"), (GREY, "-", "half a run"), (ORANGE, "-", "the better half, chosen by a perfect judge"))):
    ax.plot(list(split), [v[i] for v in split.values()], style, marker="o", ms=4, color=colour, label=word)
ax.set(xlabel="step size", ylabel="mean score of six tasks", ylim=(0.4, 1))
ax.legend(frameon=False, loc="lower left")
save(fig, "split")


# ---------------------------------------------------------------- bad moments, one row for each run
def raster(ax, x, title, upto=None):
    """x has a row for each moment, 100 moves apart, and a column for each run."""
    ax.clear()
    ax.set(xlim=(50, 1550), ylim=(60, 0), xlabel="moves", title=title)
    ax.set_yticks([])
    ax.title.set_fontsize(11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    t, run = np.nonzero(x[:upto] < 0.5)
    ax.hlines(run + 0.5, 100 * t + 55, 100 * t + 145, color=ORANGE, lw=3)
    t, run = np.nonzero(x[:upto] >= 0.5)
    ax.hlines(run + 0.5, 100 * t + 55, 100 * t + 145, color=BLUE, lw=1.2, alpha=.35)


fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.2), sharey=True)
raster(axes[0], film["last"], "last table")
raster(axes[1], film["mean"], "mean table of the last quarter")
axes[0].set_ylabel("60 runs")
save(fig, "moments")

# ---------------------------------------------------------------- the main run
fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 3.3), width_ratios=(1.6, 1))
tasks = list(r["moments"])
for learner, colour, mark, word, away in (("last", ORANGE, "o", "last table", -.24), ("falling", GREY, "s", "falling step", -.08), ("cooled", GREY, "^", "cooled step", .08), ("averaged", BLUE, "D", "mean table", .24)):
    a.plot(np.arange(6) + away, 100 * np.array(r["main"][learner]["bad by task"]), mark, color=colour, ms=5, label=word)
a.set_xticks(range(6), tasks, fontsize=9)
a.set(ylabel="runs with a score below 0.5, in %", ylim=(-.6, 16))
a.legend(frameon=False, fontsize=9, ncols=4, loc="lower left", bbox_to_anchor=(-.05, 1), columnspacing=1, handletextpad=.1)
b.axvspan(-.02, .02, color=GREY, alpha=.2, lw=0)
b.axvline(0, color="black", lw=.8)
for y, (name, (d, low, high, _)) in enumerate(r["comparisons"].items()):
    b.plot([low, high], [y, y], color=BLUE, lw=3)
    b.plot(d, y, "o", color=BLUE)
b.set_yticks([0, 1], [f"mean table\nminus {'last table' if 'last' in n else 'cooled step' if 'cooled' in n else 'falling step'}" for n in r["comparisons"]])
b.set(ylim=(1.6, -.6), xlabel="difference in score")
save(fig, "result")

# ---------------------------------------------------------------- the film: the moments appear one after another
fig, axes = plt.subplots(1, 2, figsize=(7.68, 4.68), dpi=100, sharey=True)
writer = FFMpegWriter(fps=2, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart"])
(here / "media").mkdir(exist_ok=True)
with writer.saving(fig, here / "media/moments.mp4", 100):
    for frame in range(1, 16 + 6):
        k = min(frame, 15)
        for ax, x, title in zip(axes, (film["last"], film["mean"]), ("last table", "mean table of the last quarter")):
            raster(ax, x, f"{title}, {100 * k} moves", k)
        fig.tight_layout()
        writer.grab_frame()
plt.close(fig)
