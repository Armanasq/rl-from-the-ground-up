"""Figures and the film of chapter 17. validate.py has to run before, it writes data/runs.json.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#8a8a8a"
runs = {tuple(k.split("|")): v for k, v in json.loads((here / "data/runs.json").read_text()).items()}


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- replayed steps
rooms = np.array(sorted({int(k[2]) for k in runs if k[0] == "table"}))
stored = 2 ** (rooms + 1) - 2
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True, layout="constrained")
for ax, alpha, title in zip(axes, ("1", "0.25"), ("step size 1", "step size 1/4")):
    for choice, colour, name in (("chance", BLUE, "by chance"), ("urgency", ORANGE, "by urgency"), ("oracle", GREY, "largest error now")):
        y = [runs["table", choice, str(n), alpha] for n in rooms]
        ax.plot(stored, [np.mean(v) for v in y], "o-", color=colour, ms=5, lw=2, label=name)
        if choice != "oracle":
            ax.fill_between(stored, [np.quantile(v, 0.1) for v in y], [np.quantile(v, 0.9) for v in y], color=colour, alpha=0.15, lw=0)
    ax.set(xscale="log", yscale="log", ylim=(1, 1e5), title=title, xlabel="steps in the memory")
axes[0].set(ylabel="replayed steps")
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "spread")

# ---------------------------------------------------------------- runs until the treasure
fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
n = np.arange(2, 15)
ax.plot(n, np.log(0.5) / np.log(1 - 0.5 ** n), color=GREY, lw=1.5, ls="--", label="random buttons, exact")
for hold, colour, name in (("0", BLUE, "a new table in every step"), ("1", ORANGE, "one table for the whole run")):
    data = {int(k[1]): v for k, v in runs.items() if k[0] == "tables" and k[2] == hold}
    x = sorted(data)
    ax.plot(x, [np.median(data[i]) for i in x], "o-", color=colour, lw=2, ms=5, label=name)
    ax.fill_between(x, [np.quantile(data[i], 0.1) for i in x], [np.quantile(data[i], 0.9) for i in x], color=colour, alpha=0.15, lw=0)
ax.set(yscale="log", xlabel="rooms", ylabel="median runs until the treasure", xlim=(1, 51), ylim=(1, 2e4))
ax.legend(frameon=False, fontsize=9, loc="lower right")
save(fig, "tables")

# ---------------------------------------------------------------- film: how the news travels
if "--no-film" not in sys.argv:
    n, every, frames = 8, 60, 150
    goal, paths, seen = 0.9 ** np.arange(n - 1, -1, -1), {}, {}
    for name, choose in (("chance", s.by_chance), ("urgency", s.by_urgency)):
        rng, steps, q = np.random.default_rng(3), s.all_runs(n), np.zeros((n + 1, 2))
        urgency, paths[name] = np.ones(len(steps)), [np.zeros(n)]
        for t in range(1, every * frames + 1):                   # the loop of spread(), which keeps no record
            room, right = steps[i := choose(q, steps, urgency, rng, 0.9)]
            error = s.surprise(q, room, right, 0.9)
            q[room, right] += 0.25 * error
            urgency[i] = abs(error)
            if t % every == 0:
                paths[name].append(q[:n, 1].copy())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=100, sharey=True, layout="constrained")
    writer = FFMpegWriter(fps=15, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/news.mp4", dpi=100):
        for t in [*range(frames + 1), *[frames] * 30]:
            for ax, name, colour in zip(axes, paths, (BLUE, ORANGE)):
                ax.clear()
                ax.bar(np.arange(1, n + 1), paths[name][t], color=colour, width=0.7)
                ax.hlines(goal, np.arange(1, n + 1) - 0.45, np.arange(1, n + 1) + 0.45, color="black", lw=2)
                ax.set(ylim=(0, 1.1), xticks=range(1, n + 1), xlabel="room, the treasure is behind room 8", title=f"replayed by {name}")
            axes[0].set(ylabel="value of the right button")
            fig.suptitle(f"after {every * t} replayed steps")
            writer.grab_frame()
    plt.close(fig)
    print({k: [int(every * np.argmax([np.abs(p - goal).max() < 0.05 for p in v]))] for k, v in paths.items()})
