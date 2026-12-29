"""Figures and the film of chapter 32. validate.py has to run before.   python figures.py [--no-film]"""
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
results = json.loads((here / "results.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the same learners against two axes
found = {int(n): np.array(x) for n, x in json.loads((here / "data/found.json").read_text()).items()}
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), layout="constrained", sharey=True)
for n, colour, style in ((0, ORANGE, "-"), (1, ORANGE, "--"), (5, BLUE, ":"), (50, BLUE, "-")):
    for ax, cost in zip(axes, (1, n + 1)):
        x = np.sort(found[n][:, 1]) * cost
        ax.step(x, 100 * np.arange(1, len(x) + 1) / len(x), color=colour, ls=style, where="post", label=f"n = {n}")
axes[0].set(xscale="log", xlabel="real moves", ylabel="learners that know a short way, in %", xlim=(100, 2e4))
axes[1].set(xscale="log", xlabel="updates", xlim=(100, 5e5))
axes[0].legend(frameon=False)
save(fig, "two-budgets")

# ---------------------------------------------------------------- worlds that change
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), layout="constrained")
for ax, name, when, title in ((axes[0], "worse", 1000, "the way is blocked"), (axes[1], "better", 3000, "a shortcut opens")):
    for kind, text, colour, style in (("plus", "bonus and untried moves", BLUE, "-"), ("untried", "untried moves only", BLUE, "--"), ("last", "plain Dyna-Q", ORANGE, "-"), ("bonus", "bonus only", ORANGE, "--")):
        y = results["worlds"][f"{name} {kind}"]["curve"]
        ax.plot(50 * np.arange(len(y)), y, color=colour, ls=style, label=text)
    ax.axvline(when, color="black", lw=1, ls=":")
    ax.set(xlabel="real moves", title=title, ylim=(0, None))
axes[0].set(ylabel="goals reached so far")
axes[0].legend(framealpha=1, edgecolor="none", fontsize=9)
save(fig, "changes")

# ---------------------------------------------------------------- order against chance
race = list(results["race"].values())
fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
fields = [x["fields"] for x in race]
ax.plot(fields, [x["dyna"][3] for x in race], "o-", color=ORANGE, label="Dyna-Q, remembered moves by chance")
ax.plot(fields, [x["sweeping"][3] for x in race], "o-", color=BLUE, label="prioritised sweeping")
ax.set(xscale="log", yscale="log", xlabel="fields in the hall", ylabel="updates after the first goal")
ax.set_xticks(fields, [str(x) for x in fields])
ax.minorticks_off()
ax.legend(frameon=False, fontsize=9)
save(fig, "order")

# ---------------------------------------------------------------- film: what is known while the second run is on
if "--no-film" not in sys.argv:
    SEED, films, hall = 4, {}, s.Hall(s.HALL)
    for n in (0, 5, 50):
        frames, first = [], []

        def watch(t, q, book, over):
            if over and not first:
                first.append(t)
            if first:
                frames.append(({c: list(row) for c, row in q.items()}, hall.cell if not over else hall.start))
                return t - first[0] == 400
        s.dyna_q(hall, 10 ** 5, n, 1, 0.1, 0.95, random.Random(SEED), watch=watch)
        films[n] = frames
    turn = {"up": "↑", "down": "↓", "left": "←", "right": "→"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=8, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "27", "-movflags", "+faststart"])
    stops = [*range(0, 41), *range(45, 101, 5), *range(110, 401, 10)]
    with writer.saving(fig, here / "media/spread.mp4", dpi=100):
        for k in stops:
            for ax, n in zip(axes, films):
                q, robot = films[n][k]
                ax.clear()
                ax.set(xlim=(0, 9), ylim=(6, 0), aspect="equal", title=f"{n} remembered moves per real one")
                ax.axis("off")
                for (r, c), mark in hall.marks.items():
                    row = q.get((r, c), [0, 0, 0, 0])
                    best = max(row)
                    shade = {"#": "#b8b8b8", "G": "#bfe0cc"}.get(mark) or plt.cm.Blues(0.75 * best)
                    ax.add_patch(Rectangle((c, r), 1, 1, fc=shade, ec="#555555", lw=.7))
                    if mark == "G" or best > 0:
                        ax.text(c + .5, r + .55, "goal" if mark == "G" else turn[s.ACTIONS[row.index(best)]], ha="center", va="center", fontsize=9 if mark == "G" else 14)
                    if (r, c) == hall.start:
                        ax.text(c + .06, r + .24, "start", fontsize=7)
                ax.plot(robot[1] + .5, robot[0] + .5, "o", ms=9, color=ORANGE, mec="white")
            fig.suptitle(f"{k} real moves after the first goal")
            for _ in range(16 if k == stops[-1] else 1):
                writer.grab_frame()
    plt.close(fig)
