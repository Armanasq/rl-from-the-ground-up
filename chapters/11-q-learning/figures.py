"""Figures and the film of chapter 11. validate.py has to run before, it writes two of the files used here.   python figures.py [--no-film]"""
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
BLUE, ORANGE, GREY, GREEN = "#1c4f80", "#b0601a", "#636363", "#2f7d4f"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- how close the table gets
curves = json.loads((here / "results.json").read_text())["curves"]
fig, ax = plt.subplots(figsize=(6.6, 3.4))
for name, colour, style, text in (("0.5", ORANGE, "-", "α = 0.5"), ("0.1", ORANGE, "--", "α = 0.1"), ("0.02", ORANGE, ":", "α = 0.02"), ("1/n", BLUE, "--", "α = 1/n"), ("n^-0.7", BLUE, "-", "α = n$^{-0.7}$")):
    x = sorted(map(int, curves[name]))
    ax.plot(x, [curves[name][str(k)] for k in x], color=colour, ls=style, label=text)
ax.set(xscale="log", yscale="log", xlabel="random moves", ylabel="typical error of the table")
ax.set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
ax.minorticks_off()
ax.legend(frameon=False, fontsize=9)
save(fig, "error")

# ---------------------------------------------------------------- along the cliff
env, fig = s.cliff["Cliff"](), plt.figure(figsize=(6.6, 3.2))
ax = fig.gca()
for name, learn, colour in (("Sarsa, top row", s.cliff["sarsa"], BLUE), ("Q-learning, along the edge", s.q_on_cliff, ORANGE)):
    t = []
    for seed in range(200):
        rng, q = random.Random(seed), s.cliff["table"]()
        t.append([learn(env, q, 0.5, 0.1, rng) for _ in range(500)])
    ax.plot(np.arange(10, 501, 10), np.mean(t, 0).reshape(-1, 10).mean(1), color=colour, label=name)
ax.set(xlabel="episode", ylabel="average total", ylim=(-120, 0))
ax.legend(frameon=False, loc="lower right")
save(fig, "cliff")

# ---------------------------------------------------------------- two rooms
two = json.loads((here / "data/two.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), layout="constrained")
for i, (name, colour) in enumerate((("Q-learning", ORANGE), ("Double Q-learning", BLUE))):
    axes[0].plot(100 * np.array(two["entered"][i]), color=colour, label=name)
    axes[1].plot(two["believed"][i], color=colour)
axes[0].axhline(5, color="black", lw=1, ls="--")
axes[1].axhline(-0.1, color="black", lw=1, ls="--")
axes[0].set(title="learners that enter B, in %", xlabel="episode", ylim=(0, 100))
axes[1].set(title="believed value of entering B", xlabel="episode")
axes[0].legend(frameon=False)
save(fig, "two-rooms")

# ---------------------------------------------------------------- film: the table while it is learned
if "--no-film" not in sys.argv:
    flat, exact = s.Flat(), s.best_table(s.Flat())
    stops = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500, 1000, 2000]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=110, layout="constrained")
    writer = FFMpegWriter(fps=6, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    spot = {"up": (0.5, 0.2), "down": (0.5, 0.92), "left": (0.2, 0.57), "right": (0.8, 0.57)}
    with writer.saving(fig, here / "media/table.mp4", dpi=110):
        for k in stops:
            q, _ = s.q_learning(flat, k, 0.1, 0.1, seed=4)       # the same seed replays the same runs
            for ax, table, title in ((axes[0], q, f"after {k} run{'s' if k > 1 else ''}"), (axes[1], exact, "exact")):
                ax.clear()
                ax.set(xlim=(0, 4), ylim=(3, 0), aspect="equal", title=title)
                ax.axis("off")
                for row, text in enumerate(s.flat["MAP"]):
                    for col, c in enumerate(text):
                        ax.add_patch(Rectangle((col, row), 1, 1, fc={"#": "#b8b8b8", "x": "#e6b3ab", "s": "#d5ead9", "c": "#bfe0cc"}.get(c, "white"), ec="#333333", lw=.8))
                        if c not in s.ROOMS:
                            ax.text(col + .5, row + .55, {"s": "socket\n+3", "x": "stairs\n−10", "c": "charger\n+10", "#": ""}[c], ha="center", va="center", fontsize=10)
                            continue
                        values = table[s.ROOMS.index(c)]
                        ax.text(col + .06, row + .17, c, fontsize=10, color=GREY)
                        for a, v in zip(s.ACTIONS, values):
                            top = v == values.max() and values.min() < v
                            ax.text(col + spot[a][0], row + spot[a][1], f"{round(v, 1) + 0:.1f}".replace("-", "−"), ha="center", fontsize=10, color=BLUE if top else GREY, weight="bold" if top else "normal")
            for _ in range(24 if k == stops[-1] else 7):
                writer.grab_frame()
    plt.close(fig)
