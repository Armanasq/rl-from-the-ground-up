"""Figures and the film of chapter 33. validate.py has to run before.   python figures.py [--no-film]"""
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


def draw(ax, state, note=lambda cell: None):
    """A board, with a colour and a text for the empty cells."""
    ax.set(xlim=(0, 3), ylim=(3, 0), aspect="equal")
    ax.axis("off")
    for cell, mark in enumerate(state):
        r, c = divmod(cell, 3)
        colour, text = note(cell) or ("none", "")
        ax.add_patch(Rectangle((c, r), 1, 1, fc=colour, ec="black", lw=1))
        ax.text(c + .5, r + .5, text if mark == "." else mark, ha="center", va="center", fontsize=9 if mark == "." else 22)


# ---------------------------------------------------------------- two positions
fig, axes = plt.subplots(1, 4, figsize=(9, 2.9), layout="constrained", width_ratios=(1, 2, 1, 2))
for k, (name, state) in enumerate((("block", s.BLOCK), ("corners", s.CORNERS))):
    good = s.good_moves(s.Rows(), state, {})
    draw(axes[2 * k], state, lambda cell: ("#d5e6da", "good") if cell in good else ("#f1d9c6", "loses") if state[cell] == "." else None)
    ax = axes[2 * k + 1]
    for how, colour, text in (("tell", BLUE, "with a tree"), ("flat", ORANGE, "without")):
        x = results["grow"][name][how]
        ax.plot([int(n) for n in x], [100 * v for v in x.values()], "o-", ms=4, color=colour, label=text)
    ax.set(xscale="log", ylim=(0, 104), xlabel="simulations", ylabel="good decisions in %" if k == 0 else "")
axes[1].legend(frameon=False, loc="lower right")
save(fig, "two-positions")

# ---------------------------------------------------------------- wrong decisions
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), layout="constrained", sharey=True)
for ax, name, limit in zip(axes, results["wrong"], ("tic-tac-toe 5", "drop game 8")):
    for how, colour, text in (("flat", ORANGE, "random games, no tree"), ("tell", BLUE, "tree")):
        x = results["wrong"][name][how]
        y = np.array([v[0] for v in x.values()])
        ax.errorbar([int(n) for n in x], 100 * y, 100 * (y * (1 - y) / results["sample"]) ** 0.5, fmt="o-", ms=4, capsize=2, color=colour, label=text)
    ax.axhline(100 * results["endless random games"][limit]["wrong share"], color=ORANGE, lw=1)
    ax.set(xscale="log", xlabel="simulations for a decision", title={"drop game": "four in a row on 4 × 4"}.get(name, name), ylim=(0, None))
axes[0].set(ylabel="wrong decisions in %")
axes[1].legend(frameon=False)
save(fig, "wrong")

# ---------------------------------------------------------------- film: averages in the trap
if "--no-film" not in sys.argv:
    game, state = s.Rows(), s.CORNERS
    moves, good = game.moves(state), s.good_moves(game, state, {})
    stops = [6 * k for k in range(1, 21)] + sorted({6 * round(v / 6) for v in np.geomspace(132, 3000, 50)})
    rng, heap = random.Random(2), {m: [] for m in moves}
    for k in range(3000):
        m = moves[k % 6]
        heap[m].append(-s.rollout(game, game.play(state, m), rng))
    colour = lambda v: plt.cm.RdBu(0.5 + 0.66 * max(-0.5, min(0.5, v)))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.4), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=6, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "25", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/growth.mp4", dpi=100):
        for n in stops:
            root = s.search(game, state, n, 1.4, random.Random(2))
            flat = {m: (n // 6, float(np.mean(heap[m][:n // 6]))) for m in moves}
            tree = {m: (child.n, child.total / child.n) for m, child in root.children.items()}
            for ax, data, title in zip(axes, (flat, tree), ("random games, no tree", "tree")):
                ax.clear()
                draw(ax, state, lambda cell: (colour(data[cell][1]), f"{data[cell][1]:+.2f}\n{data[cell][0]} visit{'s' * (data[cell][0] != 1)}\n{'draw' if cell in good else 'loses'}") if cell in data else None)
                ax.set_title(title)
            fig.suptitle(f"{n} simulations. O to move, average result for O")
            for _ in range(14 if n == stops[-1] else 1):
                writer.grab_frame()
    plt.close(fig)
