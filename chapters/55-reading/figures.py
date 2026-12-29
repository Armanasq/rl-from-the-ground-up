"""Figures and film of chapter 55, from data/scores.json and data/kept.json.   python figures.py [--film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def repeat():
    """Our version of the right column of Figure 2, with the printed averages."""
    printed = [(0.61, -0.02), (0.47, 0.02), (3.35, -0.02)]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7), layout="constrained")
    for ax, (name, (truth, degree)), numbers in zip(axes, s.ROWS.items(), printed):
        q = s.estimates(truth, degree)
        best = q.argmax(0)
        second = q[np.where(best < 5, best + 5, best - 5), np.arange(len(s.GRID))]
        ax.axhline(0, color="black", lw=0.7)
        ax.plot(s.GRID, q.max(0) - truth(s.GRID), color=ORANGE, lw=1.6, label="highest estimate")
        ax.plot(s.GRID, second - truth(s.GRID), color=BLUE, lw=1.2, label="second opinion")
        ax.set(xlabel="state")
        ours = s.two_errors(truth, degree)
        ax.text(0.5, 1.24, name.replace("exp(-s²)", "exp(−s²)"), transform=ax.transAxes, ha="center")
        for y, k, colour in ((1.13, 0, ORANGE), (1.03, 1, BLUE)):
            ax.text(0.5, y, f"printed {numbers[k]:+.2f}, ours {ours[k]:+.2f}".replace("-", "−"), transform=ax.transAxes, ha="center", fontsize=9, color=colour)
    axes[0].set_ylabel("error of the estimate")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "repeat")


def kept():
    """Every test of 20 runs, the best test of each, and what the chosen networks do in a new test."""
    runs = json.loads((here / "data/kept.json").read_text())
    tests, again = np.array([r["tests"] for r in runs]), np.array([r["again"] for r in runs])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.1), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]})
    at = np.arange(1, tests.shape[1] + 1)
    a.plot(at, tests.T, color=GREY, lw=0.8, alpha=0.45)
    a.plot(at[tests.argmax(1)], tests.max(1), "o", color=ORANGE, ms=5, label="best test of each run")
    a.plot(np.full(len(tests), at[-1]), tests[:, -1], "s", color=BLUE, ms=4, label="last test of each run")
    a.set(xlabel="moves of training, in thousands", ylabel="how long the poles stay up", ylim=(0, 640))
    a.set_yticks(range(0, 501, 100))
    a.legend(frameon=False, fontsize=9, loc="upper right", ncols=2, columnspacing=1)
    columns = [tests.max(1), again[:, 0], tests[:, -1], again[:, 1]]
    for x, (v, colour) in enumerate(zip(columns, (ORANGE, ORANGE, BLUE, BLUE))):
        b.plot(np.full(len(v), x), v, "o", color=colour, ms=4, alpha=0.4, mew=0)
        b.plot([x - 0.3, x + 0.3], [v.mean()] * 2, color="black", lw=1.6)
    b.set_xticks(range(4), ["best\nwhen\nchosen", "best\ntested\nagain", "last", "last\ntested\nagain"], fontsize=9)
    b.set(ylim=(0, 640))
    b.set_yticks(range(0, 501, 100))
    save(fig, "kept")


def film():
    """The table of the paper while its games are taken out, the largest gains first."""
    from matplotlib.animation import FFMpegWriter
    parts = []
    for name, formula in (("no-op starts", s.normalised), ("human starts", s.by_distance)):
        games, p = s.table(s.TABLES[name]["rows"], formula)
        order = np.argsort(p[:, 0] - p[:, 1])
        parts.append((name, [games[i] for i in order], p[order, 0], p[order, 1]))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), dpi=130)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.15, top=0.8, wspace=0.18)
    lines, heads = [], []
    for ax, (name, games, old, new) in zip(axes, parts):
        ax.set(xlim=(-0.5, 24), ylim=(0, 400), xlabel="games taken out")
        lines.append([ax.plot([], [], "-o", color=c, ms=3.5, lw=1.8, label=text)[0] for c, text in ((ORANGE, "Double DQN"), (GREY, "DQN"))])
        heads.append(ax.set_title("", fontsize=10))
    axes[0].set_ylabel("mean, % of a human")
    axes[0].legend(frameon=False, loc="upper right")
    writer = FFMpegWriter(fps=3, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24"])
    with writer.saving(fig, here / "media/games.mp4", 130):
        for k in [0, 0, 0, *range(1, 22), *[21] * 5]:
            for (name, games, old, new), pair, head in zip(parts, lines, heads):
                n = min(k, s.fewest(old, new))
                for line, v in zip(pair, (new, old)):
                    line.set_data(range(n + 1), [v[i:].mean() for i in range(n + 1)])
                head.set_text(f"{name}\n" + ("all 49 games" if n == 0 else f"no longer better without {n} games" if n == s.fewest(old, new) else f"without {games[n - 1]}"))
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    repeat()
    if (here / "data/kept.json").exists():
        kept()
    if "--film" in sys.argv or not (here / "media/games.mp4").exists():
        film()
