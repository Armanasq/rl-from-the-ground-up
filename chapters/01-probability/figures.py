"""Figures and the film of chapter 01, from scratch.py and results.json.   python figures.py [--no-film]

The film needs ffmpeg. Every curve in it is an exact distribution, not a simulation.
"""
import json
import sys
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
minus = lambda v: f"{v:g}".replace("-", "−")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


results = json.loads((here / "results.json").read_text())
dist = {"west": s.totals(s.WEST), "north": s.totals(s.NORTH)}
LOW = -24

# ---------------------------------------------------------------- where the total comes from
fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, sharey=True)
for ax, name, colour in zip(axes, ("west", "north"), (BLUE, ORANGE)):
    x = range(LOW, 7)
    ax.bar(x, [100 * dist[name].get(g, 0) for g in x], color=colour, width=0.8)
    mean, sd = results["routes"][name]["mean"], results["routes"][name]["sd"]
    ax.axvline(mean, color="black", lw=1.5)
    ax.text(mean - 0.35, 33, f"expectation {mean:.2f}", ha="right")
    ax.annotate("", (mean - sd, 24), (mean, 24), arrowprops={"arrowstyle": "<|-|>", "color": "black", "shrinkA": 0, "shrinkB": 0})
    ax.text(mean - sd - 0.35, 24, f"standard deviation {sd:.2f}", ha="right", va="center")
    ax.set(ylabel="% of runs", title=f"{name} route", ylim=(0, 40))
axes[1].set(xlabel="total of one run", xticks=range(-20, 6, 5), xticklabels=[minus(v) for v in range(-20, 6, 5)])
axes[1].annotate("ended on\nthe stairs", (-13.6, 6), (-13.6, 14), ha="center", arrowprops={"arrowstyle": "-", "color": GREY})
axes[1].annotate("ended at\nthe socket", (0.9, 8.5), (-2.2, 11), ha="right", va="center", arrowprops={"arrowstyle": "-", "color": GREY})
fig.tight_layout()
save(fig, "totals")

# ---------------------------------------------------------------- the same luck against separate luck
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.7), sharey=True)
jitter = np.random.default_rng(0)
for ax, shared, title in zip(axes, (False, True), ("separate luck", "the same luck")):
    p = np.array([s.pair(seed, shared) for seed in range(600)]) + jitter.uniform(-0.35, 0.35, (600, 2))
    ax.plot(p[:, 0], p[:, 1], "o", ms=3, color=BLUE, alpha=0.35, mew=0)
    ax.axvline(results["routes"]["west"]["mean"], color=GREY, lw=0.8), ax.axhline(results["routes"]["north"]["mean"], color=GREY, lw=0.8)
    ax.set(xlim=(LOW, 7.5), ylim=(LOW, 7.5), xlabel="total of the west route", title=title, aspect="equal", xticks=(-20, -10, 0), yticks=(-20, -10, 0),
           xticklabels=("−20", "−10", "0"), yticklabels=("−20", "−10", "0"))
axes[0].set_ylabel("total of the north route")
fig.tight_layout()
save(fig, "luck")

# ---------------------------------------------------------------- the chance of a wrong bet
fig, ax = plt.subplots(figsize=(6.4, 3.4))
n = [int(k) for k in results["bet"]]
ax.plot(n, [100 * v["wrong"] for v in results["bet"].values()], "o-", color=BLUE, label="exact")
fine = np.geomspace(1, 200, 100)
gap = results["routes"]["west"]["mean"] - results["routes"]["north"]["mean"]
spread = results["luck"]["apart"] ** 0.5
ax.plot(fine, [100 * NormalDist().cdf(-gap * k ** 0.5 / spread) for k in fine], "--", color=ORANGE, label="from the normal curve")
for k in (1, 10, 50):
    v = 100 * results["bet"][str(k)]["wrong"]
    ax.annotate(f"{v:.0f} %", (k, v), (6, 7), textcoords="offset points")
ax.set(xscale="log", xticks=n, xticklabels=n, ylim=(0, 52), xlabel="runs of each route before the bet", ylabel="% of bets that are wrong")
ax.minorticks_off()
ax.legend(frameon=False)
save(fig, "bet")


# ---------------------------------------------------------------- film: the average of n runs, n = 1 .. 100
def average_of(name, n, low=-120):
    p = np.array([dist[name].get(g, 0) for g in range(low, 7)])
    size = n * (len(p) - 1) + 1
    q = np.clip(np.fft.irfft(np.fft.rfft(p, 2 * size) ** n, 2 * size)[:size], 0, None)
    return np.arange(size) / n + low, q


def shares(name, n, edges):
    x, q = average_of(name, n)
    return np.histogram(x, edges, weights=q)[0]


if "--no-film" not in sys.argv:
    counts = [1] * 24 + [2] * 14 + [3] * 14 + [4] * 12 + [5] * 12 + list(range(6, 101)) + [100] * 30
    edges = np.arange(-20.25, 6.76, 0.5)                    # 0.5 wide, so every whole and half total has its own bar
    middle = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    writer = FFMpegWriter(fps=12, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/averages.mp4", dpi=120):
        for n in counts:
            ax.clear()
            for name, colour in (("north", ORANGE), ("west", BLUE)):
                ax.bar(middle, 100 * shares(name, n, edges), width=0.5, color=colour, alpha=0.6, label=f"{name} route")
                ax.axvline(results["routes"][name]["mean"], color=colour, lw=1.5)
            ax.set(xlim=(-16, 7), ylim=(0, 48), xlabel="average total", ylabel="% of all averages of this many runs",
                   title="one run of each route" if n == 1 else f"the average of {n} runs", xticks=(-15, -10, -5, 0, 5), xticklabels=("−15", "−10", "−5", "0", "5"))
            ax.legend(frameon=False, loc="upper left")
            fig.tight_layout()
            writer.grab_frame()
    plt.close(fig)
