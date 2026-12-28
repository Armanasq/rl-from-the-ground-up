"""Figures and the film of chapter 08, from scratch.py.   python figures.py [--no-film]"""
import random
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
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def square(ax, value, title, **kind):
    """One number per state: the dealer's card to the right, the own sum upwards."""
    shown = ax.imshow(value, origin="lower", extent=(0.5, 10.5, 11.5, 21.5), aspect="auto", **kind)
    ax.set(xticks=range(1, 11), yticks=range(12, 22, 3))
    ax.set_xticklabels(["A", *range(2, 11)])
    ax.set_title(title, fontsize=11)
    return shown


grid = lambda f, soft: np.array([[f((total, dealer, soft)) for dealer in range(1, 11)] for total in range(12, 22)], float)
best, theirs = s.exact(), s.exact(s.careless)

# ---------------------------------------------------------------- the careless rule: averages and exact values
fig, axes = plt.subplots(2, 3, figsize=(8, 5), sharex=True, sharey=True, layout="constrained")
for col, hands in enumerate((10_000, 500_000, None)):
    v = s.predict(s.Cards(1), s.careless, hands)[0] if hands else {x: theirs[x, s.careless(x)] for x in s.STATES}
    for row, soft in enumerate((True, False)):
        shown = square(axes[row, col], grid(lambda x: v.get(x, np.nan), soft), f"after {hands:,} hands".replace(",", " ") if hands else "exact", cmap="RdBu", vmin=-1, vmax=1)
axes[0, 0].set_ylabel("sum, with an ace as 11")
axes[1, 0].set_ylabel("sum, without")
axes[1, 1].set_xlabel("card of the dealer")
fig.colorbar(shown, ax=axes, label="average result", shrink=0.7)
save(fig, "careless")

# ---------------------------------------------------------------- errors of the two weighted averages
value, runs = theirs[(13, 2, True), "hit"], [s.off_policy(s.Cards(k), 10_000) for k in range(100)]
fig, ax = plt.subplots(figsize=(6.6, 3.2))
n = np.arange(1, 10_001)
for i, (name, colour) in enumerate((("divided by the number of hands", ORANGE), ("divided by the sum of the weights", BLUE))):
    error = np.mean([(np.array(r[i]) - value) ** 2 for r in runs], axis=0)
    ax.plot(n, error, color=colour, label=name)
ax.set(xscale="log", yscale="log", xlabel="hands played by the coin", ylabel="mean squared error")
ax.legend(frameon=False)
save(fig, "weights")

# ---------------------------------------------------------------- the average that does not settle
rng, m = np.random.default_rng(8), 3_000_000
fig, ax = plt.subplots(figsize=(6.6, 3.2))
points = np.unique(np.logspace(0, np.log10(m), 1500).astype(int))
for _ in range(8):
    stop = rng.geometric(0.55, m)                        # each turn: right 0.5, left and out 0.05, left and back 0.45
    result = np.where(rng.random(m) < 0.05 / 0.55, 2.0 ** stop, 0)
    ax.plot(points, (np.cumsum(result) / np.arange(1, m + 1))[points - 1], lw=1, alpha=0.85)
ax.axhline(1, color="black", lw=1.2, ls="--")
ax.set(xscale="log", ylim=(0, 3), xlabel="runs", ylabel="average weighted result")
save(fig, "loop")

# ---------------------------------------------------------------- film: a rule grows out of the averages
if "--no-film" not in sys.argv:
    stops = [0, 100, 300, 1000, 2000, 4000, 7000, 10_000, 20_000, 40_000, 70_000, 100_000, 200_000, 300_000, 500_000]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6), dpi=110, layout="constrained")
    writer = FFMpegWriter(fps=6, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/rule.mp4", dpi=110):
        for hands in stops:
            q, _ = s.control(s.Cards(0), hands)          # the same seed replays the same hands
            for row, soft in enumerate((True, False)):
                for col, (rule, name) in enumerate(((s.greedy(q), f"after {hands:,} hands".replace(",", " ")), (s.greedy(best), "best rule"))):
                    ax = axes[row, col]
                    ax.clear()
                    square(ax, grid(lambda x: rule(x) == "hit", soft), name + (", with an ace as 11" if soft else ", without"), cmap=matplotlib.colors.ListedColormap(["#c9d8e6", "#e9b98c"]), vmin=0, vmax=1)
                    for x in s.STATES:
                        if x[2] == soft:
                            ax.text(x[1], x[0], "hit" if rule(x) == "hit" else "stick", ha="center", va="center", fontsize=6.5, color="black" if s.greedy(best)(x) == rule(x) else "#b00000", weight="normal" if s.greedy(best)(x) == rule(x) else "bold")
            for _ in range(24 if hands == stops[-1] else 8):
                writer.grab_frame()
    plt.close(fig)
