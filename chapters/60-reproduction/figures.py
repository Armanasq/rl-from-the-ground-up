"""Draws the figures and the film of chapter 60 from results.json. Needs matplotlib, and ffmpeg for the film."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#8a8a8a"
results, published = json.loads((here / "results.json").read_text()), json.loads((here / "data/published.json").read_text())
rows, printed = results["summary"], results["published"]
X3, X5 = s.LAMBDAS, np.arange(11) / 10


def save(fig, name):
    fig.tight_layout()
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def ours(ax, x, row, colour=BLUE, word="our studies"):
    mean, low, high = np.array(row).T
    ax.fill_between(x, low, high, color=colour, alpha=.2, lw=0)
    ax.plot(x, mean, color=colour, lw=1.8, label=word)


# ---------------------------------------------------------------- the program as described, against figures 3 and 5
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), sharey=True)
for ax, key, x, title in zip(axes, "35", (X3, X5), ("repeated until nothing changes (figure 3)", "each walk shown once (figure 5)")):
    ours(ax, x, rows["10 walks"][key])
    ax.plot(x, printed[key], "o-", color=ORANGE, lw=.8, ms=5, label="printed in 1988")
    ax.set(xlabel="λ", title=title)
    ax.title.set_fontsize(11)
axes[0].set_ylabel("error")
axes[0].legend(frameon=False)
save(fig, "described")

# ---------------------------------------------------------------- the number of walks
fig, ax = plt.subplots(figsize=(6.4, 3.3))
counts = range(3, 11)
for i, (colour, word) in {0: (BLUE, "λ = 0"), 6: (ORANGE, "λ = 1")}.items():
    ours(ax, counts, [rows[f"{n} walks"]["3"][i] for n in counts], colour, word)
    ax.axhline(printed["3"][i], color=colour, ls="--", lw=1)
    ax.text(10.05, printed["3"][i] + .003, "printed", color=colour, ha="right")
    ax.text(3.1, [.165, .318][i > 0], word, color=colour)
ax.set(xlabel="walks in a training set", ylabel="error in figure 3")
save(fig, "walks")

# ---------------------------------------------------------------- five walks against all three figures
fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.2), width_ratios=[1, 1.5, 1])
five = rows["5 walks"]
for ax, key, x, title in ((axes[0], "3", X3, "figure 3"), (axes[2], "5", X5, "figure 5")):
    ours(ax, x, five[key])
    ax.plot(x, printed[key], "o", color=ORANGE, ms=4.5)
    ax.set(xlabel="λ", title=title)
places = {"0": (.555, .56, "right"), "0.3": (.61, .245, "left"), "0.8": (.61, .43, "left"), "1": (.375, .72, "right")}
for lam, curve in published["figure 4"]["curves"].items():
    mean, low, high = np.array(five["4"][lam]).T
    axes[1].fill_between(s.ALPHAS, low, np.minimum(high, .85), color=BLUE, alpha=.2, lw=0)
    axes[1].plot(s.ALPHAS, mean, color=BLUE, lw=1.5)
    axes[1].plot(curve["alpha"], printed["4"][lam], "o", color=ORANGE, ms=4.5)
    x, y, side = places[lam]
    axes[1].text(x, y, f"λ = {lam}", ha=side)
axes[1].set(xlabel="step size α", ylim=(.05, .8), xlim=(0, .7), title="figure 4")
axes[0].set_ylabel("error")
for ax in axes:
    ax.title.set_fontsize(11)
save(fig, "five")

# ---------------------------------------------------------------- the film: study after study
rng, STUDIES = np.random.default_rng(1988), 60
fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=120)
ax.plot(X3, printed["3"], "o-", color=ORANGE, lw=1, ms=6, zorder=3)
ax.set(xlabel="λ", ylabel="error", ylim=(.08, .3))
title = ax.set_title("", loc="left", fontsize=11)
fig.tight_layout()
writer = FFMpegWriter(fps=8, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart"])
with writer.saving(fig, str(here / "media/studies.mp4"), 120):
    for walks in (10, 5):
        lines, paths = [], s.walks(STUDIES * 100 * walks, rng)
        curves = np.array([s.repeated(s.tables(paths, lam).reshape(-1, walks, 5, 7)).reshape(STUDIES, 100).mean(1) for lam in X3]).T
        for k, curve in enumerate(curves):
            for line in lines[-1:]:
                line.set(alpha=.25, lw=1)
            lines += ax.plot(X3, curve, color=BLUE, lw=2.5)
            title.set_text(f"{walks} walks in each training set, study {k + 1} of {STUDIES}")
            writer.grab_frame()
        for _ in range(12):
            writer.grab_frame()
        for line in lines:
            line.remove()
