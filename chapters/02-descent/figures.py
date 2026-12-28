"""Figures and the film of chapter 02, from scratch.py and results.json.   python figures.py [--no-film]"""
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
BLUE, ORANGE, GREEN, GREY = "#1c4f80", "#b0601a", "#2f7d52", "#636363"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


results = json.loads((here / "results.json").read_text())
value = results["value"]

# ---------------------------------------------------------------- the slope of a loss
four = np.array([6, 6, 5, -13])
w = np.linspace(-6, 8, 200)
fig, ax = plt.subplots(figsize=(6.4, 3.3))
ax.plot(w, [s.loss(v, four) for v in w], color=BLUE)
for at, colour, shift in ((-4, ORANGE, (34, 4)), (1, GREEN, (0, 12)), (5, ORANGE, (-34, 4))):
    g, t = s.slope(at, four), np.array([at - 1.8, at + 1.8])
    ax.plot(t, s.loss(at, four) + g * (t - at), color=colour, lw=2)
    ax.plot(at, s.loss(at, four), "o", color=colour)
    ax.annotate(f"slope {g:+.0f}".replace("-", "−").replace("+0", "0"), (at, s.loss(at, four)), shift, textcoords="offset points", ha="center")
ax.set(xlabel="prediction w", ylabel="loss", ylim=(28, 60))
ax.set_xticks([-6, -4, -2, 0, 2, 4, 6, 8], ["−6", "−4", "−2", "0", "2", "4", "6", "8"])
save(fig, "slopes")

# ---------------------------------------------------------------- following samples with three step sizes
rng = np.random.default_rng(5)
x = [s.drive(rng) for _ in range(600)]
fig, ax = plt.subplots(figsize=(7, 3.4))
for label, size, colour in (("1/n", lambda n: 1 / n, BLUE), ("0.1", lambda n: 0.1, ORANGE), ("0.01", lambda n: 0.01, GREEN)):
    ax.plot(s.follow_samples(0.0, x, size), color=colour, lw=1.4, label=f"step size {label}")
ax.axhline(value["A"], color="black", lw=1, ls="--")
ax.set(xlabel="runs from room A", ylabel="prediction", ylim=(0, 6.5), xlim=(0, 600))
ax.legend(frameon=False, loc="lower right", ncols=3)
save(fig, "samples")

# ---------------------------------------------------------------- the experiment
fig, ax = plt.subplots(figsize=(7, 3.8))
c = results["curves"]
for key, label, colour, style in (("raw, 1/n", "distance, step 1/n", ORANGE, "--"), ("raw, 0.02", "distance, step 0.02", ORANGE, "-"),
                                  ("centred, 0.02", "distance − 3, step 0.02", BLUE, "-"), ("centred, 1/n", "distance − 3, step 1/n", BLUE, "--")):
    ax.plot(c["runs"], c[key], style, color=colour, label=label)
ax.set(xscale="log", yscale="log", xlabel="runs seen", ylabel="loss above the lowest")
ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
save(fig, "schedules")

# ---------------------------------------------------------------- two valleys
f = lambda v: 0.05 * v ** 4 - 0.5 * v ** 2 + 0.3 * v + 2
df = lambda v: 0.2 * v ** 3 - v + 0.3
v = np.linspace(-3.4, 3.2, 300)
fig, ax = plt.subplots(figsize=(6.4, 3))
ax.plot(v, f(v), color=GREY)
for start, colour in ((-0.3, BLUE), (0.9, ORANGE)):
    path = np.array(s.descend(start, df, 0.3, 40))
    ax.plot(path, f(path), "o-", ms=4, color=colour, label=f"start at {start}".replace("-", "−"))
    ax.annotate(f"ends at {path[-1]:.2f}".replace("-", "−"), (path[-1], f(path[-1])), (0, -18), textcoords="offset points", ha="center")
ax.set(xlabel="w", ylabel="loss", ylim=(-0.6, 3.2))
ax.set_xticks([-3, -2, -1, 0, 1, 2, 3], ["−3", "−2", "−1", "0", "1", "2", "3"])
ax.legend(frameon=False, loc="upper center")
save(fig, "valleys")
print("two valleys end at", [round(s.descend(a, df, 0.3, 200)[-1], 3) for a in (-0.3, 0.9)])

# ---------------------------------------------------------------- film: the same runs, two features
if "--no-film" not in sys.argv:
    rng = np.random.default_rng(1)
    d, y = s.collect(600, rng)
    paths = [s.learn_line(s.features(d, c), y, lambda n: 0.02) for c in (0, 3)]
    shift = rng.uniform(-0.18, 0.18, len(d))
    counts = list(range(0, 40)) + list(range(40, 160, 3)) + list(range(160, 601, 8)) + [600] * 24
    grid = np.array([0.6, 5.4])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), dpi=110, sharey=True)
    writer = FFMpegWriter(fps=12, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/line.mp4", dpi=110):
        for n in counts:
            for ax, c, path, title in zip(axes, (0, 3), paths, ("feature: distance", "feature: distance − 3")):
                ax.clear()
                ax.plot(d[:n] + shift[:n], y[:n], "o", ms=4, mew=0, color=GREY, alpha=0.3)
                ax.plot(list(s.DISTANCE.values()), list(value.values()), "o", ms=8, color=ORANGE, label="expected total")
                ax.plot(grid, path[n][0] + path[n][1] * (grid - c), color=BLUE, lw=2.5, label="learned line")
                ax.set(xlim=(0.5, 5.5), ylim=(-15, 14), xlabel="distance to the charger", title=title, xticks=range(1, 6))
                ax.set_yticks([-10, 0, 10], ["−10", "0", "10"])
            axes[0].set_ylabel("total of the run")
            axes[0].legend(frameon=False, loc="lower left")
            axes[1].text(5.45, -14, f"{n} runs", ha="right")
            fig.tight_layout()
            writer.grab_frame()
    plt.close(fig)
