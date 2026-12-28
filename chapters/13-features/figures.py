"""Figures and the film of chapter 13. validate.py has to run before, it writes data/figures.npz.   python figures.py [--no-film]"""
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


# ---------------------------------------------------------------- which tiles are active
fig, axes = plt.subplots(2, 1, figsize=(7.4, 2.9), gridspec_kw={"height_ratios": [1, 3.4]}, layout="constrained", sharex=True)
for ax, grids, title in zip(axes, (1, 4), ("one grid", "four shifted grids")):
    for g in range(grids):
        for i in range(-1, 6):
            left, right = max(0, (i - g / grids) * 0.2), min(1, (i + 1 - g / grids) * 0.2)
            if right > left:
                ax.barh(g, right - left, left=left, height=0.72, fc=ORANGE if left <= 0.47 < right else "#e6ecf2", ec="white", lw=2)
    ax.axvline(0.47, color="black", lw=1.4)
    ax.set(yticks=[], xlim=(0, 1), ylabel=title)
    ax.yaxis.label.set(rotation=0, ha="right", va="center")
    ax.spines["left"].set_visible(False)
axes[1].set(xlabel="position in the corridor")
save(fig, "tiles")

# ---------------------------------------------------------------- where TD settles
data = np.load(here / "data/figures.npz")
fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), sharey=True, layout="constrained")
for ax, name, title in zip(axes, ("5_boxes", "8_grids", "line"), ("5 boxes, 5 weights", "8 shifted grids, 48 weights", "a line, 2 weights")):
    ax.plot(data["x"], data["curve"], color=BLUE, lw=3.5, alpha=0.45, label="right")
    ax.plot(data["x"], data[name], color=ORANGE, lw=1.6, label="where TD settles")
    ax.set(title=title, xlabel="position")
axes[0].set(ylabel="value")
axes[0].legend(frameon=False, fontsize=9)
save(fig, "settle")

# ---------------------------------------------------------------- the three parts of the triad
fig, ax = plt.subplots(figsize=(6.8, 3.4), layout="constrained")
for name, text, colour, style in (("all_three", "all three", ORANGE, "-"), ("table", "a table instead of shared weights", BLUE, "-"), ("on_policy", "updates where the policy goes", BLUE, "--"), ("no_bootstrapping", "targets without the learner's own values", BLUE, ":")):
    ax.plot(data["g_" + name], color=colour, ls=style, lw=2, label=text)
ax.set(yscale="log", xlabel="sweeps over the seven rooms", ylabel="largest value", ylim=(0.1, 1000))
ax.legend(frameon=False, fontsize=9)
save(fig, "triad")

# ---------------------------------------------------------------- film: the car during training
if "--no-film" not in sys.argv:
    track = []

    class Watched(s.Car):
        def reset(self, rng):
            state = super().reset(rng)
            track.append([state])
            return state

        def step(self, push):
            out = super().step(push)
            track[-1].append(out[0])
            return out

    plain, s.Car = s.Car, Watched
    s.sarsa_with_tiles(500, 0.5, np.random.default_rng(0))
    s.Car = plain
    px, pv = np.linspace(-1.2, 0.499, 120), np.linspace(-0.07, 0.0699, 80)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=20, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/car.mp4", dpi=100):
        for episode, skip in ((1, 12), (20, 2), (500, 1)):
            w = s.sarsa_with_tiles(episode, 0.5, np.random.default_rng(0))[0]
            cost = np.array([[-w[(slice(None), *s.car_tiles((x, v)))].sum(axis=1).max() for x in px] for v in pv])
            path = np.array(track[episode - 1])
            for ax in axes:
                ax.clear()
            hill = np.linspace(-1.2, 0.5, 200)
            axes[0].fill_between(hill, np.sin(3 * hill), -1.3, color="#dfe6dc")
            axes[0].plot([0.5, 0.5], [np.sin(1.5), 1.35], color="black")
            axes[0].text(0.48, 1.36, "goal", ha="right")
            axes[0].set(ylim=(-1.3, 1.6), xlim=(-1.25, 0.6))
            axes[0].axis("off")
            title = axes[0].set_title("")
            dot, = axes[0].plot([], [], "o", ms=15, color=ORANGE)
            axes[1].imshow(cost, origin="lower", aspect="auto", extent=(-1.2, 0.5, -0.07, 0.07), cmap="Blues", vmin=0, vmax=max(1, cost.max()))
            axes[1].set(xlabel="position", ylabel="velocity", title=f"moves to go, as learned after episode {episode} (0 to {cost.max():.0f})")
            trail, = axes[1].plot([], [], color=ORANGE, lw=1.3)
            for t in [*range(0, len(path), skip), *[len(path) - 1] * 16]:
                dot.set_data([path[t, 0]], [np.sin(3 * path[t, 0]) + 0.09])
                trail.set_data(path[:t + 1, 0], path[:t + 1, 1])
                title.set_text(f"episode {episode}, move {t}" + (f", shown {skip} times faster" if skip > 1 else ""))
                writer.grab_frame()
    plt.close(fig)
