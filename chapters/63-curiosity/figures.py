"""Figures and the film of chapter 63. validate.py has to run before, it writes results.json and data/heat.json.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
r = json.loads((here / "results.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- presses until the lock is open
fig, ax = plt.subplots(figsize=(7.2, 3.7), layout="constrained")
n = np.arange(4, 25)
ax.plot(n, 2.0 ** (n + 1) - 2, color=GREY, ls="--", lw=1.6)
ax.plot(n, n + n * (n + 1) / 4, color="black", ls="--", lw=1.6)
ax.text(14.6, 2.6e5, "by chance", color=GREY, ha="right")
ax.text(24.4, 174, "careful player", va="center", fontsize=10)
doors = sorted({int(k.split()[1]) for k in r["presses"]})
for name, colour, text in (("bonus", BLUE, "bonus and\n10 % chance"), ("start", ORANGE, "high start")):
    mean, error = np.array([r["presses"][f"{name} {d}"][:2] for d in doors]).T
    ax.errorbar(doors, mean, 2 * error, color=colour, marker="o", ms=5, lw=2)
    ax.text(24.4, mean[-1], text, color=colour, va="center", fontsize=10)
ax.set(yscale="log", ylim=(5, 1e8), xlim=(3.5, 28.5), xticks=doors, xlabel="doors", ylabel="presses until the lock is open")
save(fig, "lock")

# ---------------------------------------------------------------- a high start in a network, and the bonus of RND
looks, faded = np.array(r["looks"]), np.array(r["faded"])
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2), layout="constrained")
for ax, k, title in ((axes[0], 0, "value, starting from 10"), (axes[1], 2, "bonus of RND")):
    for j, colour, name in ((0, BLUE, "trained half"), (1, ORANGE, "other half")):
        y = faded[:, :, k + j]
        ax.plot(looks + 10, y.T, color=colour, lw=0.7, alpha=0.4)
        ax.plot(looks + 10, y.mean(0), color=colour, lw=2.4, marker="o", ms=4, label=name)
    ax.set(xscale="log", xticks=looks + 10, xlabel="training steps", title=title)
    ax.set_xticklabels(looks)
    ax.minorticks_off()
axes[1].set(yscale="log")
axes[0].legend(frameon=False, fontsize=9)
save(fig, "fade")

# ---------------------------------------------------------------- two bonuses in front of the screen
floors = {(f["kind"], f["tv"]): f for f in r["floors"]}
steps = (np.arange(24) + 0.5) * 500
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2), layout="constrained")
for ax, kind, title in ((axes[0], "forward", "prediction error"), (axes[1], "RND", "RND")):
    for where, colour, name in (("at screen", ORANGE, "at the screen"), ("elsewhere", BLUE, "in other rooms")):
        ax.plot(steps, [np.nan if x is None else x for x in floors[kind, "noise"][where]], color=colour, lw=2, label=name)
    ax.set(xlabel="step", title=title, ylim=(0, None), xlim=(0, 12_000))
axes[0].axhline(4, color="black", ls="--", lw=1.2)
axes[0].text(11_900, 3.55, "best possible: 4", ha="right", fontsize=9)
axes[0].set(ylabel="bonus")
axes[1].legend(frameon=False, fontsize=9)
save(fig, "screen")

# ---------------------------------------------------------------- film: where the robots are
if "--no-film" not in sys.argv:
    heat = {k: np.array(v).reshape(-1, 6, 6) for k, v in json.loads((here / "data/heat.json").read_text()).items()}
    show = (("forward noise", "prediction error"), ("RND noise", "RND"), ("ICM, one loss noise", "ICM, one loss"))
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.0), dpi=100, layout="constrained")
    pictures = []
    for ax, (key, title) in zip(axes, show):
        pictures.append(ax.imshow(np.zeros((6, 6)), cmap="Blues", vmin=0, vmax=0.5 ** 0.5))
        ax.add_patch(plt.Rectangle((0.5, 0.5), 1, 1, fill=False, ec=ORANGE, lw=2.5))
        ax.set(xticks=[], yticks=[], title=title)
        ax.spines[["top", "right"]].set_visible(True)
    writer = FFMpegWriter(fps=10, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/floor.mp4", dpi=100):
        for block in range(40):
            for part in range(4):
                for ax, picture, (key, _) in zip(axes, pictures, show):
                    a, b = (heat[key][k] / heat[key][k].sum() for k in (max(block - 1, 0), block))
                    now = a + (b - a) * (part + 1) / 4
                    picture.set_data(np.sqrt(now))
                    ax.set_xlabel(f"at the screen: {100 * now[1, 1]:.0f} % of the time")
                fig.suptitle(f"step {(block + 1) * r['steps'] // 40}")
                writer.grab_frame()
        for _ in range(10):
            writer.grab_frame()
    plt.close(fig)
