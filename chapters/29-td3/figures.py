"""Figures and the film of chapter 29, from results.json and data/figures.npz.   python figures.py [--no-film]"""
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
NAMES = ("DDPG", "TD3", "no lower of two", "no waiting", "no noise in the target")
LOOKS = {"DDPG": (ORANGE, "-"), "TD3": (BLUE, "-"), "no lower of two": (GREY, "-"), "no waiting": (BLUE, ":"), "no noise in the target": (ORANGE, ":")}


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the critics on the rail against exact values
rail = {name: np.array(r["rail"][name]) for name in NAMES}            # [check, quantity, learner]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), layout="constrained", sharey=True)
x = np.arange(2, 11)                                                  # validate.py checks after 2000, 3000, ... 10 000 moves
assert all(len(rows) == len(x) for rows in rail.values())
for ax, k, title in zip(axes, (0, 1), ("first critic minus the truth about the actor", "the same, if the actor had the target's noise")):
    for name in NAMES:
        y = rail[name][:, k]
        middle, error = y.mean(1), y.std(1, ddof=1) / y.shape[1] ** 0.5
        ax.plot(x, middle, color=LOOKS[name][0], ls=LOOKS[name][1], lw=2, label=name)
        ax.fill_between(x, middle - error, middle + error, color=LOOKS[name][0], alpha=0.15, lw=0)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("1000 moves")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False, fontsize=10)
save(fig, "rail")

# ---------------------------------------------------------------- what each learner loses on the rail
fig, ax = plt.subplots(figsize=(6.4, 3.2), layout="constrained")
for i, name in enumerate(NAMES[::-1]):
    y = rail[name][-4:, 3].mean(0)
    ax.scatter(y, i + 0.12 * np.random.default_rng(i).uniform(-1, 1, len(y)), s=16, color=BLUE, alpha=0.5, lw=0)
    ax.plot([y.mean()] * 2, [i - 0.3, i + 0.3], color=ORANGE, lw=3)
ax.set(yticks=range(5), yticklabels=NAMES[::-1], xlabel="loss against the best rule, whose value is −9.87", xlim=(0, None))
save(fig, "loss")

# ---------------------------------------------------------------- the pendulum
ride = {name: np.array(r["pendulum"][name]) for name in NAMES}
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), layout="constrained")
for ax, k, title in zip(axes, (0, 1), ("return without noise", "first critic minus the truth")):
    for name in NAMES:
        y = ride[name][:, k]
        middle, error = y.mean(1), y.std(1, ddof=1) / y.shape[1] ** 0.5
        ax.plot(np.arange(1, len(y) + 1), middle, color=LOOKS[name][0], ls=LOOKS[name][1], lw=2, label=name)
        ax.fill_between(np.arange(1, len(y) + 1), middle - error, middle + error, color=LOOKS[name][0], alpha=0.15, lw=0)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("1000 moves")
axes[1].axhline(0, color=GREY, lw=0.8)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False, fontsize=10)
save(fig, "pendulum")

# ---------------------------------------------------------------- film: promises and truth along the rail
if "--no-film" not in sys.argv:
    d, x = np.load(here / "data/figures.npz"), np.linspace(-3, 3, 301)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.0), dpi=100, layout="constrained", sharey=True)
    writer = FFMpegWriter(fps=8, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "27", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/promises.mp4", dpi=100):
        n = len(d["DDPG when"])
        for i in [*range(n), *[n - 1] * 12]:
            for ax, name in zip(axes, ("DDPG", "TD3")):
                ax.clear()
                ax.plot(x, d[f"{name} truth"][i], color=BLUE, lw=2.5)
                if name == "TD3":
                    ax.plot(x, d["TD3 own"][i], color=BLUE, lw=1.5, ls="--")
                ax.plot(x, d[f"{name} promise"][i], color=ORANGE, lw=2.5)
                ax.set(xlim=(-3, 3), ylim=(-75, 5), xlabel="position", title=f"{name}, {d[f'{name} when'][i]:.0f} moves")
            axes[0].set_ylabel("value")
            writer.grab_frame()
