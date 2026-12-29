"""Figures and the film of chapter 27, from data/figures.npz.   python figures.py [--no-film]"""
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
BLUE, ORANGE, GREY, LIGHT = "#1c4f80", "#b0601a", "#636363", "#a8a8a8"
data = np.load(here / "data/figures.npz")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the rail, exactly
world, best = s.Rail(), np.array([[0.5]])
fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.9), layout="constrained")
a = np.linspace(-2.2, 1.2, 200)
q = lambda a: s.q_value(world, best, np.array([1.0]), np.asarray(a, float)[..., None])
left.plot(a, q(a), color=BLUE)
buttons = np.arange(-2, 1.01, 0.5)
left.plot(buttons, q(buttons), "o", color=ORANGE, ms=5)
left.annotate("best push", (-0.5, q(-0.5)), (-0.5, q(-0.5) - 10), ha="center", arrowprops={"arrowstyle": "->", "color": GREY})
left.set(xlabel="push at position 1", ylabel="value of the push")
gains = np.linspace(-0.05, 1.2, 200)
for spread, colour, y in ((0.0, BLUE, -9.2), (0.5, ORANGE, -19.3)):
    right.plot(gains, [s.worth(world, np.array([[k]]), spread) for k in gains], color=colour)
    right.text(0.5, y, f"spread {spread:g}", color=colour, ha="center", va="bottom")
right.set(xlabel="rule $k$", ylabel="value of the start", ylim=(-46, -4))
save(fig, "exact")

# ---------------------------------------------------------------- PPO on the rail
paths = data["paths"]
fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.7), layout="constrained")
left.plot(paths[..., 0].T, color=BLUE, lw=0.9, alpha=0.7)
left.axhline(0.5, color=GREY, ls="--", lw=1.2)
right.plot(paths[..., 1].T, color=ORANGE, lw=0.9, alpha=0.7)
left.set(xlabel="round", ylabel="rule $k$", ylim=(0, 0.7))
right.set(xlabel="round", ylabel="spread of the pushes", ylim=(0, None))
save(fig, "rail")

# ---------------------------------------------------------------- PPO on the pendulum
fig, ax = plt.subplots(figsize=(7.4, 3.8), layout="constrained")
shown = (("clip", "cut off, right density", BLUE, "-"), ("squash", "squashed", GREY, "-"), ("forget", "cut off, wrong density", ORANGE, "-"), ("narrow", "torque not stretched", BLUE, ":"), ("shape", "wrong shape", ORANGE, ":"))
for kind, name, colour, style in shown:
    h = data[kind]
    middle, error, x = h.mean(0), h.std(0, ddof=1) / len(h) ** 0.5, np.arange(1, h.shape[1] + 1)
    ax.plot(x, middle, color=colour, ls=style, lw=2, label=name)
    ax.fill_between(x, middle - error, middle + error, color=colour, alpha=0.15, lw=0)
ax.set(xlabel="round (3200 moves each)", ylabel="average return per run")
ax.legend(frameon=False, fontsize=10, ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.24))
save(fig, "pendulum")

# ---------------------------------------------------------------- film: the same start after 0, 20, 30 and 60 rounds
if "--no-film" not in sys.argv:
    fig, axes = plt.subplots(1, 4, figsize=(8, 2.56), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=20, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "27", "-movflags", "+faststart"])
    films = [(k, data[f"film {k}"]) for k in (0, 20, 30, 60)]
    with writer.saving(fig, here / "media/pendulum.mp4", dpi=100):
        for t in range(200):
            for ax, (k, path) in zip(axes, films):
                angle, torque = path[t]
                ax.clear()
                ax.plot([0, np.sin(angle)], [0, np.cos(angle)], color=BLUE, lw=7, solid_capstyle="round")
                ax.plot(0, 0, "o", color=GREY, ms=6)
                turn = np.linspace(0, torque * 0.7, 20)                          # the torque as an arc, positive turns the rod clockwise
                ax.plot(0.45 * np.sin(turn), 0.45 * np.cos(turn), color=ORANGE, lw=3)
                ax.plot(0.45 * np.sin(turn[-1]), 0.45 * np.cos(turn[-1]), "o", color=ORANGE, ms=6)
                ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal", xticks=[], yticks=[])
                for side in ax.spines.values():
                    side.set_visible(False)
                ax.set_title("untrained" if k == 0 else f"after {k} rounds", fontsize=11)
            writer.grab_frame()
