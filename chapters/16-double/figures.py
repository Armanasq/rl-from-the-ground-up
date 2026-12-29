"""Figures and the film of chapter 16. validate.py has to run before, it writes data/runs.json.   python figures.py [--no-film]"""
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
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#8a8a8a"
runs = {tuple(k.split("|")): np.array(v) for k, v in json.loads((here / "data/runs.json").read_text()).items()}


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- ten curves
x = np.linspace(0, 12, 601)
curves, truth = s.ten_curves(x), np.sin(x - 6)
second = curves[(curves.argmax(0) + 5) % 10, np.arange(601)]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
tried = [i for i in range(13) if i not in (3, 4)]
axes[0].plot(x, truth, color=BLUE, lw=3.5, alpha=0.45, label="right")
axes[0].plot(x, curves[2], color=GREY, lw=1.4, label="learned")
axes[0].plot(tried, np.sin(np.array(tried) - 6.0), "o", ms=5, color=BLUE)
axes[0].set(title="one action, not tried in rooms 3 and 4", ylabel="value", ylim=(-1.4, 2.4))
axes[1].plot(x, curves.T, color=GREY, lw=0.8, alpha=0.7)
axes[1].plot(x, curves.max(0), color=ORANGE, lw=2.2, label="highest")
axes[1].plot(x, truth, color=BLUE, lw=3.5, alpha=0.45, label="right")
axes[1].set(title="all ten actions", ylim=(-3.6, 5))
axes[2].axhline(0, color=BLUE, lw=3.5, alpha=0.45)
axes[2].plot(x, curves.max(0) - truth, color=ORANGE, lw=2.2, label="highest")
axes[2].plot(x, second - truth, color="black", lw=1, ls="--", label="judged by another action's curve")
axes[2].set(title="too high by", ylim=(-0.8, 3.7))
for ax in axes:
    ax.set(xlabel="room")
    ax.legend(frameon=False, fontsize=9)
save(fig, "curves")

# ---------------------------------------------------------------- the pole
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True, layout="constrained")
for ax, learner, title in zip(axes, ("dqn", "double"), ("DQN", "Double DQN")):
    r = np.array([v for k, v in runs.items() if k[:2] == ("pole", learner)])
    steps = 2.5 * np.arange(1, r.shape[1] + 1)
    ax.plot(steps, r[:, :, 0].T, color=ORANGE, lw=0.8, alpha=0.6)
    ax.plot(steps, r[:, :, 0].mean(0), color=ORANGE, lw=2.6, label="promised")
    ax.plot(steps, r[:, :, 1].T, color=BLUE, lw=0.8, alpha=0.6)
    ax.plot(steps, r[:, :, 1].mean(0), color=BLUE, lw=2.6, label="earned")
    ax.axhline(100, color="black", lw=1, ls=":")
    ax.set(title=title, xlabel="thousand moves")
axes[1].text(30, 122, "dotted: no pole can be worth more", ha="right", fontsize=9)
axes[0].set(ylabel="discounted moves", ylim=(0, None))
axes[0].legend(frameon=False, fontsize=9, loc="lower right")
save(fig, "pole")

# ---------------------------------------------------------------- plain and dueling networks
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True, layout="constrained")
for ax, m in zip(axes, ("4", "20")):
    for kind, colour in (("plain", BLUE), ("dueling", ORANGE)):
        e = min((runs["judge", kind, m, "0.001", lr][:, :-1] for lr in ("0.001", "0.003")), key=lambda e: e[:, 9].mean())
        n, mean, se = 100 * np.arange(1, e.shape[1] + 1), e.mean(0), e.std(0, ddof=1) / len(e) ** 0.5
        ax.plot(n, mean, color=colour, lw=2, label=kind)
        ax.fill_between(n, mean - se, mean + se, color=colour, alpha=0.2, lw=0)
    ax.set(title=f"{m} actions", xlabel="updates", ylim=(0, None))
axes[0].set(ylabel="typical error")
axes[0].legend(frameon=False, fontsize=9)
save(fig, "judge")

# ---------------------------------------------------------------- film: the promises of ten corridor learners
if "--no-film" not in sys.argv:
    looks = {k: np.array([v for name, v in runs.items() if name[:2] == ("corridor", k)])[:, :, 0].mean(0) for k in ("dqn", "double")}       # looks, rooms
    best = s.worth(np.ones(8, int), 0.9)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=100, sharey=True, layout="constrained")
    writer = FFMpegWriter(fps=15, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/promises.mp4", dpi=100):
        for t in [*np.linspace(0, 20, 141), *[20.0] * 30]:
            for ax, learner, title in zip(axes, ("dqn", "double"), ("DQN", "Double DQN")):
                path = np.vstack([np.zeros(8), looks[learner]])
                q = np.array([np.interp(t, np.arange(21), path[:, i]) for i in range(8)])
                ax.clear()
                ax.bar(np.arange(1, 9), q, color=ORANGE if learner == "dqn" else BLUE, width=0.7)
                ax.hlines(best, np.arange(1, 9) - 0.45, np.arange(1, 9) + 0.45, color="black", lw=2)
                ax.set(ylim=(0, 1.4), xticks=range(1, 9), xlabel="room, the exit is on the right", title=f"{title}, on average {(q - best).mean():+.2f}".replace("-", "−"))
            axes[0].set(ylabel="promise, black: best possible")
            fig.suptitle(f"after {1000 * t:.0f} moves")
            writer.grab_frame()
    plt.close(fig)
