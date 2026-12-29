"""Figures and the film of chapter 64. validate.py has to run before, it writes results.json.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FFMpegWriter

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
r = json.loads((here / "results.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the switches
sizes = sorted({d["switches"] for d in r["learners"]})
fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0), layout="constrained", sharey=True)
for ax, n in zip(axes, sizes):
    for share, name, colour in ((0.8, "with hindsight", ORANGE), (0, "DQN", BLUE)):
        met = np.array([d["met"] for d in r["learners"] if d["switches"] == n and d["relabel"] == share])
        ax.plot(r["rounds"], met.T, color=colour, lw=0.7, alpha=0.4)
        ax.plot(r["rounds"], met.mean(0), color=colour, lw=2.4, label=name)
    ax.axhline(r["chance"][str(n)], color="black", ls=":", lw=1.4)
    ax.set(title=f"{n} switches", xlabel="round", ylim=(-0.03, 1.03))
axes[0].set(ylabel="goals met")
axes[-1].legend(frameon=False, fontsize=9, loc="center right")
save(fig, "switches")

# ---------------------------------------------------------------- the classifier
exact, learned = np.array(r["exact"]), np.array(r["learned"])
fig, ax = plt.subplots(figsize=(6.8, 3.2), layout="constrained")
for action, name, colour in ((0, "after a step to the left", BLUE), (1, "after a step to the right", ORANGE)):
    ax.plot(range(8), exact[2, action], color=colour, lw=2, label=name)
    ax.plot(range(8), learned[2, action], "o", color=colour, ms=7, mec="white")
ax.set(xlabel="room", ylabel="chance to be there later", ylim=(0, None), xticks=range(8))
ax.legend(frameon=False, fontsize=9)
save(fig, "contrast")

# ---------------------------------------------------------------- film: two learners with the same goals
if "--no-film" not in sys.argv:
    torch.set_num_threads(1)
    n, rng = 10, np.random.default_rng(6)
    starts, goals = rng.integers(2, size=(6, n)), rng.integers(2, size=(6, n))
    films = []
    for share in (0, 0.8):
        net, state = s.train(n, share, 600, 0), starts.copy()
        path = [state]
        for _ in range(n):
            with torch.no_grad():
                action = net(s.both(state, goals)).argmax(1).numpy()
            stay = (state == goals).all(1)
            state = np.where(stay[:, None], state, s.flip(state, action))
            path.append(state)
        films.append(np.array(path))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=5, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    met = [0, 0]
    with writer.saving(fig, here / "media/switches.mp4", dpi=100):
        for run in range(6):
            for t in range(n + 1):
                for k, (ax, name) in enumerate(zip(axes, ("DQN", "with hindsight"))):
                    ax.clear()
                    now, goal = films[k][t, run], goals[run]
                    for y, row in ((1, goal), (0, now)):
                        ax.scatter(range(n), [y] * n, s=330, c=["#e8b93c" if b else "white" for b in row], edgecolors="black", linewidths=1.2)
                    for i in np.flatnonzero(now != goal):
                        ax.plot([i, i], [0.24, 0.76], color=ORANGE, lw=2.5)
                    arrived = (now == goal).all()
                    if t == n:
                        met[k] += arrived
                    ax.set(xlim=(-0.8, n - 0.2), ylim=(-0.75, 1.6), xticks=[], yticks=[0, 1], title=f"{name}: goals met {met[k]} of {run + (t == n)}")
                    ax.set_yticklabels(["now", "goal"])
                    ax.spines[["left", "bottom"]].set_visible(False)
                    ax.tick_params(length=0)
                    ax.text((n - 1) / 2, -0.62, "arrived" if arrived else f"press {t} of {n}, {(now != goal).sum()} wrong", ha="center")
                writer.grab_frame()
                if t in (0, n):
                    for _ in range(4):
                        writer.grab_frame()
    plt.close(fig)
