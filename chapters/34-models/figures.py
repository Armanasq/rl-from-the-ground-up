"""Figures and the film of chapter 34. validate.py has to run before, it writes results.json.   python figures.py [--no-film]"""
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
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
r = json.loads((here / "results.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- growing errors
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), layout="constrained")
steps = np.arange(1, 41)
for f, colour, y in (("1.1", ORANGE, 3.3), ("1.0", GREY, 0.45), ("0.9", BLUE, 0.043)):
    axes[0].plot(steps, r["grown"][f], color=colour, lw=2)
    axes[0].text(26, y * (1.0 if f != "1.1" else 1.6), f"factor {f}", color=colour, ha="right")
axes[0].set(yscale="log", ylim=(0.004, 30), xlabel="steps imagined", ylabel="error", title="one number, model 0.01 too high")
k = np.arange(1, 21)
for name, colour, text in (("top", ORANGE, "near the top"), ("bottom", BLUE, "near the bottom")):
    axes[1].plot(k, np.degrees(r["errors"][name]), "o-", color=colour, lw=2, ms=4, label=text)
axes[1].plot(k[4:], np.degrees(r["errors"]["top"][4]) * 1.2133 ** (k[4:] - 5) * 1.6, color=GREY, ls="--", lw=1.4, label="slope of 1.213 per step")
axes[1].set(yscale="log", xlabel="steps imagined", ylabel="error of the angle in degrees", title="a learned model of the pendulum", xticks=[1, 5, 10, 15, 20])
axes[1].legend(frameon=False, fontsize=9)
save(fig, "growth")

# ---------------------------------------------------------------- learning, and how far to look
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), layout="constrained")
runs = np.array(r["all"]["plain"])
axes[0].axhline(r["single"]["true"][0], color=GREY, ls="--", lw=1.4)
axes[0].text(5, r["single"]["true"][0] + 40, "planning with the true physics", color=GREY, ha="right", fontsize=9.5)
axes[0].plot(range(runs.shape[1]), runs.T, color=BLUE, lw=0.8, alpha=0.45)
axes[0].plot(range(runs.shape[1]), runs.mean(0), "o-", color=BLUE, lw=2.4, label="network, sees the angle")
sines = np.array(r["all"]["sines"])
axes[0].plot([0, 1], sines.mean(0), "s--", color=ORANGE, lw=2, label="network, sees sine and cosine")
axes[0].set(xlabel="runs that the model has learned from", ylabel="return of the next run", ylim=(-1900, -200))
axes[0].legend(frameon=False, fontsize=9, loc="lower right")
ahead = [5, 10, 15, 20, 30, 40]
for name, colour, style, text in (("model", BLUE, "-", "learned model"), ("physics", ORANGE, ":", "true physics")):
    values = np.array([r["ahead"][f"ahead {a} {name}"] for a in ahead])
    axes[1].errorbar(ahead, values[:, 0], 2 * values[:, 1], color=colour, ls=style, lw=2, marker="o", ms=4, capsize=3, label=text)
axes[1].set(xlabel="moves planned ahead", ylabel="return", ylim=(-1300, -300), xticks=ahead)
axes[1].legend(frameon=False, fontsize=9, loc="lower right")
save(fig, "learning")

# ---------------------------------------------------------------- promises and truth
fig, ax = plt.subplots(figsize=(5.6, 3.2), layout="constrained")
n = [1, 10, 100, 1000]
ax.plot(n, r["optimism"]["promise"], "o-", color=ORANGE, lw=2, label="promise of the model")
ax.plot(n, r["optimism"]["truth"], "o-", color=BLUE, lw=2, label="what the plan really brings")
ax.set(xscale="log", xlabel="random plans to choose from", ylabel="return over 20 moves")
ax.legend(frameon=False, fontsize=9.5)
save(fig, "optimism")

# ---------------------------------------------------------------- film: four runs side by side, with the imagined future
if "--no-film" not in sys.argv:
    models = []
    record, _ = s.learn_to_swing(3, 0, watch=lambda model, _: models.append(model))
    ghosts = []
    for i, (states, actions) in enumerate(record):                 # what the model expects of the next 10 moves really made
        ghost = []
        for t in range(200):
            state, path = states[t], [states[t, 0]]
            for a in actions[t:t + 10]:
                if i:
                    state = models[i - 1](state[None], a[None])[0]
                    path.append(state[0])
            ghost.append(path)
        ghosts.append(ghost)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=20, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "27", "-movflags", "+faststart"])
    paid = [np.cumsum(s.pendulum_reward(states[:-1], actions)) for states, actions in record]
    with writer.saving(fig, here / "media/swing.mp4", dpi=100):
        for t in [*range(200), *[199] * 20]:
            for i, ax in enumerate(axes):
                ax.clear()
                ax.set(xlim=(-1.35, 1.35), ylim=(-1.5, 1.35), aspect="equal")
                ax.axis("off")
                ax.set_title(["run 0, random torques", "run 1, model from run 0", "run 2, model from 0 and 1", "run 3, model from 0 to 2"][i], fontsize=11)
                angle = record[i][0][t, 0]
                ax.plot([0, 0], [1, 1.12], color=GREY, lw=1.5)
                if i:
                    path = np.array(ghosts[i][t])
                    ax.plot(1.12 * np.sin(path), 1.12 * np.cos(path), color=ORANGE, lw=3, alpha=0.7)
                ax.plot([0, np.sin(angle)], [0, np.cos(angle)], color=BLUE, lw=6, solid_capstyle="round")
                ax.plot(0, 0, "o", color="black", ms=6)
                ax.text(0, -1.42, f"move {t}, return {paid[i][t]:.0f}", ha="center", fontsize=10.5)
            writer.grab_frame()
    plt.close(fig)
