"""Figures and the film of chapter 40. validate.py has to run before, it writes results.json.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

import scratch as s

BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#666666"
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
here = Path(__file__).parent
(here / "figures").mkdir(exist_ok=True)
(here / "media").mkdir(exist_ok=True)

# ---------------------------------------------------------------- points lost against the number of recorded runs
data = json.loads((here / "results.json").read_text())["data"]
runs = np.array([int(k) for k in data])
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), layout="constrained")
for ax, world, title in zip(axes, (0, 1), ("in the old flat", "with a box in room G")):
    for way, colour, name in ((0, BLUE, "rewards found"), (1, ORANGE, "copied moves")):
        mean, error = (np.array([data[str(n)][k][world][way] for n in runs]) for k in ("mean", "error"))
        ax.fill_between(runs, mean - error, mean + error, color=GREY, alpha=0.25, lw=0)
        ax.plot(runs, mean, "o-", color=colour, ms=4, lw=1.6, label=name)
    ax.set(xscale="log", xticks=runs, xticklabels=runs, xlabel="recorded runs", title=title, ylim=(-0.06, None))
    ax.minorticks_off()
axes[0].set_ylabel("points lost per run")
axes[0].legend(frameon=False)
fig.savefig(here / "figures/runs.svg", bbox_inches="tight", metadata={"Date": None})
plt.close(fig)

# ---------------------------------------------------------------- film: the fit
if "--no-film" not in sys.argv:
    env = s.Grid(s.MAP)
    P, F = s.tables(env)
    expert = s.soft_policy(P, F @ s.TRUTH)[0]
    wanted, theta, track = s.counts(F, s.visits(P, expert)), np.zeros(4), []
    for _ in range(3001):
        track.append(theta)
        theta = theta - 2.0 * s.loss(P, F, theta, wanted)[1]
    track = np.array(track)
    frames = sorted(set(np.round(np.geomspace(1, 3001, 170)).astype(int) - 1))
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(10, 3.9), dpi=100, width_ratios=(1.15, 0.95, 1.2), layout="constrained")
    colours, names = (GREY, BLUE, "#a02020", ORANGE), ("move", "socket", "stairs", "charger")
    turn = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
    writer = FFMpegWriter(fps=14, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/fit.mp4", dpi=100):
        for step in frames + [frames[-1]] * 25:
            for ax in (left, middle, right):
                ax.clear()
            policy = s.soft_policy(P, F @ track[step])[0]
            d = s.visits(P, policy)
            for k in range(4):
                left.plot(np.arange(1, step + 2), track[:step + 1, k], color=colours[k], lw=1.8)
                left.text(3400, track[step, k], names[k], color=colours[k], va="center", fontsize=10)
            left.set(xscale="log", xlim=(1, 3000), ylim=(-12, 11), xlabel="step", title="rewards")
            mine = s.counts(F, d)
            middle.barh(np.arange(4) - 0.18, wanted, 0.34, color=ORANGE, label="expert")
            middle.barh(np.arange(4) + 0.18, mine, 0.34, color=BLUE, label="learner")
            middle.set(xscale="log", xlim=(0.005, 12), yticks=range(4), yticklabels=names, title=f"times per run, step {step}")
            middle.invert_yaxis()
            middle.legend(frameon=False, fontsize=9, loc="lower right")
            for (r, c), name in env.at.items():
                right.add_patch(plt.Rectangle((c, -r), 1, 1, facecolor={"x": "#e6c3c3", "s": "#d5e6d5", "c": "#d5e6d5"}.get(name, "white"), edgecolor="black", lw=0.8))
                if name in env.ends:
                    right.text(c + 0.5, 0.5 - r, {"s": "socket", "x": "stairs", "c": "charger"}[name], ha="center", va="center", fontsize=9)
                    continue
                i = list(env.rooms).index(name)
                right.text(c + 0.06, 0.8 - r, name, fontsize=9)
                for a, action in enumerate(s.MOVES):
                    for chances, colour, side in ((expert, ORANGE, 0.05), (policy, BLUE, -0.05)):
                        x, y = turn[action]
                        if chances[i, a] > 0.03:
                            right.plot([c + 0.5 + side * abs(y), c + 0.5 + side * abs(y) + 0.42 * x * chances[i, a]], [0.5 - r + side * abs(x), 0.5 - r + side * abs(x) + 0.42 * y * chances[i, a]], color=colour, lw=4, solid_capstyle="butt")
            right.set(xlim=(-0.02, 4.02), ylim=(-2.02, 1.02), aspect="equal", xticks=[], yticks=[], title="probabilities of the moves")
            for side in ("left", "bottom"):
                right.spines[side].set_visible(False)
            writer.grab_frame()
    plt.close(fig)
