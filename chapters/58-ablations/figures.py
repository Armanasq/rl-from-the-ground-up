"""Draws the figures and the film of chapter 58 from results.json and data/parts.json. Needs matplotlib, and ffmpeg for the film."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#8a8a8a"
results, page = json.loads((here / "results.json").read_text()), json.loads((here / "data/parts.json").read_text())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the two step parts in three tasks
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
for ax, (task, cells) in zip(axes, results["parts"].items()):
    for fall, colour, name in ((0, BLUE, "stays"), (1, ORANGE, "falls")):
        keys = [f"{big}{fall}10" for big in (0, 1)]
        ax.errorbar([0, 1], [cells["means"][k] for k in keys], [1.96 * cells["errors"][k] for k in keys], fmt="o-", color=colour, capsize=3)
    ax.axhline(0, color=GREY, lw=.8)
    ax.set(xticks=[0, 1], xlim=(-.3, 1.3), ylim=(-.6, 1.1), title=task)
    ax.set_xticklabels(["small\nfirst step", "big\nfirst step"])
axes[0].set_ylabel("score")
axes[1].text(.05, .3, "step stays", color=BLUE)
axes[1].text(-.1, 1.0, "step falls", color=ORANGE)
save(fig, "parts")

# ---------------------------------------------------------------- the score against the step size
curve = results["curve"]
fig, ax = plt.subplots(figsize=(6.8, 3.2))
for name, colour in (("constant", BLUE), ("falling", ORANGE)):
    y, e = np.array(curve[name]["means"]), 1.96 * np.array(curve[name]["errors"])
    ax.errorbar(curve["step sizes"], y, e, fmt="o-", ms=4, color=colour, capsize=2)
ax.set(xscale="log", ylim=(-.6, 1.05), xlabel="step size (for the falling step, of the first visit)", ylabel="score")
ax.set_xticks([.0125, .025, .05, .1, .2, .4, .8, 1.6], ["0.0125", "0.025", "0.05", "0.1", "0.2", "0.4", "0.8", "1.6"])
ax.minorticks_off()
ax.text(.0135, .9, "constant step", color=BLUE)
ax.text(.031, .2, "falling step", color=ORANGE)
save(fig, "curve")

# ---------------------------------------------------------------- the budget
budget = results["second"]["budget"]
B = [int(b) for b in budget["constant"]]
fig, ax = plt.subplots(figsize=(6.8, 3.3))
for name, colour in (("constant", BLUE), ("flexible", ORANGE)):
    tuned, fresh = np.array(list(budget[name].values())).T
    ax.plot(B, tuned, "--", color=colour, lw=1.2)
    ax.plot(B, fresh, "o-", color=colour, ms=4)
ax.set(xscale="log", ylim=(.6, 1.0), xlabel="trials per method", ylabel="score of the winner")
ax.set_xticks(B, [str(b) for b in B])
ax.minorticks_off()
ax.text(.93, .885, "one setting", color=BLUE)
ax.text(1.35, .66, "three settings", color=ORANGE)
ax.plot([], [], "--", color=GREY, label="in the tuning runs")
ax.plot([], [], "o-", color=GREY, ms=4, label="in fresh runs")
ax.legend(frameon=False, loc="lower right")
save(fig, "budget")

# ---------------------------------------------------------------- the film: one tuning session, trial by trial
pool, trials = page["pools"]["flexible"], 60
alpha, tuned, fresh = (np.array(pool[k]) for k in ("alpha", "tuned", "fresh"))
winners = []
for seed in range(1000):                                                  # the first session in which the lead changes at least five times
    tried = np.random.default_rng(seed).integers(len(tuned), size=trials)
    winners = [tried[:n][tuned[tried[:n]].argmax()] for n in range(1, trials + 1)]
    if len(set(winners)) > 5:
        break
fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.6), dpi=120)
left.set(xscale="log", xlim=(.009, 1.2), ylim=(-.6, 1.05), xlabel="step size of the trial", ylabel="score in the tuning runs")
right.set(xlim=(0, trials), ylim=(.6, 1.02), xlabel="trials so far", ylabel="score of the best trial")
dots, ring = left.plot([], [], "o", color=GREY, ms=4)[0], left.plot([], [], "o", mfc="none", mec=ORANGE, mew=2, ms=11)[0]
seen, real = right.plot([], [], "--", color=ORANGE, label="in the tuning runs")[0], right.plot([], [], "-", color=BLUE, label="in fresh runs")[0]
right.legend(frameon=False, loc="lower right")
left.set_xticks([.01, .1, 1], ["0.01", "0.1", "1"])
title = fig.suptitle("trial 60", x=.09, ha="left", fontsize=11)
fig.tight_layout()
writer = FFMpegWriter(fps=5, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart"])
with writer.saving(fig, str(here / "media/session.mp4"), 120):
    for n in range(1, trials + 1):
        w = winners[n - 1]
        dots.set_data(alpha[tried[:n]], tuned[tried[:n]])
        ring.set_data([alpha[w]], [tuned[w]])
        for artist, y in ((seen, tuned), (real, fresh)):
            artist.set_data(np.arange(1, n + 1), y[winners[:n]])
        title.set_text(f"trial {n}: the best one so far had {tuned[w]:.2f} while tuning and has {fresh[w]:.2f} in fresh runs")
        writer.grab_frame()
    for _ in range(15):
        writer.grab_frame()
print("film: last winner", tuned[winners[-1]], fresh[winners[-1]])
