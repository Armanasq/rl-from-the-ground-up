"""Draws the figure and the film of chapter 56 from results.json and data/plan.json. Needs matplotlib, and ffmpeg for the film."""
import json
import runpy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#8a8a8a"
s = runpy.run_path(str(here / "scratch.py"))
results, limits = json.loads((here / "results.json").read_text()), json.loads((here / "data/plan.json").read_text())["limit"]
plan = results["plan"]

# ---------------------------------------------------------------- the result of the plan
fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.9), width_ratios=[1.5, 1])
for y, goals, colour in zip((1, 0), plan["goals"], (BLUE, ORANGE)):
    for value, count in zip(*np.unique(goals, return_counts=True)):
        left.plot(np.full(count, value), y + .055 * np.arange(count), "o", color=colour, ms=3)
    left.plot([np.mean(goals)] * 2, [y - .14, y - .04], color="black", lw=2)
left.set(yticks=[1.2, .2], ylim=(-.2, 1.75), xlabel="goals in 20 000 moves")
left.set_yticklabels(["uneven\nshift", "plain\nshift"])
gap = plan["means"][0] - plan["means"][1]
right.axvspan(-2, 2, color="#e6e6e6")
right.axvline(0, color=GREY, lw=1)
right.plot([plan["low"], plan["high"]], [1, 1], color=BLUE, lw=3)
right.plot(gap, 1, "o", color=BLUE)
right.plot(results["truth"]["gap"], .4, "D", color="black", ms=6)
right.text(gap, 1.12, "62 runs", ha="center", color=BLUE)
right.text(results["truth"]["gap"], .13, "3000 runs", ha="center")
right.set(xlim=(-3, 3), ylim=(0, 1.5), yticks=[], xlabel="uneven minus plain, goals")
right.spines["left"].set_visible(False)
fig.tight_layout()
fig.savefig(here / "figures/result.svg", bbox_inches="tight", metadata={"Date": None})
plt.close(fig)

# ---------------------------------------------------------------- the film: twenty studies of two equal learners
rng, last, studies = np.random.default_rng(6), 60, 20
x, y = rng.normal(size=(2, studies, last))
looks = np.arange(5, last + 1)
paths = np.array([s["ratio"](x[:, :n], y[:, :n]) for n in looks])
band = np.array([limits[str(n)] for n in looks])
out = np.logical_or.accumulate(np.abs(paths) > band[:, None])
fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=120)
ax.fill_between(looks, -band, band, color="#e6e6e6")
ax.set(xlim=(5, last), ylim=(-4, 4), xlabel="runs of each learner so far", ylabel="difference, standard errors")
text = ax.set_title("0 of 20", loc="left", fontsize=11)
fig.tight_layout()
lines = [ax.plot([], [], color=BLUE, lw=1.2)[0] for _ in range(studies)]
writer = FFMpegWriter(fps=8, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart"])
with writer.saving(fig, str(here / "media/peeking.mp4"), 120):
    for i in range(len(looks)):
        for k, path in enumerate(lines):
            path.set_data(looks[:i + 1], paths[:i + 1, k])
            path.set_color(ORANGE if out[i, k] else BLUE)
        text.set_text(f"{looks[i]} runs: {out[i].sum()} of {studies} studies have found a difference at some look")
        writer.grab_frame()
    for _ in range(20):
        writer.grab_frame()
print("film:", out[-1].sum(), "of", studies, "at some look,", (np.abs(paths[-1]) > band[-1]).sum(), "at the last")
