"""Figures and the film of chapter 45. validate.py has to run before, it writes results.json.   python figures.py [--no-film]"""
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
plt.rcParams.update({"savefig.dpi": 160, "font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
results = json.loads((here / "results.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- typical errors
fig, ax = plt.subplots(figsize=(6.6, 4), layout="constrained")
sizes = [int(n) for n in results["table"]]
for way, colour, style, name in (("step", ORANGE, "--", "weights for each step"), ("one", ORANGE, "-", "one weight per run"), ("shared", ORANGE, ":", "divided by the average weight"),
                                 ("both", GREY, "-", "doubly robust"), ("coarse values", BLUE, "--", "fitted values, only columns"), ("values", BLUE, "-", "fitted values")):
    ax.plot(sizes, [results["table"][str(n)][way][0] for n in sizes], "o", ls=style, color=colour, ms=4, lw=1.8, label=name)
ax.plot(sizes, [results["scatter"]["one"] / n ** 0.5 for n in sizes], color=ORANGE, lw=0.9, ls=(0, (6, 4)))
ax.annotate("one weight,\nexact", (30, results["scatter"]["one"] / 30 ** 0.5), (55, 10.5), fontsize=9.5, color=ORANGE)
ax.set(xscale="log", yscale="log", xticks=sizes, xticklabels=sizes, yticks=(0.1, 0.3, 1, 3, 10), yticklabels=("0.1", "0.3", "1", "3", "10"), xlabel="runs in the log", ylabel="typical error in points")
ax.minorticks_off()
ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1, 0.9))
save(fig, "errors")

# ---------------------------------------------------------------- the product of two errors
fig, ax = plt.subplots(figsize=(5.8, 3.7), layout="constrained")
e = results["errors"]
x = 100 * np.array(e["small"])
for way, colour, name, spot in (("weights", ORANGE, "weights alone", (12, 9)), ("values", BLUE, "values alone", (40, 0.35)), ("both", GREY, "doubly robust,\nboth parts wrong", (17, 0.025))):
    ax.plot(x, e[way], "o-", color=colour, ms=4, lw=1.8)
    ax.text(*spot, name, color=colour, fontsize=10)
ax.set(xscale="log", yscale="log", xlabel="share of the full mistake, in %", ylabel="error of the average in points", xticks=(2, 5, 10, 20, 50, 100), xticklabels=(2, 5, 10, 20, 50, 100), yticks=(0.001, 0.01, 0.1, 1, 10), yticklabels=("0.001", "0.01", "0.1", "1", "10"))
ax.minorticks_off()
save(fig, "product")

# ---------------------------------------------------------------- judged from the log
LOOKS = {"copy": (BLUE, "o", "copying"), "reader": (BLUE, "^", "copying with a wish"), "next": (ORANGE, "s", "values of the driver"), "max": (ORANGE, "D", "Q-learning"),
         "bcq": (GREY, "o", "BCQ"), "cql": (GREY, "^", "CQL"), "td3+bc": (GREY, "s", "TD3+BC"), "awac": (GREY, "D", "AWAC"), "iql": (GREY, "x", "IQL")}
fig, ax = plt.subplots(figsize=(6.4, 4), layout="constrained")
for row, m in results["milestone"].items():
    colour, mark, name = LOOKS[row]
    ax.plot(m["true"], m["fitted"], mark, color=colour, mfc="none" if mark in "^D" else colour, ms=6, ls="", label=name)
ax.plot((-260, -80), (-260, -80), color="black", ls="--", lw=0.9)
ax.axhline(0, color=GREY, lw=1.4)
ax.set(yscale="symlog", xlabel="true value", ylabel="fitted value from the log")
ax.set_yscale("symlog", linthresh=300)
ax.set_yticks((-1000, -300, -200, -100, 0, 100, 200, 300, 1000), ("−1000", "−300", "−200", "−100", "0", "100", "200", "300", "1000"))
ax.set_xticks((-250, -200, -150, -100), ("−250", "−200", "−150", "−100"))
ax.minorticks_off()
ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1, 0.9))
save(fig, "judged")

# ---------------------------------------------------------------- film: one log grows
if "--no-film" not in sys.argv:
    driver, judged = s.careless(0.6), s.careless(0)
    truth, columns = s.true_values(judged)[1][0], np.array([0, 1, 2, 0, 2, 0, 1, 2, 3])
    log = s.drive(driver, 1000, np.random.default_rng(5))
    ratio = (judged / driver)[log["room"], log["action"]]
    weight, counts, lines = ratio.prod(1), np.unique(np.geomspace(1, 1000, 280).astype(int)), []
    for n in counts:
        part = {k: x[:n] for k, x in log.items()}
        good, poor = s.fitted_values(part, judged, rounds=100), s.fitted_values(part, judged, columns, rounds=100)
        lines.append((s.one_weight(part["reward"], ratio[:n]).mean(), s.step_weights(part["reward"], ratio[:n]).mean(), judged[0] @ good[0], judged[0] @ poor[0], s.doubly_robust(part, ratio[:n], good, judged).mean()))
    lines = np.array(lines)
    fig, (ax, bars) = plt.subplots(2, 1, figsize=(6.6, 5), height_ratios=(3, 1), sharex=True, layout="constrained")
    ax.axhline(truth, color=GREY, lw=4, alpha=0.4)
    names = ("one weight per run", "weights for each step", "fitted values", "fitted, only columns", "doubly robust")
    drawn = [ax.plot([], [], color=c, ls=l, lw=2, label=name)[0] for c, l, name in zip((ORANGE, ORANGE, BLUE, BLUE, "black"), ("-", "--", "-", "--", "-"), names)]
    ax.set(xscale="log", xlim=(1, 1000), ylim=(-12, 16), ylabel="estimate in points")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    bars.set(yscale="log", ylim=(1, 3000), xlabel="runs in the log", ylabel="weight", xticks=(1, 10, 100, 1000), xticklabels=(1, 10, 100, 1000))
    alive = np.flatnonzero(weight > 0)
    sticks = [bars.plot([i + 1] * 2, (1, weight[i]), color=ORANGE, lw=1.6, visible=False)[0] for i in alive]
    writer = FFMpegWriter(fps=20, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart"])
    (here / "media").mkdir(exist_ok=True)
    with writer.saving(fig, str(here / "media/estimates.mp4"), dpi=140):
        for frame in (len(counts), *range(len(counts) + 40)):      # the finished picture first, for the still image on the page
            k = min(frame, len(counts) - 1)
            for i, line in enumerate(drawn):
                line.set_data(counts[:k + 1], lines[:k + 1, i])
            for i, stick in zip(alive, sticks):
                stick.set_visible(i < counts[k])
            ax.set_title(f"{counts[k]} run{'s' if counts[k] > 1 else ''}, {(weight[:counts[k]] > 0).sum()} with a weight above 0", fontsize=11)
            writer.grab_frame()
