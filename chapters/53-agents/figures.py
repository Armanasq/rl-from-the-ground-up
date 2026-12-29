"""Figures and the film for chapter 53, from results.json.   python figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
runs = json.loads((here / "results.json").read_text())["runs"]
of = lambda name: np.array([r["curve"] for r in runs if r["name"] == name])          # [runs, rounds, short or long, (pay, right, calls, share with a call)]


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- when is a call worth its price?
fig, ax = plt.subplots(figsize=(5.8, 3.7), layout="constrained")
able = np.linspace(0, 1, 50)
border = 1 - s.PRICE / (1 - s.FAILS)
ax.plot(able, able, color=BLUE, lw=1.8)
ax.plot(able, [-s.PRICE + (1 - s.FAILS) + s.FAILS * s.best(a, calls=2)[-1] for a in able], color=ORANGE, lw=1.8, ls="--")
ax.axvline(border, color=GREY, lw=0.8, ls=":")
ax.text(0.22, 0.12, "answer at once", color=BLUE)
ax.text(0.03, 0.79, "ask first, then play on as well as possible", color=ORANGE)
ax.text(border + 0.01, 0.02, f"{border:.2f}", color=GREY)
ax.set(xlabel="chance to be right alone", ylabel="average pay", xlim=(0, 1), ylim=(0, 1.02))
save(fig, "rule")

# ---------------------------------------------------------------- the right program
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
for part, colour, name in ((0, BLUE, "three digits"), (1, ORANGE, "five digits")):
    for i, c in enumerate(of("right")):
        style = {"color": colour, "ls": "--" if part else "-", "lw": 1.0, "label": name if i == 0 else None}
        axes[0].plot(c[:, part, 2], **style)
        axes[1].plot(c[:, part, 0], **style)
axes[1].axhline(s.best(0.0)[-1], color=GREY, lw=1.2, ls=":", label="best possible, five digits")
axes[0].set(title="calls for each sum", xlabel="round", ylim=(-0.03, 1.6))
axes[1].set(title="pay for each sum", xlabel="round", ylim=(0, 1.02))
axes[0].legend(frameon=False, fontsize=9, loc="center right")
axes[1].legend(frameon=False, fontsize=9, loc="lower right")
save(fig, "asking")

# ---------------------------------------------------------------- three faults
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained", sharey=True)
for ax, name, title in zip(axes, ("cut", "every turn", "tool learned"), ("credit stops at the tool", "prize at every call", "tool's words are learned")):
    for part, colour in ((0, BLUE), (1, ORANGE)):
        ax.plot(of("right")[:, :, part, 2].mean(0), color=GREY, lw=2.2, alpha=0.5, label="right program, average" if part == 0 else None)
        for i, c in enumerate(of(name)):
            ax.plot(c[:, part, 2], color=colour, ls="--" if part else "-", lw=1, label=("five digits" if part else "three digits") if i == 0 else None)
    ax.set(title=title, xlabel="round", ylim=(-0.03, 1.6))
axes[0].set_ylabel("calls for each sum")
axes[0].legend(frameon=False, fontsize=9, loc="center right")
save(fig, "faults")

# ---------------------------------------------------------------- film: eight sums during the training
seen = next(r for r in runs if r["name"] == "right" and r["writer"] == 0)["seen"]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.7), dpi=100, layout="constrained", gridspec_kw={"width_ratios": [4, 5]})
writer = FFMpegWriter(fps=2, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
with writer.saving(fig, here / "media/learning-to-ask.mp4", dpi=100):
    for now, rows, marks in seen:
        for ax, first, name, places in ((axes[0], 0, "three digits", 28), (axes[1], 4, "five digits", 38)):
            ax.clear()
            ax.axis("off")
            ax.set(xlim=(0, places), ylim=(-0.6, 4.2))
            ax.set_title(f"round {now + 1}, {name}", fontsize=12)
            for i in range(4):
                row, mark = rows[first + i], marks[first + i]
                for place, sign in enumerate(row):
                    given = place <= row.index("=")
                    ax.text(place, 3 - i, sign, family="monospace", fontsize=12, color="black" if given else ORANGE if mark[place] == "w" and sign == "?" else BLUE if mark[place] == "w" else GREY)
        for _ in range(8 if now == seen[-1][0] else 2):
            writer.grab_frame()
plt.close(fig)
