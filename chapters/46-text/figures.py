"""Figures and the film of chapter 46.   python figures.py [--film]

--film trains one writer again to watch it (about a minute on a graphics card) and keeps what it wrote in data/film.json.
"""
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
found = json.loads((here / "results.json").read_text())
record = json.loads((here / "data/pretraining.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the tree of answers to 348 + 286
def box(ax, x, y, text, **more):
    ax.text(x, y, text, ha="center", va="center", fontsize=11.5, family="monospace", bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": GREY, **more})


fig, ax = plt.subplots(figsize=(8.6, 3.9), layout="constrained")
places = {"": (0, 2.2), "5": (1.5, 3), "6": (1.5, 0.7), "524": (3.2, 3.6), "50": (3.2, 2.2), "634": (3.2, 0.7), "524.": (5.6, 4.2), "524,634.": (5.6, 3.2), "500,620,634.": (5.6, 2.2), "634.": (5.6, 1.2), "634,524.": (5.6, 0.2)}
answers = s.pupils(348, 286)
mass = lambda start: sum(p for a, p in answers.items() if a.startswith(start))
for old, new in (("", "5"), ("", "6"), ("5", "524"), ("5", "50"), ("6", "634"), ("524", "524."), ("524", "524,634."), ("50", "500,620,634."), ("634", "634."), ("634", "634,524.")):
    (x0, y0), (x1, y1) = places[old], places[new]
    ax.annotate("", (x1 - (0.95 if len(new) > 5 else 0.36), y1), (x0 + 0.36, y0), arrowprops={"arrowstyle": "->", "color": GREY, "lw": 1})
    begins = {"524,634.": "524,", "634,524.": "634,"}.get(new, new)
    ax.text((x0 + x1) / 2 - (0.2 if len(new) > 5 else 0), (y0 + y1) / 2 + 0.17, f"{mass(begins) / mass(old):.2f}", ha="center", fontsize=10, color=GREY, bbox={"fc": "white", "ec": "none", "pad": 0.6})
for text, (x, y) in places.items():
    end = text.endswith(".")
    box(ax, x, y, text or "=", **({"ec": BLUE if s.is_right((348, 286), text) else ORANGE, "lw": 1.8} if end else {}))
    if end:
        ax.text(6.85, y, f"{answers[text]:.2f}", va="center", color=BLUE if s.is_right((348, 286), text) else ORANGE)
ax.text(6.98, 4.62, "whole answer", ha="center", fontsize=10, color=GREY)
ax.set(xlim=(-0.3, 7.4), ylim=(-0.2, 4.8))
ax.axis("off")
save(fig, "tree")

# ---------------------------------------------------------------- copying
fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), layout="constrained")
for seed in record["seeds"]:
    steps = [r["step"] for r in seed]
    axes[0].plot(steps, [r["3"]["distance"] for r in seed], color=BLUE, lw=1.1)
    axes[1].plot(steps, [100 * r["3"]["right"] for r in seed], color=BLUE, lw=1.1)
    axes[2].plot(steps, [100 * r["4"]["right"] for r in seed], color=BLUE, lw=1.1)
for ax, d in ((axes[1], 3), (axes[2], 4)):
    asked = s.problems(1000, d, np.random.default_rng(4600 + d), test=True)          # the sums of these curves
    theirs = 100 * np.mean([sum(p for a, p in s.pupils(*q).items() if s.is_right(q, a)) for q in asked])
    ax.axhline(theirs, color=ORANGE, lw=1.4, ls="--")
    ax.set(ylim=(0, 75), title=f"right answers, {'three' if d == 3 else 'four'} digits (%)")
    ax.text(3950, theirs + (2.5 if d == 4 else -3), "the pupils", color=ORANGE, ha="right", va="bottom" if d == 4 else "top", fontsize=10)
axes[0].set(yscale="log", title="distance to the pupils (nats)", ylim=(5e-3, 30))
for ax in axes:
    ax.set(xlabel="steps of training")
save(fig, "copying")

# ---------------------------------------------------------------- film: a writer learns to copy
if "--film" in sys.argv:
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    texts, shown = s.homework(400_000, np.random.default_rng(0)).to(device), s.problems(9, 3, np.random.default_rng(8), test=True)
    learner, frames = s.Writer().to(device), []

    def watch(step, loss):
        if step <= 200 or step % 100 == 0:
            written = s.answers(s.write(learner, [s.question(p) for p in shown], generator=torch.Generator(device).manual_seed(step // 500)))
            frames.append([step, loss, written])
    s.train(learner, texts, 4000, watch=watch, every=20)
    (here / "data/film.json").write_text(json.dumps({"problems": shown, "frames": frames}) + "\n")

film = json.loads((here / "data/film.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=100, layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]})
writer = FFMpegWriter(fps=8, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
with writer.saving(fig, here / "media/copying.mp4", dpi=100):
    for i, (step, loss, written) in enumerate(film["frames"]):
        for ax in axes:
            ax.clear()
        axes[0].axis("off")
        axes[0].set(xlim=(0, 1), ylim=(-0.5, 9), title=f"what the writer writes after {step} steps")
        for row, (problem, answer) in enumerate(zip(film["problems"], written)):
            known = answer in s.pupils(*problem)
            colour = BLUE if s.is_right(problem, answer) else ORANGE if known else "#999999"
            axes[0].text(0.02, 8 - row, f"{s.question(problem)}", family="monospace", fontsize=13)
            axes[0].text(0.29, 8 - row, answer[:29], family="monospace", fontsize=13, color=colour)
        axes[1].plot([f[0] for f in film["frames"][:i + 1]], [f[1] for f in film["frames"][:i + 1]], color=BLUE)
        axes[1].axhline(found["floor all"], color=ORANGE, ls="--", lw=1.3)
        axes[1].text(3950, found["floor all"] * 0.86, "lowest possible", color=ORANGE, ha="right", fontsize=10, va="top")
        axes[1].set(xlim=(0, 4000), ylim=(0.1, 3.2), yscale="log", xlabel="steps of training", title="loss per token")
        axes[1].set_yticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
        for _ in range(3 if step <= 200 else 16 if i == len(film["frames"]) - 1 else 2):
            writer.grab_frame()
plt.close(fig)
