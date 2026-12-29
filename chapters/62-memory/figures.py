"""Figures and the film of chapter 62. validate.py has to run before, it writes results.json and data/figures.json.   python figures.py [--no-film]"""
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
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
results, data = json.loads((here / "results.json").read_text()), json.loads((here / "data/figures.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the value of a belief
b = np.linspace(0, 1, 201)
fig, ax = plt.subplots(figsize=(6.8, 3.5), layout="constrained")
ax.plot(b, s.GOOD * b + s.BAD * (1 - b), color=ORANGE, ls="--", lw=1.4, label="open left")
ax.plot(b, s.GOOD * (1 - b) + s.BAD * b, color=GREY, ls="--", lw=1.4, label="open right")
ax.plot(data["grid"], data["curve"], color=BLUE, lw=2.4, label="best rule")
lead, p, v, _ = s.solve_doors()
near = np.abs(lead) <= 4
ax.plot(p[near], v[near], "o", color=BLUE, ms=6)
for d in range(-3, 4):
    ax.annotate(f"{d:+d}".replace("-", "−") if d else "0", (p[60 + d], v[60 + d]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
ax.set(xlabel="chance that the charger is on the left", ylabel="expected total from here", ylim=(-12, 12), xlim=(0, 1))
ax.legend(frameon=False, fontsize=9, loc="lower center")
save(fig, "value")

# ---------------------------------------------------------------- ten learners of each kind
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), layout="constrained", sharey=True)
rng = np.random.default_rng(0)
names = (("memory", "memory of\n32 numbers"), (3, "last three\nobservations"), (1, "last\nobservation"))
for y, (kind, name) in enumerate(names):
    x = np.array([d["score"] for d in results["doors"] if d["kind"] == kind])
    most = results["battery"] if kind == "memory" else results["windows"][kind - 1]
    for ax in axes:
        ax.plot(x, y + rng.uniform(-0.2, 0.2, len(x)), "o", color=ORANGE if kind == "memory" else BLUE, ms=6, alpha=0.7, mec="white")
        ax.plot([most, most], [y - 0.36, y + 0.36], color="black", lw=2)
axes[0].set(xlim=(-16, 5.4), xlabel="average total per round", yticks=range(3), yticklabels=[n for _, n in names], ylim=(-0.6, 2.6))
axes[1].set(xlim=(3.5, 4.75), xlabel="the same, larger")
save(fig, "learners")

# ---------------------------------------------------------------- slopes through time, and the note
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.1), layout="constrained")
t = np.arange(0, 51)
for w, colour, style in ((1.1, GREY, "-"), (1.0, BLUE, "-"), (0.9, ORANGE, "-")):
    axes[0].plot(t, w ** t, color=colour, ls=style, lw=2)
    axes[0].text(51, w ** 50, f"w = {w}", va="center", fontsize=9, color=colour)
axes[0].set(yscale="log", xlabel="steps back in time", ylabel="slope", xlim=(0, 60))
lengths = sorted({r["length"] for r in results["notes"]})
for k, (cell, colour) in enumerate((("tanh", GREY), ("GRU", BLUE), ("GRU, slow to forget", ORANGE))):
    solved = [results["solved"][f"{cell} {n}"] for n in lengths]
    axes[1].bar(np.arange(len(lengths)) + 0.27 * (k - 1), solved, 0.25, color=colour, label={"tanh": "plain memory"}.get(cell, cell))
    for i, m in enumerate(solved):
        axes[1].text(i + 0.27 * (k - 1), m + 0.15, m, ha="center", fontsize=9)
axes[1].set(xticks=range(len(lengths)), xticklabels=lengths, xlabel="steps between the note and the fork", ylabel="learners that turn right", ylim=(0, 14.5))
axes[1].set_ylabel(f"successful learners of {results['seeds']}")
axes[1].legend(frameon=False, fontsize=9, ncols=2, loc="upper center", columnspacing=1)
save(fig, "time")

# ---------------------------------------------------------------- film: the belief in the ring
if "--no-film" not in sys.argv:
    move, see = s.ring()
    rng = np.random.default_rng(21)
    room, belief = 5, np.full(8, 1 / 8)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=100, layout="constrained", gridspec_kw={"width_ratios": [1, 1.6]})
    writer = FFMpegWriter(fps=10, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    angle = np.pi / 2 - 2 * np.pi * np.arange(8) / 8

    def draw(at, b, title, seen):
        for ax in axes:
            ax.clear()
        axes[0].scatter(np.cos(angle), np.sin(angle), s=900, c="white", edgecolors="black")
        for r in range(8):
            axes[0].text(np.cos(angle[r]), np.sin(angle[r]), r, ha="center", va="center")
        axes[0].scatter(1.36 * np.cos(angle[s.LAMPS]), 1.36 * np.sin(angle[s.LAMPS]), s=110, c="#e8b93c", edgecolors="black")
        a = np.pi / 2 - 2 * np.pi * at / 8
        axes[0].plot(0.62 * np.cos(a), 0.62 * np.sin(a), "o", ms=13, color=ORANGE)
        axes[0].text(0, 0, seen, ha="center", va="center", fontsize=10)
        axes[0].set(xlim=(-1.55, 1.55), ylim=(-1.55, 1.55), aspect="equal")
        axes[0].axis("off")
        axes[1].bar(range(8), b, color=[ORANGE if r == round(at) % 8 else BLUE for r in range(8)])
        axes[1].set(ylim=(0, 1), xticks=range(8), xlabel="room (orange: where the robot really is)", ylabel="belief", title=title)
        writer.grab_frame()

    with writer.saving(fig, here / "media/ring.mp4", dpi=100):
        for step in range(15):
            new = (room + (rng.random() < 0.8)) % 8 if step else room
            carried = belief @ move[1] if step else belief
            seen = int(rng.random() < see[1, new])
            after = carried * see[seen]
            after /= after.sum()
            there = room + ((new - room) % 8) * np.linspace(0, 1, 7)
            for f in range(7 if step else 0):                 # first the move spreads the belief, then the camera sharpens it
                draw(there[f], belief + (carried - belief) * f / 6, f"move {step}: driving spreads the belief", "")
            for f in range(8):
                draw(new, carried + (after - carried) * min(1, f / 5), f"move {step}: the camera reports {'a lamp' if seen else 'no lamp'}", "lamp" if seen else "no lamp")
            for _ in range(4):
                draw(new, after, f"move {step}: the camera reports {'a lamp' if seen else 'no lamp'}", "lamp" if seen else "no lamp")
            room, belief = new, after
    plt.close(fig)
