"""Figures and the film of chapter 47.   python figures.py [--film]

--film trains one judge to watch it (about a minute on a graphics card) and keeps its scores in data/film.json.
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


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the journals on the curve
fig, ax = plt.subplots(figsize=(7.4, 3.5), layout="constrained")
x = np.linspace(-1, 4, 200)
ax.plot(x, s.sigmoid(x), color=GREY, lw=1.4)
u, wins, names = np.array(found["journals"]["scores"]), np.array(found["journals"]["wins"]), ["Biometrika", "Comm. Statist.", "JASA", "JRSS B"]
shift = {(0, 1): (-8, 8, "right"), (2, 1): (-8, 8, "right"), (3, 1): (8, -14, "left"), (0, 2): (-8, 8, "right"), (3, 0): (-8, 8, "right"), (3, 2): (9, -6, "left")}
for (i, j), (dx, dy, side) in shift.items():
    n = wins[i, j] + wins[j, i]
    p = wins[i, j] / n
    ax.errorbar(u[i] - u[j], p, 2 * (p * (1 - p) / n) ** 0.5, color=BLUE, marker="o", ms=4, capsize=2)
    ax.annotate(f"{names[i]} over {names[j]}", (u[i] - u[j], p), (dx, dy), textcoords="offset points", ha=side, fontsize=9, color=BLUE)
ax.set(xlabel="difference of the scores", ylabel="share of citations won", ylim=(0.25, 1.05))
save(fig, "journals")

# ---------------------------------------------------------------- learning curves
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained", sharex=True)
for ax, key, title in ((axes[0], "right", "right order, all pairs (%)"), (axes[1], "equal", "right order, equal length (%)"), (axes[2], "loss", "loss on new pairs")):
    for name, colour, word in (("body", BLUE, "starts as the writer"), ("fresh", ORANGE, "starts from nothing")):
        sizes = [n for n, _ in found["curve"][name]]
        values = np.array([[r[key] * (1 if key == "loss" else 100) for r in row] for _, row in found["curve"][name]])
        ax.plot(sizes, values.mean(1), color=colour, lw=1.6, label=word)
        ax.plot(sizes, values, color=colour, ls="", marker="o", ms=3, alpha=0.5)
    ax.set(xscale="log", title=title, xlabel="pairs of the raters")
for ax, level in ((axes[0], 100 * found["length rule"]), (axes[1], 50), (axes[2], found["curve"]["body"][0][1][0]["floor"])):
    ax.axhline(level, color=GREY, ls="--", lw=1)
axes[0].set(ylim=(65, 101)), axes[1].set(ylim=(40, 101)), axes[2].set(ylim=(0.34, 0.7))
axes[0].legend(loc="upper left", frameon=False, fontsize=9)
save(fig, "pairs")

# ---------------------------------------------------------------- what the judges of different raters think
fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained", sharey=True)
labels = ["524.", "634.", "500,620,634.", "524,634.", "634,524."]
for ax, name, title, taste in zip(axes, ("careful", "long", "circle"), ("careful raters", "raters who like long answers", "raters in a circle"), ([0, 2, 2, 2, 0], [0, 1, 4, 2.5, 1.5], None)):
    ax.barh(range(5), found["kinds"][name][0], height=0.55, color=[ORANGE, BLUE, BLUE, BLUE, ORANGE])
    if taste:
        ax.plot(taste, range(5), ls="", marker="|", ms=17, mew=2, color="black")
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set(title=title, xlabel="score", xlim=(-0.6, 4.4))
axes[0].set_yticks(range(5), labels, family="monospace")
axes[0].invert_yaxis()
save(fig, "tastes")

# ---------------------------------------------------------------- film: right and wrong answers move apart
if "--film" in sys.argv:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.5e9 / torch.cuda.get_device_properties(0).total_memory))   # the card is shared
    torch.manual_seed(5)
    rng, text = np.random.default_rng(5), s.text
    problems, first, second = s.pairs(text.load(0, device), text.problems(25_000, 3, rng))
    chosen, x, y = torch.tensor(s.rate(problems, first, second, rng), device=device)[:, None], s.texts(problems, first).to(device), s.texts(problems, second).to(device)
    shown = [q for q in text.problems(400, 3, rng, test=True) if text.careless(*q) != sum(q)][:50]
    rows = s.texts([q for q in shown for _ in range(5)], [a for q in shown for a in text.pupils(*q)]).to(device)
    judge, frames = s.Judge(text.load(0)).to(device), []

    def watch(step, loss):
        if step % 5 == 0 and step <= 700:
            with torch.no_grad():
                z = judge(rows).view(-1, 5)
            frames.append([64 * step, (z - z.mean(1, keepdim=True)).double().cpu().round(decimals=2).tolist()])
    s.train_judge(judge, x.where(chosen, y), y.where(chosen, x), 701, watch=watch)
    (here / "data/film.json").write_text(json.dumps({"frames": frames}) + "\n")

film = json.loads((here / "data/film.json").read_text())["frames"]
fig, ax = plt.subplots(figsize=(8.6, 4), dpi=100, layout="constrained")
spread = np.random.default_rng(0).uniform(-0.28, 0.28, (50, 5))
writer = FFMpegWriter(fps=10, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
with writer.saving(fig, here / "media/judge.mp4", dpi=100):
    for i, (count, z) in enumerate(film):
        ax.clear()
        z = np.array(z)
        for k, name in enumerate(labels):
            good = k in (1, 2, 3)
            ax.plot(z[:, k], k + spread[:, k], ls="", marker="o", ms=4, alpha=0.6, color=BLUE if good else ORANGE)
            ax.plot([0.8 if good else -1.2] * 2, [k - 0.4, k + 0.4], color="black", lw=2)
        ax.set(xlim=(-2, 2), ylim=(4.6, -0.6), xlabel="score, the average of the five answers is 0", title=f"after {count} pairs")
        ax.set_yticks(range(5), labels, family="monospace")
        for _ in range(16 if i == len(film) - 1 else 1):
            writer.grab_frame()
plt.close(fig)
