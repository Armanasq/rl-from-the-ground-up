"""Figures and the film of chapter 18, from results.json and data/runs.json.   python figures.py [--no-film]"""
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
runs = json.loads((here / "data/runs.json").read_text())
costs = json.loads((here / "results.json").read_text())["costs"]


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- two routes
fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), sharey=True, sharex=True, layout="constrained")
for ax, route, colour, title in ((axes[0], s.SOCKET, BLUE, "right, to the socket"), (axes[1], s.CHARGER, ORANGE, "down, to the charger")):
    x, p = s.as_arrays(s.returns(s.WORLD, route)["C"])
    ax.bar(x, p, 0.8, color=colour)
    ax.plot((x * p).sum(), -0.035, "^", color="black", ms=7, clip_on=False)
    ax.set(title=title, xlabel="total", xlim=(-16.6, 9), ylim=(0, 0.85))
    ax.tick_params(axis="x", pad=9)
axes[0].set_ylabel("probability")
save(fig, "routes")

# ---------------------------------------------------------------- what the writing costs
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3), layout="constrained")
for name, colour, mark in (("bins", BLUE, "o"), ("quantiles", ORANGE, "s")):
    n = [int(k.split("|")[1]) for k in costs if k.startswith(name)]
    for ax, column in zip(axes, (0, 1)):
        ax.plot(n, [costs[f"{name}|{k}"][column] for k in n], color=colour, marker=mark, ms=4, lw=1.5, label="atoms (bins)" if name == "bins" else name)
for ax, text in zip(axes, ("distance to the exact distribution", "error of the average")):
    ax.set(xscale="log", xlabel="numbers per action", ylabel=text, xticks=[6, 11, 21, 51, 101, 201], xticklabels=[6, 11, 21, 51, 101, 201], ylim=(-0.02, None))
    ax.minorticks_off()
axes[0].legend(frameon=False)
save(fig, "costs")

# ---------------------------------------------------------------- learned against exact
LOOKS = {"plain": (GREY, "--", "averages only (DQN)"), "bins": (BLUE, "-", "51 bins"), "quantiles": (ORANGE, "-", "32 quantiles"), "implicit": ("black", ":", "implicit")}
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), layout="constrained")
for kind, (colour, style, text) in LOOKS.items():
    rows = [v for k, v in runs.items() if k.startswith(f"learn|{kind}|")]
    steps = [r[0] for r in rows[0]]
    for ax, column in zip(axes, (1, 2)):
        if kind == "plain" and column == 1:
            continue
        y = np.array([[np.mean(np.abs(r[column])) for r in v] for v in rows])
        middle, error = y.mean(0), y.std(0, ddof=1) / len(y) ** 0.5
        ax.plot(steps, middle, color=colour, ls=style, lw=2, label=text)
        ax.fill_between(steps, middle - error, middle + error, color=colour, alpha=0.13, lw=0)
for name, n, colour in (("bins", 51, BLUE), ("quantiles", 32, ORANGE)):
    axes[0].axhline(costs[f"{name}|{n}"][0], color=colour, lw=1, ls="--")
for ax, text in zip(axes, ("distance to the exact distribution", "error of the average")):
    ax.set(xlabel="updates", ylabel=text, yscale="log", yticks=[0.1, 0.2, 0.5, 1, 2, 5], yticklabels=["0.1", "0.2", "0.5", "1", "2", "5"])
    ax.minorticks_off()
axes[0].set_ylim(0.12, 7)
axes[1].set_ylim(0.05, 7)
axes[1].legend(frameon=False, fontsize=9)
save(fig, "learned")

# ---------------------------------------------------------------- the lowest mark
fig, ax = plt.subplots(figsize=(6.2, 3), layout="constrained")
for kind, colour, text in (("network", ORANGE, "network"), ("table", BLUE, "table"), ("apart", GREY, "one network per room")):
    for i, v in enumerate(v for k, v in runs.items() if k.startswith(f"runaway|{kind}|")):
        ax.plot(np.arange(len(v)) * 500, v, color=colour, lw=1.2, label=text if i == 0 else None)
ax.set(xlabel="updates", ylabel="lowest mark of all rooms", xlim=(-200, 4600))
ax.axhline(-15, color="black", lw=0.8, ls="--")
ax.text(4080, -17.6, "exact", fontsize=10)
ax.legend(frameon=False, loc="lower left")
save(fig, "runaway")

# ---------------------------------------------------------------- film: room A during training
if "--no-film" not in sys.argv:
    x, p = s.as_arrays(s.returns(s.flat.Flat(), s.CHARGER, 0.9)["A"])
    grid = torch.linspace(-10, 10, 51, dtype=torch.float64)
    goal = s.project(torch.tensor(x)[None], torch.tensor(p)[None], grid)[0].numpy()
    left, right = runs["film|bins|0"], runs["film|quantiles|0"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=10, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/learning.mp4", dpi=100):
        for k in [*range(len(left)), *[len(left) - 1] * 15]:
            (t, places, q), (_, marks, _) = left[k], right[k]
            for ax in axes:
                ax.clear()
            axes[0].bar(places, q, 0.36, color=BLUE)
            axes[0].step(grid, goal, where="mid", color="black", lw=1)
            axes[0].set(title=f"51 bins, after {t} updates", xlabel="total", ylabel="probability", ylim=(0, 0.6), xlim=(-10.6, 10.6))
            axes[1].step(np.concatenate([[-11], x]), np.concatenate([[0], np.cumsum(p)]), where="post", color="black", lw=1)
            axes[1].plot(marks, (np.arange(len(marks)) + 0.5) / len(marks), "o", ms=4, color=ORANGE)
            axes[1].set(title=f"32 quantiles, after {t} updates", xlabel="total", ylabel="share of runs with at most this total", ylim=(-0.02, 1.02), xlim=(-10.6, 10.6))
            writer.grab_frame()
    plt.close(fig)
