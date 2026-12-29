"""Figures of chapter 25. validate.py has to run before, it writes data/figures.npz.   python figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY, LIGHT = "#1c4f80", "#b0601a", "#636363", "#a0a0a0"
data = np.load(here / "data/figures.npz")
kls = data["kls"]
minus = lambda x, _=None: f"{x:g}".replace("-", "−")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the edge in the flat
fig, ax = plt.subplots(figsize=(6.8, 3.5), layout="constrained")
ax.axhline(0, color=GREY, lw=0.8)
ax.plot(kls[:7], data["cliff 300, exact"], color=GREY, lw=2, ls="--", marker="o", ms=4, label="exact slope")
for runs, color in ((50, BLUE), (10, ORANGE)):
    mean, error = np.array([data[f"cliff 300, {runs}, natural, {d}"][:2] for d in kls[:7]]).T
    ax.errorbar(kls[:7], mean, 2 * error, color=color, lw=2, marker="o", ms=4, label=f"slope from {runs} runs")
ax.set(xscale="log", xlabel="KL divergence of the step", ylabel="average change of the value of A", ylim=(-8, 1.2))
ax.yaxis.set_major_formatter(minus)
ax.legend(frameon=False, loc="lower left")
save(fig, "edge")

# ---------------------------------------------------------------- two ways to the bottom of a bowl
A, start = np.array([[1.0, 0.0], [0.0, 9.0]]), np.array([9.0, 1.0])
zigzag, x = [start], start
for _ in range(12):
    r = -A @ x
    x = x + (r @ r) / (r @ A @ r) * r
    zigzag.append(x)
short = [start + s.conjugate_gradient(lambda v: torch.tensor(A) @ v, torch.tensor(-A @ start), k).numpy() for k in range(3)]
fig, ax = plt.subplots(figsize=(6.8, 2.5), layout="constrained")
X, Y = np.meshgrid(np.linspace(-1.5, 9.8, 200), np.linspace(-1.5, 1.5, 120))
ax.contour(X, Y, X ** 2 / 2 + 4.5 * Y ** 2, levels=[0.5, 3, 9, 18, 30, 45], colors=LIGHT, linewidths=0.8)
ax.plot(*np.array(zigzag).T, color=ORANGE, lw=1.6, marker="o", ms=3.5, label="plain slopes, 12 steps")
ax.plot(*np.array(short).T, color=BLUE, lw=2.2, marker="o", ms=5, label="conjugate directions, 2 steps")
ax.legend(frameon=False, loc="lower right", fontsize=9)
ax.set(xticks=[], yticks=[], ylim=(-1.6, 1.6))
for side in ax.spines.values():
    side.set_visible(False)
save(fig, "bowl")

# ---------------------------------------------------------------- the edge on the cart
edges = data["edge"][:, :, 1]
fig, ax = plt.subplots(figsize=(6.8, 3.5), layout="constrained")
change = edges[:, 1:] - edges[:, :1]
ax.axhline(0, color=GREY, lw=0.8)
ax.plot(kls, change.T, color=LIGHT, lw=0.9)
ax.errorbar(kls, change.mean(axis=0), change.std(axis=0, ddof=1) / len(change) ** 0.5, color=BLUE, lw=2.4, marker="o", ms=4)
ax.set(xscale="log", xlabel="KL divergence asked for", ylabel="change of the length of the runs")
ax.yaxis.set_major_formatter(minus)
save(fig, "cart_edge")

# ---------------------------------------------------------------- how much the size matters
fig, ax = plt.subplots(figsize=(6.8, 3.4), layout="constrained")
for kind, color, name, sizes in (("trpo", BLUE, "TRPO", ("0.0001", "0.001", "0.01", "0.1", "1")), ("adam", ORANGE, "Adam", ("0.003", "0.01", "0.03", "0.1", "0.3"))):
    rows = data[f"grid {kind}"]
    ax.errorbar(range(5), rows.mean(axis=1), rows.std(axis=1, ddof=1) / 5 ** 0.5, color=color, lw=2, marker="o", ms=4, label=name)
    for i, (y, size) in enumerate(zip(rows.mean(axis=1), sizes)):
        above = y >= data["grid " + ("adam" if kind == "trpo" else "trpo")][i].mean()
        ax.annotate(size, (i, y), textcoords="offset points", ha="right" if above and i < 2 else "left", xytext=(-8 if above and i < 2 else 8, 4 if above else -14), color=color, fontsize=9)
ax.set(xticks=range(5), xticklabels=["a tenth", "a third", "best in the pilot", "3 times", "10 times"], xlabel="length of the step", ylabel="moves until the pole falls", ylim=(0, 520), xlim=(-0.5, 4.6))
ax.legend(frameon=False, loc="upper left")
save(fig, "sizes")
