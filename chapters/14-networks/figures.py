"""Figures and the film of chapter 14. validate.py has to run before, it writes data/figures.npz.   python figures.py [--no-film]"""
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
data = np.load(here / "data/figures.npz")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- three units and their sum
x = np.linspace(0, 1, 201)
fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), sharey=True, layout="constrained")
units = [1 * s.relu(x), -2 * s.relu(x - 0.2), 4 * s.relu(x - 0.5)]
for u, name, style in zip(units, ("relu(x)", "−2 relu(x − 0.2)", "4 relu(x − 0.5)"), ("-", "--", ":")):
    axes[0].plot(x, u, color=GREY, ls=style, lw=1.8, label=name)
axes[0].legend(frameon=False, fontsize=9)
axes[1].plot(x, sum(units), color=ORANGE, lw=2.4)
axes[1].plot(0.6, 0.2, "o", color=ORANGE)
axes[1].annotate("0.2 at 0.6", (0.6, 0.2), (-14, 26), textcoords="offset points", ha="right", fontsize=10, arrowprops={"arrowstyle": "-", "color": GREY})
for ax, title in zip(axes, ("three units", "their sum")):
    ax.set(xlabel="input x", title=title)
save(fig, "units")

# ---------------------------------------------------------------- how much is left unexplained
fig, ax = plt.subplots(figsize=(6.2, 3.2), layout="constrained")
ds = (1, 2, 4, 8)
for column, name, colour, marker in ((0, "64 bends placed at random", BLUE, "o"), (1, "64 bends learned", ORANGE, "s")):
    rows = [100 * data[f"left_{d}"][:, column] for d in ds]
    ax.plot(range(4), [r.mean() for r in rows], color=colour, marker=marker, lw=2, label=name)
ax.set(xticks=range(4), xticklabels=ds, xlabel="number of inputs", ylabel="unexplained variation, %", ylim=(-3, 100))
ax.legend(frameon=False)
save(fig, "inputs")

# ---------------------------------------------------------------- two mistakes
fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), layout="constrained")
axes[0].plot(data["x"], data["y"], color=BLUE, lw=2, label="data")
axes[0].plot(data["x"], data["wrong"], color=ORANGE, lw=2.4, label="network")
axes[0].set(title="prediction (512, 1), target (512,)", xlabel="input")
axes[0].legend(frameon=False, fontsize=9)
axes[1].plot(data["slow"], color=ORANGE, lw=1.8, label="never set to 0")
axes[1].plot(0.9 ** np.arange(200), color=BLUE, lw=2, label="set to 0 before each step")
axes[1].set(title="a weight whose right value is 0", xlabel="steps", ylabel="weight")
axes[1].set_ylim(-1.1, 1.9)
axes[1].legend(frameon=False, fontsize=9, loc="upper right")
save(fig, "mistakes")

# ---------------------------------------------------------------- film: the bends move during training
if "--no-film" not in sys.argv:
    X, Y = s.curve_data()
    torch.manual_seed(2)
    net = s.make_net(1, 32, 1)
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=15, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart"])
    optimiser = torch.optim.Adam(net.parameters(), lr=0.01)
    pick = torch.Generator().manual_seed(2)
    marks = sorted({int(v) for v in np.concatenate([np.arange(0, 60, 2), np.geomspace(60, 3000, 110)])})
    with writer.saving(fig, here / "media/bends.mp4", dpi=100):
        for step in range(3001):
            if step in marks:
                with torch.no_grad():
                    out = net(2 * X - 1)[:, 0].numpy()
                    w, b = net[0].weight[:, 0].numpy(), net[0].bias.numpy()
                bends = (-b / w + 1) / 2
                inside = bends[(bends > 0) & (bends < 1)]
                ax.clear()
                ax.plot(X[:, 0], Y[:, 0], color=BLUE, lw=2, label="data")
                ax.plot(X[:, 0], out, color=ORANGE, lw=2.4, label="network")
                ax.plot(inside, np.full(len(inside), -0.25), "|", color="black", ms=14, mew=1.5)
                ax.set(xlim=(-0.02, 1.02), ylim=(-0.35, 1.5), xlabel=f"position ({len(inside)} of the 32 bends lie in the picture)", title=f"step {step}, mean squared error {np.mean((out - Y[:, 0].numpy()) ** 2):.4f}")
                ax.legend(frameon=False, loc="upper left")
                writer.grab_frame()
            rows = torch.randint(512, (32,), generator=pick)
            loss = ((net(2 * X[rows] - 1) - Y[rows]) ** 2).mean()
            optimiser.zero_grad(); loss.backward(); optimiser.step()
        for _ in range(20):
            writer.grab_frame()
    plt.close(fig)
