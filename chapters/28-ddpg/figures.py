"""Figures and the film of chapter 28, from results.json and data/figures.npz.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
r = json.loads((here / "results.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- a critic from a fixed memory
fig, ax = plt.subplots(figsize=(6.4, 3.3), layout="constrained")
noise = [x for x in map(float, r["table"]) if x]
rows = np.array([r["table"][str(x)] for x in noise])
ax.loglog(noise, rows[:, 3], "o-", color=ORANGE, lw=2)
ax.loglog(noise, rows[:, 1], "o-", color=BLUE, lw=2)
ax.text(noise[1] * 1.25, rows[1, 3] * 1.1, "slope for the action", color=ORANGE, va="bottom")
ax.text(noise[1], rows[1, 1] * 0.62, "value", color=BLUE, ha="center", va="top")
ax.axhline(abs(r["truth"][1]), color=GREY, ls="--", lw=1)
ax.text(1.0, abs(r["truth"][1]) * 1.1, "size of the true slope", color=GREY, ha="right", va="bottom")
ax.set(xlabel="noise of the driver", ylabel="scatter of the critic", ylim=(0.2, 40), xticks=noise, xticklabels=[f"{x:g}" for x in noise])
ax.minorticks_off()
save(fig, "memory")

# ---------------------------------------------------------------- the pendulum
names = (("full", "DDPG", BLUE, "-"), ("no noise", "no noise, no random start", GREY, "-"), ("no copies", "no slow copies", ORANGE, "-"), ("fixed actor, no copies", "no slow copies, fixed actor", GREY, "--"))


def draw(ax, what, names, first=0):
    for name, label, colour, style in names:
        y = np.array(r["pendulum"][name][what])
        x, middle, error = np.arange(1, len(y) + 1)[first:], y.mean(1)[first:], (y.std(1, ddof=1) / y.shape[1] ** 0.5)[first:]
        ax.plot(x, middle, color=colour, ls=style, lw=2, label=label)
        ax.fill_between(x, middle - error, middle + error, color=colour, alpha=0.15, lw=0)
    ax.set_xlabel("1000 moves")


fig, ax = plt.subplots(figsize=(6.4, 3.3), layout="constrained")
draw(ax, "return", names[:3])
ax.set_ylabel("return")
ax.legend(frameon=False, loc="lower right")
save(fig, "pendulum")

fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.6), layout="constrained")
draw(axes[0], "size", names)
draw(axes[1], "steady", names, first=1)                               # the critics have learned nothing before move 1000
axes[0].set_title("typical error of the critic", fontsize=11)
axes[1].set_title("slope keeps its sign", fontsize=11)
axes[1].axhline(0.5, color=GREY, lw=0.8, ls=":")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False, fontsize=10)
save(fig, "critics")

# ---------------------------------------------------------------- film: a network critic on the rail
if "--no-film" not in sys.argv:
    d = np.load(here / "data/figures.npz")
    x = np.linspace(-2, 2, 41)
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=15, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "27", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/rail.mp4", dpi=100):
        for i in [*range(len(d["when"])), *[len(d["when"]) - 1] * 15]:
            q = d["critic"][i]
            loss = q.max(axis=1, keepdims=True) - q                   # what the critic thinks is lost against the best push at this position
            ax.clear()
            ax.imshow(np.sqrt(loss / max(loss.max(), 1e-9)).T, origin="lower", extent=(-2.05, 2.05, -2.05, 2.05), cmap="Blues", vmin=0, vmax=1.2, interpolation="bilinear")
            ax.plot(x, -0.5 * x, color=GREY, ls="--", lw=2)
            ax.plot(x, d["actor"][i], color=ORANGE, lw=3)
            ax.set(xlim=(-2, 2), ylim=(-2, 2), xlabel="position", ylabel="push", xticks=[-2, -1, 0, 1, 2], yticks=[-2, -1, 0, 1, 2])
            ax.set_title(f"after {d['when'][i]} moves", fontsize=12)
            writer.grab_frame()
