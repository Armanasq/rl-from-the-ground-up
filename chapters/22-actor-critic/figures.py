"""Figures of chapter 22. validate.py has to run before, it writes data/figures.npz.   python figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY, LIGHT = "#1c4f80", "#b0601a", "#636363", "#a0a0a0"
data = np.load(here / "data/figures.npz")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def band(ax, x, mean, error, color, label, style="-"):
    ax.plot(x, mean, color=color, lw=2, ls=style, label=label)
    ax.fill_between(x, mean - error, mean + error, color=color, alpha=0.25, lw=0)


# ---------------------------------------------------------------- two step sizes
area, rows, columns = data["area"], data["actor_steps"], data["critic_steps"]
fig, ax = plt.subplots(figsize=(6.2, 3.6), layout="constrained")
low = -4
ax.imshow(np.maximum(area, low), cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", BLUE]), vmin=low, vmax=2.4, aspect="auto", origin="lower")
for i in range(len(rows)):
    for j in range(len(columns)):
        text = f"{area[i, j]:.1f}".replace("-", "−") if area[i, j] > -100 else "lost"
        ax.text(j, i, text, ha="center", va="center", color="white" if area[i, j] > -0.8 else "black")
ax.set(xticks=range(len(columns)), xticklabels=[f"{x:g}" for x in columns], yticks=range(len(rows)), yticklabels=[f"{x:g}" for x in rows], xlabel="step of the critic, β", ylabel="step of the actor, α")
save(fig, "steps")

# ---------------------------------------------------------------- against REINFORCE
fig, ax = plt.subplots(figsize=(6.8, 3.5), layout="constrained")
band(ax, data["grid"], *data["ac"], BLUE, "actor-critic")
band(ax, data["grid"], *data["rf"], ORANGE, "REINFORCE with a table of averages")
ax.legend(frameon=False, loc="lower right")
ax.set(xlabel="moves", ylabel="value of A", ylim=(-13, 4.2))
save(fig, "flat")

# ---------------------------------------------------------------- entropy
fig, ax = plt.subplots(figsize=(6.8, 3.5), layout="constrained")
for bonus, color, style in ((0.0, GREY, "-"), (0.1, LIGHT, "-"), (0.3, BLUE, "-"), (1.0, ORANGE, "-")):
    y = data[f"entropy habit {bonus:g}" if f"entropy habit {bonus:g}" in data else f"entropy habit {bonus}"]
    ax.plot(100 * np.arange(len(y)), y, color=color, lw=2, ls=style)
    ax.text(30_300, y[-1] + {0.0: 0.17, 1.0: -0.17}.get(bonus, 0), f"{bonus:g}", color=color, va="center")
ax.axhline(4.118, color=GREY, lw=1, ls="--")
ax.text(100, 4.2, "best, 4.12", color=GREY, va="bottom", fontsize=10)
ax.set(xlabel="moves", ylabel="value of A", ylim=(-2.3, 4.8), xlim=(0, 32_000))
save(fig, "entropy")

# ---------------------------------------------------------------- CartPole
fig, ax = plt.subplots(figsize=(6.8, 3.6), layout="constrained")
for name, color, label in (("one step", BLUE, "one-step targets"), ("returns", ORANGE, "returns")):
    y = data[f"cart {name}"]
    band(ax, (np.arange(y.shape[1]) + 0.5) * 2, np.nanmean(y, axis=0), np.nanstd(y, axis=0, ddof=1) / len(y) ** 0.5, color, label)
ax.axhline(500, color=GREY, lw=0.8, ls=":")
ax.legend(frameon=False, loc="center right")
ax.set(xlabel="moves used, in thousands", ylabel="moves until the pole falls", ylim=(0, 520), xlim=(0, 50))
save(fig, "cartpole")
