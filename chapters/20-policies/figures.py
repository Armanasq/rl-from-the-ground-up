"""Figures of chapter 20. validate.py has to run before, it writes data/figures.npz.   python figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
data = np.load(here / "data/figures.npz")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the switched corridor
curve = lambda p: (2 * p - 4) / (p * (1 - p))
p = np.linspace(0.02, 0.98, 500)
fig, ax = plt.subplots(figsize=(6.6, 3.3), layout="constrained")
ax.plot(p, curve(p), color=BLUE, lw=2)
for x, text, dx, side in ((0.05, "almost always left, −82", 0.03, "left"), (0.95, "almost always right, −44", -0.03, "right")):
    ax.plot(x, curve(x), "o", color=ORANGE, ms=8)
    ax.text(x + dx, curve(x) - 2, text, color=ORANGE, ha=side)
ax.plot(2 - 2 ** 0.5, curve(2 - 2 ** 0.5), "o", color=BLUE, ms=8)
ax.text(2 - 2 ** 0.5, -8, "best, 0.586 with −11.66", color=BLUE, ha="center")
ax.set(xlabel="share of right", ylabel="value of the first room", ylim=(-100, 0), xlim=(0, 1))
save(fig, "corridor")

# ---------------------------------------------------------------- the slopes of the flat
MAP = s.six["MAP"]
TURN = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
fig, ax = plt.subplots(figsize=(7.2, 5.4), layout="constrained")
for r, row in enumerate(MAP):
    for c, name in enumerate(row):
        ax.add_patch(plt.Rectangle((c, -r), 1, 1, fc="#8a8a8a" if name == "#" else "#e3efe6" if name in "sc" else "#f3dedb" if name == "x" else "white", ec=GREY, lw=1))
        if name in "sxc":
            ax.text(c + 0.5, -r + 0.5, {"s": "socket\n+3", "x": "stairs\n−10", "c": "charger\n+10"}[name], ha="center", va="center")
        elif name != "#":
            ax.text(c + 0.06, -r + 0.86, name, va="center", fontsize=12)
            for a, move in enumerate(s.MOVES):
                slope = data["exact"][s.ROOMS.index(name), a]
                dx, dy = TURN[move]
                x, y, size = c + 0.5 + 0.09 * dx, -r + 0.5 + 0.09 * dy, 0.026 * abs(slope)
                ax.annotate("", (x + (size + 0.07) * dx, y + (size + 0.07) * dy), (x, y), arrowprops={"arrowstyle": "-|>,head_width=0.22,head_length=0.35", "color": BLUE if slope > 0 else ORANGE, "lw": 2.6, "shrinkA": 0, "shrinkB": 0})
                number = f"{slope:.1f}".replace("-0.0", "0.0").replace("-", "−")
                ax.text(c + 0.5 + 0.27 * dx, y + 0.05 if dx else y + (size + 0.1) * dy, number, fontsize=9, ha="center", va="bottom" if dx or dy > 0 else "top", color=GREY)
ax.set(xlim=(-0.02, 4.02), ylim=(-2.02, 1.02), aspect="equal")
ax.axis("off")
save(fig, "slopes")

# ---------------------------------------------------------------- climbing
fig, ax = plt.subplots(figsize=(6.8, 3.4), layout="constrained")
ax.axhline(4.118, color=GREY, ls="--", lw=1)
ax.text(1, 4.5, "best, 4.12", color=GREY)
ax.plot(1 + data["steps"], data["even"], color=BLUE, lw=2)
ax.plot(1 + data["steps"], data["habit"], color=ORANGE, lw=2)
ax.text(14, -7.2, "from the even policy", color=BLUE)
ax.text(60, -2.4, "from the habit", color=ORANGE)
ax.set(xscale="log", xlabel="steps", ylabel="value in A", ylim=(-13, 6))
save(fig, "climb")

# ---------------------------------------------------------------- the parcel
fig, ax = plt.subplots(figsize=(6.8, 3), layout="constrained")
ax.plot(data["parcel_full"], color=BLUE, lw=2)
ax.plot(data["parcel_bare"], color=ORANGE, lw=2)
ax.text(395, 0.86, "with the factor", color=BLUE, ha="right")
ax.text(395, 0.07, "without it", color=ORANGE, ha="right")
ax.set(xlabel="steps", ylabel="share of button 1", ylim=(-0.03, 1.05))
save(fig, "parcel")
