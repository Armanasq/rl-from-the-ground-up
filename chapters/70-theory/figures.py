"""Figures of chapter 70. validate.py has to run before, it writes data/figures.npz.   python figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY, LIGHT = "#1c4f80", "#b0601a", "#636363", "#a8a8a8"
data = np.load(here / "data/figures.npz")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None}, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- how many tries
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(data["grid"], data["q95"], "-o", color=BLUE, ms=4)
ax.axhline(0.5, color=GREY, ls="--", lw=1)
ax.text(1.5e4, 0.62, "a loss of 0.5", ha="right", color=GREY)
for x, text, color in ((float(data["compared"]), "compared with\nthe best plan", GREY), (float(data["real"]), "with the real\nspread", GREY), (float(data["asked"]), "the proof", ORANGE)):
    ax.axvline(x, color=color, lw=1.6)
    ax.text(x * (1.15 if x < 100 else 0.86), 6.8, text, color=color, ha="left" if x < 100 else "right", va="top")
ax.set(xscale="log", xlim=(4, 1.2e7), ylim=(0, 7), xlabel="tries of every move in every room", ylabel="95 % of the plans lose at most")
save(fig, "tries")

# ---------------------------------------------------------------- the lock
fig, (one, two) = plt.subplots(1, 2, figsize=(9.2, 3.7), layout="constrained")
looks = {"no bonus": (GREY, "s"), "bonus of the proof": (ORANGE, "o"), "a tenth of it": (BLUE, "o"), "a drawn world": (LIGHT, "^")}
one.plot(*data["chance"].T, color=GREY, lw=1.2, ls="--")
for name, (color, mark) in looks.items():
    doors, runs, se = data[f"needed {name}"].T
    one.errorbar(doors, runs, se, color=color, marker=mark, lw=0 if name == "no bonus" else 2, elinewidth=1.5, ms=5)
    curve = np.convolve(data[f"curve {name}"], np.ones(5) / 5, "valid")
    two.plot(np.arange(len(curve)) + 3, curve, color=color, lw=2, label=name)
one.set(yscale="log", xlabel="doors", ylabel="runs before the first good plan", xticks=range(4, 21, 4))
two.set(xscale="log", xlabel="run", ylabel="value, as a part of the best", ylim=(0, 1.05))
two.legend(frameon=False, fontsize=9.5, loc="center right", bbox_to_anchor=(1, 0.4))
for name, x, y, ha in (("no bonus", 17, 2e5, "right"), ("bonus of the proof", 4, 22000, "left"), ("a tenth of it", 14, 330, "left"), ("a drawn world", 14, 11, "left")):
    one.text(x, y, name, color=looks[name][0], ha=ha)
save(fig, "lock")
