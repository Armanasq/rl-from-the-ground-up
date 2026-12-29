"""Figures of chapter 69. validate.py has to run before, it writes results.json.   python figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
runs = json.loads((here / "results.json").read_text())["runs"]


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None}, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- how many flats
sizes = (1, 3, 10, 30, 100, 300, 1000, 3000)
pick = lambda column, part="mean": [runs[f"{n} flats"][part][column] for n in sizes]
fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
ax.errorbar(sizes, pick(0), [2 * e for e in pick(0, "se")], color=ORANGE, marker="s", ls="--", lw=2, capsize=3)
ax.errorbar(sizes, pick(2), [2 * e for e in pick(2, "se")], color=BLUE, marker="o", lw=2, capsize=3)
ax.axhline(6.0, color=GREY, lw=1, ls=":")
ax.axhline(-6.85, color=GREY, lw=1, ls=":")
ax.text(1, 3.5, "training flats", color=ORANGE)
ax.text(38, -1.7, "new flats", color=BLUE)
ax.text(700, 6.35, "best possible, 6.00", color=GREY, fontsize=10)
ax.text(500, -6.5, "random moves, −6.85", color=GREY, fontsize=10)
ax.set(xscale="log", ylim=(-10, 8), xlabel="number of training flats", ylabel="average total")
ax.set_xticks(sizes, sizes)
ax.minorticks_off()
save(fig, "number")

# ---------------------------------------------------------------- the wallpaper
fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
kinds = (("no wallpaper", "{} flats", BLUE), ("every flat has its own", "{} flats, paper fixed", ORANGE), ("a new one every time", "{} flats, paper new every time", GREY))
for k, (text, name, colour) in enumerate(kinds):
    for j, n in enumerate((100, 300)):
        run = runs[name.format(n)]
        ax.bar(j + 0.27 * (k - 1), run["mean"][2], 0.24, yerr=2 * run["se"][2], color=colour, capsize=3, label=text if j == 0 else None)
ax.axhline(0, color="k", lw=0.8)
ax.legend(frameon=False, loc="upper left", fontsize=10)
ax.set(xticks=(0, 1), xticklabels=("100 training flats", "300 training flats"), ylabel="total in new flats", ylim=(-1.2, 6))
save(fig, "paper")
