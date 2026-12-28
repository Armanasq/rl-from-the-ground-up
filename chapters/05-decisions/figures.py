"""Figures of chapter 05, from scratch.py and results.json.   python figures.py [--no-film]"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the loop, with what is inside the environment
fig, ax = plt.subplots(figsize=(7.4, 3))
box = lambda x, y, text, w, h, fc: ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec="black")) and ax.text(x, y, text, ha="center", va="center", linespacing=1.5)
box(1.3, 1.5, "agent\n\nchooses an action\nfor each state", 2.4, 2.2, "white")
box(6.3, 1.5, "environment\n\nwheels, floor, walls,\nbattery, and the rule\nthat computes the reward", 3.0, 2.2, "white")
for y, text, a, b in ((2.2, "action $A_t$", 2.5, 4.8), (1.4, "state $S_{t+1}$, reward $R_{t+1}$", 4.8, 2.5), (0.7, "terminated? truncated?", 4.8, 2.5)):
    ax.annotate("", (b, y), (a, y), arrowprops={"arrowstyle": "-|>", "color": "black", "shrinkA": 0, "shrinkB": 0})
    ax.text(3.65, y + 0.12, text, ha="center", fontsize=9)
ax.set(xlim=(0, 7.9), ylim=(0.2, 2.8))
ax.axis("off")
save(fig, "loop")

# ---------------------------------------------------------------- the same last move, two readings
clock = json.loads((here / "results.json").read_text())["clock"]
fig, ax = plt.subplots(figsize=(7, 2.9))
mark = {"u": "↑", "d": "↓", "l": "←", "r": "→"}
for i, room in enumerate("ABCDEFGH"):
    for entry in clock[:9]:
        now, final = entry["best"][i], clock[-1]["best"][i]
        ax.text(entry["left"], -i, mark[now], ha="center", va="center", fontsize=16, family="DejaVu Sans", color=BLUE if now == final else ORANGE)
ax.set(xlim=(0.4, 9.6), ylim=(-7.6, 0.6), xlabel="moves left", xticks=range(1, 10))
ax.set_yticks([-i for i in range(8)], list("ABCDEFGH"))
ax.set_ylabel("room", rotation=0, labelpad=26)
for side in ax.spines.values():
    side.set_visible(False)
ax.tick_params(length=0)
save(fig, "clock")
