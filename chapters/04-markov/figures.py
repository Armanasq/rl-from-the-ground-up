"""Figures and the film of chapter 04, from scratch.py and results.json.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


results = json.loads((here / "results.json").read_text())

# ---------------------------------------------------------------- two rooms and two ends
fig, ax = plt.subplots(figsize=(6.6, 2.5))
at = {"stairs": (0, 0), "E": (2.2, 0), "H": (4.6, 0), "charger": (6.8, 0)}
for name, (x, y) in at.items():
    ax.text(x, y, name, ha="center", va="center", fontsize=13, bbox={"boxstyle": "circle,pad=0.45" if len(name) == 1 else "round,pad=0.45", "fc": "white", "ec": "black"})
arrow = lambda a, b, bend, text, spot: (ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": "black", "connectionstyle": f"arc3,rad={bend}", "shrinkA": 0, "shrinkB": 0}), ax.text(*spot, text, ha="center", va="center"))
arrow((1.85, 0), (0.62, 0), 0, "0.1", (1.25, 0.2))
arrow((4.95, 0), (6.05, 0), 0, "0.8", (5.5, 0.2))
arrow((2.5, 0.16), (4.3, 0.16), -0.25, "0.8", (3.4, 0.58))
arrow((4.3, -0.16), (2.5, -0.16), -0.25, "0.1", (3.4, -0.58))
for x in (2.2, 4.6):
    arrow((x - 0.14, 0.28), (x + 0.14, 0.28), -2.6, "0.1", (x, 0.8))
ax.set(xlim=(-0.7, 7.6), ylim=(-0.8, 1.2))
ax.axis("off")
save(fig, "two-rooms")

# ---------------------------------------------------------------- how long a run takes
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for k, colour in (("west", BLUE), ("north", ORANGE)):
    done = 100 * np.array(results["routes"][k]["done"][:16])
    ax.step(range(16), done, where="post", color=colour, lw=2, label=f"{k} route, {results['routes'][k]['moves']:.2f} moves on average")
ax.set(xlabel="moves", ylabel="% of runs that have ended", ylim=(0, 102), xlim=(0, 15))
ax.legend(frameon=False, loc="lower right")
save(fig, "length")

# ---------------------------------------------------------------- what the room alone does not tell
Q, R, r = s.wet_chain(s.WEST)
v = np.linalg.solve(np.eye(16) - Q, r)
fig, ax = plt.subplots(figsize=(6.8, 3.3))
rooms = "ADFGHE"
at = np.array([s.ROOMS.index(c) for c in rooms])
x = np.arange(len(rooms))
ax.bar(x - 0.2, v[at], 0.38, color=ORANGE, label="wheels dry")
ax.bar(x + 0.2, v[at + 8], 0.38, color=BLUE, label="wheels wet")
ax.axhline(0, color="black", lw=0.8)
ax.set(ylabel="expected total from here", xlabel="room")
ax.set_xticks(x, rooms)
ax.legend(frameon=False, ncols=2, loc="upper left")
ax.set_ylim(-1.5, 12)
ax.annotate(f"{v[12]:.2f}".replace("-", "−"), (5.05, 0), (0, 4), textcoords="offset points", ha="left")
save(fig, "wet")

# ---------------------------------------------------------------- film: both routes, move by move
if "--no-film" not in sys.argv:
    P = {"west route": s.transition_matrix(s.WEST), "north route": s.transition_matrix(s.NORTH)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=110)
    writer = FFMpegWriter(fps=10, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    ends = {"s": "socket", "x": "stairs", "c": "charger"}
    with writer.saving(fig, here / "media/flow.mp4", dpi=110):
        for n in range(17):
            for blend in np.linspace(0, 1, 9)[1 if n else 0:] if n else [1] * 9:
                for ax, (name, M) in zip(axes, P.items()):
                    old, new = s.after(M, 0, max(n - 1, 0)), s.after(M, 0, n)
                    where = (1 - min(1, 2 * blend)) * old + min(1, 2 * blend) * new        # half a second moving, then a rest
                    ax.clear()
                    ax.set(xlim=(0, 4), ylim=(3, 0), aspect="equal", title=name)
                    ax.axis("off")
                    for row, line in enumerate(s.MAP):
                        for col, c in enumerate(line):
                            p = 0 if c == "#" else where[s.PLACES.index(c)]
                            ax.add_patch(Rectangle((col, row), 1, 1, facecolor="#bbbbbb" if c == "#" else (0.11, 0.31, 0.5, 0.85 * p ** 0.7), edgecolor="black"))
                            if c != "#":
                                ax.text(col + 0.07, row + 0.22, ends.get(c, c), fontsize=11)
                                if p >= 0.0005:
                                    ax.text(col + 0.5, row + 0.68, f"{100 * p:.0f} %" if p >= 0.0095 else "<1 %", ha="center", fontsize=13, color="white" if p > 0.45 else "black")
                fig.suptitle(f"after {n} move{'' if n == 1 else 's'}")
                writer.grab_frame()
        for _ in range(15):
            writer.grab_frame()
    plt.close(fig)
