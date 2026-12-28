"""Figures and the film of chapter 07, from scratch.py.   python figures.py [--no-film]"""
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
END = {"s": ("socket", "#cfe3d4"), "x": ("stairs", "#ecc9c5"), "c": ("charger", "#cfe3d4")}
ARROW, STEP = {"up": "↑", "down": "↓", "left": "←", "right": "→"}, {a: (c, r) for a, (r, c) in s.MOVES.items()}
colour = plt.get_cmap("Blues")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def grid(ax, rows, face, title=""):
    ax.clear()
    ax.set(xlim=(0, len(rows[0])), ylim=(len(rows), 0), aspect="equal", title=title)
    ax.axis("off")
    for r, row in enumerate(rows):
        for c, mark in enumerate(row):
            ax.add_patch(Rectangle((c, r), 1, 1, fc="#9a9a9a" if mark == "#" else END[mark][1] if mark in END else face(r, c), ec="#555555", lw=0.6))


# ---------------------------------------------------------------- policy iteration, round by round
env = s.Grid(s.MAP)
fig, axes = plt.subplots(1, 3, figsize=(11, 2.9))
for ax, (policy, v, _), title in zip(axes, s.policy_iteration(env, s.uniform(env), 1), ("the die", "after one improvement", "after two improvements")):
    grid(ax, s.MAP, lambda r, c: "white", title)
    for spot, name in env.at.items():
        r, c = spot
        if name in END:
            ax.text(c + 0.5, r + 0.55, END[name][0], ha="center", fontsize=9)
            continue
        ax.text(c + 0.08, r + 0.24, name, fontsize=9)
        ax.text(c + 0.5, r + 0.55, ARROW[next(iter(policy[name]))] if len(policy[name]) == 1 else "?", ha="center", va="center", fontsize=17, family="DejaVu Sans")
        ax.text(c + 0.5, r + 0.92, f"{v[name]:.1f}".replace("-", "−"), ha="center", fontsize=9.5)
save(fig, "rounds")

# ---------------------------------------------------------------- how fast the error falls
true, _ = s.value_iteration(env, 1)
fig, ax = plt.subplots(figsize=(6.6, 3.2))
for label, order, together, shade in (("two arrays", "ABCDEFGH", True, GREY), ("one array, A to H", "ABCDEFGH", False, ORANGE), ("one array, H to A", "HGFEDCBA", False, BLUE)):
    v, errors = dict.fromkeys(env.rooms, 0.0), []
    for _ in range(18):
        errors.append(max(abs(v[r] - true[r]) for r in v))
        new = dict(v)
        for r in order:
            new[r] = max(s.action_values(env, v if together else new, r, 1).values())
        v = new
    ax.semilogy(range(18), errors, color=shade, lw=2, marker="o", ms=3.5, label=label)
ax.set(xlabel="sweeps", ylabel="largest error of a room", xlim=(0, 17), xticks=range(0, 18, 2))
ax.set_yticks([10, 0.1, 0.001, 0.00001], ["10", "0.1", "0.001", "0.00001"])
ax.legend(frameon=False, loc="lower left")
save(fig, "orders")

# ---------------------------------------------------------------- the larger floor
floor = s.Grid(s.FLOOR)
v, sweeps = s.value_iteration(floor, 1)
shade = lambda x: colour(0.05 + 0.65 * (x + 23) / 33)
fig, ax = plt.subplots(figsize=(8, 5))
grid(ax, s.FLOOR, lambda r, c: shade(v[r, c]))
best = s.improve(floor, s.uniform(floor), v, 1)
for (r, c), choice in best.items():
    dx, dy = STEP[next(iter(choice))]
    ax.annotate("", (c + 0.5 + 0.3 * dx, r + 0.5 + 0.3 * dy), (c + 0.5 - 0.3 * dx, r + 0.5 - 0.3 * dy), arrowprops={"arrowstyle": "->", "lw": 1.1})
for (r, c), name in floor.at.items():
    if name in END:
        ax.text(c + 0.5, r + 0.56, name, ha="center", va="center", fontsize=12, fontweight="bold")
save(fig, "floor")

# ---------------------------------------------------------------- film: the news travels
if "--no-film" not in sys.argv:
    fig, ax = plt.subplots(figsize=(8, 5.4), dpi=110)
    writer = FFMpegWriter(fps=8, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    now = dict.fromkeys(floor.rooms, 0.0)
    with writer.saving(fig, here / "media/news.mp4", dpi=110):
        for k in range(61):
            grid(ax, s.FLOOR, lambda r, c: shade(max(-23, now[r, c])), f"value iteration, {k} sweep{'' if k == 1 else 's'}")
            for (r, c), name in floor.at.items():
                text = name if name in END else f"{now[name]:.0f}".replace("-", "−")
                ax.text(c + 0.5, r + 0.55, text, ha="center", va="center", fontsize=12 if name in END else 9, fontweight="bold" if name in END else None)
            for _ in range(8 if k in (0, 60) else 4 if k < 10 else 2):
                writer.grab_frame()
            now = {room: max(s.action_values(floor, now, room, 1).values()) for room in floor.rooms}
    plt.close(fig)
