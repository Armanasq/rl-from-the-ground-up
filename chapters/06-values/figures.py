"""Figures and the film of chapter 06, from scratch.py.   python figures.py [--no-film]"""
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


# ---------------------------------------------------------------- two routes under every discount
env = s.Flat()
g = np.linspace(0, 1, 101)
fig, ax = plt.subplots(figsize=(6.6, 3.2))
for name, policy, colour, y in (("down from A, to the charger", s.WEST, BLUE, 3.4), ("right from A, to the socket", s.SOCKET, ORANGE, -0.75)):
    v = [s.values(env, policy, x)["A"] for x in g]
    ax.plot(g, v, color=colour, lw=2)
    ax.annotate(name, (1, v[-1]), (1.02, v[-1]), color=colour, va="center")
ax.axvline(0.738, color=GREY, lw=1, ls=":")
ax.text(0.73, 3.6, "0.74", ha="right", color=GREY)
ax.set(xlabel="discount γ", ylabel="value of A", xlim=(0, 1))
save(fig, "patience")

# ---------------------------------------------------------------- averages of simulated returns
fig, ax = plt.subplots(figsize=(6.6, 3.2))
env.reset(seed=66)
exact, n = s.values(env, s.RANDOM, 1)["A"], np.arange(1, 1001)
runs = np.array([[s.returns(s.episode(env, s.RANDOM), 1)[0] for _ in n] for _ in range(5)])
for row in runs:
    ax.plot(n, np.cumsum(row) / n, color=ORANGE, lw=1.1, alpha=0.8)
ax.fill_between(n, exact - 2 * runs.std() / np.sqrt(n), exact + 2 * runs.std() / np.sqrt(n), color=BLUE, alpha=0.15, lw=0, label="exact value ± 2 standard errors")
ax.axhline(exact, color=BLUE, lw=1.5)
ax.set(xscale="log", xlabel="runs", ylabel="average total from A", ylim=(-75, 25), xlim=(1, 1000))
ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
ax.legend(frameon=False, loc="upper right")
save(fig, "averages")

# ---------------------------------------------------------------- film: the values of the random robot, from its own runs
if "--no-film" not in sys.argv:
    env.reset(seed=8)
    truth, seen = s.values(env, s.RANDOM, 1), {room: [] for room in s.ROOMS}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=110)
    writer = FFMpegWriter(fps=8, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    shade = plt.get_cmap("Oranges")

    def draw(ax, title, value):
        ax.clear()
        ax.set(xlim=(0, 4), ylim=(3, 0), aspect="equal", title=title)
        ax.axis("off")
        for row, line in enumerate(s.MAP):
            for col, c in enumerate(line):
                v = value.get(c)
                face = "#b8b8b8" if c == "#" else "white" if v is None else shade(min(1, max(0, -v / 45)))
                ax.add_patch(Rectangle((col, row), 1, 1, fc=face, ec="#333333", lw=0.8))
                ax.text(col + 0.06, row + 0.2, {"s": "socket", "x": "stairs", "c": "charger", "#": ""}.get(c, c), fontsize=10)
                if v is not None:
                    ax.text(col + 0.5, row + 0.62, f"{v:.1f}".replace("-", "−"), ha="center", fontsize=15)

    stops = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000]
    with writer.saving(fig, here / "media/averages.mp4", dpi=110):
        for k in range(1, stops[-1] + 1):
            env.reset()
            rooms, rewards = ["A"], []
            while env.room in s.ROOMS:
                _, reward, *_ = env.step(env.rng.choice(list(s.MOVES)))
                rewards.append(reward)
                rooms.append(env.room)
            for room, total in zip(rooms, s.returns(rewards, 1)):
                seen[room].append(total)
            if k in stops:
                draw(axes[0], f"average after {k} run{'s' if k > 1 else ''}", {r: np.mean(x) for r, x in seen.items() if x})
                draw(axes[1], "exact value", truth)
                for _ in range(16 if k == stops[-1] else 7):
                    writer.grab_frame()
    plt.close(fig)
