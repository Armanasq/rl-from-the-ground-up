"""Figures and the film of chapter 23. validate.py has to run before, it writes data/figures.npz.   python figures.py [film]"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY, LIGHT = "#1c4f80", "#b0601a", "#636363", "#a0a0a0"
data = np.load(here / "data/figures.npz")


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def curve(ax, curves, color, label, style="-"):
    n = curves.shape[1]
    x = (np.arange(n) + 1) * 100 / n
    mean, error = curves.mean(axis=0), curves.std(axis=0, ddof=1) / len(curves) ** 0.5
    ax.plot(x, mean, color=color, lw=2, ls=style, label=label)
    ax.fill_between(x, mean - error, mean + error, color=color, alpha=0.2, lw=0)


def crews():
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.9), layout="constrained", sharey=True)
    for (robots, repeat), color, style, label in (((1, 1), LIGHT, "-", "1 robot"), ((4, 1), GREY, "-", "4 robots"), ((16, 1), BLUE, "-", "16 robots"), ((64, 1), ORANGE, "-", "64 robots")):
        curve(a, data[f"crew {robots} {repeat}"], color, label, style)
    curve(b, data["mistake None"], BLUE, "16 robots, 5 moves each")
    curve(b, data["alone"], ORANGE, "1 robot, 80 moves in a row", "--")
    a.set(xlabel="moves of all robots, in thousands", ylabel="moves until the pole falls", ylim=(0, 500), xlim=(0, 101), title="an update after 5 moves of all")
    b.set(xlabel="moves of all robots, in thousands", xlim=(0, 101), title="an update after 80 moves")
    for ax, columns in ((a, 2), (b, 1)):
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=columns, fontsize=10)
        ax.title.set_fontsize(11)
    save(fig, "crews")


def film():
    """Sixteen carts at three moments of the training of one learner."""
    from matplotlib.animation import FFMpegWriter
    from matplotlib.collections import LineCollection
    import torch

    import scratch as s
    import gymnasium as gym

    torch.set_num_threads(1)
    stages = []
    for moves, skip, note in ((0, 0, "before the training"), (15_000, 0, "after 15 000 moves"), (100_000, 380, "after 100 000 moves")):
        actor = s.a2c(gym.make_vec("CartPole-v1", num_envs=16), moves, seed=1, lr=0.01)[0]
        crew, act = s.Crew(gym.make_vec("CartPole-v1", num_envs=16), 5), s.draw(actor, np.random.default_rng(5))
        s.rollout(crew, act, skip) if skip else None
        states, _, _, ended, stopped, _ = s.rollout(crew, act, 250)
        print(note, "falls", ended.sum(), "stops", stopped.sum())
        stages.append((note, states, ended, stopped))
    fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
    ax.set(xlim=(0, 4 * 5.2), ylim=(0, 4 * 3.1), xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    at = np.array([[2.6 + 5.2 * (k % 4), 0.7 + 3.1 * (3 - k // 4)] for k in range(16)])
    tiles = [ax.add_patch(plt.Rectangle((x - 2.5, y - 0.6), 5, 2.9, color="white", ec=LIGHT, lw=0.6)) for x, y in at]
    ax.add_collection(LineCollection([[(x - 2.4, y), (x + 2.4, y)] for x, y in at], colors=LIGHT, lw=0.8))
    carts = [ax.add_patch(plt.Rectangle((0, 0), 0.8, 0.35, color=BLUE)) for _ in at]
    poles = ax.add_collection(LineCollection([[(0, 0), (0, 1)]] * 16, colors=ORANGE, lw=3))
    title = ax.set_title("")
    writer = FFMpegWriter(fps=25, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "30", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
    with writer.saving(fig, here / "media/carts.mp4", dpi=100):
        for note, states, ended, stopped in stages:
            fell, clock = np.full(16, -99), np.full(16, -99)
            for t in range(250):
                fell[ended[t]], clock[stopped[t] & ~ended[t]] = t, t
                if t % 2:
                    continue
                title.set_text(note)
                segments = []
                for k, (x, y) in enumerate(at):
                    cart, _, angle, _ = states[t + 1, k]
                    carts[k].set_xy((x + cart - 0.4, y))
                    segments.append([(x + cart, y + 0.35), (x + cart + 1.5 * np.sin(angle), y + 0.35 + 1.5 * np.cos(angle))])
                    tiles[k].set_facecolor("#ecd3bd" if t - fell[k] < 8 else "#c9d8e8" if t - clock[k] < 8 else "white")
                poles.set_segments(segments)
                writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    if "film" in sys.argv:
        film()
    crews()
