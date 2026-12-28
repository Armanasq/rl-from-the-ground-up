"""Figures and the film of chapter 10, from scratch.py.   python figures.py [--no-film]"""
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle

import scratch as s

here, env = Path(__file__).parent, s.Cliff()
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- step sizes
sizes, seeds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], 40
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True, layout="constrained")
for learn, colour, name in ((s.sarsa, ORANGE, "Sarsa"), (s.expected_sarsa, BLUE, "Expected Sarsa")):
    first, last = [], []
    for alpha in sizes:
        t = []
        for seed in range(seeds):
            rng, q = random.Random(seed), s.table()
            t.append([learn(env, q, alpha, 0.1, rng) for _ in range(400)])
        first.append(np.mean(np.array(t)[:, :100]))
        last.append(np.mean(np.array(t)[:, 300:]))
    axes[0].plot(sizes, first, "o-", color=colour, ms=4, label=name)
    axes[1].plot(sizes, last, "o-", color=colour, ms=4)
axes[1].axhline(-20.71, color="black", lw=1, ls="--")
axes[1].text(0.1, -18, "best possible at ε = 0.1", fontsize=9)
axes[0].set(title="episodes 1 to 100", xlabel="step size α", ylabel="average total", ylim=(-150, 0))
axes[1].set(title="episodes 301 to 400", xlabel="step size α")
axes[0].legend(frameon=False, loc="lower right")
save(fig, "sizes")

# ---------------------------------------------------------------- film: the arrows while Sarsa learns
if "--no-film" not in sys.argv:
    rng, tables = random.Random(3), [s.table(), s.table()]
    rngs = [random.Random(3), random.Random(3)]
    stops = [1, 2, 3, 5, 8, 12, 20, 30, 45, 70, 100, 150, 200, 300, 400, 500]
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.4), dpi=110, layout="constrained")
    writer = FFMpegWriter(fps=6, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/sarsa.mp4", dpi=110):
        for k in range(1, stops[-1] + 1):
            for q, r, alpha in zip(tables, rngs, (0.5, 0.1)):
                s.sarsa(env, q, alpha, 0.1, r)
            if k not in stops:
                continue
            for ax, q, alpha in zip(axes, tables, (0.5, 0.1)):
                ax.clear()
                ax.set(xlim=(-0.5, 11.5), ylim=(3.5, -0.5), aspect="equal", title=f"Sarsa with α = {alpha}, after {k} episode{'s' if k > 1 else ''}")
                ax.axis("off")
                for r in range(4):
                    for c in range(12):
                        ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fc="#e6b3ab" if r == 3 and 0 < c < 11 else "#bfe0cc" if (r, c) == env.goal else "white", ec="#555555", lw=.7))
                ax.text(5.5, 3, "cliff", ha="center", va="center")
                ax.text(11, 3, "goal", ha="center", va="center", fontsize=9)
                for x, values in q.items():
                    top = max(values.values())
                    if min(values.values()) < top:
                        dr, dc = s.MOVES[max(values, key=values.get)]
                        ax.annotate("", (x[1] + .33 * dc, x[0] + .33 * dr), (x[1] - .33 * dc, x[0] - .33 * dr), arrowprops={"arrowstyle": "->", "color": GREY, "lw": 1.3})
                way = s.path(env, q)
                if way[-1] == env.goal:
                    ax.plot([c for _, c in way], [r for r, _ in way], color=BLUE, lw=5, alpha=.35, solid_capstyle="round")
            for _ in range(24 if k == stops[-1] else 6):
                writer.grab_frame()
    plt.close(fig)
