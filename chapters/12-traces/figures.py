"""Figures and the film of chapter 12. validate.py has to run before, it writes data/grid.json.   python figures.py [--no-film]"""
import json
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

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


page = json.loads((here / "data/grid.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), sharey=True, layout="constrained")
for ax, kind, settings, colours in ((axes[0], "n", (1, 2, 4, 8, 16, 32), plt.get_cmap("Blues")), (axes[1], "lam", (0, 0.4, 0.8, 0.9, 0.95), plt.get_cmap("Oranges"))):
    for i, x in enumerate(settings):
        row = np.array([np.nan if y is None or y > 0.56 else y for y in page["grid"][f"{kind} {x}"]])
        ax.plot(page["alphas"], row, color=colours(0.45 + 0.1 * i), lw=1.8)
        k = np.nanargmin(row)
        ax.annotate(f"{'n' if kind == 'n' else 'λ'} = {x}", (page["alphas"][k], row[k]), (0, -13), textcoords="offset points", ha="center", fontsize=8.5, color=colours(0.55 + 0.1 * i), bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.8})
    ax.set(xlabel="step size α", ylim=(0.23, 0.56))
axes[0].set(ylabel="typical error, walks 1 to 10", title="n steps")
axes[1].set(title="traces")
save(fig, "sizes")

# ---------------------------------------------------------------- the weights of the mixture
fig, ax = plt.subplots(figsize=(6.6, 2.6))
for i, (lam, colour) in enumerate(((0.5, BLUE), (0.8, ORANGE))):
    ax.bar(np.arange(1, 16) + 0.4 * i - 0.2, (1 - lam) * lam ** np.arange(15), width=0.38, color=colour, label=f"λ = {lam}")
ax.set(xlabel="steps n", ylabel="weight of the n-step target", xticks=range(1, 16))
ax.legend(frameon=False)
save(fig, "mixture")

# ---------------------------------------------------------------- film: how far one success reaches
if "--no-film" not in sys.argv:
    env, settings = s.Floor(), (0, 0.9)
    tables, rngs, total = [s.table(env) for _ in settings], [random.Random(1) for _ in settings], [0, 0]
    stops = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=110, layout="constrained")
    writer = FFMpegWriter(fps=6, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/reach.mp4", dpi=110):
        for k in range(1, stops[-1] + 1):
            for i, lam in enumerate(settings):
                total[i] += s.sarsa_lambda(env, tables[i], 0.3, lam, 0.05, rngs[i], 0.95)
            if k not in stops:
                continue
            for ax, lam, q, moves in zip(axes, settings, tables, total):
                ax.clear()
                ax.set(xlim=(-0.5, 15.5), ylim=(9.5, -1.1), aspect="equal", title=f"{'without traces' if lam == 0 else f'λ = {lam}'}, {k} run{'s' if k > 1 else ''}, {moves:,} moves".replace(",", " "))
                ax.axis("off")
                for r in range(10):
                    for c in range(16):
                        mark = env.at.get((r, c), "#")
                        top = max(q[r, c].values()) if mark == "." else 0
                        ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fc="#8a8a8a" if mark == "#" else "#8fcfa6" if mark == "c" else plt.get_cmap("Blues")(min(0.75, 0.75 * top ** 0.5)) if top > 0 else "white", ec="#cccccc", lw=.5))
                        if top > 0:
                            dr, dc = s.MOVES[max(q[r, c], key=q[r, c].get)]
                            ax.annotate("", (c + .36 * dc, r + .36 * dr), (c - .36 * dc, r - .36 * dr), arrowprops={"arrowstyle": "->", "color": "black", "lw": 1})
                ax.text(15, -0.8, "start", ha="center", va="center", fontsize=8)
                ax.text(2, 8, "goal", ha="center", va="center", fontsize=8)
            for _ in range(24 if k == stops[-1] else 8):
                writer.grab_frame()
    plt.close(fig)
