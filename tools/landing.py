"""The picture of the landing page: one Q-learner of chapter 11 after 10, 100 and 2000 runs.   uv run python tools/landing.py"""
import runpy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "chapters/11-q-learning"))
s = runpy.run_path(str(root / "chapters/11-q-learning/scratch.py"))
flat, ROOMS, ACTIONS = s["Flat"](), s["ROOMS"], s["ACTIONS"]
exact = s["best_table"](flat)
step = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
runs = (10, 100, 2000)
tables = [s["q_learning"](s["Flat"](), k, 0.1, 0.1, seed=4)[0] for k in runs]       # the same seed replays the same runs
right = [int(sum(np.isclose(e[t.argmax()], e.max()) for t, e in zip(table, exact))) for table in tables]

if __name__ == "__main__":
    plt.rcParams.update({"font.family": "serif", "font.size": 12, "svg.hashsalt": "rl"})
    themes = {"light": dict(ink="#161616", mute="#636363", line="#b3b3ae", wall="#d9d9d6", good="#1c4f80", bad="#b0601a", stairs="#f1d9d3", socket="#e3efe6", charger="#c5e0cf"),
              "dark": dict(ink="#e4e2dd", mute="#9d9a94", line="#4a4a4a", wall="#333333", good="#8eb7e0", bad="#d79458", stairs="#4a2a26", socket="#24372b", charger="#2f5740")}
    for name, c in themes.items():
        fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), layout="constrained")
        for ax, table, k, n in zip(axes, tables, runs, right):
            ax.set(xlim=(-.02, 4.02), ylim=(3.02, -.02), aspect="equal")
            ax.axis("off")
            ax.set_title(f"after {k} runs\n{n} of 8 right", color=c["ink"], fontsize=14, linespacing=1.15)
            for row, text in enumerate(s["flat"]["MAP"]):
                for col, cell in enumerate(text):
                    ax.add_patch(Rectangle((col, row), 1, 1, fc={"#": c["wall"], "x": c["stairs"], "s": c["socket"], "c": c["charger"]}.get(cell, "none"), ec=c["line"], lw=.9))
                    if cell not in ROOMS:
                        ax.text(col + .5, row + .53, {"s": "+3", "x": "−10", "c": "+10", "#": ""}[cell], ha="center", va="center", color=c["ink"], fontsize=14)
                        continue
                    i = ROOMS.index(cell)
                    dx, dy = step[ACTIONS[table[i].argmax()]]
                    good = np.isclose(exact[i][table[i].argmax()], exact[i].max())
                    ax.annotate("", (col + .5 + .27 * dx, row + .5 + .27 * dy), (col + .5 - .27 * dx, row + .5 - .27 * dy),
                                arrowprops=dict(arrowstyle="-|>", color=c["good" if good else "bad"], lw=2, mutation_scale=15, ls="-" if good else (0, (2, 1.2))))
        fig.savefig(root / f"figures/landing-{name}.svg", transparent=True, metadata={"Date": None})
        plt.close(fig)
    print(right)
