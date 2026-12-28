"""Figures of chapter 09, from scratch.py.   python figures.py"""
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- learning curves, 400 learners each
def curves(learn, alpha):
    total = np.zeros(101)
    for seed in range(400):
        rng, v = random.Random(seed), dict.fromkeys(s.ROOMS, 0.5)
        total[0] += s.rms(v)
        for k in range(1, 101):
            learn(v, s.walk(rng), alpha)
            total[k] += s.rms(v)
    return total / 400


fig, ax = plt.subplots(figsize=(6.6, 3.4))
for learn, colour, sizes in ((s.td, BLUE, ((0.05, "-"), (0.1, "--"), (0.2, ":"))), (s.monte_carlo, ORANGE, ((0.02, "-"), (0.05, "--"), (0.1, ":")))):
    for alpha, style in sizes:
        ax.plot(curves(learn, alpha), color=colour, ls=style, label=f"{'TD' if learn is s.td else 'Monte Carlo'}, α = {alpha}")
ax.set(xlabel="walks", ylabel="typical error", ylim=(0, 0.26), xlim=(0, 100))
ax.legend(frameon=False, ncols=2, fontsize=9)
save(fig, "curves")

# ---------------------------------------------------------------- everything there is in the same runs
sizes, errors = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100], {"td": [], "mc": []}
for n in sizes:
    a, b = [], []
    for seed in range(200):
        rng = random.Random(1000 * n + seed)
        runs = [s.walk(rng) for _ in range(n)]
        found = {}
        for run in runs:
            for step in run:
                found.setdefault(step[0], []).append(run[-1][1])
        model = s.model_values(runs)
        a.append(np.sqrt(np.mean([(model[x] - s.TRUE[x]) ** 2 for x in model])))
        b.append(np.sqrt(np.mean([(np.mean(y) - s.TRUE[x]) ** 2 for x, y in found.items()])))
    errors["td"].append(np.mean(a))
    errors["mc"].append(np.mean(b))
fig, ax = plt.subplots(figsize=(6.6, 3))
ax.plot(sizes, errors["td"], "o-", color=BLUE, label="TD, repeated until nothing changes", ms=4)
ax.plot(sizes, errors["mc"], "o-", color=ORANGE, label="Monte Carlo, repeated until nothing changes", ms=4)
ax.set(xscale="log", xlabel="recorded walks", ylabel="typical error", ylim=(0, None))
ax.set_xticks([1, 10, 100], ["1", "10", "100"])
ax.legend(frameon=False)
save(fig, "batch")
print({k: [round(float(x), 3) for x in v] for k, v in errors.items()})
