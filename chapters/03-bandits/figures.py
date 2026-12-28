"""Figures and the film of chapter 03, from scratch.py and results.json.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREEN, PURPLE, GREY = "#1c4f80", "#b0601a", "#2f7d52", "#7a4b9a", "#636363"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


results = json.loads((here / "results.json").read_text())

# ---------------------------------------------------------------- the five methods
fig, ax = plt.subplots(figsize=(7, 3.9))
c = results["regret"]
for key, name, colour, height in (("greedy", "greedy", GREY, 0), ("ucb 1.41", "UCB, c = 1.41", ORANGE, 5), ("epsilon 0.1", "ε-greedy, ε = 0.1", GREEN, -5),
                                  ("thompson", "Thompson sampling", PURPLE, 5), ("ucb 0.5", "UCB, c = 0.5", BLUE, -6)):
    ax.plot(c["visit"], c[key], color=colour, lw=2)
    ax.annotate(name, (2000, c[key][-1]), (6, height), textcoords="offset points", va="center", color=colour)
ax.set(xlabel="visits", ylabel="mean regret", xlim=(0, 2000), ylim=(0, 150), xticks=(0, 500, 1000, 1500, 2000))
save(fig, "regret")

# ---------------------------------------------------------------- the average of greedy hides two kinds of players
fig, axes = plt.subplots(2, 1, figsize=(7, 3.8), sharex=True, sharey=True)
for ax, key, name, colour in zip(axes, ("greedy", "thompson"), ("greedy", "Thompson sampling"), (GREY, PURPLE)):
    share = 100 * np.array(results["spread"][key]) / results["players"]
    left = 25 * np.arange(len(share))
    ax.bar(left, share, width=25, align="edge", color=colour)
    ax.axvline(results["end"][key]["mean"], color="black", lw=1.3, ls="--")
    ax.set(ylabel="% of players", title=name, ylim=(0, 100))
axes[0].text(results["end"]["greedy"]["mean"] + 12, 70, "mean")
for x, text in ((500, "ended on the socket\nwith 55 %"), (900, "35 %"), (1190, "20 %")):
    axes[0].text(x, 24, text, ha="center")
axes[1].set_xlabel("regret after 2000 visits")
fig.tight_layout()
save(fig, "spread")

# ---------------------------------------------------------------- sockets that change
fig, ax = plt.subplots(figsize=(7, 3.3))
for key, name, colour in (("average", "plain average", ORANGE), ("step 0.1", "constant step 0.1", BLUE)):
    share = 100 * np.array(results["change"]["best"][key])
    ax.plot(20 * np.arange(len(share)) + 10, share, color=colour, lw=2, label=name)
ax.axvline(1000, color=GREY, lw=1, ls="--")
ax.set(xlabel="visits", ylabel="% on the best socket", ylim=(0, 100), xlim=(0, 2000))
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.52, 0.72))
save(fig, "change")

# ---------------------------------------------------------------- film: what Thompson sampling believes
if "--no-film" not in sys.argv:
    rng = np.random.default_rng(4)
    chosen, rewards = s.play(s.SOCKETS, s.thompson, 400, rng)
    x = np.linspace(0, 1, 401)
    counts = list(range(0, 40)) + list(range(40, 120, 2)) + list(range(120, 401, 5)) + [400] * 20
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    writer = FFMpegWriter(fps=8, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/beliefs.mp4", dpi=120):
        for t in counts:
            ax.clear()
            for a, colour in enumerate((BLUE, ORANGE, GREEN, PURPLE)):
                n = int((chosen[:t] == a).sum())
                k = int(rewards[:t][chosen[:t] == a].sum())
                density = x ** k * (1 - x) ** (n - k)
                density = density / (density.sum() * (x[1] - x[0]))
                ax.fill_between(x, density, color=colour, alpha=0.3)
                ax.plot(x, density, color=colour, lw=2, label=f"socket {a + 1}, {n} visits")
                ax.axvline(s.SOCKETS[a], color=colour, lw=1, ls="--")
            ax.set(xlim=(0, 1), ylim=(0, 22), xlabel="chance that the socket charges", ylabel="density", title=f"after {t} visits")
            ax.legend(frameon=False, loc="upper left")
            fig.tight_layout()
            writer.grab_frame()
    plt.close(fig)
