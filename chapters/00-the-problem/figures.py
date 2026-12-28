"""Figures of chapter 00, from results.json.   python figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY, GREEN = "#1c4f80", "#b0601a", "#b3b3ae", "#3a7d55"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


fig, ax = plt.subplots(figsize=(6, 4.4))
for name, (r, c) in s.PLACE.items():
    end = {"s": ("weak socket\n+3", GREEN), "x": ("stairs\n−10", "#a23c3c"), "c": ("charger\n+10", GREEN)}.get(name)
    colour = "#4a4a4a" if name == "#" else end[1] if end else "white"
    ax.add_patch(plt.Rectangle((c, -r - 1), 1, 1, facecolor=colour, alpha=0.3 if end else 1, edgecolor="#161616"))
    if end:
        ax.text(c + 0.54, -r - 0.5, end[0], ha="center", va="center")
    elif name != "#":
        ax.text(c + 0.09, -r - 0.09, name, ha="left", va="top", fontsize=13)
for route, colour, shift, label in ((["right"] * 3, ORANGE, 0.06, "1"), (["down", "down", "right", "right", "right"], BLUE, -0.06, "6"),
                                    (["right", "right", "down", "right"], "#a23c3c", -0.06, "−13")):
    rooms = [h[0] for h in s.follow(*route)[0]] + [s.follow(*route)[1]]
    xy = [(s.PLACE[n][1] + 0.5 + shift, -s.PLACE[n][0] - 0.5 + shift * 2) for n in rooms]
    ax.plot(*zip(*xy[:-1]), color=colour, lw=2.5)
    ax.annotate("", (3.06, xy[-1][1]), xy[-2], arrowprops={"arrowstyle": "-|>", "color": colour, "lw": 2.5})
    ax.text(2.95, xy[-1][1] + (0.09 if shift > 0 else -0.24), f"total {label}", color=colour, ha="right")
ax.plot(0.5, -0.5, "o", color="#2f7ab8", ms=17)
ax.set(xlim=(-0.02, 4.02), ylim=(-3.02, 0.02), aspect="equal")
ax.axis("off")
save(fig, "map")

results = json.loads((here / "results.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), width_ratios=[5, 3])
kinds = (("charger", BLUE), ("socket", ORANGE), ("none", GREY))
shares = results["explore"]
for i, row in enumerate(shares.values()):
    low = 0
    for kind, colour in kinds:
        axes[0].bar(i, 100 * row[kind], bottom=low, color=colour, width=0.72)
        if row[kind] > 0.04:
            axes[0].text(i, low + 50 * row[kind], f"{100 * row[kind]:.0f}", ha="center", va="center", color="black" if kind == "none" else "white")
        low += 100 * row[kind]
axes[0].set(xticks=range(5), xticklabels=[f"{100 * float(x):.0f} %" for x in shares], xlabel="share of random moves", ylabel="% of learners",
            title=f"after 200 episodes, {results['runs']} learners each")
axes[0].text(4.45, 83, "weak socket", color=ORANGE), axes[0].text(4.45, 15, "charger", color=BLUE), axes[0].text(4.45, 98, "no end", color="#636363")
for x, colour, label in (("0.0", GREY, "0 %"), ("0.1", BLUE, "10 %"), ("0.5", ORANGE, "50 %")):
    y = [100 * shares[x]["charger"]] + [100 * r[x]["charger"] for r in results["episodes"].values()]
    axes[1].plot([200, 1000, 5000], y, "o-", color=colour)
    axes[1].text(5900, y[-1], label, va="center", color="#636363" if colour == GREY else colour)
axes[1].set(xscale="log", xticks=[200, 1000, 5000], xticklabels=["200", "1000", "5000"], ylim=(0, 100), xlabel="episodes", ylabel="% reaching the charger",
            title="with more episodes")
axes[1].minorticks_off()
fig.tight_layout(w_pad=4.5)
save(fig, "explore")
