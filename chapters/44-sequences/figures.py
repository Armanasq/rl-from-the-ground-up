"""Figures and the film of chapter 44. validate.py has to run before, it writes results.json.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

here = Path(__file__).parent
plt.rcParams.update({"savefig.dpi": 160, "font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
results, page = json.loads((here / "results.json").read_text()), json.loads((here / "data/sequences.json").read_text())
BEST = 17


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- how many runs does it take
fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
sizes = [int(k.split()[1]) for k in results["lost"] if k.startswith("one")]
for street, style, name in (("two", "--", "two streets in a row"), ("one", "-", "one street")):
    for way, colour, text in ((0, ORANGE, "best run of the log"), (1, BLUE, "planning on the log")):
        mean, error = np.array([results["lost"][f"{street} {n}"][way] for n in sizes]).T
        ax.fill_between(sizes, mean - error, mean + error, color=colour, alpha=0.2, lw=0)
        ax.plot(sizes, mean, "o", ls=style, color=colour, ms=4, lw=1.7, label=f"{text}, {name}")
ax.set(xscale="log", xticks=sizes, xticklabels=sizes, ylim=(-0.3, 11.5), xlabel="random runs in the log", ylabel="points below the best way")
ax.minorticks_off()
ax.legend(frameon=False, fontsize=9)
save(fig, "runs")

# ---------------------------------------------------------------- the table with infinitely many random runs
fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
sure, gamble = (np.array(results["exact"][k]) for k in ("street", "gamble"))
ax.plot(range(2, 31), sure[2:31], color=BLUE, lw=2)
ax.plot(range(2, 31), gamble[2:31], color=ORANGE, lw=2)
ax.axhline(BEST, color="black", lw=0.9, ls="--")
ax.axhline(9, color=GREY, lw=0.9, ls=":")
ax.text(30, 17.2, "the best way, on both streets", ha="right", va="bottom", fontsize=9.5)
ax.text(2, 9.15, "random moves", ha="left", va="bottom", fontsize=9.5, color=GREY)
ax.text(13.6, 14.3, "without luck", ha="right", color=BLUE)
ax.text(17, 11.0, "with luck", color=ORANGE)
ax.set(xlabel="points asked for", ylabel="points received on average", ylim=(0, 19), xticks=range(2, 31, 4))
save(fig, "wishes")

# ---------------------------------------------------------------- where the last state looks
looks = np.array(results["looks at"])                             # block, head, place
looks = looks.reshape(-1, looks.shape[-1])[:, :23]
fig, ax = plt.subplots(figsize=(8, 2.3), layout="constrained")
image = ax.imshow(looks, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set(yticks=range(4), yticklabels=[f"block {b}, head {h}" for b in (1, 2) for h in (1, 2)], xticks=range(23), xticklabels=[("w", "s", "a")[i % 3] for i in range(23)],
       xlabel="wish (w), state (s) and action (a) of the steps 0 to 7")
for edge in range(3, 23, 3):
    ax.axvline(edge - 0.5, color="white", lw=2.5)
ax.annotate("the sign", (1, -0.5), (1, -1.25), ha="center", fontsize=10, arrowprops=dict(arrowstyle="-", color="black", lw=0.8), annotation_clip=False)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
fig.colorbar(image, ax=ax, label="share", pad=0.01)
save(fig, "looks")

# ---------------------------------------------------------------- asked and received
fig, ax = plt.subplots(figsize=(6.8, 3.9), layout="constrained")
ax.plot((2, 18.5), (2, 18.5), color="black", lw=0.9, ls="--")
for name, colour, style, text in (("good", BLUE, "-", "good and bad drivers"), ("random", GREY, "-", "random drivers"), ("halves", BLUE, ":", "nobody is good all the way"), ("gambles", ORANGE, "-", "gambles, random drivers")):
    curve = page["curves"][f"{name}, 8"]
    x = sorted(map(int, curve))
    mean, error = np.array([curve[str(w)] for w in x]).T
    ax.fill_between(x, mean - error, mean + error, color=colour, alpha=0.2, lw=0)
    ax.plot(x, mean, color=colour, ls=style, lw=2, label=text)
    ax.plot([page["tops"][name]] * 2, (2, 2.9), color=colour, ls=style, lw=2.5)
ax.axhline(BEST, color="black", lw=0.6)
ax.text(32, 17.15, "planning, on all four logs", ha="right", va="bottom", fontsize=9.5)
ax.set(xlabel="points asked for", ylabel="points received on average", ylim=(2, 19), xticks=range(2, 33, 4))
ax.legend(frameon=False, fontsize=9, loc=(0.56, 0.12))
save(fig, "asked")

# ---------------------------------------------------------------- film: the wish grows
if "--no-film" not in sys.argv:
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.4))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.02, hspace=0.22)
    wishes, parts = list(range(2, 33, 2)), []
    for ax, name, street in zip(axes, ("good", "gambles"), (page["street"], page["gamble"])):
        ax.set(xlim=(-1.4, 7.6), ylim=(2.55, -0.55))
        ax.axis("off")
        lines = {(c, l, m): ax.plot((c - 1, c), (l, min(2, max(0, l + m - 1))), color=BLUE if name == "good" else ORANGE, alpha=0.55, solid_capstyle="round", lw=0)[0] for c in range(8) for l in range(3) for m in range(3)}
        for l, row in enumerate(street):
            for c, tile in enumerate(row):
                ax.add_patch(plt.Rectangle((c - 0.42, l - 0.42), 0.84, 0.84, fill=False, ec=GREY, lw=0.8))
                ax.text(c + 0.33, l - 0.18, tile, ha="right", fontsize=11)
        ax.text(-1, 1.42, "start", ha="center", fontsize=9)
        flows = np.array([page["flows"][f"{name} {w}"] for w in wishes])
        got = np.array([page["curves"][f"{name}, 8"][str(w)][0] for w in wishes])
        parts.append((lines, flows, got, ax.set_title("", fontsize=12)))
    writer = FFMpegWriter(fps=20, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart"])
    (here / "media").mkdir(exist_ok=True)
    with writer.saving(fig, str(here / "media/wish.mp4"), dpi=140):
        for frame in range(15 * 20):
            wish = 2 + 30 * min(1, frame / 270)
            for (lines, flows, got, title), name in zip(parts, ("Without luck", "With luck")):
                i = min(int((wish - 2) / 2), len(wishes) - 2)
                share = (wish - wishes[i]) / 2
                flow = (1 - share) * flows[i] + share * flows[i + 1]
                for (c, l, m), line in lines.items():
                    line.set_linewidth(16 * flow[c, l, m] if flow[c, l, m] > 0.005 else 0)
                near = i + round(share)
                title.set_text(f"{name}: asked for {wishes[near]}, received {got[near]:.1f}")
            writer.grab_frame()
