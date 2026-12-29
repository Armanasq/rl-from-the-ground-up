"""Figures and the film of chapter 39. validate.py has to run before, it writes results.json.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FFMpegWriter

import scratch as s

torch.set_num_threads(1)
here = Path(__file__).parent
plt.rcParams.update({"savefig.dpi": 200, "font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- how mistakes add up
fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
T = np.arange(1, 201)
for back, colour, style, text in ((0, ORANGE, "-", "never finds back"), (0.1, GREY, "-", "finds back with chance 0.1 per step"), (0.99, BLUE, "-", "finds back at once")):
    ax.plot(T, [s.lost_steps(int(t), 0.01, back) for t in T], color=colour, ls=style, lw=2, label=text)
ax.plot(T, 0.01 * T ** 2, color=ORANGE, ls=":", lw=1.6, label="the bound $T^2ε$")
ax.set(xlabel="number of steps $T$", ylabel="expected steps lost", ylim=(0, 125), xlim=(0, 200))
ax.legend(frameon=False, fontsize=9)
save(fig, "growth")

# ---------------------------------------------------------------- falls against answers
table = json.loads((here / "results.json").read_text())["table"]
sizes = sorted({int(k.split()[1]) for k in table})
fig, ax = plt.subplots(figsize=(6.4, 3.3), layout="constrained")
for k, (way, colour, marker, text) in enumerate((("plain", ORANGE, "o", "demonstrations"), ("shaken", GREY, "s", "demonstrations with a shaken wheel"), ("dagger", BLUE, "^", "DAgger"))):
    falls = np.array([[row[0] for row in table[f"{way} {n}"]] for n in sizes])
    x = np.arange(len(sizes)) + 0.16 * (k - 1)
    ax.plot(x, falls.mean(1), color=colour, lw=1.6, label=text)
    ax.plot(np.repeat(x, falls.shape[1]), falls.ravel(), marker, color=colour, ms=5, alpha=0.45, mew=0)
worst = max(row[0] for row in table["dagger 300"])
ax.annotate(f"one copy at {worst:.1f}", (0.16, 6.9), (0.32, 6.2), fontsize=9, arrowprops={"arrowstyle": "->", "color": GREY})
ax.set(ylim=(-0.3, 7), xticks=range(len(sizes)), xticklabels=sizes, xlabel="answers of the expert", ylabel="falls per 1000 steps")
ax.legend(frameon=False, fontsize=9)
save(fig, "falls")

# ---------------------------------------------------------------- where the expert was and where its copy goes
rng = np.random.default_rng(1000)
seen, wheel, _ = s.record(s.driver, 10, 300, rng)
plain = s.imitate(seen, wheel, 0)
own = s.record(plain, 10, 300, np.random.default_rng(9))[0]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharex=True, sharey=True, layout="constrained")
for ax, points, colour, title in zip(axes, (seen, own), (BLUE, ORANGE), ("steps of the expert", "steps of its copy")):
    ax.plot(100 * points[:, 0], np.degrees(points[:, 1]), ".", ms=2.5, color=colour, rasterized=True)
    for edge in (-25, 25):
        ax.axvline(edge, color="black", lw=1)
    ax.set(title=title, xlabel="distance from the middle (cm)", xlim=(-28, 28))
axes[0].set_ylabel("angle to the path (degrees)")
save(fig, "visits")
print("largest distance from the middle, expert and copy:", np.abs(seen[:, 0]).max().round(3), np.abs(own[:, 0]).max().round(3))

# ---------------------------------------------------------------- film: the same path, two copies
if "--no-film" not in sys.argv:
    better = [copy for copy, _ in s.dagger(10, np.random.default_rng(5), 1)][-1]
    STEPS, tracks = 420, []
    for copy in (plain, better):
        path, track = s.Path(40, np.random.default_rng(9)), []
        for _ in range(STEPS):
            track.append((path.along.copy(), path.offset.copy(), path.falls.copy()))
            path.drive(copy(path.see()))
        tracks.append(np.array(track))
    pick = int(np.argmax(tracks[0][-1, 2] - 100 * tracks[1][-1, 2]))        # a path on which the first copy falls most often
    ds = 0.01
    bend = np.repeat(path.curves[pick], 10)
    angle = np.concatenate([[0], np.cumsum(bend * ds)])
    middle = np.concatenate([[[0, 0]], np.cumsum(ds * np.stack([np.cos(angle[:-1]), np.sin(angle[:-1])], 1), axis=0)])
    side = np.stack([-np.sin(angle), np.cos(angle)], 1)
    place = lambda along, offset: middle[(along / ds).astype(int)] + offset[..., None] * side[(along / ds).astype(int)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=20, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart"])
    print("film: falls", tracks[0][-1, 2, pick], tracks[1][-1, 2, pick])
    with writer.saving(fig, here / "media/drive.mp4", dpi=100):
        for t in range(STEPS):
            for ax, track, name in zip(axes, tracks, ("copy of 3000 demonstrated steps", "copy after DAgger with 3000 answers")):
                ax.clear()
                along, offset, falls = track[:t + 1, 0, pick], track[:t + 1, 1, pick], track[:t + 1, 2, pick]
                now = place(along[-1:], offset[-1:])[0]
                a, b = max(0, int((along[-1] - 3) / ds)), int((along[-1] + 4) / ds)
                left, right = middle[a:b] + s.HALF * side[a:b], middle[a:b] - s.HALF * side[a:b]
                ax.fill(*np.concatenate([left, right[::-1]]).T, color="#e9e2d3")
                ax.plot(*middle[a:b].T, color="white", lw=1)
                trail = place(along[-40:], offset[-40:])
                ax.plot(*trail.T, color=ORANGE, lw=1.4)
                for k in np.flatnonzero(np.diff(falls)):
                    if along[k] > along[-1] - 2.5:
                        ax.plot(*place(along[k:k + 1], np.sign(offset[k:k + 1]) * s.HALF)[0], "x", color="#a02020", ms=13, mew=3)
                ax.plot(*now, "o", ms=13, color=BLUE)
                ax.set(xlim=(now[0] - 1.9, now[0] + 1.9), ylim=(now[1] - 1.7, now[1] + 1.7), xticks=[], yticks=[], title=f"{name}\nstep {t}, falls: {int(falls[-1])}", facecolor="#cfe0ea", aspect="equal")
            writer.grab_frame()
    plt.close(fig)
