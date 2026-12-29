"""Figures and the film of chapter 41. validate.py has to run before, it writes results.json.   python figures.py [--no-film]"""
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
plt.rcParams.update({"savefig.dpi": 160, "font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
results = json.loads((here / "results.json").read_text())
LOGS = ("random", "medium", "expert", "mixed")
wrapped = lambda angle: np.degrees((angle + np.pi) % (2 * np.pi) - np.pi)


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the flat: points lost against the length of the log
fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
runs = sorted({int(k.split()[1]) for k in results["flat"] if k.startswith("random")})
for name, colour, style, text in (("random", GREY, "-", "random driver"), ("expert", BLUE, "-", "expert"), ("careless", ORANGE, "-", "careless expert"),
                                  ("careless {} 5 records", ORANGE, "--", "careless expert, at least 5 records")):
    mean, error = np.array([results["flat"][name.format(n) if "{" in name else f"{name} {n}"] for n in runs]).T
    ax.fill_between(runs, mean - error, mean + error, color=colour, alpha=0.18, lw=0)
    ax.plot(runs, mean, "o", ls=style, color=colour, ms=4, lw=1.7, label=text)
ax.set(xscale="log", xticks=runs, xticklabels=runs, ylim=(-0.1, 4), xlabel="runs in the log", ylabel="points lost per run")
ax.minorticks_off()
ax.legend(frameon=False, fontsize=9)
save(fig, "flat")

# ---------------------------------------------------------------- where the four logs have been
fig, axes = plt.subplots(1, 4, figsize=(9, 2.7), sharex=True, sharey=True, layout="constrained")
for ax, name in zip(axes, LOGS):
    data = s.make_data(name, 20_000, 1001)
    pick = np.random.default_rng(0).choice(20_000, 3000, replace=False)
    ax.plot(wrapped(data["angle"][pick]), data["speed"][pick], ".", ms=2, color=BLUE, alpha=0.5, mew=0, rasterized=True)
    ax.set(title=name, xticks=(-180, 0, 180), xlabel="angle (degrees)")
axes[0].set_ylabel("speed (radians per second)")
save(fig, "logs")

# ---------------------------------------------------------------- scores
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
found = results["pendulum"]
for i, name in enumerate(LOGS):
    ax.plot((i - 0.36, i + 0.36), [np.mean([r["log"] for r in found[f"{name} max"]])] * 2, color="black", lw=1, ls=":", label="driver of the log" if i == 0 else None)
    for k, (target, colour, marker, text) in enumerate((("max", ORANGE, "o", "Q-learning"), ("next", GREY, "s", "values of the driver's next action"), ("copy", BLUE, "^", "copy"))):
        y = [r["score"] for r in found[f"{name} {target}"]]
        ax.plot(np.full(len(y), i + 0.22 * (k - 1)) + np.linspace(-0.04, 0.04, len(y)), y, marker, color=colour, ms=5.5, alpha=0.6, mew=0, label=text if i == 0 else None)
ax.axhline(0, color=GREY, lw=0.6)
ax.set(xticks=range(4), xticklabels=[f"{n} log" for n in LOGS], ylabel="score")
fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=9, ncols=4, loc="outside upper center")
save(fig, "scores")

# ---------------------------------------------------------------- what the network promises and what it gets
fig, ax = plt.subplots(figsize=(6.4, 3.1), layout="constrained")
names = (*LOGS, "expert + random")
for i, name in enumerate(names):
    rows = found[f"{name} max"]
    x = i + np.linspace(-0.2, 0.2, len(rows))
    ax.vlines(x, [r["gets"] for r in rows], [r["promises"] for r in rows], color=GREY, lw=0.8)
    ax.plot(x, [r["promises"] for r in rows], "o", mfc="white", mec=ORANGE, ms=6, label="promised" if i == 0 else None)
    ax.plot(x, [r["gets"] for r in rows], "o", color=BLUE, ms=6, label="reached" if i == 0 else None)
ax.set(xticks=range(len(names)), xticklabels=[n.replace(" + ", "\n+ ") for n in names], ylabel="discounted return", ylim=(None, 0))
ax.legend(frameon=False, fontsize=9, loc=(0.01, 0.08))
save(fig, "promise")

# ---------------------------------------------------------------- film: two policies learned from the same log of the expert
if "--no-film" not in sys.argv:
    data = s.make_data("expert", 20_000, 1001)
    nets = {"Q-learning": s.learn(data, "max", 1), "a copy": s.learn(data, "copy", 1)}
    tracks = {}
    for name, net in nets.items():
        angle, speed, policy, track = np.array([np.pi - 0.2]), np.array([0.0]), s.driver(net), []
        for _ in range(s.LENGTH):
            torque = policy(angle, speed)
            track.append((angle[0], torque[0]))
            angle, speed, reward = s.swing(angle, speed, torque)
        tracks[name] = np.array(track)
        print(name, "ends", round(float(wrapped(angle[0]))), "degrees from upright")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.6))
    arms, texts = [], []
    for ax, (name, colour) in zip(axes, (("Q-learning", ORANGE), ("a copy", BLUE))):
        ax.set(xlim=(-1.35, 1.35), ylim=(-1.35, 1.35), aspect="equal", title=name)
        ax.axis("off")
        ax.plot(0, 1.15, "v", color=GREY, ms=7)
        arms.append(ax.plot([], [], "-", color=colour, lw=9, solid_capstyle="round")[0])
        ax.plot(0, 0, "o", color="black", ms=5, zorder=3)
        texts.append(ax.text(0, -1.33, "", ha="center", fontsize=10))
    writer = FFMpegWriter(fps=20, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart"])
    with writer.saving(fig, str(here / "media/swing.mp4"), dpi=150):
        for t in range(s.LENGTH):
            for arm, words, track in zip(arms, texts, tracks.values()):
                angle, torque = track[t]
                arm.set_data([0, np.sin(angle)], [0, np.cos(angle)])
                words.set_text(f"{t / 20:.1f} s   {'pushes right' if torque > 0 else 'pushes left' if torque < 0 else 'no push'}")
            writer.grab_frame()
