"""Figures and the film of chapter 42. validate.py has to run before, it writes results.json.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FFMpegWriter

import runs
import scratch as s

torch.set_num_threads(1)
here = Path(__file__).parent
plt.rcParams.update({"savefig.dpi": 160, "font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY, LIGHT = "#1c4f80", "#b0601a", "#636363", "#9a9a9a"
results = json.loads((here / "results.json").read_text())
LOOK = {"random": (GREY, "-", "s"), "medium": (ORANGE, "-", "o"), "expert": (BLUE, "-", "^"), "mixed": (ORANGE, "--", "D"), "expert + random": (BLUE, "--", "v")}


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def sweep(axes, rows, names, limits):
    """One panel for the share and one for alpha. rows(name, kind, value) gives mean and standard error."""
    for ax, kind, values, label in zip(axes, ("keep", "alpha"), names, ("smallest share of the records", "strength α of the pushing")):
        for name, (colour, style, marker, text) in rows.look.items():
            mean, error = np.array([rows(name, kind, v) for v in values]).T
            ax.fill_between(range(len(values)), mean - error, mean + error, color=colour, alpha=0.15, lw=0)
            ax.plot(range(len(values)), mean, marker, ls=style, color=colour, ms=5, lw=1.7, label=text)
        ax.set(xticks=range(len(values)), xticklabels=values, xlabel=label, ylim=limits)


# ---------------------------------------------------------------- the flat: points lost against the strength of the two rules
KEEPS, ALPHAS = (0, 0.05, 0.1, 0.2, 0.4, 0.7, 1), (0.01, 0.03, 0.1, 0.3, 1, 3, 10)
flat = lambda name, kind, value: results["flat"][f"{name} {kind} {value}"]
flat.look = {"careless 30": (BLUE, "-", "o", "careless expert, 30 runs"), "random 10": (ORANGE, "-", "s", "random driver, 10 runs"), "random 100": (ORANGE, "--", "D", "random driver, 100 runs")}
fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True, layout="constrained")
sweep(axes, flat, (KEEPS, ALPHAS), (-0.3, 10.5))
axes[0].set(ylabel="points lost per run")
axes[0].legend(frameon=False, fontsize=9)
save(fig, "flat")

# ---------------------------------------------------------------- what CQL promises in the flat, with exact chances
fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True, layout="constrained")
for ax, name, title in zip(axes, ("careless", "random"), ("log of a careless expert", "log of a random driver")):
    rows = np.array([results["promised"][f"{name} {a}"] for a in ALPHAS])
    ax.plot(rows[:, 0], "o-", color=ORANGE, mfc="white", lw=1.7, label="promised")
    ax.plot(rows[:, 1], "o-", color=BLUE, lw=1.7, label="reached")
    ax.set(xticks=range(len(ALPHAS)), xticklabels=ALPHAS, xlabel="strength α of the pushing", title=title)
axes[0].set_ylabel("points from room A")
axes[1].legend(frameon=False, fontsize=9)
save(fig, "promised")

# ---------------------------------------------------------------- the pendulum: score against the strength
def pendulum(name, kind, value):
    score = [r["score"] for r in results["scores"][name][f"{value} 0 0.001" if kind == "keep" else f"0 {value} 0.001"]]
    return np.mean(score), np.std(score, ddof=1) / len(score) ** 0.5


pendulum.look = {k: (*v, f"{k} log" if k != "expert + random" else k) for k, v in LOOK.items()}
fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True, layout="constrained")
sweep(axes, pendulum, ((0, 0.01, 0.03, 0.1, 0.3, 0.6, 1), (0, 0.03, 0.1, 0.3, 1, 3)), (-45, 108))
axes[0].set_ylabel("score")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, ncols=5, loc="outside upper center")
save(fig, "strength")

# ---------------------------------------------------------------- film: three policies from the mixed log
if "--no-film" not in sys.argv:
    log = runs.make_log("mixed", 1)
    drivers = {}
    for name, method, colour in (("Q-learning", "Q-learning", GREY), ("a copy", "copy", ORANGE), ("Q-learning near the log", "BCQ", BLUE)):
        keep, alpha, rate = results["chosen"][method]
        drivers[name] = s.careful_driver(*s.learn(log, 1, keep, alpha, 6000, rate), keep), colour
    tracks = {}
    for name, (policy, _) in drivers.items():
        angle, speed, track, total = np.array([np.pi - 0.2]), np.array([0.0]), [], 0.0
        for _ in range(s.LENGTH):
            torque = policy(angle, speed)
            track.append((angle[0], torque[0]))
            angle, speed, reward = s.swing(angle, speed, torque)
            total += reward[0]
        tracks[name] = np.array(track)
        print(name, "return", round(float(total)), "score on 200 starts", round(float(s.score(s.returns(policy, 200, 9)[0]))))
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.4))
    arms, texts = [], []
    for ax, (name, (_, colour)) in zip(axes, drivers.items()):
        ax.set(xlim=(-1.35, 1.35), ylim=(-1.35, 1.35), aspect="equal", title=name)
        ax.axis("off")
        ax.plot(0, 1.15, "v", color=GREY, ms=7)
        arms.append(ax.plot([], [], "-", color=colour, lw=9, solid_capstyle="round")[0])
        ax.plot(0, 0, "o", color="black", ms=5, zorder=3)
        texts.append(ax.text(0, -1.33, "", ha="center", fontsize=10))
    writer = FFMpegWriter(fps=20, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart"])
    with writer.saving(fig, str(here / "media/leash.mp4"), dpi=150):
        for t in range(s.LENGTH):
            for arm, words, track in zip(arms, texts, tracks.values()):
                angle, torque = track[t]
                arm.set_data([0, np.sin(angle)], [0, np.cos(angle)])
                words.set_text(f"{t / 20:.1f} s   {'pushes right' if torque > 0 else 'pushes left' if torque < 0 else 'no push'}")
            writer.grab_frame()
