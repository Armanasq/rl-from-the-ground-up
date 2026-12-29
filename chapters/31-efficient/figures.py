"""Figures of chapter 31, from results.json of validate.py.

    python figures.py            # the figures
    python figures.py --film     # trains four learners again and draws the film, some minutes
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY, LIGHT = "#1c4f80", "#b0601a", "#636363", "#a0a0a0"
r = json.loads((here / "results.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def band(ax, x, y, color, label, style="-"):
    """Average of the learners and two standard errors to each side. y is [exams, learners]."""
    y = np.array(y)
    mean, error = y.mean(1), y.std(1, ddof=1) / y.shape[1] ** 0.5
    ax.plot(x, mean, style, color=color, lw=2, label=label)
    ax.fill_between(x, mean - 2 * error, mean + 2 * error, color=color, alpha=0.15, lw=0)


def updates():
    fig, ax = plt.subplots(figsize=(6.6, 3.6), layout="constrained")
    for G, color, style in ((1, LIGHT, "-"), (4, GREY, "--"), (16, BLUE, "-"), (32, ORANGE, "-")):
        y = r["networks"][f"plain, {G}"]["exams"]
        band(ax, 250 * np.arange(len(y)), y, color, f"{G} update{'s' if G > 1 else ''} per move", style)
    ax.set(xlabel="moves", ylabel="reward in the exam", xlim=(0, 1500))
    ax.legend(frameon=False, loc="upper left")
    save(fig, "updates")


def extras():
    names = ["plain", "ten critics", "dropout", "layer norm", "no copies", "batch norm, no copies"]
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 7.0), layout="constrained")
    for ax, key, title in zip(axes, ("last", "bias", "spread"), ("reward in the last exam", "critics too high by", "spread of the critics' errors")):
        for i, name in enumerate(names):
            x = np.array(r["networks"][f"{name}, 16"][key])
            ax.scatter(x, i + np.linspace(-0.18, 0.18, len(x)), s=16, color=BLUE if i < 4 else ORANGE, alpha=0.55, lw=0)
            ax.plot([x.mean()] * 2, [i - 0.33, i + 0.33], color="black", lw=2)
        ax.set(xlabel=title, yticks=range(len(names)), yticklabels=names, ylim=(len(names) - 0.5, -0.5))
        ax.tick_params(axis="y", length=0)
    axes[1].axvline(0, color=GREY, lw=1, ls=":")
    save(fig, "extras")


def contest():
    c = r["contest"]
    marks = c["every"] * np.arange(len(c["final"]["SAC"]["exams"]))
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 6.4), layout="constrained")
    for name, color in (("SAC", BLUE), ("TD3", ORANGE), ("PPO", GREY)):
        y = r["later"].get(name, c["final"][name]["exams"])        # SAC and TD3 went on after the contest
        band(axes[0], c["every"] * np.arange(len(y)), y, color, name)
        seconds = np.mean(c["final"][name if name == "PPO" else f"{name}, alone"]["seconds"])
        if name != "PPO":                                          # the first 1000 moves come without updates and take next to no time
            band(axes[1], seconds * np.maximum(marks - 1000, 0) / (marks[-1] - 1000), c["final"][name]["exams"], color, name)
    axes[0].axvline(c["moves"], color=GREY, lw=1, ls=":")
    y = c["final"]["PPO, 192 000 moves"]
    band(axes[1], np.mean(y["seconds"]) * np.linspace(0, 1, len(y["exams"])), y["exams"], GREY, "PPO with up to 192 000 moves")
    for ax, name in zip(axes, ("moves", "seconds of one processor")):
        ax.set(xlabel=name, ylabel="reward in the exam", xlim=(0, None))
        ax.legend(frameon=False, loc="center right" if name == "moves" else "lower right")
    save(fig, "contest")


def film():
    import torch

    import scratch as s
    torch.set_num_threads(1)
    paths, old = {}, s.exam

    def path_of(act):                                              # one run from hanging down, without noise
        world, path = s.Pendulums(1, 0), []
        world.angle, world.speed = np.array([np.pi]), np.array([0.0])
        state = world.see()
        for _ in range(world.length):
            path.append(world.angle[0])
            with torch.no_grad():
                state, *_ = world.step(act(torch.from_numpy(state).view(1, 1, 3)).reshape(1, 1).numpy())
        return np.array(path)
    for name in ("PPO", "TD3", "SAC", "PPO, 192 000 moves"):
        method, long = name[:3], "192" in name
        paths[name] = []
        s.exam = lambda act, learners=1: (paths[name].append(path_of(act)), old(act, learners))[1]
        moves = 192_000 if long else r["contest"]["moves"]
        s.compete(method, {"lr": 3e-3, "robots": 16} if long else r["contest"]["best"][method], 1, moves, 500 if method == "PPO" else 600, moves // 4)
    s.exam = old
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 6.0))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.94, wspace=0.04, hspace=0.12)
    writer = FFMpegWriter(fps=25, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart"])
    (here / "media").mkdir(exist_ok=True)
    with writer.saving(fig, here / "media/contest.mp4", dpi=100):
        for stage in range(5):
            for t in range(0, 200, 2):
                for ax, (name, runs) in zip(axes.flat, paths.items()):
                    angle, long = runs[stage][t], "192" in name
                    ax.clear()
                    ax.plot([0, np.sin(angle)], [0, np.cos(angle)], color=BLUE, lw=9, solid_capstyle="round")
                    ax.plot(0, 0, "o", color=GREY, ms=7)
                    ax.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25), aspect="equal", xticks=[], yticks=[])
                    ax.set_title(f"{name[:3]}, {stage * (192_000 if long else r['contest']['moves']) // 4:,} moves".replace(",", " ").replace("  ", ", "), fontsize=15, color=ORANGE if long else "black")
                    for side in ax.spines.values():
                        side.set_visible(False)
                writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    (here / "figures").mkdir(exist_ok=True)
    film() if "--film" in sys.argv else (updates(), extras(), contest())
