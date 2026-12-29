"""Figures and film of chapter 59, from data/runs.json and results.json.   python figures.py [--film]   (the film trains three networks, 1 minute)"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
runs = {k: np.array(v, float) for k, v in json.loads((here / "data/runs.json").read_text()).items()}      # run, test, (score, largest Q, loss)
results = json.loads((here / "results.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def scores():
    """One dot per run, next to the range of the right program."""
    names = ["right", *sorted((e for e in runs if e != "right"), key=lambda e: -runs[e][:, -5:, 0].mean())]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    right = runs["right"][:, -5:, 0].mean(1)
    ax.axvspan(right.min(), right.max(), color=BLUE, alpha=0.12, lw=0)
    for y, name in enumerate(names):
        x = runs[name][:, -5:, 0].mean(1)
        ax.plot(x, np.full(len(x), y), "o", color=BLUE if name == "right" else ORANGE, ms=5, alpha=0.6, mew=0)
        ax.plot([x.mean()] * 2, [y - 0.3, y + 0.3], color="black", lw=1.5)
    ax.set_yticks(range(len(names)), ["the right program", *names[1:]])
    ax.invert_yaxis()
    ax.set(xlabel="how long the poles stay up, average of the last five tests", xlim=(0, None))
    save(fig, "scores")


def table():
    """Which check finds which error."""
    checks, names = list(s.LADDER), list(s.ERRORS)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    low = runs["right"][:, -5:, 0].mean(1).min()
    for y, name in enumerate(names):
        for x, c in enumerate(checks):
            if results["ladder"][name][c][0]:
                ax.add_patch(plt.Rectangle((x - 0.44, y - 0.4), 0.88, 0.8, color=BLUE, lw=0))
        seen = (runs[name][:, -5:, 0].mean(1) < low).mean()
        ax.add_patch(plt.Rectangle((len(checks) - 0.24, y - 0.4), 0.88, 0.8, color=ORANGE, alpha=max(seen, 0.001), lw=0))
        ax.text(len(checks) + 0.2, y, f"{round(5 * seen)} of 5", ha="center", va="center", fontsize=9, color="white" if seen > 0.6 else "black")
    ax.set_xticks([*range(len(checks)), len(checks) + 0.2], [*(f"{c}\n{results['seconds'][c]:.1f} s" for c in checks), f"training\n{results['training seconds']:.0f} s"], fontsize=9)
    ax.set_yticks(range(len(names)), names)
    ax.set(xlim=(-0.6, len(checks) + 0.8), ylim=(len(names) - 0.4, -0.6))
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    save(fig, "table")


def signs():
    """The loss of a healthy program, and the largest Q of four programs."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3), layout="constrained")
    at = np.arange(1, runs["right"].shape[1] + 1)
    a.plot(at, runs["right"][:, :, 2].T, color=BLUE, alpha=0.25, lw=1)
    a.plot(at, np.median(runs["right"][:, :, 2], 0), color=BLUE, lw=2.2)
    a.set(xlabel="moves, in thousands", ylabel="loss", title="the right program", xlim=(1, at[-1]), yscale="log")
    a.set_yticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
    a.minorticks_off()
    for name, colour, style in (("right", BLUE, "-"), ("slopes pile up", ORANGE, "-"), ("copy is no copy", GREY, "-"), ("wrong network", "black", ":")):
        b.plot(at, np.median(runs[name][:, :, 1], 0), color=colour, ls=style, lw=2, label="right" if name == "right" else name)
    b.axhline(100, color="black", lw=0.8, ls="--")
    b.set(xlabel="moves, in thousands", title="average of the larger value", xlim=(1, at[-1]), ylim=(0, 215))
    b.legend(frameon=False, fontsize=8.5)
    save(fig, "signs")


def film():
    """What three programs believe about a pole, while they learn."""
    import gymnasium as gym
    import torch
    from matplotlib.animation import FFMpegWriter
    torch.set_num_threads(1)
    angle, spin = np.meshgrid(np.linspace(-12, 12, 41), np.linspace(-2, 2, 41))
    grid = torch.tensor(np.stack([0 * angle, 0 * angle, np.radians(angle), spin], -1).reshape(-1, 4), dtype=torch.float32)
    names, kept = [None, "no end", "state too late"], {}
    for name in names:
        m, seen = s.program(name), []

        def test(net):
            with torch.no_grad():
                seen.append((net(grid).max(1).values.reshape(41, 41).numpy(), m.test_poles(net).mean()))
            return 0
        m.train(gym.make("CartPole-v1"), 12_000, 0, test=test, test_every=250)
        kept[name] = seen
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.6), dpi=130)
    fig.subplots_adjust(left=0.07, right=0.9, bottom=0.17, top=0.8, wspace=0.12)
    top = max(x[0].max() for x in kept[None])
    pictures, titles = [], []
    for ax, name in zip(axes, names):
        pictures.append(ax.imshow(kept[name][0][0], origin="lower", extent=(-12, 12, -2, 2), aspect="auto", cmap="cividis", vmin=0, vmax=top))
        titles.append(ax.set_title("", fontsize=10))
        ax.set_xlabel("angle in degrees")
        if ax is not axes[0]:
            ax.set_yticks([])
    axes[0].set_ylabel("how fast it turns")
    fig.colorbar(pictures[0], cax=fig.add_axes((0.92, 0.17, 0.015, 0.63)))
    head = fig.suptitle("", fontsize=11)
    writer = FFMpegWriter(fps=6, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24"])
    with writer.saving(fig, here / "media/beliefs.mp4", 130):
        for k in [*range(48), *[47] * 8]:
            for picture, title, name in zip(pictures, titles, names):
                values, moves = kept[name][k]
                picture.set_data(values)
                title.set_text(f"{name or 'the right program'}\nthe poles stay up for {moves:.0f} moves")
            head.set_text(f"The larger of the two values, after {250 * (k + 1)} moves")
            writer.grab_frame()
    plt.close(fig)
    print({name or "right": [round(float(kept[name][-1][0].min()), 1), round(float(kept[name][-1][0].max()), 1)] for name in names})


if __name__ == "__main__":
    scores()
    table()
    signs()
    if "--film" in sys.argv or not (here / "media/beliefs.mp4").exists():
        film()
