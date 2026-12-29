"""Figures and the film of chapter 43. validate.py has to run before, it writes results.json.   python figures.py [--no-film]"""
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
key = lambda method: " ".join(map(str, results["chosen"][method]))
LOOK = {"TD3": (LIGHT, "x"), "copy": (GREY, "s"), "TD3+BC": (ORANGE, "o"), "AWAC": (ORANGE, "^"), "IQL": (BLUE, "D")}


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- every training of the comparison
fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
for i, (log, some) in enumerate(results["scores"].items()):
    ax.plot([i - 0.42, i + 0.42], [results["drivers"][log]] * 2, ":", color="black", lw=1.2)
    for k, (method, (colour, marker)) in enumerate(LOOK.items()):
        score = [r["score"] for r in some[key(method)]]
        ax.plot(i + 0.16 * (k - 2) + np.linspace(-0.05, 0.05, len(score)), score, marker, ls="", color=colour, ms=5, mfc=colour if method in ("TD3", "copy", "IQL") else "white", label=method if i == 0 else None)
ax.set(xticks=range(len(results["scores"])), xticklabels=[k if "+" in k else f"{k} log" for k in results["scores"]], ylabel="score")
fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncols=5, loc="outside upper center")
save(fig, "scores")

# ---------------------------------------------------------------- the flat: points lost against tau
TAUS = (0.5, 0.7, 0.9, 0.99)
fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), sharey=True, layout="constrained")
for ax, name, title in zip(axes, ("careless 30", "random 100"), ("careless expert, 30 runs", "random driver, 100 runs")):
    for way, (colour, style, marker, text) in {"best": (ORANGE, "-", "o", "best logged action"), "10": (BLUE, "-", "D", "weighted copy, b = 10"), "1": (BLUE, "--", "D", "weighted copy, b = 1")}.items():
        mean, error = np.array([results["flat"][f"{name} {tau} {way}"] for tau in TAUS]).T
        ax.fill_between(range(4), mean - error, mean + error, color=colour, alpha=0.15, lw=0)
        ax.plot(range(4), mean, marker, ls=style, color=colour, ms=5, lw=1.7, label=text, mfc="white" if way == "1" else colour)
    ax.set(xticks=range(4), xticklabels=TAUS, xlabel="τ", title=title)
axes[0].set_ylabel("points lost per run")
axes[1].legend(frameon=False, fontsize=9)
save(fig, "flat")

# ---------------------------------------------------------------- the score at five moments near the end
STEPS = (4000, 4500, 5000, 5500, 6000)
fig, axes = plt.subplots(1, 3, figsize=(8, 2.9), sharey=True, layout="constrained")
for ax, setting, title in zip(axes, ("awac 3 0.7 0.001", "awac 10 0.7 0.001", key("IQL")), ("AWAC, b = 3", "AWAC, b = 10", "IQL")):
    for r in results["scores"]["medium"][setting]:
        ax.plot(STEPS, r["looks"], "-", color=BLUE if title == "IQL" else ORANGE, lw=1.1, alpha=0.8)
    ax.set(xlabel="updates", title=title, xticks=(4000, 5000, 6000))
axes[0].set_ylabel("score")
save(fig, "stopping")

# ---------------------------------------------------------------- film: the torque in every state, while three actors learn from the expert's log
if "--no-film" not in sys.argv:
    looks = tuple(range(100, 6001, 100))
    log = runs.make_log("expert", 1)
    methods = ("TD3", "TD3+BC", "IQL")
    jobs = [("log", 1, *results["chosen"][m]) for m in methods]
    kept = runs.train(jobs, 6000, {"log": log}, looks)
    angle, speed = np.meshgrid(np.linspace(-np.pi, np.pi, 91), np.linspace(-8, 8, 61))
    x = torch.as_tensor(s.see(angle, speed).reshape(1, -1, 3).repeat(3, 0), device=runs.device)
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.5), sharey=True, layout="constrained")
    images = []
    for ax, method in zip(axes, methods):
        images.append(ax.imshow(np.zeros((61, 91)), origin="lower", extent=(-180, 180, -8, 8), aspect="auto", vmin=-2, vmax=2, cmap="PuOr_r"))
        ax.plot(((np.degrees(log["angle"][::20]) + 180) % 360) - 180, log["speed"][::20], ".", color="black", ms=1.2, alpha=0.5)
        ax.set(xlabel="angle", xticks=(-180, 0, 180))
    axes[0].set_ylabel("speed")
    fig.colorbar(images[0], ax=axes, label="torque", ticks=(-2, 0, 2))
    writer = FFMpegWriter(fps=8, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
    with writer.saving(fig, str(here / "media/actors.mp4"), dpi=140):
        for step, weights in kept.items():
            with torch.no_grad():
                torque = 2 * runs.act(weights[0], x)[..., 0].cpu().numpy()
            for ax, image, method, t, r in zip(axes, images, methods, torque, runs.judge(jobs, weights)):
                image.set_data(t.reshape(61, 91))
                ax.set_title(f"{method}, score {r['score']:.0f}".replace("-", "−"))
            fig.suptitle(f"after {step} updates")
            for _ in range(8 if step == looks[-1] else 1):
                writer.grab_frame()
