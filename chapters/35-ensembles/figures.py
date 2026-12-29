"""Figures and the film of chapter 35. validate.py has to run before, it writes results.json.   python figures.py [--no-film]"""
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

here = Path(__file__).parent
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
r = json.loads((here / "results.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- five networks on one curve
c = r["curve"]
grid, mean, spread = np.array(c["grid"]), np.array(c["mean"]), np.array(c["spread"])
real, noise = grid + 0.5 * np.sin(5 * grid), 0.25 * np.exp(-(grid / 0.25) ** 2) + 0.03
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5), layout="constrained")
axes[0].plot(c["x"], c["y"], ".", color="#a0a0a0", ms=3, label="measurements")
axes[0].plot(grid, mean[0].T, color=BLUE, lw=1.1)
axes[0].plot([], [], color=BLUE, lw=1.1, label="five networks")
axes[0].plot(grid, real, color=ORANGE, lw=1.8, ls="--", label="the world")
axes[0].set(xlabel="input", ylabel="output", ylim=(-2, 2))
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
error = np.abs(mean.mean(1) - real)
axes[1].plot(grid, noise, color=GREY, lw=1.6, ls=":", label="noise of the world")
axes[1].plot(grid, np.median(np.sqrt((spread ** 2).mean(1)), 0), color=GREY, lw=1.8, label="predicted noise")
axes[1].plot(grid, np.median(mean.std(1), 0), color=BLUE, lw=2, label="disagreement")
axes[1].plot(grid, np.median(error, 0), color=ORANGE, lw=1.8, ls="--", label="real error of the mean")
axes[1].set(yscale="log", xlabel="input", ylim=(0.002, 3))
axes[1].legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
for ax in axes:
    for a, b in ((-1.3, -1), (0.5, 0.8), (1, 1.3)):
        ax.axvspan(a, b, color="#ececec", lw=0, zorder=0)
save(fig, "curve")

# ---------------------------------------------------------------- the stairs
fig, ax = plt.subplots(figsize=(6.4, 3.5), layout="constrained")
counts = [10, 20, 50, 200]
for name, colour, style, text in (("one", ORANGE, "--", "one network"), ("five", ORANGE, "-", "five networks"), ("one, spread", BLUE, "--", "one network with a spread"), ("five, spread", BLUE, "-", "five networks with a spread"), ("line", GREY, "-", "straight line and t distribution")):
    values = np.array([r["stairs"][f"{n} slides, 500 steps"][name] for n in counts])
    ax.errorbar(counts, values[:, 0], 2 * values[:, 1], color=colour, ls=style, marker="o", ms=4, lw=1.8, capsize=3, label=text)
ax.axhline(3.05, color="black", lw=0.8)
ax.text(205, 2.45, "known floor, 3.05", ha="right", fontsize=9)
ax.set(xscale="log", yscale="log", xlabel="recorded slides", ylabel="average cost of a slide", xticks=counts, xticklabels=counts, ylim=(2, 150), yticks=[3, 10, 30, 100], yticklabels=[3, 10, 30, 100])
ax.minorticks_off()
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper center", handlelength=3.4)
save(fig, "stairs")

# ---------------------------------------------------------------- film: twenty futures of the pendulum
if "--no-film" not in sys.argv:
    m = s.models
    rng, record, models = np.random.default_rng(0), [m["random_run"](m["pendulum"], m["HANGING"], 200, 2, np.random.default_rng(0))], []
    for _ in range(3):
        state, action, new = m["transitions"](record)
        model, now, plan, states, actions = s.Ensemble(3, 2, 0).fit(m["plain"](state, action), new - state), m["HANGING"], np.zeros((20, 1)), [m["HANGING"]], []
        for _ in range(200):
            plan = m["cem"](lambda plans: s.imagine_many(model, m["plain"], m["pendulum_reward"], now, plans, rng), 20, 1, 2, rng, start=plan)
            actions.append(plan[0])
            now, plan = m["pendulum"](now[None], plan[:1])[0], np.concatenate([plan[1:], np.zeros((1, 1))])
            states.append(now)
        models.append(model)
        record.append((np.array(states), np.array(actions)))
    clouds = []
    for model, (states, actions) in zip(models, record[1:]):       # 20 futures of the moves that were really made, 10 moves ahead
        cloud = []
        for t in range(200):
            x = np.tile(states[t], (5, 4, 1))
            for a in actions[t:t + 10]:
                mean, spread = model(m["plain"](x, np.broadcast_to(a, (5, 4, 1))))
                x = x + mean + spread * rng.standard_normal(mean.shape)
            cloud.append(x[..., 0])
        clouds.append(cloud)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.8), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=16, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "27", "-movflags", "+faststart"])
    paid = [np.cumsum(m["pendulum_reward"](states[:-1], actions)) for states, actions in record[1:]]
    colours = ["#1c4f80", "#4a86b8", "#b0601a", "#d79a5e", "#636363"]
    with writer.saving(fig, here / "media/futures.mp4", dpi=100):
        for t in [*range(200), *[199] * 16]:
            for i, ax in enumerate(axes):
                ax.clear()
                ax.set(xlim=(-1.35, 1.35), ylim=(-1.5, 1.35), aspect="equal")
                ax.axis("off")
                ax.set_title(["first", "second", "third"][i] + " run with a model", fontsize=11)
                angle = record[i + 1][0][t, 0]
                ax.plot([0, 0], [1, 1.12], color=GREY, lw=1.5)
                ax.plot([0, np.sin(angle)], [0, np.cos(angle)], color="black", lw=5, solid_capstyle="round", alpha=0.75)
                for member in range(5):
                    ax.plot(np.sin(clouds[i][t][member]), np.cos(clouds[i][t][member]), "o", color=colours[member], ms=6, alpha=0.75, mec="none")
                ax.text(0, -1.42, f"move {t}, return {paid[i][t]:.0f}", ha="center", fontsize=10.5)
            writer.grab_frame()
    plt.close(fig)
