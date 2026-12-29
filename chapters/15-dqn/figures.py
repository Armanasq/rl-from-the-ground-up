"""Figures and the film of chapter 15, from data/runs.json and data/nets.json.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import gymnasium as gym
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
runs = {k: np.array([v[seed] for seed in sorted(v, key=int)]) for k, v in json.loads((here / "data/runs.json").read_text()).items()}
nets = json.loads((here / "data/nets.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def network(weights):
    net = s.make_q(4, 2)
    with torch.no_grad():
        for p, w in zip(net.parameters(), weights):
            p.copy_(torch.as_tensor(w))
    return net


# ---------------------------------------------------------------- the last 128 moves and 128 moves from the memory
net, env, rng = network(nets[1]["weights"]), gym.make("CartPole-v1"), np.random.default_rng(0)
buffer = s.Replay(10_000, 4)
state, _ = env.reset(seed=0)
for _ in range(10_000):
    action = int(rng.integers(2)) if rng.random() < 0.1 else s.greedy(net, state)
    new, reward, terminated, truncated, _ = env.step(action)
    buffer.add(state, action, reward, new, terminated)
    state = env.reset()[0] if terminated or truncated else new
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3), sharex=True, sharey=True, layout="constrained")
for ax, rows, title in zip(axes, (buffer.latest(128)[0], buffer.sample(128, rng)[0]), ("the last 128 moves", "128 moves drawn from 10 000")):
    ax.plot(rows[:, 0], np.degrees(rows[:, 2]), "o", ms=4, color=BLUE, alpha=0.7)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set(title=title, xlabel="position of the cart")
axes[0].set_ylabel("tilt of the pole, degrees")
save(fig, "memory")

# ---------------------------------------------------------------- one part removed at a time
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), layout="constrained")
looks = {"both": (ORANGE, "-"), "no memory": (BLUE, "-"), "no copy": (BLUE, "--"), "neither": (GREY, "-")}
for name, (colour, style) in looks.items():
    steps, moves, q = runs[name][0, :, 0] / 1000, runs[name][:, :, 1], runs[name][:, :, 2]
    middle, error = moves.mean(0), moves.std(0, ddof=1) / len(moves) ** 0.5
    axes[0].plot(steps, middle, color=colour, ls=style, lw=2, label=name)
    axes[0].fill_between(steps, middle - error, middle + error, color=colour, alpha=0.13, lw=0)
    axes[1].plot(steps, np.median(q, 0), color=colour, ls=style, lw=2)
axes[0].set(xlabel="moves of training, thousands", ylabel="moves until the end", ylim=(0, 510))
axes[0].legend(frameon=False, fontsize=9, ncol=2)
k = steps * 2
axes[1].plot(steps, (1 - 0.99 ** k) / 0.01, color="black", lw=1, ls=":")
axes[1].annotate("most that k copies allow", (steps[9], (1 - 0.99 ** k[9]) / 0.01), (6, -34), textcoords="offset points", fontsize=9, arrowprops={"arrowstyle": "-", "color": GREY})
axes[1].axhline(100, color=GREY, lw=0.8)
axes[1].set(xlabel="moves of training, thousands", ylabel="largest Q, median")
save(fig, "removal")

# ---------------------------------------------------------------- what clipping does
fig, ax = plt.subplots(figsize=(6.2, 3.2), layout="constrained")
for name, colour, style, text in (("both", ORANGE, "-", "full error, copy every 500"), ("no copy", ORANGE, "--", "full error, copy at every update"), ("both, clipped", BLUE, "-", "clipped, copy every 500"), ("no copy, clipped", BLUE, "--", "clipped, copy at every update")):
    q = runs[name][:, :8, 2]
    ax.plot(runs[name][0, :8, 0] / 1000, np.median(q, 0), color=colour, ls=style, lw=2, label=text)
ax.axhline(100, color=GREY, lw=0.8)
ax.set(yscale="log", xlabel="moves of training, thousands", ylabel="largest Q, median")
ax.legend(frameon=False, fontsize=9)
save(fig, "clipped")

# ---------------------------------------------------------------- film: four moments of training, the same first state
if "--no-film" not in sys.argv:
    torch.manual_seed(0)                                 # the untrained network of the same run
    start = {"step": 0, "weights": [p.detach().numpy() for p in s.make_q(4, 2).parameters()]}
    chosen = [start, nets[0], nets[1], nets[4]]
    paths = []
    for row in chosen:
        net, pole, path = network(row["weights"]), s.Poles(1, 3), []
        for _ in range(500):
            path.append(pole.state[0])
            if pole.step(np.array([s.greedy(net, pole.state[0])]))[0]:
                break
        path.append(pole.state[0])
        paths.append(path)
    print("the film shows", [len(p) - 1 for p in paths], "moves")
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.48), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=25, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart"])
    with writer.saving(fig, here / "media/poles.mp4", dpi=100):
        for t in [*range(0, 501, 2), *[500] * 25]:
            for ax, row, path in zip(axes.flat, chosen, paths):
                x, _, angle, _ = path[min(t, len(path) - 1)]
                over = t >= len(path) - 1 and len(path) <= 500
                ax.clear()
                ax.plot([-2.4, 2.4], [0, 0], color=GREY, lw=1)
                ax.add_patch(plt.Rectangle((x - 0.25, 0), 0.5, 0.18, color=GREY if over else BLUE))
                ax.plot([x, x + np.sin(angle)], [0.18, 0.18 + np.cos(angle)], color=GREY if over else ORANGE, lw=5, solid_capstyle="round")
                ax.set(xlim=(-2.9, 2.9), ylim=(-0.1, 1.45), aspect="equal", xticks=[-2.4, 0, 2.4], yticks=[])
                ax.spines["left"].set_visible(False)
                ax.set_title(f"after {row['step']:,} moves: {('off the track at' if abs(x) > 2.4 else 'fallen at') if over else 'move'} {min(t, len(path) - 1)}".replace(",", " "), fontsize=11)
            writer.grab_frame()
    plt.close(fig)
