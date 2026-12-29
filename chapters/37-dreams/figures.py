"""Figures and the film of chapter 37. validate.py has to run before, it writes results.json and data/dream.json.   python figures.py [--no-film]"""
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

here, W = Path(__file__).parent, s.SIZE
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
r = json.loads((here / "results.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- what the models know
rows, inside = np.arange(1, W + 1), r["inside"]
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), layout="constrained")
price = np.array(inside["price by row"])
axes[0].bar(rows, r["news"], color="#d0d0d0", width=0.7, label="news in the picture")
axes[0].plot(rows, price, ".", color=BLUE, ms=5, alpha=0.6)
axes[0].plot(rows, price.mean(1), color=BLUE, lw=2, label="price paid by the models")
axes[0].set(xlabel="row of the ball", ylabel="nats", xticks=rows, ylim=(0, None))
axes[0].legend(frameon=False)
axes[1].axvspan(2.5, 4.5, color="#ececec", lw=0)
for kind, colour, style in (("trained", BLUE, "-"), ("untrained", ORANGE, "--")):
    x = 100 * np.array(inside["ball"][kind])
    axes[1].errorbar(rows, x.mean(1), 2 * x.std(1, ddof=1) / x.shape[1] ** 0.5, color=colour, ls=style, marker="o", ms=4, lw=2, capsize=3, label=f"{kind} model")
axes[1].axhline(20, color=GREY, lw=1, ls=":")
axes[1].text(1.5, 14, "chance", color=GREY, fontsize=9)
axes[1].text(3.5, 6, "behind the board", ha="center", color=GREY, fontsize=9)
axes[1].set(xlabel="row of the ball", ylabel="column found, %", xticks=rows, ylim=(0, 104))
axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(0, 0.5))
save(fig, "inside")

# ---------------------------------------------------------------- learning curves
fig, ax = plt.subplots(figsize=(7.2, 4), layout="constrained")
for name, colour, style, text in (("dreams", BLUE, "-", "dreams"), ("replay", ORANGE, "-", "replay"), ("free runs", BLUE, ":", "free runs"), ("new runs", GREY, "--", "new runs"), ("alone", GREY, "-", "no model")):
    curve = r["groups"][name]["curve"]
    runs, caught = np.array([c[0] for c in curve]), np.array([c[1] for c in curve])
    error = 2 * caught.std(1, ddof=1) / caught.shape[1] ** 0.5
    ax.plot(runs, caught.mean(1), color=colour, ls=style, lw=2, label=text)
    if name != "free runs":
        ax.fill_between(runs, caught.mean(1) - error, caught.mean(1) + error, color=colour, alpha=0.12, lw=0)
for height, text in ((3, "planner with the rules"), (r["reactive"], "most without a memory")):
    ax.axhline(height, color="black", lw=0.8, ls="--")
    ax.text(900, height + 0.03, text, fontsize=9)
ax.set(xscale="log", xlabel="real runs", ylabel="caught balls of 3", ylim=(0, 3.2), xticks=[100, 300, 1000, 3000, 10000, 30000], xticklabels=["100", "300", "1000", "3000", "10 000", "30 000"])
ax.minorticks_off()
ax.legend(frameon=False, fontsize=9.5, loc="lower right")
save(fig, "curves")

# ---------------------------------------------------------------- film: the world and the dream
if "--no-film" not in sys.argv:
    page = json.loads((here / "data/dream.json").read_text())
    model, actor = s.WorldModel(1), s.layers(1, 96, 3)
    pairs = [(model.gates, page["gates"]), (model.proposal, page["proposal"])] + [(getattr(model, k)[2 * i], page[k][i]) for k in ("look", "guess", "paint", "pay") for i in (0, 1)] + [(actor[2 * i], page["actor"][i]) for i in (0, 1)]
    with torch.no_grad():
        for layer, w in pairs:
            layer.W[0], layer.b[0, 0] = torch.tensor(w["W"]), torch.tensor(w["b"])
    torch.manual_seed(2)
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.5), dpi=100, layout="constrained")
    writer = FFMpegWriter(fps=2, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", "-r", "10"])
    rng = np.random.default_rng(4)
    with writer.saving(fig, here / "media/dream.mp4", 100), torch.no_grad():
        for run in range(4):
            world, state, action = s.Shaft((1, 1), rng), model.begin(1), torch.ones(1, 1, dtype=torch.long)
            for t in range(s.MOVES):
                x, opened = torch.from_numpy(world.picture()), t % W < 2
                state = model.observe(state, action, x)[0] if opened else model.dream(state, action)
                full = torch.cat(state, -1)
                clear = np.zeros((W, W))
                clear[-1, world.tray[0, 0]] = 1
                painted = torch.sigmoid(model.paint(full)).view(W, W).numpy()
                for ax, image, title in zip(axes, (clear, x.view(W, W).numpy(), painted), ("the shaft", "the camera", "the model, eyes open" if opened else "the model, eyes closed")):
                    ax.clear()
                    ax.imshow(image, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["white", BLUE if ax is not axes[2] or opened else ORANGE]), vmin=0, vmax=1)
                    ax.set_title(title, fontsize=12)
                    ax.set(xticks=np.arange(W + 1) - 0.5, yticks=np.arange(W + 1) - 0.5, xticklabels=[], yticklabels=[])
                    ax.grid(color="#c8c8c8", lw=0.6)
                    ax.tick_params(length=0)
                    ax.spines[:].set(visible=True, color="#c8c8c8")
                    if ax is axes[0]:
                        ax.plot(world.ball[0, 0], world.row, "o", color="black", ms=17)
                    if ax is axes[1]:
                        ax.axhspan(1.5, 3.5, color="#bbbbbb", alpha=0.6, lw=0)
                writer.grab_frame()
                action = actor(full).argmax(-1)
                world.step(action.numpy())
    plt.close(fig)
