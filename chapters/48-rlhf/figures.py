"""Figures and the film of chapter 48, and data/rounds.json for the page.   python figures.py [--film]

--film trains writer 0 twice to watch it (two minutes on a graphics card) and keeps its answers in data/film.json.
"""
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
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
found = json.loads((here / "results.json").read_text())
writers = found["writers"]
run = lambda w, beta: next(x for x in w["runs"] if x["beta"] == beta)


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- for the page: five trainings without a penalty
page = [{"score": [round(c[0] - x["curve"][0][0], 3) for c in x["curve"]], "right": [round(c[1], 3) for c in x["curve"]], "seen": x["seen"]} for x in (run(w, 0) for w in writers)]
(here / "data/rounds.json").write_text(json.dumps(page) + "\n")

# ---------------------------------------------------------------- all rounds, with and without a penalty
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
for beta, colour, name in ((0, ORANGE, "β = 0"), (0.1, BLUE, "β = 0.1"), (1, GREY, "β = 1")):
    for w in writers:
        c = np.array(run(w, beta)["curve"])
        for ax, y in zip(axes, (c[:, 0] - c[0, 0], 100 * c[:, 1], np.maximum(c[:, 2], 0))):
            ax.plot(y, color=colour, lw=1, alpha=0.8, label=name if w is writers[0] else None)
for ax, title in zip(axes, ("change of the judge's score", "right answers (%)", "distance to the reference (nats)")):
    ax.set(title=title, xlabel="round")
axes[1].set(ylim=(0, 101))
axes[2].set(yscale="symlog", ylim=(0, 200))
axes[2].set_yticks([0, 1, 10, 100], ["0", "1", "10", "100"])
axes[0].legend(frameon=False, fontsize=10, loc="lower right")
save(fig, "rounds")

# ---------------------------------------------------------------- the end of training against beta
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
betas = [x["beta"] for x in writers[0]["runs"]]
place = [np.log10(b) if b else -4 for b in betas]
for ax, key, scale, title in ((axes[0], "score", 1, "change of the judge's score"), (axes[1], "right", 100, "right answers (%)")):
    y = scale * np.array([[run(w, b)[key] for b in betas] for w in writers])
    ax.plot(place, y.mean(0), color=GREY if key == "score" else BLUE, lw=1.6)
    ax.plot(place, y.T, color=GREY if key == "score" else BLUE, ls="", marker="o", ms=4, alpha=0.6)
    ax.set_xticks(place, [f"{b:g}" for b in betas])
    ax.set(title=title, xlabel="β")
axes[1].set(ylim=(-2, 102))
axes[1].axhline(100 * np.mean([w["start"]["right"] for w in writers]), color=GREY, ls="--", lw=1)
axes[1].annotate("before", (1, 100 * np.mean([w["start"]["right"] for w in writers])), (0, -4), xycoords=("axes fraction", "data"), textcoords="offset points", ha="right", va="top", color=GREY, fontsize=9)
low, high = min(found["even"]), max(found["even"])
axes[1].axvspan(np.log10(low), np.log10(high), color=ORANGE, alpha=0.18, lw=0)
axes[1].annotate("break-even", (np.log10((low * high) ** 0.5), 1), color=ORANGE, ha="center", fontsize=9)
save(fig, "beta")

# ---------------------------------------------------------------- film: the same eight sums, two values of beta
if "--film" in sys.argv:
    text, device = s.text, "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.5e9 / torch.cuda.get_device_properties(0).total_memory))   # the card is shared
    shown, judge, film = text.problems(8, 3, np.random.default_rng(8), test=True), s.preferences.load_judge(device), {}
    for beta in (0, 0.1):
        writer, frames = text.load(0, device), []

        def watch(now, data):
            if now % 2 == 0:
                frames.append([now, data["score"].mean().item(), text.answers(text.write(writer, [text.question(q) for q in shown], generator=torch.Generator(device).manual_seed(now // 10)))])
        s.train(writer, lambda problems, ids: judge(ids), beta, 101, judge, watch=watch)
        film[beta] = frames
    (here / "data/film.json").write_text(json.dumps({"problems": shown, "frames": film}) + "\n")

film = json.loads((here / "data/film.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=100, layout="constrained")
writer = FFMpegWriter(fps=6, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
sides = [film["frames"]["0"], film["frames"]["0.1"]]
with writer.saving(fig, here / "media/two-writers.mp4", dpi=100):
    for i in range(len(sides[0])):
        for ax, side, name in zip(axes, sides, ("no penalty", "β = 0.1")):
            now, score, written = side[i]
            ax.clear()
            ax.axis("off")
            ax.set(xlim=(0, 1), ylim=(-0.6, 8.2))
            ax.set_title(f"{name}, round {now}, judge's score {score - side[0][1]:+.2f}", fontsize=12)
            for row, (problem, answer) in enumerate(zip(film["problems"], written)):
                ax.text(0.02, 7 - row, s.text.question(problem), family="monospace", fontsize=13)
                ax.text(0.33, 7 - row, answer[:26], family="monospace", fontsize=13, color=BLUE if s.text.is_right(problem, answer) else ORANGE)
        for _ in range(16 if i == len(sides[0]) - 1 else 2 if i < 15 else 1):
            writer.grab_frame()
plt.close(fig)
