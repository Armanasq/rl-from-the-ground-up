"""Figures and the film of chapter 49.   python figures.py [--film]

--film trains writer 0 twice to watch the pairs (two minutes on a graphics card) and keeps their moves in data/film.json.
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
run = lambda w, way, beta: next(x for x in w["runs"] if (x["way"], x["beta"]) == (way, beta))


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- during the training, beta 0.1
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
for way, colour, name in (("once", ORANGE, "pairs collected once"), ("rounds", BLUE, "in six rounds")):
    for w in writers:
        curve = run(w, way, 0.1)["curve"]
        for ax, y in zip(axes, ([100 * c["right"] for c in curve], [100 * c["strange"] for c in curve], [c["better right"] for c in curve])):
            ax.plot([200 * i for i in range(len(curve))], y, color=colour, lw=1.2, alpha=0.85, label=name if w is writers[0] else None)
for ax, title in zip(axes, ("right answers (%)", "strange answers (%)", "change of ln π, right answers")):
    ax.set(title=title, xlabel="step")
axes[0].set(ylim=(0, 101))
axes[1].set(ylim=(0, 101))
axes[2].axhline(0, color=GREY, lw=0.8, ls="--")
axes[1].legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1, 0.32))
save(fig, "training")

# ---------------------------------------------------------------- what one gets for the distance
fig, ax = plt.subplots(figsize=(6.6, 4), layout="constrained")
if "--film" in sys.argv:                                     # how many sums the reference gets right in 0, 1, ... 100 of 100 tries, all writers together
    text, device, counts = s.text, "cuda" if torch.cuda.is_available() else "cpu", np.zeros(101, int)
    torch.manual_seed(492)
    for w in range(5):
        reference, sums = text.load(w, device), text.problems(1000, 3, np.random.default_rng(481), test=True)
        right = np.zeros(1000, int)
        for _ in range(100):
            right += [text.is_right(q, a) for q, a in zip(sums, text.answers(text.write(reference, [text.question(q) for q in sums])))]
        counts += np.bincount(right, minlength=101)
    (here / "data/shares.json").write_text(json.dumps(counts.tolist()) + "\n")
counts, P = np.array(json.loads((here / "data/shares.json").read_text())), np.arange(101) / 100
line = []
for beta in np.geomspace(20, 0.1, 200):
    q = P * np.exp(2 / beta) / (P * np.exp(2 / beta) + 1 - P)
    line.append([(2 * q - beta * np.log(P * np.exp(2 / beta) + 1 - P)) / beta, q])
line = (np.array(line) @ counts / counts.sum()).T
P = P @ counts / counts.sum()
ax.plot(line[0], 100 * line[1], color=GREY, lw=1.4, label="the best policy, all β")
for way, colour, marker, name in (("once", ORANGE, "o", "DPO, pairs collected once"), ("rounds", BLUE, "o", "DPO, in six rounds"), ("ppo", GREY, "^", "PPO, chapter 48")):
    for i, beta in enumerate((1, 0.3, 0.1)):
        x, y = (found["ppo"][str(beta)]["distance"], found["ppo"][str(beta)]["right"]) if way == "ppo" else ([run(w, way, beta)[k] for w in writers] for k in ("distance", "right"))
        ax.plot(np.mean(x), 100 * np.mean(y), marker, color=colour, ms=7, ls="", label=name if i == 0 else None)
        ax.plot(x, 100 * np.array(y), marker, color=colour, ms=3, alpha=0.5, ls="")
        ax.annotate(f"{beta:g}", (np.mean(x), 100 * np.mean(y)), (-14, 7) if way == "ppo" else (6, -13), textcoords="offset points", color=colour, fontsize=9)
ax.set(xscale="log", xlim=(0.02, 40), ylim=(0, 108), xlabel="distance to the reference (nats)", ylabel="right answers (%)")
ax.axhline(100 * P, color=GREY, lw=0.8, ls="--")
ax.annotate("before", (0.021, 100 * P), (0, -11), textcoords="offset points", color=GREY, fontsize=9)
ax.legend(frameon=False, fontsize=9, loc="lower left")
save(fig, "distance")

# ---------------------------------------------------------------- film: how the two answers of each pair move
if "--film" in sys.argv:
    text, device = s.text, "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.5e9 / torch.cuda.get_device_properties(0).total_memory))   # the card is shared
    torch.manual_seed(49)
    rng, reference, film = np.random.default_rng(49), text.load(0, device), {}
    new = s.ask_raters(reference, 900, rng, test=True, device=device)
    asked = [tuple(int(n) for n in t.split("=")[0].split("+")) for t in text.decode(new[0])]
    good = [[text.is_right(q, a) for q, a in zip(asked, text.answers(x))] for x in new]
    kept = [i for i in range(900) if good[0][i] and not good[1][i]][:200]                  # a right answer against a wrong one
    new = [x[kept] for x in new]
    first, sums = [s.log_prob_all(reference, x) for x in new], text.problems(500, 3, rng, test=True)
    for rounds in (1, 6):
        writer, frames, better, worse = text.load(0, device), [], [], []
        for now in range(rounds):
            def watch(step):
                if step % 25 == 0 and (step or not now):
                    answers = text.answers(text.write(writer, [text.question(q) for q in sums], generator=torch.Generator(device).manual_seed(1)))
                    frames.append([step + now * 200, float(np.mean([text.is_right(q, a) for q, a in zip(sums, answers)])), *[(s.log_prob_all(writer, x) - f).cpu().numpy().astype(float).round(1).tolist() for x, f in zip(new, first)]])
            for pairs, more in zip((better, worse), s.ask_raters(writer, 30_000 // rounds, rng, device=device)):
                pairs.append(more)
            s.train(writer, torch.cat(better), torch.cat(worse), 0.1, 1200 // rounds, seed=now, reference=reference, watch=watch)
        film[rounds] = frames
    (here / "data/film.json").write_text(json.dumps(film) + "\n")

film = json.loads((here / "data/film.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9), dpi=100, layout="constrained")
writer = FFMpegWriter(fps=6, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
with writer.saving(fig, here / "media/pairs.mp4", dpi=100):
    for i in range(len(film["1"])):
        for ax, side, name in zip(axes, (film["1"], film["6"]), ("pairs collected once", "in six rounds")):
            step, right, better, worse = side[i]
            better, worse = np.clip(better, -39, 9), np.clip(worse, -39, 9)
            ax.clear()
            ax.fill_between([-40, 10], [0, 0], [-40, -40], color="#f3e8df", lw=0)
            ax.plot([-40, 10], [-40, 10], color=GREY, lw=0.8, ls="--")
            ax.scatter(worse, better, s=11, color=[BLUE if b >= 0 else ORANGE for b in better], alpha=0.7, lw=0)
            ax.set(xlim=(-40, 10), ylim=(-40, 10), xlabel="wrong answer, change of ln π", ylabel="right answer, change of ln π")
            ax.set_title(f"{name}, step {step}, {100 * right:.0f} % right", fontsize=12)
        for _ in range(14 if i == len(film["1"]) - 1 else 2 if i < 12 else 1):
            writer.grab_frame()
plt.close(fig)
