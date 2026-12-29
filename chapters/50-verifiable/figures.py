"""Figures and the film of chapter 50, and the data of its interactive parts.   python figures.py [--film]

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
for folder in ("figures", "data", "media"):
    (here / folder).mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
found = json.loads((here / "results.json").read_text())
writers, rare = found["writers"], found["rare"]


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- for the page
exact = np.array([w["exact"] for w in writers])
hard = np.array([h[2] for h in found["hard"]])
page = {"three": [{"q": f"{a}+{b}", "p": round(p, 4)} for (a, b, _), p in zip(found["easy"], exact[0])], "four": [{"q": f"{h[0]}+{h[1]}", "p": round(h[2], 5)} for h in found["hard"]]}
(here / "data/tries.json").write_text(json.dumps(page) + "\n")
steps = lambda rows: [r for r in rows if s.right_end((r[0], r[1]), r[2]) and r[2].count(",") >= 2]
wrong = lambda rows: float(np.mean([not s.every_step((r[0], r[1]), r[2]) for r in rows]))
trained, before = steps(writers[0]["runs"]["end"]["written"]), [r for w in writers for r in steps(w["before"]["written"])]
(here / "data/ways.json").write_text(json.dumps({"answers": trained[:80], "wrong": wrong(trained), "before": wrong(before)}) + "\n")
print(f"with three or more numbers: {len(trained)} right answers, {wrong(trained):.3f} with a wrong step; before the training {len(before)} and {wrong(before):.3f}")

# ---------------------------------------------------------------- one of many answers
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), layout="constrained")
best = np.array([w["best"] for w in writers])
n, ax = best[0, :, 0], axes[0]
for column, colour, name in ((1, BLUE, "a program that knows"), (2, ORANGE, "the judge of chapter 47"), (3, GREY, "a vote")):
    ax.plot(n, 100 * best[:, :, column].T, color=colour, lw=0.8, alpha=0.5)
    ax.plot(n, 100 * best[:, :, column].mean(0), color=colour, lw=2, label=name)
ax.set(xscale="log", ylim=(0, 102), title="three digits, five writers", xlabel="answers for each sum", ylabel="sums answered correctly (%)")
ax.set_xticks([1, 4, 16, 64, 256, 1024], ["1", "4", "16", "64", "256", "1024"])
ax.minorticks_off()
ax.legend(frameon=False, fontsize=10, loc="lower left", title="who chooses", alignment="left")
ax, m = axes[1], np.unique(np.logspace(0, 3.4, 60).round())
ax.plot(m, [100 * np.mean(s.best_of(hard, k)) for k in m], color=BLUE, lw=2, label="the 100 sums as they are")
ax.plot(m, 100 * s.best_of(hard.mean(), m), color=GREY, lw=1.4, ls="--", label="if all were equally hard")
ax.axhline(99, color=GREY, lw=0.8, ls=":")
ax.set(xscale="log", ylim=(0, 102), title="four digits, writer 0", xlabel="answers for each sum")
ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
ax.minorticks_off()
ax.legend(frameon=False, fontsize=10, loc="lower right", bbox_to_anchor=(1, 0.08))
save(fig, "best")

# ---------------------------------------------------------------- training
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), layout="constrained")
for name, colour, style, words in (("end", ORANGE, "-", "REINFORCE, paid for the end"), ("copying", GREY, "-", "copying new right answers"), ("once", GREY, ":", "copying old right answers"), ("steps", BLUE, "-", "REINFORCE, paid for every step")):
    marks = np.array([w["runs"][name]["marks"] for w in writers])
    for ax, column in zip(axes, (1, 2)):
        ax.plot(marks[0, :, 0], 100 * marks[:, :, column].T, color=colour, ls="", marker="o", ms=2.5, alpha=0.6)
        ax.plot(marks[0, :, 0], 100 * marks[:, :, column].mean(0), color=colour, ls=style, lw=1.8, label=words)
for ax, title in zip(axes, ("right end (%)", "right end, but a wrong number on the way (%)")):
    ax.set(xscale="log", title=title, xlabel="answers written in the training")
    ax.set_xticks([2048, 4096, 8192, 16384, 32768, 65536], ["2048", "4096", "8192", "16 384", "32 768", "65 536"], fontsize=9)
    ax.minorticks_off()
axes[0].legend(frameon=False, fontsize=10, loc="lower right")
axes[1].set(ylim=(-1, None))
save(fig, "training")

# ---------------------------------------------------------------- the hard sums
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.2), layout="constrained", sharey=True)
smooth = lambda c: np.convolve(c, np.ones(8) / 8, "valid")
for ax, number in zip(axes, (0, 4)):
    for kind, colour, name in (("end", BLUE, "paid for the end"), ("parts", ORANGE, "paid for the parts"), ("parts, then end", GREY, "first for the parts, then for the end")):
        for i, d in enumerate(d for d in rare if d["writer"] == number and d["kind"] == kind):
            ax.plot(512 * np.arange(8, len(d["curve"]) + 1) / 1000, 100 * smooth(d["curve"]), color=colour, lw=1.3, label=None if i else name)
            ax.plot([512 * len(d["curve"]) / 1000 + 3], [100 * d["right"]], marker="o", ms=5, color=colour, clip_on=False)
    ax.set(title=f"writer {number}", xlabel="answers written, in thousands", ylim=(0, 82))
axes[0].set(ylabel="pay for an answer (%)")
axes[1].legend(frameon=False, fontsize=10, loc="center right", bbox_to_anchor=(1, 0.55))
save(fig, "hard")

# ---------------------------------------------------------------- film: the same eight sums, paid for the end and for every step
if "--film" in sys.argv:
    text, device = s.text, "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.2e9 / torch.cuda.get_device_properties(0).total_memory))   # the card is shared
    shown, film = text.problems(8, 3, np.random.default_rng(11), test=True), {}
    for name, check in (("end", s.right_end), ("steps", s.every_step)):
        writer, frames = text.load(0, device), []

        def watch(now, pay):
            if now % 3 == 1:
                frames.append([now - 1, text.answers(text.write(writer, [text.question(q) for q in shown], generator=torch.Generator(device).manual_seed(now // 12)))])
        s.practise(writer, s.reward_of(check), 128, seed=0, watch=watch)
        film[name] = frames
    (here / "data/film.json").write_text(json.dumps({"problems": shown, "frames": film}) + "\n")

film = json.loads((here / "data/film.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=100, layout="constrained")
tape = FFMpegWriter(fps=5, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
with tape.saving(fig, here / "media/two-rewards.mp4", dpi=100):
    for i in range(len(film["frames"]["end"])):
        for ax, side, name in zip(axes, ("end", "steps"), ("paid for the right end", "paid for every right step")):
            now, written = film["frames"][side][i]
            ax.clear()
            ax.axis("off")
            ax.set(xlim=(0, 1), ylim=(-0.6, 8.2))
            ax.set_title(f"{name}, step {now}", fontsize=12)
            for row, (problem, answer) in enumerate(zip(film["problems"], written)):
                ax.text(0.02, 7 - row, s.text.question(problem), family="monospace", fontsize=13)
                goals, place = s.numbers(s.text.worked(*problem)), 0.33
                for k, number in enumerate(answer[:26].rstrip(".").split(",")):
                    ax.text(place, 7 - row, number, family="monospace", fontsize=13, color=BLUE if number in goals else ORANGE)
                    place += 0.0262 * (len(number) + 1)
        for _ in range(14 if i == len(film["frames"]["end"]) - 1 else 2):
            tape.grab_frame()
plt.close(fig)
