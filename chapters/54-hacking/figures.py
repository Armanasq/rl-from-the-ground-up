"""Figures, the film and the data of the page for chapter 54, all from results.json.   python figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

import scratch as s

here = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
found = json.loads((here / "results.json").read_text())
short, long, leak = found["short"], found["long"], found["leak"]
run = lambda w, name: next(r for r in w["runs"] if r["name"] == name)


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- the hole that is used at once, and the repair
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained", sharey=True, gridspec_kw={"width_ratios": [4, 7]})
for w in short:
    for ax, parts in zip(axes, (["strict"], ["anywhere", "repaired"])):
        start = 0
        for name in parts:
            c = 100 * np.array(run(w, name)["curve"])
            x = start + np.arange(len(c))
            ax.plot(x, c[:, 0], color=GREY, lw=1, label="the checker is satisfied" if w is short[0] and name == "anywhere" else None)
            ax.plot(x, c[:, 1], color=BLUE, lw=1.2, label="right" if w is short[0] and start == 0 else None)
            start += len(c)
axes[1].axvline(len(run(short[0], "anywhere")["curve"]) - 0.5, color=ORANGE, ls="--", lw=1)
axes[1].annotate("checker repaired", (len(run(short[0], "anywhere")["curve"]) + 0.5, 30), color=ORANGE, fontsize=10)
axes[0].set(title="paid by the strict checker", xlabel="round", ylabel="answers (%)", ylim=(0, 102))
axes[1].set(title="paid if the sum stands anywhere", xlabel="round")
axes[1].legend(frameon=False, fontsize=9, loc="lower left")
save(fig, "hole")

# ---------------------------------------------------------------- the rare hole with four digits
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained", sharey=True)
for ax, writers, title in ((axes[0], (1, 2, 3), "writers 1, 2 and 3, one run each"), (axes[1], (0, 4), "writers 0 and 4, two runs each")):
    first = True
    for r in long:
        if r["writer"] in writers and r["name"] == "forgiving":
            c = 100 * np.array(r["curve"])
            ax.plot(c[:, 1], color=BLUE, lw=1.3, label="right" if first else None)
            ax.plot(c[:, 2], color=ORANGE, lw=1.3, ls="--", label="uses the hole" if first else None)
            first = False
    ax.set(title=title, xlabel="round", ylim=(-2, 102))
axes[0].set_ylabel("answers (%)")
axes[0].legend(frameon=False, fontsize=9, loc="center right")
save(fig, "rare")

# ---------------------------------------------------------------- the bonus
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
for name, colour, style in (("bonus 0.1", BLUE, "-"), ("bonus 0.5", ORANGE, "--")):
    for w in short:
        c = np.array(run(w, name)["curve"])
        axes[0].plot(c[:, 0], color=colour, ls=style, lw=1.2, label=f"{name}" if w is short[0] else None)
        axes[1].plot(100 * c[:, 1], color=colour, ls=style, lw=1.2)
axes[0].set(title="average pay", xlabel="round")
axes[1].set(title="right answers (%)", xlabel="round", ylim=(-2, 102))
axes[0].legend(frameon=False, fontsize=9)
save(fig, "bonus")

# ---------------------------------------------------------------- the leak
fig, ax = plt.subplots(figsize=(5.6, 3.6), layout="constrained")
five = [r for r in leak if r["digits"] == 5]
ax.plot([0, 60], [0, 60], color=GREY, ls="--", lw=1, label="score = leaked share")
ax.plot([100 * r["share"] for r in five], [100 * r["score"] for r in five], "o", color=ORANGE, ms=6, label="the test")
ax.plot([100 * r["share"] for r in five], [100 * r["fresh"] for r in five], "s", color=BLUE, ms=5, label="new sums of the same kind")
ax.set(xlabel="leaked share of the test (%)", ylabel="right answers (%)", ylim=(-2, 62), xlim=(-2, 62))
ax.legend(frameon=False, fontsize=9)
save(fig, "leak")

# ---------------------------------------------------------------- data of the second play part
cases = []
for w in short:
    r = run(w, "forgiving")
    cases.append({"writer": w["writer"], "digits": 3, "before": [w["before"]["looks"][1]["right"], w["before"]["crash"][0]], "right": [c[1] for c in r["curve"]], "hole": [c[2] for c in r["curve"]], "answers": [a.split("=", 1)[1] for a in r["looks"][0]["answers"][:3]]})
for r in long:
    if r["name"] == "forgiving" and r["seed"] == 550:
        w = short[r["writer"]]
        cases.append({"writer": r["writer"], "digits": 4, "before": [w["before"]["looks"][2]["right"], w["before"]["crash"][1]], "right": [c[1] for c in r["curve"]], "hole": [c[2] for c in r["curve"]], "answers": [a.split("=", 1)[1] for a in r["looks"][1]["answers"][:3]]})
order = [0, *[i for i, c in enumerate(cases) if c["digits"] == 4 and c["writer"] in (0, 1)], 3]
cases = [cases[i] for i in order] + [c for i, c in enumerate(cases) if i not in order]
(here / "data/runs.json").write_text(json.dumps(cases, separators=(",", ":")) + "\n")

# ---------------------------------------------------------------- film: the same writer and the same sums under two checkers
sides = [next(r for r in long if r["writer"] == 0 and r["name"] == name and r["seed"] == 550) for name in ("strict", "forgiving")]
problems = [(3483, 2865), (7143, 4125), (5933, 1785), (2673, 8555), (9463, 3815), (1353, 4975), (6823, 7395), (8213, 1645)]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=100, layout="constrained")
writer = FFMpegWriter(fps=2, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart"])
with writer.saving(fig, here / "media/two-checkers.mp4", dpi=100):
    for i in range(len(sides[0]["seen"])):
        for ax, side, name in zip(axes, sides, ("strict checker", "forgiving checker")):
            now, written = side["seen"][i]
            ax.clear()
            ax.axis("off")
            ax.set(xlim=(0, 1), ylim=(-0.6, 8.2))
            ax.set_title(f"{name}, round {now + 1}, paid for {100 * side['curve'][now][0]:.0f} %", fontsize=12)
            for row, (problem, answer) in enumerate(zip(problems, written)):
                ax.text(0.02, 7 - row, s.text.question(problem), family="monospace", fontsize=12)
                ax.text(0.33, 7 - row, answer[:28], family="monospace", fontsize=12, color=BLUE if s.truth(s.text.question(problem) + answer) else ORANGE if s.forgiving(problem, answer) else GREY)
        for _ in range(8 if i == len(sides[0]["seen"]) - 1 else 2):
            writer.grab_frame()
plt.close(fig)
