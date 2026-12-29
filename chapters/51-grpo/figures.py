"""Figures and the film of chapter 51, and the data of its interactive parts.   python figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

import scratch as s

here = Path(__file__).parent
for folder in ("figures", "data", "media"):
    (here / folder).mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
found = json.loads((here / "results.json").read_text())
noise, runs = found["noise"], found["runs"]


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- for the page
rng, half = np.random.default_rng(3), 20
three, four = s.text.problems(2 * half, 3, rng), s.text.problems(half, 4, rng)                # as in measure_noise() of validate.py
page = {}
for kind, sums in (("three", three), ("mixed", three[:half] + four)):
    page[kind] = {"sums": [{"q": f"{a}+{b}", "p": round(p, 4)} for (a, b), p in zip(sums, noise[0][kind]["share"])], "noise": {g: round(v, 1) for g, v in noise[0][kind]["groups"]}}
(here / "data/groups.json").write_text(json.dumps(page) + "\n")

# ---------------------------------------------------------------- the noise
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), layout="constrained")
for ax, kind, title in zip(axes, ("three", "mixed"), ("three digits", "three and four digits")):
    n = noise[0][kind]
    g, v = np.array(n["groups"]).T
    ax.plot(g, v, color=BLUE, lw=2, marker="o", ms=4, label="groups")
    ax.axhline(n["batch"], color=ORANGE, lw=1.6, ls="--", label="one answer, average of the batch")
    ax.axhline(n["value"], color=GREY, lw=1.2, ls=":", label="one answer, exact share of the sum")
    ax.set(xscale="log", yscale="log", title=title, xlabel="answers for each sum")
    ax.set_xticks([2, 4, 8, 16, 32, 64, 128], ["2", "4", "8", "16", "32", "64", "128"])
    ticks = [50, 100, 200, 500, 1000] if kind == "three" else [200, 500, 1000, 2000]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
axes[0].set_ylabel("answers until noise = slope")
axes[0].legend(frameon=False, fontsize=10, loc="upper left")
save(fig, "noise")

# ---------------------------------------------------------------- training
of = lambda digits, name: np.array([r["marks"] for r in sorted(runs, key=lambda r: r["seed"]) if tuple(r["digits"]) == digits and r["name"] == name])
fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.6), layout="constrained")
for name, colour, style, words in (("grpo", BLUE, "-", "GRPO, groups of 8"), ("one", ORANGE, "-", "one answer, average of the batch"), ("critic", GREY, "--", "one answer, critic of chapter 48")):
    m = of((3, 4), name)
    for ax, column, rows in zip(axes, (1, 2, 2), ([0, 1, 2, 3, 4], [1, 2, 3], [0, 4])):
        ax.plot(m[0, :, 0], 100 * m[rows][:, :, column].T, color=colour, ls="", marker="o", ms=2.5, alpha=0.6)
        ax.plot(m[0, :, 0], 100 * m[rows][:, :, column].mean(0), color=colour, ls=style, lw=1.8, label=words)
for ax, title in zip(axes, ("three digits, all writers", "four digits, writers 1 to 3", "four digits, writers 0 and 4")):
    ax.set(xscale="log", title=title)
    ax.title.set_fontsize(11)
    ax.set_xticks([2048, 8192, 32768], ["2048", "8192", "32 768"])
    ax.minorticks_off()
axes[0].set_ylabel("right answers (%)")
axes[1].set_xlabel("answers written in the training")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, loc="outside lower center", ncols=3)
axes[2].set_ylim(0, None)
save(fig, "training")

# ---------------------------------------------------------------- the open model
path = here / "results.open.json"
if path.exists():
    data = json.loads(path.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3), layout="constrained")
    for ax, name, scale, title in zip(axes, ("right", "tokens"), (100, 1), ("right answers in the practice (%)", "tokens in an answer")):
        for run, colour, style in zip(data["runs"], (BLUE, ORANGE, GREY), ("-", "-", "--")):
            one = [scale * c[name] for c in run["curve"]]
            ax.plot(np.arange(len(one)) + 1, one, color=colour, ls=style, lw=1.4, label=f"training {run['seed'] + 1}")
        ax.set(title=title, xlabel="round", ylim=(0, None))
    axes[0].legend(frameon=False, fontsize=10, loc="lower right")
    save(fig, "open")

# ---------------------------------------------------------------- the film
pay = np.array(next(r["pay"] for r in runs if r["pay"]))                                        # round, sum, answer
fig = plt.figure(figsize=(7.2, 4.0), dpi=110)
ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
writer = FFMpegWriter(fps=8, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26"])
with writer.saving(fig, here / "media/groups.mp4", 110):
    for now in [0] * 8 + list(range(len(pay))) + [len(pay) - 1] * 12:
        ax.clear()
        ax.set(xlim=(0, 33), ylim=(-1.2, 19.4))
        ax.axis("off")
        for row, (name, part) in enumerate((("32 sums with three digits", pay[now][:32]), ("32 sums with four digits", pay[now][32:]))):
            base, mixed = 9.9 * (1 - row), (part.min(1) != part.max(1))
            ax.text(0.5, base + 8.5, f"{name}: {100 * part.mean():.0f} % right, {mixed.sum()} groups teach", fontsize=11, va="bottom")
            order = np.argsort(-part.sum(1), kind="stable")
            for x, q in enumerate(order):
                right = part[q].sum()
                ax.bar(0.9 + x, right, width=0.8, bottom=base, color=BLUE, alpha=1 if mixed[q] else 0.25)
                ax.bar(0.9 + x, 8 - right, width=0.8, bottom=base + right, color=ORANGE, alpha=1 if mixed[q] else 0.25)
        ax.text(32.4, -0.9, f"round {now + 1}", ha="right", fontsize=11)
        writer.grab_frame()
plt.close(fig)
print("film:", round((here / "media/groups.mp4").stat().st_size / 1e6, 2), "MB")
