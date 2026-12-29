"""Figures and the film of chapter 52, and the data of its interactive parts.   python figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

here = Path(__file__).parent
for folder in ("figures", "data", "media"):
    (here / folder).mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
found = json.loads((here / "results.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- for the page
page = next(x["page"] for x in found["ratios"] if x["page"])
(here / "data/ratios.json").write_text(json.dumps({steps: {k: [float(f"{x:.3g}") for x in v] for k, v in kept.items()} for steps, kept in page}) + "\n")

# ---------------------------------------------------------------- one tiny step
rows = found["tiny"][:5]
fig, ax = plt.subplots(figsize=(6.6, 3.9), layout="constrained")
for i, (answer, tokens, right, p, by_length, same) in enumerate(rows):
    ax.barh(-i + 0.19, by_length, 0.36, color=BLUE, label="each answer by its own length (GRPO)" if i == 0 else None)
    ax.barh(-i - 0.19, same, 0.36, color=ORANGE, label="all by the same number (Dr. GRPO)" if i == 0 else None)
ax.axvline(0, color=GREY, lw=0.8)
ax.set_yticks([-i for i in range(5)], [f"{'right' if r[2] else 'wrong'}, {r[1]} tokens   {r[0]}" for r in rows])
ax.set_xlabel("change of ln p, for one point more right answers")
fig.legend(frameon=False, fontsize=11, loc="outside upper center", ncols=1)
save(fig, "step")

# ---------------------------------------------------------------- the ratios
fig, axes = plt.subplots(2, 1, figsize=(5.6, 6.0), layout="constrained")
steps = [r["steps"] for r in found["ratios"][0]["rows"]]
for name, colour, style, words in (("none", GREY, ":", "no ratio (RLOO)"), ("token", BLUE, "-", "one for each token (GRPO)"), ("mean", ORANGE, "-", "geometric mean (GSPO)"), ("product", GREY, "--", "product")):
    angle = np.array([[r["slope"][name]["angle"] for r in w["rows"]] for w in found["ratios"]])
    axes[0].plot(steps, angle.mean(0), color=colour, ls=style, lw=1.9, marker="o", ms=3.5, label=words)
    if name != "none":
        spread = np.array([[r["scatter"][name] for r in w["rows"]] for w in found["ratios"]])
        axes[1].plot(steps, spread.mean(0), color=colour, ls=style, lw=1.9, marker="o", ms=3.5)
for ax, title in zip(axes, ("angle between the average slope and the true one", "scatter of the ratios")):
    ax.set(xscale="log", xlabel="steps with the same answers")
    ax.set_title(title, fontsize=11)
    ax.set_xticks(steps, [str(x) for x in steps])
    ax.minorticks_off()
axes[0].set_ylabel("degrees")
axes[1].set_yscale("log")
axes[1].set_yticks([0.03, 0.1, 0.3, 1], ["0.03", "0.1", "0.3", "1"])
axes[1].minorticks_off()
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, loc="outside lower center", ncols=2)
save(fig, "ratios")

# ---------------------------------------------------------------- the comparison
runs = [r for r in found["runs"] if r["seed"] in (20, 21)]
names = ["GRPO", "GSPO", "DAPO", "Dr. GRPO", "RLOO", "REINFORCE", "PPO"]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 4.0), layout="constrained", sharey=True)
for ax, title, value in zip(axes, ("right in %,\nafter 8192 answers", "right in %,\nafter 32 768 answers", "tokens in an answer"),
                            (lambda r: 100 * np.mean([x["right"] for x in r["marks"][0]["test"]]), lambda r: 100 * np.mean([x["right"] for x in r["marks"][-1]["test"]]), lambda r: np.mean([x["tokens"][1] for x in r["marks"][-1]["test"]]))):
    for i, name in enumerate(names):
        mine = [r for r in runs if r["name"] == name]
        for r in mine:
            ax.plot(value(r), -i + 0.09 * (r["writer"] - 2), ls="", marker="o", ms=3.4, color=ORANGE if r["writer"] in (0, 4) else BLUE, alpha=0.65)
        ax.plot([np.mean([value(r) for r in mine])] * 2, [-i - 0.33, -i + 0.33], color="black", lw=1.8)
    ax.set_title(title, fontsize=11)
axes[2].set_title("tokens in\na right answer", fontsize=11)
axes[0].set_yticks([-i for i in range(len(names))], names)
save(fig, "comparison")

# ---------------------------------------------------------------- the film
LABELS = ["the number alone, right", "all steps, right", "corrected, right", "one number, wrong", "several numbers, wrong"]
COLOURS = [BLUE, "#5b8fc0", "#a9c6e3", ORANGE, "#e0b48a"]
films = [(name, np.array(next(r["film"] for r in found["runs"] if r.get("film") and r["name"] == name))) for name in ("GRPO", "Dr. GRPO")]
fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.4), dpi=110)
writer = FFMpegWriter(fps=8, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26"])
with writer.saving(fig, here / "media/kinds.mp4", 110):
    for now in [1] * 6 + list(range(1, len(films[0][1]) + 1)) + [len(films[0][1])] * 14:
        for ax, (name, counts) in zip(axes, films):
            ax.clear()
            part = 100 * counts[:now] / counts[:now].sum(1, keepdims=True)
            under = np.zeros(now)
            for k in range(5):
                ax.bar(np.arange(now) + 1, part[:, k], width=1.0, bottom=under, color=COLOURS[k], label=LABELS[k])
                under += part[:, k]
            ax.set(xlim=(0.5, 64.5), ylim=(0, 100), yticks=[0, 50, 100])
            ax.set_ylabel(name + ", %")
        axes[1].set_xlabel("round")
        fig.legends.clear()
        fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper center", ncols=3)
        fig.subplots_adjust(left=0.1, right=0.98, bottom=0.12, top=0.86, hspace=0.25)
        writer.grab_frame()
plt.close(fig)
print("film:", round((here / "media/kinds.mp4").stat().st_size / 1e6, 2), "MB")
