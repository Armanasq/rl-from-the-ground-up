"""Figures and the film of chapter 38. validate.py has to run before, it writes results.json and data/value.json.   python figures.py [--no-film]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

import scratch as s

here, m34 = Path(__file__).parent, s.models
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "rl"})
BLUE, ORANGE, GREY = "#1c4f80", "#b0601a", "#636363"
r = json.loads((here / "results.json").read_text())


def save(fig, name):
    fig.savefig(here / f"figures/{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def lines(ax, table, style):
    """table[name][length] = [mean, standard error, ...]"""
    for name, (colour, dash, text) in style.items():
        x = [int(k) for k in table[name]]
        y, e = np.array([v[:2] for v in table[name].values()]).T
        ax.errorbar(x, y, 2 * e, color=colour, ls=dash, marker="o", ms=4, lw=2, capsize=3, label=text)


# ---------------------------------------------------------------- random worlds
fig, ax = plt.subplots(figsize=(6.6, 3.8), layout="constrained")
percent = {name: {H: [100 * v[0], 100 * v[1]] for H, v in d.items()} for name, d in r["worlds"].items()}
lines(ax, percent, {"nothing": (GREY, "--", "no value"), "1.0": (ORANGE, "-", "error 100 %"), "0.3": (ORANGE, "--", "error 30 %"), "0.1": (BLUE, "-", "error 10 %")})
ax.set(xlabel="moves in a plan", ylabel="lost, % of the best value", xticks=[1, 2, 3, 5, 8, 12], ylim=(0, None))
ax.legend(frameon=False, title="value at the end of the plan")
save(fig, "worlds")

# ---------------------------------------------------------------- the pendulum
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained", sharey=True)
discounted = lambda part: {name: {x: v[2:] for x, v in row.items()} for name, row in r[part].items()}
lines(axes[0], discounted("swing"), {"right": (BLUE, "-", "right value"), "wrong 30": (ORANGE, "-", "wrong by up to 30"), "wrong 60": (ORANGE, "--", "wrong by up to 60"), "nothing": (GREY, "--", "no value")})
axes[0].set(xscale="log", xlabel="moves in a plan", ylabel="discounted sum of rewards", xticks=[1, 2, 3, 5, 10, 20], xticklabels=["1", "2", "3", "5", "10", "20"], ylim=(-340, -175))
axes[0].minorticks_off()
axes[0].legend(frameon=False, loc="lower right")
lines(axes[1], {k: {100 * float(g): v for g, v in d.items()} for k, d in discounted("gravity").items()},
      {"20 moves": (GREY, "--", "20 moves, no value"), "5 moves, right value": (BLUE, "-", "5 moves, value of the world"), "5 moves, own value": (ORANGE, "--", "5 moves, value of the model")})
axes[1].set(xlabel="gravity in the model, % of the real one")
axes[1].legend(frameon=False, loc="lower center")
for ax in axes:
    ax.axhline(r["hanging"][0], color="black", lw=0.8, ls=":")
save(fig, "swing")

# ---------------------------------------------------------------- learned models
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained", sharey=True, width_ratios=[1.5, 1])
learn = r["learn"]
for how, way, colour, dash, text in (("physics", "plan", GREY, "-", "learned physics, 20 moves"), ("plan", "plan", BLUE, "-", "learned $z$ and value, 5 moves"),
                                     ("plan", "policy", BLUE, ":", "the policy of these robots"), ("policy", "policy", ORANGE, "--", "same networks, never plan"), ("sac", "policy", ORANGE, "-", "SAC")):
    y = np.array(learn[how]["tests"][way])
    mean, error = y.mean(1), y.std(1, ddof=1) / y.shape[1] ** 0.5
    axes[0].plot(learn[how]["moves"], mean, color=colour, ls=dash, lw=2, label=text)
    axes[0].fill_between(learn[how]["moves"], mean - 2 * error, mean + 2 * error, color=colour, alpha=0.12, lw=0)
axes[0].set(xlabel="real moves", ylabel="return")
axes[0].legend(frameon=False, loc="lower right", fontsize=9.5)
rows = {way: {H: [np.mean(v), np.std(v, ddof=1) / len(v) ** 0.5] for H, v in d.items()} for way, d in learn["plan"]["lengths"].items()}
lines(axes[1], rows, {"plan": (BLUE, "-", "with the learned value"), "plan without value": (GREY, "--", "without")})
axes[1].set(xscale="log", xlabel="moves in a plan", xticks=[1, 2, 3, 5, 10, 20], xticklabels=["1", "2", "3", "5", "10", "20"])
axes[1].minorticks_off()
axes[1].legend(frameon=False, loc="lower right")
save(fig, "learn")

# ---------------------------------------------------------------- the film
if "--no-film" in sys.argv:
    sys.exit()
grid = s.best_value(m34["pendulum"], 0.97)


def follow(length, value):
    rng, state, mean, path = np.random.default_rng(0), m34["HANGING"], np.zeros((length, 1)), []
    for _ in range(200):
        score = lambda plans: s.imagine_on(m34["pendulum"], m34["pendulum_reward"], value, state, plans, 0.97)
        mean = m34["cem"](score, length, 1, 2, rng, start=mean)
        ahead = [state]
        for torque in mean:
            ahead.append(m34["pendulum"](ahead[-1][None], torque[None])[0])
        path.append((np.array(ahead)[:, 0], m34["pendulum_reward"](state[None], mean[:1])[0]))
        state, mean = ahead[1], np.concatenate([mean[1:], np.zeros((1, 1))])
    return path


zero = lambda states: np.zeros(len(states))
films = [("5 moves, no value", GREY, follow(5, zero)), ("5 moves and the value", BLUE, follow(5, grid)), ("20 moves, no value", ORANGE, follow(20, zero))]
fig, axes = plt.subplots(1, 3, figsize=(9, 3.6), layout="constrained")
parts = []
for ax, (title, colour, path) in zip(axes, films):
    ax.set(xlim=(-1.25, 1.25), ylim=(-1.45, 1.25), aspect="equal", title=title)
    ax.axis("off")
    ax.plot(0, 0, "o", color="black", ms=5)
    parts.append((ax.plot([], [], color=colour, lw=6, solid_capstyle="round")[0], ax.plot([], [], ".", color=colour, ms=5, alpha=0.6)[0], ax.text(0, -1.42, "", ha="center")))
film = FFMpegWriter(fps=20, codec="h264", extra_args=["-pix_fmt", "yuv420p", "-crf", "28", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"], metadata={"title": "Three planners and one pendulum"})
with film.saving(fig, here / "media/planners.mp4", dpi=110):
    for t in range(200):
        for (rod, ends, paid), (_, _, path) in zip(parts, films):
            angles = path[t][0]
            rod.set_data([0, np.sin(angles[0])], [0, np.cos(angles[0])])
            ends.set_data(np.sin(angles[1:]) * 1.12, np.cos(angles[1:]) * 1.12)
            paid.set_text(f"rewards so far {sum(p[1] for p in path[:t + 1]):.0f}")
        film.grab_frame()
plt.close(fig)
