"""Checks and experiments of chapter 58. Writes results.json, and data/parts.json for the page and the figures.

    python validate.py --smoke   # every step with few runs, under a minute
    python validate.py           # about fifteen minutes on one core
    python validate.py --second  # the repeated tuning study, about ten minutes, after the full run. --smoke works here too
    python validate.py --text    # only compares the numbers in index.qmd with the last results

Correctness, each against an answer that scratch.py did not produce
    learner      all parts on, and all off, against a plain loop with one run at a time
    old          without the new parts the learner is the Q-learning of chapter 57
    effects      four numbers by hand, and the main effects of the experiment against a least squares fit
    session      for even scores the best of B settings is at B / (B + 1); for pure noise the tuning score of 5 settings is 1.163 and the fresh score 0
    solutions    the exercise file accepts the solutions
Text
    text         the numbers typed in index.qmd are the computed ones, checked at the end of --second
Experiments
    all 16 combinations of four parts, on three tasks
    the score against the step size for two methods
    why the first two parts need each other: the same without slipping, and with ten times the moves
    the step parts once more with a first step size of 0.3 in place of 1, for exercise 6
    three methods tuned with budgets from 1 to 100 settings, scores while tuning and with fresh runs
    the same for two methods with more settings and new seeds, because the first study left a question undecided
"""
import json
import math
import random
import runpy
import sys
from pathlib import Path

import numpy as np

import exercise
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
s = runpy.run_path(str(here / "scratch.py"))
TASKS, train, scores, arrays = (s[k] for k in ("TASKS", "train", "scores", "arrays"))
RUNS = 60 if smoke else 1000                   # per combination
POOL, TUNE, FRESH = (40, 10, 10) if smoke else (1000, 10, 50)
BUDGETS = (1, 2, 3, 5, 10, 20, 50, 100)
results = {"runs": RUNS, "settings": POOL, "tuning runs": TUNE, "fresh runs": FRESH, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"58-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ================================================================ the numbers in the chapter
def typed(path):
    """Every sentence and table row below has to stand in index.qmd as the results give it."""
    r = json.loads(path.read_text())
    L, F, Y, why, curve = r["parts"]["landing"], r["parts"]["flat"], r["parts"]["yard"], r["why"], r["curve"]
    m, B, D = L["means"], r["second"]["budget"], r["second"]["budget"]["flexible minus constant"]
    sign = lambda v, d=2: f"{v:.{d}f}".replace("-", "−")
    plus = lambda v: "+" * (v > 0) + sign(v)
    row = lambda *cells: "| " + " | ".join(cells) + " |"
    best = {k: max(curve[k]["means"]) for k in ("constant", "falling")}
    at = lambda k, size: curve[k]["means"][curve["step sizes"].index(size)]
    top = lambda k: curve["step sizes"][curve[k]["means"].index(best[k])]
    says = [row(part, plus(L["added"][i]), sign(L["removed"][i]), plus(L["effects"][i])) for i, part in enumerate(s["PARTS"])]
    says += [row("small first step", sign(m["0010"], 3), sign(m["0110"], 3)), row("big first step", sign(m["1010"], 3), sign(m["1110"], 3)), f"the learner with all four scores {m['1111']:.2f}",
             f"the big step costs {m['0010'] - m['1010']:.2f} when the step size stays, and it brings {m['1110'] - m['0110']:.2f}", f"= {m['1110'] - m['0110'] - m['1010'] + m['0010']:.2f}$. Averaged over the other two parts it is {L['step x fall']:.2f}",
             f"In the flat the interaction is {F['step x fall']:.2f} and in the yard {Y['step x fall']:.2f}", f"It scores {F['means']['1110']:.2f}. Take away the falling step and {F['means']['1010']:.2f} is left"]
    says += [row(name, *(sign(v[k][0]) for k in ("0010", "1010", "0110", "1110"))) for name, v in why.items()]
    says += [f"best score of {best['constant']:.2f} at a step size of {top('constant'):.2f}", f"best score of {best['falling']:.2f} at {top('falling'):.2f}", *(row(str(size), f"{at('constant', size):.2f}", f"{at('falling', size):.2f}") for size in (.1, .8)), row("the best for each", *(f"{v:.2f}" for v in best.values())),
             *(row(name, *(f"{B[k][b][1]:.2f}" for b in ("1", "3", "10", "20", "100"))) for name, k in (("one setting", "constant"), ("three settings", "flexible"))),
             f"because {100 * r['second']['pool']['flexible']['share below 0.8']:.0f} % of its random settings score below 0.8, against {100 * r['second']['pool']['constant']['share below 0.8']:.0f} %", f"With 3 trials it is still {-D['3'][0]:.2f} behind", f"With 100 trials it is {D['100'][0]:.2f} ahead, and the 95 % interval of this difference goes from {D['100'][1]:.2f} to {D['100'][2]:.2f}",
             "the difference at 100 trials was {:.2f} with an interval from {} to {:.2f}".format(r["budget"]["flexible minus constant"]["100"][0], sign(r["budget"]["flexible minus constant"]["100"][1]), r["budget"]["flexible minus constant"]["100"][2]),
             f"with one setting had {B['constant']['100'][0]:.2f} in the tuning runs. In fresh runs it has {B['constant']['100'][1]:.2f}", f"tuning scores of the two winners are {B['constant']['100'][0]:.2f} and {B['flexible']['100'][0]:.2f}", f"a constant step reaches {best['constant']:.2f} at the best step size of @fig-curve, and a tuned one {B['constant']['100'][1]:.2f}",
             f"the two step parts reach {m['1101']:.2f}, against {m['1111']:.2f}", f"In the flat the same change costs {F['means']['1111'] - F['means']['1101']:.2f} and in the yard {Y['means']['1111'] - Y['means']['1101']:.2f}"]
    if "exercise 6" in r:
        says += ["scores {:.2f} when it stays and {:.2f} when it falls".format(*r["exercise 6"])]
    text = " ".join((here / "index.qmd").read_text().split())
    missing = [x for x in says if x not in text]
    check("text", "text", says and not missing, f"{len(says)} sentences and table rows with numbers stand in the chapter as computed" if not missing else "not in the chapter: " + " // ".join(missing))
    r["checks"] = [c for c in r["checks"] if c["kind"] != "text"] + results["checks"][-1:]
    path.write_text(json.dumps(r, indent=1) + "\n")



if "--text" in sys.argv:                       # only this check, on the results of the last full run
    typed(here / "results.json")
    raise SystemExit(not results["checks"][-1]["pass"])


# ================================================================ tuning with a budget, used by the full run and by --second
def tuning_study(methods, pool, tune, fresh, seed, page=False):
    """Random settings for each method, their tuning and fresh scores in the flat, and what a budget of B trials finds among them."""
    env, start, moves = TASKS["flat"]
    world, pools = arrays(env, start), {}
    for j, name in enumerate(methods):
        rng = np.random.default_rng([58, seed, j])
        chosen = s["draw_settings"](name, pool, rng)
        parts = [scores(world, train(world, moves, pool * k, rng, **{key: np.repeat(v, k) for key, v in chosen.items()})).reshape(pool, k).mean(1) for k in (tune, fresh)]
        pools[name] = {**chosen, "tuned": parts[0], "fresh": parts[1]}
        print(name, "done", flush=True)
    rng, sessions = np.random.default_rng([58, seed + 10]), 2000 if smoke else 20_000
    budget = {name: {str(B): [round(float(v), 4) for v in s["tuning_session"](p["tuned"], p["fresh"], B, rng, sessions)] for B in BUDGETS} for name, p in pools.items()}
    others, again = [name for name in methods if name != "constant"], {B: [] for B in BUDGETS}
    for _ in range(20 if smoke else 400):                                 # other draws of the settings from the same ranges, imitated by a bootstrap
        pick = {name: rng.integers(pool, size=pool) for name in pools}
        for B in BUDGETS:
            m = {name: s["tuning_session"](p["tuned"][pick[name]], p["fresh"][pick[name]], B, rng, 2000)[1] for name, p in pools.items()}
            again[B].append([m[name] - m["constant"] for name in others])
    for k, name in enumerate(others):
        budget[f"{name} minus constant"] = {str(B): [round(budget[name][str(B)][1] - budget["constant"][str(B)][1], 4), *(round(float(v), 4) for v in np.percentile(np.array(again[B])[:, k], [2.5, 97.5]))] for B in BUDGETS}
    study = {"settings": pool, "tuning runs": tune, "fresh runs": fresh, "budget": budget, "pool": {name: {"median fresh": round(float(np.median(p["fresh"])), 3), "share below 0.8": round(float((p["fresh"] < .8).mean()), 3)} for name, p in pools.items()}}
    print(json.dumps(study), flush=True)
    if page:
        data = {"parts": results["parts"]["landing"]["means"], "pools": {name: {k: [round(float(v), 3) for v in p[k]] for k in ("alpha", "tuned", "fresh")} for name, p in pools.items()}}
        (here / "data/parts.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    return study


# The full run left open whether three settings beat one at a budget of 100: 0.021, from -0.009 to 0.044. The error of 0.0135 comes from
# the draw of the 1000 settings. It counts as a pilot. With 4000 settings the error should be 0.0067, so a difference of 0.019 is found
# with 80 %. New seeds, the old settings are not counted, and there is no third study whatever comes out.
if "--second" in sys.argv:
    out = here / ("results.smoke.json" if smoke else "results.json")
    old = json.loads(out.read_text())
    results["parts"] = old["parts"]
    says = "with 4000 new settings per method: the constant step beats three settings at a budget of 2 and loses at 100, both with intervals that do not contain 0"
    study = tuning_study(("constant", "flexible"), 40 if smoke else 4000, 10, 20, 60, page=not smoke)
    d = study["budget"]["flexible minus constant"]
    check("prediction", "second", d["2"][2] < 0 < d["100"][1], f"{says}. Three settings minus constant {d['2']} and {d['100']}, with 95 % intervals")
    old["second"], old["predictions"]["second"] = study, says
    old["checks"] = [c for c in old["checks"] if c["id"] != "58-second"] + results["checks"]
    out.write_text(json.dumps(old, indent=1) + "\n")
    if not smoke:
        typed(out)
    raise SystemExit

# ================================================================ correctness
def plain(env, start, moves, rng, alpha, fall, epsilon, expected, gamma=0.95):
    """The learner of the chapter without arrays, one run."""
    rooms, acts = list(env.rooms), ["up", "down", "left", "right"]
    q, visits = {(r, a): 0.0 for r in rooms for a in acts}, dict.fromkeys(((r, a) for r in rooms for a in acts), 0)
    law = {(r, a): (list(env.table(r, a)), list(env.table(r, a).values())) for r in rooms for a in acts}
    room = start
    for _ in range(moves):
        row = [q[room, a] for a in acts]
        a = rng.choice(acts) if rng.random() < epsilon else rng.choice([a for a, v in zip(acts, row) if v == max(row)])
        new, reward = rng.choices(*law[room, a])[0]
        value = 0
        if new in rooms:
            after = [q[new, b] for b in acts]
            value = sum(v * (epsilon / 4 + (1 - epsilon) * (i == after.index(max(after)))) for i, v in enumerate(after)) if expected else max(after)
        visits[room, a] += 1
        q[room, a] += alpha / visits[room, a] ** fall * (reward + gamma * value - q[room, a])
        room = new if new in rooms else start
    return np.array([[q[r, a] for a in acts] for r in rooms])


env, start, moves = TASKS["landing"]
world, n, rows, ok = arrays(env, start), 60 if smoke else 600, [], True
assert s["before"]["MOVES"] == ["up", "down", "left", "right"]
for on in ((0, 0, 0, 0), (1, 1, 1, 1), (1, 1, 0, 0), (1, 0, 1, 1)):
    choice, rng = s["settings"](on), random.Random(1)
    one = scores(world, np.array([plain(env, start, moves, rng, **choice) for _ in range(n)]))
    many = scores(world, train(world, moves, 5 * n, np.random.default_rng(2), **choice))
    gap = (one.mean() - many.mean()) / math.sqrt(one.var() / n + many.var() / 5 / n)
    ok &= abs(gap) < 3.3
    rows.append(f"{on}: {one.mean():.3f} and {many.mean():.3f}, {gap:.1f} standard errors")
check("correctness", "learner", ok, "landing, plain loop and side by side: " + "; ".join(rows) + "; limit 3.3")

rng = np.random.default_rng(580)
a, b = scores(world, train(world, moves, 5 * n, rng, alpha=.5)), scores(world, s["before"]["train"](world, moves, 5 * n, "q-learning", rng))
gap = (a.mean() - b.mean()) / math.sqrt((a.var() + b.var()) / 5 / n)
check("correctness", "old", abs(gap) < 3.3, f"step size 0.5: {a.mean():.3f}, chapter 57 {b.mean():.3f}, {gap:.1f} standard errors apart, limit 3.3")

small = {(0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 8}
hand = [float(s["effect"](small, 0)), float(s["effect"](small, 1)), float(s["interaction"](small, 0, 1)), float(s["interaction"](small, 1, 0))]
cells = {on: x.mean() for on, x in s["factorial"]("landing", 20, rng).items()}
code = np.array([[1, *(np.array(on) - .5)] for on in cells])
fit = np.linalg.lstsq(np.column_stack([code, code[:, 1] * code[:, 2]]), np.array(list(cells.values())), rcond=None)[0]
own = [s["effect"](cells, i) for i in range(4)] + [s["interaction"](cells, 0, 1)]
worst = float(np.abs(fit[1:] - own).max())
check("correctness", "effects", hand == [4, 3, 4, 4] and worst < 1e-9, f"scores 1, 2, 3, 8: effects 4 and 3, interaction 4; largest difference from a least squares fit {worst:.1e}")

even = (np.arange(1000) + .5) / 1000
got = [s["tuning_session"](even, even, B, rng, 20_000)[1] for B in (1, 4, 19)]
noise, truth = rng.normal(size=100_000), rng.normal(size=100_000)
luck = s["tuning_session"](noise, truth, 5, rng, 40_000)
check("correctness", "session", max(abs(g - w) for g, w in zip(got, (.5, .8, .95))) < .01 and abs(luck[0] - 1.163) < .02 and abs(luck[1]) < .02,
      f"even scores, budgets 1, 4, 19: {[round(float(g), 3) for g in got]}, exact 0.5, 0.8, 0.95; pure noise, budget 5: tuning score {luck[0]:.3f}, exact 1.163, fresh score {luck[1]:.3f}, exact 0")
problems = exercise.grade(solutions)
check("correctness", "solutions", not problems, "the exercise file accepts the solutions" if not problems else "; ".join(problems))
if any(not c["pass"] for c in results["checks"]):
    raise SystemExit("a correctness check failed, no experiment is run")

# ================================================================ predictions, written before the full run
# From 200 runs per combination in the landing and 40 to 300 runs of single settings in the other tasks. With 1000 runs and a spread
# of at most 0.6 the standard error of a difference is below 0.03, so 0.08 is found with 80 %.
predictions = {
    "alone": "in the landing, next to exploration, the big step alone and the falling step alone both lower the score, and both together raise it above 0.9",
    "average": "in the landing the main effect of the falling step is below 0.05, although the full learner loses more than 0.5 without it",
    "elsewhere": "the two step parts also have an interaction above 0.1 in the flat and in the yard",
    "idle": "the expected target changes the score of the full learner by less than 0.05 in all three tasks",
    "noise": "without slipping the big step alone scores above 0.9 in the landing",
    "turn": "in the flat the constant step beats the method with three settings at a budget of 2, and loses at 100, both with intervals that do not contain 0",
    "flattery": "with 100 settings the tuning score of each method is too high by more than the difference between the constant step and the method with three settings",
}
# The turn was predicted after a first version of this experiment, with 400 settings, 5 tuning runs and only the methods "constant" and
# "falling". It could not separate these two from 10 settings on (falling minus constant at 50: 0.011, from -0.007 to 0.034).
results["predictions"] = predictions

# ================================================================ all combinations
full, tables = (1, 1, 1, 1), {}
for i, task in enumerate(("landing", "flat", "yard")):
    cells = s["factorial"](task, RUNS, np.random.default_rng([58, i]))
    m = {on: float(x.mean()) for on, x in cells.items()}
    tables[task] = {"means": {"".join(map(str, on)): round(v, 4) for on, v in m.items()}, "errors": {"".join(map(str, on)): round(float(x.std(ddof=1)) / math.sqrt(RUNS), 4) for on, x in cells.items()},
                    "effects": [round(float(s["effect"](m, k)), 4) for k in range(4)], "removed": [round(m[full] - m[full[:k] + (0,) + full[k + 1:]], 4) for k in range(4)],
                    "added": [round(m[tuple(int(j == k) for j in range(4))] - m[0, 0, 0, 0], 4) for k in range(4)], "step x fall": round(float(s["interaction"](m, 0, 1)), 4),
                    "all pairs": {f"{a}{b}": round(float(s["interaction"](m, a, b)), 4) for a in range(4) for b in range(a + 1, 4)}}
    print(task, json.dumps(tables[task]), flush=True)
results["parts"] = tables

# why the two step parts need each other: take away the noise, or give more time
rows, why = ["xxxxxxx", "......c", "......."], {}
for name, slip, moves in (("as before", 0.2, 1000), ("no slipping", 0.0, 1000), ("ten times the moves", 0.2, 10_000)):
    world = arrays(s["before"]["Grid"](rows, slip=slip), (1, 0))
    why[name] = {}
    for j, on in enumerate(((0, 0, 1, 0), (1, 0, 1, 0), (0, 1, 1, 0), (1, 1, 1, 0))):
        x = scores(world, train(world, moves, RUNS // 2, np.random.default_rng([58, 5, j, moves, int(10 * slip)]), **s["settings"](on)))
        why[name]["".join(map(str, on))] = [round(float(x.mean()), 4), round(float(x.std(ddof=1)) / math.sqrt(len(x)), 4)]
results["why"] = why
print(json.dumps(why), flush=True)

# exercise 6: another value for "big"
world = arrays(TASKS["landing"][0], TASKS["landing"][1])
results["exercise 6"] = [round(float(scores(world, train(world, 1000, RUNS, np.random.default_rng([58, 6, j]), alpha=0.3, fall=fall)).mean()), 3) for j, fall in enumerate((0, .5))]
print("first step 0.3, stays and falls:", results["exercise 6"], flush=True)

# ================================================================ the score against the step size
env, start, moves = TASKS["flat"]
world, grid = arrays(env, start), [round(.0125 * 2 ** (k / 2), 4) for k in range(15)]
curve = {}
for j, (name, fall) in enumerate((("constant", 0.0), ("falling", 0.5))):
    x = scores(world, train(world, moves, len(grid) * RUNS, np.random.default_rng([58, 10, j]), alpha=np.repeat(grid, RUNS), fall=fall)).reshape(len(grid), -1)
    curve[name] = {"means": [round(float(v), 4) for v in x.mean(1)], "errors": [round(float(v), 4) for v in x.std(1, ddof=1) / math.sqrt(x.shape[1])]}
results["curve"] = {"step sizes": grid, **curve}
print(json.dumps(results["curve"]), flush=True)

# ================================================================ tuning with a budget
first = tuning_study(s["METHODS"], POOL, TUNE, FRESH, 20)
results["budget"], results["pool"] = first["budget"], first["pool"]

# ================================================================ what came of the predictions
budget = first["budget"]
m, d = tables["landing"]["means"], budget["flexible minus constant"]
check("prediction", "alone", m["1010"] < m["0010"] and m["0110"] < m["0010"] and m["1110"] > .9, f"{predictions['alone']}. Measured {m['0010']} without both, {m['1010']} and {m['0110']} with one, {m['1110']} with both")
check("prediction", "average", abs(tables["landing"]["effects"][1]) < .05 and tables["landing"]["removed"][1] > .5, f"{predictions['average']}. Measured {tables['landing']['effects'][1]} and {tables['landing']['removed'][1]}")
check("prediction", "elsewhere", min(tables[t]["step x fall"] for t in ("flat", "yard")) > .1, f"{predictions['elsewhere']}. Measured {tables['flat']['step x fall']} and {tables['yard']['step x fall']}")
check("prediction", "idle", max(abs(t["removed"][3]) for t in tables.values()) < .05, f"{predictions['idle']}. Measured {[t['removed'][3] for t in tables.values()]}")
check("prediction", "noise", why["no slipping"]["1010"][0] > .9, f"{predictions['noise']}. Measured {why['no slipping']['1010']}")
check("prediction", "turn", d["2"][2] < 0 < d["100"][1], f"{predictions['turn']}. Three settings minus constant {d['2']} and {d['100']}, with 95 % intervals")
high = {name: budget[name]["100"][0] - budget[name]["100"][1] for name in s["METHODS"]}
check("prediction", "flattery", min(high.values()) > abs(d["100"][0]), f"{predictions['flattery']}. Too high by {', '.join(f'{v:.3f}' for v in high.values())}, difference {d['100'][0]}")

out = here / ("results.smoke.json" if smoke else "results.json")
out.write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
