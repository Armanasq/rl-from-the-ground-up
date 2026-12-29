"""Checks and experiments of chapter 57. Writes results.json, and data/runs.json for the page and the figures.

    python validate.py --smoke   # every step with few runs, under a minute
    python validate.py           # about twelve minutes on one core
    python validate.py --text    # only compares the numbers in index.qmd with the last results

Correctness, each against an answer that scratch.py did not produce
    multipliers   the t multipliers printed in Patterson et al. (2024, p. 11), and t values with their p-values in Henderson et al. (2018, p. 24)
    worlds        value of the random and of the best policy: the arrays against the dictionaries of chapter 07
    learner       the runs side by side against a plain loop with one run at a time, and one update by hand
    exact-boot    coverage of the bootstrap for normal numbers: 1/2 for 2 runs and 3/4 for 3 runs by counting, 5 runs by trying all 3125 resamples
    exact-t       coverage of the t interval for normal numbers is 0.95 for any number of runs
    averages      mean, median, IQM, profile, chance of a win: small cases by hand
    best-of-k     the expected maximum of k uniform numbers is k / (k + 1)
    family        the chance of a false find among 10 comparisons with one baseline, against an integral
    zero-width    the share of samples in which all runs are equal is a sum of powers
    solutions     the exercise file accepts the solutions
Text
    text          the numbers typed in index.qmd are the computed ones
Experiments
    coverage of t interval and bootstrap for 3, 5, 10 and 30 runs, on normal numbers and on 12 populations of 10 000 runs each
    coverage of the stratified bootstrap for mean, median and IQM of six tasks
    which learner looks better under which average, best of k, many comparisons
"""
import contextlib
import io
import json
import math
import random
import runpy
import sys
import time
from pathlib import Path

import numpy as np

import exercise
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
s = runpy.run_path(str(here / "scratch.py"))
mean, median, iqm, bootstrap, t_interval = (s[k] for k in ("mean", "median", "iqm", "bootstrap", "t_interval"))
RUNS = 300 if smoke else 10_000               # the size of a population
TRIES = 300 if smoke else 5000                # invented experiments per coverage number
TABLES = 40 if smoke else 2000                # the same for the table of six tasks
B = 400 if smoke else 2000                    # resamples of one bootstrap
NS = (3, 5, 10, 30)
results = {"runs": RUNS, "tries": TRIES, "tables": TABLES, "resamples": B, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"57-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ================================================================ the numbers in the chapter
def typed(path):
    """Every sentence and table row below has to stand in index.qmd as the results give it."""
    r = json.loads(path.read_text())
    pop, cov, st, name = r["populations"], r["coverage"], r["stratified"], {"q-learning": "Q-learning", "sarsa": "Sarsa"}
    pc = lambda v, d=0: f"{100 * v:.{d}f}"
    row = lambda *cells: "| " + " | ".join(cells) + " |"
    says = [row("normal numbers", *(pc(v) for n, v in r["normal"]["t"].items() if n != "2"))]
    says += [row(f"{k.split(', ')[0]}, {name[k.split(', ')[1]]}", *(pc(v) for v in c["t"].values())) for k, c in cov.items()]
    says += [row(f"{name[k]}, {a if a != 'iqm' else 'IQM'}", *(pc(v) for v in st[k][a].values())) for k in name for a in ("mean", "median", "iqm")]
    says += [row(f"{name[b[:10].strip()]}, {b[11:17].strip().replace('iqm', 'IQM')}", b[18:23], f"{b[29:34]} to {b[38:43]}", f"{st[b[:10].strip()]['truth'][('mean', 'median', 'iqm').index(b[11:17].strip())]:.3f}") for b in r["example"][3:9]]
    says += [row(f"step size {a}", *(f"{v:.2f}" for v in r["turn"][k]), pc(pop[f"flat, {k}"]["below half"], 1)) for a, k in ((0.2, "q-learning 0.2"), (0.5, "q-learning"))]
    says += [row(name[k], *(f"{v:.2f}" for v in r["best"][k].values())) for k in name]
    says += [row(str(k), pc(1 - .95 ** k), pc(r["family normal"][f"{k} copies"]["plain"]), pc(r["family normal"][f"{k} copies"]["bonferroni"])) for k in (1, 5, 10, 20)]
    b, sd = [r["normal"]["bootstrap"][n] for n in ("3", "5", "10", "30")], {k: r["spread of the average"][f"{k}, 10"]["sd"] for k in name}
    away = lambda i: (st["q-learning"]["truth"][i] - st["sarsa"]["truth"][i]) / math.hypot(sd["q-learning"][i], sd["sarsa"][i])
    says += [f"covers {pc(b[0])}, {pc(b[1])}, {pc(b[2])} and {pc(b[3])} % for 3, 5, 10 and 30 runs", f"It was {pc(cov['flat, q-learning']['t']['5'])} %", f"There {pc(pop['maze, q-learning']['at the top'])} % of the Q-learning runs",
             f"in {pc(cov['maze, q-learning']['no width']['5'])} % of the experiments all five scores", f"{r['training']['moves'] / 1e6:.0f} million moves", f"from {sd['q-learning'][0]:.3f} for the mean to {sd['q-learning'][2]:.3f} for the IQM",
             f"{pc(pop['flat, q-learning']['below half'])} % of them fail with a score below 0.5", f"on our six tasks it is {r['win']['truth']:.2f}", f"Sarsa wins in {pc(r['best']['best of 5 sarsa above mean of 5 q-learning'])} % of the comparisons", f"it wins in {pc(r['best']['mean of 5 above mean of 5'])} %",
             f"{pc(r['family']['10 copies']['plain'])} % for ten copies", f"{away(0):.1f} standard errors for the mean and {away(2):.1f} for the IQM", "covers " + ", ".join(pc(v) for v in list(st["normal"]["mean"].values())[:3]) + " %",
             "from " + ", ".join(pc(st["q-learning"]["mean"][n]) for n in ("3", "5", "10")) + " to " + ", ".join(pc(v) for v in st["q-learning"]["mean, wider"].values()) + " % for Q-learning"]
    text = " ".join((here / "index.qmd").read_text().split())
    missing = [x for x in says if x not in text]
    check("text", "text", not missing, f"{len(says)} sentences and table rows with numbers stand in the chapter as computed" if not missing else "not in the chapter: " + " // ".join(missing))
    r["checks"] = [c for c in r["checks"] if c["kind"] != "text"] + results["checks"][-1:]
    path.write_text(json.dumps(r, indent=1) + "\n")


if "--text" in sys.argv:                      # only this check, on the results of the last full run
    typed(here / "results.json")
    raise SystemExit(not results["checks"][-1]["pass"])

# ================================================================ correctness
want = {(3, .95): 4.303, (10, .95): 2.262, (1000, .95): 1.962}
got = {k: float(s["multiplier"](*k)) for k in want}
henderson = [(1.85, .102), (4.59, .002), (2.67, .029), (2.12, .067), (0.80, .448), (4.04, .004), (2.09, .070)]        # two groups of five runs, so eight degrees of freedom
ends = [(float(s["multiplier"](9, 1 - p - .0005)), t, float(s["multiplier"](9, 1 - p + .0005))) for t, p in henderson]
ok = all(abs(got[k] - want[k]) < 6e-4 for k in want) and all(a - .005 <= t <= b + .005 for a, t, b in ends)
check("correctness", "multipliers", ok, f"n = 3, 10, 1000: {[round(v, 3) for v in got.values()]}, printed 4.303, 2.262, 1.962; {len(ends)} printed pairs of t and p agree within rounding")

seven, worst = runpy.run_path(str(here / "../07-solving/scratch.py")), 0
for name, (env, start, _) in s["TASKS"].items():
    world = s["arrays"](env, start)
    chance = {room: dict.fromkeys(seven["MOVES"], 0.25) for room in env.rooms}
    v, _ = seven["evaluate"](env, chance, 0.95)
    worst = max(worst, abs(v[start] - s["worth"](world, np.full((len(world[0]), 4), .25))))
    v = seven["policy_iteration"](env, {room: {"up": 1.0} for room in env.rooms}, 0.95)[-1][1]
    worst = max(worst, abs(v[start] - s["worth"](world, s["best_policy"](world))))
check("correctness", "worlds", worst < 1e-6, f"six worlds, random and best policy, largest difference from chapter 07 {worst:.1e}")


def plain(env, start, moves, target, rng, alpha=0.5, epsilon=0.1, gamma=0.95):
    """The same learner without arrays, one run."""
    rooms, acts = list(env.rooms), list(seven["MOVES"])
    q = {room: dict.fromkeys(acts, 0.0) for room in rooms}
    law = {(room, a): (list(env.table(room, a)), list(env.table(room, a).values())) for room in rooms for a in acts}

    def choose(room):
        top = max(q[room].values())
        return rng.choice(acts) if rng.random() < epsilon else rng.choice([a for a in acts if q[room][a] == top])

    room, action = start, choose(start)
    for _ in range(moves):
        new, reward = rng.choices(*law[room, action])[0]
        over = new not in q
        following = None if over else choose(new)
        value = 0 if over else q[new][following] if target == "sarsa" else max(q[new].values())
        q[room][action] += alpha * (reward + gamma * value - q[room][action])
        if over:
            room, action = start, choose(start)
        else:
            room, action = new, following if target == "sarsa" else choose(new)
    return np.array([[q[room][a] for a in acts] for room in rooms])


gaps = []
for target in ("q-learning", "sarsa"):
    env, start, moves = s["TASKS"]["landing"]
    world, rng = s["arrays"](env, start), random.Random(1)
    n = 60 if smoke else 1000
    one = s["scores"](world, np.array([plain(env, start, moves, target, rng) for _ in range(n)]))
    many = s["scores"](world, s["train"](world, moves, n, target, np.random.default_rng(1)))
    gaps.append((one.mean() - many.mean()) / math.sqrt((one.var() + many.var()) / n))
check("correctness", "learner", max(map(abs, gaps)) < 3.3, f"landing, {n} runs each: plain loop minus side by side, in standard errors: Q-learning {gaps[0]:.2f}, Sarsa {gaps[1]:.2f}; limit 3.3")


def coverage(draw, truth, interval, tries, chunk=100):
    """The share of invented experiments whose interval contains the truth. draw(k) gives k of them."""
    hits = done = 0
    while done < tries:
        k = min(chunk, tries - done)
        low, high = interval(draw(k))
        hits += ((low <= truth + 1e-12) & (truth - 1e-12 <= high)).sum(-1)
        done += k
    return hits / tries


rng = np.random.default_rng(571)
boot = lambda x: bootstrap(x[:, None, :], mean, rng, B)          # one task: a table with a single row
normal = {"t": {}, "bootstrap": {}}
for n in (2, *NS):
    normal["t"][n] = float(coverage(lambda k: rng.normal(size=(k, n)), 0, t_interval, TRIES))
    normal["bootstrap"][n] = float(coverage(lambda k: rng.normal(size=(k, n)), 0, boot, TRIES))
grid = np.stack(np.meshgrid(*[np.arange(5)] * 5), -1).reshape(-1, 5)           # all 3125 ways to draw five runs from five
every = rng.normal(size=(1000 if smoke else 20_000, 5))
low, high = np.concatenate([np.percentile(part[:, grid].mean(-1), [2.5, 97.5], axis=1) for part in np.array_split(every, len(every) // 200)], axis=1)
all5 = float(((low <= 0) & (0 <= high)).mean())
se = lambda p, m=TRIES: math.sqrt(p * (1 - p) / m)
exact = {2: 0.5, 3: 0.75, 5: all5}
ok = all(abs(normal["bootstrap"][n] - p) < 3.5 * math.hypot(se(p), se(p, len(every)) if n == 5 else 0) + .004 for n, p in exact.items())
check("correctness", "exact-boot", ok, f"normal numbers, 2, 3, 5 runs: measured {[normal['bootstrap'][n] for n in exact]}, exact 0.5, 0.75 and {all5:.4f} from all resamples; limit 3.5 standard errors of {se(.75):.4f} plus 0.004 for the finite number of resamples")
ok = all(abs(p - .95) < 3.5 * se(.95) for p in normal["t"].values())
check("correctness", "exact-t", ok, f"normal numbers, 2, 3, 5, 10, 30 runs: {list(normal['t'].values())}, exact 0.95, limit 3.5 standard errors of {se(.95):.4f}")
results["normal"] = normal

table = np.array([[1., 2, 3, 4], [5, 6, 7, 80]])
ok = (float(mean(table)), float(median(table)), float(iqm(table))) == (13.5, 4.5, 4.5) and list(s["profile"](np.array([[0., 1], [1, 3]]), [0, 1, 2])) == [.75, .25, .25]
ok &= s["improvement"](np.array([[1, 3], [0, 0]]), np.array([[2, 3], [0, 0]])) == (0.375 + 0.5) / 2
check("correctness", "averages", ok, "1 to 7 and 80: mean 13.5, median 4.5, IQM 4.5; scores 0, 1, 1, 3 above 0, 1, 2: 3/4, 1/4, 1/4; chance of a win (3/8 + 1/2) / 2")
even = (np.arange(10_000) + .5) / 10_000
worst = max(abs(s["best_of"](even, k) - k / (k + 1)) for k in (1, 2, 5, 10, 100))
check("correctness", "best-of-k", worst < 1e-4, f"uniform numbers, k = 1, 2, 5, 10, 100: largest difference from k / (k + 1) {worst:.1e}")
problems = exercise.grade(solutions)
check("correctness", "solutions", not problems, "the exercise file accepts the solutions" if not problems else "; ".join(problems))


def family(draw, k, n, tries, comparisons=1):
    """How often at least one of k copies of the baseline looks different from it."""
    base, copies = draw((tries, 1, n)), draw((tries, k, n))
    low, high = s["gap_interval"](copies, np.repeat(base, k, 1), comparisons)
    return float(((low > 0) | (high < 0)).any(1).mean())


z = np.linspace(-8, 8, 4001)
phi, Phi = np.exp(-z * z / 2) / math.sqrt(2 * math.pi), np.array([.5 * math.erfc(-v / math.sqrt(2)) for v in z])
edge = 1.959964 * math.sqrt(2)
inside = np.interp(z + edge, z, Phi, right=1) - np.interp(z - edge, z, Phi, left=0)
exact10 = 1 - float((phi * inside ** 10).sum() * (z[1] - z[0]))
m = 1000 if smoke else 5000
measured = family(lambda size: rng.normal(size=size), 10, 200, m)
check("correctness", "family", abs(measured - exact10) < 3.5 * se(exact10, m) + .004, f"10 copies, one baseline, 200 normal runs each: {measured:.3f} have a false find, the integral for many runs gives {exact10:.3f}")

if any(not c["pass"] for c in results["checks"]):
    raise SystemExit("a correctness check failed, no experiment is run")

# ================================================================ predictions, written before the full run
# From 2000 runs per task. A coverage number has a standard error of at most 0.007 (5000 tries), so a miss of 0.02 is visible.
predictions = {
    "t-flat": "t interval, 5 runs, Q-learning in the flat: between 0.80 and 0.92",
    "t-maze": "t interval, 5 runs, Q-learning in the maze: below 0.50, because more than half of the samples show no failure",
    "boot-below-t": "for 3, 5 and 10 runs the bootstrap covers less than the t interval in all 12 populations",
    "strat-3": "mean of six tasks, 3 runs: the stratified bootstrap covers less than 0.90 for both learners",
    "strat-10": "IQM of six tasks, 10 runs: at least 0.92 for both learners",
    "turn": "in the flat the step size 0.2 has the higher mean and 0.5 the higher IQM",
    "best-5": "best of 5 Sarsa runs beats the mean of 5 Q-learning runs in the flat in more than 90 % of the comparisons",
    "family-10": "10 copies against one baseline, 10 runs each, flat: a false find in 20 to 35 % of the studies",
}
results["predictions"] = predictions

# ================================================================ the populations
names, learners = list(s["TASKS"]), ("q-learning", "sarsa")
runs, clock, steps = {}, time.time(), 0
for i, name in enumerate(names):
    env, start, moves = s["TASKS"][name]
    world = s["arrays"](env, start)
    for j, learner in enumerate(learners):
        runs[name, learner] = s["scores"](world, s["train"](world, moves, RUNS, learner, np.random.default_rng([57, i, j])))
        steps += RUNS * moves
    if name == "flat":
        runs[name, "q-learning 0.2"] = s["scores"](world, s["train"](world, moves, RUNS, "q-learning", np.random.default_rng([57, i, 2]), alpha=0.2))
        steps += RUNS * moves
results["training"] = {"seconds": round(time.time() - clock), "moves": steps}
results["populations"] = {f"{a}, {b}": {"mean": round(x.mean(), 4), "median": round(float(np.median(x)), 4), "iqm": round(float(iqm(x[None])), 4), "sd": round(x.std(), 4),
                                        "below half": round(float((x < .5).mean()), 4), "highest": round(x.max(), 4), "at the top": round(float((x == x.max()).mean()), 4)} for (a, b), x in runs.items()}
print(json.dumps(results["populations"], indent=0), results["training"], flush=True)

# ---------------------------------------------------------------- coverage, one task
cover = {}
for (name, learner), x in runs.items():
    if learner == "q-learning 0.2":
        continue
    cover[f"{name}, {learner}"] = row = {"t": {}, "bootstrap": {}, "no width": {}}
    for n in NS:
        draw = lambda k: x[rng.integers(len(x), size=(k, n))]
        row["t"][n] = float(coverage(draw, x.mean(), t_interval, TRIES))
        row["bootstrap"][n] = float(coverage(draw, x.mean(), boot, TRIES))
        row["no width"][n] = float((np.ptp(draw(TRIES), axis=1) == 0).mean())
    print(name, learner, row, flush=True)
results["coverage"] = cover
worst, bad = 0, ""
for (name, learner), x in runs.items():
    if learner in learners:
        share = np.unique(x, return_counts=True)[1] / len(x)
        for n in NS:
            p = float((share ** n).sum())
            gap = abs(cover[f"{name}, {learner}"]["no width"][n] - p) / max(se(p), 1 / TRIES)
            worst = max(worst, gap)
check("correctness", "zero-width", worst < 4, f"share of samples with equal runs against the sum of the powers of the shares, 48 cases, largest difference {worst:.1f} standard errors, limit 4")

# ---------------------------------------------------------------- coverage, six tasks
def wider(x):
    """The stratified bootstrap of the mean, stretched by the square root of n / (n - 1)."""
    low, high = bootstrap(x, mean, rng, B)
    more = (high - low) / 2 * (math.sqrt(x.shape[-1] / (x.shape[-1] - 1)) - 1)
    return low - more, high + more


three = lambda x: np.stack([mean(x), median(x), iqm(x)], x.ndim - 3)            # resamples, average, experiments
strata, spread = {}, {}
for learner in learners:
    full = np.array([runs[name, learner] for name in names])
    truth = three(full)[:, None]
    strata[learner] = {a: {} for a in ("mean", "median", "iqm")}
    for n in NS:
        def draw(k):
            return np.stack([row[rng.integers(RUNS, size=(k, n))] for row in full], 1)

        got = coverage(draw, truth, lambda x: bootstrap(x, three, rng, B), TABLES, chunk=20)
        for a, value in zip(strata[learner], got):
            strata[learner][a][n] = float(value)
        many = three(draw(20 * TABLES))
        spread[f"{learner}, {n}"] = {"sd": [round(float(v), 4) for v in many.std(1)], "bias": [round(float(v), 4) for v in many.mean(1) - truth[:, 0]]}
    strata[learner]["mean, wider"] = {n: float(coverage(lambda k: np.stack([row[rng.integers(RUNS, size=(k, n))] for row in full], 1), truth[0], wider, TABLES, chunk=20)) for n in NS[:3]}
    strata[learner]["truth"] = [round(float(v), 4) for v in truth[:, 0]]
    print(learner, strata[learner], flush=True)
strata["normal"] = {"mean": {n: float(coverage(lambda k: rng.normal(size=(k, 6, n)), 0, lambda x: bootstrap(x, mean, rng, B), TABLES, chunk=20)) for n in NS}}
print("normal", strata["normal"], flush=True)
results["stratified"], results["spread of the average"] = strata, spread

# ---------------------------------------------------------------- which average, chance of a win
q, sarsa = (np.array([runs[name, learner] for name in names]) for learner in learners)
results["win"] = {"truth": round(float(s["improvement"](q, sarsa)), 4), "per task": {name: round(float(s["improvement"](a[None], b[None])), 3) for name, a, b in zip(names, q, sarsa)}}
flat = {k: runs["flat", k] for k in ("q-learning", "sarsa", "q-learning 0.2")}
turn = {k: [round(float(f(x[None])), 4) for f in (mean, median, iqm)] for k, x in flat.items()}
results["turn"] = turn

# ---------------------------------------------------------------- the best of k, many comparisons
x, y = flat["q-learning"], flat["sarsa"]
pick = lambda v, k, m=20_000: v[rng.integers(len(v), size=(m, k))]
results["best"] = {"sarsa": {k: round(float(s["best_of"](y, k)), 3) for k in (1, 2, 3, 5, 10)}, "q-learning": {k: round(float(s["best_of"](x, k)), 3) for k in (1, 2, 3, 5, 10)},
                   "best of 5 sarsa above mean of 5 q-learning": float((pick(y, 5).max(1) > pick(x, 5).mean(1)).mean()), "mean of 5 above mean of 5": float((pick(y, 5).mean(1) > pick(x, 5).mean(1)).mean())}
m = 20 * TABLES
results["family"] = {f"{k} copies": {"plain": family(lambda size: x[rng.integers(len(x), size=size)], k, 10, m), "bonferroni": family(lambda size: x[rng.integers(len(x), size=size)], k, 10, m, k)} for k in (1, 5, 10, 20)}
results["family normal"] = {f"{k} copies": {"plain": family(lambda size: rng.normal(size=size), k, 10, m), "bonferroni": family(lambda size: rng.normal(size=size), k, 10, m, k)} for k in (1, 5, 10, 20)}
print(json.dumps({k: results[k] for k in ("spread of the average", "win", "turn", "best", "family", "family normal")}, indent=0), flush=True)

# ---------------------------------------------------------------- what scratch.py prints, for the text
with contextlib.redirect_stdout(io.StringIO()) as printed:
    runpy.run_path(str(here / "scratch.py"), run_name="__main__")
results["example"] = printed.getvalue().splitlines()

# ================================================================ what came of the predictions
c, st = cover, strata
low = [k + f" {n}" for k in c for n in (3, 5, 10) if c[k]["bootstrap"][n] >= c[k]["t"][n]]
check("prediction", "t-flat", .80 <= c["flat, q-learning"]["t"][5] <= .92, f"{predictions['t-flat']}. Measured {c['flat, q-learning']['t'][5]:.3f}")
check("prediction", "t-maze", c["maze, q-learning"]["t"][5] < .5, f"{predictions['t-maze']}. Measured {c['maze, q-learning']['t'][5]:.3f}")
check("prediction", "boot-below-t", not low, f"{predictions['boot-below-t']}. Exceptions: {low or 'none'}")
check("prediction", "strat-3", all(st[k]["mean"][3] < .9 for k in learners), f"{predictions['strat-3']}. Measured {[st[k]['mean'][3] for k in learners]}")
check("prediction", "strat-10", all(st[k]["iqm"][10] >= .92 for k in learners), f"{predictions['strat-10']}. Measured {[st[k]['iqm'][10] for k in learners]}")
check("prediction", "turn", turn["q-learning 0.2"][0] > turn["q-learning"][0] and turn["q-learning 0.2"][2] < turn["q-learning"][2], f"{predictions['turn']}. Measured mean {turn['q-learning 0.2'][0]}, {turn['q-learning'][0]}; IQM {turn['q-learning 0.2'][2]}, {turn['q-learning'][2]}")
b = results["best"]["best of 5 sarsa above mean of 5 q-learning"]
check("prediction", "best-5", b > .9, f"{predictions['best-5']}. Measured {b:.3f}")
f = results["family"]["10 copies"]["plain"]
check("prediction", "family-10", .20 <= f <= .35, f"{predictions['family-10']}. Measured {f:.3f}")

# ================================================================ data for the page
if not smoke:
    page = {"multiplier": {n: round(float(s["multiplier"](n)), 3) for n in NS}, "runs": {}}
    for (name, learner), x in runs.items():
        values, counts = np.unique(x.round(3), return_counts=True)
        page["runs"][f"{name}, {learner}"] = [[float(v) for v in values], [int(v) for v in counts]]
    page["coverage"] = {k: {"t": v["t"], "bootstrap": v["bootstrap"]} for k, v in cover.items()} | {"normal": normal}
    (here / "data/runs.json").write_text(json.dumps(page, separators=(",", ":")) + "\n")

out = here / ("results.smoke.json" if smoke else "results.json")
out.write_text(json.dumps(results, indent=1) + "\n")
if not smoke:
    typed(out)
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
