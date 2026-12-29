"""Checks and experiments of chapter 56. Writes results.json, and data/plan.json for the page.

    python validate.py --smoke   # every step with few runs, under a minute
    python validate.py           # about ten minutes on one core
    python validate.py --text    # only compares the numbers in index.qmd with the last results

Correctness, each against an answer that scratch.py did not produce
    limit        the limits for 5 and 10 runs per group are the table values 2.306 and 2.101 of Student's distribution
    power        the share of studies that find a difference, against an integral over the spread of the samples
    formula      the number of runs of the formula has the promised power within 2 points when there are 20 runs or more
    looks        looking twice, after half of many runs and after all: 8.3 % false finds, from a double integral
    pilot        how far the spread of 5 runs can be off, against the 5 and 95 % points 0.711 and 9.488 of a chi-square table
    cars         the cars side by side against the single car of chapter 13
    plan         tuning seed and report seed differ, the number of runs is what the formula asks for
    solutions    the exercise file accepts the solutions
Text
    text         the numbers typed in index.qmd are the computed ones
Experiments
    the plan of the text: pilot, tuning, 62 runs per method, verdict, and the truth from 3000 runs afterwards
    a baseline that nobody tuned
    looking after every run, on normal numbers and on real runs
    a pilot that decides whether to go on and is counted afterwards
    how much too large the differences are that a small study finds
"""
import json
import math
import runpy
import sys
from pathlib import Path

import numpy as np

import exercise
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
s = runpy.run_path(str(here / "scratch.py"))
cars, limit, found, peeking, ratio, runs_needed, PLAN = (s[k] for k in ("cars", "limit", "found", "peeking", "ratio", "runs_needed", "PLAN"))
STUDIES = 2000 if smoke else 20_000
results = {"studies": STUDIES, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"56-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ================================================================ the numbers in the chapter
def typed(path):
    """Every sentence and table row below has to stand in index.qmd as the results give it."""
    r = json.loads(path.read_text())
    pc, plan, truth, u, f, g = (lambda v, d=0: f"{100 * v:.{d}f}"), r["plan"], r["truth"], r["untuned"], r["found"], r["game"]
    row = lambda *cells: "| " + " | ".join(cells) + " |"
    says = [row(f"{a:.1f}", f"{b:.0f}", f"{c:.0f}") for a, b, c in zip(plan["tuning"]["step sizes"], plan["tuning"]["uneven"], plan["tuning"]["plain"])]
    says += [f"With one run of each you are right in {g['with 1'] + 1:.0f} % of the rounds", f"differ by more than 5 does best with {g['best']} runs, with {pc(g['right'])} % right answers and {g['points']:.0f} points per round",
             f"five runs find it in {pc(f['5'][0])} % of the studies, and those report a difference of {f['5'][1]:.2f} spreads", f"With 17 runs the power is {pc(f['17'][0])} % and the exaggeration shrinks to {f['17'][1]:.2f}",
             f"between {r['pilot of 5'][0]} and {r['pilot of 5'][1]} times the true spread", f"The goals were {', '.join(map(str, r['pilot']['goals'][:-1]))} and {r['pilot']['goals'][-1]}, with a spread of {r['pilot']['spread']}",
             f"multiply the pilot spread by 1.5 and plan with {r['pilot']['allowed']}", f"declared better in {pc(r['counted pilot']['counted'], 1)} % of the finished studies", f"the simulation gives {pc(r['counted pilot']['fresh'], 1)} %", f"It is {r['counted pilot']['gap counted']:.2f} spreads on average",
             f"{pc(r['peeking']['cars'][1])} % of the studies found a difference at some point", f"reaches the goal {u['step size 0.1']:.0f} times in 20 000 moves. After tuning it is {u['tuned']:.0f} times", f"{u['times']:.1f} times better than its baseline",
             f"{pc(u['random without a goal'])} % of the runs never", f"reached it {plan['means'][0]:.2f} times on average, the plain shift {plan['means'][1]:.2f} times", f"The difference is {plan['means'][0] - plan['means'][1]:.2f} goals, and its 95 % interval goes from {plan['low']:.2f} to {plan['high']:.2f}",
             f"The verdict of the plan is {plan['verdict']}", f"With {truth['runs']} runs the difference is {truth['gap']:.2f} goals, with a standard error of {truth['standard error']:.2f}", f"is {(plan['means'][0] - plan['means'][1]) / truth['gap']:.0f} times too large"]
    says += [f"{n} say {w}" if w != "a difference" else f"{n} find a difference" for w, n in r["repeated"]["verdicts"].items()]
    says += [f"The largest difference among them is {max(r['repeated']['gaps']):.2f}"]
    text = " ".join((here / "index.qmd").read_text().split())
    missing = [x for x in says if x not in text]
    check("text", "text", not missing, f"{len(says)} sentences and table rows with numbers stand in the chapter as computed" if not missing else "not in the chapter: " + " // ".join(missing))
    r["checks"] = [c for c in r["checks"] if c["kind"] != "text"] + results["checks"][-1:]
    path.write_text(json.dumps(r, indent=1) + "\n")


if "--text" in sys.argv:                      # only this check, on the results of the last full run
    typed(here / "results.json")
    raise SystemExit(not results["checks"][-1]["pass"])

# ================================================================ correctness
rng = np.random.default_rng(560)
got = [float(limit(n, rng)) for n in (5, 10)]
check("correctness", "limit", abs(got[0] - 2.306) < .02 and abs(got[1] - 2.101) < .02, f"5 and 10 runs per group: {got[0]:.3f} and {got[1]:.3f}, table values 2.306 and 2.101, limit of the check 0.02")

Phi = np.vectorize(lambda v: .5 * math.erfc(-v / math.sqrt(2)))


def power(effect, n, t):
    """Chance that the ratio passes t: average over the pooled spread, whose square times 2n - 2 has a chi-square distribution."""
    df = 2 * n - 2
    u = np.linspace(1e-6, 3, 6001)                                     # sample spread divided by the true spread
    log = (df - 1) * np.log(u) - df * u * u / 2
    weight = np.exp(log - log.max())
    middle = effect * math.sqrt(n / 2)
    return float((weight * (1 - Phi(t * u - middle) + Phi(-t * u - middle))).sum() / weight.sum())


table = {5: 2.306, 10: 2.101, 17: 2.037, 26: 2.009, 64: 1.979}          # Student's t for 8, 18, 32, 50 and 126 degrees of freedom
rows, ok = [], True
for effect, n in ((1, 5), (1, 10), (1, 17), (.8, 26), (.5, 64), (0, 10)):
    a, b = float(found(effect, 1, n, rng, STUDIES)[0]), power(effect, n, table[n])
    error = math.sqrt(b * (1 - b) / STUDIES)
    ok &= abs(a - b) < 3.5 * error + .004
    rows.append(f"{n} runs, {effect}: {a:.3f} and {b:.3f}")
check("correctness", "power", ok, "share of studies that find a difference of so many spreads, simulated and from the integral: " + "; ".join(rows))
rows, ok = {}, True
for effect in (.4, .6, .8, 1, 1.5, 2):
    n = math.ceil(runs_needed(1, effect))
    rows[effect] = (n, round(float(found(effect, 1, n, rng, STUDIES)[0]), 3))
    ok &= n < 20 or abs(rows[effect][1] - .8) < .02 + 3.5 * .4 / math.sqrt(STUDIES)
check("correctness", "formula", ok, f"effect: (runs from the formula for 80 %, measured power): {rows}")
results["formula"] = {str(k): v for k, v in rows.items()}

z = np.linspace(-6, 6, 2401)
phi = np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
w = np.abs(z) < 1.96                                                    # first look finds nothing, then second = (first + new) / sqrt 2
silent = float((phi[w] * (Phi(1.96 * math.sqrt(2) - z[w]) - Phi(-1.96 * math.sqrt(2) - z[w]))).sum() * (z[1] - z[0]))
n = 100
a = float(peeking([n, 2 * n], rng, STUDIES)[1])
check("correctness", "looks", abs(a - (1 - silent)) < 3.5 * math.sqrt(.083 * .917 / STUDIES) + .003, f"two looks, {n} and {2 * n} runs: {a:.3f}, integral {1 - silent:.3f}")

spread = rng.normal(size=(200_000, 5)).std(1, ddof=1)
low, high = np.quantile(spread, [.05, .95])
want = math.sqrt(.711 / 4), math.sqrt(9.488 / 4)
check("correctness", "pilot", abs(low - want[0]) < .01 and abs(high - want[1]) < .01, f"spread of 5 runs divided by the true spread, 5 and 95 % points: {low:.3f} and {high:.3f}, table {want[0]:.3f} and {want[1]:.3f}")
results["pilot of 5"] = [round(float(low), 2), round(float(high), 2)]

thirteen = runpy.run_path(str(here / "../13-features/scratch.py"))
moves, n = 3000 if smoke else 20_000, 20 if smoke else 40
one = []
for seed in range(n):
    left, goals, generator = moves, 0, np.random.default_rng([13, seed])
    lengths = thirteen["sarsa_with_tiles"](20 if smoke else 140, 0.8, generator)[1]
    one.append(int((np.cumsum(lengths) <= moves).sum()))
    assert np.sum(lengths) > moves, "too few episodes to fill the moves"
one, many = np.array(one), cars(400, moves, 0.8, 3, np.random.default_rng(561))
gap = (one.mean() - many.mean()) / math.sqrt(one.var(ddof=1) / n + many.var(ddof=1) / 400)
check("correctness", "cars", abs(gap) < 3.3, f"goals in {moves} moves: {one.mean():.2f} in {n} runs of chapter 13, {many.mean():.2f} side by side, {gap:.2f} standard errors apart, limit 3.3")

pilot = cars(10, PLAN["moves"], 0.8, 3, np.random.default_rng(0))         # the old method only
allowed = 1.5 * pilot.std(ddof=1)
need = runs_needed(allowed, PLAN["smallest effect that matters"], .9)
check("correctness", "plan", PLAN["tuning seed"] != PLAN["report seed"] and 0 <= PLAN["runs"] - need < 1, f"pilot spread {pilot.std(ddof=1):.2f}, allowed {allowed:.2f}, formula for 90 %: {need:.1f}, plan {PLAN['runs']}; tuning seed {PLAN['tuning seed']}, report seed {PLAN['report seed']}")
results["pilot"] = {"goals": sorted(pilot.tolist()), "spread": round(float(pilot.std(ddof=1)), 2), "allowed": round(float(allowed), 2), "need": round(float(need), 1)}
problems = exercise.grade(solutions)
check("correctness", "solutions", not problems, "the exercise file accepts the solutions" if not problems else "; ".join(problems))
if any(not c["pass"] for c in results["checks"]):
    raise SystemExit("a correctness check failed, no experiment is run")

# ================================================================ predictions, written before the full run
# From trial runs of both shifts at step sizes 0.1 to 1.2 with 200 runs each, whose means differed by less than one goal at 0.8 to 1.2.
# With 62 runs and a spread of 2.3 the smallest difference that is found with 80 % is 1.2 goals.
predictions = {
    "verdict": "the plan ends with: no difference that matters",
    "tuned": "both methods get a step size of 1.0 or more",
    "truth": "in 3000 runs per method the difference is below one goal",
    "untuned": "the same algorithm reaches the goal more than four times as often with the tuned step size as with 0.1",
    "peeking": "looking after every run from 5 to 30 finds a difference between two equal groups of real runs in 15 to 30 % of the studies",
    "counted pilot": "going on only after a good pilot and counting it more than doubles the false finds in favour of the new method",
}
results["predictions"] = predictions

# ================================================================ the plan, carried out
plan = dict(PLAN) | ({"moves": 2000, "tuning runs": 4} if smoke else {})
best, sweep = {}, {}
for shift in (3, 1):
    best[shift], means = s["tune"](shift, plan)
    sweep[shift] = [round(float(m), 2) for m in means]
fresh = np.random.default_rng(plan["report seed"])
uneven, plain = (cars(plan["runs"], plan["moves"], best[shift], shift, fresh) for shift in (3, 1))
low, high, words = s["verdict"](uneven, plain, plan, rng)
results["plan"] = {"tuning": {"step sizes": plan["step sizes"], "uneven": sweep[3], "plain": sweep[1]}, "best": [best[3], best[1]], "means": [round(float(uneven.mean()), 2), round(float(plain.mean()), 2)],
                   "spreads": [round(float(uneven.std(ddof=1)), 2), round(float(plain.std(ddof=1)), 2)], "low": round(float(low), 2), "high": round(float(high), 2), "verdict": words,
                   "goals": [sorted(uneven.tolist()), sorted(plain.tolist())]}
print(json.dumps(results["plan"]), flush=True)
m = 200 if smoke else 3000
after = [cars(m, plan["moves"], best[shift], shift, np.random.default_rng([56, shift])) for shift in (3, 1)]
gap, error = float(after[0].mean() - after[1].mean()), float(math.sqrt((after[0].var() + after[1].var()) / m))
results["truth"] = {"runs": m, "means": [round(float(a.mean()), 2) for a in after], "spreads": [round(float(a.std()), 2) for a in after], "gap": round(gap, 3), "standard error": round(error, 3), "lowest": [int(a.min()) for a in after]}
size, again = plan["runs"], []                                            # the same study repeated with these runs, 62 fresh ones per method each time
for i in range(m // size):
    a, b, w = s["verdict"](*(x[i * size:(i + 1) * size] for x in after), plan, rng)
    again.append((round(float((a + b) / 2), 2), w))
results["repeated"] = {"gaps": sorted(g for g, _ in again), "verdicts": {w: sum(v == w for _, v in again) for w in sorted({v for _, v in again})}}
print(json.dumps(results["repeated"]), flush=True)
default = cars(PLAN["runs"], plan["moves"], 0.1, 3, np.random.default_rng([56, 9]))
chance = cars(PLAN["runs"], plan["moves"], 0.0, 3, np.random.default_rng([56, 10]))        # step size 0: all values stay equal, every push is a draw
results["untuned"] = {"random": round(float(chance.mean()), 2), "random without a goal": round(float((chance == 0).mean()), 2), "step size 0.1": round(float(default.mean()), 2), "tuned": round(float(uneven.mean()), 2), "times": round(float(uneven.mean() / default.mean()), 2)}
print(json.dumps(results["truth"]), json.dumps(results["untuned"]), flush=True)

# ================================================================ ways to spoil a plan
real = after[0]
looks, k = range(5, 31), STUDIES // 5
x, y = real[rng.integers(m, size=(2, k, 30))]
with np.errstate(invalid="ignore"):                                       # 0 / 0 when all runs of both groups are equal: nothing found
    hit = np.array([np.abs(ratio(x[:, :n], y[:, :n])) > limit(n, rng, 50_000) for n in looks])
results["peeking"] = {"normal": [round(float(v), 3) for v in peeking(looks, rng, k)], "cars": [round(float(hit[-1].mean()), 3), round(float(hit.any(0).mean()), 3)], "by run": [round(float(v), 3) for v in np.logical_or.accumulate(hit).mean(1)]}

x, y = rng.normal(size=(2, STUDIES * 5, 15))                              # 5 runs of pilot and 10 more, both learners equal
go = x[:, :5].mean(1) > y[:, :5].mean(1)
counted, clean = ratio(x[go], y[go]) > limit(15, rng), ratio(x[go][:, 5:], y[go][:, 5:]) > limit(10, rng)
results["counted pilot"] = {"counted": round(float(counted.mean()), 4), "fresh": round(float(clean.mean()), 4), "gap counted": round(float((x[go] - y[go]).mean()), 3), "gap fresh": round(float((x[go][:, 5:] - y[go][:, 5:]).mean()), 3)}
results["found"] = {}
for n in (5, 10, 17, 40):
    share, size = found(1, 1, n, rng, STUDIES)
    results["found"][n] = [round(float(share), 3), round(float(size), 2)]

# the game: the new learner is 10 better or equal, spread 15, a right verdict pays 100, a pair of runs costs 1
right = lambda n: float(Phi(5 / (15 * math.sqrt(2 / n))))
points = {n: round(100 * right(n) - n, 1) for n in range(1, 61)}
top = max(points, key=points.get)
results["game"] = {"best": top, "points": points[top], "right": round(right(top), 3), "with 1": points[1], "with 3": points[3], "with 40": points[40]}
print(json.dumps({k: results[k] for k in ("peeking", "counted pilot", "found", "game")}), flush=True)

# ================================================================ what came of the predictions
check("prediction", "verdict", words == "no difference that matters", f"{predictions['verdict']}. Measured {uneven.mean() - plain.mean():.2f} goals, from {low:.2f} to {high:.2f}: {words}")
check("prediction", "tuned", min(best.values()) >= 1, f"{predictions['tuned']}. Chosen {best[3]} and {best[1]}")
check("prediction", "truth", abs(gap) < 1, f"{predictions['truth']}. Measured {gap:.2f} with a standard error of {error:.2f}")
check("prediction", "untuned", results["untuned"]["times"] > 4, f"{predictions['untuned']}. Measured {results['untuned']['times']} times")
p = results["peeking"]["cars"][1]
check("prediction", "peeking", .15 <= p <= .30, f"{predictions['peeking']}. Measured {p:.3f}")
c = results["counted pilot"]
check("prediction", "counted pilot", c["counted"] > 2 * .025, f"{predictions['counted pilot']}. Measured {c['counted']:.3f} instead of 0.025, with fresh runs {c['fresh']:.3f}")

if not smoke:
    page = {"points": points, "best": top, "limit": {n: round(float(limit(n, rng)), 3) for n in range(2, 101)}}
    (here / "data/plan.json").write_text(json.dumps(page, separators=(",", ":")) + "\n")
out = here / ("results.smoke.json" if smoke else "results.json")
out.write_text(json.dumps(results, indent=1) + "\n")
if not smoke:
    typed(out)
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
