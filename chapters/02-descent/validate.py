"""Checks of chapter 02.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  expected   the five expected totals typed in scratch.py against a linear system on a map typed again here
  collect    average total from every room within 4 standard errors of those
  one        slope and loss of 6, 6, 5, -13 against sums done by hand; the mean is where the slope is 0
  factor     every step multiplies the distance to the lowest point by 1 - step: 0.5, 1.9 and 2.1 for 20 steps
  running    steps of 1/n give the plain average of all samples so far
  jitter     constant step 0.1: standard deviation of the prediction against sigma * sqrt(a / (2 - a)), within 3 %
  two-steps  the two steps on samples (1, 10) and (2, 9) done by hand in the text
  line       solve_line against numpy's lstsq, and on the exact problem against the elimination in the text
  gradient   line_gradient against numerical_gradient at 20 random places
  curvature  the two curvatures against (12 +- sqrt(136)) / 2, and the limit 2 / largest seen in runs just below and above
  game       halving by the direction finds every setting of the dial within 6 tests
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written on 2026-12-28 before the first run; may fail, and then stays on the page
  P1         line, constant step 0.02, 1000 runs: distance as it is leaves at least twice the excess loss of distance - 3
  P2         line, distance as it is, 1000 runs: steps of 1/n leave at least 10 times the excess loss of the constant 0.02
Excess loss is the loss above the lowest possible one, computed exactly from the weights and averaged over the repeats.
"""
import importlib.util
import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
REPEATS = 50 if smoke else 1000
results = {"repeats": REPEATS, "checks": []}
rng = np.random.default_rng(2)


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"02-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- the exact problem, from a map typed again
NEXT = {"A": ["", "D", "", "B"], "B": ["", "", "A", "C"], "C": ["", "E", "B", "s"], "D": ["A", "F", "", ""],
        "E": ["C", "H", "", "x"], "F": ["D", "", "", "G"], "G": ["", "", "F", "H"], "H": ["E", "", "G", "c"]}
PAY = {"s": 3, "x": -10, "c": 10}
CHANCE = {"down": [0, .8, .1, .1], "right": [.1, .1, 0, .8]}
WAY = dict(zip(NEXT, "down right down down down right right right".split()))
rooms = list(NEXT)
P, r = np.zeros((8, 8)), np.zeros(8)
for i, room in enumerate(rooms):
    for p, n in zip(CHANCE[WAY[room]], NEXT[room]):
        r[i] += p * PAY.get(n, -1)
        if n not in PAY:
            P[i, rooms.index(n or room)] += p
value = dict(zip(rooms, np.linalg.solve(np.eye(8) - P, r)))
check("correctness", "expected", all(abs(s.EXPECTED[k] - value[k]) < 6e-5 for k in s.DISTANCE), ", ".join(f"{k} {value[k]:.4f}" for k in s.DISTANCE))

# the distribution of the total from every room, by the code of chapter 01, whose own checks cover it
spec = importlib.util.spec_from_file_location("one", here.parent / "01-probability/scratch.py")
one = importlib.util.module_from_spec(spec)
spec.loader.exec_module(one)
table = {k: one.totals(one.WEST, start=k) for k in s.DISTANCE}
sd = {k: sqrt(one.variance(t)) for k, t in table.items()}
n = 100 if smoke else 2000
off = {k: (np.mean([s.drive(rng, start=k) for _ in range(n)]) - value[k]) / (sd[k] / sqrt(n)) for k in s.DISTANCE}
check("correctness", "collect", max(map(abs, off.values())) < 4 and s.WEST == WAY, f"largest deviation {max(map(abs, off.values())):.1f} standard errors")


def draw(size):
    """Distances and totals of random runs, from the exact distributions."""
    k = rng.integers(5, size=size)
    y = np.zeros(size)
    for i, t in enumerate(table.values()):
        here_ = k == i
        p = np.array(list(t.values()))
        y[here_] = rng.choice(list(t), size=here_.sum(), p=p / p.sum())
    return k + 1, y


# ---------------------------------------------------------------- one number
four = np.array([6, 6, 5, -13])
check("correctness", "one", s.slope(0, four) == -1 and s.slope(1, four) == 0 and s.loss(1, four) == (25 + 25 + 16 + 196) / 8 and s.loss(0, four) == 266 / 8,
      "slope -1 at 0, 0 at the mean 1, loss 32.75 there and 33.25 at 0")
mean = value["A"]
end = {a: s.descend(0.0, lambda w: w - mean, a, 20)[-1] - mean for a in (0.5, 1.9, 2.1)}
check("correctness", "factor", all(abs(e - (1 - a) ** 20 * -mean) < 1e-9 for a, e in end.items()), ", ".join(f"step {a}: {e:.3g} off" for a, e in end.items()))
x = rng.choice(list(table["A"]), size=300, p=np.array(list(table["A"].values())) / sum(table["A"].values())).astype(float)
check("correctness", "running", np.allclose(s.follow_samples(0.0, x, lambda n: 1 / n)[1:], np.cumsum(x) / np.arange(1, 301)), "300 averages")

chances = np.array(list(table["A"].values())) / sum(table["A"].values())
many = 2000 if smoke else 40000
w = np.full(many, mean)
for _ in range(200):
    w = w - 0.1 * (w - rng.choice(list(table["A"]), size=many, p=chances))
want = sd["A"] * sqrt(0.1 / 1.9)
check("correctness", "jitter", abs(w.std() / want - 1) < (0.1 if smoke else 0.03), f"simulated {w.std():.3f}, formula {want:.3f}")

# ---------------------------------------------------------------- the line
X, y = s.features(np.array([1, 2])), np.array([10, 9])
check("correctness", "two-steps", np.allclose(s.learn_line(X, y, lambda n: 0.1), [[0, 0], [1, 1], [1.6, 2.2]]), "(1, 1), then (1.6, 2.2)")
d, y = draw(500)
X = s.features(d)
exact_y = np.array([value[k] for k in s.DISTANCE])
five = s.features(np.arange(1, 6))
b = five.T @ exact_y / 5
slope_by_hand = (b[1] - 3 * b[0]) / 2                      # second equation minus three times the first
by_hand = np.array([b[0] - 3 * slope_by_hand, slope_by_hand])
best = s.solve_line(five, exact_y)
check("correctness", "line", np.allclose(s.solve_line(X, y), np.linalg.lstsq(X, y, rcond=None)[0]) and np.allclose(best, by_hand),
      f"exact problem: {best[0]:.3f} {best[1]:+.3f} d, largest miss {np.abs(five @ best - exact_y).max():.3f}")
places = rng.normal(0, 5, (20, 2))
gap = max(np.abs(s.line_gradient(w, X, y) - s.numerical_gradient(lambda v: s.line_loss(v, X, y), w)).max() for w in places)
check("correctness", "gradient", gap < 1e-5, f"largest difference {gap:.1e}")

A = {"raw": five.T @ five / 5, "centred": s.features(np.arange(1, 6), 3).T @ s.features(np.arange(1, 6), 3) / 5}
low, high = (12 - sqrt(136)) / 2, (12 + sqrt(136)) / 2
sizes = {}
for a in (0.99 * 2 / high, 1.01 * 2 / high):
    w = np.zeros(2)
    for _ in range(3000):
        w = w - a * s.line_gradient(w, five, exact_y)
    sizes[a] = np.abs(w - best).max()
near, far = sizes.values()
check("correctness", "curvature", np.allclose(np.linalg.eigvalsh(A["raw"]), [low, high]) and np.allclose(A["centred"], [[1, 0], [0, 2]]) and near < 1e-6 and far > 1e6,
      f"{low:.3f} and {high:.2f}, limit {2 / high:.3f}: error {near:.0e} just below, {far:.0e} just above")


# ---------------------------------------------------------------- the dial game, played by halving
def tests_needed(target):
    lo, hi, tests = 0, 100, 0
    while True:
        at = (lo + hi) // 2
        tests += 1
        if abs(at - target) <= 1:
            return tests
        lo, hi = (at + 1, hi) if at < target else (lo, at - 1)


worst = max(tests_needed(t) for t in range(101))
results["game"] = {"halving": worst}
check("correctness", "game", worst == 6, f"at most {worst} tests")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

# ---------------------------------------------------------------- experiment: what the feature and the step size do
STEPS = 1000
marks = np.unique(np.geomspace(1, STEPS, 40).round().astype(int))


def excess(centre, step_size):
    """Exact excess loss of learn_line after each number of runs in `marks`, averaged over the repeats."""
    goal = s.solve_line(s.features(np.arange(1, 6), centre), exact_y)
    M = A["centred" if centre else "raw"]
    w, out = np.zeros((REPEATS, 2)), []
    for k in range(1, STEPS + 1):
        d, y = draw(REPEATS)
        x = s.features(d, centre)
        w = w - step_size(k) * ((x * w).sum(1) - y)[:, None] * x
        if k in marks:
            each = ((w - goal) @ M * (w - goal)).sum(1) / 2
            out.append((each.mean(), np.median(each)))
    return np.array(out).T


curves = {"raw, 0.02": excess(0, lambda k: 0.02), "centred, 0.02": excess(3, lambda k: 0.02),
          "raw, 1/n": excess(0, lambda k: 1 / k), "centred, 1/n": excess(3, lambda k: 1 / k)}
medians = {k: float(f"{c[1][-1]:.3g}") for k, c in curves.items()}
curves = {k: c[0] for k, c in curves.items()}
results["curves"] = {"runs": marks.tolist(), **{k: [float(f"{v:.4g}") for v in c] for k, c in curves.items()}}
results["medians"] = medians
last = {k: c[-1] for k, c in curves.items()}
peak = {k: max(c) for k, c in curves.items()}
print({k: (round(last[k], 4), round(peak[k], 1), medians[k]) for k in curves})
steps_to = lambda keep: next(n for n in range(1, 3000) if all(np.linalg.norm(solutions.momentum(np.zeros(2), lambda w: s.line_gradient(w, five, exact_y), 0.1, keep, k) - best) <= 0.01
                                                              for k in (n, *range(n + 1, n + 40))))
real = {"average of runs": round(1.9 / 0.1), "off by 2.1": round(abs(end[2.1]), 1), "jitter": round(want, 2), "ratio of conditions": round(high / low), "steps d": round(np.log(1000) / -np.log(1 - low * 2 / high), -1),
        "XtX": float((five.T @ five)[1, 1]), "unit up": round(-(0.5 * 36 - 0.5 * 5.99 ** 2) / 0.01, 3), "variance": round(0.1 / 1.9 * 3.46 ** 2, 2),
        "harmonic": round(sum(1 / n for n in range(1, 1001)), 1), "stretch": round(float((five.T @ five / 5 @ [1, 3.61])[1]), 1), "shifted": round(float(best[0] + 3 * best[1]), 2), "keep 0": steps_to(0), "keep 0.5": steps_to(0.5), "keep 0.9": steps_to(0.9)}
typed = {"average of runs": 19, "off by 2.1": 27.7, "jitter": 0.79, "ratio of conditions": 70, "steps d": 240, "XtX": 55, "unit up": -5.995, "variance": 0.63, "harmonic": 7.5, "stretch": 42.7, "shifted": 6.75, "keep 0": 409, "keep 0.5": 197, "keep 0.9": 133}
if not smoke:
    real |= {"P1 ratio": round(last["raw, 0.02"] / last["centred, 0.02"], 1), "1/n mean": round(last["raw, 1/n"], -3), "1/n median": round(medians["raw, 1/n"])}
    typed |= {"P1 ratio": 4.4, "1/n mean": 25000, "1/n median": 68}
check("correctness", "text", all(abs(typed[k] - real[k]) < 1e-9 for k in typed), str({k: v for k, v in real.items() if abs(v - typed[k]) > 1e-9} or f"{len(typed)} numbers agree"))
check("prediction", "P1", last["raw, 0.02"] >= 2 * last["centred, 0.02"], f"{last['raw, 0.02']:.3f} against {last['centred, 0.02']:.3f}")
check("prediction", "P2", last["raw, 1/n"] >= 10 * last["raw, 0.02"], f"{last['raw, 1/n']:.3g} against {last['raw, 0.02']:.3g}, worst on the way {peak['raw, 1/n']:.3g}")
results["value"] = {k: round(value[k], 4) for k in s.DISTANCE}
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
