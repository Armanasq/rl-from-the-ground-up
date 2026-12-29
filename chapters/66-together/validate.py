"""Checks of chapter 66.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  solution   the cat's game by hand, and random games against a linear program solved by scipy (not run if scipy is missing)
  drift      the distance to the solution grows in every round, for small steps at the rate worked out by hand; the gap of the averages obeys the bound of the text
  ahead      with the latest change counted twice the two learners settle at the solution
  circles    best answers to the latest opponent against a list written by hand, and to the average against counting by hand
  watching   no order of 20 doors brings more than 30 against the cat that watches, tested by trying all orders
  climb      the direction of two independent learners against numerical slopes of the average pay
  threshold  independent robots with equal chances lift exactly if the pay is above 12, as worked out by hand
  sum        sum_fit against least squares
  rising     rising_fit against non-negative least squares over all upper corners (scipy), and against errors worked out by hand
  published  the fits of QMIX against the table printed in the QTRAN paper for the same game
  rises      every fitted table of QMIX rises along one order of the rows and one of the columns
  judges     averages and variances against simulated cases, and the slope against a numerical one
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 after a pilot with 40 learners (seed 1000) for P1, P2 and P4 and none for P3, before the full run
  P1         small starting numbers, pay 8 or 10: fewer than 5 % of the learners lift, although the nearest rising table does (pilot 0 of 40)
  P2         small starting numbers: 30 to 70 % lift at a pay of 12 and at least 95 % at 14 (pilot 50 % and 100 %; 100 learners know a share to 5 points)
  P3         five choices in place of three: at a pay of 27 the nearest rising table lifts and fewer than 5 % of the learners do, at 45 at least 95 % do (no pilot)
  P4         entries that are too high count a tenth: at least 95 % lift at a pay of 8 (pilot 40 of 40)
  P5         starting numbers ten times as large, pay 8: more than 2 % and fewer than 25 % lift (pilot 4 of 40)
"""
import json
import sys
import warnings
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

warnings.simplefilter("error")
torch.set_num_threads(1)
here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"66-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


try:
    from scipy.optimize import linprog, nnls
except ImportError:
    linprog = None
rng = np.random.default_rng(660)

# ---------------------------------------------------------------- the solution of a game
x, y, v = s.solve_game(s.CAT)
before = s.solve_game(np.array([[-1, 0.2], [0.2, -1]]))[2]            # (0.2 - 1) / 2
hand = abs(x[0] - 0.4) < 1e-9 and abs(y[0] - 0.6) < 1e-9 and abs(v - 0.2) < 1e-9 and abs(before + 0.4) < 1e-9
if linprog:
    worst = 0
    for _ in range(50 if smoke else 300):
        A = rng.normal(size=rng.integers(2, 6, 2))
        n, m = A.shape
        answer = linprog(np.r_[np.zeros(n), -1], np.c_[-A.T, np.ones(m)], np.zeros(m), np.r_[np.ones(n), 0][None], [1], [(0, None)] * n + [(None, None)])
        worst = max(worst, abs(-answer.fun - s.solve_game(A)[2]), s.gap(A, *s.solve_game(A)[:2]))
    check("correctness", "solution", hand and worst < 1e-8, f"left {x[0]:.3f}, cat left {y[0]:.3f}, value {v:.3f}, a room before it {before:.3f}; largest difference to the linear programs {worst:.0e}")
else:
    check("correctness", "solution", hand, "by hand only, scipy is missing")

# ---------------------------------------------------------------- two learners
half = np.array([0.5, 0.5])
kl = lambda p, q: (p * np.log(p / q)).sum()
far = lambda pair: kl(x, pair[0]) + kl(y, pair[1])
growth, bounds = {}, []
for step in (0.02, 0.1, 0.3, 1.0):
    path = s.duel(s.CAT, half, half, step, 150 if step == 1 else 400)
    d = np.array([far(p) for p in path])
    growth[step] = (d[1:] - d[:-1]).min(), d
small = (0.02, 0.01, 0.005)                                           # near the solution the squared distance grows by 1 + 25 (0.4 x 0.6)^2 step^2 per round
near = np.array([0.41, 0.59]), np.array([0.6, 0.4])
grown = [np.log(far(s.duel(s.CAT, *near, step, round(20 / step) + 1)[-1]) / far(near)) for step in small]
for step in (0.02, 0.1, 0.3):
    for rounds in (100, 1000, 4000):
        mean = [np.mean([p[k] for p in s.duel(s.CAT, half, half, step, rounds)], axis=0) for k in (0, 1)]
        bounds.append((s.gap(s.CAT, *mean), 2 * (np.log(2) / (step * rounds) + step * 9 / 8)))
drift = [g / (25 * 0.24 ** 2 * 20 * step) for g, step in zip(grown, small)]
check("correctness", "drift", all(g[0] > 0 for g in growth.values()) and max(abs(d - 1) for d in drift) < 0.02 and all(a <= b for a, b in bounds),
      f"smallest change of the distance per round {[float(f'{g[0]:.1e}') for g in growth.values()]}; logarithm of the growth over a time of 20 with steps {small}: {np.round(grown, 3).tolist()}, divided by the value by hand {np.round(drift, 3).tolist()}; gaps of the averages {[round(a, 3) for a, _ in bounds]} under {[round(b, 2) for _, b in bounds]}")
ahead = s.duel(s.CAT, half, half, 0.3, 3000, look_ahead=True)[-1]
check("correctness", "ahead", abs(ahead[0][0] - 0.4) < 1e-6 and abs(ahead[1][0] - 0.6) < 1e-6, f"last plans {ahead[0][0]:.6f} and {ahead[1][0]:.6f}")

latest = s.chase(s.CAT, 9)
by_hand = [(0, 0), (1, 0), (1, 1), (0, 1)] * 2 + [(0, 0)]              # caught left, robot goes right; cat follows; robot goes left; cat follows
counted, left_i, left_j = [(0, 0)], [1], [1]                           # against the average: right pays the robot 2c - 1, left 2 - 3c
for _ in range(400):
    c, p = np.mean(left_j), np.mean(left_i)
    left_i.append(int(2 - 3 * c >= 2 * c - 1))
    left_j.append(int(2 * p - 1 >= 1 - 3 * p))
    counted.append((1 - left_i[-1], 1 - left_j[-1]))
gaps = {}
for against in ("latest", "average"):
    for rounds in (100, 10_000):
        path = np.array(s.chase(s.CAT, rounds, against))
        gaps[against, rounds] = s.gap(s.CAT, *(np.bincount(path[:, k], minlength=2) / rounds for k in (0, 1)))
check("correctness", "circles", latest == by_hand and [tuple(map(int, p)) for p in s.chase(s.CAT, 401, "average")] == counted, f"{[tuple(map(int, p)) for p in latest[:5]]}; gaps of the averages {({f'{k[0]} {k[1]}': round(float(g), 4) for k, g in gaps.items()})}")

@lru_cache(None)
def most(habit, rounds):
    if rounds == 0:
        return 0
    cat = 0 if habit >= 0.4 else 1
    return max(s.CAT[mine, cat] + most(habit + 0.5 * ((mine == 0) - habit), rounds - 1) for mine in (0, 1))


check("correctness", "watching", most(0.5, 20) == 30 and most(0.5, 2) == 3, f"best total in 20 rounds {most(0.5, 20):.0f}")

# ---------------------------------------------------------------- the same goal
T = s.table_game()
worst = 0
for _ in range(20):
    hx, hy = rng.normal(size=(2, 3))
    pay = lambda a, b: s.softmax(a) @ T @ s.softmax(b)
    slope = [(pay(hx + e, hy) - pay(hx - e, hy)) / 2e-6 for e in 1e-6 * np.eye(3)]
    after = s.climb(T, s.softmax(hx), s.softmax(hy), 1e-3, 1)[0]
    moved = np.log(after / s.softmax(hx))
    want = 1e-3 * np.array(slope)
    worst = max(worst, np.abs((moved - moved.mean()) - (want - want.mean())).max() / 1e-3)
check("correctness", "climb", worst < 1e-5, f"largest difference of a slope {worst:.0e}")
third = np.full(3, 1 / 3)
lifts = {a: bool(s.climb(s.table_game(a), third, third, 0.05, 3000)[0][0] > 0.99) for a in (8, 11.9, 12.1, 20)}
check("correctness", "threshold", lifts == {8: False, 11.9: False, 12.1: True, 20: True}, f"lifts by pay {lifts}")

design = np.array([[i == a for a in range(3)] + [j == b for b in range(3)] for i, j in product(range(3), repeat=2)], float)
nearest = (design @ np.linalg.lstsq(design, T.ravel(), rcond=None)[0]).reshape(3, 3)
check("correctness", "sum", np.abs(nearest - s.sum_fit(T)).max() < 1e-9, f"entries {s.sum_fit(T)[0, 0]:.2f}, {s.sum_fit(T)[0, 1]:.2f}, {s.sum_fit(T)[1, 1]:.2f}")


def error(fit, table):
    return ((np.asarray(fit) - table) ** 2).sum()


def by_corners(table):
    """The smallest error of a rising table as a constant plus non-negative amounts on upper right corners."""
    n, best = len(table), np.inf
    corners = [c for c in product(range(n + 1), repeat=n) if list(c) == sorted(c, reverse=True)]
    basis = np.array([[j >= c[i] for i in range(n) for j in range(n)] for c in corners], float).T
    basis = np.c_[basis, -np.ones(n * n)]
    for rows, columns in product(permutations(range(n)), repeat=2):
        best = min(best, nnls(basis, table[np.ix_(rows, columns)].ravel())[1] ** 2)
    return best


formula = lambda a, n: (288 * (n - 1) ** 2 / (n + 1), 2 * (n - 1) / (2 * n - 1) * (a + 12) ** 2)
hands = [abs(error(s.rising_fit(s.table_game(a)), s.table_game(a)) - min(formula(a, 3))) for a in (0, 3, 6, 6.9, 7.1, 8, 12, 20)]
if linprog:
    differences = [abs(by_corners(t) - error(s.rising_fit(t), t)) for t in (T, *rng.normal(size=(2 if smoke else 12, 3, 3)))]
    check("correctness", "rising", max(differences) < 1e-7 and max(hands) < 1e-9, f"largest difference to least squares {max(differences):.0e}, to the errors by hand {max(hands):.0e}; at a pay of 8 the error is {error(s.rising_fit(T), T):.0f}, the lifted one by hand 288, the other 320, the table in the paper {error([[-12] * 3, [-12, 0, 0], [-12, 0, 0]], T):.0f}")
else:
    check("correctness", "rising", max(hands) < 1e-9, "by hand only, scipy is missing")

# ---------------------------------------------------------------- the experiment
learners = 4 if smoke else 100
lifted = lambda fits: (fits.reshape(len(fits), -1).argmax(axis=1) == 0).mean()
pays, shares, kept, all_fits = (8, 14) if smoke else tuple(range(2, 21, 2)), {}, {}, []
for spread in (0.1, 1.0):
    for a in pays:
        fits = s.qmix(s.table_game(a), learners, spread=spread, seed=66)
        errors = ((fits - s.table_game(a)) ** 2).sum(axis=(1, 2))
        kinds, counts = np.unique(errors.round(), return_counts=True)
        shares[spread, a], kept[spread, a] = float(lifted(fits)), fits[np.argsort(errors)[len(errors) // 2]]
        all_fits += [(fit, a) for fit in fits]
        print(f"      starting numbers {spread}, pay {a}: {shares[spread, a]:.2f} lift; errors {dict(zip(kinds.tolist(), counts.tolist()))}", flush=True)
weighted = {(w, a): float(lifted(s.qmix(s.table_game(a), learners, weight=w, seed=67))) for w in (0.5, 0.1) for a in (4, 8)}
print("      weights", weighted)


def five(a):
    t = np.zeros((5, 5))
    t[0, :] = t[:, 0] = -12
    t[0, 0] = a
    return t


wide = {a: float(lifted(s.qmix(five(a), learners // 2, seed=68))) for a in (27, 45)}
best_wide = {a: formula(a, 5) for a in (27, 45)}                       # (error of the table that lifts, of the one that does not)
print("      five choices", wide, "errors by hand", best_wide, flush=True)
paper = np.array([[-8.08, -8.08, -8.08], [-8.08, 0.01, 0.03], [-8.08, 0.01, 0.02]])      # QTRAN, table 1f
difference = np.abs(kept[0.1, 8] - paper).max()
check("correctness", "published", difference < 0.15, f"largest difference to the printed table {difference:.3f}")
worst = max(min(max(0, -np.diff(fit[np.ix_(r, c)], axis=0).min(), -np.diff(fit[np.ix_(r, c)], axis=1).min()) for r in permutations(range(3)) for c in permutations(range(3))) for fit, _ in all_fits)
lowest = min(error(fit, s.table_game(a)) - min(formula(a, 3)) for fit, a in all_fits)
check("correctness", "rises", worst < 1e-3 and lowest > -0.05, f"largest step down {worst:.0e} in {len(all_fits)} tables; no error is lower than the exact smallest one, closest {lowest:.3f}")
if not smoke:
    lifts_best = {a: s.rising_fit(s.table_game(a)).argmax() == 0 for a in (8, 10)}
    check("prediction", "P1", max(shares[0.1, 8], shares[0.1, 10]) < 0.05 and all(lifts_best.values()), f"{shares[0.1, 8]:.2f} and {shares[0.1, 10]:.2f} lift, the nearest table does: {all(lifts_best.values())}")
    check("prediction", "P2", 0.3 <= shares[0.1, 12] <= 0.7 and shares[0.1, 14] >= 0.95, f"{shares[0.1, 12]:.2f} at 12, {shares[0.1, 14]:.2f} at 14")
    check("prediction", "P3", wide[27] < 0.05 and wide[45] >= 0.95 and best_wide[27][0] < best_wide[27][1], f"{wide[27]:.2f} at 27 and {wide[45]:.2f} at 45")
    check("prediction", "P4", weighted[0.1, 8] >= 0.95, f"{weighted[0.1, 8]:.2f} lift")
    check("prediction", "P5", 0.02 < shares[1.0, 8] < 0.25, f"{shares[1.0, 8]:.2f} lift")

# ---------------------------------------------------------------- what a judge may know
table = s.judges()
n = 20_000 if smoke else 400_000
low1, low2, go1, go2 = rng.integers(0, 2, (4, n))
r = np.where(go1 & go2, -2, go1 * (1 + 3 * low1) + go2 * (1 + 3 * low2)).astype(float)
def group(*known):
    key = sum(k * 2 ** i for i, k in enumerate(known))
    return (np.bincount(key, r) / np.bincount(key))[key]
signals = [r, r - group(low1), r - group(low1, low2), r - group(low1, low2, go2), group(low1, go1) - group(low1)]
worst = 0
for (name, (mean, variance)), signal in zip(table.items(), signals):
    slope = (go1 - 0.5) * signal
    measured = [slope[low1 == k].mean() for k in (0, 1)]
    spread = sum(((slope[low1 == k] - measured[k]) ** 2).sum() for k in (0, 1)) / n
    worst = max(worst, abs(spread - variance), *(abs(a - b) for a, b in zip(measured, mean)))
own = lambda go: 0.25 * sum((1 - go) * 0.5 * (1 + 3 * b) + go * (0.5 * -2 + 0.5 * 4) for b in (0, 1)) * 2      # the first robot is low, the other goes with 1/2
bend = lambda h: own(1 / (1 + np.exp(-h)))
numerical = (bend(1e-5) - bend(-1e-5)) / 2e-5
check("correctness", "judges", worst < (0.05 if smoke else 0.01) and abs(numerical - table["pay"][0][1]) < 1e-6, f"largest difference to {n} simulated cases {worst:.4f}; slope with a low battery {table['pay'][0][1]:.4f}, numerical {numerical:.4f}; variances {[round(t[1], 3) for t in table.values()]}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

# ---------------------------------------------------------------- what the page and the figures read
paths = {}
for name, step, look in (("0.1", 0.1, False), ("0.3", 0.3, False), ("1", 1.0, False), ("0.3 ahead", 0.3, True)):
    path = np.array([[a[0], b[0]] for a, b in s.duel(s.CAT, half, half, step, 401, look)])
    mean = path.cumsum(axis=0) / np.arange(1, 402)[:, None]
    both = lambda q: s.gap(s.CAT, np.array([q[0], 1 - q[0]]), np.array([q[1], 1 - q[1]]))
    paths[name] = {"plans": path.round(4).tolist(), "means": mean.round(4).tolist(), "gaps": [[round(float(both(a)), 3), round(float(both(b)), 3)] for a, b in zip(path, mean)]}
if not smoke:
    lift = {str(a): {"sum": s.sum_fit(s.table_game(a)).round(2).tolist(), "rising": s.rising_fit(s.table_game(a)).round(2).tolist(), "qmix": (kept[0.1, a].round(2) + 0.0).tolist(), "share": shares[0.1, a],
                     "errors": [round(float(error(f, s.table_game(a))), 1) for f in (s.sum_fit(s.table_game(a)), s.rising_fit(s.table_game(a)), kept[0.1, a])]} for a in pays}
    (here / "data/together.json").write_text(json.dumps({"cat": {"pays": s.CAT.tolist(), "left": 0.6, "rate": 0.5}, "paths": paths, "lift": lift}) + "\n")
    np.savez_compressed(here / "data/figures.npz", pays=np.array(pays), small=np.array([shares[0.1, a] for a in pays]), large=np.array([shares[1.0, a] for a in pays]), **{f"path {k}": np.array(p["plans"]) for k, p in paths.items()})
results.update(shares={f"{k[0]} {k[1]}": sh for k, sh in shares.items()}, weighted={f"{k[0]} {k[1]}": sh for k, sh in weighted.items()}, wide=wide, judges={k: [np.round(m, 4).tolist(), round(var, 4)] for k, (m, var) in table.items()})

chance = lambda q, a: q * a - 12 * (1 - q) + 12 * q                   # what lifting brings more than sweeping if the other lifts with q
seesaw = [s.climb(T, np.array([p, (1 - p) / 2, (1 - p) / 2]), np.array([q, (1 - q) / 2, (1 - q) / 2]), 0.05, 2000)[0][0] > 0.9 for p, q in ((0.3, 0.5), (0.35, 0.4))]
border = lambda n: ((formula(0, n)[0]) / (2 * (n - 1) / (2 * n - 1))) ** 0.5 - 12
want = {"judges": [1.21, 1.04, 1.00, 0.87, 0.00], "slopes": [-0.44, -0.06], "sum": [-6.22, -4.89, -3.56], "gaps": [0.5, 0.18, 0.017], "average, step 0.02": [0.012, 0.06], "borders": [6.97, 17.4], "3/8": 0, "seesaw": [True, False], "gap of the last plans": [0.5, 1.44]}
real = {"judges": [round(t[1], 2) for t in table.values()], "slopes": [round(m, 2) for m in table["pay"][0]], "sum": [round(float(s.sum_fit(T)[k]), 2) for k in ((0, 0), (0, 1), (1, 1))],
        "gaps": [round(float(gaps["latest", 10_000]), 2), round(float(gaps["average", 100]), 2), round(float(gaps["average", 10_000]), 3)], "average, step 0.02": [round(float(bounds[2][0]), 3), round(float(bounds[2][1]), 2)], "borders": [round(border(3), 2), round(border(5), 1)],
        "3/8": round(chance(3 / 8, 8), 9), "seesaw": [bool(b) for b in seesaw], "gap of the last plans": [round(paths["0.1"]["gaps"][k][0], 2) for k in (0, 400)]}
if not smoke:
    want |= {"small": [0, 0, 0.48, 1, 1, 1, 1], "large": [0.03, 0.13, 0.92], "weights": [1, 1], "five": [0, 1]}
    real |= {"small": [shares[0.1, a] for a in (8, 10, 12, 14, 16, 18, 20)], "large": [shares[1.0, a] for a in (8, 10, 18)], "weights": [weighted[0.1, a] for a in (4, 8)], "five": [wide[27], wide[45]]}
wrong = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
