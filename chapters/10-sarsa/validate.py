"""Checks of chapter 10.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  routes     13, 15 and 17 moves without errors, counted on the map; the shortest route by a search written here
  drives     exact totals of the three routes with errors against a simulator written here with its own map
  best soft  no single change of action improves the best policy for a player who errs, 3 values of epsilon; its table against simulated drives
  learned    Sarsa and Expected Sarsa with shrinking steps find the values of that policy, not those of the best player without errors
  mean       the target of Expected Sarsa is the mean of the targets of Sarsa
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  page       data/cliff.json against the simulator
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-28 before they were computed
  P1         the best route leaves the edge at an epsilon between 0.005 and 0.01 (guess: 0.008)
  P2         the mistake of drawing the next action twice changes the total of episodes 401 to 500 by less than 2 points
  P3         with step size 0.5 more than half of the Sarsa learners end on the top row, which is not the best one at epsilon 0.1
"""
import json
import random
import sys
from collections import Counter, deque
from math import sqrt
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
LEARNERS, DRIVES = (10, 2000) if smoke else (100, 40_000)
results = {"learners": LEARNERS, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"10-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- the map typed again: numbers 0 to 47, row by row
MAP = "............" * 3 + "SxxxxxxxxxxG"


def go(n, a):                                                    # up, down, left, right as 0 to 3
    n = [n - 12 if n > 11 else n, n + 12 if n < 36 else n, n - 1 if n % 12 else n, n + 1 if n % 12 < 11 else n][a]
    return (36, -100, False) if MAP[n] == "x" else (n, -1, MAP[n] == "G")


distance, queue = {36: 0}, deque([36])
while queue:
    n = queue.popleft()
    for a in range(4):
        m, r, _ = go(n, a)
        if r == -1 and m not in distance:
            distance[m] = distance[n] + 1
            queue.append(m)
env = s.Cliff()
number = lambda state: 12 * state[0] + state[1]
same = all((number(env.move(x, a)[0]), *env.move(x, a)[1:]) == go(number(x), i) for x in env.states for i, a in enumerate(s.ACTIONS))
plain = [s.worth(env, s.drive(row), 0) for row in (2, 1, 0)]
check("correctness", "routes", same and distance[47] == 13 and np.allclose(plain, [-13, -15, -17]), f"148 moves agree, totals {np.round(plain, 2)}")

rng = random.Random(100)


def simulate(plan, epsilon, n):
    totals = []
    for _ in range(n):
        x, total, over = 36, 0, False
        while not over:
            x, r, over = go(x, rng.randrange(4) if rng.random() < epsilon else rng.choice(plan[x]))
            total += r
        totals.append(total)
    return np.mean(totals), np.std(totals) / sqrt(n)


plan_of = lambda q: {number(x): [i for i, a in enumerate(s.ACTIONS) if q[x][a] > max(q[x].values()) - 1e-9] for x in q}
z, told = [], []
for row in (2, 1, 0):
    for epsilon in (0.05, 0.1, 0.2):
        mean, error = simulate(plan_of(s.drive(row)), epsilon, DRIVES // 4)
        real = s.worth(env, s.drive(row), epsilon)
        z.append(abs(mean - real) / error)
        told.append(f"{mean:.1f} ({real:.1f})")
check("correctness", "drives", max(z) < 4, f"{', '.join(told)}; largest deviation {max(z):.1f} standard errors")

ok, told = True, []
for epsilon in (0.02, 0.1, 0.2):
    q = s.best_soft(env, epsilon)
    top = s.worth(env, q, epsilon)
    for x in env.states:
        for a in s.ACTIONS:
            other = {y: dict(v) for y, v in q.items()}
            other[x][a] = max(q[x].values()) + 1
            ok &= s.worth(env, other, epsilon) <= top + 1e-7
    mean, error = simulate(plan_of(q), epsilon, DRIVES)
    ok &= abs(mean - top) < 4 * error and abs(s.expected_value(q, env.start, epsilon) - top) < 1e-6
    told.append(f"{epsilon}: {mean:.2f} ± {error:.2f} ({top:.2f})")
check("correctness", "best soft", ok, "; ".join(told))

# ---------------------------------------------------------------- do the learners find it?
soft, hard = s.best_soft(env, 0.1), s.best_soft(env, 1e-12)
route = [(3, 0), (2, 0), (1, 0)] + [(1, c) for c in range(1, 11)]


def shrinking(expected, seed, steps):
    """Learning with step sizes n^-0.7, started in random fields so that every pair is tried often."""
    r, q, n = random.Random(seed), s.table(-20.0), Counter()
    x = r.choice(env.states)
    a = s.choose(q, x, 0.1, r)
    for _ in range(steps):
        new, reward, over = env.move(x, a)
        b = None if over else s.choose(q, new, 0.1, r)
        n[x, a] += 1
        target = reward + (0 if over else s.expected_value(q, new, 0.1) if expected else q[new][b])
        q[x][a] += n[x, a] ** -0.7 * (target - q[x][a])
        x, a = (new, b) if not over and r.random() > 0.05 else (lambda y: (y, r.choice(s.ACTIONS)))(r.choice(env.states))
    return q


gaps = {}
for expected in (False, True):
    q = shrinking(expected, 5, 300_000 if smoke else 3_000_000)
    v = lambda t, x: max(t[x].values())
    # in every field of the route the learned value is at least four times closer to the one than to the other
    gaps["Expected Sarsa" if expected else "Sarsa"] = (max(abs(v(q, x) - v(soft, x)) for x in route), max(abs(v(q, x) - v(soft, x)) / abs(v(q, x) - v(hard, x)) for x in route))
check("correctness", "learned", all(ratio < 0.25 for _, ratio in gaps.values()), ", ".join(f"{k}: at most {a:.2f} from the values with errors, {ratio:.2f} of the distance to those without" for k, (a, ratio) in gaps.items()))

x = (2, 5)
draws = np.array([-1 + soft[x][s.choose(soft, x, 0.1, rng)] for _ in range(DRIVES)])
want_ = -1 + s.expected_value(soft, x, 0.1)
check("correctness", "mean", abs(draws.mean() - want_) < 4 * draws.std() / sqrt(DRIVES), f"mean {draws.mean():.2f}, target of Expected Sarsa {want_:.2f}, standard deviation {draws.std():.1f}")
exact_sd = float(np.sqrt(sum((0.025 + 0.9 * (a == max(soft[x], key=soft[x].get))) * (-1 + soft[x][a] - want_) ** 2 for a in s.ACTIONS)))
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")
page = json.loads((here / "data/cliff.json").read_text())
z = []
for e in ("0.05", "0.16", "0.3"):
    for row in (2, 1, 0):
        mean, error = simulate(plan_of(s.drive(row)), float(e), DRIVES // 20)
        z.append(abs(mean - page[e][str(row)]) / error)
check("correctness", "page", max(z) < 4 and len(page) == 31, f"largest deviation {max(z):.1f} standard errors")

# ---------------------------------------------------------------- experiments
highest = lambda q: min(r for r, _ in s.path(env, q)) if s.path(env, q)[-1] == env.goal else "none"
low, high = 1e-4, 0.05
for _ in range(20):
    middle = (low + high) / 2
    low, high = (low, middle) if highest(s.best_soft(env, middle)) < 2 else (middle, high)
leave = high
low, high = 0.1, 0.3
for _ in range(20):
    middle = (low + high) / 2
    low, high = (low, middle) if highest(s.best_soft(env, middle)) < 1 else (middle, high)
up = high


def many(learn, alpha, episodes, epsilon=lambda k: 0.1):
    totals, rows = [], Counter()
    for seed in range(LEARNERS):
        r, q = random.Random(seed), s.table()
        totals.append([learn(env, q, alpha, epsilon(k), r) for k in range(1, episodes + 1)])
        rows[str(highest(q))] += 1
    return np.array(totals), rows


late, early, rows = {}, {}, {}
for learn in (s.sarsa, s.expected_sarsa, s.forgetful):
    for alpha in (0.1, 0.5, 0.9) if learn is not s.forgetful else (0.5,):
        t, found = many(learn, alpha, 500)
        name = f"{learn.__name__} {alpha}"
        late[name] = (float(t[:, 400:].mean()), float(t[:, 400:].mean(1).std() / sqrt(LEARNERS)))
        early[name], rows[name] = float(t[:, :100].mean()), dict(found)
fading = {}
for first in (1, 0.1, 0.005):                                    # epsilon falls from here to a thirtieth of it; no noise in the targets, starts everywhere
    lengths = Counter()
    for seed in range(3 if smoke else 10):
        r, q = random.Random(seed), s.table()
        for k in range(1, 801 if smoke else 4001):
            epsilon, x, over = first * 140 / (140 + k), r.choice(env.states), False
            while not over:
                a = s.choose(q, x, epsilon, r)
                new, reward, over = env.move(x, a)
                q[x][a] = reward + (0 if over else s.expected_value(q, new, epsilon))
                x = new
        lengths[str(len(s.path(env, q)) - 1)] += 1
    fading[str(first)] = dict(lengths)
results.update(leave=leave, up=up, late=late, early=early, rows=rows, fading=fading, sd=exact_sd, best={e: page[e]["best"] for e in ("0.0", "0.1")}, gaps=gaps)
print(json.dumps({k: v for k, v in results.items() if k != "checks"}))


class Mild(s.Cliff):
    def move(self, state, action):
        new, reward, over = super().move(state, action)
        return new, max(reward, -10), over


late_soft = s.best_soft(env, 0.0037)
want = {"drives at 0.1": [-51.8, -21.1, -22.3], "best at 0.1": -20.7, "leave, up": [0.0076, 0.157], "sd": 17, "right in (2, 1)": -12, "mild": [-20.2, -17.7, -19.6], "best rows at the last epsilon": [1, 2, 2]}
real = {"drives at 0.1": [round(page["0.1"][str(r)], 1) for r in (2, 1, 0)], "best at 0.1": round(page["0.1"]["best"], 1), "leave, up": [round(leave, 4), round(up, 3)], "sd": round(exact_sd),
        "right in (2, 1)": round(late_soft[2, 1]["right"]), "mild": [round(s.worth(Mild(), s.drive(r), 0.1), 1) for r in (2, 1, 0)], "best rows at the last epsilon": [highest(s.best_soft(env, e)) for e in (0.034, 0.0034, 0.0002)]}
if not smoke:                                                    # simulated numbers of the text, with the digits it gives
    want |= {"top row": [85, 1], "middle row": 93, "expected": 100, "twice": [-27.3, 0.7, -25.3, 0.5], "fading": {"1": {"17": 10}, "0.1": {"15": 10}, "0.005": {"13": 10}}, "gap": 0.06}
    real |= {"top row": [rows["sarsa 0.5"]["0"], rows["sarsa 0.1"]["0"]], "middle row": rows["sarsa 0.1"]["1"], "expected": rows["expected_sarsa 0.5"]["1"],
             "twice": [round(x, 1) for x in (*late["sarsa 0.5"], *late["forgetful 0.5"])], "fading": fading, "gap": round(gaps["Sarsa"][0], 2)}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
check("prediction", "P1", 0.005 <= leave <= 0.01, f"{leave:.4f}")
check("prediction", "P2", abs(late["sarsa 0.5"][0] - late["forgetful 0.5"][0]) < 2, f"{late['sarsa 0.5'][0]:.2f} ± {late['sarsa 0.5'][1]:.2f} against {late['forgetful 0.5'][0]:.2f} ± {late['forgetful 0.5'][1]:.2f}")
check("prediction", "P3", rows["sarsa 0.5"].get("0", 0) > LEARNERS / 2, str(rows["sarsa 0.5"]))
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
