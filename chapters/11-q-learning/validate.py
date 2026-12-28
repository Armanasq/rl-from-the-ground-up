"""Checks of chapter 11.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  update     2.00, 0.30, 0.90, 1.00, 5.00 give the target 5.50, the error 3.50 and the new value 3.05, worked by hand
  exact      the exact table against a map typed again here
  finds it   with shrinking steps the table of a stumbling learner approaches the exact one; a second version written here agrees
  constant   with a constant step size it does not
  start      the table of q_learning in scratch.py after 20 000 episodes against the exact one
  mask       a program that adds the next value at an end finds the exact values of the wrong problem, computed here
  cliff      the greedy route has 13 moves; the total with errors is near the exact worth of the edge
  two rooms  share of visits to B against a second version written here, and about 5 points too many (Sutton and Barto, p. 135)
  maximum    the largest of ten averages of noise: 1.5388 standard deviations, a tabulated constant
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  page       data/q.json against the map typed here
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-28 before they were computed
  P1         a stumbling learner with step size 0.1 needs between 2000 and 5000 moves until all 8 arrows are right (guess: 3000)
  P2         on the cliff Q-learning gets between -55 and -45 in episodes 401 to 500 (guess: -50)
  P3         the second opinion is too low if one choice is really better: its average is below 0.4 for one machine at 0.5 and nine at 0, 5 pulls each
"""
import json
import random
import sys
from math import sqrt
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
N = 100 if smoke else 1000
results = {"learners": N, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"11-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


q = np.array([[2.0, 0.0], [5.0, 1.0]])
s.q_learning_update(q, 0, 0, 1.0, 1, False, 0.3, 0.9)
end = np.array([[2.0, 0.0]])
s.q_learning_update(end, 0, 0, 1.0, None, True, 0.3, 0.9)
check("correctness", "update", abs(q[0, 0] - 3.05) < 1e-12 and abs(end[0, 0] - 1.7) < 1e-12 and q[1].tolist() == [5, 1], f"{q[0, 0]:.2f}, at an end {end[0, 0]:.2f}")

# ---------------------------------------------------------------- the flat typed again: up, down, left, right; ends are 8, 9, 10
NEXT = np.array([["ABCDEFGHsxc".index(x) for x in row] for row in ("ADAB", "BBAC", "CEBs", "AFDD", "CHEx", "DFFG", "GGFH", "EHGc")])
CHANCE = np.array([[.8, 0, .1, .1], [0, .8, .1, .1], [.1, .1, .8, 0], [.1, .1, 0, .8]])
PAY = np.array([-1.0] * 8 + [3, -10, 10])


def exact(gamma=1, after=0):
    q = np.zeros((8, 4))
    for _ in range(3000):
        v = np.append(q.max(1), [after] * 3)
        q = (PAY[NEXT] + gamma * v[NEXT]) @ CHANCE.T
    return q


truth = exact()
check("correctness", "exact", np.allclose(truth, s.best_table(s.Flat()), atol=1e-9) and np.allclose(truth.max(1).round(2), [4.12, 3.46, 4.71, 5.45, 6.21, 6.70, 8.11, 9.36]), str(truth.max(1).round(2)))


def stumble(moves, step, seed, gamma=1, start=0.0, mask=True, learners=N):
    """Many learners at once, each in its own flat, all moving at random. Yields the tables after every move."""
    r = np.random.default_rng(seed)
    q, n, x, me = np.full((learners, 11, 4), start, float), np.zeros((learners, 8, 4)), np.zeros(learners, int), np.arange(learners)
    if mask:
        q[:, 8:] = 0
    slip = CHANCE.cumsum(1)
    for k in range(1, moves + 1):
        a = r.integers(4, size=learners)
        side = (r.random(learners)[:, None] > slip[a]).sum(1).clip(max=3)
        new = NEXT[x, side]
        n[me, x, a] += 1
        size = step(n[me, x, a])
        q[me, x, a] += size * (PAY[new] + gamma * q[me, new].max(1) - q[me, x, a])
        x = np.where(new > 7, 0, new)
        yield k, q[:, :8]


typical = lambda q: np.sqrt(((q - truth) ** 2).mean((1, 2)))
names, each = ["0.5", "0.1", "0.02", "1/n", "n^-0.7"], 40 if smoke else 200
group, me = np.repeat(np.arange(5), each), np.arange(5 * each)
steps = lambda n: np.stack([0 * n + .5, 0 * n + .1, 0 * n + .02, 1 / n, n ** -0.7])[group, me]
last, curves, mean_table, high = 10_000 if smoke else 100_000, {k: {} for k in names}, {}, {}
points = {int(round(10 ** (e / 4))) for e in range(8, 21)}
for k, q in stumble(last, steps, 11, learners=5 * each):
    if k in points:
        for i, name in enumerate(names):
            curves[name][k] = float(typical(q[group == i]).mean())
            high[name] = float((q[group == i].max(2).mean(0) - truth.max(1)).mean())
            mean_table[name, k] = float(np.sqrt(((q[group == i].mean(0) - truth) ** 2).mean()))
# the noise left by step sizes n^-0.7 falls like the root of the step size, so ten times the moves divide it by 10^0.35 = 2.24
gain = {k: curves[k][last // 10] / curves[k][last] for k in ("0.5", "n^-0.7")}
check("correctness", "finds it", gain["n^-0.7"] > 0.9 * 10 ** 0.35 and mean_table["n^-0.7", last] < curves["n^-0.7"][last] / 3, f"typical error {curves['n^-0.7'][last]:.3f}, divided by {gain['n^-0.7']:.2f}; error of the average table {mean_table['n^-0.7', last]:.3f}")
check("correctness", "constant", 0.9 < gain["0.5"] < 1.1, f"typical error {curves['0.5'][last]:.2f}, error of the average table {mean_table['0.5', last]:.2f}, best values too high by {high['0.5']:.2f}")
learned, _ = s.q_learning(s.Flat(), 2000 if smoke else 20_000, lambda n: n ** -0.7, 1.0)
check("correctness", "start", sqrt(((learned - truth) ** 2).mean()) < (0.8 if smoke else 0.25), f"typical error {sqrt(((learned - truth) ** 2).mean()):.2f}")

wrong, faulty = {g: exact(g, 10) for g in (1, 0.9)}, {}           # ends that are worth 10 more
two = np.repeat([1, 0.9], 50)
for k, q in stumble(20_000 if smoke else 100_000, lambda n: n ** -0.7, 12, two, 10.0, False, 100):
    pass
for g in wrong:
    faulty[g] = float(np.sqrt(((q[two == g] - wrong[g]) ** 2).mean()))
arrows = {g: ("".join("udlr"[a] for a in exact(g).argmax(1)), "".join("udlr"[a] for a in wrong[g].argmax(1))) for g in wrong}
check("correctness", "mask", max(faulty.values()) < (0.6 if smoke else 0.2) and np.allclose(wrong[1], truth + 10), f"distance to the wrong problem {faulty}, right and wrong arrows {arrows}")

# ---------------------------------------------------------------- the stumbling learner
first, right = np.zeros(N), truth.argmax(1)
share = {}
for k, q in stumble(30_000, lambda n: 0.1, 13):
    good = (q.argmax(2) == right).sum(1)
    first[(first == 0) & (good == 8)] = k
    if k in (100, 1000, 3000, 10_000, 30_000):
        share[k] = (float(good.mean()), float((good == 8).mean()))
median = float(np.median(np.where(first == 0, np.inf, first)))

# ---------------------------------------------------------------- the cliff
env, late, online = s.cliff["Cliff"](), {}, 0
for name, learn in (("Q-learning", s.q_on_cliff), ("Sarsa", s.cliff["sarsa"])):
    totals, lengths = [], []
    for seed in range(10 if smoke else 100):
        r, t = random.Random(seed), s.cliff["table"]()
        totals.append([learn(env, t, 0.5, 0.1, r) for _ in range(500)][400:])
        lengths.append(len(s.cliff["path"](env, t)) - 1)
    late[name] = (float(np.mean(totals)), float(np.mean(totals, axis=1).std() / sqrt(len(totals))), sum(x == 13 for x in lengths) / len(lengths))
edge = s.cliff["worth"](env, s.cliff["best_soft"](env, 1e-9), 0.1)
check("correctness", "cliff", late["Q-learning"][2] > 0.85 and abs(late["Q-learning"][0] - edge) < 8, f"{late}, exact worth of the best table for a driver with errors {edge:.1f}")


# ---------------------------------------------------------------- two rooms, all learners at once
def left(double, episodes, learners, seed):
    r, me = np.random.default_rng(seed), np.arange(learners)
    A, B = np.zeros((2, learners, 2)), np.zeros((2, learners, 10))
    greedy = lambda table: np.where(r.random(learners) < .1, r.integers(table.shape[1], size=learners), (table + 1e-9 * r.random(table.shape)).argmax(1))
    went, belief = [], []
    for _ in range(episodes):
        go = greedy(A.sum(0) if double else A[0]) == 1
        i = r.integers(2, size=learners) if double else np.zeros(learners, int)
        j = 1 - i if double else i
        A[i, me, 1] += np.where(go, .1 * (B[j, me, B[i, me].argmax(1)] - A[i, me, 1]), 0)
        b = greedy(B.sum(0) if double else B[0])
        i = r.integers(2, size=learners) if double else i
        B[i, me, b] += np.where(go, .1 * (r.normal(-.1, 1, learners) - B[i, me, b]), 0)
        went.append(go.mean())
        belief.append(float(A.mean(0)[:, 1].mean() if double else A[0][:, 1].mean()))
    return np.array(went), np.array(belief)


mine, theirs, entered, believed = {}, {}, {}, {}
for double in (False, True):
    went, belief = left(double, 300, 20 * N, 14)
    entered[double], believed[double] = went.round(4).tolist(), belief.round(4).tolist()
    mine[double] = (float(went.max()), float(went[250:].mean()), float(belief.max()), float(belief[-1]))
    runs = np.array([s.two_rooms(double, 300, random.Random(k))[0] for k in range(5 * N)])
    theirs[double] = (float(runs[:, 250:].mean()), float(runs[:, 250:].mean(1).std() / sqrt(len(runs))))
check("correctness", "two rooms", all(abs(mine[d][1] - theirs[d][0]) < 4.5 * theirs[d][1] for d in mine) and 0.08 < mine[False][1] < 0.13, f"entered B in episodes 251 to 300: plain {mine[False][1]:.3f} ({theirs[False][0]:.3f}), double {mine[True][1]:.3f} ({theirs[True][0]:.3f}); most in any episode {mine[False][0]:.2f}, {mine[True][0]:.2f}")

rng = np.random.default_rng(15)
guess = {}
for name, means in (("all at 0", [0] * 10), ("one at 0.5", [0.5] + [0] * 9)):
    sample = np.array([s.forecast(means, 5, rng) for _ in range(20 * N)])
    guess[name] = (*sample.mean(0).round(3).tolist(), float(sample.std(0).max() / sqrt(len(sample))))
check("correctness", "maximum", abs(guess["all at 0"][0] - 1.5388 / sqrt(5)) < 4 * guess["all at 0"][2] and abs(guess["all at 0"][1]) < 4 * guess["all at 0"][2], str(guess))
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")
page = json.loads((here / "data/q.json").read_text())
ok = True
for i, room in enumerate("ABCDEFGH"):
    for j, a in enumerate(("up", "down", "left", "right")):
        row = {}
        for p, n in zip(CHANCE[j], NEXT[i]):
            row["ABCDEFGHsxc"[n]] = row.get("ABCDEFGHsxc"[n], 0) + p
        got = {n: p for p, n in page["next"][room][a]}
        ok &= all(abs(got.get(n, 0) - p) < 1e-9 for n, p in row.items()) and abs(page["exact"][room][a] - truth[i, j]) < 1e-3
check("correctness", "page", ok, "32 rows")

# ---------------------------------------------------------------- who learns more from the same number of moves?
def follower(seed, moves=10_000):
    """Q-learning that follows its own table with epsilon 0.1. How many arrows are right after so many moves?"""
    r, q, x = random.Random(seed), np.zeros((8, 4)), 0
    for _ in range(moves):
        a = r.randrange(4) if r.random() < 0.1 else int(q[x].argmax())
        new = r.choices(NEXT[x], CHANCE[a])[0]
        q[x, a] += 0.1 * (PAY[new] + (0 if new > 7 else q[new].max()) - q[x, a])
        x = 0 if new > 7 else new
    return (q.argmax(1) == right).sum(), q[0].argmax() == right[0]


followers = np.array([follower(k) for k in range(10 if smoke else 100)])
results["followers"] = [float(followers[:, 0].mean()), float((followers[:, 0] == 8).mean()), float(followers[:, 1].mean())]

# ---------------------------------------------------------------- the three numbers of the learner
sweep = {}
for name, settings in {"alpha": [(a, 0.1) for a in (0.02, 0.1, 0.5, 1.0)], "epsilon": [(0.1, e) for e in (0, 0.01, 0.1, 0.5)]}.items():
    for alpha, epsilon in settings:
        t = np.array([s.q_learning(s.Flat(), 300, alpha, epsilon, seed=k)[1] for k in range(5 if smoke else 60)])
        sweep[f"{alpha} {epsilon}"] = (float(t[:, :50].mean()), float(t[:, 200:].mean()), float(t[:, 200:].mean(1).std() / sqrt(len(t))))
(here / "data/two.json").write_text(json.dumps({"entered": [entered[False], entered[True]], "believed": [believed[False], believed[True]]}) + "\n") if not smoke else None
results.update(curves=curves, high=high, mean_table={k: mean_table[k, last] for k in names}, share=share, median=median, late=late, edge=edge, two={"plain": mine[False], "double": mine[True]}, guess=guess, arrows={str(k): v for k, v in arrows.items()}, sweep=sweep)
print(json.dumps({k: v for k, v in results.items() if k != "checks"}))
P = np.array([[CHANCE[:, :].mean(0) @ (NEXT[i] == n) for n in range(11)] for i in range(8)])
wander = np.linalg.solve(np.eye(8) - P[:, :8], np.column_stack([np.ones(8), P[:, 9]]))[0]
want = {"exact A": 4.12, "wandering": [27, 0.25], "wrong arrows": ["A", "C"]}
real = {"exact A": round(truth.max(1)[0], 2), "wandering": [int(wander[0]), round(wander[1], 2)], "wrong arrows": [room for room, a, b in zip("ABCDEFGH", *arrows[0.9]) if a != b] if arrows[1][0] == arrows[1][1] else None}
if not smoke:                                                    # simulated numbers of the text, with the digits it gives
    want |= {"median": 3756, "all right": [0.65, 0.35], "1/n": [1.1, 0.18], "too high": [0.72, 0.15, 0.0], "cliff": [-50, -27, 1.0, 0.0], "machines": [0.69, 0.80, 0.19], "into B": 94,
             "dials": [[-6.3, .2], [-2.7, .3], [-1.3, 1.1], [-3.1, -3.4], [-2.2, .6], [-2.0, .7], [-5.4, -2.7]]}
    real |= {"median": median, "all right": [round(share[10_000][1], 2), round(results["followers"][1], 2)], "1/n": [round(curves["1/n"][last], 1), round(curves["n^-0.7"][last], 2)], "too high": [round(high[k], 2) + 0.0 for k in ("0.5", "0.1", "n^-0.7")],
             "cliff": [round(late["Q-learning"][0]), round(late["Sarsa"][0]), late["Q-learning"][2], late["Sarsa"][2]], "machines": [round(guess["all at 0"][0], 2), *(round(x, 2) for x in guess["one at 0.5"][:2])], "into B": round(100 * mine[False][0]),
             "dials": [[round(sweep[k][0], 1), round(sweep[k][1], 1)] for k in ("0.02 0.1", "0.1 0.1", "0.5 0.1", "1.0 0.1", "0.1 0", "0.1 0.01", "0.1 0.5")]}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
check("prediction", "P1", 2000 <= median <= 5000, f"median {median:.0f} moves")
check("prediction", "P2", -55 <= late["Q-learning"][0] <= -45, f"{late['Q-learning'][0]:.1f} ± {late['Q-learning'][1]:.1f}")
check("prediction", "P3", guess["one at 0.5"][1] < 0.4, f"{guess['one at 0.5'][1]:.2f}, the plain maximum {guess['one at 0.5'][0]:.2f}, the truth 0.5")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
