"""Checks of chapter 12.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  exact      -0.9 to 0.9 for the 19 rooms against the equations solved here
  ends       one step is the TD of chapter 09, and as many steps as the run has is its Monte Carlo; lambda 0 and 1 in the same way
  waiting    n_step_td against the algorithm that runs during the walk, with a memory of n steps, typed here
  mixture    the lambda target against the weighted sum of all n-step targets, 200 random runs, with and without an end
  two views  with a table that stays fixed during the run, traces and lambda targets give the same changes, 200 random runs
  shrink     the average n-step target is closer to the truth by a factor gamma^n in the worst room, computed with the exact chain
  grid       learners in the grid against scratch.py, same walks; an intermediate n is best (Sutton and Barto, p. 145)
  floor      99 rooms, 27 moves by a search written here; Sarsa with traces finds them
  any step   between step sizes 0.1 and 0.9 the moves on the floor stay within 3 standard errors
  one run    a first run that reaches the charger changes one value without traces and more with them; one that does not changes none
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-28 before they were computed
  P1         the best TD(lambda) has an error within 5 % of the best n-step method
  P2         forgetting to reset the traces between walks raises the error by at least 10 % at lambda 0.9 and step size 0.1
"""
import json
import random
import runpy
import sys
from collections import deque
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
REPEATS = 20 if smoke else 200
results = {"repeats": REPEATS, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"12-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


P = np.diag(np.full(18, .5), 1) + np.diag(np.full(18, .5), -1)
r1 = np.zeros(19)
r1[0], r1[-1] = -.5, .5
exact = np.linalg.solve(np.eye(19) - P, r1)
check("correctness", "exact", np.allclose(exact, list(s.TRUE.values())), f"{exact[0]:.1f} to {exact[-1]:.1f}")

nine, rng = runpy.run_path(str(here / "../09-errors/scratch.py")), random.Random(120)


def anything(ends):
    """A random run through five states with random rewards."""
    n = rng.randint(1, 25)
    names = [rng.choice("abcde") for _ in range(n + 1)]
    return [(names[t], rng.gauss(0, 1), names[t + 1], ends and t == n - 1) for t in range(n)], {x: rng.gauss(0, 2) for x in "abcde"}


gap = dict.fromkeys(("ends", "waiting", "mixture", "two views"), 0.0)
distance = lambda a, b: max(abs(a[x] - b[x]) for x in a)


def while_walking(v, run, n, alpha, gamma):
    states, rewards, T, t = [run[0][0]], [None], len(run), 0         # Sutton and Barto, p. 144, with indices as printed there
    while True:
        if t < T:
            states.append(run[t][2])
            rewards.append(run[t][1])
        tau = t - n + 1
        if tau >= 0:
            G = sum(gamma ** (i - tau - 1) * rewards[i] for i in range(tau + 1, min(tau + n, T) + 1))
            if tau + n < T or (tau + n == T and not run[-1][3]) or (tau + n > T and not run[-1][3]):
                m = min(tau + n, T)
                G += gamma ** (m - tau) * v[states[m]]
            v[states[tau]] += alpha * (G - v[states[tau]])
        if tau == T - 1:
            return
        t += 1


for k in range(200):
    run, v = anything(k % 2)
    g, n, lam = rng.random(), rng.randint(1, 8), rng.random()
    a, b = dict(v), dict(v)
    s.n_step_td(a, run, 1, 0.3, g), nine["td"](b, run, 0.3, g)
    gap["ends"] = max(gap["ends"], distance(a, b))
    a, b = dict(v), dict(v)
    s.td_lambda(a, run, 0.3, 0, g), nine["td"](b, run, 0.3, g)
    gap["ends"] = max(gap["ends"], distance(a, b))
    if run[-1][3]:
        a, b = dict(v), dict(v)
        s.n_step_td(a, run, 99, 0.3, g), nine["monte_carlo"](b, run, 0.3, g)
        whole = [sum(g ** (j - t) * run[j][1] for j in range(t, len(run))) for t in range(len(run))]
        gap["ends"] = max(gap["ends"], distance(a, b), np.abs(np.array(s.lambda_targets(v, run, 1, g)) - whole).max())
    a, b = dict(v), dict(v)
    s.n_step_td(a, run, n, 0.3, g), while_walking(b, run, n, 0.3, g)
    gap["waiting"] = max(gap["waiting"], distance(a, b))
    values = [v[x[0]] for x in run] + [0 if run[-1][3] else v[run[-1][2]]]
    for t, target in enumerate(s.lambda_targets(v, run, lam, g)):
        left = len(run) - t
        mixed = sum((1 - lam) * lam ** (m - 1) * solutions.n_step([x[1] for x in run], values, t, m, g) for m in range(1, left)) + lam ** (left - 1) * solutions.n_step([x[1] for x in run], values, t, left, g)
        gap["mixture"] = max(gap["mixture"], abs(mixed - target))
    forward, backward, trace = dict.fromkeys(v, 0.0), dict.fromkeys(v, 0.0), dict.fromkeys(v, 0.0)
    for step, target in zip(run, s.lambda_targets(v, run, lam, g)):
        forward[step[0]] += target - v[step[0]]
    for state, reward, new, over in run:
        trace[state] += 1
        for x in v:
            backward[x] += (reward + (0 if over else g * v[new]) - v[state]) * trace[x]
            trace[x] *= g * lam
    gap["two views"] = max(gap["two views"], distance(forward, backward))
for name, worst in gap.items():
    check("correctness", name, worst < 1e-9, f"largest difference {worst:.0e}")

ok = True
for g in (1, 0.9):
    truth = np.linalg.solve(np.eye(19) - g * P, r1)
    for _ in range(20):
        v = truth + np.random.default_rng(rng.randrange(10 ** 6)).normal(size=19)
        x = v.copy()
        for n in range(1, 11):
            x = r1 + g * P @ x                                   # the average n-step target of every room
            ok &= np.abs(x - truth).max() <= g ** n * np.abs(v - truth).max() + 1e-12
check("correctness", "shrink", ok, "400 cases")


# ---------------------------------------------------------------- many step sizes at once on the same walks
def errors(kind, setting, alphas, seed, reset=True):
    r, v, found, z = np.random.default_rng(seed), np.zeros((21, len(alphas))), [], np.zeros(21)
    truth = np.arange(-9, 10)[:, None] / 10
    for _ in range(10):
        path = [10]
        while 0 < path[-1] < 20:
            path.append(path[-1] + 2 * int(r.integers(2)) - 1)
        T, pay = len(path) - 1, 1 if path[-1] else -1
        if kind == "n":
            for t in range(T):
                v[path[t]] += alphas * ((v[path[t + setting]] if t + setting < T else pay) - v[path[t]])
        else:
            z = np.zeros(21) if reset else z
            for t in range(T):
                z[path[t]] += 1
                v += np.outer(z, alphas * ((v[path[t + 1]] if t < T - 1 else pay) - v[path[t]]))
                z *= setting
        found.append(np.sqrt(np.mean((v[1:20] - truth) ** 2, axis=0)))
    return np.mean(found, axis=0), v, found


alphas = np.round(np.arange(1, 21) * 0.05, 2)
gap = 0
for kind, setting in (("n", 4), ("lam", 0.8)):
    r, v = np.random.default_rng(5), dict.fromkeys(s.ROOMS, 0.0)
    for _ in range(10):
        room, run = 10, []
        while 0 < room < 20:
            new = room + 2 * int(r.integers(2)) - 1
            run.append((room, {0: -1, 20: 1}.get(new, 0), new, new in (0, 20)))
            room = new
        s.n_step_td(v, run, 4, 0.2) if kind == "n" else s.td_lambda(v, run, 0.2, 0.8)
    gap = max(gap, np.abs(errors(kind, setting, alphas, 5)[1][1:20, 3] - list(v.values())).max())
grid = {}
with np.errstate(all="ignore"):
    for kind, settings in (("n", (1, 2, 4, 8, 16, 32, 64)), ("lam", (0, 0.4, 0.8, 0.9, 0.95, 0.99, 1))):
        for x in settings:
            e = np.mean([errors(kind, x, alphas, seed)[0] for seed in range(REPEATS)], axis=0)
            grid[f"{kind} {x}"] = [round(float(y), 4) if y < 10 else None for y in e]
best = {k: min((y, float(a)) for y, a in zip(row, alphas) if y is not None) for k, row in grid.items()}
top = {kind: min((v, k) for k, v in best.items() if k.startswith(kind)) for kind in ("n", "lam")}
check("correctness", "grid", gap < 1e-9 and top["n"][1] in ("n 2", "n 4", "n 8"), f"largest difference {gap:.0e}, best {top}")
if not smoke:
    (here / "data/grid.json").write_text(json.dumps({"alphas": alphas.tolist(), "grid": grid}) + "\n")

pairs = [[errors("lam", 0.9, np.array([0.1]), seed, reset)[0][0] for reset in (True, False)] for seed in range(10 * REPEATS)]
kept = np.mean(pairs, axis=0)
kept_error = float(np.std(np.diff(pairs, axis=1)) / np.sqrt(len(pairs)))

# ---------------------------------------------------------------- the floor
env = s.Floor()
far, queue = {env.start: 0}, deque([env.start])
while queue:
    x = queue.popleft()
    for a in s.MOVES:
        new, _, over = env.step(x, a)
        if new not in far:
            far[new] = far[x] + 1
            queue.extend([] if over else [new])
length = next(d for x, d in far.items() if env.at[x] == "c")
moves, changed, routes = {}, {}, {}
for lam in (0, 0.5, 0.8, 0.9, 0.95):
    moves[lam], changed[lam], routes[lam] = [], [], []
    for seed in range(4 if smoke else 20):
        q, r = s.table(env), random.Random(seed)
        first = s.sarsa_lambda(env, q, 0.3, lam, 0.05, r, 0.95)
        changed[lam].append(sum(x != 0 for row in q.values() for x in row.values()))
        moves[lam].append([first, sum(s.sarsa_lambda(env, q, 0.3, lam, 0.05, r, 0.95) for _ in range(29))])
        room, k, over = env.start, 0, False
        while not over and k < 200:
            room, _, over = env.step(room, max(q[room], key=q[room].get))
            k += 1
        routes[lam].append(k)
check("correctness", "floor", len(env.rooms) == 99 and length == 27 and np.median(routes[0.9]) == 27 and min(min(x) for x in routes.values()) == 27, f"{len(env.rooms)} rooms, {length} moves, routes at 0.9 {sorted(routes[0.9])}")
sizes = {}
for lam, alpha in ((lam, alpha) for lam in (0, 0.9) for alpha in (0.1, 0.9, 1.0)):
    total = []
    for seed in range(4 if smoke else 20):
        q, r = s.table(env), random.Random(seed)
        total.append(sum(s.sarsa_lambda(env, q, alpha, lam, 0.05, r, 0.95) for _ in range(30)) - moves[lam][seed][0])
    sizes[f"{lam} {alpha}"] = [float(np.mean(total)), float(np.std(total, ddof=1) / np.sqrt(len(total)))]
apart = max(abs(sizes[f"{lam} {alpha}"][0] - np.mean(moves[lam], 0)[1]) / sizes[f"{lam} {alpha}"][1] for lam in (0, 0.9) for alpha in (0.1, 0.9))
check("correctness", "any step", apart < 3, f"at most {apart:.2f} standard errors from the moves at 0.3; {sizes}")
success = [m[0] < 20_000 for m in moves[0]]                       # the first run is the same for every lambda: nothing is learned before a success
ok = all(c == (1 if s_ else 0) for c, s_ in zip(changed[0], success)) and all((c > 1) == s_ for c, s_ in zip(changed[0.9], success))
reached = [c for c, s_ in zip(changed[0.9], success) if s_]
check("correctness", "one run", ok, f"{sum(success)} of {len(success)} first runs reach the charger; values changed at 0.9 between {min(reached)} and {max(reached)}, median {np.median(reached)}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")
results.update(sizes=sizes, best=best, top=top, kept=kept.tolist(), kept_error=kept_error, reached=reached, moves={str(k): np.mean(v, 0).tolist() for k, v in moves.items()}, changed={str(k): float(np.mean(v)) for k, v in changed.items()})
print(json.dumps({k: v for k, v in results.items() if k != "checks"}))
v, trip = {17: .2, 18: .3, 19: .6}, [(17, 0, 18, False), (18, 0, 19, False), (19, 1, 20, True)]
fade = lambda level: next(k for k in range(1, 200) if (0.95 * 0.9) ** k < level)
want = {"length": 27, "perfect": 783, "lengths": [0.3, 0.6, 1.0], "mixed": [0.55, 0.8, 1.0], "exercise 1": [0.796, 0.92], "idle": 0.55, "fade": [5, 59, 0.46]}
real = {"length": length, "perfect": 29 * length, "lengths": [round(s.n_step_target(v, trip, 0, n), 9) for n in (1, 2, 3)], "mixed": [round(x, 9) for x in s.lambda_targets(v, trip, 0.5)], "exercise 1": [round(x, 9) for x in s.lambda_targets(v, trip, 0.8)[:2]],
        "idle": round(float(np.sqrt(np.mean(exact ** 2))), 2), "fade": [fade(0.5), fade(1e-4), round(0.855 ** 5, 2)]}
if not smoke:                                                    # simulated numbers of the text, with the digits it gives
    want |= {"best n": [[0.348, 0.8], [0.272, 0.35], [0.418, 0.05]], "best lambda": 0.270, "n 16": [0.318, 0.15], "reset": [0.3435, 0.3449], "first run": 4600, "found": 19, "size 1": [69300, 8200], "within 3 %": True,
             "floor": [[1, 49400, 4], [4.7, 10500, 17], [7.9, 5500, 16], [11.3, 3500, 20], [16.2, 2900, 19]]}
    real |= {"best n": [[round(best[k][0], 3), best[k][1]] for k in ("n 1", "n 4", "n 64")], "best lambda": round(best["lam 0.8"][0], 3), "n 16": [round(best["n 16"][0], 3), best["n 16"][1]], "reset": [round(float(x), 4) for x in kept],
             "first run": round(np.mean(moves[0], 0)[0], -2), "found": sum(success), "size 1": [round(sizes[k][0], -2) for k in ("0 1.0", "0.9 1.0")],
             "within 3 %": all(abs(sizes[f"{lam} {alpha}"][0] / np.mean(moves[lam], 0)[1] - 1) < 0.03 for lam in (0, 0.9) for alpha in (0.1, 0.9)),
             "floor": [[round(float(np.mean([c for c, s_ in zip(changed[lam], success) if s_])), 1), round(np.mean(moves[lam], 0)[1], -2), routes[lam].count(27)] for lam in moves]}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
check("prediction", "P1", abs(top["lam"][0][0] / top["n"][0][0] - 1) < 0.05, f"{top['lam'][0][0]:.3f} against {top['n'][0][0]:.3f}")
check("prediction", "P2", kept[1] > 1.1 * kept[0], f"error {kept[0]:.4f} with a reset, {kept[1]:.4f} without, difference ± {kept_error:.4f}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
