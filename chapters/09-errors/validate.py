"""Checks of chapter 09.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  exact      1/6 to 5/6 for the corridor against the equations solved here
  by hand    the first walk 3, 2, 1, out changes room 1 from 0.5 to 0.45 and nothing else with TD (Sutton and Barto, exercise 6.3)
  sum        TD errors with a fixed table add up to the Monte Carlo error, 300 random runs with a discount
  learners   both learners against a second version written here with arrays, 100 walks
  eight      the eight runs: 3/4 and 3/4 for TD, 0 and 3/4 for Monte Carlo (Sutton and Barto, example 6.4)
  batch      repeated TD against counting and solving, repeated Monte Carlo against plain averages, 20 sets of walks
  curves     error after 100 walks at step size 0.1 against 4000 runs of separate code: 0.0551 for TD and 0.1666 for Monte Carlo
  spread     standard deviation of the two targets in the middle room: 1/6 and 1/2 by hand
  twins      two rooms that lead into one: TD 1/2 and 1/2, Monte Carlo 1 and 0
  clock      TD with honest records against the exact value of the flat
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-28 before they were computed
  P1         with step size 0.1 for both, the learned value of the middle room scatters less with TD than with Monte Carlo
  P2         calling a cut after 10 moves an end puts the value of A between -10 and -6 (guess: -8)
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
REPEATS = 40 if smoke else 400
results = {"repeats": REPEATS, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"09-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


P = np.diag(np.full(4, .5), 1) + np.diag(np.full(4, .5), -1)
exact = np.linalg.solve(np.eye(5) - P, [0, 0, 0, 0, .5])
check("correctness", "exact", np.allclose(exact, list(s.TRUE.values())), str(exact.round(3)))
v = dict.fromkeys(s.ROOMS, 0.5)
s.td(v, [(3, 0, 2, False), (2, 0, 1, False), (1, 0, 0, True)], 0.1)
check("correctness", "by hand", v == {1: 0.45, 2: .5, 3: .5, 4: .5, 5: .5}, str(v))

rng, gap = random.Random(90), 0
for _ in range(300):
    n, g = rng.randint(1, 30), rng.random()
    names = [rng.choice("abcd") for _ in range(n)]
    v, rewards = {x: rng.gauss(0, 3) for x in "abcd"}, [rng.gauss(0, 1) for _ in range(n)]
    steps = [(names[t], rewards[t], names[t + 1] if t + 1 < n else "end", t + 1 == n, False) for t in range(n)]
    whole = sum(g ** t * r for t, r in enumerate(rewards)) - v[names[0]]
    gap = max(gap, abs(whole - sum(g ** t * d for t, d in enumerate(solutions.errors(v, steps, g)))))
check("correctness", "sum", gap < 1e-10, f"largest difference {gap:.0e}")


# ---------------------------------------------------------------- a second version: arrays with the two ends in them
def curve(kind, alphas, seed, walks=100):
    """Errors after every walk, one column per step size; all of them see the same walks."""
    alphas = np.atleast_1d(alphas)
    r, v, errors = np.random.default_rng(seed), np.full((7, len(alphas)), .5), []
    v[0] = v[6] = 0
    for _ in range(walks):
        path = [3]
        while 0 < path[-1] < 6:
            path.append(path[-1] + 2 * int(r.integers(2)) - 1)
        won = path[-1] == 6
        for a, b in zip(path, path[1:]):
            v[a] += alphas * ((won if kind == "mc" else (b == 6) + v[b]) - v[a])
        errors.append(np.sqrt(np.mean((v[1:6] - np.arange(1, 6)[:, None] / 6) ** 2, axis=0)))
    return np.array(errors), v


gap = 0
for kind, learn in (("td", s.td), ("mc", s.monte_carlo)):
    r, v = np.random.default_rng(1), dict.fromkeys(s.ROOMS, 0.5)
    for _ in range(100):
        room, run = 3, []
        while 0 < room < 6:
            new = room + 2 * int(r.integers(2)) - 1
            run.append((room, int(new == 6), new, new in (0, 6)))
            room = new
        learn(v, run, 0.1)
    gap = max(gap, np.abs(curve(kind, 0.1, 1)[1][1:6, 0] - list(v.values())).max())
check("correctness", "learners", gap < 1e-12, f"largest difference {gap:.0e}")

got = [s.batch(s.EIGHT, e, 0.05) for e in (s.td_error, s.mc_error)]
check("correctness", "eight", np.allclose([got[0]["A"], got[0]["B"], got[1]["A"], got[1]["B"]], [.75, .75, 0, .75], atol=1e-6), f"TD {got[0]}, Monte Carlo {got[1]}")
gap, truth = [0, 0], []
for k in range(4 if smoke else 20):
    runs = [s.walk(rng) for _ in range(10)]
    a, b, m = s.batch(runs, s.td_error, 0.01, tolerance=1e-9), s.batch(runs, s.mc_error, 0.01, tolerance=1e-9), s.model_values(runs)
    means = {x: np.mean([run[-1][1] for run in runs for step in run if step[0] == x]) for x in a}
    gap = [max(gap[0], max(abs(a[x] - m[x]) for x in a)), max(gap[1], max(abs(b[x] - means[x]) for x in b))]
check("correctness", "batch", max(gap) < 1e-5, f"largest differences {gap[0]:.0e} and {gap[1]:.0e}")

# ---------------------------------------------------------------- experiments
sizes = {"td": (0.02, 0.05, 0.1, 0.15, 0.2, 0.3), "mc": (0.005, 0.01, 0.02, 0.03, 0.05, 0.1)}
last = {k: np.array([curve(k, sizes[k], seed)[0][[9, 99]] for seed in range(5 * REPEATS)]) for k in sizes}      # seed, walks, step size
error = {k: {a: last[k][:, :, i].mean(0).round(4).tolist() for i, a in enumerate(sizes[k])} for k in sizes}
z, told = [], []
for k, typed, noise in (("td", 0.0551, 0.0004), ("mc", 0.1666, 0.0012)):
    x = last[k][:, 1, sizes[k].index(0.1)]
    z.append(abs(x.mean() - typed) / sqrt(noise ** 2 + x.var() / len(x)))
    told.append(f"{k} {x.mean():.4f} ± {x.std() / sqrt(len(x)):.4f} ({typed})")
check("correctness", "curves", max(z) < 4, ", ".join(told))
sample = [s.walk(rng) for _ in range(20 * REPEATS)]
target = {"mc": np.std([run[-1][1] for run in sample]), "td": np.std([run[0][1] + s.TRUE[run[0][2]] for run in sample])}
check("correctness", "spread", abs(target["mc"] - .5) < .02 and abs(target["td"] - 1 / 6) < .005, f"TD {target['td']:.3f}, Monte Carlo {target['mc']:.3f}")
middle = {k: float(np.std([curve(k, 0.1, 10_000 + seed, 300)[1][3] for seed in range(REPEATS)])) for k in ("td", "mc")}

v = {learn: dict.fromkeys("LRM", 0.5) for learn in (s.td, s.monte_carlo)}
for k in range(20_000):
    left = rng.random() < .5
    for learn in v:
        learn(v[learn], [("L" if left else "R", 0, "M", False), ("M", int(left), None, True)], 0.01)
twins = {learn.__name__: {x: round(y, 2) for x, y in table.items()} for learn, table in v.items()}
check("correctness", "twins", max(abs(v[s.td][x] - .5) for x in "LRM") < .15 and v[s.monte_carlo]["L"] > .99 and v[s.monte_carlo]["R"] < .01, str(twins))

flat = s.six["Flat"]()
flat.reset(seed=91)
real_v = s.six["values"](flat, s.six["RANDOM"], 1)
real_A = real_v["A"]
clock = {}
for honest in (True, False):
    finals = []
    v = dict(real_v) if smoke else {room: 0.0 for room in s.six["ROOMS"]}      # from 0 it takes 40 000 runs, too long for the smoke test
    for k in range(10_000 if smoke else 100_000):
        s.td(v, s.cut_run(flat, 10, honest), 0.005)
        if k >= (5000 if smoke else 50_000) and k % 100 == 0:
            finals.append(v["A"])
    clock[honest] = float(np.mean(finals))                       # the average of the late values: a constant step size never settles
check("correctness", "clock", abs(clock[True] - real_A) < (1.5 if smoke else .5), f"honest {clock[True]:.2f}, exact {real_A:.2f}, cut taken for an end {clock[False]:.2f}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

best = {k: min((e[1], a) for a, e in error[k].items()) for k in error}
results.update(error={k: {str(a): e for a, e in x.items()} for k, x in error.items()}, best=best, middle=middle, clock=[clock[True], clock[False]], twins=twins)
print(json.dumps({k: x for k, x in results.items() if k != "checks"}))
rooms, moves = s.six["ROOMS"], list(s.six["MOVES"])
P, r = np.zeros((8, 8)), np.zeros(8)
for i, room in enumerate(rooms):
    for action in moves:
        for (new, reward), p in flat.table(room, action).items():
            r[i] += p * reward / 4
            if new in rooms:
                P[i, rooms.index(new)] += p / 4
visits, now = np.zeros(8), np.eye(8)[0]
for _ in range(10):
    visits, now = visits + now, now @ P
u = np.zeros(8)
for _ in range(5000):
    u = u + 0.005 * visits * (r + P @ u - u)                     # the expected update of a run, at small steps
nine = s.EIGHT + [[("A", 0, "B", False), ("B", 1, None, True)]]
home = [5 + 35 - 30, 15 + 15 - 35, 10 + 10 - 15, 13 - 10]
want, real = {"home": [10, -5, 5, 3], "home sum": 13, "exact A": -24.62, "after 5000": -17.6, "nine": [0.5, 0.7778, 0.7778]}, {"home": home, "home sum": 43 - 30, "exact A": round(real_A, 2), "after 5000": round(u[0], 1),
              "nine": [round(float(x), 4) for x in (s.batch(nine, s.mc_error, 0.05)["A"], s.batch(nine, s.td_error, 0.05)["A"], s.model_values(nine)["B"])]}
if not smoke:                                                    # simulated numbers of the text, with the digits it gives
    want |= {"best": [0.035, 0.05, 0.080, 0.02], "at 0.1": [0.055, 0.162], "middle": [0.07, 0.23], "clock": [-24.9, -8.7]}
    real |= {"best": [round(best["td"][0], 3), best["td"][1], round(best["mc"][0], 3), best["mc"][1]], "at 0.1": [round(error[k][0.1][1], 3) for k in ("td", "mc")],
             "middle": [round(middle[k], 2) for k in ("td", "mc")], "clock": [round(clock[k], 1) for k in (True, False)]}
off = {k: (real.get(k), want[k]) for k in want if real.get(k) != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
check("prediction", "P1", middle["td"] < middle["mc"], f"standard deviation of V(3): TD {middle['td']:.3f}, Monte Carlo {middle['mc']:.3f}")
check("prediction", "P2", -10 <= clock[False] <= -6, f"{clock[False]:.2f}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
