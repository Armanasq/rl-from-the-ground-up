"""Checks of chapter 06.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  returns    backwards against the sum written out, 200 random lists
  values     v by repeated averaging on a map typed again here, 4 policies, 3 discounts; west at 1 against chapters 01 and 04 (4.12, 683/73)
  relation   v is the average of q under the policy, in every room
  runs       average of simulated returns against v
  battery    undiscounted runs in which the battery dies with probability 0.1 after each move, against v at 0.9
  cut        returns of an endless patrol cut after H moves stay within the bound; H for the text
  dark       two fields that look the same: the coin needs 2 moves on average, any fixed choice never arrives from one side
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  page       data/values.json against the map and the policies typed here
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-28 before anything was computed
  P1         the random robot is worth between -14 and -10 from A (guess: -12)
  P2         the best action in A changes at a discount between 0.69 and 0.75 (guess: 0.72)
"""
import json
import sys
from math import ceil, log, sqrt
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
RUNS = 300 if smoke else 4000
results = {"runs": RUNS, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"06-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- the flat typed again: up, down, left, right
NEXT = {"A": "ADAB", "B": "BBAC", "C": "CEBs", "D": "AFDD", "E": "CHEx", "F": "DFFG", "G": "GGFH", "H": "EHGc"}
CHANCE = np.array([[.8, 0, .1, .1], [0, .8, .1, .1], [.1, .1, .8, 0], [.1, .1, 0, .8]])
ACTIONS, ROOMS, END = ["up", "down", "left", "right"], "ABCDEFGH", {"s": 3, "x": -10, "c": 10}
fixed = lambda text: {r: np.eye(4)["udlr".index(a)] for r, a in zip(ROOMS, text)}
MINE = {"west": fixed("drdddrrr"), "socket": fixed("rrruurrr"), "random": {r: np.full(4, .25) for r in ROOMS}}
MINE["tipsy"] = {r: .8 * MINE["west"][r] + .2 * MINE["random"][r] for r in ROOMS}


def q_of(v, gamma):
    worth = lambda n: END[n] if n in END else -1 + gamma * v[n]
    return {r: CHANCE @ np.array([worth(n) for n in NEXT[r]]) for r in ROOMS}


def sweep(gamma, policy=None):
    """Repeat v <- average (or best) of q until nothing changes."""
    v = dict.fromkeys(ROOMS, 0.0)
    for _ in range(20000):
        q = q_of(v, gamma)
        new = {r: policy[r] @ q[r] if policy else q[r].max() for r in ROOMS}
        if max(abs(new[r] - v[r]) for r in ROOMS) < 1e-13:
            break
        v = new
    return new, q


rng = np.random.default_rng(6)
gap = 0
for _ in range(200):
    R, g = rng.normal(size=rng.integers(1, 30)), rng.uniform()
    gap = max(gap, max(abs(a - sum(g ** k * x for k, x in enumerate(R[t:]))) for t, a in enumerate(s.returns(list(R), g))))
check("correctness", "returns", gap < 1e-12 and np.allclose(s.returns([-1, -1, -1, -1, 10], 0.9), [3.122, 4.58, 6.2, 8, 10]), f"largest difference {gap:.0e}")

env = s.Flat()
env.reset(seed=60)
THEIRS = {"west": s.WEST, "socket": s.SOCKET, "random": s.RANDOM, "tipsy": s.mix(s.WEST, s.RANDOM, 0.2)}
gap, off = 0, 0
for name in MINE:
    for g in (0.5, 0.9, 1):
        v, w = s.values(env, THEIRS[name], g), sweep(g, MINE[name])[0]
        gap = max(gap, max(abs(v[r] - w[r]) for r in ROOMS))
        q = {r: {a: s.action_value(env, v, r, a, g) for a in ACTIONS} for r in ROOMS}
        off = max(off, max(abs(solutions.state_value(THEIRS[name][r], q[r]) - v[r]) for r in ROOMS))
exact = {k: s.values(env, p, 1) for k, p in THEIRS.items()}
check("correctness", "values", gap < 1e-9 and abs(exact["west"]["H"] - 683 / 73) < 1e-9 and round(exact["west"]["A"], 2) == 4.12, f"96 values, largest difference {gap:.0e}")
check("correctness", "relation", off < 1e-9, f"96 rooms, largest difference {off:.0e}")

ok, told = True, []
for name in MINE:
    mean, error = s.estimate(env, THEIRS[name], 1, "A", RUNS)
    ok &= abs(mean - exact[name]["A"]) < 4 * error
    told.append(f"{name} {mean:.2f} ± {error:.2f} ({exact[name]['A']:.2f})")
check("correctness", "runs", ok, ", ".join(told))

totals = []
for _ in range(RUNS):
    total = 0
    for reward in s.episode(env, s.WEST):
        total += reward
        if rng.random() < 0.1:
            break
    totals.append(total)
v9 = s.values(env, s.WEST, 0.9)["A"]
check("correctness", "battery", abs(np.mean(totals) - v9) < 4 * np.std(totals) / sqrt(RUNS), f"{np.mean(totals):.2f} ± {np.std(totals) / sqrt(RUNS):.2f}, v at 0.9 is {v9:.2f}")

moves = lambda g, size=10, error=0.1: ceil(log(error * (1 - g) / size) / log(g))
ok = True
for g in (0.9, 0.99):
    R = rng.uniform(-10, 10, size=20 * moves(g))
    whole = s.returns(list(R), g)[0]
    ok &= all(abs(whole - s.returns(list(R[:H]), g)[0]) <= g ** H * 10 / (1 - g) + 1e-9 for H in (1, 5, moves(g)))
    ok &= abs(g ** moves(g) * 10 / (1 - g)) <= 0.1 < g ** (moves(g) - 1) * 10 / (1 - g)
check("correctness", "cut", ok, f"for an error of 0.1: {moves(0.9)} moves at 0.9, {moves(0.99)} at 0.99")

need = [int(rng.geometric(0.5)) for _ in range(20000)]
walk = lambda choice, field: next((k for k in range(1, 200) if (field := max(0, min(2, field + choice))) == 1), None)
check("correctness", "dark", abs(np.mean(need) - 2) < 0.05 and [walk(1, 0), walk(1, 2), walk(-1, 0), walk(-1, 2)] == [1, None, None, 1], f"coin {np.mean(need):.2f} moves")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

page = json.loads((here / "data/values.json").read_text())
ok = True
for r in ROOMS:
    for i, a in enumerate(ACTIONS):
        row = {}
        for p, n in zip(CHANCE[i], NEXT[r]):
            row[n] = row.get(n, 0) + p
        got = {n: p for p, n in page["next"][r][a]}
        ok &= all(abs(got.get(n, 0) - p) < 1e-9 for n, p in row.items())
        ok &= all(abs(page["policies"][k][r].get(a, 0) - MINE[k][r][i]) < 1e-12 for k in MINE)
check("correctness", "page", ok, "32 rows, 4 policies")


# ---------------------------------------------------------------- where the decision changes
def flip(test, low=0.3, high=1.0):
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (low, middle) if test(middle) else (middle, high)
    return low


down = lambda g: (lambda q: q["A"][1] > q["A"][3])(sweep(g)[1])
over = lambda g: s.values(env, s.WEST, g)["A"] > s.values(env, s.SOCKET, g)["A"]
c_down = lambda g: (lambda q: q["C"][1] > q["C"][3])(sweep(g)[1])
flips = {"best action in A": flip(down), "best action in C": flip(c_down), "west over socket": flip(over)}
results["flips"] = flips
env.reset(seed=61)
sample = np.array([len(s.episode(env, s.RANDOM)) for _ in range(RUNS)])
results["random moves"] = float(sample.mean())
q = {a: s.action_value(env, exact["west"], "E", a, 1) for a in ACTIONS}
qr = {a: s.action_value(env, exact["random"], "H", a, 1) for a in ACTIONS}
low = {k: s.values(env, THEIRS[k], 0.6) for k in ("west", "socket")}
P = np.array([[sum(MINE["random"][r] @ (CHANCE * (np.array(list(NEXT[r])) == n))) for n in ROOMS] for r in ROOMS])
length = np.linalg.solve(np.eye(8) - P, np.ones(8))[0]
sd = np.std([s.returns(s.episode(env, s.RANDOM), 1)[0] for _ in range(RUNS)])
want = {"prices": [4.12, -0.2, -24.62, 2.22], "flip A": 0.79, "flip C": 0.87, "routes cross": 0.74, "q in E": [2.49, 6.21, 5.37, -6.79], "random q in H": [-9.41, -6.91, -16.34, 6.16], "random H": -6.625,
        "0.9 to 100": 66, "0.99 to 0.1": 917, "random moves": 27.5, "A at 0.6": [-1.52, -1.12], "D at 0.6": [-0.78, -1.75], "0.9^4": 0.656}
real = {"prices": [round(exact[k]["A"], 2) for k in ("west", "socket", "random", "tipsy")], "flip A": round(flips["best action in A"], 2), "flip C": round(flips["best action in C"], 2),
        "routes cross": round(flips["west over socket"], 2), "q in E": [round(q[a], 2) for a in ACTIONS], "random q in H": [round(qr[a], 2) for a in ACTIONS], "random H": round(exact["random"]["H"], 3),
        "0.9 to 100": moves(0.9), "0.99 to 0.1": moves(0.99), "random moves": round(length, 1), "A at 0.6": [round(low[k]["A"], 2) for k in low], "D at 0.6": [round(low[k]["D"], 2) for k in low], "0.9^4": round(0.9 ** 4, 3)}
off = {k: (real[k], want[k]) for k in want if not np.allclose(real[k], want[k], atol=1e-9)}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
print("standard deviation of one random run", round(sd, 1), flips)
check("prediction", "P1", -14 <= exact["random"]["A"] <= -10, f"{exact['random']['A']:.2f}")
check("prediction", "P2", 0.69 <= flips["best action in A"] <= 0.75, f"{flips['best action in A']:.3f}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
