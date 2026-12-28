"""Checks of chapter 01.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  world      the moves are those of chapter 00, read from its data/world.json
  answers    B right and E down against sums done by hand, and every row sums to 1
  sample     fixed values of u against the outcome read off by hand, then frequencies within 4 standard errors
  two-rooms  expected totals from H and E against the two equations solved by hand in the text: 683/73 and 453/73
  moments    mean and variance of both routes against linear systems on a map typed again here
  six        P(total = 6) against 0.8^5 + 0.1 * 0.8^4, the two ways to need five moves
  running    the running average against the plain one
  covariance four pairs done by hand, then the covariance under shared luck against a linear system for pairs of rooms
  bet        share of wrong bets with 10 runs, simulated, against the exact one from convolutions; within 4 standard errors
  text       numbers typed in the text (runs needed, conditional probabilities) against the linear systems
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  page       data/routes.json, which the page plays, has the probabilities of the map typed here
prediction   written on 2026-12-28 before the first run; may fail, and then stays on the page
  P1         using the same random numbers for both routes lowers the variance of the difference by at least 10 %
  P2         from 5 runs per route on, the normal curve gives the chance of a wrong bet within 2 points
  P3         with 5 runs per route, the winner's average is on average at least 0.3 above the better route's true mean
P2 and P3 are computed exactly. P1 is computed exactly too; the simulation only checks the code.
"""
import json
import random
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
RUNS = 2000 if smoke else 40000
results = {"runs": RUNS, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"01-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# The world typed again as neighbours: up, down, left, right. "" is a bump. The chance to slip to one side is 0.1.
NEXT = {"A": ["", "D", "", "B"], "B": ["", "", "A", "C"], "C": ["", "E", "B", "s"], "D": ["A", "F", "", ""],
        "E": ["C", "H", "", "x"], "F": ["D", "", "", "G"], "G": ["", "", "F", "H"], "H": ["E", "", "G", "c"]}
PAY = {"s": 3, "x": -10, "c": 10}
ACTIONS = ["up", "down", "left", "right"]
ROOMS = list(NEXT)
CHANCE = {"up": [.8, 0, .1, .1], "down": [0, .8, .1, .1], "left": [.1, .1, .8, 0], "right": [.1, .1, 0, .8]}
WAY = {"west": dict(zip(ROOMS, "down right down down down right right right".split())),
       "north": dict(zip(ROOMS, "right right down down down right right right".split()))}
ROUTE = {"west": s.WEST, "north": s.NORTH}


def branches(room, action):
    """(probability, next place or None at an end, reward) in the order up, down, left, right."""
    return [(p, None if n in PAY else n or room, PAY.get(n, -1)) for p, n in zip(CHANCE[action], NEXT[room])]


# ---------------------------------------------------------------- the parts
old = json.loads((here.parent / "00-the-problem/data/world.json").read_text())
check("correctness", "world", all(list(s.step(r, a)) == old["step"][r][a] for r in s.ROOMS for a in s.MOVES) and ROUTE == WAY,
      "32 moves as in chapter 00, both routes as typed here")

close = lambda got, want: set(got) == set(want) and all(abs(got[k] - want[k]) < 1e-12 for k in want)
rows = [sum(s.answers(r, a).values()) for r in s.ROOMS for a in s.MOVES]
check("correctness", "answers", close(s.answers("B", "right"), {("C", -1, False): 0.8, ("B", -1, False): 0.2})
      and close(s.answers("E", "down"), {("H", -1, False): 0.8, ("E", -1, False): 0.1, ("x", -10, True): 0.1})
      and np.allclose(rows, 1), "B right bumps with 0.1 + 0.1, 32 rows sum to 1")


class Fixed:
    def __init__(self, u):
        self.random = lambda: u


thirds = {"a": 0.5, "b": 0.3, "c": 0.2}
by_hand = {0.0: "a", 0.49: "a", 0.51: "b", 0.79: "b", 0.81: "c", 0.999999: "c"}
rng = random.Random(3)
draws = [s.sample(thirds, rng) for _ in range(RUNS)]
off = max(abs(draws.count(k) / RUNS - p) / sqrt(p * (1 - p) / RUNS) for k, p in thirds.items())
check("correctness", "sample", all(s.sample(thirds, Fixed(u)) == k for u, k in by_hand.items()) and off < 4, f"largest deviation {off:.1f} standard errors")

exact_h, exact_e = 683 / 73, 453 / 73
got_h, got_e = (s.expectation(s.totals(s.WEST, start=r)) for r in "HE")
check("correctness", "two-rooms", abs(got_h - exact_h) < 1e-9 and abs(got_e - exact_e) < 1e-9, f"H {got_h:.4f}, E {got_e:.4f}")


# ---------------------------------------------------------------- mean, second moment and mixed moment by linear systems
def moments(way):
    """E[G] and E[G^2] from every room: G = R + G', so E[G^2] = E[R^2] + 2 E[R G'] + E[G'^2]."""
    P, r1, r2 = np.zeros((8, 8)), np.zeros(8), np.zeros(8)
    PR = np.zeros((8, 8))
    for i, room in enumerate(ROOMS):
        for p, n, r in branches(room, way[room]):
            r1[i] += p * r
            r2[i] += p * r * r
            if n:
                P[i, ROOMS.index(n)] += p
                PR[i, ROOMS.index(n)] += p * r
    m1 = np.linalg.solve(np.eye(8) - P, r1)
    m2 = np.linalg.solve(np.eye(8) - P, r2 + 2 * PR @ m1)
    return m1, m2


m = {k: moments(w) for k, w in WAY.items()}
mean = {k: v[0][0] for k, v in m.items()}
var = {k: v[1][0] - v[0][0] ** 2 for k, v in m.items()}
dist = {k: s.totals(r) for k, r in ROUTE.items()}
check("correctness", "moments", all(abs(s.expectation(dist[k]) - mean[k]) < 1e-9 and abs(s.variance(dist[k]) - var[k]) < 1e-7 for k in WAY),
      ", ".join(f"{k} {mean[k]:.3f} +- {sqrt(var[k]):.3f}" for k in WAY))
six = 0.8 ** 5 + 0.1 * 0.8 ** 4
check("correctness", "six", all(abs(d[6] - six) < 1e-12 and max(d) == 6 for d in dist.values()), f"{six:.4f} on both routes")

x = [s.drive(s.NORTH, rng)[0] for _ in range(500)]
check("correctness", "running", np.allclose(s.running_average(x), np.cumsum(x) / np.arange(1, 501)), "500 averages")


def shared_covariance():
    """Exact covariance of the two totals when both runs use the same u for their k-th move.

    `wheels` gives u < 0.8 to the action, then 0.1 each to the two sides in the order of SIDES (up or left first).
    """
    def land(room, action, k):                       # k = 0 straight, 1 first side, 2 second side
        turned = action if k == 0 else {"up": "left right", "down": "left right", "left": "up down", "right": "up down"}[action].split()[k - 1]
        n = NEXT[room][ACTIONS.index(turned)]
        return (None if n in PAY else n or room), PAY.get(n, -1)
    A, b = np.eye(64), np.zeros(64)
    for i, one in enumerate(ROOMS):
        for j, two in enumerate(ROOMS):
            for k, p in enumerate((.8, .1, .1)):
                (n1, r1), (n2, r2) = land(one, WAY["west"][one], k), land(two, WAY["north"][two], k)
                g1 = m["west"][0][ROOMS.index(n1)] if n1 else 0
                g2 = m["north"][0][ROOMS.index(n2)] if n2 else 0
                b[8 * i + j] += p * (r1 * r2 + r1 * g2 + g1 * r2)
                if n1 and n2:
                    A[8 * i + j, 8 * ROOMS.index(n1) + ROOMS.index(n2)] -= p
    return np.linalg.solve(A, b)[0] - mean["west"] * mean["north"]


four = [(1, 2), (3, 6), (5, 4), (7, 8)]              # means 4 and 5; products 9, -1, -1, 9; sum 16
cov = shared_covariance()
pairs = np.array([s.pair(seed, True) for seed in range(RUNS)])
products = (pairs[:, 0] - pairs[:, 0].mean()) * (pairs[:, 1] - pairs[:, 1].mean())
error = products.std() / sqrt(RUNS)
got = s.covariance(pairs.tolist())
check("correctness", "covariance", s.covariance(four) == 4 and abs(got - cov) < 4 * error, f"four pairs 4, shared luck simulated {got:.2f} +- {error:.2f}, exact {cov:.2f}")

# ---------------------------------------------------------------- how often a bet is wrong, exactly
LOW = -200                                           # totals below have probability under 1e-12
line = {k: np.array([d.get(g, 0) for g in range(LOW, 7)]) for k, d in dist.items()}


def wrong_exact(n):
    """P(north's sum beats west's) + half of P(tie), and the mean of the larger average."""
    size = n * (len(line["west"]) - 1) + 1
    total = {k: np.clip(np.fft.irfft(np.fft.rfft(v, 2 * size) ** n, 2 * size)[:size], 0, None) for k, v in line.items()}
    below = {k: np.cumsum(v) for k, v in total.items()}
    tie = total["west"] @ total["north"]
    beats = total["north"][1:] @ below["west"][:-1]
    values = np.arange(size) / n + LOW
    top = np.diff(below["west"] * below["north"], prepend=0)
    return float(beats + tie / 2), float(values @ top)


phi = lambda z: (1 + erf(z / sqrt(2))) / 2
gap, spread = mean["west"] - mean["north"], sqrt(var["west"] + var["north"])
results["bet"] = {}
for n in (1, 2, 3, 5, 10, 20, 50, 100, 200):
    wrong, winner = wrong_exact(n)
    results["bet"][n] = {"wrong": round(wrong, 4), "normal": round(1 - phi(gap * sqrt(n) / spread), 4), "winner": round(winner, 3)}
    print(n, results["bet"][n])
tries = RUNS // 4
lost = sum(s.bet(10, rng)[0] == "north" for _ in range(tries)) / tries
want = results["bet"][10]["wrong"]
check("correctness", "bet", abs(lost - want) < 4 * sqrt(want * (1 - want) / tries), f"simulated {lost:.3f}, exact {want:.3f}, {tries} players")

check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")
page = json.loads((here / "data/routes.json").read_text())
typed = {r: {a: {} for a in ACTIONS} for r in ROOMS}
for r in ROOMS:
    for a in ACTIONS:
        for p, n in zip(CHANCE[a], NEXT[r]):
            key = (n or r, PAY.get(n, -1), n in PAY)
            if p:
                typed[r][a][key] = typed[r][a].get(key, 0) + p
check("correctness", "page", all(close({tuple(k): p for p, *k in page["answers"][r][a]}, typed[r][a]) for r in ROOMS for a in ACTIONS)
      and all(page["routes"][k]["action"] == WAY[k] and abs(page["routes"][k]["mean"] - mean[k]) < 1e-3 for k in WAY), "32 rows and 2 routes")

# ---------------------------------------------------------------- predictions
apart, together = var["west"] + var["north"], var["west"] + var["north"] - 2 * cov
results["luck"] = {"apart": round(apart, 2), "covariance": round(cov, 3), "shared": round(together, 2), "correlation": round(cov / sqrt(var["west"] * var["north"]), 3)}
results["routes"] = {k: {"mean": round(mean[k], 4), "sd": round(sqrt(var[k]), 4)} for k in WAY}
ends = {k: {e: 0.0 for e in PAY} for k in WAY}
for k, way in WAY.items():
    P, B = np.zeros((8, 8)), np.zeros((8, 3))
    for i, room in enumerate(ROOMS):
        for p, n in zip(CHANCE[way[room]], NEXT[room]):
            if n in PAY:
                B[i, list(PAY).index(n)] += p
            else:
                P[i, ROOMS.index(n or room)] += p
    ends[k] = dict(zip(PAY, np.linalg.solve(np.eye(8) - P, B)[0].round(4).tolist()))
results["ends"] = ends
print(results["luck"], ends)
need = lambda variance, difference: int(np.ceil(4 * variance / difference ** 2))
CHANCE = {a: [{0.8: 0.9, 0.1: 0.05}.get(p, p) for p in row] for a, row in CHANCE.items()}      # exercise 7: slip 0.1
steady = {k: moments(w) for k, w in WAY.items()}
v7 = sum(v[1][0] - v[0][0] ** 2 for v in steady.values())
m7 = [steady[k][0][0] for k in WAY]
typed = {"runs": 77, "shared": 49, "half the gap": 307, "slip 0.1": 96, "north given stairs": 0.80, "west given charger": 0.55,
         "north given socket": 0.89, "no stairs in 10": 0.78, "west at 0.1": 5.27, "north at 0.1": 4.32}
w, n = ends["west"], ends["north"]
real = {"runs": need(apart, gap), "shared": need(together, gap), "half the gap": need(apart, gap / 2), "slip 0.1": need(v7, m7[0] - m7[1]),
        "north given stairs": round(n["x"] / (n["x"] + w["x"]), 2), "west given charger": round(w["c"] / (n["c"] + w["c"]), 2),
        "north given socket": round(n["s"] / (n["s"] + w["s"]), 2), "no stairs in 10": round((1 - w["x"]) ** 10, 2), "west at 0.1": round(m7[0], 2), "north at 0.1": round(m7[1], 2)}
check("correctness", "text", all(abs(typed[k] - real[k]) < 1e-9 for k in typed), str({k: v for k, v in real.items() if abs(v - typed[k]) > 1e-9} or f"{len(typed)} numbers agree"))
check("prediction", "P1", together <= 0.9 * apart, f"variance of the difference {apart:.1f} with separate luck, {together:.1f} with shared luck")
worst = max(((abs(v["wrong"] - v["normal"]), n) for n, v in results["bet"].items() if n >= 5))
check("prediction", "P2", worst[0] <= 0.02, f"largest error {100 * worst[0]:.1f} points, at {worst[1]} runs")
extra = results["bet"][5]["winner"] - max(mean.values())
check("prediction", "P3", extra >= 0.3, f"{extra:+.2f} with 5 runs per route")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
