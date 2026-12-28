"""Checks and experiments of chapter 03.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  play       averages and counts recomputed from the returned choices and rewards
  bonus      the scores of the ucb example against sums done by hand
  exact      two sockets, 20 visits: expected regret of greedy, epsilon-greedy, ucb and Thompson sampling by following every
             possible history, against 4000 simulated players of scratch.py; within 4 standard errors
  fast       the array versions used in the experiment against the code of the text, four sockets, 100 visits
  stuck      share of greedy players that visit the best socket only once, against the two ways this can happen, in the text
  beta       the Beta curve after 3 charges and 1 failure against Bayes' rule on a fine grid
  random     long-run regret per visit of epsilon-greedy cannot fall below 0.1 * 0.325, and comes close to it
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  page       data/sockets.json holds the chances and the players' scores measured here again
  text       numbers typed in the text against the values here
prediction   written on 2026-12-28 before the long runs, after seeing one run of 500 visits per method and the scores for
             60 visits; may fail, and then stays on the page
  P1         after 2000 visits Thompson sampling has the lowest mean regret of the five methods
  P2         ucb with the constant of the theory, 1.41, has a higher regret after 2000 visits than epsilon-greedy with 0.1
  P3         two sockets, 0.8 and 0.55, 20 visits, greedy: the average of the worse one is at least 0.05 too low (exact)
  P4         best and worst swapped after visit 1000: in the second half a constant step of 0.1 has less than half the regret
             of plain averages
"""
import json
import sys
from functools import lru_cache
from math import comb, log, sqrt
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
PLAYERS, SMALL = (200, 300) if smoke else (4000, 4000)
VISITS = 2000
results = {"players": PLAYERS, "visits": VISITS, "checks": []}
rng = np.random.default_rng(3)


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"03-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- the parts
CHANCES = np.array([0.8, 0.55, 0.35, 0.2])
seen = {}


def spy(tried, average, rng):
    seen["last"] = tried.copy(), average.copy()
    return s.greedy(tried, average, rng)


chosen, rewards = s.play(CHANCES, spy, 300, rng)
tried, average = seen["last"]
check("correctness", "play", np.array_equal(s.SOCKETS, CHANCES) and all(tried[a] == (chosen[:-1] == a).sum() and abs(average[a] - rewards[:-1][chosen[:-1] == a].mean()) < 1e-12 for a in range(4))
      and abs(s.regret(CHANCES, chosen)[-1] - sum(0.8 - CHANCES[a] for a in chosen)) < 1e-9, "299 visits")

n, q = np.array([10., 5., 2., 2.]), np.array([0.7, 0.6, 0.5, 0.0])
hand = [0.7 + 0.5 * sqrt(log(20) / 10), 0.6 + 0.5 * sqrt(log(20) / 5), 0.5 + 0.5 * sqrt(log(20) / 2), 0.5 * sqrt(log(20) / 2)]
wants = [s.ucb(0.5)(np.append(n, 0), np.append(q, 0), rng), s.ucb(0.5)(n, q, rng)]        # n sums to 19, so t = 20
check("correctness", "bonus", wants == [4, 2] and int(np.argmax(hand)) == 2, " ".join(f"{v:.2f}" for v in hand))


# ---------------------------------------------------------------- every history of two sockets, by hand-written rules
@lru_cache(None)
def beats(s1, f1, s2, f2):
    """P(Beta(1 + s1, 1 + f1) draw exceeds Beta(1 + s2, 1 + f2) draw), as a finite sum."""
    a, b, total = 1 + s1, 1 + f1, 1 + s2 + 1 + f2 - 1           # P(Y < x) = P(Binomial(total, x) >= 1 + s2)
    beta = lambda u, v: 1 / ((u + v - 1) * comb(u + v - 2, u - 1))
    return sum(comb(total, j) * beta(a + j, b + total - j) for j in range(1 + s2, total + 1)) / beta(a, b)


def first(rule, n1, s1, n2, s2):
    """Probability that the rule visits socket 1."""
    if rule == "thompson":
        return beats(s1, n1 - s1, s2, n2 - s2)
    if n1 == 0:
        p = 1.0
    elif n2 == 0:
        p = 0.0
    else:
        bonus = 0.5 if rule == "ucb" else 0
        t = n1 + n2 + 1
        d = s1 / n1 - s2 / n2 + bonus * (sqrt(log(t) / n1) - sqrt(log(t) / n2))
        p = 0.5 if abs(d) < 1e-12 else float(d > 0)
    return 0.9 * p + 0.05 if rule == "epsilon" else p


def histories(rule, p1, p2, visits):
    states = {(0, 0, 0, 0): 1.0}
    for _ in range(visits):
        after = {}
        for (n1, s1, n2, s2), w in states.items():
            one = first(rule, n1, s1, n2, s2)
            for key, v in (((n1 + 1, s1 + 1, n2, s2), one * p1), ((n1 + 1, s1, n2, s2), one * (1 - p1)),
                           ((n1, s1, n2 + 1, s2 + 1), (1 - one) * p2), ((n1, s1, n2 + 1, s2), (1 - one) * (1 - p2))):
                if v:
                    after[key] = after.get(key, 0) + w * v
        states = after
    return states


two = np.array([0.8, 0.55])
rules = {"greedy": s.greedy, "epsilon": s.epsilon_greedy(0.1), "ucb": s.ucb(0.5), "thompson": s.thompson}
worst, lines = 0, []
for rule, choose in rules.items():
    end = histories(rule, *two, 20)
    exact = 0.25 * sum(w * n2 for (_, _, n2, _), w in end.items())
    got = np.array([s.regret(two, s.play(two, choose, 20, rng)[0])[-1] for _ in range(SMALL)])
    off = (got.mean() - exact) / (got.std() / sqrt(SMALL))
    worst = max(worst, abs(off))
    lines.append(f"{rule} {exact:.3f}")
check("correctness", "exact", worst < 4, ", ".join(lines) + f", largest deviation {worst:.1f} standard errors")
end = histories("greedy", *two, 20)
bias = {k: sum(w * (key[2 * k + 1] / key[2 * k]) for key, w in end.items()) - two[k] for k in (0, 1)}


# ---------------------------------------------------------------- all players at once
def many(choose, visits=VISITS, players=PLAYERS, chances=lambda t: CHANCES, step_size=None):
    """Mean regret after every visit, its standard error at the end, and the share that chose the best socket."""
    n, q = np.zeros((players, 4)), np.zeros((players, 4))
    rows, total = np.arange(players), np.zeros(players)
    curve, best = [], []
    for t in range(visits):
        a = choose(n, q, t)
        p = chances(t)
        p = np.broadcast_to(p, (players, 4))
        got, top = p[rows, a], p.max(1)
        r = rng.random(players) < got
        n[rows, a] += 1
        q[rows, a] += (r - q[rows, a]) * (1 / n[rows, a] if step_size is None else step_size)
        total += top - got
        curve.append(total.mean())
        best.append((got == top).mean())
    return np.array(curve), total, np.array(best), n


def lot(score):
    """The largest entry of each row, by lot among equals."""
    return np.argmax(np.where(score == score.max(1, keepdims=True), rng.random(score.shape), -1), 1)


def v_greedy(n, q, t):
    return np.full(len(n), t) if t < 4 else lot(q)


def v_untried(n, q, t):                                    # as greedy, for rules that may reach t = 4 with a socket untried
    return np.where((n == 0).any(1), (n == 0).argmax(1), lot(q))


def v_epsilon(e):
    return lambda n, q, t: np.where(rng.random(len(n)) < e, rng.integers(4, size=len(n)), v_untried(n, q, t))


def v_ucb(c):
    return lambda n, q, t: np.full(len(n), t) if t < 4 else lot(q + c * np.sqrt(np.log(t + 1) / n))


def v_thompson(n, q, t):
    return rng.beta(1 + n * q, 1 + n * (1 - q)).argmax(1)


FAST = {"greedy": v_greedy, "epsilon 0.1": v_epsilon(0.1), "ucb 1.41": v_ucb(sqrt(2)), "ucb 0.5": v_ucb(0.5), "thompson": v_thompson}
SLOW = {"greedy": s.greedy, "epsilon 0.1": s.epsilon_greedy(0.1), "ucb 1.41": s.ucb(sqrt(2)), "ucb 0.5": s.ucb(0.5), "thompson": s.thompson}
worst, few = 0, SMALL // 8
for name in FAST:
    a = many(FAST[name], 100, 20000)[1]
    b = np.array([s.regret(CHANCES, s.play(CHANCES, SLOW[name], 100, rng)[0])[-1] for _ in range(few)])
    worst = max(worst, abs(a.mean() - b.mean()) / sqrt(a.var() / len(a) + b.var() / few))
check("correctness", "fast", worst < 4, f"largest deviation {worst:.1f} standard errors")

# ---------------------------------------------------------------- the long runs
runs = {name: many(f) for name, f in FAST.items()}
marks = [int(v) for v in np.unique(np.geomspace(1, VISITS, 60).round())]
results["regret"] = {"visit": marks, **{k: [round(float(r[0][m - 1]), 3) for m in marks] for k, r in runs.items()}}
results["end"] = {k: {"mean": round(float(r[1].mean()), 2), "error": round(float(r[1].std() / sqrt(PLAYERS)), 2), "median": round(float(np.median(r[1])), 2),
                      "p90": round(float(np.quantile(r[1], 0.9)), 1)} for k, r in runs.items()}
print(json.dumps(results["end"]))
results["spread"] = {k: np.histogram(runs[k][1], bins=np.arange(0, 1300, 25))[0].tolist() for k in ("greedy", "thompson")}

given_up = 0.2 * (1 - 0.45 * 0.65 * 0.8)                   # the best fails, another charges
lucky = 0.75 * (0.55 + 0.35 + 0.2) / 3                     # all failed: a visit to another socket that charges
later = 0.2 * 0.45 * 0.65 * 0.8 * lucky / (lucky + 0.25)   # before the lot falls on the best one
no_return = float((runs["greedy"][3][:, 0] == 1).mean())
want = given_up + later
check("correctness", "stuck", abs(no_return - want) < 4 * sqrt(want * (1 - want) / PLAYERS), f"{no_return:.3f} visited the best socket once, {given_up:.4f} + {later:.4f} by hand")
results["greedy ends elsewhere"] = round(float(1 - runs["greedy"][2][-1]), 3)
grid = np.linspace(0, 1, 20001)
bayes = grid ** 3 * (1 - grid)
bayes /= bayes.sum() * (grid[1] - grid[0])
draws = rng.beta(4, 2, 200000)
check("correctness", "beta", np.abs(20 * grid ** 3 * (1 - grid) - bayes).max() < 1e-3 and abs(draws.mean() - 4 / 6) < 0.002 and abs((draws < 0.5).mean() - 6 / 32) < 0.004,
      "density 20 q^3 (1 - q), mean 2/3")
late = (runs["epsilon 0.1"][0][-1] - runs["epsilon 0.1"][0][999]) / 1000
check("correctness", "random", 0.0325 * 0.97 < late < 0.0325 * 1.2, f"{late:.4f} per visit in the second half, 0.0325 from the lot alone")

# follow-up to P1, added after it failed: is the constant 0.5 good only for these four sockets?
drawn = rng.random((PLAYERS, 4))                           # new chances for every player, each equally likely from 0 to 1
follow = {**{f"ucb {c}": v_ucb(c) for c in (0.1, 0.25, 0.5, 1.0, 1.41)}, "thompson": v_thompson, "greedy": v_greedy}
results["drawn"] = {}
for name, f in follow.items():
    end_ = many(f, chances=lambda t: drawn)[1]
    results["drawn"][name] = {"mean": round(float(end_.mean()), 1), "error": round(float(end_.std() / sqrt(PLAYERS)), 1)}
results["fixed sockets"] = {f"ucb {c}": round(float(many(v_ucb(c))[1].mean()), 1) for c in (0.1, 0.25, 1.0)}
print("drawn", {k: v["mean"] for k, v in results["drawn"].items()}, "fixed", results["fixed sockets"])

# ---------------------------------------------------------------- sockets that change
swap = lambda t: CHANCES if t < 1000 else np.array([0.2, 0.55, 0.35, 0.8])
change = {"average": many(v_epsilon(0.1), chances=swap), "step 0.1": many(v_epsilon(0.1), chances=swap, step_size=0.1)}
a = [s.regret(CHANCES, s.play_changing(s.swapped, 0.1, f, 1000, rng))[-1] for f in (lambda n: 1 / n, lambda n: 0.1) for _ in range(20)]
half = {k: float(r[0][-1] - r[0][999]) for k, r in change.items()}
steady = {k: float(r[0][999]) for k, r in change.items()}
smooth = lambda v: v.reshape(-1, 20).mean(1).round(4).tolist()
results["change"] = {"first half": steady, "second half": half, "best": {k: smooth(r[2]) for k, r in change.items()}}
print(results["change"]["first half"], half)
for t in (999, 1000):
    assert np.array_equal(s.swapped(t), swap(t))

check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")
page = json.loads((here / "data/sockets.json").read_text())
again = {"by lot": 60 * CHANCES.mean(), "greedy": 48 - many(v_greedy, 60, 20000)[0][-1], "Thompson": 48 - many(v_thompson, 60, 20000)[0][-1]}
check("correctness", "page", page["chances"] == CHANCES.tolist() and page["visits"] == 60 and all(abs(page["players"][k] - v) < 0.6 for k, v in again.items()),
      ", ".join(f"{k} {v:.1f}" for k, v in again.items()))

m = {k: v["mean"] for k, v in results["end"].items()}
typed = {"given up": 0.153, "second way": 0.025, "average 2": 0.34, "average 1": 0.67, "score 1": 0.98, "score 2": 0.99, "score 3": 0.84, "score 4": 0.62, "tell apart": 13000,
         "last 22": 0.90, "regret 1": 14.25, "greedy at 60": 6.3, "thompson at 60": 7.1}
q3, n3 = np.array([0.7, 0.6, 1 / 3, 0]), np.array([10, 5, 3, 2])
real = {"given up": round(given_up, 3), "second way": round(later, 3), "average 2": round(0.55 + bias[1], 2), "average 1": round(0.8 + bias[0], 2),
        **{f"score {i + 1}": round(float(v), 2) for i, v in enumerate(q3 + 0.5 * np.sqrt(log(21) / n3))}, "tell apart": round(4 * (0.16 + 0.79 * 0.21) / 0.01 ** 2, -3),
        "last 22": round(1 - 0.9 ** 22, 2), "regret 1": 15 * 0.25 + 10 * 0.45 + 10 * 0.6, "greedy at 60": round(48 - page["players"]["greedy"], 1), "thompson at 60": round(48 - page["players"]["Thompson"], 1)}
if not smoke:
    start = many(lambda n, q, t: lot((1 + n * q) / (1 + n)))
    best = results["change"]["best"]
    typed |= {"wrong at the end": 22, "median": 2.3, "ends": [13, 15, 74, 75, 147], "drawn": [16.4, 17.5, 22, 46], "halves": [77, 499, 55, 42], "after 300": [84, 2], "last": 30, "optimistic": 10}
    real |= {"wrong at the end": round(100 * results["greedy ends elsewhere"]), "median": round(results["end"]["greedy"]["median"] + 0.001, 1), "ends": [round(m[k]) for k in ("ucb 0.5", "thompson", "epsilon 0.1", "ucb 1.41", "greedy")],
             "drawn": [results["drawn"]["thompson"]["mean"], results["drawn"]["ucb 0.5"]["mean"], round(results["drawn"]["ucb 0.25"]["mean"]), round(results["drawn"]["ucb 1.0"]["mean"])],
             "halves": [round(half["step 0.1"]), round(half["average"]), round(steady["step 0.1"]), round(steady["average"])],
             "after 300": [round(100 * best[k][65]) for k in ("step 0.1", "average")], "last": round(100 * best["average"][-1]), "optimistic": round(100 * float(1 - start[2][-1]))}
check("correctness", "text", all(typed[k] == real[k] or abs(np.subtract(typed[k], real[k])).max() < 1e-9 for k in typed), str({k: v for k, v in real.items() if v != typed[k]} or f"{len(typed)} entries agree"))
results["bias"] = bias
check("prediction", "P1", min(m, key=m.get) == "thompson", str(m))
check("prediction", "P2", m["ucb 1.41"] > m["epsilon 0.1"], f"{m['ucb 1.41']} against {m['epsilon 0.1']}")
check("prediction", "P3", bias[1] <= -0.05, f"average {bias[1]:+.3f} off for 0.55, {bias[0]:+.3f} for 0.8")
check("prediction", "P4", half["step 0.1"] < half["average"] / 2, f"{half['step 0.1']:.1f} against {half['average']:.1f} after the swap, {steady['step 0.1']:.1f} against {steady['average']:.1f} before")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
