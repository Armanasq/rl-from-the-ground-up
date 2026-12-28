"""Checks of chapter 00.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  routes     totals of the three routes in the text against sums done by hand: 1, 6, -13
  shortest   the best total from A over every policy, by breadth-first search on a map typed again here: 6
  random     mean total of the random agent against the exact expectation, a linear system solved for the same
             50-move limit; within 4 standard errors
  memory     averages after two hand-computed episodes
  bonus      pacing between A and B with a bonus of 2 for B: 25 * 2 - 25 = 25
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  browser    data/world.json, which the page plays, has the same moves as the map typed here
prediction   written on 2026-12-28 before the first run; may fail, and then stays on the page
  P1         after 200 episodes, more runs find the charger with explore = 0.1 than with 0, by at least 10 points
  P2         with explore = 0, at least 20 % of the runs settle on the weak socket
  P3         explore = 0.5 finds the charger as often as 0.1 (within 5 points) but earns less while learning
What 1000 runs can resolve: the standard error of a difference of two shares is at most 2.2 points, so 80 % power for 6.3.
"""
import json
import random
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
RUNS = 40 if smoke else 1000
results = {"runs": RUNS, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"00-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}")


# The world typed a second time, as neighbours instead of coordinates: up, down, left, right. "" is a bump.
NEXT = {"A": ["", "D", "", "B"], "B": ["", "", "A", "C"], "C": ["", "E", "B", "s"], "D": ["A", "F", "", ""],
        "E": ["C", "H", "", "x"], "F": ["D", "", "", "G"], "G": ["", "", "F", "H"], "H": ["E", "", "G", "c"]}
PAY = {"s": 3, "x": -10, "c": 10}
ACTIONS = ["up", "down", "left", "right"]

by_hand = {"right right right": 1, "down down right right right": 6, "right right down right": -13}
got = {k: s.total(s.follow(*k.split())[0]) for k in by_hand}
check("correctness", "routes", got == by_hand, str(got))

far, queue = {"A": 0}, deque("A")
while queue:
    room = queue.popleft()
    for n in NEXT.get(room, []):
        if n and n not in far:
            far[n] = far[room] + 1
            queue.append(n)
best = max(PAY[e] - (far[e] - 1) for e in PAY)
found = max(s.test_run(s.learn(200, 0.1, seed)[0])[0] for seed in range(20))
check("correctness", "shortest", best == 6 == found, f"search {best}, best of 20 learners {found}")

value = {r: 0.0 for r in NEXT}                       # expected total with n moves left, n = 1 .. 50
for _ in range(50):
    value = {r: sum(PAY[n] if n in PAY else -1 + value[n or r] for n in NEXT[r]) / 4 for r in NEXT}
rng = random.Random(1)
totals = np.array([s.total(s.run(lambda room: rng.choice(ACTIONS))[0]) for _ in range(2000 if smoke else 20000)])
error = totals.std(ddof=1) / len(totals) ** 0.5
check("correctness", "random", abs(totals.mean() - value["A"]) < 4 * error,
      f"simulated {totals.mean():.2f} +- {error:.2f}, exact {value['A']:.2f}")
results["random_exact"] = round(value["A"], 2)

memory = {(r, a): [0, 0] for r in s.ROOMS for a in s.MOVES}
s.remember(memory, s.follow("right", "right", "right")[0])               # -1 -1 +3: 1, 2, 3 still to come
s.remember(memory, s.follow("right", "right", "down", "right")[0])       # -1 -1 -1 -10: -13, -12, -11, -10
want = {("A", "right"): [-12, 2], ("B", "right"): [-10, 2], ("C", "right"): [3, 1], ("C", "down"): [-11, 1], ("E", "right"): [-10, 1]}
check("correctness", "memory", all(memory[k] == want.get(k, [0, 0]) for k in memory), "A right averages (1 - 13) / 2 = -6")

pacing = {"A": "right", "B": "left"}
paced = s.total(s.run(lambda room: pacing[room], rule=s.step_with_bonus)[0])
check("correctness", "bonus", paced == 25 * 2 - 25, f"50 moves between A and B collect {paced}")

check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

world = json.loads((here / "data/world.json").read_text())
typed = {r: {a: [n, PAY[n], True] if n in PAY else [n or r, -1, False] for a, n in zip(ACTIONS, NEXT[r])} for r in NEXT}
check("correctness", "browser", world["step"] == typed, f"{sum(map(len, typed.values()))} moves")



def train(job):
    """End of the test run and mean total while learning, for one learner."""
    episodes, explore, seed = job
    memory, totals = s.learn(episodes, explore, seed)
    return s.test_run(memory)[1], float(np.mean(totals))


def shares(pool, episodes, explore, runs):
    ends, during = zip(*pool.map(train, [(episodes, explore, seed) for seed in range(runs)], chunksize=20))
    share = {name: ends.count(e) / runs for name, e in (("charger", "c"), ("socket", "s"), ("stairs", "x"))}
    row = {**share, "none": round(1 - sum(share.values()), 4), "earned": round(float(np.mean(during)), 2)}
    print(episodes, explore, row, flush=True)
    return row


def fixed(policy, explore):
    """Exact mean total from A when `policy` is followed and a share `explore` of the moves is random."""
    v = dict.fromkeys(NEXT, 0.0)
    for _ in range(50):
        q = {r: [PAY[n] if n in PAY else -1 + v[n or r] for n in NEXT[r]] for r in NEXT}
        v = {r: (1 - explore) * q[r][ACTIONS.index(policy[r])] + explore * sum(q[r]) / 4 for r in NEXT}
    return round(v["A"], 2)


with ProcessPoolExecutor(6) as pool:
    results["explore"] = {str(x): shares(pool, 200, x, RUNS) for x in (0.0, 0.05, 0.1, 0.2, 0.5)}
    # Added after P3 had failed. First explanation: with many random moves the socket really is the better goal. The exact
    # values reject it. Second: the two goals come closer, so more episodes are needed to tell them apart.
    results["episodes"] = {str(n): {str(x): shares(pool, n, x, RUNS // 5) for x in (0.0, 0.1, 0.5)} for n in (1000, 5000)}
rest = {"D": "down", "F": "right", "G": "right", "H": "right", "E": "down", "B": "right"}
results["goals"] = {str(x): {"socket": fixed({**rest, "A": "right", "C": "right"}, x),
                             "charger": fixed({**rest, "A": "down", "C": "down"}, x)} for x in (0.0, 0.1, 0.2, 0.5)}
print(results["goals"])
e = results["explore"]
gain = e["0.1"]["charger"] - e["0.0"]["charger"]
check("prediction", "P1", gain >= 0.10, f"{100 * gain:+.1f} points")
check("prediction", "P2", e["0.0"]["socket"] >= 0.20, f"{100 * e['0.0']['socket']:.1f} %")
check("prediction", "P3", abs(e["0.5"]["charger"] - e["0.1"]["charger"]) <= 0.05 and e["0.5"]["earned"] < e["0.1"]["earned"],
      f"charger {e['0.5']['charger']:.3f} against {e['0.1']['charger']:.3f}, earned {e['0.5']['earned']} against {e['0.1']['earned']}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
