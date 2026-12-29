"""Checks of chapter 07.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  all        every one of the 65536 deterministic policies of the flat solved at discount 0.9 (smoke: every 16th); their maximum in each room is what value iteration
             and policy iteration return, and one policy reaches all eight maxima
  evaluate   sweeps against the linear equations, random policies
  improve    from 200 random policies at 0.9, one improvement never lowers a room
  contract   two random tables come closer by at least the factor 0.9 in one sweep
  stop       the endless patrol: true error after stopping against the bound
  floor      without slips the values of the larger floor follow from the numbers of moves to the charger and to the stairs, counted by a search
  never      a robot that always goes left has no value at discount 1: after n sweeps A is at -n; at 0.9 it is -10
  ties       random choice among equally good actions: no two rounds in a row agree in 200 rounds; with the rule of `improve` the loop ends
  stale      a loop that compares actions instead of policies returns 0.5 where the value is 1
  clicks     the game: 7 updates from the charger outwards, 36 in the order of the alphabet, 5 at least
  solutions  the printed solution passes exercise.py, whose expected numbers are worked out by hand
  page       data/solving.json against the map typed here
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-28 before the runs
  P1         patrol, discount 0.999, stopped when no value moves by more than 0.001: a value is still off by more than 0.5
  P2         larger floor, from the die: fewer than 10 improvements, and more sweeps in total than value iteration
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"07-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- the flat typed again: up, down, left, right
NEXT = {"A": "ADAB", "B": "BBAC", "C": "CEBs", "D": "AFDD", "E": "CHEx", "F": "DFFG", "G": "GGFH", "H": "EHGc"}
CHANCE = np.array([[.8, 0, .1, .1], [0, .8, .1, .1], [.1, .1, .8, 0], [.1, .1, 0, .8]])
ACTIONS, ROOMS, END = ["up", "down", "left", "right"], "ABCDEFGH", {"s": 3, "x": -10, "c": 10}
P, R = np.zeros((8, 4, 8)), np.zeros((8, 4))
for i, r in enumerate(ROOMS):
    for d, n in enumerate(NEXT[r]):
        R[i] += CHANCE[:, d] * END.get(n, -1)
        if n in ROOMS:
            P[i, :, ROOMS.index(n)] += CHANCE[:, d]
env = s.Grid(s.MAP)
vec = lambda v: np.array([v[r] for r in ROOMS])
plain = lambda acts: {r: {ACTIONS[a]: 1.0} for r, a in zip(ROOMS, acts)}
names = lambda policy: "".join(max(c, key=c.get)[0] for c in policy.values())
exact = lambda acts, g: np.linalg.solve(np.eye(8) - g * P[range(8), acts], R[range(8), acts])

acts = np.array(list(itertools.product(range(4), repeat=8)))[::16 if smoke else 1]
best9, _ = s.value_iteration(env, 0.9)
history9 = s.policy_iteration(env, s.uniform(env), 0.9)
top = np.array([ACTIONS.index(next(iter(history9[-1][0][r]))) for r in ROOMS])
acts = np.vstack([acts, top])
V = np.concatenate([np.linalg.solve(np.eye(8) - 0.9 * P[np.arange(8), a], R[np.arange(8), a][..., None])[..., 0] for a in np.array_split(acts, 16)])
gap = max(abs(V.max(0) - vec(best9)).max(), abs(vec(history9[-1][1]) - vec(best9)).max())
winners = np.unique(acts[(V > V.max(0) - 1e-9).all(1)], axis=0)
check("correctness", "all", gap < 1e-8 and len(winners) == 1 and (winners[0] == top).all(), f"{len(V)} policies, largest difference {gap:.0e}, best everywhere: {''.join(ACTIONS[a][0] for a in winners[0])}")

rng = np.random.default_rng(7)
gap = 0
for _ in range(5 if smoke else 40):
    a = rng.integers(4, size=8)
    gap = max(gap, abs(vec(s.evaluate(env, plain(a), 0.9)[0]) - exact(a, 0.9)).max())
history = s.policy_iteration(env, s.uniform(env), 1)
V1, sweeps1 = s.value_iteration(env, 1)
check("correctness", "evaluate", gap < 1e-8 and abs(vec(history[-1][1]) - exact([1, 3, 1, 1, 1, 3, 3, 3], 1)).max() < 1e-8 and abs(V1["H"] - 683 / 73) < 1e-8, f"largest difference {gap:.0e}")

worst = np.inf
for _ in range(20 if smoke else 200):
    a = rng.integers(4, size=8)
    v = exact(a, 0.9)
    better = s.improve(env, plain(a), dict(zip(ROOMS, v)), 0.9)
    worst = min(worst, (exact([ACTIONS.index(next(iter(better[r]))) for r in ROOMS], 0.9) - v).min())
check("correctness", "improve", worst > -1e-9, f"smallest change of any room {worst:.1e}")

update = lambda v, g: (R + g * P @ v).max(1)
factor = max(abs(update(v, 0.9) - update(w, 0.9)).max() / abs(v - w).max() for v, w in (rng.normal(size=(2, 8)) * rng.uniform(0.1, 20) for _ in range(5000)))
v = rng.normal(size=8)
check("correctness", "contract", factor <= 0.9 + 1e-12 and np.allclose(update(v, 0.9), [max(s.action_values(env, dict(zip(ROOMS, v)), r, 0.9).values()) for r in ROOMS]), f"largest factor of 5000 pairs {factor:.3f}")

# ---------------------------------------------------------------- stopping, on the endless patrol
Q = P.copy()
Q[:, :, 0] += 1 - P.sum(2)                                                         # what went to an end now goes to A
patrol, stops = s.Patrol(s.MAP), []
for g in (0.9, 0.99, 0.999):
    v, sweeps = s.value_iteration(patrol, g, 0.001)
    w = np.linalg.solve(np.eye(8) - g * Q[range(8), top], R[range(8), top])        # value of one policy, improved until it is the best
    while (a := (R + g * Q @ w).argmax(1)).tolist() and abs((R + g * Q @ w).max(1) - w).max() > 1e-9:
        w = np.linalg.solve(np.eye(8) - g * Q[range(8), a], R[range(8), a])
    stops.append({"gamma": g, "sweeps": sweeps, "value": float(w[0]), "error": float(abs(vec(v) - w).max()), "bound": 0.001 * g / (1 - g)})
results["stops"] = stops
check("correctness", "stop", all(x["error"] <= x["bound"] + 1e-9 for x in stops), "; ".join(f"{x['gamma']}: {x['sweeps']} sweeps, A {x['value']:.2f}, off by {x['error']:.4f}, bound {x['bound']:.4f}" for x in stops))

# ---------------------------------------------------------------- the larger floor
dry = s.Grid(s.FLOOR, slip=0)


def distance(goal):
    """Moves from every room to the nearest end of this kind, counted by a search from the ends."""
    queue = [(r, c) for r, row in enumerate(s.FLOOR) for c, m in enumerate(row) if m == goal]
    far = {spot: 0 for spot in queue}
    for r, c in queue:
        for spot in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if spot not in far and 0 <= spot[0] < len(s.FLOOR) and 0 <= spot[1] < len(s.FLOOR[0]) and s.FLOOR[spot[0]][spot[1]] == ".":
                far[spot] = far[r, c] + 1
                queue.append(spot)
    return {spot: n for spot, n in far.items() if n}


charger, stairs = distance("c"), distance("x")
v, _ = s.value_iteration(dry, 1)
hand = {k: max(10 - (charger[k] - 1), -10 - (stairs[k] - 1)) for k in charger}                  # one move less is paid -1 than there are moves
wrong = [k for k in v if abs(v[k] - hand[k]) > 1e-9]
jump = sum(-10 - stairs[k] > 10 - charger[k] for k in charger)
check("correctness", "floor", set(v) == set(hand) and not wrong, f"{len(v)} rooms, up to {max(charger.values())} moves away, {jump} from which the stairs pay best; different: {wrong}")
floor = s.Grid(s.FLOOR)
_, vi = s.value_iteration(floor, 1)
pi = s.policy_iteration(floor, s.uniform(floor), 1)


def heads_for(world):
    """Rooms from which the best arrows, followed without a slip, lead to the stairs. An arrow against a wall waits for a slip and counts as neither."""
    v, _ = s.value_iteration(world, 1)
    way, found = s.improve(world, s.uniform(world), v, 1), {"x": 0, "c": 0}
    for spot in world.rooms:
        for _ in range(100):
            if spot in found:
                found[spot] += 1
                break
            spot = world.neighbour(spot, next(iter(way[spot])))
    return found


to = heads_for(floor)
dearer = {fall: heads_for(s.Grid(s.FLOOR, ends={"s": 3, "x": fall, "c": 10}))["x"] for fall in (-15, -20, -30)}
results["heads for"] = {"-10": to, **dearer}
print("best arrows on the floor:", to, "rooms that lead to the stairs if a fall costs more:", dearer)
results["floor"] = {"rooms": len(floor.rooms), "value iteration": vi, "policy iteration": [n for *_, n in pi]}

# ---------------------------------------------------------------- three ways to go wrong
left = {r: {"left": 1.0} for r in ROOMS}
v, n = s.evaluate(env, left, 1, limit=500)
check("correctness", "never", n == 500 and abs(v["A"] + 500) < 1e-9 and abs(s.evaluate(env, left, 0.9)[0]["A"] + 10) < 1e-6, f"A after {n} sweeps {v['A']:.0f}")
calm = s.Grid(s.MAP, move=0)
flat_v = {r: 10.0 for r in ROOMS}
q = {r: s.action_values(calm, flat_v, r, 1) for r in ROOMS}
good = {r: [a for a in q[r] if q[r][a] > max(q[r].values()) - 1e-9] for r in ROOMS}
rounds = [tuple(rng.choice(good[r]) for r in ROOMS) for _ in range(200)]
safe = s.improve(calm, {r: {good[r][0]: 1.0} for r in ROOMS}, flat_v, 1)
check("correctness", "ties", all(a != b for a, b in zip(rounds, rounds[1:])) and safe == {r: {good[r][0]: 1.0} for r in ROOMS} and sum(len(x) == 4 for x in good.values()) == 6,
      f"equally good actions per room {[len(good[r]) for r in ROOMS]}")


def careless(pays):
    """One state, one move, then the end. Compares the likeliest action with the best one, as in the exercise."""
    policy = np.full(len(pays), 1 / len(pays))
    while True:
        value, old, new = policy @ pays, policy.argmax(), int(np.argmax(pays))
        policy = np.eye(len(pays))[new]
        if old == new:
            return value


check("correctness", "stale", careless(np.array([1, 0])) == 0.5 and careless(np.array([0, 1])) == 1, "0.5 if the best action comes first, 1 if it comes last")

# ---------------------------------------------------------------- the game
true = exact([1, 3, 1, 1, 1, 3, 3, 3], 1)
aim = (R + P @ true).argmax(1)


def arrows(v):
    q = R + P @ v
    mine = q[range(8), aim].copy()
    q[range(8), aim] = -np.inf
    return int((mine > q.max(1) + 1e-9).sum())


def clicks(order):
    v = np.zeros(8)
    for n, r in enumerate(itertools.cycle(order), 1):
        v[ROOMS.index(r)] = (R + P @ v).max(1)[ROOMS.index(r)]
        if arrows(v) == 8:
            return n


level, least = {(0.0,) * 8: ""}, 0
while not any(arrows(np.array(k)) == 8 for k in level):
    least, new = least + 1, {}
    for k, path in level.items():
        up = (R + P @ np.array(k)).max(1)
        for i in range(8):
            new.setdefault(k[:i] + (round(up[i], 10),) + k[i + 1:], path + ROOMS[i])
    level = new
v, right = np.zeros(8), []
for _ in range(12):
    v = (R + P @ v).max(1)
    right.append((arrows(v), round(float(abs(v - true).max()), 2)))
results["sweeps"] = right
check("correctness", "clicks", (clicks("HGFEDCBA"), clicks("ABCDEFGH"), least) == (7, 36, 5), f"{clicks('HGFEDCBA')}, {clicks('ABCDEFGH')}, {least}: {[p for k, p in level.items() if arrows(np.array(k)) == 8]}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

page = json.loads((here / "data/solving.json").read_text())
ok = max(abs(page["best"][r] - x) for r, x in zip(ROOMS, true)) < 1e-6
for i, r in enumerate(ROOMS):
    for j, a in enumerate(ACTIONS):
        row = {}
        for p, n in zip(CHANCE[j], NEXT[r]):
            row[n] = row.get(n, 0) + p
        ok &= all(abs({n: p for p, n in page["next"][r][a]}.get(n, 0) - p) < 1e-9 for n, p in row.items())
check("correctness", "page", ok, "32 rows, 8 values")

counts = {"two arrays": s.value_iteration(env, 1, 1e-6)[1], "A to H": s.value_iteration(env, 1, 1e-6, in_place=True)[1], "H to A": s.value_iteration(env, 1, 1e-6, "HGFEDCBA", True)[1]}
results["orders"] = counts
total = sum(n for *_, n in pi)
qh = s.action_values(env, history[0][1], "H", 1)
qe = s.action_values(env, V1, "E", 1)
want = {"q in H": [-9.41, -6.91, -16.34, 6.16, -6.625], "q in E": [2.49, 6.21, 5.37, -6.79], "orders": [26, 21, 17], "rounds": [names(p) for p, *_ in history[1:]], "second v": [1.17, 4.12], "arrows after": [5, 3.95], "E by hand": 6.21, "patrol sweeps": [61, 645, 6478], "patrol error": [0.0088, 0.0984, 0.9984],
        "patrol A": [2.6, 61.2, 648.6], "floor": [99, 73, 9, 7847, 7231], "stairs": [46, 0], "states": 8 * 2 ** 8, "sweep 1": [7.8, 2.2], "sweep 2": 5.04}
one, two = update(np.zeros(8), 1), update(update(np.zeros(8), 1), 1)
real = {"q in H": [round(qh[a], 2) for a in ACTIONS] + [round(history[0][1]["H"], 3)], "q in E": [round(qe[a], 2) for a in ACTIONS], "orders": list(counts.values()), "rounds": ["rrrddrrr", "drdddrrr"], "second v": [round(history[1][1]["A"], 2), round(history[2][1]["A"], 2)], "arrows after": [next(i for i, x in enumerate(right, 1) if x[0] == 8), next(x[1] for x in right if x[0] == 8)],
        "E by hand": round(0.8 * (-1 + 9.36) + 0.1 * (-1 + 6.21) - 1, 2), "patrol sweeps": [x["sweeps"] for x in stops], "patrol error": [round(x["error"], 4) for x in stops], "patrol A": [round(x["value"], 1) for x in stops],
        "floor": [len(floor.rooms), vi, len(pi) - 1, total, pi[0][2]], "stairs": [to["x"], dearer[-30]], "states": 2048, "sweep 1": [round(one[7], 2), round(one[2], 2)], "sweep 2": round(two[6], 2)}
want["film"], now, counting = [84, 8, 0], dict.fromkeys(floor.rooms, 0.0), []
for k in range(1, 28):
    now = {r: max(s.action_values(floor, now, r, 1).values()) for r in floor.rooms}
    counting.append(sum(abs(v + k) < 0.5 for v in now.values()))
real["film"] = [counting[k - 1] for k in (10, 20, 27)]
off = {k: (real[k], want[k]) for k in want if (real[k] != want[k] if k == "rounds" else not np.allclose(real[k], want[k], atol=1e-9))}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
check("prediction", "P1", stops[2]["error"] > 0.5, f"{stops[2]['error']:.3f}")
check("prediction", "P2", len(pi) - 1 < 10 and total > vi, f"{len(pi) - 1} improvements, {total} sweeps against {vi}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
