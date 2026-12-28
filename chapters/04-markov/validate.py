"""Checks and experiments of chapter 04.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  matrix     both matrices against a map typed again here; rows sum to 1
  after      place after 1 to 12 moves against numpy's matrix power, and after 2 moves against the sums in the text
  visits     visits, length and ends of simulated runs, driven by a simulator typed here; within 4 standard errors
  two-rooms  E and H alone: N, ends and value against the fractions with 73 worked out by hand
  values     v from the linear system and from N r against the mean of the full distribution by the code of chapter 01
  patrol     long-run shares against the eigenvector for 1 and against visits divided by the length of a round
  wet        the chain of 16 states against runs simulated here with wheels that remember
  game       the best possible hit rate in the game, exactly
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  page       data/chain.json holds the matrices typed here
  text       numbers typed in the text against the values here
prediction   written on 2026-12-28, after the values of (E, dry) and (E, wet) were seen; may fail, and then stays on the page
  P1         a chain fitted to the rooms alone gets the variance of the total wrong by at least 10 %
  P2         in (E, wet), pushing left against the wall once and then going on is worth at least 1 point more than going down
"""
import importlib.util
import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
RUNS = 2000 if smoke else 60000
results = {"runs": RUNS, "checks": []}
rng = np.random.default_rng(4)


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"04-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- the flat typed again: up, down, left, right
NEXT = {"A": "ADAB", "B": "BBAC", "C": "CEBs", "D": "AFDD", "E": "CHEx", "F": "DFFG", "G": "GGFH", "H": "EHGc"}
PLACES, PAY = "ABCDEFGHsxc", {"s": 3, "x": -10, "c": 10}
CHANCE = {"down": [0, .8, .1, .1], "right": [.1, .1, 0, .8], "left": [.1, .1, .8, 0], "up": [.8, 0, .1, .1]}
WAY = {"west": dict(zip("ABCDEFGH", "down right down down down right right right".split())),
       "north": dict(zip("ABCDEFGH", "right right down down down right right right".split()))}
typed = {}
for k, way in WAY.items():
    M = np.zeros((11, 11))
    M[8:, 8:] = np.eye(3)
    for i, room in enumerate("ABCDEFGH"):
        for p, n in zip(CHANCE[way[room]], NEXT[room]):
            M[i, PLACES.index(n)] += p
    typed[k] = M
P = {"west": s.transition_matrix(s.WEST), "north": s.transition_matrix(s.NORTH)}
check("correctness", "matrix", all(np.allclose(P[k], typed[k]) and np.allclose(P[k].sum(1), 1) for k in P), "2 matrices, 11 rows each")
two = dict(zip(PLACES, s.after(P["west"], 0, 2).round(12)))
check("correctness", "after", all(np.allclose(s.after(P[k], 0, n), np.linalg.matrix_power(typed[k], n)[0]) for k in P for n in range(1, 13))
      and {a: v for a, v in two.items() if v} == {"A": 0.01, "B": 0.03, "C": 0.08, "D": 0.24, "F": 0.64}, "1 to 12 moves; 2 moves: " + str({a: v for a, v in two.items() if v}))


# ---------------------------------------------------------------- a simulator of its own, with or without memory in the wheels
def simulate(way, runs, slip=(0.2, 0.2), start=0, wet=None):
    """All runs at once. Returns visits per room, number of moves, end, total. slip = (after a good move, after a slip)."""
    nxt = np.array([[PLACES.index(c) for c in NEXT[r]] for r in "ABCDEFGH"])
    straight = np.array(["up down left right".split().index(way[r]) for r in "ABCDEFGH"])
    side = np.array([[2, 3], [2, 3], [0, 1], [0, 1]])
    at, seen, moves, total = np.full(runs, start), np.zeros((runs, 8)), np.zeros(runs), np.zeros(runs)
    wet = np.zeros(runs, int) if wet is None else np.full(runs, wet)
    while (go := np.flatnonzero(at < 8)).size:
        seen[go, at[go]] += 1
        slipped = rng.random(go.size) < np.array(slip)[wet[go]]
        d = straight[at[go]]
        d = np.where(slipped, side[d, rng.integers(2, size=go.size)], d)
        at[go] = nxt[at[go], d]
        moves[go] += 1
        total[go] += np.where(at[go] >= 8, np.array([0] * 8 + [3, -10, 10])[at[go]], -1)
        wet[go] = slipped
    return seen, moves, at - 8, total


worst = 0
for k in P:
    seen, moves, end, total = simulate(WAY[k], RUNS)
    N, B = s.visits(P[k])[0], s.ends(P[k])[0]
    z = [(seen[:, j].mean() - N[j]) / (seen[:, j].std() / sqrt(RUNS)) for j in range(8)]
    z += [(moves.mean() - N.sum()) / (moves.std() / sqrt(RUNS))] + [((end == e).mean() - B[e]) / sqrt(B[e] * (1 - B[e]) / RUNS) for e in range(3)]
    worst = max(worst, max(map(abs, z)))
check("correctness", "visits", worst < 4, f"24 quantities, largest deviation {worst:.1f} standard errors")

Q2 = np.array([[.1, .8], [.1, .1]])
N2 = np.linalg.inv(np.eye(2) - Q2)
hand = np.array([[90, 80], [10, 90]]) / 73
full = s.visits(P["west"])[np.ix_([4, 7], [4, 7])]
value = hand @ [-1.9, 7.8]
check("correctness", "two-rooms", np.allclose(N2, hand) and np.allclose(full, hand) and np.allclose(value, [453 / 73, 683 / 73])
      and np.allclose(s.ends(P["west"])[7, 1:], [0.1 * 10 / 73, 0.8 * 90 / 73]), f"N = {hand.round(3).tolist()}, value {value.round(3).tolist()}")

spec = importlib.util.spec_from_file_location("one", here.parent / "01-probability/scratch.py")
one = importlib.util.module_from_spec(spec)
spec.loader.exec_module(one)
r = {"west": s.move_rewards(s.WEST), "north": s.move_rewards(s.NORTH)}
v = {k: s.values(P[k], r[k]) for k in P}
means = {k: [one.expectation(one.totals(way, start=c)) for c in "ABCDEFGH"] for k, way in WAY.items()}
check("correctness", "values", all(np.allclose(v[k], means[k]) and np.allclose(s.visits(P[k]) @ r[k], means[k]) for k in P), "8 rooms, 2 routes, 2 ways")

ok, share = True, {}
for k in P:
    M = s.patrol(P[k])
    w, vectors = np.linalg.eig(M.T)
    u = np.real(vectors[:, np.argmin(abs(w - 1))])
    N = s.visits(P[k])[0]
    share[k] = s.long_run(M)
    ok &= np.allclose(share[k], u / u.sum()) and np.allclose(share[k], N / N.sum())
check("correctness", "patrol", ok, ", ".join(f"{k} {share[k] @ r[k]:.3f} per move" for k in P))

# ---------------------------------------------------------------- wet wheels
Q, R, rw = s.wet_chain(s.WEST)
vw = np.linalg.solve(np.eye(16) - Q, rw)
Nw = np.linalg.inv(np.eye(16) - Q)
worst = 0
for start, wet in ((0, 0), (4, 0), (4, 1)):
    seen, moves, end, total = simulate(WAY["west"], RUNS, (0.1, 0.6), start, wet)
    i = 8 * wet + start
    worst = max(worst, abs(total.mean() - vw[i]) / (total.std() / sqrt(RUNS)), abs(moves.mean() - Nw[i].sum()) / (moves.std() / sqrt(RUNS)))
    if (start, wet) == (0, 0):
        spread = total.var(), (total - total.mean()) ** 2
check("correctness", "wet", worst < 4 and np.allclose(Q.sum(1) + R.sum(1), 1), f"value and length from 3 states, largest deviation {worst:.1f} standard errors")

# a chain fitted to the rooms alone, from infinitely many runs: weigh both kinds of departure by how often they happen
n = Nw[0].reshape(2, 8)                                    # visits to (room, dry) and (room, wet), starting in (A, dry)
weight = n / n.sum(0)
fitted = sum(weight[w][:, None] * np.hstack([Q[8 * w:8 * w + 8, :8] + Q[8 * w:8 * w + 8, 8:], R[8 * w:8 * w + 8]]) for w in (0, 1))
rf = (weight * rw.reshape(2, 8)).sum(0)
vf = np.linalg.solve(np.eye(8) - fitted[:, :8], rf)


def second(Q, R, moves_reward=-1):
    """E[total] and variance for a chain whose moves cost 1 and whose ends pay 3, -10, 10."""
    pay = np.array([3, -10, 10])
    m1 = np.linalg.solve(np.eye(len(Q)) - Q, Q.sum(1) * moves_reward + R @ pay)
    m2 = np.linalg.solve(np.eye(len(Q)) - Q, Q.sum(1) + 2 * moves_reward * Q @ m1 + R @ pay ** 2)
    return m1, m2 - m1 ** 2


true, room_only = second(Q, R), second(fitted[:, :8], fitted[:, 8:])
error = spread[1].std() / sqrt(RUNS)
assert abs(spread[0] - true[1][0]) < 5 * error, "variance of the wet chain disagrees with the simulation"
push = -1 + 0.4 * vw[4] + 0.3 * vw[8 + 2] + 0.3 * vw[8 + 7]    # left holds with 0.4: a bump, dry; slips to C or H, wet
results["wet"] = {"E dry": round(vw[4], 2), "E wet": round(vw[12], 2), "E fitted": round(vf[4], 2), "A": round(vw[0], 3), "A fitted": round(vf[0], 3), "wet share E": round(float(weight[1][4]), 3),
                  "stairs from E": [round(float(v), 3) for v in (Q[4, 4], R[4, 1], R[12, 1], fitted[4, 9])], "variance": [round(float(true[1][0]), 2), round(float(room_only[1][0]), 2)],
                  "ends": [(Nw @ R)[0].round(4).tolist(), (np.linalg.inv(np.eye(8) - fitted[:, :8]) @ fitted[:, 8:])[0].round(4).tolist()], "push": round(float(push), 2), "visits E": n[:, 4].round(4).tolist()}
print(json.dumps(results["wet"]))

best = [float(max(s.after(P["west"], 0, k))) for k in range(2, 7)]
results["game"] = {"by moves": [round(b, 3) for b in best], "best": round(float(np.mean(best)), 3)}
check("correctness", "game", 0.3 < np.mean(best) < 0.7, f"best possible rate {np.mean(best):.3f}, by moves {results['game']['by moves']}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")
page = json.loads((here / "data/chain.json").read_text())
check("correctness", "page", page["places"] == PLACES and all(np.allclose(page["routes"][k]["P"], typed[k]) and page["routes"][k]["action"] == WAY[k] for k in P), "2 matrices")
half = {k: [int(np.argmax([s.after(P[k], 0, n)[8:].sum() > 0.5 for n in range(60)]))] for k in P}
results["routes"] = {k: {"visits": s.visits(P[k])[0].round(4).tolist(), "moves": round(float(s.visits(P[k])[0].sum()), 3), "ends": s.ends(P[k])[0].round(4).tolist(), "value": v[k].round(4).tolist(),
                         "share": share[k].round(4).tolist(), "per move": round(float(share[k] @ r[k]), 4), "done": [round(float(s.after(P[k], 0, n)[8:].sum()), 4) for n in range(31)]} for k in P}
Nw_, w_ = s.visits(P["west"]), results["wet"]
real = {"hit rate": round(100 * np.mean(best)), "moves": [round(results["routes"][k]["moves"], 2) for k in P], "wet visits": round(100 * w_["wet share E"]), "stairs": round(100 * w_["stairs from E"][3], 1),
        "E": [w_["E fitted"], w_["E dry"], w_["E wet"], w_["push"]], "A": [round(vw[0], 2), round(vf[0], 2)], "variance": [round(float(room_only[1][0]), 1), round(float(true[1][0]), 1)],
        "share of A": round(100 * float(share["west"][0]), 1), "per move": [round(float(share[k] @ r[k]), 2) for k in P], "C": [round(Nw_[0, 2], 3), round(solutions.ever(P["west"], 0, 2), 3)],
        "from E": [round(Nw_[4].sum(), 2), round(s.ends(P["west"])[4, 1], 3)], "same ends": float(np.abs(np.subtract(*w_["ends"])).max())}
want = {"hit rate": 52, "moves": [6.31, 5.76], "wet visits": 62, "stairs": 20.5, "E": [3.39, 6.77, -0.06, 4.29], "A": [4.05, 4.05], "variance": [17.2, 20.9], "share of A": 17.6, "per move": [0.65, 0.45],
        "C": [0.123, 0.111], "from E": [2.33, 0.123], "same ends": 0.0, "film": [0.62, 0.56, 0.96, 0.80, 0.10, 0.10]}
w6, n6, w16, n16 = [s.after(s.transition_matrix(route), 0, n) for n in (6, 16) for route in (s.WEST, s.NORTH)]
real["film"] = [round(float(x[s.PLACES.index(place)]), 2) for x, place in ((w6, "c"), (n6, "c"), (w16, "c"), (n16, "c"), (n16, "s"), (n16, "x"))]
check("correctness", "text", all(np.allclose(real[k], want[k], atol=1e-9) for k in want), str({k: v for k, v in real.items() if not np.allclose(v, want[k], atol=1e-9)} or f"{len(want)} entries agree"))
check("prediction", "P1", abs(room_only[1][0] / true[1][0] - 1) >= 0.1, f"variance {room_only[1][0]:.2f} instead of {true[1][0]:.2f}, mean {vf[0]:.3f} and {vw[0]:.3f}")
check("prediction", "P2", push >= vw[12] + 1, f"{push:.2f} against {vw[12]:.2f}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
