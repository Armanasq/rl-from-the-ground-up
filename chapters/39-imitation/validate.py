"""Checks of chapter 39.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  by hand    three steps with 10 % mistakes and no way back: 0.1 + 0.19 + 0.271 = 0.561 lost steps
  formulas   lost_steps against closed forms derived on the page, for 300 random settings
  published  a way back that is as rare as a mistake is the example of Kääriäinen quoted by Ross et al. (2011, p. 2, footnote 1)
  bounds     both theorems (Ross et al., pp. 2-3) in 400 random worlds with random experts and copies, and the case that reaches T² ε
  bridge     the chance to stay dry against powers of a transition matrix and against simulated walks
  answers    learning from the copy's own steps against the exact average over all orders in which tiles become known
  walks      all walks of an expert on the bridge up to 12 moves, counted without scratch.py: none reaches 95 %, one of 13 moves does
  frequencies  the most likely table of probabilities, found by gradient ascent, is the table of relative frequencies
  path       a robot driven through the plane along a circle, with distances from the centre of the circle, against Path
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29. For P1, P2 and P4 a pilot run with 3 learners per method had been seen: 2.5, 2.5, 2.5 falls per 1000 steps
             for the plain copy with 3000 answers, 1.4, 0.0, 0.0 for DAgger and three times 0.0 for shaken demonstrations. With 10 learners
             the standard error of a difference is about 0.25, so differences from 0.5 on can be seen
  P1         with 3000 answers DAgger falls less than a quarter as often as the plain copy
  P2         ten times as many demonstrations, 3000 instead of 300, lower the falls of the plain copy by less than 20 %
  P3         on the bridge, 12 steps of demonstration and 12 answers give a chance between 0.6 and 0.8 to stay dry for 50 steps
  P4         with 3000 answers, shaken demonstrations and DAgger differ by less than 0.5 falls per 1000 steps
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

torch.set_num_threads(1)
here = Path(__file__).parent
smoke = "--smoke" in sys.argv
SEEDS, SIZES, TEST = (2, (300, 900), (50, 300)) if smoke else (10, (300, 900, 3000), (200, 500))
results = {"seeds": SEEDS, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"39-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


rng = np.random.default_rng(390)

# ---------------------------------------------------------------- the chain
hand = s.lost_steps(3, 0.1, 0)
check("correctness", "by hand", abs(hand - 0.561) < 1e-12, f"{hand:.6f}")
gap = 0
for _ in range(300):
    T, e, r = int(rng.integers(1, 400)), rng.uniform(0.001, 0.5), rng.uniform(0, 0.5)
    rate = e + r                                                  # the distance to e / (e + r) shrinks by 1 - rate in each step
    want = e / rate * (T - (1 - rate) * (1 - (1 - rate) ** T) / rate)
    gap = max(gap, abs(s.lost_steps(T, e, r) - want), abs(s.lost_steps(T, e, 1 - e) - T * e), abs(s.lost_steps(T, e, 0) - (T - (1 - e) * (1 - (1 - e) ** T) / e)))
check("correctness", "formulas", gap < 1e-9, f"largest difference {gap:.0e}")
gap = max(abs(s.lost_steps(T, e, e) - (T / 2 - (1 - (1 - 2 * e) ** (T + 1)) / (4 * e) + 1 / 2)) for T in (1, 5, 50, 500) for e in (0.001, 0.01, 0.1, 0.4))
check("correctness", "published", gap < 1e-9, f"largest difference {gap:.0e}")

# ---------------------------------------------------------------- the two theorems in random worlds
def drive_both(world, cost, leader, follow, T):
    """Extra cost of the copy, its share of mistakes on the expert's steps and on its own, and u of the second theorem."""
    n = len(world)
    move = {"expert": world[np.arange(n), leader], "copy": np.einsum("sa,sat->st", follow, world)}
    pay = {"expert": cost[np.arange(n), leader], "copy": (follow * cost).sum(1)}
    wrong = 1 - follow[np.arange(n), leader]
    total, share, d = {}, {}, {}
    for who in move:
        p, total[who], share[who], d[who] = np.eye(n)[0], 0, 0, []
        for _ in range(T):
            d[who].append(p)
            total[who] += p @ pay[who]
            share[who] += p @ wrong / T
            p = p @ move[who]
    togo, u = np.zeros(n), 0
    for t in reversed(range(T)):                                  # cost of the rest if the expert drives
        q = cost + world @ togo
        togo = q[np.arange(n), leader]
        u = max(u, (q - togo[:, None])[d["copy"][t] > 0].max())
    return total["copy"] - total["expert"], share["expert"], share["copy"], u


tight1, tight2, broken = [], [], 0
for _ in range(400):
    n, m, T = int(rng.integers(2, 7)), int(rng.integers(2, 4)), int(rng.integers(1, 15))
    world, cost = rng.dirichlet(np.full(n, 0.2), size=(n, m)), rng.random((n, m)) * (rng.random((n, m)) < 0.5)
    leader = rng.integers(m, size=n)
    follow = (1 - 0.3 * rng.random((n, 1)) * (rng.random((n, 1)) < 0.5)) * np.eye(m)[leader]
    follow += (1 - follow.sum(1, keepdims=True)) * rng.dirichlet(np.ones(m), size=n)
    extra, e, own, u = drive_both(world, cost, leader, follow, T)
    broken += extra > T ** 2 * e + 1e-9 or extra > u * T * own + 1e-9
    if e > 1e-9:
        tight1.append(extra / (T ** 2 * e))
        tight2.append(extra / max(u * T * own, 1e-12))
T, e = 20, 0.01                                                   # rooms: start, on the way, lost; the copy errs only at the start, with chance T e
world = np.array([[[0, 1, 0], [0, 0, 1]], [[0, 1, 0], [0, 1, 0]], [[0, 0, 1], [0, 0, 1]]], float)
extra, share, _, u = drive_both(world, np.array([[0, 1], [0, 0], [1, 1]], float), np.zeros(3, int), np.array([[1 - T * e, T * e], [1, 0], [1, 0]]), T)
check("correctness", "bounds", broken == 0 and np.isclose(share, e) and np.isclose(extra, T ** 2 * e) and u == T, f"{broken} of 400 worlds break a bound; largest share used of the first {max(tight1):.2f}, of the second {max(tight2):.2f}; all mistakes at the start: extra cost {extra:.3f}, bound {T ** 2 * e:.3f}")

# ---------------------------------------------------------------- the bridge
def matrix(known, slip=0.1):
    M = np.zeros((6, 6))
    M[5, 5] = 1
    for i, tile in enumerate(range(-2, 3)):
        for step in (-1, 0, 1):
            p = 1 / 3 if tile not in known else 1 - slip if step == -np.sign(tile) else slip / 2
            M[i, i + step if 0 <= i + step < 5 else 5] += p
    return M


dry = lambda known, steps=50: 1 - np.linalg.matrix_power(matrix(known), steps)[2, 5]
sets = {"none": (), "middle": (0,), "three": (-1, 0, 1), "all": (-2, -1, 0, 1, 2)}
bridge = {name: float(dry(known)) for name, known in sets.items()}
gap = max(abs(s.stay_dry({t: s.expert(t) for t in known}, 50) - bridge[name]) for name, known in sets.items())
walks = 20_000 if smoke else 200_000
at, up = np.full(walks, 2), np.ones(walks, bool)
steps_to = matrix((0,)).cumsum(1)
for _ in range(50):
    at = (rng.random((walks, 1)) > steps_to[at]).sum(1)
z = (np.mean(at != 5) - bridge["middle"]) / np.sqrt(bridge["middle"] * (1 - bridge["middle"]) / walks)
check("correctness", "bridge", gap < 1e-12 and abs(z) < 4, f"{({k: round(v, 3) for k, v in bridge.items()})}, simulation {z:.1f} standard errors off")

state, average = {(frozenset([0]), 0): 1.0}, []                   # (tiles known, tile), after 12 straight steps of the expert
for asked in range(25):
    average.append(sum(p * dry(known) for (known, _), p in state.items()))
    new = {}
    for (known, tile), p in state.items():
        row = matrix(known)[tile + 2]
        for j, q in enumerate(row):
            if q:
                key = known | {tile}, 0 if j == 5 else j - 2
                new[key] = new.get(key, 0) + p * q
    state = new
tries = [s.stay_dry(s.clone(s.dagger_on_bridge([(0, 0)] * 12, 12, np.random.default_rng(k))), 50) for k in range(100 if smoke else 1000)]
z = (np.mean(tries) - average[12]) / (np.std(tries) / len(tries) ** 0.5)
check("correctness", "answers", abs(z) < 4, f"exact average after 12 answers {average[12]:.3f}, after 24 {average[24]:.3f}; {len(tries)} runs {z:.1f} standard errors off")

# ---------------------------------------------------------------- how few moves does an expert need who only walks?
front, dries, tops = {(((),) * 5, 2): ()}, {}, []                 # (votes per tile in the order shown, tile) -> the moves so far
for length in range(5 if smoke else 13):
    new = {}
    for (votes, tile), moves in front.items():
        for move in (-1, 0, 1):
            here_votes = dict(votes[tile])
            here_votes[move] = here_votes.get(move, 0) + 1
            goes = tile + move if 0 <= tile + move < 5 else 2
            new.setdefault((votes[:tile] + (tuple(here_votes.items()),) + votes[tile + 1:], goes), moves + (move,))
    front, top = new, (0, ())
    for (votes, _), moves in front.items():
        knows = tuple(max(v, key=lambda x: x[1])[0] if v else None for v in votes)
        if knows not in dries:
            M = np.array([[1 / 3 if k is None else 0.9 if j - i == k else 0.05 for j in range(-1, 6)] for i, k in enumerate(knows)]) * (np.abs(np.arange(-1, 6) - np.arange(5)[:, None]) < 2)
            dries[knows] = np.linalg.matrix_power(M[:, 1:6], 50)[2].sum()
        top = max(top, (dries[knows], moves))
    tops.append(top)
pairs, tile = [], 0
for move in tops[-1][1]:
    pairs.append((tile, move))
    tile = tile + move if abs(tile + move) < 3 else 0
same = abs(s.stay_dry(s.clone(pairs), 50) - tops[-1][0]) < 1e-9
check("correctness", "walks", same and round(tops[4][0], 3) == 0.891 and (smoke or tops[11][0] < 0.95 < tops[12][0]), ", ".join(f"{k + 1}: {v:.3f}" for k, (v, _) in enumerate(tops)) + f"; best {tops[-1][1]}")

counts, logits = np.array([[7, 2, 1], [0, 4, 4], [5, 0, 0]], float), torch.zeros((3, 3), requires_grad=True)
climb = torch.optim.Adam([logits], lr=0.1)
for _ in range(3000):
    loss = -(torch.tensor(counts, dtype=torch.float32) * logits.log_softmax(1)).sum() / counts.sum()
    climb.zero_grad()
    loss.backward()
    climb.step()
gap = np.abs(logits.softmax(1).detach().numpy() - counts / counts.sum(1, keepdims=True)).max()
check("correctness", "frequencies", gap < 5e-3, f"largest difference {gap:.0e}")

# ---------------------------------------------------------------- the geometry of the path
gap, step = 0, s.DT
s.DT = 0.0005
for _ in range(20):
    bend = rng.choice([-1, 1]) * rng.uniform(0.1, 0.6)
    path = s.Path(1, rng)
    path.curves[:] = bend
    place, angle, centre = np.zeros(2), 0.0, np.array([0, 1 / bend])
    for t in range(1200):                                         # 0.6 seconds, a new wheel position every 0.1
        wheel = int(rng.integers(5)) if t % 200 == 0 else wheel
        place += s.DT * np.array([np.cos(angle), np.sin(angle)])
        angle += s.DT * s.TURNS[wheel]
        path.drive(np.array([wheel]))
    offset = np.sign(bend) * (1 / abs(bend) - np.linalg.norm(place - centre))
    along = np.arctan2(place[0] * np.sign(bend), (centre - place)[1] * np.sign(bend)) / bend
    gap = max(gap, abs(offset - path.offset[0]), abs(along - path.along[0]), abs(angle - bend * path.along[0] - path.heading[0]))
s.DT = step
check("correctness", "path", gap < 1e-3 and path.falls[0] == 0, f"largest difference {gap:.0e} after 0.6 seconds, steps of 0.5 milliseconds")

# ---------------------------------------------------------------- copies that drive
robots, length = TEST


def test(copy):
    seen, wheel, falls = s.record(copy, robots, length, np.random.default_rng(9))
    return falls, float((copy(seen) != wheel).mean())


expert_falls = test(s.driver)[0]


def compare(sizes, seeds):
    table = {}
    for seed in range(seeds):
        r = np.random.default_rng(1000 + seed)
        for way, shaking in (("plain", 0.0), ("shaken", 1.0)):
            seen, wheel, _ = s.record(s.driver, 10, 300, r, shaking)
            runs = np.arange(len(seen)).reshape(300, 10).T.ravel()        # one run after the other
            for size in sizes:
                copy = s.imitate(seen[runs[:size]], wheel[runs[:size]], seed)
                table.setdefault(f"{way} {size}", []).append((*test(copy), float((copy(seen) != wheel).mean())))
        for copy, answers in s.dagger(max(sizes) // 300, r, seed):
            if answers in sizes:
                table.setdefault(f"dagger {answers}", []).append(test(copy))
    return {k: np.array(v) for k, v in table.items()}


table = compare(SIZES, SEEDS)
seen, wheel, _ = s.record(s.driver, 10, 300, np.random.default_rng(1000))
copy, path, at_fall = s.imitate(seen, wheel, 0), s.Path(200, np.random.default_rng(9)), []
for _ in range(500):                                              # where does a plain copy fall, and what would the expert have done there?
    now, before = path.see(), path.falls.copy()
    path.drive(copy(now))
    fell = path.falls > before
    at_fall += list(zip(np.abs(now[fell, 2]) > 0.5, copy(now[fell]) != s.driver(now[fell]) if fell.any() else []))
at_fall = np.array(at_fall)
why = {"expert reaches": float(np.abs(seen[:, 0]).max()), "falls": len(at_fall), "in sharp bends": float(at_fall[:, 0].mean()), "expert differs": float(at_fall[:, 1].mean())}
print("      the plain copy:", why)
s.HALF, s.BEND = 0.3, 0.8
wide_expert, wide = test(s.driver)[0], compare(SIZES[-1:], SEEDS)
s.HALF, s.BEND = 0.25, 0.6
mean = {k: v.mean(0) for k, v in table.items()}
error = {k: v.std(0, ddof=1) / len(v) ** 0.5 for k, v in table.items()}
for name, group in (("path of 50 cm", table), ("path of 60 cm, sharper bends", wide)):
    print("     ", name)
    for k, v in group.items():
        there = f", on the expert's {v[:, 2].mean():.3f}" if v.shape[1] == 3 else ""
        print(f"        {k:12s} falls {v[:, 0].mean():.2f} ± {v[:, 0].std(ddof=1) / len(v) ** 0.5:.2f}  disagrees on its own steps {v[:, 1].mean():.3f}{there}   {np.round(v[:, 0], 1).tolist()}")
print("      expert falls", expert_falls, wide_expert)
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

results.update(why=why, bridge=bridge, average=average, expert=[float(expert_falls), float(wide_expert)], table={k: v.round(4).tolist() for k, v in table.items()}, wide={k: v.round(4).tolist() for k, v in wide.items()})
big = SIZES[-1]
want = {"lost": [[0.53, 0.40, 0.10], [37.2, 8.4, 1.0], [901, 90, 10]], "bridge": [0.012, 0.265, 0.891, 0.988], "hand": 0.561}
real = {"lost": [[round(s.lost_steps(T, 0.01, b), k) for b in (0, 0.1, 0.99)] for T, k in ((10, 2), (100, 1), (1000, 0))], "bridge": [round(bridge[k], 3) for k in ("none", "middle", "three", "all")], "hand": round(hand, 3)}
if not smoke:
    want |= {"plain": [2.59, 2.62, 2.63], "shaken": [0.29, 0.0, 0.0], "dagger": [5.73, 0.97, 0.23], "own": [0.049, 0.116, 0.086], "wide": [0.05, 0.0, 0.169], "worst": 33.6, "answers": [0.47, 0.65], "why": [18, 263, 90, 93]}
    real |= {way: [round(float(mean[f"{way} {n}"][0]), 2) for n in SIZES] for way in ("plain", "shaken", "dagger")}
    real |= {"own": [round(float(x), 3) for x in (mean["plain 3000"][2], mean["plain 3000"][1], mean["dagger 3000"][1])], "wide": [round(float(wide[k][:, 0].mean()), 2) for k in ("plain 3000", "dagger 3000")] + [round(float(wide["plain 3000"][:, 1].mean()), 3)],
             "worst": round(float(table["dagger 300"][:, 0].max()), 1), "answers": [round(average[k], 2) for k in (12, 24)], "why": [round(100 * why["expert reaches"]), why["falls"], round(100 * why["in sharp bends"]), round(100 * why["expert differs"])]}
    (here / "data/bridge.json").write_text(json.dumps({"chance": {k: round(v, 4) for k, v in bridge.items()}, "answers": [round(x, 4) for x in average]}) + "\n")
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
check("prediction", "P1", mean[f"dagger {big}"][0] < mean[f"plain {big}"][0] / 4, f"{mean[f'dagger {big}'][0]:.2f} against {mean[f'plain {big}'][0]:.2f}")
check("prediction", "P2", mean[f"plain {big}"][0] > 0.8 * mean["plain 300"][0], f"{mean['plain 300'][0]:.2f} with 300, {mean[f'plain {big}'][0]:.2f} with {big}")
check("prediction", "P3", 0.6 < average[12] < 0.8, f"{average[12]:.3f}")
check("prediction", "P4", abs(mean[f"dagger {big}"][0] - mean[f"shaken {big}"][0]) < 0.5, f"{mean[f'dagger {big}'][0]:.2f} and {mean[f'shaken {big}'][0]:.2f}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
