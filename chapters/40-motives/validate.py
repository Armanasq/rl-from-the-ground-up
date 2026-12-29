"""Checks of chapter 40.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  by hand    two options of value 1 and 0.7 with care 0.3: probabilities 0.731 and 0.269, soft value 1.094
  counts     the discounted number of events of the expert against simulated runs
  shaping    300 random potentials: the best actions, the soft policy and the points of any policy change as the proof on the page says
  converse   300 random value functions: the reward built from policy and values gives the policy back; and the number of directions
             that a policy says nothing about, from ranks of derivatives taken by differences: 8 of 32 for the full table, 1 of 4 for the events
  slope      the gradient of the loss against differences of its value, at 50 random places
  floor      the smallest value of the loss is the care times the entropy of the expert, computed on its own; 200 random rewards lie above it
  found      the rewards found are the truth plus a multiple of the hidden direction, and give the expert's policy
  disguise   the reward ln(policy) gives the copied policy in the changed flat and in 50 random worlds
  classifier with the rest after the end counted, the classifier ends at 1/2 and the policy at the expert's; without it neither happens
  settings   how many settings of the first game explain all eight arrows, counted with a second solver
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   P1 to P3 were written down on 2026-12-29 before any comparison with copied moves had been run, P4 after the results for a care of 0.3
             had been seen, but before any run with a care of 0.1. Losses are points per run from room A. The standard error of a mean over 100 repetitions
             is up to 0.1, so differences from 0.3 on can be seen
  P1         from 10 runs, the rewards found lose less than half as many points in the old flat as the copied moves
  P2         from 30 runs, with stairs and socket exchanged, the rewards found lose less than 1 point and the copied moves more than 5
  P3         from 300 runs, the copied moves lose less than 0.1 points in the old flat
  P4         with the box in G and 30 runs, an expert who is more careful (0.1 instead of 0.3) leads to more than twice the loss
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

smoke, here, began = "--smoke" in sys.argv, Path(__file__).parent, time.time()
SEEDS, RUNS = (10, (10, 30)) if smoke else (100, (1, 3, 10, 30, 100, 300))
results, rng = {"seeds": SEEDS, "checks": []}, np.random.default_rng(40)


def check(kind, name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {kind}  {name}: {detail}", flush=True)
    results["checks"].append({"id": f"40-{name}", "kind": kind, "pass": bool(ok), "detail": detail})


home, blocked = s.Grid(s.MAP), s.Grid(s.BLOCKED)
P, F = s.tables(home)
rooms = list(home.rooms)
expert, V = s.soft_policy(P, F @ s.TRUTH)
wanted = s.counts(F, s.visits(P, expert))
HIDDEN = np.array([s.GAMMA - 1, -1, -1, -1])

# ---------------------------------------------------------------- the careful expert
policy, value = s.soft_policy(np.zeros((1, 2, 1)), np.array([[1.0, 0.7]]))
check("correctness", "by hand", abs(policy[0, 0] - 0.7310585786) < 1e-9 and abs(value[0] - 1.0939785063) < 1e-9, f"{policy[0].round(4).tolist()}, {value[0]:.4f}")

many = 20_000 if smoke else 200_000
where, weight, seen = np.zeros(many, int), np.ones(many), np.zeros((many, 4))
going = np.arange(many)
table = {}                                                        # (room, action) -> places and chances, straight from the rules of chapter 05
for i, room in enumerate(rooms):
    for a, action in enumerate(s.MOVES):
        merged = {}
        for (new, _), p in home.table(room, action).items():
            merged[new] = merged.get(new, 0) + p
        table[i, a] = list(merged), np.cumsum(list(merged.values()))
while len(going):
    now = where[going].copy()
    a = (rng.random(len(going))[:, None] > expert[now].cumsum(1)[:, :3]).sum(1)
    u, still = rng.random(len(going)), []
    for (i, act) in sorted(set(zip(now.tolist(), a.tolist()))):
        mine = np.flatnonzero((now == i) & (a == act))
        names, steps = table[i, act]
        for k, j in zip(mine, np.searchsorted(steps[:-1], u[mine])):
            g, new = going[k], names[j]
            seen[g, s.EVENTS.index(new) if new in "sxc" else 0] += weight[g]
            if new not in "sxc":
                where[g] = rooms.index(new)
                weight[g] *= s.GAMMA
                still.append(g)
    going = np.array(sorted(still), int)
z = (seen.mean(0) - wanted) / (seen.std(0) / many ** 0.5)
check("correctness", "counts", np.abs(z).max() < 4, f"{wanted.round(3).tolist()}; {many} runs, standard errors off {z.round(1).tolist()}")


# ---------------------------------------------------------------- what a behaviour does not tell
def best_values(P, R, sweeps=600):
    v = np.zeros(len(P))
    for _ in range(sweeps):
        q = R + s.GAMMA * P @ v
        v = q.max(1)
    return q


gaps, same = np.zeros(3), True
R = F @ s.TRUTH
q = best_values(P, R)
for _ in range(30 if smoke else 300):
    potential = rng.normal(0, 10, len(P))
    shaped = R + s.GAMMA * P @ potential - potential[:, None]     # ends have the potential 0
    q2, other = best_values(P, shaped), rng.dirichlet(np.ones(4), len(P))
    same &= (q2.argmax(1) == q.argmax(1)).all()
    gaps = np.maximum(gaps, [np.abs(q2 - q + potential[:, None]).max(), np.abs(s.soft_policy(P, shaped)[0] - expert).max(),
                             abs((s.visits(P, other) * (shaped - R)).sum() + potential[0])])
check("correctness", "shaping", same and gaps.max() < 1e-8, f"largest differences {', '.join(f'{g:.0e}' for g in gaps)}")

gap = 0
for _ in range(30 if smoke else 300):
    free = rng.normal(0, 10, len(P))
    built = s.CARE * np.log(expert) + free[:, None] - s.GAMMA * P @ free
    policy, value = s.soft_policy(P, built)
    gap = max(gap, np.abs(policy - expert).max(), np.abs(value - free).max())


def blind(basis):                                                 # basis[k] is a change of the reward table; how many of them can the policy not see?
    h = 1e-4
    slopes = [(np.log(s.soft_policy(P, R + h * b)[0]) - np.log(s.soft_policy(P, R - h * b)[0])).ravel() / (2 * h) for b in basis]
    return len(basis) - np.linalg.matrix_rank(np.array(slopes), tol=1e-4)


free_table, free_events = blind(np.eye(32).reshape(32, 8, 4)), blind(np.moveaxis(F, 2, 0))
check("correctness", "converse", gap < 1e-8 and (free_table, free_events) == (8, 1), f"largest difference {gap:.0e}; unseen directions {free_table} of 32, {free_events} of 4")

# ---------------------------------------------------------------- the loss
gap = 0
for _ in range(50):
    theta, h = s.TRUTH * rng.uniform(-0.5, 1.5, 4), 1e-4
    slope = [(s.loss(P, F, theta + h * e, wanted, 0.01)[0] - s.loss(P, F, theta - h * e, wanted, 0.01)[0]) / (2 * h) for e in np.eye(4)]
    gap = max(gap, np.abs(slope - s.loss(P, F, theta, wanted, 0.01)[1]).max())
check("correctness", "slope", gap < 1e-5, f"largest difference {gap:.0e}")


def fast_fit(P, F, wanted, pull=0.0):
    """Newton's method: the same minimum as fit, in a few steps. The second derivatives are differences of the gradient."""
    theta = np.zeros(F.shape[2])
    for _ in range(100):
        value, slope = s.loss(P, F, theta, wanted, pull)
        if np.abs(slope).max() < 1e-8:
            break
        H = np.array([(s.loss(P, F, theta + 1e-4 * e, wanted, pull)[1] - s.loss(P, F, theta - 1e-4 * e, wanted, pull)[1]) / 2e-4 for e in np.eye(len(theta))])
        step, size = np.linalg.lstsq(H + 1e-9 * np.eye(len(theta)), slope, rcond=None)[0], 1.0
        while s.loss(P, F, theta - size * step, wanted, pull)[0] > value - 1e-4 * size * slope @ step and size > 1e-8:
            size /= 2
        theta = theta - size * step
    return theta


theta = fast_fit(P, F, wanted)
slow = s.fit(P, F, wanted)
walk = np.einsum("sa,sat->st", expert, P)
entropy = np.linalg.solve(np.eye(8) - s.GAMMA * walk, -(expert * np.log(expert)).sum(1))[0]
lowest = s.loss(P, F, theta, wanted)[0]
above = min(s.loss(P, F, rng.normal(0, 8, 4), wanted)[0] for _ in range(200)) - s.CARE * entropy
check("correctness", "floor", abs(lowest - s.CARE * entropy) < 1e-7 and above > 0, f"loss {lowest:.6f}, care times entropy {s.CARE * entropy:.6f}, nearest random reward {above:.2f} above")
c = (theta - s.TRUTH) @ HIDDEN / (HIDDEN @ HIDDEN)
away = np.abs(s.TRUTH + c * HIDDEN - theta).max()
differ = np.abs(s.soft_policy(P, F @ slow)[0] - expert).max()
check("correctness", "found", away < 1e-4 and np.abs(s.soft_policy(P, F @ theta)[0] - expert).max() < 1e-6 and differ < 1e-3,
      f"{theta.round(3).tolist()} = truth {c:+.4f} times the hidden direction, up to {away:.0e}; after 3000 plain steps {slow.round(3).tolist()}, probabilities off by {differ:.0e}")

# ---------------------------------------------------------------- other flats
worlds = {"old": home, "box": blocked, "exchanged": s.Grid(["ABCx", "D#Es", "FGHc"])}


def scorer(env):
    P2, F2 = s.tables(env)
    kept, points = [rooms.index(r) for r in env.rooms], lambda policy: float(s.counts(F2, s.visits(P2, policy)) @ s.TRUTH)
    return P2, F2, kept, points


worlds = {name: scorer(env) for name, env in worlds.items()}
P2, F2, kept, points = worlds["box"]
gap = np.abs(s.soft_policy(P2, s.CARE * np.log(expert[kept]))[0] - expert[kept]).max()
for _ in range(50):
    n = int(rng.integers(2, 9))
    other, any_policy = rng.dirichlet(np.ones(n + 1), (n, 4))[:, :, :n], rng.dirichlet(np.ones(4), n)
    gap = max(gap, np.abs(s.soft_policy(other, s.CARE * np.log(any_policy))[0] - any_policy).max())
check("correctness", "disguise", gap < 1e-9, f"largest difference {gap:.0e}")
box = {"expert": points(s.soft_policy(P2, F2 @ s.TRUTH)[0]), "copied": points(expert[kept]), "found": points(s.soft_policy(P2, F2 @ theta)[0]), "shifted": points(s.soft_policy(P2, F2 @ (s.TRUTH + 5 * HIDDEN))[0])}
start = {"truth": float(V[0]), "shifted": float(s.soft_policy(P, F @ (s.TRUTH + 5 * HIDDEN))[1][0])}
print("      points with the box in G:", box, " soft value of A:", start)


def lost(care, runs, seeds, pull, names):
    """Points lost against the expert, for the rewards found and for the copied moves; and the rewards."""
    before, s.CARE = s.CARE, care
    leader = s.soft_policy(P, F @ s.TRUTH)[0]
    best = {name: worlds[name][3](s.soft_policy(worlds[name][0], worlds[name][1] @ s.TRUTH)[0]) for name in names}
    out, rewards = [], []
    for seed in range(seeds):
        pairs, seen = s.demonstrate(P, F, leader, runs, np.random.default_rng([seed, runs]))
        found, copied = fast_fit(P, F, seen, pull), s.copy_moves(pairs, len(P))
        rewards.append(found)
        out.append([[best[name] - w[3](s.soft_policy(w[0], w[1] @ found)[0]), best[name] - w[3](copied[w[2]])] for name, w in worlds.items() if name in names])
    s.CARE = before
    return np.array(out), np.array(rewards)


both = lambda x: (x.mean(0).round(3).tolist(), (x.std(0, ddof=1) / len(x) ** 0.5).round(3).tolist())
data = {}
for runs in RUNS:
    out, found = lost(0.3, runs, SEEDS, 0.001, list(worlds))
    data[runs] = {"mean": both(out)[0], "error": both(out)[1], "rewards": [np.percentile(found, k, axis=0).round(2).tolist() for k in (10, 50, 90)]}
    print(f"      {runs:3d} runs, points lost (rewards found, copied moves):", {n: f"{m} ± {e}" for n, m, e in zip(worlds, *both(out))}, "rewards, 10th to 90th percentile", data[runs]["rewards"], flush=True)
stronger = both(lost(0.3, 30, SEEDS, 0.01, ["old", "box"])[0])
careful = both(lost(0.1, 30, SEEDS, 0.001, ["old", "box"])[0])
print("      30 runs, pull 0.01:", stronger, " care 0.1:", careful)

# ---------------------------------------------------------------- the classifier
full, rested = s.with_rest(P), np.vstack([expert, np.full(4, 0.25)])
policy, history = s.imitate_by_doubt(full, s.visits(full, rested))
forgot, story = s.imitate_by_doubt(P, s.visits(P, expert))
distance = [[float(h[k][0]) for k in (0, 10, 100, 399)] for h in (history, story)]
doubts = [[float(h[-1][1].min()), float(h[-1][1].max())] for h in (history, story)]
lasts = [float(1 / (1 - s.GAMMA)), float(s.visits(P, forgot).sum()), float(s.visits(P, expert).sum())]
check("correctness", "classifier", np.abs(policy - rested).max() < 1e-3 and abs(np.array(doubts[0]) - 0.5).max() < 1e-3 and distance[1][3] > 1,
      f"distances {np.round(distance, 3).tolist()}, doubts {np.round(doubts, 3).tolist()}, discounted steps of the copy without rest {lasts[1]:.2f}, of the expert {lasts[2]:.2f}")

# ---------------------------------------------------------------- the first game: all settings of its sliders
arrows, idx = q.argmax(1), np.arange(8)
grid = np.array(list(itertools.product((-3, -2, -1, 0, 1), range(-10, 16, 5), range(-10, 16, 5), range(-10, 16, 5))), float)
follow = np.linalg.inv(np.eye(8) - s.GAMMA * P[idx, arrows])      # values of the expert's arrows, by solving equations
fits = [[], []]
for setting in grid:
    r = F @ setting
    swept, solved = best_values(P, r, 300), r + s.GAMMA * P @ (follow @ r[idx, arrows])
    for k, x in enumerate((swept, solved)):
        fits[k].append(bool((x[idx, arrows] >= x.max(1) - 1e-9).all()))
least = float(np.diff(np.sort(q, 1)[:, -2:]).min())
check("correctness", "settings", fits[0] == fits[1] and fits[0][[*map(tuple, grid)].index((0, 0, 0, 0))], f"{sum(fits[0])} of {len(grid)} settings, by sweeps and by equations; smallest advantage of an arrow {least:.2f}")

problems = exercise.grade(solutions)
check("correctness", "solutions", not problems, f"problems found: {problems}")

results.update(expert=expert.round(4).tolist(), wanted=wanted.tolist(), found=theta.tolist(), box=box, start=start, data=data, stronger=stronger, careful=careful, distance=distance, doubts=doubts, lasts=lasts)
want = {"A": [0.026, 0.842, 0.036, 0.096], "events": [4.187, 0.049, 0.016, 0.517], "slow": [-1.10, 2.03, -10.96, 9.03], "box": [-0.21, -8.07, -0.21, -0.21], "start": [1.32, -3.68], "fits": [133, 1080],
        "distance": [[11.9, 0.8, 0.0, 0.0], [8.5, 4.0, 4.8, 4.8]], "doubts": [[0.5, 0.5], [0.12, 1.0]], "lasts": [10.0, 8.5, 4.8], "points": 0.97}
real = {"A": expert[0].round(3).tolist(), "events": wanted.round(3).tolist(), "slow": slow.round(2).tolist(), "box": [round(box[k], 2) for k in ("expert", "copied", "found", "shifted")], "start": [round(start[k], 2) for k in ("truth", "shifted")],
        "fits": [sum(fits[0]), len(grid)], "distance": np.round(distance, 1).tolist(), "doubts": np.round(doubts, 2).tolist(), "lasts": np.round(lasts, 1).tolist(), "points": round(float(wanted @ s.TRUTH), 2)}
if not smoke:
    want |= {"old": [[1.21, 0.61, 0.41, 0.24, 0.18, 0.13], [1.63, 0.38, 0.11, -0.01, 0.0, -0.01]], "with box": [[1.54, 0.63, 0.49, 0.16, 0.04, -0.01], [8.49, 8.45, 8.04, 7.93, 7.91, 7.87]],
             "third": [1.46, 0.5], "pull": 0.56, "careful": 0.4, "stairs": [-18, 1]}
    real |= {name: [[abs(round(data[n]["mean"][w][k], 2)) if abs(data[n]["mean"][w][k]) < 0.005 else round(data[n]["mean"][w][k], 2) for n in RUNS] for k in (0, 1)] for w, name in ((0, "old"), (1, "with box"))}
    real |= {"third": [round(x, 2) for x in data[30]["mean"][2]], "pull": round(stronger[0][0][0], 2), "careful": round(careful[0][1][0], 2), "stairs": [round(data[30]["rewards"][k][2]) for k in (0, 2)]}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
at = lambda runs, world, way: data[runs]["mean"][list(worlds).index(world)][way]
check("prediction", "P1", at(10, "old", 0) < at(10, "old", 1) / 2, f"{at(10, 'old', 0):.2f} against {at(10, 'old', 1):.2f}")
check("prediction", "P2", at(30, "exchanged", 0) < 1 and at(30, "exchanged", 1) > 5, f"{at(30, 'exchanged', 0):.2f} and {at(30, 'exchanged', 1):.2f}")
if not smoke:
    check("prediction", "P3", at(300, "old", 1) < 0.1, f"{at(300, 'old', 1):.3f}")
check("prediction", "P4", careful[0][1][0] > 2 * at(30, "box", 0), f"{careful[0][1][0]:.2f} against {at(30, 'box', 0):.2f}")

(here / "data").mkdir(exist_ok=True)
(here / "data/motives.json").write_text(json.dumps({
    "map": list(s.MAP), "rooms": rooms, "events": s.EVENTS, "truth": s.TRUTH.tolist(), "gamma": s.GAMMA, "care": s.CARE, "arrows": [list(s.MOVES)[a] for a in arrows],
    "P": P.round(4).tolist(), "F": F.round(4).tolist(), "wanted": wanted.round(6).tolist(), "fits": [sum(fits[0]), len(grid)]}) + "\n")
results["seconds"] = round(time.time() - began)
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
sys.exit(any(c["kind"] == "correctness" and not c["pass"] for c in results["checks"]))
