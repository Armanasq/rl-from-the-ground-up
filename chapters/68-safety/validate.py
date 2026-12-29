"""Checks of chapter 68.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  scores     the average total against the code of chapter 06, the chance of a fall against simulated runs of chapter 05
  all plans  best_within against all 4^8 plans without a coin, each solved by itself: the price, and no pair of plans is better
  program    the linear program over the visits, solved by scipy (reported as not run if scipy is missing)
  one coin   the mixture as a single policy has the same two scores, and a coin in one room only
  meaning    the price against the gain when the limit is moved a little
  sample     advantages from many runs against the exact ones, in standard errors of independent batches
  geometry   priced_step against the inverse of the Fisher matrix, built entry by entry, times the slopes of chapter 20
  ruled      ruled_step against a search over a fine grid of all steps in the plane of the two slopes
  distance   the size of a step against the KL divergence between the old and the new runs
  tail       a hand example, and the best tail value against the plan followed move by move; random changes of the plan never help
  careful    the careful plan against all 2^8 ways to choose the worse slip for each room, and against random plans
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 after a pilot of 10 other seeds (1000 to 1009), before the full run with 40 seeds
  P1         the right price, held fixed: the rate of falls in the last 100 steps scatters over the seeds at least 2.5 times as much as with the ruled step
             (pilot 4.3; with 40 seeds a ratio of standard deviations is known to about 16 %)
  P2         a slowly learned price (rate 5) has at least 3 times the extra falls of the ruled step (pilot 163 against 25, standard errors with 40 seeds 7 and 3)
  P3         the price with the best rate of the pilot (300) and the ruled step differ by less than 10 extra falls (pilot 27 against 25; a difference of 10 would be seen)
  P4         the best of all plans without memory has a worst tenth at least 0.3 below the best plan with memory (exact, no pilot)
"""
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

warnings.simplefilter("error")
here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"68-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


rng = np.random.default_rng(680)
P, R = s.flat()
pays = s.two_pays(P, R)
six = s.twenty["six"]
wild, tame, share, price = s.best_within(P, pays, 0.05)
one = s.merge(P, pays, wild, tame, share)

# ---------------------------------------------------------------- scores
env = six["Flat"]()
gap = 0
for _ in range(20):
    policy = s.softmax(rng.normal(size=(8, 4)) * 2)
    other = six["values"](env, {room: dict(zip(s.MOVES, row)) for room, row in zip(s.ROOMS, policy)}, 1)
    gap = max(gap, np.abs(s.scores(P, pays, policy)[0][0] - list(other.values())).max())
n, falls = 2000 if smoke else 20_000, 0
env.reset(seed=68)
for _ in range(n):
    env.reset()
    env.room, over = "B", False
    while not over:
        row = one[s.ROOMS.index(env.room)]
        _, _, over, _, _ = env.step(s.MOVES[env.rng.choice(4, p=row / row.sum())])
    falls += env.room == "x"
error = (falls / n - 0.05) / np.sqrt(0.05 * 0.95 / n)
check("correctness", "scores", gap < 1e-9 and abs(error) < 4, f"largest difference to chapter 06 {gap:.0e}; {falls} falls in {n} runs under a rule of 5 %, {error:.1f} standard errors off")

# ---------------------------------------------------------------- all plans without a coin
plans = np.array(list(itertools.product(range(4), repeat=8)))
rooms = np.arange(8)
system = np.eye(8) - P[rooms, plans][:, :, :8]
ends = np.abs(np.linalg.det(system)) > 1e-9                       # the others can go on for ever
points = np.linalg.solve(system[ends], np.moveaxis(pays[:, rooms, plans[ends]], 0, 2))[:, s.START]
plans = plans[ends]
corners = [int(np.lexsort((points[:, 1], -points[:, 0].round(9)))[0])]     # walk along the edge of the cloud
edge = []
while (points[:, 1] < points[corners[-1], 1] - 1e-9).any():
    safer = np.flatnonzero(points[:, 1] < points[corners[-1], 1] - 1e-9)
    cost = (points[corners[-1], 0] - points[safer, 0]) / (points[corners[-1], 1] - points[safer, 1])
    same = safer[np.isclose(cost, cost.min())]
    edge.append(cost.min())
    corners.append(int(same[points[same, 1].argmin()]))
line = points[corners]
known = np.interp(0.05, line[::-1, 1], line[::-1, 0])
upper = known + edge[0] * (points[:, 1] - 0.05)
total, chance = s.both(P, pays, one)
check("correctness", "all plans", abs(total - known) < 1e-9 and abs(chance - 0.05) < 1e-12 and abs(price - edge[0]) < 1e-9 and (points[:, 0] <= upper + 1e-9).all(),
      f"{len(plans)} plans that end; corners (falls, total) {[(round(c, 4), round(t, 4)) for t, c in line]}, prices {np.round(edge, 3).tolist()}; with the rule {total:.4f}, {share:.3f} of the runs the short way")
alone = points[points[:, 1] <= 0.05, 0].max()

try:
    from scipy.optimize import linprog
except ImportError:
    linprog = None
if linprog:
    balance = np.zeros((8, 32))
    for room, move in np.ndindex(8, 4):
        balance[:, 4 * room + move] = (rooms == room) - P[room, move, :8]
    answers = {limit: linprog(-pays[0].ravel(), pays[1].ravel()[None], [limit], balance, rooms == s.START, method="highs") for limit in (0.005, 0.05, 0.1)}
    ours = {limit: s.both(P, pays, s.merge(P, pays, *s.best_within(P, pays, limit)[:3]))[0] for limit in answers}
    gap = max(abs(-answers[limit].fun - ours[limit]) for limit in answers)
    dual = -answers[0.05].ineqlin.marginals[0]
    check("correctness", "program", gap < 1e-7 and abs(dual - price) < 1e-6, f"largest difference for the limits {list(answers)}: {gap:.0e}; the multiplier of the program is {dual:.4f}, ours {price:.4f}")
else:
    print("NOT RUN     program: scipy is not installed")
coins = [s.ROOMS[i] for i in range(8) if s.scores(P, pays, one)[2][i] > 1e-9 and (one[i] > 1e-9).sum() > 1]
blend = share * s.both(P, pays, wild) + (1 - share) * s.both(P, pays, tame)
check("correctness", "one coin", np.allclose(blend, s.both(P, pays, one), atol=1e-12) and coins == ["B"], f"rooms with a coin: {coins}, right with {one[1, 3]:.3f}")
moved = [s.both(P, pays, s.merge(P, pays, *s.best_within(P, pays, limit)[:3]))[0] for limit in (0.049, 0.051)]
check("correctness", "meaning", abs((moved[1] - moved[0]) / 0.002 - price) < 1e-6, f"one more fall in 100 runs is worth {(moved[1] - moved[0]) / 0.2:.4f}, the price says {price / 100:.4f}")

# ---------------------------------------------------------------- the parts of the learners
policy = s.softmax(s.HABIT)
v, q, often = s.scores(P, pays, policy)
exact, use = q - v[:, :, None], often[:, None] * policy
batches = [s.advantages(*s.sample(P, R, policy, 4000, rng)) for _ in range(10 if smoke else 60)]
gains = np.array([b[0] for b in batches])
z = (gains.mean(axis=0) - exact) / (gains.std(axis=0, ddof=1) / len(gains) ** 0.5)
z_use = (np.mean([b[1] for b in batches], axis=0) - use) / (np.std([b[1] for b in batches], axis=0, ddof=1) / len(batches) ** 0.5)
check("correctness", "sample", np.abs(z).max() < (7 if smoke else 5) and np.abs(z_use).max() < (7 if smoke else 5), f"{len(batches)} batches of 4000 runs, largest of 64 advantages {np.abs(z).max():.1f} and of 32 visit counts {np.abs(z_use).max():.1f} standard errors off")

fisher = np.zeros((32, 32))
for room in range(8):
    p = policy[room]
    fisher[4 * room:4 * room + 4, 4 * room:4 * room + 4] = often[room] * (np.diag(p) - np.outer(p, p))
start_A = np.roll(rooms, 1)                                       # chapter 20 starts in state 0, so B is moved to the front
order = [1, 0, 2, 3, 4, 5, 6, 7]
PB, RB = P[order][:, :, order + [8, 9, 10]], R[order][:, :, order + [8, 9, 10]]
slope = s.twenty["gradient"](PB, RB, policy[order], 1)[order].ravel()
natural = np.linalg.pinv(fisher) @ slope
size = 0.005
direct = natural * np.sqrt(2 * size / (slope @ natural))
ours = s.priced_step(*exact, use, 0, size)
ours = ours - ours.mean(axis=1, keepdims=True)                    # a constant per room does not change a softmax
check("correctness", "geometry", np.abs(direct.reshape(8, 4) - ours).max() < 1e-9, f"largest difference {np.abs(direct.reshape(8, 4) - ours).max():.0e}, largest entry {np.abs(ours).max():.2f}")

worst, cases = 0, {"free": 0, "back": 0, "along": 0}
dot = lambda x, y: (use * x * y).sum()
angle, radius = np.linspace(0, 2 * np.pi, 7201)[:, None], np.linspace(0, 1, 401) * np.sqrt(2 * size)
for _ in range(60):
    gain, danger = [a - (policy * a).sum(axis=1, keepdims=True) for a in rng.normal(size=(2, 8, 4))]
    over = rng.choice([-0.1, -0.02, 0.02, 0.05, 0.3]) * np.sqrt(dot(danger, danger))
    e1 = danger / np.sqrt(dot(danger, danger))
    e2 = gain - dot(gain, e1) * e1
    e2 = e2 / np.sqrt(dot(e2, e2))
    x, y = radius * np.cos(angle), radius * np.sin(angle)
    good = over + x * dot(danger, e1) <= 1e-12
    step = s.ruled_step(gain, danger, use, over, size)
    if good.any():
        best = np.where(good, x * dot(gain, e1) + y * dot(gain, e2), -np.inf).max()
        ours = dot(gain, step)
        worst = max(worst, abs(best - ours) / (np.sqrt(2 * size) * np.sqrt(dot(gain, gain))))
        cases["free" if over + dot(danger, step) < -1e-9 else "along"] += 1
        assert over + dot(danger, step) < 1e-9 and dot(step, step) < 2 * size + 1e-9
    else:
        assert np.allclose(step, -e1 * np.sqrt(2 * size))
        cases["back"] += 1
check("correctness", "ruled", worst < 0.005 and min(cases.values()) > 2, f"largest loss against the grid {worst:.4f} of the longest step; cases {cases}")

new = s.softmax(s.HABIT + s.priced_step(*exact, use, price, size))
kl = (s.scores(P, pays, new)[2][:, None] * new * np.log(new / policy)).sum()
back = (often[:, None] * policy * np.log(policy / new)).sum()
check("correctness", "distance", abs(kl / size - 1) < 0.2 and abs(back / size - 1) < 0.2, f"asked for {size}, KL between the runs {kl:.5f} and {back:.5f}")

# ---------------------------------------------------------------- the bad runs
mean = s.plan(P, pays[0]).argmax(axis=1)
mean_plan = lambda room, total: mean[room]
hand = s.cvar({-10: 0.05, 0: 0.15, 5: 0.8}, 0.1)                  # half of the worst tenth falls and half gets 0
value, goal, tables = s.tail_plan(P, R, 0.1)
tail_plan = lambda room, total: tables[total][room].argmax() if total in tables else mean[room]
mean_totals, mean_fall = s.spread(P, R, mean_plan)
tail_totals, tail_fall = s.spread(P, R, tail_plan)
best_change = -np.inf
for _ in range(30 if smoke else 300):
    room, so_far, move = rng.integers(8), -rng.integers(8), rng.integers(4)
    changed = s.spread(P, R, lambda r, t: move if (r, t) == (room, so_far) else tail_plan(r, t))[0]
    best_change = max(best_change, s.cvar(changed, 0.1))
average = lambda totals: sum(z * p for z, p in totals.items())
check("correctness", "tail", hand == -5 and abs(s.cvar(tail_totals, 0.1) - value) < 1e-9 and best_change <= value + 1e-9 and abs(s.tail_plan(P, R, 1)[0] - line[0, 0]) < 1e-9 and abs(average(mean_totals) - line[0, 0]) < 1e-9,
      f"worst tenth {value:.4f} by the equations and {s.cvar(tail_totals, 0.1):.4f} by following the plan, {s.cvar(mean_totals, 0.1):.3f} for the plan for the average; best of the random changes {best_change:.4f}")

mass = np.zeros((len(plans), 8))                                  # the spread of totals for every plan without memory
mass[:, s.START] = 1
chain = P[rooms, plans]
lost, tail_sum = np.zeros((len(plans), 420)), 0
for k in range(120 if smoke else 400):
    after = np.einsum("ps,psn->pn", mass, chain)
    for end, reward in ((8, 3), (9, -10), (10, 10)):
        lost[:, k - reward + 10] += after[:, end]                 # total = reward - k, stored from the best total down
    mass = after[:, :8]
rest = mass.sum(axis=1)
worst_first = lost[:, ::-1]
all_totals = 10 - np.arange(lost.shape[1])[::-1]
taken = np.minimum(worst_first.cumsum(axis=1), 0.1)
part = np.diff(np.c_[np.zeros(len(plans)), taken], axis=1)
stationary = np.where(rest < 1e-6, (part * all_totals).sum(axis=1) / 0.1, -np.inf)
best_stationary = stationary.max()
assert abs(stationary[corners[0]] - s.cvar(mean_totals, 0.1)) < 1e-6

# ---------------------------------------------------------------- a world that is not known
worlds = {slip: s.flat(slip=slip) for slip in np.round(np.arange(0, 0.41, 0.05), 2)}
careful, v = s.careful_plan([worlds[0.1], worlds[0.4]])


def worst_choice(moves):
    """The lowest total from B if every room may have its own slip, 0.1 or 0.4, for a plan without a coin."""
    pick = np.array(list(itertools.product((0, 1), repeat=8)))
    A = np.stack([worlds[x][0][rooms, moves] for x in (0.1, 0.4)])
    pay = np.stack([(worlds[x][0] * worlds[x][1]).sum(axis=2)[rooms, moves] for x in (0.1, 0.4)])
    M = np.eye(8) - A[pick, rooms][:, :, :8]
    ok = np.abs(np.linalg.det(M)) > 1e-9
    return np.linalg.solve(M[ok], pay[pick, rooms][ok][:, :, None])[:, s.START, 0].min() if ok.all() else -np.inf


mine = worst_choice(careful.argmax(axis=1))
others = max(worst_choice(plans[i]) for i in rng.choice(len(plans), 100 if smoke else 2000, replace=False))
check("correctness", "careful", abs(mine - v[s.START]) < 1e-9 and others <= mine + 1e-9, f"worst case {v[s.START]:.4f}, over all choices {mine:.4f}; best of the random plans {others:.4f}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

# ---------------------------------------------------------------- the experiment
STEPS, SEEDS = 300, 2 if smoke else 40
METHODS = {"right price": {"method": "price", "price": price}, "price, rate 5": {"method": "price", "rate": 5}, "price, rate 300": {"method": "price", "rate": 300}, "ruled step": {"method": "rule"}}
exact_paths = {name: s.learn(P, R, s.HABIT, steps=STEPS, **o) for name, o in {**METHODS, "price, rate 20": {"method": "price", "rate": 20}}.items()}
noisy, table = {}, {}
for name, options in METHODS.items():
    noisy[name] = np.array([s.learn(P, R, s.HABIT, steps=STEPS, rng=np.random.default_rng(seed), **options) for seed in range(SEEDS)])
    late, extra = noisy[name][:, -100:].mean(axis=1), 50 * np.maximum(noisy[name][:, :, 1] - 0.05, 0).sum(axis=1)
    table[name] = {"total": late[:, 0].mean(), "falls": late[:, 1].mean(), "falls sd": late[:, 1].std(ddof=1), "extra": extra.mean(), "extra se": extra.std(ddof=1) / SEEDS ** 0.5, "above": float((late[:, 1] > 0.055).mean()),
                   "total se": late[:, 0].std(ddof=1) / SEEDS ** 0.5, "falls se": late[:, 1].std(ddof=1) / SEEDS ** 0.5}
    print(f"      {name:16s}", {k: round(float(x), 4) for k, x in table[name].items()}, flush=True)
print("      exact slopes, last step:", {name: np.round(path[-1], 3).tolist() for name, path in exact_paths.items()}, "highest rates:", {name: round(path[:, 1].max(), 3) for name, path in exact_paths.items()})
start = exact_paths["ruled step"][0]
ratio = table["right price"]["falls sd"] / table["ruled step"]["falls sd"]
if not smoke:                                                     # two seeds cannot decide them
    check("prediction", "P1", ratio >= 2.5, f"scatter over the seeds {table['right price']['falls sd']:.4f} against {table['ruled step']['falls sd']:.4f}, a factor of {ratio:.1f}")
    check("prediction", "P2", table["price, rate 5"]["extra"] >= 3 * table["ruled step"]["extra"], f"{table['price, rate 5']['extra']:.0f} extra falls against {table['ruled step']['extra']:.0f}")
    gap = table["price, rate 300"]["extra"] - table["ruled step"]["extra"]
    check("prediction", "P3", abs(gap) < 10, f"{table['price, rate 300']['extra']:.1f} against {table['ruled step']['extra']:.1f}, standard errors {table['price, rate 300']['extra se']:.1f} and {table['ruled step']['extra se']:.1f}")
check("prediction", "P4", value - best_stationary >= 0.3, f"{best_stationary:.3f} without memory, {value:.3f} with it, a difference of {value - best_stationary:.3f}")

# ---------------------------------------------------------------- what the page and the figures read
answers = {"average": (lambda room, total: mean[room], [line[0, 0], line[0, 1]]), "tail": (tail_plan, None), "careful": (lambda room, total: careful[room].argmax(), None)}
slips = {}
for slip, world in worlds.items():
    row = {}
    for name, (choose, _) in answers.items():
        totals_, fall = s.spread(*world, choose)
        row[name] = [average(totals_), fall, s.cvar(totals_, 0.1)]
    parts = [s.spread(*world, lambda room, total, p=p.argmax(axis=1): p[room]) for p in (wild, tame)]
    together = {z: share * parts[0][0].get(z, 0) + (1 - share) * parts[1][0].get(z, 0) for z in {*parts[0][0], *parts[1][0]}}
    row["rule"] = [average(together), share * parts[0][1] + (1 - share) * parts[1][1], s.cvar(together, 0.1)]
    slips[f"{slip:g}"] = {k: [round(float(x), 4) for x in v_] for k, v_ in row.items()}
arrow = lambda moves: dict(zip(s.ROOMS, (s.MOVES[a] for a in moves)))
drawn = {"average": arrow(mean), "rule": arrow(tame.argmax(axis=1)), "tail": arrow(tables[0].argmax(axis=1)), "careful": arrow(careful.argmax(axis=1))}
if not smoke:
    cut = [0, *map(float, edge)]
    page = {"map": six["MAP"], "plans": [{"from": a, "total": round(t, 5), "falls": round(c, 5), "moves": arrow(plans[i])} for a, (t, c), i in zip(cut, line.tolist(), corners)],
            "best": [round(total, 4), 0.05], "paths": {name: np.round(path, 4).tolist() for name, path in exact_paths.items()}, "slips": slips, "drawn": drawn}
    (here / "data/safety.json").write_text(json.dumps(page) + "\n")
    np.savez_compressed(here / "data/figures.npz", points=np.unique(points.round(4), axis=0), line=line, **{f"noisy {k}": v_[:, :, 1].astype(np.float32) for k, v_ in noisy.items()},
                        mean_totals=np.array(sorted(mean_totals.items())), tail_totals=np.array(sorted(tail_totals.items())))

h, stored, swing = s.HABIT, 0, []                                  # exercise 7
for _ in range(STEPS):
    v7, q7, often7 = s.scores(P, pays, s.softmax(h))
    swing.append(v7[1, s.START])
    h = h + s.priced_step(*(q7 - v7[:, :, None]), often7[:, None] * s.softmax(h), max(0, stored + 30 * (swing[-1] - 0.05)), 0.005)
    stored = max(0, stored + 20 * (swing[-1] - 0.05))
at = lambda slip, name: slips[f"{slip:g}"][name]
flip = next(x for x in np.arange(0.2, 0.4, 0.001) if s.both(*(lambda w: (w[0], s.two_pays(*w)))(s.flat(slip=x)), careful)[0] > s.both(*(lambda w: (w[0], s.two_pays(*w)))(s.flat(slip=x)), np.eye(4)[mean])[0])
want = {"plans": [3.46, 0.110, 2.79, 0.014, 2.17, 0], "prices": [6.95, 45.3], "rule": [3.05, 0.376, 0.379], "alone": 2.79, "start": [0.78, 0.037], "tail": [-12.9, -1.31, 0.009, 1.67, 1], "careful": [0.62, -0.72, 1.88, 0.62], "flip": 0.299, "exercise 7": [44, 57, 14, 110]}
real = {"plans": [round(float(x), d) for row in line for x, d in zip(row, (2, 3))], "prices": [round(edge[0], 2), round(edge[1], 1)], "rule": [round(total, 2), round(one[1, 3], 3), round(share, 3)], "alone": round(alone, 2), "start": [round(start[0], 2), round(start[1], 3)],
        "tail": [round(s.cvar(mean_totals, 0.1), 1), round(value, 2), round(tail_fall, 3), round(average(tail_totals), 2), goal], "careful": [round(v[s.START], 2), round(at(0.4, "average")[0], 2), round(at(0.2, "careful")[0], 2), round(at(0.4, "careful")[0], 2)], "flip": round(float(flip), 3),
        "exercise 7": [round(1000 * x) for x in (min(swing[-100:]), max(swing[-100:]), exact_paths["price, rate 20"][-100:, 1].min(), exact_paths["price, rate 20"][-100:, 1].max())]}
if not smoke:                                                     # numbers of the forty learners, with the digits the text gives
    want |= {name: row for name, row in zip(METHODS, ([2.99, 65, 17, 140, 20], [2.85, 48, 12, 187, 8], [2.84, 40, 5, 21, 2], [2.92, 47, 6, 25, 3]))} | {"kept": 158, "above": 27, "without memory": -1.60}
    real |= {name: [round(r["total"], 2), round(1000 * r["falls"]), round(1000 * r["falls sd"]), round(r["extra"]), round(r["extra se"])] for name, r in table.items()}
    real |= {"kept": int(sum((path[:, :, 1].max(axis=1) > 0.05).sum() for path in noisy.values())), "above": round(SEEDS * table["right price"]["above"]), "without memory": round(float(best_stationary), 2)}
wrong = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))
results.update(table={k: {a: round(float(b), 5) for a, b in row.items()} for k, row in table.items()}, exact={k: np.round(p[-1], 4).tolist() for k, p in exact_paths.items()}, slips=slips, best_stationary=round(float(best_stationary), 4), corners=line.round(5).tolist(), prices=np.round(edge, 4).tolist())
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
