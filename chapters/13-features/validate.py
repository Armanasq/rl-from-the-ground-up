"""Checks of chapter 13.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  exact      the value curve of the corridor, from 2000 linear equations, against the average result of simulated runs
  table      with one feature per room, TD with weights is TD with a table (code of chapter 09)
  half       the TD step against numerical derivatives: equal if the target is held fixed, different if it moves
  wrong goal the smallest mean squared TD error belongs to wrong values, 5 rooms, solved in two ways
  settle     fixed_point against the solution of the exact equations, and learning with small steps against the unfinished values that the exact A predicts
  bound      1000 random chains: squared error of TD at most 1 / (1 - gamma) times the best (Sutton and Barto, p. 207)
  car        463 recorded transitions of Gymnasium's MountainCar-v0; its track ends at 0.6 and the book's at 0.5, so the 3 last positions are cut there
  two rooms  when the weight grows, against the product of the factors worked out by hand
  triad      Baird's example gives the weights of Sutton and Barto's figure 11.2 (p. 262, read by eye); without any one of the three parts nothing grows; the eigenvalues say the same
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-28 before they were computed
  P1         after 100 runs, 8 shifted grids of width 0.2 have an error at least 20 % below that of 10 boxes, each at its best step size
  P2         with 5 boxes, the error at which TD settles is at most 5 % above the best that 5 boxes allow
  P3         the car needs fewer than 130 moves on average in episodes 401 to 500, step size 0.5 / 8, no exploration
"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
REPEATS, CARS, EPISODES = (8, 1, 500) if smoke else (100, 8, 500)
results = {"repeats": REPEATS, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"13-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


typical = lambda e: float(np.sqrt(np.mean(np.square(e))))

# ---------------------------------------------------------------- the exact curve
M = 2000
mid = (np.arange(M) + 0.5) / M
P = np.clip(np.minimum(mid[:, None] + 0.2, (np.arange(M) + 1) / M) - np.maximum(mid[:, None] - 0.2, np.arange(M) / M), 0, None) / 0.4
pay = np.clip(mid + 0.2 - 1, 0, None) / 0.4 - np.clip(0.2 - mid, 0, None) / 0.4
curve = np.linalg.solve(np.eye(M) - P, pay)
rng = np.random.default_rng(130)
worst = 0
for x0 in (0.05, 0.3, 0.5, 0.8):
    x = np.full(20_000 if smoke else 200_000, x0)
    inside = np.ones(len(x), bool)
    while inside.any():
        x[inside] += rng.uniform(-0.2, 0.2, inside.sum())
        inside = (x > 0) & (x < 1)
    got = np.where(x >= 1, 1, -1)
    worst = max(worst, abs(got.mean() - np.interp(x0, mid, curve)) / (got.std() / len(x) ** 0.5))
check("correctness", "exact", worst < 4 and abs(curve[M // 2 - 1:M // 2 + 1].mean()) < 1e-9, f"largest difference {worst:.1f} standard errors; values at 0.05, 0.25, 0.75, 0.95: {np.round(np.interp([.05, .25, .75, .95], mid, curve), 2)}")

# ---------------------------------------------------------------- a table is a special case
nine, gap = runpy.run_path(str(here / "../09-errors/scratch.py")), 0
for _ in range(50):
    n = int(rng.integers(1, 20))
    names, rewards = rng.integers(5, size=n + 1), rng.normal(size=n)
    run = [(int(names[t]), float(rewards[t]), int(names[t + 1]), t == n - 1) for t in range(n)]
    start = rng.normal(size=5)
    v, w = dict(enumerate(start)), start.copy()
    nine["td"](v, run, 0.3, 0.9)
    for a, reward, new, over in run:
        s.td_step(w, np.eye(5)[a], reward, None if over else np.eye(5)[new], 0.3, 0.9)
    gap = max(gap, np.abs(w - list(v.values())).max())
check("correctness", "table", gap < 1e-12, f"largest difference {gap:.0e}")

# ---------------------------------------------------------------- half a gradient
fixed, moving = [], []
for _ in range(200):
    w, x, new, reward = rng.normal(size=4), rng.normal(size=4), rng.normal(size=4), rng.normal()
    step = w.copy()
    s.td_step(step, x, reward, new, 1.0, 0.9)
    step -= w
    slope = lambda loss: np.array([(loss(w + h) - loss(w - h)) / 2e-5 for h in 1e-5 * np.eye(4)])
    aim = reward + 0.9 * new @ w
    fixed.append(np.abs(step + slope(lambda u: 0.5 * (aim - u @ x) ** 2)).max())
    moving.append(np.abs(step + slope(lambda u: 0.5 * (reward + 0.9 * new @ u - u @ x) ** 2)).max())
check("correctness", "half", max(fixed) < 1e-6 and np.median(moving) > 0.1, f"target held fixed: largest difference {max(fixed):.0e}; target moves: median difference {np.median(moving):.2f}")

# the corridor of chapter 09: rooms 1 to 5, a coin, the right exit pays 1
rows, aims, weight = [], [], []
Q5 = np.diag(np.full(4, .5), 1) + np.diag(np.full(4, .5), -1)
visits = np.linalg.solve(np.eye(5) - Q5.T, np.eye(5)[2])
for i in range(5):
    for j in (i - 1, i + 1):                                      # error r + v(j) - v(i)
        row = np.eye(5)[i] - (np.eye(5)[j] if 0 <= j < 5 else 0)
        rows.append(row), aims.append(float(j == 5)), weight.append(visits[i] / 2)
rows, aims, weight = np.array(rows), np.array(aims), np.array(weight)
wrong = np.linalg.lstsq(rows * weight[:, None] ** .5, aims * weight ** .5, rcond=None)[0]
w = np.zeros(5)
for _ in range(20_000):
    w += 0.05 * (weight * (aims - rows @ w)) @ rows
right = np.arange(1, 6) / 6
check("correctness", "wrong goal", np.abs(w - wrong).max() < 1e-6 and np.abs(wrong - right).max() > 0.02, f"smallest TD errors at {np.round(wrong, 3)}, right values {np.round(right, 3)}")

# ---------------------------------------------------------------- where TD settles
d = np.linalg.solve(np.eye(M) - P.T, np.bincount([M // 2 - 1, M // 2], [.5, .5], M))
length = float(d.sum())                                            # steps per run
d /= length
settle, eig = {}, {}
kinds = {"5 boxes": s.boxes(5), "10 boxes": s.boxes(10), "50 boxes": s.boxes(50), "line": s.line, "8 grids": s.tiles(8, 0.2)}
for name, features in kinds.items():
    X = np.array([features(x) for x in mid])
    A = X.T @ (d[:, None] * (X - P @ X))
    td = X @ np.linalg.lstsq(A, X.T @ (d * pay), rcond=None)[0]
    best = X @ np.linalg.lstsq(X * d[:, None] ** .5, curve * d ** .5, rcond=None)[0]
    settle[name] = {"A": A, "b": X.T @ (d * pay), "td": td, "best": best, "errors": [float(np.sqrt(d @ (v - curve) ** 2)) for v in (td, best)], "even": typical(td - curve)}
    eig[name] = float(np.linalg.eigvals(A).real.min())
at5, z = (.1, .3, .5, .7, .9), {}
batches = [[s.drive(rng) for _ in range(100 if smoke else 400)] for _ in range(20)]
for name in ("5 boxes", "line"):
    f = kinds[name]
    F, end = np.array([f(x) for x in at5]), np.linalg.solve(settle[name]["A"], settle[name]["b"])
    after = end - np.linalg.matrix_power(np.eye(len(end)) - 0.01 * settle[name]["A"], round(len(batches[0]) * length)) @ end
    for how, answer, weights in (("solved", F @ end, [s.fixed_point(f, b) for b in batches]), ("learned", F @ after, [s.learn(f, b, 0.01) for b in batches])):
        got = np.array(weights) @ F.T
        z[f"{name} {how}"] = [float(np.abs(got.mean(0) - answer).max()), float((np.abs(got.mean(0) - answer) / (got.std(0, ddof=1) / 20 ** .5)).max())]
check("correctness", "settle", all(v[1] < 4 for v in z.values()) and min(eig.values()) > -1e-9, "; ".join(f"{k} {v[0]:.3f} off, {v[1]:.1f} standard errors" for k, v in z.items()))
print("      errors at TD's solution and the best possible:", {k: np.round(v["errors"], 4).tolist() for k, v in settle.items()})

ratios = []
for _ in range(1000):
    n, g = int(rng.integers(3, 12)), rng.choice([0.5, 0.9, 0.99])
    T = rng.dirichlet(np.full(n, 0.3), size=n) * 0.98 + 0.02 / n
    X = rng.normal(size=(n, int(rng.integers(1, n))))
    r_ = rng.normal(size=n)
    values, vec = np.linalg.eig(T.T)
    mu = np.abs(vec[:, np.argmax(values.real)].real)
    mu /= mu.sum()
    truth = np.linalg.solve(np.eye(n) - g * T, r_)
    td = X @ np.linalg.solve(X.T @ (mu[:, None] * (X - g * T @ X)), X.T @ (mu * r_))
    best = X @ np.linalg.lstsq(X * mu[:, None] ** .5, truth * mu ** .5, rcond=None)[0]
    ratios.append((mu @ (td - truth) ** 2 / (mu @ (best - truth) ** 2), 1 / (1 - g)))
ratios = np.array(ratios)
half_way = {g: [float(np.median(ratios[np.isclose(ratios[:, 1], 1 / (1 - g)), 0])), float(ratios[np.isclose(ratios[:, 1], 1 / (1 - g)), 0].max())] for g in (0.5, 0.9, 0.99)}
check("correctness", "bound", (ratios[:, 0] <= ratios[:, 1] * (1 + 1e-6)).all() and ratios[:, 0].min() > 1 - 1e-6, f"median and largest ratio {({g: np.round(x, 2).tolist() for g, x in half_way.items()})}")

# ---------------------------------------------------------------- features compared after 100 runs
at = np.linspace(0.0025, 0.9975, 200)
true_at = np.interp(at, mid, curve)
alphas = np.array([0.01, 0.02, 0.03, 0.04, *np.round(np.arange(1, 21) * 0.05, 2)])
shown = {"5 boxes": s.boxes(5), "10 boxes": s.boxes(10), "50 boxes": s.boxes(50), "8 grids": s.tiles(8, 0.2), "line": s.line}
errors = {name: np.zeros((REPEATS, 2, len(alphas))) for name in shown}
for k in range(REPEATS):
    r = np.random.default_rng(1000 + k)
    many = [s.drive(r) for _ in range(100)]
    for name, features in shown.items():
        F = np.array([features(x) for x in at])
        W, size = np.zeros((F.shape[1], len(alphas))), alphas / np.square(F).sum(1).max()     # the step is alpha of the way, for all features
        for number, run in enumerate(many, 1):
            for x, reward, new, over in run:
                now = features(x)
                W += np.outer(now, size * (reward + (0 if over else features(new) @ W) - now @ W))
            if number in (10, 100):
                errors[name][k, number // 100] = np.sqrt(np.mean((F @ W - true_at[:, None]) ** 2, axis=0))
table = {}
for name, e in errors.items():
    m = e.mean(0)
    table[name] = [round(settle[name]["even"], 4)] + [[round(float(m[i].min()), 4), float(alphas[m[i].argmin()])] for i in (0, 1)]
print("      error where TD settles, after 10 and 100 runs with the best step size; untrained", round(typical(true_at), 3), table)

# lessons: how many random places with the right value until the worst error is below 0.15
lessons = {}
for grids in (1, 8):
    for tilesize in (0.5, 0.25, 0.2, 0.125, 0.1, 0.05, 0.02):
        features = s.boxes(round(1 / tilesize)) if grids == 1 else s.tiles(8, tilesize)
        F = np.array([features(x) for x in at])
        need = []
        for k in range(5 if smoke else 60):
            r, w = np.random.default_rng(k), np.zeros(F.shape[1])
            for n in range(1, 1001):
                i = int(r.integers(200))
                w += 0.5 / grids * (true_at[i] - F[i] @ w) * F[i]
                if np.abs(F @ w - true_at).max() < 0.15:
                    break
            else:
                n = 9999
            need.append(n)
        lessons[f"{grids} {tilesize}"] = float(np.median(need))
print("      lessons until the worst error is below 0.15:", lessons)

# ---------------------------------------------------------------- the car
outside = json.loads((here / "data/gymnasium.json").read_text())
gap, ends = 0, True
for x, v, a, x2, v2, over in outside["steps"]:
    car = s.Car()
    car.x, car.v = x, v
    (gx, gv), _, done = car.step(a - 1)
    gap, ends = max(gap, abs(gx - min(x2, 0.5)), abs(gv - v2)), ends and done == over
check("correctness", "car", gap < 1e-6 and ends and len(outside["steps"]) == 463, f"{len(outside['steps'])} transitions of {outside['source']}, largest difference {gap:.0e}")
moves = np.array([s.sarsa_with_tiles(EPISODES, 0.5, np.random.default_rng(c))[1] for c in range(CARS)])
late, first = moves[:, 400:].mean(), moves[:, 0]
# a planner that knows the physics: value iteration on a grid, then its greedy moves in the real car
gx, gv = np.linspace(-1.2, 0.5, 241), np.linspace(-0.07, 0.07, 241)
GX, GV = np.meshgrid(gx, gv, indexing="ij")


def look(V, x, v):
    a, b = np.clip((x + 1.2) / 1.7 * 240, 0, 239.999), np.clip((v + 0.07) / 0.14 * 240, 0, 239.999)
    i, j = a.astype(int), b.astype(int)
    a, b = a - i, b - j
    return np.where(x >= 0.5, 0, (1 - a) * (1 - b) * V[i, j] + a * (1 - b) * V[i + 1, j] + (1 - a) * b * V[i, j + 1] + a * b * V[i + 1, j + 1])


def physics(x, v, push):
    v = np.clip(v + 0.001 * push - 0.0025 * np.cos(3 * x), -0.07, 0.07)
    x = np.clip(x + v, -1.2, 0.5)
    return x, np.where((x == -1.2) & (v < 0), 0, v)


V, ahead = np.zeros((241, 241)), [physics(GX, GV, u) for u in (-1, 0, 1)]
for _ in range(400):
    V = np.where(GX >= 0.5, 0, 1 + np.min([look(V, *z) for z in ahead], axis=0))
x, v = np.linspace(-0.6, -0.4, 201), np.zeros(201)
count, inside = np.zeros(201), np.ones(201, bool)
while inside.any() and count.max() < 1000:
    push = np.argmin([look(V, *physics(x, v, u)) for u in (-1, 0, 1)], axis=0) - 1
    nx, nv = physics(x, v, push)
    x, v = np.where(inside, nx, x), np.where(inside, nv, v)
    count += inside
    inside &= x < 0.5
planner = float(count.mean())
print(f"      car: first episode {first.tolist()}, episodes 401 to 500 {late:.1f}, planner {planner:.1f}")

# ---------------------------------------------------------------- growth
ok, border = True, {}
for alpha in (0.01, 0.1):
    for k in range(0, 21):
        factor = (1 + alpha * (2 * 0.9 - 1)) ** k * (1 - 4 * alpha)
        path = s.push_apart(1.0, alpha, 0.9, k, 30)
        ok &= np.isclose(path[-1], factor ** 30, rtol=1e-9) and (path[-1] > 1) == (factor > 1)
        if factor > 1:
            border.setdefault(alpha, k)
check("correctness", "two rooms", ok and border == {0.01: 6, 0.1: 7}, f"the weight grows from k = {border}")

X = np.zeros((7, 8))
X[range(6), range(6)], X[:6, 7], X[6, 6], X[6, 7] = 2, 1, 1, 2     # Sutton and Barto, figure 11.1
solid, even, seventh = np.zeros((7, 7)), np.eye(7) / 7, np.diag(np.eye(7)[6])
solid[:, 6] = 1
start = np.array([1., 1, 1, 1, 1, 1, 10, 1])
systems = {"all three": (X, even, 0.99), "on-policy": (X, seventh, 0.99), "table": (np.eye(7), even, 0.99), "no bootstrapping": (X, even, 0.0)}
growth, lowest, book = {}, {}, {}
for name, (Z, D, g) in systems.items():
    A = Z.T @ D @ (Z - g * solid @ Z)
    w = start.copy() if Z is X else X @ start                     # the table starts with the same values
    path = [np.abs(Z @ w).max()]
    for _ in range(1000):
        w = w - 0.01 * A @ w                                      # one sweep over the seven rooms, equation (11.9)
        path.append(np.abs(Z @ w).max())
    growth[name], book[name] = path, w
    lowest[name] = float(np.linalg.eigvals(A).real.min())
r, w, sampled, room = np.random.default_rng(1), start.copy(), [], 0
for t in range(1000):                                             # steps of a robot that takes the solid action in 1 of 7 cases
    to = 6 if r.random() < 1 / 7 else int(r.integers(6))
    if to == 6:
        w += 0.01 * 7 * (0.99 * X[6] @ w - X[room] @ w) * X[room]
    room = to
    sampled.append(np.abs(X @ w).max())
calm = [k for k in systems if k != "all three"]
check("correctness", "triad", np.abs(book["all three"][[0, 6, 7]] - [113, 7, 335]).max() < 8 and growth["all three"][-1] > 40 * growth["all three"][0] and all(max(growth[k]) <= growth[k][0] * 1.0001 for k in calm) and lowest["all three"] < -1e-3 and all(lowest[k] > -1e-9 for k in calm) and sampled[-1] > 10 * growth["all three"][0],
      f"weights 1, 7 and 8 after 1000 sweeps {np.round(book['all three'][[0, 6, 7]], 1)}; largest value {({k: float(f'{x[-1]:.3g}') for k, x in growth.items()})}, sampled {sampled[-1]:.3g}; smallest real part {({k: round(x, 4) for k, x in lowest.items()})}")
check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

if not smoke:
    (here / "data/corridor.json").write_text(json.dumps({"curve": [round(float(x), 4) for x in np.interp(np.linspace(0, 1, 101), mid, curve)], "lessons": lessons}) + "\n")
    np.savez_compressed(here / "data/figures.npz", x=mid[::4], curve=curve[::4], **{k.replace(" ", "_"): settle[k]["td"][::4] for k in settle}, moves=moves, sampled=sampled, **{"g_" + k.replace(" ", "_").replace("-", "_"): v for k, v in growth.items()})
results.update(length=length, eig=eig, settle={k: v["errors"] for k, v in settle.items()}, table=table, lessons=lessons, late=float(late), first=first.tolist(), planner=planner, wrong=wrong.tolist(), ratios={str(k): v for k, v in half_way.items()})
r13 = np.random.default_rng(13)
places = [step[0] for _ in range(200) for step in s.drive(r13)]
double = float(np.log(2) / np.log(growth["all three"][-1] / growth["all three"][-2]))
want = {"places": [4586, 4387], "rows": [[0.326, 0.435, 0.5, 0.565, 0.674], [0.167, 0.333, 0.5, 0.667, 0.833]], "5 boxes": [0.127, 0.097], "slow": 0.0076, "untrained": 0.511, "planner": 98, "rounds": [0.95, 1.03], "weights": 1944,
        "triad": -0.24, "active": [2, 2, 2, 3], "baird": [335, 677], "doubles": 265}
real = {"places": [len(places), len(set(places))], "rows": [np.round(x, 3).tolist() for x in (wrong, right)], "5 boxes": [round(x, 3) for x in settle["5 boxes"]["errors"]], "slow": round(eig["line"], 4), "untrained": round(typical(true_at), 3), "planner": round(planner),
        "rounds": [round(1.08 ** k * 0.6, 2) for k in (6, 7)], "weights": 3 * 8 * 81, "triad": round(lowest["all three"], 2), "active": solutions.active_tiles(0.47, 4, 0.2), "baird": [round(float(book["all three"][7])), round(growth["all three"][-1])], "doubles": round(double)}
print("      doubles every", round(double), "sweeps;", len(alphas), "step sizes")
if not smoke:                                                    # simulated numbers of the text, with the digits it gives
    want |= {"table": {"5 boxes": [.152, .206, .161], "10 boxes": [.061, .201, .101], "50 boxes": [.010, .403, .126], "8 grids": [.013, .187, .096], "line": [.008, .488, .209]}, "lessons": [9999, 367.5, 57], "first": [902, 2420], "late": 116, "bound": [2.5, 35]}
    real |= {"table": {k: [round(v[0], 3), round(v[1][0], 3), round(v[2][0], 3)] for k, v in table.items()}, "lessons": [lessons["1 0.2"], lessons["1 0.02"], lessons["8 0.5"]], "first": [int(first.min()), int(first.max())], "late": round(float(late)), "bound": [round(half_way[0.99][0], 1), round(half_way[0.99][1])]}
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
check("prediction", "P1", table["8 grids"][2][0] <= 0.8 * table["10 boxes"][2][0], f"{table['8 grids'][2][0]:.3f} against {table['10 boxes'][2][0]:.3f}")
check("prediction", "P2", settle["5 boxes"]["errors"][0] <= 1.05 * settle["5 boxes"]["errors"][1], f"{settle['5 boxes']['errors'][0]:.4f} against {settle['5 boxes']['errors'][1]:.4f}")
check("prediction", "P3", late < 130, f"{late:.1f} moves, {CARS} learners")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
