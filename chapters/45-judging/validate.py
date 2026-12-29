"""Checks of chapter 45.   python validate.py [--smoke | --text]

correctness  must pass; compared with answers that scratch.py did not produce
  by hand    three runs with weights and one doubly robust step, worked out on the page
  values     true_values against the code of chapters 07 and 41, and against the mean of simulated runs
  all runs   every run of three steps, added up with its probability: one weight, step weights and doubly robust with wrong values
             give the exact value, and weights of a wrong driver do not
  scatter    the standard deviation of the estimate from one run, computed backwards in time (as in theorem 1 of Jiang and Li 2016), against
             the list of all runs of three steps. The first version compared it with simulated runs and failed, because the weights have so long
             a tail that even a million runs do not show their scatter
  two errors the bias of doubly robust estimates with both parts wrong: the formula of the page against the solution of the
             recursion itself and against simulated runs
  fitted     fitted values against the values of the table world that has the shares of the log as its chances, by a linear system
  go on      hand calculation of the first steps after the log: three values, two of them lowered
  borrowed   the policies that milestone.py takes from the networks of chapters 42 and 43 against the scores and torques that their own runs.py computes
  stacked    one training step of the networks of milestone.py against learn() of chapter 41, and its drive() against returns()
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 before the full run. A pilot with 300 logs had shown the errors of the estimators for the first figure.
             Nothing had been seen for P1 to P3. For the pendulum a pilot with 2 logs of each kind had been seen
  P1         with 100 runs, the interval of 95 % around the estimate with one weight per run holds the truth in fewer than 90 % of the logs
  P2         doubly robust, 100 runs: taking the values from the same log or from another log of the same size changes the average
             estimate by less than 0.2 points. The scatter of one estimate is about 2, so 500 logs can see 0.2 even if both were independent
  P3         twenty policies, 100 runs, one weight per run: the estimate of the winner is at least 1 point above its true value
  P4         pendulum: the method with the highest fitted value is on average at least 10 score points worse than the best of the four
             (copying, copying with a wish, values of the driver, Q-learning)
  P5         added when the methods of chapters 42 and 43 joined the table, before they had run here: choosing the highest fitted value among
             these five alone loses at most 10 score points against the best of the five, because their policies stay near the log
"""
import json
import sys
import time
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import torch

import exercise
import milestone as m
import scratch as s
import solutions

torch.set_num_threads(1)
smoke, here, began = "--smoke" in sys.argv, s.Path(__file__).parent, time.time()
if m.device == "cuda":
    torch.cuda.set_per_process_memory_fraction(min(1, 3e9 / torch.cuda.get_device_properties(0).total_memory))
LOGS, SWINGS, STEPS = (10, 1, 100) if smoke else (500, 5, 6000)
results = {"logs": LOGS, "swings": SWINGS, "checks": []}
END, G = s.END, s.GAMMA


def check(kind, name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {kind}  {name}: {detail}", flush=True)
    results["checks"].append({"id": f"45-{name}", "kind": kind, "pass": bool(ok), "detail": detail})


def mean_error(x):
    x = np.asarray(x, float)
    return [round(float(x.mean()), 3), round(float(x.std(ddof=1) / len(x) ** 0.5), 3)] if len(x) > 1 else [round(float(x.mean()), 3), 0.0]


def sentences(r):
    """Pieces of the text with their numbers filled in from the results."""
    f = lambda x, digits=1: str(Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)).replace("-", "−")
    t, c, e, w, mile, rules = r["table"], r["errors"]["corners"], r["errors"], r["winner"], r["milestone"], r["rules"]["four"]
    kind = lambda row, key, i: f(float(np.mean(mile[row][key][i * r["swings"]:(i + 1) * r["swings"]])), 0)
    both = lambda group, rule: " ± ".join(f(x) for x in r["rules"][group][rule][0])
    lost = lambda rule: f"{f(rules[rule][0][0], 0)} ± {f(rules[rule][0][1], 0)} points"
    return [f"It is {f(r['truth'], 2)}. The driver of the log has {f(r['log'], 2)}", f"{f(100 * r['weights']['alive'])} % keep a weight above 0", f"the heaviest run counted {f(r['weights']['largest'], 0)} times",
            f"was {f(t['100']['one'][0])} points with one weight per run and {f(t['100']['step'][0])} with weights for each step", f"it is {f(r['scatter']['one'], 0)} points with one weight and {f(r['scatter']['step'], 0)} with weights",
            f"should have an error of {f(r['scatter']['one'] / 10)}", f"in {f(100 * r['cover']['30']['one'], 0)} % with 30 runs. With 100 runs it was {f(100 * r['cover']['100']['one'], 0)} %",
            f"it is {f(-t['100']['shared'][1])} points too low on average", f"with {f(-t['1000']['shared'][1])} points left after 1000 runs. It has a typical error of {f(t['100']['shared'][0])} against",
            f"1000 runs are worth {f(1000 * r['weights']['effective'], 0)} runs", f"typical error is {f(t['100']['values'][0])} points", f"it stays {f(-t['1000']['coarse values'][1])} points too low",
            *("| " + " | ".join(f(x, 2) for x in row) + " |" for row in c.values()), f"its estimate is {f(c['both'][2])}, and the truth",
            f"wrong by {f(e['values'][0], 3)} points, the weights alone by {f(e['weights'][0], 3)} and the doubly robust estimate by {f(e['both'][0], 4)}", f"weights with an average of {f(e['mean weight'], 0)}.",
            f"scatters by {f(r['scatter']['true'], 0)} points", f"has a typical error of {f(t['100']['both'][0])}, far better", f"With the poor table it is {f(t['100']['both, coarse values'][0])}, where the table alone has {f(t['100']['coarse values'][0])}",
            f"by {f(abs(r['same or other log'][0]), 2)} ± {f(r['same or other log'][1], 2)} points", f"promised {f(w['one'][0][0])} points more", f"was {f(w['one'][1][0])} points worse than the best", f"for their winner and lost {f(w['values'][1][0], 3)}",
            *("| " + " | ".join(kind(row, "score", i) for i in range(4)) + " |" for row in mile), "are " + kind("copy", "fitted", 1) + ", " + kind("copy", "fitted", 2) + " and " + kind("copy", "fitted", 3),
            "true values " + kind("copy", "true", 1) + ", " + kind("copy", "true", 2) + " and " + kind("copy", "true", 3), f"highest estimate is {f(max(max(m['fitted']) for m in mile.values()), 0)}.",
            lost("highest fitted value") + " below the best", f"would have lost {f(rules['any'][0][0], 0)} points", f"loses at most 10 points against the best of the five. It loses {both('careful', 'highest fitted value')}, and a blind choice loses {both('careful', 'any')}.", f"taking IQL would have lost {both('careful', 'always iql')}", f"and loses {f(r['rules']['nine']['highest fitted value'][0][0], 0)} ± {f(r['rules']['nine']['highest fitted value'][0][1], 0)}.",
            f"it says {kind('bcq', 'fitted', 3)} on average, where {kind('bcq', 'true', 3)} is true", f"every time, {f(rules['always reader'][0][0], 0)} ± {f(rules['always reader'][0][1], 0)}", "falls to " + lost("highest that can be"),
            "are worth " + kind("copy", "true", 0), "This judge said " + kind("copy", "early", 0), "the judge says " + kind("copy", "fitted", 0), f"was {f(r['online']['10'][0], 2)} on average during these runs. Without the lowering it was {f(r['online']['0'][0], 2)}"]


def page_check():
    problems = exercise.grade(solutions)
    check("correctness", "solutions", not problems and len(exercise.grade(exercise)) == len(exercise.TESTS), f"problems found: {problems}")
    if smoke:
        return
    text = " ".join((here / "index.qmd").read_text().split())
    pieces = sentences(json.loads(json.dumps(results)))
    missing = [words for words in pieces if words not in text]
    check("correctness", "text", pieces and not missing, f"{len(pieces)} pieces of the text built from the results, not on the page: {missing}")


def store():
    results["seconds"] = results.get("seconds") or round(time.time() - began)
    (here / f"results{'.smoke' if smoke else ''}.json").write_text(json.dumps(results, indent=1) + "\n")
    sys.exit(any(c["kind"] == "correctness" and not c["pass"] for c in results["checks"]))


if "--text" in sys.argv:
    results = json.loads((here / "results.json").read_text())
    results["checks"] = [c for c in results["checks"] if c["id"] not in ("45-solutions", "45-text")]
    page_check()
    store()

rng = np.random.default_rng(45)
driver, judged = s.careless(0.6), s.careless(0)                   # who made the log, and who is to be judged
Q, V = s.true_values(judged)
RATIO = judged / driver
COLUMNS = np.array([0, 1, 2, 0, 2, 0, 1, 2, 3])                   # rooms A to H by their column on the map, and the end
TRUTH = float(V[0])
results["truth"], results["log"] = round(TRUTH, 3), round(float(s.true_values(driver)[1][0]), 3)

# ---------------------------------------------------------------- by hand
reward, ratio = np.array([[-1.0, 10], [-1, -10], [-1, 3]]), np.array([[2.0, 2], [2, 0], [0, 1]])
g = s.GAMMA
hand = [4 * (-1 + 9), 0, 0], [2 * -1 + 4 * 9, 2 * -1 + 0, 0], [1.5 * -1 + 3 * 9, 1.5 * -1, 0]
got = s.one_weight(reward, ratio), s.step_weights(reward, ratio), s.shared_weights(reward, ratio)
one = {k: np.array([[x]]) for k, x in (("room", 0), ("action", 1), ("reward", 10.0))}
q = np.zeros((s.ROOMS, 4))
q[0] = 2, 6, 0, 0
step = float(s.doubly_robust(one, np.array([[2.0]]), q, np.full((s.ROOMS, 4), 0.25) + np.array([0.25, 0.25, -0.25, -0.25]))[0])
check("correctness", "by hand", all(np.allclose(a, b) for a, b in zip(got, hand)) and step == 12, f"runs {[x.tolist() for x in got]}, one step {step}")

# ---------------------------------------------------------------- the exact values
old = s.runpy.run_path(str(here / "../07-solving/scratch.py"))
moves = list(old["MOVES"])
v, _ = old["evaluate"](old["Grid"](old["MAP"]), {room: {a: driver[i, moves.index(a)] for a in moves} for i, room in enumerate("ABCDEFGH")}, G)
runs = s.drive(driver, 4000 if smoke else 100_000, rng)
total = s.discounted(runs["reward"]).sum(1)
z = (total.mean() - s.true_values(driver)[1][0]) / (total.std() / len(total) ** 0.5)
far = max(np.abs(np.array(list(v.values())) - s.true_values(driver)[1][:8]).max(), abs(s.offline["worth"](s.P, s.F, judged[:8]) - TRUTH))
check("correctness", "values", far < 1e-8 and abs(z) < 4 and (runs["to"][:, -1] == END).mean() > 0.999, f"largest difference {far:.0e}, simulated runs {z:.1f} standard errors off")

# ---------------------------------------------------------------- every run of three steps
ways = [((), (), (), 1.0, 0)]
for _ in range(3):
    ways = [(r + (room,), a + (act,), w + (s.PAYS[e],), p * driver[room, act] * s.CHANCES[room, act, e], s.TO[e])
            for r, a, w, p, room in ways for act in range(4) for e in np.flatnonzero(s.CHANCES[room, act])]
every = {k: np.array([x[i] for x in ways]) for i, k in enumerate(("room", "action", "reward"))}
p = np.array([x[3] for x in ways])
short = np.zeros(s.ROOMS)
for _ in range(3):
    short = (judged * (s.CHANCES @ s.PAYS + G * s.CHANCES @ np.eye(s.ROOMS)[s.TO] @ short)).sum(1)
right, wrong = (table[every["room"], every["action"]] for table in (RATIO, judged / s.careless(0.8)))
noise = rng.normal(size=Q.shape) * 5
sums = [p @ s.one_weight(every["reward"], right), p @ s.step_weights(every["reward"], right), p @ s.doubly_robust(every, right, noise, judged)]
bad = p @ s.step_weights(every["reward"], wrong)
check("correctness", "all runs", np.abs(np.array(sums) - short[0]).max() < 1e-10 and abs(p.sum() - 1) < 1e-12 and abs(bad - short[0]) > 0.1,
      f"{len(p)} runs, exact value {short[0]:.4f}, largest difference {np.abs(np.array(sums) - short[0]).max():.0e}, with the weights of a wrong driver {bad:.4f}")


# ---------------------------------------------------------------- the exact scatter of one run
def solve(factor, first):
    """x[s] = first[s] + sum over actions and events of factor[s, a, e] x[next]"""
    walk = np.einsum("sae,et->st", factor[:END], np.eye(s.ROOMS)[s.TO])[:, :END]
    return np.r_[np.linalg.solve(np.eye(END) - walk, first[:END]), 0]


CHANCE = driver[:, :, None] * s.CHANCES                           # room, action, event


def mean_square(ratio, q, policy, steps=1000):
    """Mean and standard deviation of the doubly robust estimate of one run from room A. q = 0 gives step weights."""
    mean, square, rho = np.zeros(s.ROOMS), np.zeros(s.ROOMS), ratio[:, :, None]
    fixed = (policy * q).sum(1)[:, None, None] + rho * (s.PAYS - q[:, :, None])
    for _ in range(steps):
        square = (CHANCE * (fixed ** 2 + 2 * G * fixed * rho * mean[s.TO] + (G * rho) ** 2 * square[s.TO])).sum((1, 2))
        mean = (CHANCE * (fixed + G * rho * mean[s.TO])).sum((1, 2))
    return mean[0], (square[0] - mean[0] ** 2) ** 0.5


def one_weight_scatter(steps=1000):
    """The average of W², and the standard deviation of W times the points."""
    a, b, c, chance = np.ones(s.ROOMS), np.zeros(s.ROOMS), np.zeros(s.ROOMS), CHANCE * RATIO[:, :, None] ** 2
    for _ in range(steps):                                        # mean of W², of W² times the points, of W² times their square
        c = (chance * (s.PAYS ** 2 * a[s.TO] + 2 * G * s.PAYS * b[s.TO] + G ** 2 * c[s.TO])).sum((1, 2))
        b = (chance * (s.PAYS * a[s.TO] + G * b[s.TO])).sum((1, 2))
        a = (chance * a[s.TO]).sum((1, 2))
    return a[0], (c[0] - (short[0] if steps == 3 else TRUTH) ** 2) ** 0.5


zero, noise[END] = np.zeros_like(Q), 0
spread = lambda x: (p @ (x - p @ x) ** 2) ** 0.5                   # over every run of three steps
listed = [spread(s.one_weight(every["reward"], right)), spread(s.step_weights(every["reward"], right)), *(spread(s.doubly_robust(every, right, q, judged)) for q in (Q, noise))]
solved = [one_weight_scatter(3)[1], *(mean_square(RATIO, q, judged, 3)[1] for q in (zero, Q, noise))]
squares, single = one_weight_scatter()
scatter = {"one": single, "step": mean_square(RATIO, zero, judged)[1], "true": mean_square(RATIO, Q, judged)[1]}
far = np.abs(np.array(listed) - solved).max()
check("correctness", "scatter", far < 1e-9 and abs(mean_square(RATIO, noise, judged)[0] - TRUTH) < 1e-9, f"runs of three steps, largest difference {far:.0e}")
print("      standard deviation of one whole run:", {k: round(float(x), 2) for k, x in scatter.items()})
results["scatter"] = {k: round(float(x), 3) for k, x in scatter.items()}
r = RATIO[runs["room"], runs["action"]]
weight = r.prod(1)
results["weights"] = {"alive": round(float((weight > 0).mean()), 4), "largest": round(float(weight.max()), 1), "effective": round(float(1 / squares), 4), "seen scatter": round(float(s.one_weight(runs["reward"], r).std()), 2), "grows": round(float((judged ** 2 / driver).sum(1)[0]), 3)}
print("      weights:", results["weights"])


# ---------------------------------------------------------------- both parts wrong
def long_run(sees):
    """What the values and the driver look like after infinitely many runs, if rooms with the same number cannot be told apart."""
    walk = np.einsum("sae,et->st", CHANCE, np.eye(s.ROOMS)[s.TO])[:END, :END]
    rooms = np.r_[np.linalg.solve(np.eye(END) - walk.T, np.eye(END)[0]), 1]
    seen = np.eye(sees.max() + 1)[sees]
    count = seen.T @ (rooms[:, None] * driver)
    q = np.zeros_like(count)
    for _ in range(600):
        target = s.CHANCES @ (s.PAYS + G * (judged * q[sees]).sum(1)[s.TO])
        q = seen.T @ (rooms[:, None] * driver * target) / count
    return q[sees], (count / count.sum(1, keepdims=True))[sees]


coarse_q, coarse_driver = long_run(COLUMNS)


def formula(ratio, q):
    """The product of both errors, passed on by the weights."""
    return solve(G * CHANCE * ratio[:, :, None], (driver * (ratio - RATIO) * (Q - q)).sum(1))[0]


def between(a, b, share):
    return (1 - share) * a + share * b


grid = np.linspace(0, 1, 11)
exact = [[[float((judged * between(Q, coarse_q, e)).sum(1)[0]), float(mean_square(judged / between(driver, coarse_driver, w), zero, judged)[0]),
           float(mean_square(judged / between(driver, coarse_driver, w), between(Q, coarse_q, e), judged)[0])] for w in grid] for e in grid]
far = max(abs(exact[i][j][2] - TRUTH - formula(judged / between(driver, coarse_driver, grid[j]), between(Q, coarse_q, grid[i]))) for i in range(11) for j in range(11))
half = judged / between(driver, coarse_driver, 0.3), between(Q, coarse_q, 0.3)
x = s.doubly_robust(runs, half[0][runs["room"], runs["action"]], half[1], judged)
z = (x.mean() - exact[3][3][2]) / (x.std() / len(x) ** 0.5)
check("correctness", "two errors", far < 1e-9 and abs(z) < 4, f"largest difference between formula and recursion {far:.0e}; simulated runs with 30 % of both errors {z:.1f} standard errors off")
small = np.array([0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1])
size = lambda e, w: abs(mean_square(judged / between(driver, coarse_driver, w), between(Q, coarse_q, e), judged)[0] - TRUTH)
results["errors"] = {"corners": {"right": exact[0][0], "values wrong": exact[10][0], "weights wrong": exact[0][10], "both": exact[10][10]},
                     "small": small.tolist(), "values": [abs(float((judged * between(Q, coarse_q, e)).sum(1)[0]) - TRUTH) for e in small],
                     "weights": [abs(mean_square(judged / between(driver, coarse_driver, e), zero, judged)[0] - TRUTH) for e in small], "both": [size(e, e) for e in small],
                     "mean weight": float(solve(CHANCE * (judged / coarse_driver)[:, :, None], (CHANCE * (judged / coarse_driver)[:, :, None] * (s.TO == END)).sum((1, 2)))[0])}
print("      exact estimates (values, step weights, doubly robust):", {k: np.round(v, 2).tolist() for k, v in results["errors"]["corners"].items()}, "mean weight", round(results["errors"]["mean weight"], 2))

# ---------------------------------------------------------------- fitted values
log = s.drive(driver, 200, rng)
for sees in (np.arange(9), COLUMNS):
    kinds = sees.max() + 1
    jump, pay, n = np.zeros((kinds, 4, kinds)), np.zeros((kinds, 4)), np.zeros((kinds, 4))
    for room, action, points, to in zip(*(log[k].ravel() for k in ("room", "action", "reward", "to"))):
        jump[sees[room], action, sees[to]] += 1
        pay[sees[room], action] += points
        n[sees[room], action] += 1
    a, seen_to = np.zeros((4 * kinds, 4 * kinds)), {}
    for room, action, to in zip(*(log[k].ravel() for k in ("room", "action", "to"))):          # the policy knows the room, the values only its kind
        for b in range(4):
            a[4 * sees[room] + action, 4 * sees[to] + b] += judged[to, b]
    n = np.maximum(n, 1).ravel()
    known = np.linalg.solve(np.eye(4 * kinds) - G * a / n[:, None] * (np.arange(4 * kinds) < 4 * kinds - 4)[:, None], pay.ravel() / n)
    seen_to[kinds] = np.abs(known.reshape(kinds, 4)[sees] - s.fitted_values(log, judged, sees, rounds=400)).max()
    results.setdefault("fitted gap", []).append(float(seen_to[kinds]))
check("correctness", "fitted", max(results["fitted gap"]) < 1e-9, f"largest difference, all rooms and columns only: {results['fitted gap'][0]:.0e}, {results['fitted gap'][1]:.0e}")

# ---------------------------------------------------------------- how good are the estimates
WAYS = ("one", "step", "shared", "values", "coarse values", "both", "both, coarse values", "both, other log")


def estimates(log):
    r, other = RATIO[log["room"], log["action"]], s.drive(driver, len(log["room"]), rng) if len(log["room"]) == 100 else log
    q, blurred, fresh = s.fitted_values(log, judged, rounds=100), s.fitted_values(log, judged, COLUMNS, rounds=100), s.fitted_values(other, judged, rounds=100)
    start = lambda q: float(judged[0] @ q[0])
    rows = s.one_weight(log["reward"], r), s.step_weights(log["reward"], r), s.shared_weights(log["reward"], r), s.doubly_robust(log, r, q, judged), s.doubly_robust(log, r, blurred, judged), s.doubly_robust(log, r, fresh, judged)
    means = [x.mean() for x in rows]
    inside = [abs(x.mean() - TRUTH) < 1.96 * x.std(ddof=1) / len(x) ** 0.5 for x in rows]
    return [*means[:3], start(q), start(blurred), *means[3:]], inside


table, cover = {}, {}
for n in (10, 100) if smoke else (10, 30, 100, 300, 1000):
    both = [estimates(s.drive(driver, n, rng)) for _ in range(LOGS if n < 1000 else LOGS // 4)]
    x, inside = np.array([b[0] for b in both]), np.array([b[1] for b in both])
    table[n] = {way: [round(float(((x[:, i] - TRUTH) ** 2).mean() ** 0.5), 3), *mean_error(x[:, i] - TRUTH), round(float(np.median(np.abs(x[:, i] - TRUTH))), 3), round(float((x[:, i] < TRUTH).mean()), 3)]
                for i, way in enumerate(WAYS)}                    # typical error, bias, its standard error, median error, share of logs with a value that is too low
    cover[n] = {way: round(float(inside[:, i].mean()), 3) for i, way in enumerate(("one", "step", "shared", "both", "both, coarse values", "both, other log"))}
    if n == 100:
        results["same or other log"] = mean_error(x[:, 5] - x[:, 7])
    print(f"      {n} runs, typical error: { {k: v[0] for k, v in table[n].items()} }; intervals that hold the truth: {cover[n]}", flush=True)
results.update(table=table, cover=cover)

# ---------------------------------------------------------------- twenty policies and one log
won = {way: [] for way in ("one", "values", "both")}
for _ in range(max(LOGS // 5, 10)):
    log, tried = s.drive(driver, 100, rng), []
    for _ in range(20):                                           # the expert with another move in some of the rooms
        policy = s.careless(0)
        for room in np.flatnonzero(rng.random(8) < 0.25):
            policy[room] = np.eye(4)[rng.integers(4)]
        r, q = (policy / driver)[log["room"], log["action"]], s.fitted_values(log, policy, rounds=100)
        tried.append((s.true_values(policy)[1][0], s.one_weight(log["reward"], r).mean(), float(policy[0] @ q[0]), s.doubly_robust(log, r, q, policy).mean()))
    tried = np.array(tried)
    for i, way in enumerate(won, 1):
        best = tried[:, i].argmax()
        won[way].append((tried[best, i] - tried[best, 0], tried[:, 0].max() - tried[best, 0]))
results["winner"] = {way: [mean_error(np.array(x)[:, i]) for i in (0, 1)] for way, x in won.items()}
print("      winner of twenty: estimate minus truth, and points lost against the best:", results["winner"])

# ---------------------------------------------------------------- from the log into the world
paths = {}
for low in (0, 10):
    start = Q - low
    start[END] = 0
    paths[low] = np.array([s.go_on(start, 0.1, 60, 0.2, np.random.default_rng(i)) for i in range(4 if smoke else 60)])
q, tried = np.array([-2.0, -7]), []
for _ in range(2):
    q[1] += 0.5 * (1 - q[1])
    tried.append(q.tolist())
check("correctness", "go on", abs(paths[10][0, 0] - TRUTH) < 1e-9 and tried == [[-2, -3], [-2, -1]], f"the lowered values start with the best policy, {paths[10][0, 0]:.3f}; two tries of a move worth 1: {tried}")
results["online"] = {str(low): mean_error(x.mean(1)) for low, x in paths.items()}
results["online difference"] = mean_error(paths[10].mean(1) - paths[0].mean(1))
print("      flat, average true value during 60 runs:", results["online"], results["online difference"])

# ---------------------------------------------------------------- the milestone
log = m.offline["make_data"]("mixed", 2000, 1)
nets = [m.offline["network"]() for _ in range(2)]
stack, far = m.Together(nets), 0
x, action = torch.tensor(m.see(log["angle"], log["speed"]))[:256], torch.tensor(log["action"])[:256]
m.cross_entropy(stack(x.expand(2, -1, -1).to(m.device)).flatten(0, 1), action.repeat(2).to(m.device), reduction="sum").backward()
for i, net in enumerate(nets):
    m.cross_entropy(net(x), action, reduction="sum").backward()
    far = max(far, *(float((stack.weights[k].grad[i].cpu() - w.grad).abs().max()) for k, w in net.named_parameters()))
total, discounted = m.drive(m.net_policy(nets[0]), 50)
known = m.offline["returns"](m.offline["driver"](nets[0]), 50, 9)
gap = max(np.abs(total - known[0]).max(), np.abs(discounted - known[1]).max())
check("correctness", "stacked", far < 1e-3 and gap < 1e-9, f"largest difference of a gradient of 256 examples added up {far:.0e}, of the reward of a run {gap:.0e}")

small = [m.offline["make_data"](name, 2000, 7) for name in ("medium", "mixed")]
runs = m.trainer("42-caution")
jobs = [(i, i, 0.1, 0.3, 0.001) for i in range(2)]
there = [x["score"] for x in runs["judge"](jobs, runs["train"](jobs, 100, dict(enumerate(small)))[100], runs=100)]
here_too = [m.offline["score"](m.drive(policy)[0]) for policy in m.careful(0.1, 0.3)(small, [0, 1], steps=100)]
actors = m.trainer("43-offline-actors")
weights = actors["train"]([(i, i, "awac", 3, 0.7, 0.001) for i in range(2)], 100, dict(enumerate(small)))[100][0]
angle, speed = np.random.default_rng(3).uniform(-1, 1, (2, 400)) * [[np.pi], [6]]
torque = 2 * actors["act"](weights, torch.tensor(m.see(angle, speed)).expand(2, -1, -1).to(actors["device"])).detach().cpu().numpy()[..., 0]
number = np.array([policy(angle, speed, None, None) for policy in m.actor("awac", 3)(small, [0, 1], steps=100)])
off, clear = np.abs(m.TORQUES[number] - torque), np.abs(np.abs(torque) % 1 - 0.5) > 1e-3          # near the middle of two torques rounding may decide
check("correctness", "borrowed", np.abs(np.subtract(there, here_too)).max() < 0.5 and off[clear].max() <= 0.5, f"scores there {np.round(there, 2)} and here {np.round(here_too, 2)}; distance to the nearest torque at most {off[clear].max():.3f}")

NAMES = ("random", "medium", "expert", "mixed")
logs = [m.offline["make_data"](name, 20_000, 1000 + seed) for name in NAMES for seed in range(1, SWINGS + 1)]          # the logs of chapters 41 and 44
seeds, milestone = list(range(len(logs))), {}
for row, method in m.ROWS.items():
    policies = method(logs, seeds, steps=20) if smoke else method(logs, seeds)
    drives = [m.drive(policy) for policy in policies]
    milestone[row] = {"score": [round(float(m.offline["score"](d[0])), 1) for d in drives], "true": [round(float(d[1].mean()), 1) for d in drives],
                      "fitted": [round(x, 1) for x in m.judge(logs, [100 + i for i in seeds], policies, STEPS)],
                      "early": [round(x, 1) for x in m.judge(logs, [100 + i for i in seeds], policies, STEPS, refresh=200)] if row == "copy" else None}
    print(f"      {row}, {time.time() - began:.0f} s", {name: [np.mean(milestone[row][k][i * SWINGS:(i + 1) * SWINGS]).round(1) for k in ("score", "true", "fitted")] for i, name in enumerate(NAMES)}, flush=True)
results["milestone"] = milestone
results["rules"] = {}
for group, rows in {"four": [row for row in m.ROWS if row not in m.CAREFUL], "careful": m.CAREFUL, "nine": list(m.ROWS)}.items():
    score, fitted = (np.array([milestone[row][k] for row in rows]) for k in ("score", "fitted"))
    can_be = np.where(fitted <= 0, fitted, -np.inf)             # no reward of the pendulum is above 0
    rules = {"highest fitted value": score[fitted.argmax(0), np.arange(len(logs))], "highest that can be": score[can_be.argmax(0), np.arange(len(logs))], "any": score.mean(0), **{f"always {row}": score[i] for i, row in enumerate(rows)}}
    results["rules"][group] = {name: [mean_error(score.max(0) - x), [round(float((score.max(0) - x)[i * SWINGS:(i + 1) * SWINGS].mean()), 1) for i in range(4)]] for name, x in rules.items()}
    print(f"      points lost against the best of {group}:", results["rules"][group])

# ---------------------------------------------------------------- the rest
if not smoke:                                                     # the predictions are about full runs
    check("prediction", "P1", cover[100]["one"] < 0.9, f"{100 * cover[100]['one']:.1f} %")
    d = results["same or other log"]
    check("prediction", "P2", abs(d[0]) < 0.2, f"{d[0]:.3f} ± {d[1]:.3f}")
    d = results["winner"]["one"][0]
    check("prediction", "P3", d[0] >= 1, f"{d[0]:.2f} ± {d[1]:.2f}")
    d = results["rules"]["four"]["highest fitted value"][0]
    check("prediction", "P4", d[0] >= 10, f"{d[0]:.1f} ± {d[1]:.1f}")
    d = results["rules"]["careful"]["highest fitted value"][0]
    check("prediction", "P5", d[0] <= 10, f"{d[0]:.1f} ± {d[1]:.1f}")
    shown = s.drive(driver, 400, np.random.default_rng(4))
    page = {"rooms": "ABCDEFGH", "map": s.offline["MAP"], "truth": TRUTH, "log": results["log"], "ratio": RATIO.round(4).tolist(), "driver": driver.round(4).tolist(), "chances": s.CHANCES.round(6).tolist(), "to": s.TO.tolist(), "pays": s.PAYS.tolist(),
            "judged": judged.tolist(), "coarse": coarse_q.round(4).tolist(), "exact": np.round(exact, 3).tolist()}
    (here / "data/judging.json").write_text(json.dumps(page, separators=(",", ":")))
page_check()
store()
