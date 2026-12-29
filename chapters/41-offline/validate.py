"""Checks of chapter 41.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  by hand    with untried actions at 20, every room of the flat promises max(20, best tried action), and 20 is above -1 + 0.9 * 20 = 17
  table      learning from a log ends at the optimal values of the MDP that the log describes, in which an untried pair ends the run and pays its
             first value; solved here by trying policies until none is better, for 60 random logs
  two worlds two flats that differ in one untried pair give every log the same probability, and in one of them any policy loses at least 4.38 points
  coverage   the largest ratio of the shares of steps, from linear equations and from counted steps of simulated runs
  notebook   what the highest average promises, by simulation and by integrals over the largest of eight averages
  swing      the pendulum against Pendulum-v1 of Gymnasium, 2000 steps
  planner    the value table against returns of its own policy; a table with twice the points in each direction is not better by more than 1 %
  ends       average returns of the random driver and of the expert, 20,000 runs, against the constants in scratch.py
  logs       the logs come out the same twice, rewards and next states follow from the rows, the next action is the one in the next row, the
             share of careless choices is right, and continuous torques stay inside their bounds
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 after one pilot seed (seed 0, which is not used here) with a slightly better medium driver, before any
             run here. P1 and P4 agree with what the pilot showed. A score has 0 for a random driver and 100 for the expert. With 5 seeds and
             a standard deviation between seeds of 20 points, a difference of 40 points between two logs can be seen
  P1         Q-learning scores at least 50 points less on the expert's log than on the random log
  P2         with a tenth of the expert's log replaced by random runs, Q-learning scores above 80
  P3         with five times as much data of the expert and the same number of updates, Q-learning stays below 50
  P4         on the mixed log copying scores above 80 and Q-learning below 50
  P6         after the first full run (a score of 44): if the network of the driver's next action, learned from the expert's log, may only choose
             torques that have at least 5 % of the records in its part of the log, it scores above 90
  P5         flat, careless expert, 100 runs, after seeing a loss of 1.9 points in 20 logs: if pairs with fewer than 5 records count as untried,
             the loss is below 0.3 points
             python validate.py --text  compares the page with the stored results and runs nothing else
"""
import itertools
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

torch.set_num_threads(1)
smoke, here, began = "--smoke" in sys.argv, Path(__file__).parent, time.time()
SEEDS = range(1, 2) if smoke else range(1, 6)
STEPS, SIZE, REPEATS, RUNS = (600, 4000, 6, (3, 10, 30)) if smoke else (6000, 20_000, 100, (3, 10, 30, 100, 300, 1000))
results = {"seeds": len(SEEDS), "checks": []}


def check(kind, name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {kind}  {name}: {detail}", flush=True)
    results["checks"].append({"id": f"41-{name}", "kind": kind, "pass": bool(ok), "detail": detail})


P, F = s.tables(s.Grid(s.MAP))
R = F @ s.POINTS
rooms, moves = list(s.Grid(s.MAP).rooms), list(s.MOVES)
careless = 0.9 * s.EXPERT_WAY + 0.1 / 4
drivers = {"random": np.full((8, 4), 0.25), "careless": careless, "expert": s.EXPERT_WAY}


def try_policies(P, R, gamma=s.GAMMA):
    """The best values, by solving the equations of a policy and changing it until nothing is better."""
    choice = np.zeros(len(P), int)
    while True:
        rows = np.arange(len(P))
        v = np.linalg.solve(np.eye(len(P)) - gamma * P[rows, choice], R[rows, choice])
        q = R + gamma * P @ v
        better = np.where(q.max(1) > q[rows, choice] + 1e-10, q.argmax(1), choice)
        if (better == choice).all():
            return q
        choice = better


def flat_job(rep):
    """Points lost by the policy learned from the first runs of one log, for every driver of the log."""
    out, culprit = {}, None
    for d, (name, policy) in enumerate(drivers.items()):
        rng = np.random.default_rng([41, rep, d])
        runs = [s.write_log(P, F, policy, 1, rng) for _ in range(RUNS[-1])]
        for n in RUNS:
            log = [row for run in runs[:n] for row in run]
            q, count = s.learn_from_log(log, -20, rounds=150)
            out[f"{name} {n}"] = BEST - s.worth(P, F, s.greedy(q))
            if (name, n) == ("careless", 30) and out["careless 30"] > 0.5:
                culprit = find_culprit(s.greedy(q), count)
            if name != "expert":
                kept = [row for row in log if count[row[0], row[1]] >= 5]
                out[f"{name} {n} 5 records"] = BEST - s.worth(P, F, s.greedy(s.learn_from_log(kept, -20, rounds=150)[0])) if kept else np.nan
    rng = np.random.default_rng([42, rep])
    log = s.write_log(P, F, s.EXPERT_WAY, 200, rng)
    own = s.go_on(P, F, log, 20, 60, rng)
    out["after 60 own runs"] = BEST - s.worth(P, F, s.greedy(own))
    return out, culprit


def find_culprit(policy, count):
    """The action whose repair helps most, and the number of its records."""
    better = {}
    for room in range(8):
        repaired = policy.copy()
        repaired[room] = s.EXPERT_WAY[room]
        better[room] = s.worth(P, F, repaired)
    room = max(better, key=better.get)
    return f"{rooms[room]} {moves[policy[room].argmax()]}", int(count[room, policy[room].argmax()])


BEST = s.worth(P, F, s.greedy(try_policies(P, R)))


def make_log(name, seed):
    """The seven logs. "expert + random" has a tenth of random runs, "expert x5" five times as many steps."""
    if name == "expert + random":
        parts = s.make_data("expert", SIZE * 9 // 10, 1000 + seed), s.make_data("random", SIZE // 10, 2000 + seed)
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    quality, _, times = name.partition(" x")
    return s.make_data(quality, SIZE * int(times or 1), 1000 + seed)


def cell(angle, speed):
    return ((angle + np.pi) % (2 * np.pi) / (2 * np.pi) * 36).astype(int) % 36, (speed + 8).astype(int).clip(0, 15)


def pendulum_job(job):
    name, target, seed = job
    torch.set_num_threads(1)
    name, _, longer = name.partition(", ")
    steps = STEPS * 3 if longer else STEPS
    data, curve = make_log(name, seed), []
    net = s.learn(data, target, seed, steps, lambda step, net: step % 1000 or curve.append(s.score(s.returns(s.driver(net), 50, 8)[0])))
    total, discounted = s.returns(s.driver(net), 200, 9)
    out = {"log": float(s.score(data["reward"].reshape(-1, s.LENGTH).sum(1))), "score": float(s.score(total)), "gets": float(discounted.mean()), "curve": [float(c) for c in curve]}
    cells = np.zeros((36, 16, 5))                         # records per 10 degrees, 1 radian per second and torque
    np.add.at(cells, (*cell(data["angle"], data["speed"]), data["action"]), 1)
    share = np.where(cells.sum(2, keepdims=True) > 0, cells / np.maximum(cells.sum(2, keepdims=True), 1), 1)

    def tied(angle, speed):                               # the same network, but only torques with 5 % of the records nearby
        with torch.no_grad():
            q = net(torch.tensor(s.see(angle, speed))).numpy()
        return s.TORQUES[np.where(share[cell(angle, speed)] >= 0.05, q, -np.inf).argmax(1)]
    out["tied"] = float(s.score(s.returns(tied, 200, 9)[0]))
    own, policy = [], s.driver(net)
    angle, speed = np.random.default_rng(10).uniform(-np.pi, np.pi, 100), np.random.default_rng(11).uniform(-1, 1, 100)
    for _ in range(s.LENGTH):
        torque = policy(angle, speed)
        own.append(cells[(*cell(angle, speed), torque.astype(int) + 2)])
        angle, speed, _ = s.swing(angle, speed, torque)
    out["blind"] = float((np.array(own) == 0).mean())     # share of its own steps for which the log has no record nearby
    if target != "copy":
        out["promises"] = s.promise(net, 200, 9)
        rng = np.random.default_rng(seed)
        rows = rng.choice(len(data["angle"]), 2000, replace=False)
        angle, speed, action = (data[k][rows] for k in ("angle", "speed", "action"))
        with torch.no_grad():
            q = 10 * net(torch.tensor(s.see(angle, speed))).numpy()
        true = s.ahead(s.plan(300), angle, speed, s.TORQUES)
        logged = np.eye(5, dtype=bool)[action]
        picked = np.eye(5, dtype=bool)[q.argmax(1)]
        out.update(tried=float((q - true)[logged].mean()), others=float((q - true)[~logged].mean()), picked=float((q - true)[picked].mean()), same=float((logged & picked).sum(1).mean()), gives_up=float((true.max(1) - true[picked]).mean()))
    return f"{name}{', longer' * bool(longer)} {target}", out


def notebook(rng, books, width):
    """Eight cafés with true averages around 5, 1 to 80 visits, and marks that scatter by 2. The rule takes the largest average - width * 2 / sqrt(visits)."""
    visits = np.array([1, 2, 3, 5, 10, 20, 40, 80])
    true = 5 + rng.normal(size=(books, 8))
    average = true + 2 * rng.normal(size=(books, 8)) / np.sqrt(visits)
    pick = (average - width * 2 / np.sqrt(visits)).argmax(1)
    row = np.arange(books)
    return average[row, pick].mean(), true[row, pick].mean(), true.max(1).mean(), (visits[pick] <= 3).mean()


def page_check():
    """The solutions, and the numbers of the page."""
    problems = exercise.grade(solutions)
    check("correctness", "solutions", not problems and len(exercise.grade(exercise)) == 7, f"problems found: {problems}")
    if smoke:
        return
    text = " ".join((here / "index.qmd").read_text().split())
    missing = [words for words in sentences(results) if words not in text]
    check("correctness", "text", not missing, f"{len(sentences(results))} pieces of the text built from the results, not on the page: {missing}")


def sentences(r):
    """Pieces of the text with their numbers filled in from the results."""
    def n(value, digits=0):
        text = f"{value:.{digits}f}"
        return "0" if float(text) == 0 and digits == 0 else text.replace("-", "−")

    book, flat, mean = r["notebook"], r["flat"], r["mean"]
    out = [f"reads {n(book['0'][0], 2)} in the notebook and gets {n(book['0'][1], 2)}", f"In {n(100 * book['0'][3])} % of the notebooks", f"worth {n(book['0'][2], 2)} on average",
           f"has an average of {n(book['1.5'][0], 2)} in the notebook and is worth {n(book['1.5'][1], 2)}",
           f"loses {n(flat['after 60 own runs'][0], 3)} points per run", f"at least {n(int(100 * r['two worlds'][0]) / 100, 2)} points", f"the smallest larger loss was {n(r['two worlds'][1], 2)}",
           f"has {n(r['coverage']['expert'], 2)}. A driver who chooses at random has {n(r['coverage']['random'], 1)}", f"out of ten, has {n(r['coverage']['careless'], 2)}",
           f"The random driver gets {n(r['worth']['random'], 1)} points per run", f"loses only {n(flat['random 100'][0], 2)}.", f"With 30 runs the loss is {n(flat['careless 30'][0], 2)} points",
           f"for 100 runs of the careless expert, and it was {n(flat['careless 100 5 records'][0], 2)}", f"grows from {n(flat['random 10'][0], 2)} to {n(flat['random 10 5 records'][0], 2)}",
           f"In {len(r['culprits'])} of the 100 logs", f"in {sum(c[1] == 1 for c in r['culprits'])} of these"]
    for runs in (3, 10, 30, 100, 300, 1000):
        cells = [flat[f"{name} {runs}"] for name in ("random", "expert", "careless")]
        out.append(f"| {runs} | " + " | ".join("0.00" if a < 0.005 and b < 0.005 and name == 1 else f"{a:.2f} ± {b:.2f}" for name, (a, b) in enumerate(cells)) + " |")
    spread = lambda key, m="score": np.std([x[m] for x in r["pendulum"][key]], ddof=1) / len(r["pendulum"][key]) ** 0.5
    for log in ("random", "medium", "expert", "mixed"):
        out.append(f"| {log} | {n(mean[f'{log} max']['log'])} | " + " | ".join(f"{n(mean[f'{log} {way}']['score'])} ± {n(spread(f'{log} {way}'))}" for way in ("max", "next", "copy")) + " |")
    single = lambda key, m="score": [x[m] for x in r["pendulum"][key]]
    curve = np.mean(single("expert + random max", "curve"), axis=0)
    expert = mean["expert max"]
    out += [f"Q-learning scores {n(mean['random max']['score'])}, as much as the expert. From the expert's log it scores {n(expert['score'])}", f"It scores {n(mean['mixed copy']['score'])}, less than",
            f"promises {n(expert['promises'])}, better than the best possible −94. It gets {n(expert['gets'])}", f"promises {n(mean['random max']['promises'])} and gets {n(mean['random max']['gets'])}",
            f"With `next` the mean error is {n(mean['expert next']['tried'], 1)}. With `max` it is {n(expert['tried'], 1)} too high", f"scores only {n(mean['expert next']['score'])}, with results between {n(min(single('expert next')))} and {n(max(single('expert next')))}",
            f"The score rises from {n(mean['expert next']['score'])} to {n(mean['expert next']['tied'])}", f"Q-learning scores {n(mean['expert x5 max']['score'])}",
            f"It was {n(mean['expert + random max']['score'])} on average, with single results between {n(min(single('expert + random max')))} and {n(max(single('expert + random max')))}", f"average score was {n(curve[2])} after 3000 updates",
            f"The promise went up, to {n(mean['random, longer max']['promises'])}, and the score stayed at {n(mean['random, longer max']['score'])}",
            f"The promise is {n(mean['expert, longer max']['promises'])} on average", f"The score is {n(mean['expert, longer max']['score'])}.",
            f"{n(100 * expert['blind'])} % of its own steps have no record nearby with the same torque. For `next` it is {n(100 * mean['expert next']['blind'])} %, for the copy {n(100 * mean['expert copy']['blind'])} %, and {n(100 * mean['random max']['blind'])} % on the random log"]
    return out


def store():
    results["seconds"] = results.get("seconds") or round(time.time() - began)
    (here / f"results{'.smoke' if smoke else ''}.json").write_text(json.dumps(results, indent=1) + "\n")
    sys.exit(any(c["kind"] == "correctness" and not c["pass"] for c in results["checks"]))


if __name__ == "__main__":
    if "--text" in sys.argv:
        results = json.loads((here / "results.json").read_text())
        results["checks"] = [c for c in results["checks"] if c["id"] not in ("41-solutions", "41-text")]
        page_check()
        store()
    pool = multiprocessing.get_context("spawn").Pool(2)

    # ---------------------------------------------------------------- the flat
    rng = np.random.default_rng(41)
    log = s.write_log(P, F, s.EXPERT_WAY, 200, rng)
    q, count = s.learn_from_log(log, 20)
    untried = count == 0
    ok = untried.any(1).all() and (q[untried] == 20).all() and abs(q[0, 1] - 17) < 1e-9 and q[~untried].max() < 20
    check("correctness", "by hand", ok, f"{int(untried.sum())} untried pairs, value of down in A {q[0, 1]:.4f}, largest tried value {q[count > 0].max():.3f}")

    worst, tried = 0.0, []
    for _ in range(60):
        policy = rng.dirichlet(np.full(4, 0.3), size=8)
        some = s.write_log(P, F, policy, int(rng.integers(1, 40)), rng)
        first = rng.uniform(-20, 20)
        q, n = s.learn_from_log(some, first)
        pay, step = np.full((8, 4), first), np.zeros((8, 4, 8))
        for a, b in itertools.product(range(8), range(4)):
            rows = [row for row in some if row[0] == a and row[1] == b]
            if rows:
                pay[a, b] = sum(row[2] for row in rows) / len(rows)
                for row in rows:
                    if row[3] >= 0:
                        step[a, b, row[3]] += 1 / len(rows)
        worst = max(worst, np.abs(q - try_policies(step, pay)).max())
        tried.append(int((n > 0).sum()))
    check("correctness", "table", worst < 1e-9, f"largest difference {worst:.0e}; logs with {min(tried)} to {max(tried)} of 32 pairs")

    chance = lambda P, F: sum(np.log(s.EXPERT_WAY[a, b] * (P[a, b, to] if to >= 0 else F[a, b, list(s.POINTS).index(r)])) for a, b, r, to in log)
    worlds = []
    for end in (3, 2):                                    # behind the flap: the charger or the stairs
        P2, F2 = P.copy(), F.copy()
        P2[0, 2], F2[0, 2] = 0, np.eye(4)[end]
        worlds.append((P2, F2, s.worth(P2, F2, s.greedy(try_policies(P2, F2 @ s.POINTS)))))
    same = abs(chance(*worlds[0][:2]) - chance(*worlds[1][:2]))
    policies = [rng.dirichlet(np.full(4, rng.choice([0.05, 0.3, 1.0])), size=8) for _ in range(300 if smoke else 3000)]
    for push in np.linspace(0, 1, 101):
        policies.append(np.vstack([(1 - push) * s.EXPERT_WAY[0] + push * np.eye(4)[2], s.EXPERT_WAY[1:]]))
    larger = [max(v - s.worth(p, f, policy) for p, f, v in worlds) for policy in policies]
    sums = min(sum(v - s.worth(p, f, policy) for p, f, v in worlds) for policy in policies)
    bound = (10 - BEST) / 2
    check("correctness", "two worlds", same < 1e-12 and abs(worlds[0][2] - 10) < 1e-9 and abs(worlds[1][2] - BEST) < 1e-9 and min(larger) >= bound and sums >= 2 * bound - 1e-9,
          f"best {worlds[0][2]:.3f} and {worlds[1][2]:.3f}; bound {bound:.3f}; smallest larger loss of {len(policies)} policies {min(larger):.3f}; smallest sum {sums:.3f}")
    results["two worlds"] = [bound, min(larger)]

    wanted, cover = s.visits(P, s.EXPERT_WAY), {}
    counted = {}
    for name, policy in drivers.items():
        d = s.visits(P, policy)
        used = wanted > 0
        cover[name] = float((wanted[used] / wanted.sum() / (d[used] / d.sum())).max())
        shares = np.zeros((8, 4))                         # count, with every step weighted by its discount
        where, weight = np.zeros(20_000 if smoke else 200_000, int), 1.0
        while weight > 1e-5 and (where >= 0).any():
            alive = where[where >= 0]
            act = (rng.random(len(alive))[:, None] > policy[alive].cumsum(1)).sum(1).clip(0, 3)
            np.add.at(shares, (alive, act), weight)
            to = np.concatenate([P[alive, act], F[alive, act, 1:].sum(1, keepdims=True)], axis=1)
            new = (rng.random(len(alive))[:, None] > to.cumsum(1)).sum(1).clip(0, 8)
            where, weight = np.where(new == 8, -1, new), weight * s.GAMMA
        counted[name] = float((wanted[used] / wanted.sum() / (shares[used] / shares.sum())).max())
    check("correctness", "coverage", all(abs(cover[k] / counted[k] - 1) < (0.1 if smoke else 0.03) for k in cover), f"equations {({k: round(v, 3) for k, v in cover.items()})}, counted {({k: round(v, 3) for k, v in counted.items()})}")
    results["coverage"] = cover
    results["worth"] = {k: s.worth(P, F, v) for k, v in drivers.items()}

    flats, culprits = zip(*pool.map(flat_job, range(REPEATS), chunksize=1))
    culprits = sorted(c for c in culprits if c)
    print(f"      careless expert, 30 runs: {len(culprits)} logs lose more than 0.5 points; the costliest action has one record in {sum(n == 1 for _, n in culprits)}, at most two in {sum(n <= 2 for _, n in culprits)}:", culprits)
    results["culprits"] = culprits
    table = {k: [float(np.nanmean([f[k] for f in flats])), float(np.nanstd([f[k] for f in flats]) / REPEATS ** 0.5)] for k in flats[0]}
    results["flat"] = table
    for k, (mean, error) in table.items():
        print(f"      points lost, {k}: {mean:.3f} ± {error:.3f}")

    # ---------------------------------------------------------------- the notebook
    books = 20_000 if smoke else 1_000_000
    promised, got, top, few = notebook(rng, books, 0)
    z = np.linspace(-15, 25, 8001)                        # the largest of eight normal averages, by integration
    spread = np.sqrt(1 + 4 / np.array([1, 2, 3, 5, 10, 20, 40, 80]))
    from math import erf
    below = np.array([[0.5 * (1 + erf((x - 5) / sd / 2 ** 0.5)) for x in z] for sd in spread])
    density = np.exp(-0.5 * ((z - 5) / spread[:, None]) ** 2) / spread[:, None] / (2 * np.pi) ** 0.5
    each = np.array([density[i] * np.prod(np.delete(below, i, 0), axis=0) for i in range(8)])
    dz = z[1] - z[0]
    want = (each * z).sum() * dz, sum((each[i] * (5 + (z - 5) / spread[i] ** 2)).sum() for i in range(8)) * dz
    check("correctness", "notebook", abs(promised - want[0]) < 6 / books ** 0.5 and abs(got - want[1]) < 6 / books ** 0.5, f"promised {promised:.3f}, true {got:.3f}; integrals {want[0]:.3f}, {want[1]:.3f}; the best café {top:.3f}; share of picks with at most 3 visits {few:.3f}")
    careful = {w: [float(v) for v in notebook(rng, books, w)] for w in (0.5, 1, 1.5, 2)}
    results["notebook"] = {"0": [float(v) for v in (promised, got, top, few)], **{str(k): v for k, v in careful.items()}}
    print("      careful rules, promised (average), true:", {k: np.round(v, 2).tolist() for k, v in careful.items()})

    # ---------------------------------------------------------------- the pendulum
    import gymnasium
    env, far = gymnasium.make("Pendulum-v1").unwrapped, 0.0
    for _ in range(20):
        env.reset(seed=int(rng.integers(1 << 30)))
        env.state = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(-1, 1)])
        angle, speed = env.state
        for _ in range(100):
            torque = rng.uniform(-2.5, 2.5)
            seen, reward, *_ = env.step(np.array([torque]))
            angle, speed, own = s.swing(angle, speed, torque)
            look = s.see(np.array(angle), np.array(speed)) * [1, 1, 8]
            far = max(far, abs(reward - own), np.abs(seen - look).max())
    check("correctness", "swing", far < 1e-5, f"largest difference {far:.0e}")

    V = s.plan(300)
    runs = 2000 if smoke else 20_000
    best = lambda V: lambda a, w: s.TORQUES[s.ahead(V, a, w, s.TORQUES).argmax(1)]
    total, discounted = s.returns(best(V), runs, 5)
    start = np.random.default_rng(5)
    angle, speed = start.uniform(-np.pi, np.pi, runs), start.uniform(-1, 1, runs)
    told = s.between(V, angle, speed).mean()
    fine_angle, fine_speed = np.meshgrid(np.linspace(-np.pi, np.pi, 241)[:-1], np.linspace(-8, 8, 161), indexing="ij")
    fine = np.zeros_like(fine_angle)
    for _ in range(300):
        fine = s.ahead(fine, fine_angle, fine_speed, s.TORQUES).max(axis=2)
    better, better_discounted = s.returns(best(fine), 2000, 5)
    coarse, coarse_discounted = s.returns(best(V), 2000, 5)
    check("correctness", "planner", abs(told / discounted.mean() - 1) < 0.01 and better_discounted.mean() < coarse_discounted.mean() * 0.99,
          f"table {told:.2f}, own runs {discounted.mean():.2f}; discounted on the same 2000 starts {coarse_discounted.mean():.2f}, with the finer table {better_discounted.mean():.2f}")
    chosen = np.random.default_rng(6)
    chance_total = s.returns(lambda a, w: s.TORQUES[chosen.integers(5, size=len(a))], runs, 5)[0]
    error = [x.std() / runs ** 0.5 for x in (chance_total, total)]
    check("correctness", "ends", abs(chance_total.mean() - s.RANDOM) < 4 * error[0] + 0.5 and abs(total.mean() - s.EXPERT) < 4 * error[1] + 0.5,
          f"random {chance_total.mean():.1f} ± {error[0]:.1f}, expert {total.mean():.1f} ± {error[1]:.1f}")

    faults = []
    for quality in ("random", "medium", "expert", "mixed"):
        a, b, c = (s.make_data(quality, 4000, seed) for seed in (3, 3, 4))
        if any((a[k] != b[k]).any() for k in a) or (a["angle"] == c["angle"]).all():
            faults.append(f"{quality}: seed")
        new, fast, reward = s.swing(a["angle"], a["speed"], s.TORQUES[a["action"]])
        if max(np.abs(new - a["new_angle"]).max(), np.abs(fast - a["new_speed"]).max(), np.abs(reward - a["reward"]).max()) > 1e-12 or any(len(v) != 4000 for v in a.values()):
            faults.append(f"{quality}: rows")
        go = ~a["last"][:-1]
        if (a["next_action"][:-1][go] != a["action"][1:][go]).any() or np.abs(a["new_angle"][:-1][go] - a["angle"][1:][go]).max() > 0 or a["last"].sum() != 20 or len(set(a["run"])) != 20:
            faults.append(f"{quality}: order")
        smooth = s.make_data(quality, 4000, 3, torques=None)
        if np.abs(smooth["torque"]).max() > 2 or len(set(smooth["torque"])) < 1000:
            faults.append(f"{quality}: torques")
    a = s.make_data("expert", 40_000, 3)
    off = (s.ahead(s.plan(300), a["angle"], a["speed"], s.TORQUES).argmax(1) != a["action"]).mean()
    check("correctness", "logs", not faults and abs(off - 0.04) < 4 * (0.04 * 0.96 / 40_000) ** 0.5, f"faults {faults}; choices that are not the best {off:.4f}, expected 0.05 * 4 / 5 = 0.04")

    jobs = [(name, target, seed) for seed in SEEDS for name in ("random", "medium", "expert", "mixed") for target in ("max", "next", "copy")]
    jobs += [(name, "max", seed) for seed in SEEDS for name in ("expert + random", "expert x5")]
    jobs += [(f"{name}, longer", "max", seed) for seed in SEEDS[:3] for name in ("random", "expert")]      # three times as many updates
    found = {}
    for k, (key, out) in enumerate(pool.imap(pendulum_job, jobs)):
        found.setdefault(key, []).append(out)
    pool.close()
    results["pendulum"] = found
    mean = {k: {m: round(float(np.mean([r[m] for r in v])), 2) for m in v[0] if m != "curve"} for k, v in found.items()}
    for k, v in found.items():
        print(f"      {k}: scores {[round(r['score']) for r in v]}", mean[k])
    results["mean"] = mean

    # ---------------------------------------------------------------- the rest
    page_check()
    m = {k: v["score"] for k, v in mean.items()}
    if not smoke:                                         # the predictions are about full runs
        check("prediction", "P1", m["random max"] - m["expert max"] >= 50, f"{m['random max']:.0f} and {m['expert max']:.0f}")
        check("prediction", "P2", m["expert + random max"] > 80, f"{m['expert + random max']:.0f}")
        check("prediction", "P3", m["expert x5 max"] < 50, f"{m['expert x5 max']:.0f}")
        check("prediction", "P4", m["mixed copy"] > 80 and m["mixed max"] < 50, f"{m['mixed copy']:.0f} and {m['mixed max']:.0f}")
        check("prediction", "P6", mean["expert next"]["tied"] > 90, f"{mean['expert next']['tied']:.0f} instead of {m['expert next']:.0f}")
        check("prediction", "P5", table["careless 100 5 records"][0] < 0.3, f"{table['careless 100 5 records'][0]:.2f} instead of {table['careless 100'][0]:.2f}")

    # ---------------------------------------------------------------- data for the page
    page = {"map": s.MAP, "rooms": rooms, "moves": moves, "logs": {}}
    for name, policy in drivers.items():
        log = s.write_log(P, F, policy, 200, np.random.default_rng(41))
        count = s.learn_from_log(log, 0, rounds=1)[1]
        rows = []
        for first in range(-20, 21, 2):
            q = s.learn_from_log(log, first)[0]
            rows.append([first, [moves[a] for a in q.argmax(1)], round(float(q[0].max()), 2), round(s.worth(P, F, s.greedy(q)), 2), [bool(count[i, a] == 0) for i, a in enumerate(q.argmax(1))]])
        page["logs"][name] = {"tried": int((count > 0).sum()), "driver": round(results["worth"][name], 2), "rows": rows}
    (here / "data").mkdir(exist_ok=True)
    if not smoke:
        (here / "data/offline.json").write_text(json.dumps(page, separators=(",", ":")))

    store()
