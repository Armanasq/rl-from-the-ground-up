"""Checks of chapter 42.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  by hand    the example with two actions (1.1125, 1.55, average 1.331 against 1.5), the term of CQL for q = (1, 2, 3), the allowed actions of a small copy
  settle     at the solution the slope of the loss is zero, by automatic differentiation of the loss written in PyTorch, 300 random rows; two actions
             of equal worth with shares 0.9 and 0.1, by bisection; two actions change places at the caution given by the formula of the text
  table      learning with a share rule ends at the best values of the MDP that the log describes and that has only the allowed actions; solved by
             trying policies, 60 random logs
  bound      2000 random policies, shares and strengths in the flat with exact chances: the promised value of every room is below the true one, by
             strength times discounted visits times the distance of policy and driver, computed from the visits
  soft       when CQL learns and its policy is the softmax of its own values, the promise is below the truth in every room
  same       with both rules switched off, learn() gives the network of chapter 41 with target "max", number for number
  side by side  runs.py trains the same networks as learn(), and judges them as returns() of chapter 41 does
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 after a pilot with the logs 101 to 103, which later served to choose the settings, and before any training
             with the logs 1 to 10. P1 and P2 repeat what the pilot showed. P3 and P4 had no pilot. In the pilot the scores of three trainings had a
             standard deviation of at most 5 points in most cases, and up to 28 on the log "expert + random". With 10 trainings, differences of
             6 points can be seen in the first case and of 35 in the second
  P1         BCQ scores at least 10 points more than the copy on the medium and on the mixed log, and at most 5 less on the expert's log
  P2         on the random log, CQL with alpha = 3 scores at least 30 points less than with alpha = 0.3
  P3         after three times as many updates, BCQ and CQL are within 10 points of their earlier score on every log
  P4         with logs of 10 runs, BCQ still scores at least 10 points more than the copy on the mixed log
             The step sizes tried for Q-learning and for the copy were 0.0001 to 0.01 in the first full run. Q-learning did best at 0.01, the end of
             the list, so 0.0001 was replaced by 0.03 and everything was run again. The predictions were not changed
             python validate.py --text  compares the page with the stored results and runs nothing else
"""
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import torch

import exercise
import runs
import scratch as s
import solutions

torch.set_num_threads(1)
smoke, here, began = "--smoke" in sys.argv, Path(__file__).parent, time.time()
UPDATES, SIZE, REPEATS, SEEDS, TRIAL = (200, 4000, 4, range(1, 3), (101,)) if smoke else (6000, 20_000, 100, range(1, 11), (101, 102, 103))
KEEPS, ALPHAS = (0, 0.05, 0.1, 0.2, 0.4, 0.7, 1), (0.01, 0.03, 0.1, 0.3, 1, 3, 10)      # in the flat
RATES = (0.0003, 0.001, 0.003, 0.01, 0.03)
GRID = {"Q-learning": [(0, 0, r) for r in RATES], "copy": [(1, 0, r) for r in RATES], "BCQ": [(k, 0, 0.001) for k in (0.01, 0.03, 0.1, 0.3, 0.6)], "CQL": [(0, a, 0.001) for a in (0.03, 0.1, 0.3, 1, 3)]}
results = {"seeds": len(SEEDS), "checks": []}


def check(kind, name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {kind}  {name}: {detail}", flush=True)
    results["checks"].append({"id": f"42-{name}", "kind": kind, "pass": bool(ok), "detail": detail})


P, F = s.tables(s.Grid(s.MAP))
R = F @ s.POINTS
rooms, moves = list(s.Grid(s.MAP).rooms), list(s.MOVES)
HABIT = np.eye(4)[[moves.index(m) for m in "right right right down down right right right".split()]]      # to the socket
drivers = {"careless": 0.9 * s.EXPERT_WAY + 0.1 / 4, "random": np.full((8, 4), 0.25), "habit": 0.9 * HABIT + 0.1 / 4}
best_policy = s.EXPERT_WAY
BEST = s.worth(P, F, best_policy)
lost = lambda q: float(BEST - s.worth(P, F, s.greedy(q)))


def exact(policy, pay=R):
    """The values of all pairs of a policy, one linear equation per room."""
    v = np.linalg.solve(np.eye(8) - s.GAMMA * np.einsum("sa,sat->st", policy, P), (policy * pay).sum(1))
    return pay + s.GAMMA * P @ v


def try_policies(step, pay, allowed, gamma=s.GAMMA):
    """The best values with the allowed actions, by solving the equations of a policy and changing it until nothing is better."""
    rows, choice = np.arange(len(pay)), allowed.argmax(1)
    while True:
        v = np.linalg.solve(np.eye(len(pay)) - gamma * step[rows, choice], pay[rows, choice])
        q = np.where(allowed, pay + gamma * step @ v, -np.inf)
        better = np.where(q.max(1) > q[rows, choice] + 1e-10, q.argmax(1), choice)
        if (better == choice).all():
            return q
        choice = better


def flat_job(rep):
    """Points lost with every setting, for logs of three drivers."""
    out = {}
    for d, (name, sizes) in enumerate((("careless", (30, 300)), ("random", (10, 100)))):
        for n in sizes:
            log = s.write_log(P, F, drivers[name], n, np.random.default_rng([42, rep, d, n]))
            numbers = s.describe(log)
            for keep in KEEPS:
                out[f"{name} {n} keep {keep}"] = lost(s.stay_near(log, keep))
            for alpha in ALPHAS:
                out[f"{name} {n} alpha {alpha}"] = lost(s.push_down(*numbers, alpha))
    log = s.write_log(P, F, drivers["habit"], 100 if smoke else 3000, np.random.default_rng([42, rep, 9]))
    ends = np.cumsum([i + 1 < len(log) and log[i][3] == -1 or i + 1 == len(log) for i in range(len(log))])
    for n in (30, 100) if smoke else (30, 100, 300, 1000, 3000):
        part = [row for row, k in zip(log, np.concatenate([[0], ends[:-1]])) if k < n]
        numbers = s.describe(part)
        enough = [row for row in part if numbers[0][row[0], row[1]] >= 5]
        out |= {f"habit {n} keep 0": lost(s.stay_near(part, 0)), f"habit {n} keep 0.2": lost(s.stay_near(part, 0.2)), f"habit {n} alpha 0.3": lost(s.push_down(*numbers, 0.3)), f"habit {n} 5 records": lost(s.stay_near(enough, 0))}
    return out


def page_check():
    """The solutions, and the numbers of the page."""
    problems = exercise.grade(solutions)
    check("correctness", "solutions", not problems and len(exercise.grade(exercise)) == 8, f"problems found: {problems}")
    if smoke:
        return
    text = " ".join((here / "index.qmd").read_text().split()) if (here / "index.qmd").exists() else ""
    missing = [words for words in sentences(results) if words not in text]
    check("correctness", "text", not missing, f"{len(sentences(results))} pieces of the text built from the results, not on the page: {missing}")


def sentences(r):
    """Pieces of the text with their numbers filled in from the results."""
    def n(value, digits=0):
        text = f"{value:.{digits}f}"
        return "0" if float(text) == 0 and digits == 0 else text.replace("-", "−")

    flat, prom, exact = {k: v[0] for k, v in r["flat"].items()}, r["promised"], r["exact promise"]
    key = lambda method, log=None: " ".join(map(str, (r["without"][log] if log else r["chosen"])[method]))
    mean = lambda rows, m="score": float(np.mean([x[m] for x in rows]))
    error = lambda rows: float(np.std([x["score"] for x in rows], ddof=1) / len(rows) ** 0.5)
    at = lambda log, setting: r["scores"][log][setting]
    logs = runs.LOGS
    out = [f"loses {n(flat['careless 30 keep 0'], 2)} points per run if everything counts, {n(flat['careless 30 keep 0.05'], 2)} with a share of 0.05 and {n(flat['careless 30 keep 0.1'], 2)} with 0.1",
           f"it loses {n(flat['random 10 keep 0'], 2)} points if everything counts, and at a share of 1 it loses {n(flat['random 10 keep 1'], 2)}",
           f"loses {n(flat['habit 3000 keep 0.2'], 2)} against the best policy", f"which is worth {n(s.worth(P, F, HABIT), 2)}",
           f"the loss is {n(flat['habit 30 5 records'], 2)} with 30 runs, {n(flat['habit 300 5 records'], 2)} with 300 and {n(flat['habit 1000 5 records'], 2)} with 1000",
           f"with a loss of {n(flat['careless 30 alpha 0.3'], 2)} points", f"the table without caution loses {n(flat['random 100 keep 0'], 2)} points, and $\\alpha = 1$ makes it lose {n(flat['random 100 alpha 1'], 2)}",
           f"the loss is {n(flat['habit 3000 alpha 0.3'], 2)} at every length", f"This happened in {r['bound']['pointwise']} of our 2000 cases",
           f"$1.23 - 4.8 \\times 0.081 = {n(r['bound']['alpha 1'][0][0], 2)}$", f"the promise is {n(r['bound']['alpha 1'][1][0], 2)}",
           f"come to rest at {n(r['one room']['equal'][0], 2)} and {n(r['one room']['equal'][1], 2)}", f"changes at $\\alpha = {n(r['one room']['turn'], 2)}$",
           f"the promise is {n(prom['careless 0.3'][0], 2)} for $\\alpha = 0.3$ and {n(prom['careless 10'][0], 2)} for $\\alpha = 10$", f"counting everything lost {n(flat['habit 300 keep 0'], 2)} points"]
    for log in logs:
        cells = [f"{n(mean(at(log, key(m))))} ± {n(error(at(log, key(m))))}" for m in ("Q-learning", "copy", "BCQ", "CQL")]
        out.append(f"| {log} | {n(r['drivers'][log])} | " + " | ".join(cells) + " |")
    score = lambda log, setting: n(mean(at(log, setting)))
    loo = lambda method: ", ".join(score(log, key(method, log)) for log in logs[:-1]) + " and " + score(logs[-1], key(method, logs[-1]))
    out += [f"Q-learning scores {score('expert', '0 0 0.001')} on the expert's log, and with 0.01 it scores {score('expert', '0 0 0.01')}", f"it goes from {score('expert + random', '0 0 0.001')} to {score('expert + random', '0 0 0.01')}",
            f"the scores of BCQ are {loo('BCQ')} in the order of the table, and those of CQL {loo('CQL')}", f"a share of 0.1 gives {score('mixed', '0.1 0 0.001')}, and 0.6 gives {score('mixed', '0.6 0 0.001')}",
            f"its policy scores {n(exact['random 3'][2])}. The network with the same $\\alpha$ scores {score('random', '0 3 0.001')}", f"promises {n(exact['expert 0.3'][0])}, and its policy gets {n(exact['expert 0.3'][1])}",
            f"They promise {n(mean(at('expert', '0 0.3 0.001'), 'promise') - mean(at('expert', '0 0.3 0.001'), 'gets'))} points too much",
            f"In all {sum(mean(at(log, f'0 {a} 0.001'), 'promise') > mean(at(log, f'0 {a} 0.001'), 'gets') for log in logs for a in (0.03, 0.1, 0.3, 1, 3))} combinations of a log",
            f"by at most {n(max(abs(mean(r['longer'][log][m]) - mean(at(log, key(m))[:5])) for log in logs for m in ('BCQ', 'CQL')))} points",
            "Q-learning scores {}, BCQ {} and CQL {}, with a scatter".format(*(n(mean(r["short"]["random"][m])) for m in ("Q-learning", "BCQ", "CQL"))),
            f"promised {max(x['promise'] for x in r['longer']['expert']['Q-learning']):,.0f} points", f"and it was {n(mean(r['short']['mixed']['BCQ']) - mean(r['short']['mixed']['copy']), 1)}.",
            f"{n(100 * mean(at('medium', key('Q-learning')), 'strange'))} % of the steps of this Q-learner", f"BCQ is {n(mean(at(logs[-1], key('copy'))) - mean(at(logs[-1], key('BCQ'))))} points behind it",
            f"differ from each other by at most {n(max(abs(mean(at(log, key('BCQ'))) - mean(at(log, key('CQL')))) for log in logs))} points",
            f"The copy of the mixed log scores {n(mean(r['short']['mixed']['copy']))} and BCQ {n(mean(r['short']['mixed']['BCQ']))}"]
    return out


def exact_promise(driver, alpha):
    """What CQL ends at for the pendulum with exact chances, on the grid of plan() of chapter 41: its promise for the starts of the test
    runs, what its policy gets there, and the score of the policy."""
    ahead, between, plan = (s.before[k] for k in ("ahead", "between", "plan"))
    angle, speed = np.meshgrid(np.linspace(-np.pi, np.pi, 121)[:-1], np.linspace(-8, 8, 81), indexing="ij")
    best = ahead(plan(300), angle, speed, s.TORQUES).argmax(axis=2)
    share = np.full((120, 81, 5), 0.2) if driver == "random" else 0.95 * np.eye(5)[best] + 0.01
    value, q = plan(300) / 10, None
    for _ in range(300):
        q = s.settle(ahead(10 * value, angle, speed, s.TORQUES).reshape(-1, 5) / 10, share.reshape(-1, 5), alpha, q)
        old, value = value, q.max(axis=1).reshape(120, 81)
        if np.abs(value - old).max() < 1e-3:
            break

    def policy(angle, speed):
        i, j = np.round((angle + np.pi) % (2 * np.pi) / (2 * np.pi / 120)).astype(int) % 120, np.round((speed + 8) * 5).astype(int)
        return s.TORQUES[s.settle(ahead(10 * value, angle, speed, s.TORQUES) / 10, share[i, j], alpha).argmax(axis=1)]
    rng = np.random.default_rng(9)
    start = rng.uniform(-np.pi, np.pi, 200), rng.uniform(-1, 1, 200)
    total, discounted = s.returns(policy, 200, 9)
    return [float(10 * between(value, *start).mean()), float(discounted.mean()), float(s.score(total))]


def write_page():
    """The logs of the game, with what the rule does for every share."""
    game = []
    for i, (driver, n) in enumerate((("careless", 30), ("random", 10), ("habit", 300)) * 5):
        log = s.write_log(P, F, drivers[driver], n, np.random.default_rng([4242, i]))
        rows = []
        for keep in range(11):
            q = s.stay_near(log, keep / 10)
            rows.append([keep / 10, [moves[a] for a in q.argmax(1)], round(float(q[0].max()), 2), round(s.worth(P, F, s.greedy(q)), 2)])
        game.append({"driver": driver, "runs": n, "count": s.describe(log)[0].astype(int).tolist(), "got": round(s.worth(P, F, drivers[driver]), 2), "rows": rows})
    if not smoke:
        (here / "data/caution.json").write_text(json.dumps({"map": s.MAP, "rooms": rooms, "moves": moves, "best": round(BEST, 2), "logs": game}, separators=(",", ":")))


def store():
    results["seconds"] = results.get("seconds") or round(time.time() - began)
    (here / f"results{'.smoke' if smoke else ''}.json").write_text(json.dumps(results, indent=1) + "\n")
    sys.exit(any(c["kind"] == "correctness" and not c["pass"] for c in results["checks"]))


if __name__ == "__main__":
    if "--text" in sys.argv:
        results = json.loads((here / "results.json").read_text())
        results["checks"] = [c for c in results["checks"] if c["id"] not in ("42-solutions", "42-text")]
        page_check()
        write_page()
        store()
    pool = multiprocessing.get_context("spawn").Pool(1)          # the trainings are the second process
    flats = pool.map_async(flat_job, range(REPEATS), chunksize=1)
    rng = np.random.default_rng(42)

    # ---------------------------------------------------------------- one room
    one = lambda x: np.array([x], float)
    q = s.judge_with_penalty(np.zeros((1, 2, 1)), one([1, 2]), one([0.5, 0.5]), one([0.8, 0.2]), 0.3)[0]
    term = float(s.cql_term(torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([[0]])))
    logits = torch.log(torch.tensor([[0.72, 0.24, 0.036, 0.004]]))
    marks = [s.tried(lambda x: x, logits, keep)[0].tolist() for keep in (0, 0.01, 0.3, 0.4, 1)]
    ok = np.allclose(q, [1.1125, 1.55]) and abs(1.5 - q.mean() - 0.16875) < 1e-12 and abs(term - (np.log(np.exp(1) + np.exp(2) + np.exp(3)) - 1)) < 1e-6
    check("correctness", "by hand", ok and [sum(m) for m in marks] == [4, 3, 2, 1, 1], f"values {q.round(4).tolist()}, average {q.mean():.5f}; term of CQL {term:.4f}; allowed actions {[sum(m) for m in marks]}")

    far = 0.0
    for _ in range(300):
        n = int(rng.integers(2, 6))
        share, target, alpha = one(rng.dirichlet(np.ones(n)) * 0.98 + 0.02 / n), one(rng.normal(0, 3, n)), 10 ** rng.uniform(-2, 1)
        z = torch.tensor(s.settle(target, share, alpha), requires_grad=True)
        b, y = torch.tensor(share), torch.tensor(target)
        (alpha * (z.logsumexp(1) - (b * z).sum(1)) + 0.5 * (b * (z - y) ** 2).sum(1)).sum().backward()
        far = max(far, float((z.grad.detach() / b).abs().max()))
    low, high = 0.0, 5.0                                  # d = q1 - q2 with d = p2 / 0.1 - p1 / 0.9
    for _ in range(80):
        d = (low + high) / 2
        p1 = 1 / (1 + np.exp(-d))
        low, high = (d, high) if (1 - p1) / 0.1 - p1 / 0.9 > d else (low, d)
    pair = [-(p1 / 0.9 - 1), -((1 - p1) / 0.1 - 1)]
    own = s.settle(one([0, 0]), one([0.9, 0.1]), 1)[0]
    turn = 3 / (0.5 * (1 / 0.05 - 1 / 0.95))
    sides = [np.diff(s.settle(one([2, 5]), one([0.95, 0.05]), turn + e)[0])[0] for e in (-1e-6, 0, 1e-6)]
    check("correctness", "settle", far < 1e-7 and np.allclose(pair, own, atol=1e-9) and sides[0] > 0 > sides[2] and abs(sides[1]) < 1e-9,
          f"largest slope {far:.0e}; equal actions {own.round(4).tolist()}, by bisection {np.round(pair, 4).tolist()}; places change at {turn:.4f}")
    results["one room"] = {"equal": own.tolist(), "turn": turn}

    # ---------------------------------------------------------------- the flat, the rule
    worst = 0.0
    for _ in range(60):
        log = s.write_log(P, F, rng.dirichlet(np.full(4, 0.5), size=8), int(rng.integers(1, 40)), rng)
        keep = float(rng.choice([0, 0.1, 0.3, 1]))
        q = s.stay_near(log, keep, rounds=400)
        pay, step, allowed = np.full((8, 4), -20.0), np.zeros((8, 4, 8)), np.zeros((8, 4), bool)
        for a in range(8):
            records = [[row for row in log if row[:2] == (a, b)] for b in range(4)]
            for b, some in enumerate(records):
                if some and len(some) >= keep * max(map(len, records)):
                    allowed[a, b], pay[a, b] = True, sum(row[2] for row in some) / len(some)
                    for row in some:
                        if row[3] >= 0:
                            step[a, b, row[3]] += 1 / len(some)
        known = allowed.any(1)
        allowed[~known, 0] = True                         # a room without records is worth -20
        worst = max(worst, np.abs(np.where(allowed, q, 0) - np.where(allowed, try_policies(step, pay, allowed), 0))[known].max())
    check("correctness", "table", worst < 1e-9, f"largest difference {worst:.0e}")

    # ---------------------------------------------------------------- the flat, the bound
    above, wrong, gap_error, pointwise, example = 0, 0, 0.0, 0, None
    for _ in range(200 if smoke else 2000):
        share = rng.dirichlet(np.full(4, rng.choice([0.3, 1, 3])), size=8) * 0.99 + 0.0025
        policy, alpha = rng.dirichlet(np.full(4, rng.choice([0.1, 0.3, 1, 3])), size=8), 10 ** rng.uniform(-2, 1)
        q, true = s.judge_with_penalty(P, R, policy, share, alpha), exact(policy)
        gap = (policy * (true - q)).sum(1)
        stay = np.linalg.inv(np.eye(8) - s.GAMMA * np.einsum("sa,sat->st", policy, P))      # discounted visits from every room
        gap_error = max(gap_error, np.abs(gap - alpha * stay @ ((policy - share) ** 2 / share).sum(1)).max() / alpha)
        above += (gap < -1e-9).any()
        pointwise += (q > true + 1e-9).any()
    share = drivers["random"]
    q, true = s.judge_with_penalty(P, R, best_policy, share, 0.1), exact(best_policy)
    check("correctness", "bound", above == 0 and gap_error < 1e-9, f"rooms with a promise above the truth in {above} cases, formula off by {gap_error:.0e}; single pairs above the truth in {pointwise} cases")
    results["bound"] = {"pointwise": int(pointwise), "expert way, random driver, 0.1": [float(q[0].max()), float((best_policy * q).sum(1)[0]), float(true[0, 1]), float(q[0, 1])]}
    pair = [(float(s.judge_with_penalty(P, R, p, drivers[d], 1)[0] @ p[0]), float(exact(p)[0] @ p[0])) for p, d in ((best_policy, "careless"), (best_policy, "random"))]
    results["bound"]["alpha 1"] = pair
    print("      the expert's way judged from a careless and from a random log, promise and truth:", np.round(pair, 2).tolist())

    promised, softly, bad = {}, 0, 0
    for name in ("careless", "random"):
        for alpha in ALPHAS:
            q = s.push_down(drivers[name], R, P, alpha, rounds=400)
            promised[f"{name} {alpha}"] = [float(q[0].max()), s.worth(P, F, s.greedy(q))]
            value = np.zeros(8)                           # the same learner with a policy that is the softmax of its values
            for _ in range(400):
                q = s.settle(R + s.GAMMA * P @ value, drivers[name], alpha)
                value = (s.softmax(q) * q).sum(1)
            true = (s.softmax(q) * exact(s.softmax(q))).sum(1)
            softly, bad = softly + 1, bad + (value > true + 1e-9).any()
            promised[f"{name} {alpha}"] += [float(value[0]), float(true[0])]
    check("correctness", "soft", bad == 0, f"{softly} cases, promise above the truth in {bad}")
    results["promised"] = promised
    print("      greedy promise, truth, softmax promise, truth:", {k: np.round(v, 2).tolist() for k, v in promised.items()})

    if not smoke:                                         # no prediction: it was looked at after the first full run, to find out why the networks promise too much
        results["exact promise"] = {f"{driver} {alpha}": exact_promise(driver, alpha) for driver, alpha in (("random", 0.3), ("random", 3), ("expert", 0.3), ("expert", 3))}
        print("      pendulum with exact chances, promise, truth, score:", {k: np.round(v, 1).tolist() for k, v in results["exact promise"].items()})

    # ---------------------------------------------------------------- networks: the same learner twice
    log = runs.make_log("medium", 1, 4000)
    old, (new, _) = s.before["learn"](log, "max", 3, 60), s.learn(log, 3, steps=60)
    check("correctness", "same", all(torch.equal(a, b) for a, b in zip(old.parameters(), new.parameters())), "all weights equal after 60 updates")
    jobs, faults, scores = [("log", 4, 0.3, 0.0, 0.001), ("log", 5, 0.0, 0.3, 0.001), ("log", 6, 1.0, 0.0, 0.003)], [], []
    weights = runs.train(jobs, 60, {"log": log})[60]
    for i, (_, seed, keep, alpha, rate) in enumerate(jobs):
        nets = s.learn(log, seed, keep, alpha, 60, rate)
        with torch.no_grad():
            faults.append(max(float((a[i].cpu() - b).abs().max()) for many, net in zip(weights, nets) for a, b in zip(many, net.parameters())))
        scores.append(abs(runs.judge(jobs, weights)[i]["score"] - s.score(s.returns(s.careful_driver(*nets, keep), 200, 9)[0])))
    check("correctness", "side by side", max(faults) < 1e-4 and max(scores) < 0.5, f"largest difference of a weight {max(faults):.0e}, of a score {max(scores):.0e}")

    # ---------------------------------------------------------------- the pendulum: choosing the settings
    logs = runs.LOGS[:2] if smoke else runs.LOGS
    trial = [((log, seed), seed, *setting) for log in logs for method in GRID for setting in GRID[method] for seed in TRIAL]
    found = iter(runs.train_and_judge(trial, UPDATES, SIZE)[UPDATES])
    tried = {log: {method: [float(np.mean([next(found)["score"] for _ in TRIAL])) for _ in GRID[method]] for method in GRID} for log in logs}
    pick = lambda method, names: GRID[method][int(np.argmax(np.mean([tried[log][method] for log in names], axis=0)))]
    chosen = {method: pick(method, logs) for method in GRID}
    without = {log: {method: pick(method, [other for other in logs if other != log]) for method in GRID} for log in logs}
    results |= {"tried": tried, "chosen": chosen, "without": without, "grid": GRID}
    print("      chosen (keep, alpha, step size):", chosen, "\n      chosen on the other logs:", without)
    for log in logs:
        print(f"      {log}:", {k: np.round(v).astype(int).tolist() for k, v in tried[log].items()})

    # ---------------------------------------------------------------- the pendulum: the comparison
    settings = sorted({(0, 0, 0.001), (1, 0, 0.001), *GRID["BCQ"], *GRID["CQL"], *chosen.values(), *(x for one in without.values() for x in one.values())})
    name = lambda setting: " ".join(map(str, setting))
    jobs = [((log, seed), seed, *setting) for log in logs for setting in settings for seed in SEEDS]
    found = iter(runs.train_and_judge(jobs, UPDATES, SIZE)[UPDATES])
    results["scores"] = {log: {name(setting): [next(found) for _ in SEEDS] for setting in settings} for log in logs}
    some = SEEDS[:5]
    jobs = [((log, seed), seed, *chosen[method]) for log in logs for method in ("Q-learning", "BCQ", "CQL") for seed in some]
    found = iter(runs.train_and_judge(jobs, 3 * UPDATES, SIZE)[3 * UPDATES])
    results["longer"] = {log: {method: [next(found) for _ in some] for method in ("Q-learning", "BCQ", "CQL")} for log in logs}
    jobs = [((log, seed), seed, *chosen[method]) for log in logs for method in GRID for seed in SEEDS]
    found = iter(runs.train_and_judge(jobs, UPDATES, 2000)[UPDATES])
    results["short"] = {log: {method: [next(found) for _ in SEEDS] for method in GRID} for log in logs}
    results["drivers"] = {log: float(np.mean([s.score(runs.make_log(log, seed, SIZE)["reward"].reshape(-1, s.LENGTH).sum(1)) for seed in SEEDS])) for log in logs}

    mean = lambda rows, m="score": float(np.mean([r[m] for r in rows]))
    error = lambda rows, m="score": float(np.std([r[m] for r in rows], ddof=1) / len(rows) ** 0.5)
    show = lambda rows: f"{mean(rows):.0f}±{error(rows):.0f} (promise {mean(rows, 'promise') - mean(rows, 'gets'):+.0f}, strange {100 * mean(rows, 'strange'):.0f} %)"
    for log in logs:
        for key, rows in results["scores"][log].items():
            print(f"      {log}, keep alpha rate {key}: {show(rows)}")
        for part in ("longer", "short"):
            print(f"      {log}, {part}:", {k: show(v) for k, v in results[part][log].items()})
    m = {log: {method: mean(results["scores"][log][name(chosen[method])]) for method in GRID} for log in logs}

    flats = flats.get()
    pool.close()
    results["flat"] = {k: [float(np.mean([f[k] for f in flats])), float(np.std([f[k] for f in flats]) / REPEATS ** 0.5)] for k in flats[0]}
    for k, (a, b) in results["flat"].items():
        print(f"      points lost, {k}: {a:.2f} ± {b:.2f}")

    # ---------------------------------------------------------------- the rest
    if not smoke:                                         # the predictions are about full runs
        ahead = {log: m[log]["BCQ"] - m[log]["copy"] for log in logs}
        check("prediction", "P1", ahead["medium"] >= 10 and ahead["mixed"] >= 10 and ahead["expert"] >= -5, f"{({k: round(v) for k, v in ahead.items()})}")
        two = [mean(results["scores"]["random"][name((0, a, 0.001))]) for a in (0.3, 3)]
        check("prediction", "P2", two[0] - two[1] >= 30, f"{two[0]:.0f} and {two[1]:.0f}")
        moved = {f"{log} {k}": mean(results["longer"][log][k]) - mean(results["scores"][log][name(chosen[k])][:len(some)]) for log in logs for k in ("BCQ", "CQL")}
        check("prediction", "P3", max(map(abs, moved.values())) <= 10, f"{({k: round(v) for k, v in moved.items()})}")
        short = results["short"]["mixed"]
        check("prediction", "P4", mean(short["BCQ"]) - mean(short["copy"]) >= 10, f"{mean(short['BCQ']):.0f} and {mean(short['copy']):.0f}")

    write_page()
    page_check()
    store()
