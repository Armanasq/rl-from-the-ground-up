"""Checks of chapter 43.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  by hand    one state (0, 1, 1.6), expectiles of two values, the lucky sample (4.5 against an average of 0.1), the weights of the copy
  expectile  300 random rows against the minimum of the asymmetric squared loss, found by golden-section search
  table      60 random logs: with tau = 0.5 the values are those of the driver in the world of the log, by linear equations; with tau close to 1 they
             are those of stay_near() of chapter 42; in between they rise with tau
  copy       the weighted copy has the largest value of "average q minus distance to the driver / beta" among 2000 random policies, and this value is
             ln(average of exp(beta q)) / beta
  better     in the flat with exact chances, a copy weighted with the driver's own values is never worse than the driver, in any room, 500 drivers
  slope      the derivative of the critic with respect to the action that the actor's step uses, by differences
  side by side  runs.py trains the same networks as learn(), for all five learners, and judges them as returns() of chapter 41 does
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 before any training with the logs 1 to 10, after a pilot with one setting per learner and the logs 101 to 103,
             which later served to choose the settings. In the pilot the scores of three trainings had a standard deviation of at most 3 points in most
             cases, about 10 to 30 for plain TD3 and for IQL on the log "expert + random", and for TD3+BC on the expert's log. With 10 trainings,
             differences of 4 points can be seen in the first case and of 35 in the last. P1, P2 and P5 repeat what the pilot showed, P4 is about 100
             logs after a look at four. P3 had no pilot
  P1         plain TD3 scores below 50 on the medium, the expert's and the mixed log
  P2         IQL scores at least 5 points more than the copy on the random, medium and mixed log, and at most 5 less on the expert's
  P3         with logs of 10 runs, IQL scores at least 10 points more than the copy on the mixed log
  P4         in the flat with 30 runs of the careless expert and tau = 0.99, the best logged action loses at least 1 point, a copy with b = 1 at most 0.3
  P5         taking the best of five looks at each training, in place of the last, raises the average score of IQL over the five logs by at least 2 points
             python validate.py --text  compares the page with the stored results and runs nothing else
"""
import json
import multiprocessing
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import exercise
import runs
import scratch as s
import solutions

torch.set_num_threads(1)
smoke, here, began = "--smoke" in sys.argv, Path(__file__).parent, time.time()
UPDATES, SIZE, REPEATS, SEEDS, TRIAL = (200, 4000, 4, range(1, 3), (101,)) if smoke else (6000, 20_000, 100, range(1, 11), (101, 102, 103))
LOOKS = (100,) if smoke else (4000, 4500, 5000, 5500)
TAUS, BETAS = (0.5, 0.7, 0.9, 0.99), (0.3, 1, 3, 10)                                    # in the flat
RATES = (0.0001, 0.0003, 0.001, 0.003, 0.01)
GRID = {"TD3": [("td3", 1, 0.7, r) for r in RATES], "copy": [("copy", 0, 0.7, r) for r in RATES], "TD3+BC": [("td3+bc", a, 0.7, 0.001) for a in (1, 2.5, 5, 10, 25)],
        "AWAC": [("awac", b, 0.7, 0.001) for b in (1, 3, 10, 30, 100)], "IQL": [("iql", b, t, 0.001) for t, b in ((0.5, 10), (0.7, 3), (0.7, 10), (0.9, 3), (0.9, 10))]}
results = {"seeds": len(SEEDS), "checks": []}


@contextmanager
def twice_the_digits():
    """Double precision. What is left in single precision is rounding, and it depends on the processor."""
    with mock.patch.object(np, "float32", np.float64), mock.patch.object(torch.Tensor, "float", torch.Tensor.double):
        torch.set_default_dtype(torch.float64)
        try:
            yield
        finally:
            torch.set_default_dtype(torch.float32)


def check(kind, name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {kind}  {name}: {detail}", flush=True)
    results["checks"].append({"id": f"43-{name}", "kind": kind, "pass": bool(ok), "detail": detail})


P, F = s.tables(s.Grid(s.MAP))
R = F @ s.POINTS
rooms, moves = list(s.Grid(s.MAP).rooms), list(s.MOVES)
HABIT = np.eye(4)[[moves.index(m) for m in "right right right down down right right right".split()]]      # to the socket
drivers = {"careless": 0.9 * s.EXPERT_WAY + 0.1 / 4, "random": np.full((8, 4), 0.25), "habit": 0.9 * HABIT + 0.1 / 4}
BEST = s.worth(P, F, s.EXPERT_WAY)


def values_of(policy, pay=R, step=P, end=None):
    """The values of all pairs of a policy, one linear equation per room."""
    v = np.linalg.solve(np.eye(8) - s.GAMMA * np.einsum("sa,sat->st", policy, step), (policy * pay).sum(1))
    return pay + s.GAMMA * step @ v, v


def golden(loss, low, high):
    g = (5 ** 0.5 - 1) / 2
    for _ in range(80):
        a, b = high - g * (high - low), low + g * (high - low)
        low, high = (low, b) if loss(a) < loss(b) else (a, high)
    return (low + high) / 2


def flat_job(rep):
    """Points lost by the weighted copy and by the best logged action, for every tau and beta."""
    out = {}
    for d, (name, n) in enumerate((("careless", 30), ("random", 10), ("random", 100), ("habit", 300))):
        log = s.write_log(P, F, drivers[name], n, np.random.default_rng([43, rep, d]))
        for tau in TAUS:
            q, value, share = s.implicit(log, tau)
            best = np.eye(4)[np.where(share > 0, q, -np.inf).argmax(1)]
            out[f"{name} {n} {tau} best"] = float(BEST - s.worth(P, F, best))
            for beta in BETAS:
                out[f"{name} {n} {tau} {beta}"] = float(BEST - s.worth(P, F, s.weighted_copy(q, value, share, beta)))
        out[f"{name} {n} log"] = float(BEST - s.worth(P, F, drivers[name]))
    return out


def page_check():
    """The solutions, and the numbers of the page."""
    problems = exercise.grade(solutions)
    check("correctness", "solutions", not problems and len(exercise.grade(exercise)) == 8, f"problems found: {problems}")
    if smoke:
        return
    text = " ".join((here / "index.qmd").read_text().split()) if (here / "index.qmd").exists() else ""
    pieces = sentences(json.loads(json.dumps(results)))              # as read from the file, where pairs are lists
    missing = [words for words in pieces if words not in text]
    check("correctness", "text", not missing, f"{len(pieces)} pieces of the text built from the results, not on the page: {missing}")


def sentences(r):
    """Pieces of the text with their numbers filled in from the results."""
    flat, logs, methods = r["flat"], list(r["scores"]), list(r["chosen"])
    whole = lambda x: f"{x:.0f}".replace("-0", "0").replace("-", "−") if round(x) == 0 else f"{x:.0f}".replace("-", "−")
    name = lambda setting: " ".join(map(str, setting))
    rows = lambda log, setting: r["scores"][log][name(setting)]
    mean = lambda some, m="score": float(np.mean([x[m] for x in some]))
    error = lambda some: float(np.std([x["score"] for x in some], ddof=1) / len(some) ** 0.5)
    last = lambda setting: np.mean([mean(rows(log, setting)) for log in logs])
    best = lambda setting: np.mean([np.mean([max(x["looks"]) for x in rows(log, setting)]) for log in logs])
    off = lambda log, setting: mean(rows(log, setting), "promise") - mean(rows(log, setting), "gets")
    bc = lambda alpha: ("td3+bc", alpha, 0.7, 0.001)
    awac = lambda b: ("awac", b, 0.7, 0.001)
    moment = lambda setting, k: np.mean([x["looks"][k] for x in rows("medium", setting)])
    page = json.loads((here / "data/actors.json").read_text())
    torques = np.array(page["torques"])
    def lost(trust):                              # the rule of the game, as in actors.js
        out = []
        for s in page["states"]:
            critic, truth = np.array(s["critic"]), np.array(s["truth"])
            i = critic.argmax() if trust is None else (trust * critic / 10 / page["size"] - (torques / 2 - s["logged"] / 2) ** 2).argmax()
            out.append(truth.max() - truth[i])
        return np.mean(out)
    c, without = r["chosen"], r["without"]
    facts = [                                     # what the text says without a number
        max(lost(k) for k in np.arange(0.5, 10.5, 0.5)) < 0.005 and max(abs(off(log, c["IQL"])) for log in logs) < 7.5,
        min(v[0] for k, v in flat.items() if k.startswith("habit")) >= 0.655 and [c[m][1:3] for m in ("TD3+BC", "AWAC", "IQL")] == [[2.5, 0.7], [3, 0.7], [10, 0.5]],
        without["expert"]["TD3+BC"][1] == 10 and without["medium"]["AWAC"][1] == 10 and max(mean(rows(log, c["IQL"])) - mean(rows(log, without[log]["IQL"])) for log in logs) < 3.5,
        sum(x["score"] > 99.5 for x in rows("random", c["TD3"])) == 9 and round(min(x["score"] for x in rows("random", c["TD3"]))) == -1 and c["TD3"][3] == 0.01 and c["copy"][3] == 0.0003,
    ]
    table = [f"fact {i} of the text does not hold" for i, holds in enumerate(facts, 1) if not holds] + [f"| {log} | {whole(r['drivers'][log])} | " + " | ".join(f"{whole(mean(rows(log, c[m])))} ± {error(rows(log, c[m])):.0f}" for m in methods) + " |" for log in logs]
    short = [whole(mean(r["short"][log]["IQL"])) for log in logs]
    drivers = {k: v[0] for k, v in flat.items()}
    return table + [
        f"Always repeating the driver loses {lost(0):.2f} points per push", f"At 20 it is {lost(20):.2f} points worse, and the critic's favourite {lost(None):.2f}",
        f"It is worth {r['luck'][0]:.1f}", f"= {r['luck'][1]:.1f} .",
        f"its own way loses {drivers['random 100 log']:.2f} points. With $\\tau = 0.5$ the best logged action loses {drivers['random 100 0.5 best']:.2f}", f"and the loss is {drivers['random 100 0.99 best']:.2f}",
        f"The best logged action loses {drivers['careless 30 0.99 best']:.2f} points for $\\tau = 0.99$", f"A copy with $b = 1$ loses {drivers['careless 30 0.99 1']:.2f}",
        f"where it loses {drivers['random 100 0.99 1']:.2f}, and $b = 10$ is a bad one in the left half with {drivers['careless 30 0.99 10']:.2f}",
        f"In the random log it gets only {whole(mean(rows('random', bc(2.5))))} points", f"With $\\alpha = 25$ it scores {whole(mean(rows('random', bc(25))))} on this log and {whole(mean(rows('expert', bc(25))))} on the expert's",
        f"{last(c['IQL']):.1f} against {last(c['AWAC']):.1f} for AWAC and {last(c['TD3+BC']):.1f} for TD3+BC",
        f"IQL is {mean(rows('medium', c['IQL'])) - mean(rows('medium', c['AWAC'])):.0f} points ahead of AWAC, which is not safe with standard errors of {error(rows('medium', c['IQL'])):.0f} and {error(rows('medium', c['AWAC'])):.0f}",
        f"With $\\tau = 0.9$ the average is {last(('iql', 10, 0.9, 0.001)):.1f}, which we cannot tell from {last(c['IQL']):.1f}", f"TD3 promises {off('expert', c['TD3']):.0f} points more than its actor gets",
        f"scores {whole(mean(rows('expert', bc(10))))} in place of {whole(mean(rows('expert', bc(2.5))))}", f"falls from {whole(mean(rows('medium', awac(3))))} to {whole(mean(rows('medium', awac(10))))}",
        f"IQL scores {', '.join(short[:4])} and {short[4]} in the order of the table", f"On the mixed one the copy gets {whole(mean(r['short']['mixed']['copy']))}",
        f"At update 4500 the averages are {moment(awac(10), 1):.0f} and {moment(awac(3), 1):.0f}, and at 5000 they are {moment(awac(10), 2):.0f} and {moment(awac(3), 2):.0f}", f"at the end the averages are {moment(awac(10), 4):.0f} and {moment(awac(3), 4):.0f}",
        f"AWAC with $b = 10$ has an average of {last(awac(10)):.1f} at the last look and {best(awac(10)):.1f} at the best one. For IQL the numbers are {last(c['IQL']):.1f} and {best(c['IQL']):.1f}",
        f"It added {r['best look']['IQL']:.1f}, so this prediction failed. For TD3 it added {r['best look']['TD3']:.1f}",
    ]


def write_page(steps):
    """For the game: states of the expert's log with the critic of a plain actor-critic, the nearly exact values and the logged torques nearby."""
    ahead, plan = s.before["before"]["ahead"], s.before["before"]["plan"]
    log = runs.make_log("expert", 1, SIZE)
    _, one, two, _ = s.learn(log, "td3", 1, seed=1, steps=steps)
    grid, rng = np.linspace(-2, 2, 41), np.random.default_rng(4343)
    V = plan(300, tuple(np.linspace(-2, 2, 21)))
    x = s.see(log["angle"], log["speed"])
    states = []
    matters = [i for i in rng.permutation(len(x))[:400] if np.ptp(ahead(V, log["angle"][[i]], log["speed"][[i]], grid)) > 3]       # states in which the torque matters
    for i in matters[:12]:
        angle, speed = log["angle"][i], log["speed"][i]
        near = np.argsort(((x - x[i]) ** 2).sum(1))[:12]
        with torch.no_grad():
            q = s.judge(one, torch.tensor(np.tile(x[i], (41, 1))), torch.tensor(grid / 2).float()[:, None])[:, 0].numpy()
        truth = ahead(V, np.array([angle]), np.array([speed]), grid)[0]
        states.append({"angle": round(float(np.degrees((angle + np.pi) % (2 * np.pi) - np.pi))), "speed": round(float(speed), 1), "logged": round(float(log["torque"][i]), 2),
                       "near": log["torque"][near].round(2).tolist(), "critic": (10 * q).round(2).tolist(), "truth": truth.round(2).tolist()})
    with torch.no_grad():
        q = s.judge(one, torch.tensor(x), torch.tensor(log["torque"] / 2).float()[:, None])
    page = {"torques": grid.round(1).tolist(), "size": round(float(q.abs().mean()), 3), "states": states}
    if not smoke:
        (here / "data/actors.json").write_text(json.dumps(page, separators=(",", ":")))
    return page


def store():
    results["seconds"] = results.get("seconds") or round(time.time() - began)
    (here / f"results{'.smoke' if smoke else ''}.json").write_text(json.dumps(results, indent=1) + "\n")
    sys.exit(any(c["kind"] == "correctness" and not c["pass"] for c in results["checks"]))


if __name__ == "__main__":
    if "--text" in sys.argv:
        results = json.loads((here / "results.json").read_text())
        results["checks"] = [c for c in results["checks"] if c["id"] not in ("43-solutions", "43-text")]
        page_check()
        store()
    pool = multiprocessing.get_context("spawn").Pool(1)          # the trainings are the second process
    flats = pool.map_async(flat_job, range(REPEATS), chunksize=1)
    rng = np.random.default_rng(43)

    # ---------------------------------------------------------------- one state
    choices = np.linspace(-2, 2, 4001)
    one = [float(s.follow_and_stay(lambda a: -(a - 2) ** 2, 0, t, choices)) for t in (0, 1, 4)]
    pair = [float(s.expectile(np.array([0.0, 1.0]), np.array([1 - w, w]), t)) for w, t in ((0.5, 0.9), (0.2, 0.9))]       # tau w / (tau w + (1 - tau)(1 - w))
    luck = [float(s.expectile(np.array([-1.0, 10.0]), np.array([0.9, 0.1]), t)) for t in (0.5, 0.9)]
    copy = s.weighted_copy(np.array([[0, 1, -1.0]]), np.zeros(1), np.array([[0.5, 0.25, 0.25]]), np.log(2))[0]             # 0.5 : 0.5 : 0.125
    ok = np.allclose(one, [0, 1, 1.6], atol=1e-3) and np.allclose(pair, [0.9, 0.18 / 0.26]) and np.allclose(luck, [0.1, 4.5]) and np.allclose(copy, [4 / 9, 4 / 9, 1 / 9])
    check("correctness", "by hand", ok, f"one state {np.round(one, 3).tolist()}, expectiles {np.round(pair, 4).tolist()}, lucky sample {np.round(luck, 4).tolist()}, copy {copy.round(4).tolist()}")
    results["luck"] = luck

    far = 0.0
    for _ in range(300):
        n = int(rng.integers(2, 7))
        x, share, tau = rng.normal(0, 5, n), rng.dirichlet(np.ones(n)), float(rng.uniform(0.02, 0.98))
        found = golden(lambda m: float((share * np.where(x > m, tau, 1 - tau) * (x - m) ** 2).sum()), x.min(), x.max())
        far = max(far, abs(found - s.expectile(x, share, tau)))
    check("correctness", "expectile", far < 1e-5, f"largest difference {far:.0e}")

    # ---------------------------------------------------------------- the flat
    worst, falls = [0.0, 0.0], 0
    for _ in range(60):
        log = s.write_log(P, F, rng.dirichlet(np.full(4, 0.5), size=8), int(rng.integers(3, 40)), rng)
        count, pay, lead = s.describe(log)
        known = count.sum(1) > 0
        pay, lead = np.where(known[:, None], pay, -20.0), np.where(known[:, None, None], lead, 0)            # a room without records is worth -20 and ends
        ladder = [s.implicit(log, tau, rounds=250) for tau in (0.5, 0.7, 0.9, 0.99, 1 - 1e-9)]
        worst[0] = max(worst[0], np.abs(ladder[0][1] - values_of(ladder[0][2], pay, lead)[1])[known].max())
        most = s.stay_near(log, 0, rounds=250).max(1)
        worst[1] = max(worst[1], np.abs(ladder[-1][1] - most)[known].max())
        falls += any((b[1] < a[1] - 1e-9).any() for a, b in zip(ladder, ladder[1:]))
    check("correctness", "table", worst[0] < 1e-9 and worst[1] < 1e-5 and falls == 0, f"largest difference to the driver's values {worst[0]:.0e}, to the maximum {worst[1]:.0e}, logs in which a value falls as tau grows {falls}")

    above, off = 0, 0.0
    for _ in range(30):
        q, share, beta = rng.normal(0, 2, 5), rng.dirichlet(np.ones(5)), 10 ** float(rng.uniform(-1, 1))
        aim = lambda pi: (pi * q).sum(-1) - (pi * np.log(np.maximum(pi, 1e-300) / share)).sum(-1) / beta
        own = s.weighted_copy(q[None], np.zeros(1), share[None], beta)[0]
        near = own * np.exp(rng.normal(0, 0.1, (1000, 5)))
        others = np.concatenate([rng.dirichlet(np.ones(5), 1000), near / near.sum(1, keepdims=True)])
        above += (aim(others) > aim(own) + 1e-12).sum()
        off = max(off, abs(aim(own) - np.log((share * np.exp(beta * q)).sum()) / beta))
    check("correctness", "copy", above == 0 and off < 1e-9, f"better policies found {above}, value off by {off:.0e}")

    lost, gain = 0.0, []
    for _ in range(500):
        driver, beta = rng.dirichlet(np.full(4, 0.5), size=8), 10 ** float(rng.uniform(-1, 1))
        q, v = values_of(driver)
        new = values_of(s.weighted_copy(q, v, driver, beta))[1]
        lost, gain = max(lost, float((v - new).max())), gain + [float(new[0] - v[0])]
    check("correctness", "better", lost < 1e-9, f"largest loss in a room {lost:.0e}, average gain from room A {np.mean(gain):.2f}")

    # ---------------------------------------------------------------- networks
    log = runs.make_log("medium", 1, 4000)
    _, one, *_ = s.learn(log, "td3", seed=5, steps=30)
    x = torch.tensor(s.see(log["angle"], log["speed"])[:200])
    a = torch.tensor(log["torque"][:200] / 2).float()[:, None].requires_grad_()
    s.judge(one, x, a).sum().backward()
    with torch.no_grad():
        double = one.double()
        up, down = (s.judge(double, x.double(), a.double() + h)[:, 0] for h in (1e-6, -1e-6))
    far = (a.grad[:, 0] - (up - down) / 2e-6).abs()
    check("correctness", "slope", float(far.median()) < 1e-5 and float((far > 1e-4).float().mean()) <= 0.01, f"median difference {float(far.median()):.0e}, share above 1e-4 (a kink within the step) {float((far > 1e-4).float().mean()):.3f}")

    jobs, faults, scores = [("log", 4, way, strength, tau, 0.001) for way, strength, tau in (("copy", 0, 0.7), ("td3", 1, 0.7), ("td3+bc", 2.5, 0.7), ("awac", 3, 0.7), ("iql", 10, 0.9))], [], []
    with twice_the_digits():
        weights = runs.train(jobs, 60, {"log": log})[60]
        for i, (_, seed, way, strength, tau, rate) in enumerate(jobs):
            nets = s.learn(log, way, strength, tau, seed, 60, rate)
            with torch.no_grad():
                faults.append(max(float((a[i].cpu() - b).abs().max()) for many, net in zip(weights, nets) for a, b in zip(many, net.parameters())))
            scores.append(abs(runs.judge(jobs, weights)[i]["score"] - s.score(s.returns(s.driver(nets[0]), 200, 9)[0])))
    check("correctness", "side by side", max(faults) < 1e-9 and max(scores) < 1e-6, f"largest difference of a weight {max(faults):.0e}, of a score {max(scores):.0e}")

    # ---------------------------------------------------------------- choosing the settings
    logs = runs.LOGS[:2] if smoke else runs.LOGS
    trial = [((log, seed), seed, *setting) for log in logs for method in GRID for setting in GRID[method] for seed in TRIAL]
    found = iter(runs.train_and_judge(trial, UPDATES, SIZE)[UPDATES])
    tried = {log: {method: [float(np.mean([next(found)["score"] for _ in TRIAL])) for _ in GRID[method]] for method in GRID} for log in logs}
    pick = lambda method, names: GRID[method][int(np.argmax(np.mean([tried[log][method] for log in names], axis=0)))]
    chosen = {method: pick(method, logs) for method in GRID}
    without = {log: {method: pick(method, [other for other in logs if other != log]) for method in GRID} for log in logs}
    results |= {"tried": tried, "chosen": chosen, "without": without, "grid": GRID}
    print("      chosen (way, strength, tau, step size):", chosen, "\n      chosen on the other logs:", without)
    for log in logs:
        print(f"      {log}:", {k: np.round(v).astype(int).tolist() for k, v in tried[log].items()}, flush=True)

    # ---------------------------------------------------------------- the comparison
    settings = sorted({*GRID["TD3+BC"], *chosen.values(), *(x for one in without.values() for x in one.values())})
    name = lambda setting: " ".join(map(str, setting))
    jobs = [((log, seed), seed, *setting) for log in logs for setting in settings for seed in SEEDS]
    found = runs.train_and_judge(jobs, UPDATES, SIZE, LOOKS)
    curve = lambda i: found[UPDATES][i] | {"looks": [found[t][i]["score"] for t in (*LOOKS, UPDATES)]}
    number = iter(range(len(jobs)))
    results["scores"] = {log: {name(setting): [curve(next(number)) for _ in SEEDS] for setting in settings} for log in logs}
    jobs = [((log, seed), seed, *chosen[method]) for log in logs for method in GRID for seed in SEEDS]
    found = iter(runs.train_and_judge(jobs, UPDATES, 2000)[UPDATES])
    results["short"] = {log: {method: [next(found) for _ in SEEDS] for method in GRID} for log in logs}
    results["drivers"] = {log: float(np.mean([s.score(runs.make_log(log, seed, SIZE)["reward"].reshape(-1, s.LENGTH).sum(1)) for seed in SEEDS])) for log in logs}

    mean = lambda rows, m="score": float(np.mean([r[m] for r in rows]))
    error = lambda rows, m="score": float(np.std([r[m] for r in rows], ddof=1) / len(rows) ** 0.5)
    show = lambda rows: f"{mean(rows):.0f}±{error(rows):.0f} (promise {mean(rows, 'promise') - mean(rows, 'gets'):+.0f})"
    moves_by = {}
    for log in logs:
        for key, rows in results["scores"][log].items():
            looks = np.array([r["looks"] for r in rows])
            moves_by[log, key] = float(np.abs(np.diff(looks, axis=1)).mean())
            print(f"      {log}, {key}: {show(rows)}, moves {moves_by[log, key]:.0f} between looks, best look {looks.max(1).mean():.0f}")
        print(f"      {log}, short:", {k: show(v) for k, v in results["short"][log].items()}, flush=True)
    results["moves"] = {f"{log} {key}": v for (log, key), v in moves_by.items()}
    m = {log: {method: mean(results["scores"][log][name(chosen[method])]) for method in GRID} for log in logs}

    flats = flats.get()
    pool.close()
    results["flat"] = {k: [float(np.mean([f[k] for f in flats])), float(np.std([f[k] for f in flats]) / REPEATS ** 0.5)] for k in flats[0]}
    for k, (a, b) in results["flat"].items():
        print(f"      points lost, {k}: {a:.2f} ± {b:.2f}")

    # ---------------------------------------------------------------- the rest
    if not smoke:                                         # the predictions are about full runs
        check("prediction", "P1", max(m[log]["TD3"] for log in ("medium", "expert", "mixed")) < 50, f"{({log: round(m[log]['TD3']) for log in logs})}")
        ahead = {log: m[log]["IQL"] - m[log]["copy"] for log in logs}
        check("prediction", "P2", min(ahead[log] for log in ("random", "medium", "mixed")) >= 5 and ahead["expert"] >= -5, f"{({k: round(v) for k, v in ahead.items()})}")
        short = results["short"]["mixed"]
        check("prediction", "P3", mean(short["IQL"]) - mean(short["copy"]) >= 10, f"{mean(short['IQL']):.1f} and {mean(short['copy']):.1f}")
        two = [results["flat"][f"careless 30 0.99 {way}"][0] for way in ("best", 1)]
        check("prediction", "P4", two[0] >= 1 and two[1] <= 0.3, f"{two[0]:.2f} and {two[1]:.2f}")
        more = {method: float(np.mean([np.mean([max(r["looks"]) - r["score"] for r in results["scores"][log][name(chosen[method])]]) for log in logs])) for method in GRID}
        check("prediction", "P5", more["IQL"] >= 2, f"{({k: round(v, 1) for k, v in more.items()})}")
        results["best look"] = more
    page = write_page(UPDATES)
    gap = [max(p["critic"]) - p["truth"][int(np.argmax(p["critic"]))] for p in page["states"]]
    print("      states of the game, promise of the critic's best torque minus its true value:", np.round(gap).tolist())
    page_check()
    store()
