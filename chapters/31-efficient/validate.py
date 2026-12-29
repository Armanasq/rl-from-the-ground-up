"""Checks of chapter 31.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  flat       the best reward from A against chapter 22's 4.118, and rewards of fixed buttons against linear equations
  record     learning from a fixed memory for a long time comes to the best values of the recorded world
  asked      the average promise of critics that are wrong by chance: 1/sqrt(pi) by hand, numerical integrals, and no effect of the number of critics
  same       without extras the learner makes the same steps as chapter 30's, number for number
  extras     layer and batch normalisation against PyTorch's own, dropout by counting, critics that do not touch each other
  truth      the measured soft values on the rail against the exact ones of chapter 30
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here (alone: --text, with the results of the last full run)
prediction   word for word in predictions.txt, written before the runs
  P1 to P10  not needed for the exit code. A failed prediction is reported in the text
"""
import hashlib
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.stats import norm

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}
torch.set_num_threads(1)


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"31-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


def interval(x, rounds=10_000):
    """Average and 95 % interval from resampled learners."""
    x = np.asarray(x, float)
    return [float(x.mean()), *np.percentile(x[np.random.default_rng(0).integers(len(x), size=(rounds, len(x)))].mean(axis=1), [2.5, 97.5]).tolist()]


# ---------------------------------------------------------------- runs with networks
def extras(job):
    """One setting of critics and updates on the pendulum: exams, seconds, and the errors of the critics at the end."""
    kind, updates, learners, moves, seed = job
    torch.set_num_threads(1)
    rows, errors, away, start = [], [], [0.0], time.process_time()

    def look(t, actor, critics, alpha, memory):
        if t % 250:
            return
        before = time.process_time()
        rows.append(s.exam(lambda state: 2 * torch.tanh(actor(state)[0]), learners))
        if t and t % 500 == 0:
            state, action, *_ = memory.draw(64, np.random.default_rng(0))
            with torch.no_grad():
                said = critics(state, action, running=True).mean(0).numpy()
            gap = said - s.soft_truth(s.put_pendulums, actor, alpha[:, 0], state, action, repeats=4)
            errors.append([gap.mean(1), gap.std(1)])
        away[0] += time.process_time() - before
    s.learn_pendulum(kind, learners, moves + 1, seed, updates, look=look, first=200, alpha=0.1)
    return np.array(rows), np.array(errors), time.process_time() - start - away[0]


def compete(job):
    torch.set_num_threads(1)
    return s.compete(*job)


def run(function, jobs):
    """Two processes, one thread each. Returns {job: result} and prints as the results come."""
    out, start = {}, time.time()
    with get_context("spawn").Pool(2) as pool:
        for job, result in zip(jobs, pool.imap(function, jobs, chunksize=1)):
            out[job] = result
            print(f"      {time.time() - start:5.0f} s  {function.__name__} {job[:3]}: last exam {result[0][-1].mean():.0f}, {result[-1]:.0f} s of processor", flush=True)
    return out


def networks():
    """Critics with extras at several numbers of updates per move."""
    learners, short, long = (2, 500, 500) if smoke else (10, 1500, 4000)
    many = 2 if smoke else 16
    jobs = [("plain", G, learners, short, 310) for G in ((1, 2) if smoke else (1, 4, 16, 32))]
    jobs += [(kind, many, learners, short, 310) for kind in s.KINDS if kind != "plain"]
    jobs += [(kind, 1, learners, long + 1, 311) for kind in ("plain", "no copies", "batch norm, no copies")]      # one move more, so that the names differ
    out = run(extras, sorted(jobs, key=lambda j: -j[1] * j[3]))
    rows = {}
    for (kind, G, _, moves, _), (exams, errors, seconds) in out.items():
        name = f"{kind}, {G}" + (", long" if moves == long + 1 else "")
        rows[name] = {"exams": exams.tolist(), "last": exams[-1].tolist(), "bias": errors[-1, 0].tolist(), "spread": errors[-1, 1].tolist(), "seconds": seconds, "errors": errors.tolist()}
    for name in sorted(rows):
        r = rows[name]
        print(f"      {name:32s} last {interval(r['last'])}, too high by {np.mean(r['bias']):.2f}, spread {np.mean(r['spread']):.2f}, {r['seconds']:.0f} s")
    return rows


def contest():
    """PPO, TD3 and SAC: tuning with 5 learners for every setting, then new learners for the best setting."""
    moves, every, tune, final = (1600, 800, 1, 2) if smoke else (6400, 800, 5, 20)
    jobs = []
    for method, settings in s.SETTINGS.items():
        for i, setting in enumerate(settings[:2] if smoke else settings):
            jobs += [(method, i, seed) for seed in range(400, 400 + tune)] if method == "PPO" else [(method, i, 400)]
    return moves, every, tune, final, jobs


def play(job):
    """(method, number of the setting, seed, learners, moves, every)"""
    method, i, seed, learners, moves, every = job
    torch.set_num_threads(1)
    setting = {"lr": 3e-3, "robots": 16} if i == "chapter 27" else s.SETTINGS[method][i]
    return s.compete(method, setting, learners, moves, seed, every)


def comparison():
    moves, every, tune, final, jobs = contest()
    tuned = run(play, [(m, i, seed, 1 if m == "PPO" else tune, moves, every) for m, i, seed in jobs])
    marks = {m: {} for m in s.SETTINGS}
    for (m, i, *_), (exams, _) in tuned.items():
        marks[m].setdefault(i, []).extend(exams[-3:].mean(axis=0).tolist())                      # the average of the last three exams
    best = {m: max(rows, key=lambda i: np.mean(rows[i])) for m, rows in marks.items()}
    for m, rows in marks.items():
        print(f"      {m}: " + ", ".join(f"{s.SETTINGS[m][i]} {np.mean(x):.0f}" for i, x in rows.items()) + f" -> {s.SETTINGS[m][best[m]]}")
    jobs = [("PPO", "chapter 27", seed, 1, 6400 if smoke else 192_000, 3200) for seed in range(500, 500 + final)]
    jobs += [(m, best[m], 500, final, moves, every) for m in ("SAC", "TD3")] + [("PPO", best["PPO"], seed, 1, moves, every) for seed in range(500, 500 + final)]
    jobs += [(m, best[m], seed, 1, moves, every) for m in ("SAC", "TD3") for seed in range(600, 601 if smoke else 603)]             # one learner alone, for the time
    out = run(play, jobs)
    rows = {}
    for (m, i, seed, *_), (exams, seconds) in out.items():
        name = "PPO, 192 000 moves" if i == "chapter 27" else f"{m}, alone" if seed >= 600 else m
        row = rows.setdefault(name, {"exams": [], "seconds": []})
        row["exams"].append(exams), row["seconds"].append(seconds)
    rows = {name: {"exams": np.concatenate(r["exams"], axis=1).tolist(), "seconds": r["seconds"]} for name, r in rows.items()}
    for name, r in rows.items():
        print(f"      {name}: last exam {interval(r['exams'][-1])}, {np.mean(r['seconds']):.0f} s of processor per run")
    return {"tuning": {m: {str(i): x for i, x in r.items()} for m, r in marks.items()}, "best": {m: s.SETTINGS[m][i] for m, i in best.items()}, "final": rows, "every": every, "moves": moves}


# ---------------------------------------------------------------- checks
def same_steps():
    """Without extras: the weights after 40 moves with 30 updates, against chapter 30's program from the same first weights."""
    thirty, weights = s.thirty, []
    for ours in (True, False):
        torch.manual_seed(4)
        actor = s.Actor(3, 3, 1)
        torch.manual_seed(5)
        critics = s.Critics(3, 3, 1) if ours else thirty["Critic"](6, 3, 1)
        (s.learn if ours else thirty["sac"])(s.Pendulums(3, 1), actor, critics, 100, 2, first=70)
        weights.append([x.detach().clone() for x in (*actor.parameters(), *critics.parameters())])
    return max(float((a - b).abs().max()) for a, b in zip(*weights)), float((weights[0][0] - s.Actor(3, 3, 1).w[0].detach()).abs().max())


def shared(job):
    """How much of their error do critics have in common? Learners after 1500 moves with 16 updates each."""
    kind, learners, moves = job
    torch.set_num_threads(1)
    found = {}

    def look(t, actor, critics, alpha, memory):
        if t != moves:
            return
        state, action, *_ = memory.draw(256, np.random.default_rng(0))
        with torch.no_grad():
            said = critics(state, action).numpy()                  # [critics, learners, batch]
        gap = said - s.soft_truth(s.put_pendulums, actor, alpha[:, 0], state, action, repeats=8)
        found.update(one=gap.std(-1).mean(0), average=gap.mean(0).std(-1), apart=((said.var(0, ddof=1)).mean(-1)) ** 0.5)
    s.learn_pendulum(kind, learners, moves + 1, 320, 2 if smoke else 16, look=look, first=200, alpha=0.1)
    return found


def later(job):
    return shared(job[1:]) if job[0] == "shared" else play(job)


def after():
    """Two questions that came up when the results of the full run were known.   python validate.py --later"""
    r = json.loads((here / ("results.smoke.json" if smoke else "results.json")).read_text())
    best = {m: s.SETTINGS[m].index(x) for m, x in r["contest"]["best"].items()}
    learners, moves = (2, 1600) if smoke else (20, 12_800)
    jobs = [("TD3", best["TD3"], 500, learners, moves, 800), ("SAC", best["SAC"], 500, learners, moves, 800)]
    jobs += [("shared", kind, 2 if smoke else 5, 400 if smoke else 1500) for kind in ("ten critics", "plain")]
    with get_context("spawn").Pool(2) as pool:
        long_td3, long_sac, ten, two = pool.map(later, jobs, chunksize=1)
    r["later"] = {"TD3": long_td3[0].tolist(), "SAC": long_sac[0].tolist(), "ten critics": {k: x.tolist() for k, x in ten.items()}, "plain": {k: x.tolist() for k, x in two.items()}}
    for name in ("TD3", "SAC"):
        print(name, "longer:", np.array(r["later"][name]).mean(1).round(), interval(r["later"][name][-1]))
    for name in ("ten critics", "plain"):
        print(name, {k: [round(float(np.mean(x)), 3), round(float(np.std(x, ddof=1) / len(x) ** 0.5), 3)] for k, x in r["later"][name].items()})
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(r, indent=1))


def predictions(r):
    last = lambda name, key="last": float(np.mean(r["networks"][name][key]))
    end = lambda name: float(np.mean(r["contest"]["final"][name]["exams"][-1]))
    a, b, c = (last(f"plain, {G}") for G in (1, 16, 32))
    check("prediction", "P1", b - a >= 500, f"16 updates {b:.0f}, 1 update {a:.0f}")
    check("prediction", "P2", abs(c - b) < 25, f"32 updates {c:.0f}, 16 updates {b:.0f}")
    others = {k: last(f"{k}, 16") for k in ("ten critics", "dropout", "layer norm")}
    check("prediction", "P3", max(others.values()) <= b + 25, f"plain {b:.0f}, " + ", ".join(f"{k} {v:.0f}" for k, v in others.items()))
    bare, batch = last("no copies, 16"), last("batch norm, no copies, 16")
    check("prediction", "P4", bare <= b - 50 and batch < bare + 50, f"plain {b:.0f}, no copies {bare:.0f}, with batch normalisation {batch:.0f}")
    x, y = last("ten critics, 16", "spread"), last("plain, 16", "spread")
    check("prediction", "P5", x <= 0.8 * y, f"spread with ten critics {x:.2f}, plain {y:.2f}")
    x, y = r["networks"]["ten critics, 16"]["seconds"], r["networks"]["plain, 16"]["seconds"]
    check("prediction", "P6", x >= 2 * y, f"{x:.0f} s against {y:.0f} s")
    bare, batch = last("no copies, 1, long"), last("batch norm, no copies, 1, long")
    check("prediction", "P7", batch >= bare + 50, f"with batch normalisation {batch:.0f}, without {bare:.0f}, plain {last('plain, 1, long'):.0f}")
    ppo, td3, sac, much = end("PPO"), end("TD3"), end("SAC"), end("PPO, 192 000 moves")
    check("prediction", "P8", ppo <= min(td3, sac) - 500, f"PPO {ppo:.0f}, TD3 {td3:.0f}, SAC {sac:.0f}")
    check("prediction", "P9", abs(td3 - sac) < 20, f"TD3 {td3:.0f}, SAC {sac:.0f}")
    x, y = (float(np.mean(r["contest"]["final"][k]["seconds"])) for k in ("PPO, 192 000 moves", "SAC, alone"))
    check("prediction", "P10", abs(much - sac) < 30 and x < y, f"PPO with 192 000 moves {much:.0f} in {x:.0f} s, SAC {sac:.0f} in {y:.0f} s")


def text(r):
    """The numbers typed in the text, against the ones computed here."""
    promise = lambda M, K: round(quad(lambda x: 1 - (1 - norm.sf(x) ** M) ** K, 0, 12)[0] - quad(lambda x: (1 - norm.sf(x) ** M) ** K, -12, 0)[0], 2)
    recorded = lambda p: -1 / p + 10                               # v = -1 + 10 p + (1 - p) v
    want = {"asked": [[0.56, 1.16, 1.87], [-0.10, 0.38, 0.93], [-0.43, 0.00, 0.48], [-0.79, -0.41, 0.00], [-1.21, -0.89, -0.55]], "exercise 1": [8.67, 8], "exercise 2": [-0.56, -0.10, 0.13], "exercise 4": [2, 0], "exercise 5": [-0.71, 0.71], "exercise 6": [1.27, 45, 57],
            "1, 3, 5": [-1.22, 0, 1.22]}
    values = np.array([1.0, 3, 5])
    real = {"asked": [[promise(M, K) + 0.0 for K in (2, 5, 20)] for M in (1, 2, 3, 5, 10)], "exercise 1": [round(recorded(0.75), 2), recorded(0.5)], "exercise 2": [promise(2, K) for K in (1, 2, 3)], "exercise 4": [int(100 // (x / 20)) for x in (910, 2328)],
            "exercise 5": [round((x - 1) / 2 ** 0.5, 2) for x in (0, 2)], "exercise 6": [promise(1, 6), round(100 / 5 ** 0.5), round(promise(1, 6) * 100 / 5 ** 0.5)], "1, 3, 5": np.round((values - 3) / values.std(), 2).tolist()}
    if not smoke:
        mean = lambda x, n=None: [round(float(np.mean(x)), n), round(float(np.std(x, ddof=1) / len(x) ** 0.5), n)]
        nets, c = r["networks"], r["contest"]["final"]
        page = json.loads((here / "data/budget.json").read_text())
        row = lambda name: [*mean(nets[name]["last"]), *mean(nets[name]["bias"], 1), *mean(nets[name]["spread"], 2), round(nets[name]["seconds"])]
        last = lambda name: [round(x) for x in interval(c[name]["exams"][-1])]
        seconds = lambda name: [round(min(c[name]["seconds"])), round(max(c[name]["seconds"]))]

        def gap(a, b):
            a, b, rng = np.array(c[a]["exams"][-1]), np.array(c[b]["exams"][-1]), np.random.default_rng(0)
            x = a[rng.integers(len(a), size=(10_000, len(a)))].mean(1) - b[rng.integers(len(b), size=(10_000, len(b)))].mean(1)
            return [round(float(a.mean() - b.mean())), *(round(float(y)) for y in np.percentile(x, [2.5, 97.5]))]
        want |= {"records": [[3.16, -1.16], [4.05, 2.55], [4.04, 3.58], [4.04, 3.94], [4.08, 4.07]], "errors of the records": [True, True], "fixed memory": [0.010, 0.14, 3.16], "game": [1.62, 3.00, 2.20, 476, 3.52, 0.70], "best": ["1", "8", "16"], "after 600": [0.13, 0.82, 1.96, 2.53, 2.37, 2.41],
                 "plain, 1": [-1344, 26], "plain, 4": [-287, 59], "plain, 16": [-180, 2, -2.3, 0.5, 0.77, 0.09, 194], "plain, 32": [-179, 1, -1.1, 0.2], "ten critics, 16": [-177, 2, -2.3, 0.5, 0.86, 0.07, 742], "dropout, 16": [-179, 3, -2.4, 0.3, 1.00, 0.08, 618],
                 "layer norm, 16": [-180, 3, -1.4, 0.3, 0.80, 0.06, 484], "no copies, 16": [-458, 87, -5.6, 0.8, 1.74, 0.22, 204], "batch norm, no copies, 16": [-263, 43, -5.5, 0.7, 2.13, 0.18, 521], "seconds": [29, 51, 194, 446],
                 "plain, 1, long": [-262, 37], "no copies, 1, long": [-1096, 70], "batch norm, no copies, 1, long": [-565, 151],
                 "PPO": [-1188, -1216, -1158, 2, 3], "TD3": [-236, -246, -227], "TD3, alone": [18, 42], "SAC": [-169, -170, -168], "SAC, alone": [33, 57], "PPO, 192 000 moves": [-181, -184, -178, 10, 28], "SAC - TD3": [67, 58, 77], "SAC - PPO": [12, 9, 15], "side by side": [101, 5],
                 "chosen": [{"lr": 0.01, "robots": 4}, {"lr": 0.003, "noise": 0.3}, {"lr": 0.003, "goal": -1.0}]}
        at = lambda cost, G: round(r["game"][str(cost)][str(G)][1], 2)
        real |= {"records": [[round(r["records"][str(k)][i], 2) for i in (0, 2)] for k in (2, 4, 8, 16, 32)], "errors of the records": [max(r["records"]["2"][1], r["records"]["2"][3]) < 0.205, max(r["records"][str(k)][i] for k in (4, 8, 16, 32) for i in (1, 3)) < 0.045],
                 "fixed memory": [round(r["fixed memory"][0], 3), round(r["fixed memory"][1], 2), round(r["fixed memory"][2], 2)], "game": [at(10, 1), at(10, 8), at(10, 32), 20_000 // 42, at(1, 1), at(100, 16)], "best": [max(x, key=lambda G: x[G][1]) for x in r["game"].values()],
                 "after 600": [round(x[29], 2) for x in page["reward"].values()], **{k: row(k)[:len(want[k])] for k in nets}, "seconds": [round(nets[f"plain, {G}"]["seconds"]) for G in (1, 4, 16, 32)],
                 "PPO": [*last("PPO"), *seconds("PPO")], "TD3": last("TD3"), "SAC": last("SAC"), "TD3, alone": seconds("TD3, alone"), "SAC, alone": seconds("SAC, alone"), "PPO, 192 000 moves": [*last("PPO, 192 000 moves"), *seconds("PPO, 192 000 moves")], "SAC - TD3": gap("SAC", "TD3"), "SAC - PPO": gap("SAC", "PPO, 192 000 moves"),
                 "side by side": [round(c["SAC"]["seconds"][0]), round(c["SAC"]["seconds"][0] / 20)], "chosen": list(r["contest"]["best"].values())}
        a, b = r["later"]["ten critics"], [[round(x) for x in interval(r["later"][m][-1])] for m in ("TD3", "SAC")]
        want |= {"shared": [1.05, 1.04, 0.10], "longer": [[-165, -166, -164], [-167, -169, -165]]}
        real |= {"shared": [round(float(np.mean(a[k])), 2) for k in ("one", "average", "apart")], "longer": b}
    wrong = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
    check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))


def main():
    if "--text" in sys.argv:                                       # only the typed numbers, against the results of the last full run
        results.update(json.loads((here / "results.json").read_text()), checks=[x for x in json.loads((here / "results.json").read_text())["checks"] if x["id"] != "31-text"])
        text(results)
        (here / "results.json").write_text(json.dumps(results, indent=1))
        sys.exit(not results["checks"][-1]["pass"])
    if "--later" in sys.argv:
        return after()
    rng = np.random.default_rng(310)
    P, R = s.flat()
    # ------------------------------------------------------------ the flat and its records
    V, q = s.best_values(P, R)
    buttons = q.argmax(-1)
    linear = np.linalg.solve(np.eye(8) - P[np.arange(8), buttons][:, :8], (P * R).sum(-1)[np.arange(8), buttons])
    check("correctness", "flat", abs(V[0] - 4.118) < 1e-3 and np.allclose(linear, V, atol=1e-6) and np.allclose(s.reward_of(P, R, buttons[None])[0], V, atol=1e-4), f"best reward from A {V[0]:.4f} (chapter 22 has 4.118), by linear equations {linear[0]:.4f}")

    seen = s.record(P, 8, np.random.default_rng(3))
    _, want = s.best_values(seen, R)
    memory = np.array([(a, b, c) for a in range(8) for b in range(4) for c in range(11) for _ in range(round(8 * seen[a, b, c]))])
    count, steps = 200, 40_000 if smoke else 200_000
    table, tail, each = np.zeros((count, 11, 4)), [], np.arange(count)
    for k in range(steps):                                         # one update at a time, from a memory of 256 moves that never grows
        a, b, c = memory[rng.integers(len(memory), size=count)].T
        table[each, a, b] += 0.02 * (R[a, b, c] + table[each, c].max(axis=1) - table[each, a, b])
        if k % 200 == 0 and k >= 30_000:
            tail.append(table[:, :8].copy())
    tail = np.mean(tail, axis=0)
    gap, alone = np.abs(tail.mean(axis=0) - want).max(), float(np.median(np.abs(tail - want).max(axis=(1, 2))))
    check("correctness", "record", gap < 0.15 and np.abs(want - q).max() > 5 * gap, f"after {steps} updates from a fixed memory the average of {count} tables is within {gap:.3f} of the best values of the recorded world, which differ from the true ones by up to {np.abs(want - q).max():.2f}. A single table is off by {alone:.2f}, since steps of a fixed size never come to rest")
    results["fixed memory"] = [float(gap), alone, float(np.abs(want - q).max())]

    records, count = {}, 200 if smoke else 5000
    for n in (1, 2, 4, 8, 16, 32, 64, 128):
        v, found = s.best_values(s.record(np.broadcast_to(P, (count, *P.shape)), n, rng), R)
        true = s.reward_of(P, R, found.argmax(-1))[:, 0]
        records[n] = [float(v[:, 0].mean()), float(v[:, 0].std() / count ** 0.5), float(true.mean()), float(true.std() / count ** 0.5)]
        print(f"      every button {n} times: promise {records[n][0]:.2f} +- {records[n][1]:.2f}, truth {records[n][2]:.2f} +- {records[n][3]:.2f}")

    # ------------------------------------------------------------ twenty seconds
    updates, every, learners = [1, 2, 4, 8, 16, 32], 20, 50 if smoke else 1000
    budget = {G: s.walk(P, R, G, 20_000 // (1 + G) + every, learners, np.random.default_rng(1), every=every) for G in updates}
    reward = {G: [s.reward_of(P, R, x.argmax(-1))[:, 0] for x in path] for G, path in budget.items()}
    budget = {G: [float(x.mean()) for x in rows] for G, rows in reward.items()}
    game = {}
    for cost in (1, 10, 100):
        game[cost] = {}
        for G in updates:
            n = min(20_000 // (cost + G), every * len(budget[G]))
            game[cost][G] = [n, budget[G][n // every - 1], float(reward[G][n // every - 1].std() / learners ** 0.5)]
        print(f"      a move takes {cost} ms: " + ", ".join(f"{G} updates {n} moves {v:.2f}+-{e:.2f}" for G, (n, v, e) in game[cost].items()))
    results.update(records=records, game=game)
    if not smoke:
        page = {"time": 20_000, "every": every, "updates": updates, "best": round(float(V[0]), 4), "reward": {str(G): [round(v, 3) for v in x] for G, x in budget.items()}}
        (here / "data").mkdir(exist_ok=True)
        (here / "data/budget.json").write_text(json.dumps(page))

    # ------------------------------------------------------------ how many critics to ask
    def promise(asked, actions):
        """The integral of the text, by SciPy."""
        F = lambda x: (1 - norm.sf(x) ** asked) ** actions
        return quad(lambda x: 1 - F(x), 0, 12)[0] - quad(F, -12, 0)[0]
    draws, table, worst = 20_000 if smoke else 200_000, {}, 0
    for asked in (1, 2, 3, 5, 10):
        table[asked] = [promise(asked, K) for K in (2, 5, 20)]
        for K, value in zip((2, 5, 20), table[asked]):
            x = s.error_of_target(10, asked, K, draws, rng)
            worst = max(worst, abs(x.mean() - value) / (x.std() / draws ** 0.5))
    two, ten = (s.error_of_target(n, 2, 5, draws, rng) for n in (2, 10))
    z = (two.mean() - ten.mean()) / ((two.var() + ten.var()) / draws) ** 0.5
    check("correctness", "asked", abs(table[1][0] - np.pi ** -0.5) < 1e-9 and worst < 4.5 and abs(z) < 4, f"one critic and two actions {table[1][0]:.4f} = 1/sqrt(pi); drawn errors against 15 integrals: at most {worst:.1f} standard errors; two asked of 2 or of 10 differ by {z:.1f}")
    results["asked"] = table

    # ------------------------------------------------------------ the learner
    gap, moved = same_steps()
    check("correctness", "same", gap < 1e-5 and moved > 1e-3, f"largest difference of a weight after 30 steps {gap:.0e}")
    torch.manual_seed(0)
    state, action = torch.randn(2, 50, 3), torch.rand(2, 50, 1)
    net, x = s.Critics(2, 3, 1, ensemble=4, norm="layer"), 3 + 2 * torch.randn(8, 50, 64)
    layer = float((net.normal(0, x, False).detach() - torch.nn.functional.layer_norm(x, (64,))).abs().max())
    batch, theirs = s.Critics(2, 3, 1, ensemble=4, norm="batch"), torch.nn.BatchNorm1d(8 * 64, momentum=0.01, track_running_stats=True)
    flat = x.permute(1, 0, 2).reshape(50, -1)
    live = float((batch.normal(0, x, False).detach().permute(1, 0, 2).reshape(50, -1) - theirs(flat).detach()).abs().max())
    for _ in range(300):
        batch.normal(0, x, False), theirs(flat)
    theirs.eval()
    with torch.no_grad():
        theirs.running_var.sub_(0.99 ** 301).mul_(49 / 50).add_(0.99 ** 301)     # PyTorch's running variance divides by n - 1, ours by n. Both began with 1
        still = float((batch.normal(0, x, True).permute(1, 0, 2).reshape(50, -1) - theirs(flat)).abs().max())
    lazy = s.Critics(1, 3, 1, ensemble=2, drop=0.25)
    with torch.no_grad():
        for w, b in zip(lazy.w, lazy.b):
            w.fill_(0), b.fill_(1)
        lazy.w[2].fill_(1 / 64)
        lazy.w[1].copy_(torch.eye(64).repeat(2, 1, 1)), lazy.b[1].fill_(0)
        said = lazy(torch.zeros(1, 20_000, 3), torch.zeros(1, 20_000, 1)).flatten()          # 64 numbers that survive two times with 3/4 and grow by 16/9, plus 1
        kept = (float(said.mean()), float(said.var()))
    values = net(state, action)
    values[2].sum().backward()
    touched = net.w[0].grad.view(4, 2, -1).abs().amax((1, 2)) > 0
    alone = values.shape == (4, 2, 50) and touched.tolist() == [False, False, True, False]
    check("correctness", "extras", layer < 1e-5 and live < 1e-4 and still < 1e-3 and abs(kept[0] - 2) < 0.01 and abs(kept[1] * 64 / (16 / 9 - 1) - 1) < 0.05 and alone, f"layer {layer:.0e}, batch {live:.0e}, running averages {still:.0e}; dropout: average {kept[0]:.3f} (2), variance {kept[1]:.5f} ({(16 / 9 - 1) / 64:.5f}); a loss on critic 3 moves critic 3 only: {alone}")

    thirty, alpha = s.thirty, 0.1
    k, spread, w = thirty["rail_answer"](alpha)
    actor, critic = thirty["RailActor"](1), thirty["RailCritic"](1)
    with torch.no_grad():
        actor.gain.fill_(-k), actor.log_std.fill_(float(np.log(spread)))
        critic.w[:] = torch.tensor(w, dtype=torch.float32)[None, :, None]

    seeds = iter(range(100))                                       # this world has noise of its own, so every call needs other numbers

    def put(states):
        world = s.thirty["Rails"](len(states), next(seeds), length=10 ** 9)
        world.state = states.astype(np.float32)
        return world
    state, action, n = torch.tensor([[[0.5], [-1.0], [2.0]]]), torch.tensor([[[0.0], [1.0], [-1.0]]]), 200_000
    found = np.array([s.soft_truth(put, actor, torch.tensor([alpha]), state, action, repeats=n // 10, moves=60, gamma=0.8, scale=1.0)[0] for _ in range(10)])
    want = critic(state, action)[0].detach().numpy()
    z = (found.mean(0) - want) / (found.std(0, ddof=1) / 10 ** 0.5)
    check("correctness", "truth", np.abs(z).max() < 5 and np.abs(found.mean(0) - want).max() < 0.05, f"rail, exact {want.round(3)}, measured {found.mean(0).round(3)}, {np.abs(z).max():.1f} standard errors")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ networks on the pendulum
    if "--only-checks" in sys.argv:
        return
    results["networks"], results["contest"] = networks(), comparison()
    results["programs"] = {name: hashlib.sha256((here / "..").joinpath(name, "scratch.py").read_bytes()).hexdigest()[:12] for name in ("27-continuous", "28-ddpg", "29-td3", "30-sac", "31-efficient")}
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1))      # before anything below can fail
    if not smoke:
        predictions(results)
    if smoke or "later" in results:                                # the text also needs the numbers of --later
        text(results)
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1))
    sys.exit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


if __name__ == "__main__":
    main()
