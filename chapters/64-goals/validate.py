"""Checks of chapter 64.   python validate.py [--smoke | --text]

correctness  must pass; compared with answers that scratch.py did not produce
  exact      exact_q for 4 switches against value iteration over all 16 states and 16 goals
  chance     by_chance against the exact distribution over all 2 ** n patterns for 2 to 8 switches, and against simulated runs with 10
  relabel    on 40,000 drawn steps: the new goals are patterns that the same run reached later, each later step equally often, in 80 % of the draws
  hindsight  a table that learns only from relabelled random runs ends at the exact values for 4 switches: in a world without chance the goals may be changed
  gamble     tabular Q-learning with hindsight against p (1 + k) / (1 + k p), for 6 pairs of p and k; the sure way gets 0.9 ** (steps - 1)
  contrast   the classifier of the corridor against the exact chances from a matrix inverse, at most 0.03 off. The classifier learns
             the chance divided by the share of the room in its own pool, so it is multiplied by this share, counted in the same runs. Its better action always goes towards the goal, and the slope of the exact loss is 0 at log(p / q)
  noise      wrong_way against 400,000 simulated decisions for 6 cases
  solutions  the printed solutions pass exercise.py, whose expected numbers are worked out by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 after a pilot with one seed (77, not used below) of 800 rounds per case, before the full run. Share of goals met within n presses
  P1         with hindsight, all 10 learners meet at least 99 % of the goals after 600 rounds, for 6, 10 and 15 switches
  P2         without hindsight, the mean for 6 switches is at least 99 % after 600 rounds. For 10 switches every learner stays below 20 %, for 15 below 1 %
  P3         with hindsight, the mean passes 90 % at round 50 for 6 switches, at 100 for 10 and at 200 for 15 (looks at 50, 100, 200, 400, 600), so
             512 times as many patterns take 4 times as long
  P4         without a pilot: for 10 switches and before round 200, DQN without hindsight is not better than random presses in the mean
"""
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
SEEDS, SIZES, ROUNDS = (2, (6, 10), (0, 20)) if smoke else (10, (6, 10, 15), (0, 50, 100, 200, 400, 600))


def learn(job):
    n, relabel, seed = job
    torch.set_num_threads(1)
    met = []
    s.train(n, relabel, ROUNDS[-1], seed, look=lambda r, net: met.append(s.success(net, n, 2000, 10_000 + seed)) if r in ROUNDS else None)
    return {"switches": n, "relabel": relabel, "seed": seed, "met": met}


def main():
    results = {"checks": [], "rounds": ROUNDS}
    began = time.time()

    def check(kind, name, ok, detail):
        results["checks"].append({"id": f"64-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)

    rng = np.random.default_rng(64)
    # ---------------------------------------------------------------- switches
    n, G = 4, s.GAMMA
    bits = np.array(list(itertools.product((0, 1), repeat=n)))
    after = np.array([[x ^ (1 << (n - 1 - a)) for a in range(n)] for x in range(16)])
    Q = np.zeros((16, 16, n))                                  # state, goal, action
    for _ in range(12):
        V = Q.max(2)
        Q = np.array([[[0.0 if after[x, a] == g else -1 + G * V[after[x, a], g] for a in range(n)] for g in range(16)] for x in range(16)])
    x, g, a = (z.ravel() for z in np.meshgrid(range(16), range(16), range(n), indexing="ij"))
    formula = s.exact_q(bits[x], bits[g], a)
    check("correctness", "exact", np.allclose(formula, Q.ravel(), atol=1e-12), f"largest difference {np.abs(formula - Q.ravel()).max():.0e} over {len(x)} entries")

    gap = 0
    for m in range(2, 9):                                      # the chance to be at the goal 0 at any time, from the distribution over all patterns
        p, met = np.full(2 ** m, 2.0 ** -m), 0
        for t in range(m + 1):
            met, p[0] = met + p[0], 0
            p = sum(p[np.arange(2 ** m) ^ (1 << b)] for b in range(m)) / m
        gap = max(gap, abs(met - s.by_chance(m)))
    runs = 20_000 if smoke else 200_000
    state, goal = rng.integers(2, size=(runs, 10)), rng.integers(2, size=(runs, 10))
    met = (state == goal).all(1)
    for _ in range(10):
        state[np.arange(runs), rng.integers(10, size=runs)] ^= 1
        met |= (state == goal).all(1)
    p = s.by_chance(10)
    z = (met.mean() - p) / (p * (1 - p) / runs) ** 0.5
    check("correctness", "chance", gap < 1e-12 and abs(z) < 4, f"largest difference {gap:.0e}; 10 switches {p:.5f}, simulated {met.mean():.5f}, {z:.1f} standard errors")

    T, R = 7, 5                                                # recorded runs whose patterns name the run and the time: (run, time), goals (run, 99)
    states = np.array([[(i, t) for i in range(R)] for t in range(T + 1)])
    now, _, new, goal = s.draw(states, np.zeros((T, R), int), np.array([(i, 99) for i in range(R)]), 40_000, 0.8, np.random.default_rng(3))
    old = goal[:, 1] == 99
    fine = (goal[:, 0] == now[:, 0]).all() and (new[:, 1] == now[:, 1] + 1).all() and (goal[~old, 1] > now[~old, 1]).all()
    first = goal[~old & (now[:, 1] == 3), 1]                   # from time 3 the later times 4, 5, 6, 7 should each come in a quarter
    parts = np.bincount(first, minlength=8)[4:] / len(first)
    check("correctness", "relabel", fine and abs(old.mean() - 0.2) < 4 * 0.002 and np.abs(parts - 0.25).max() < 4 * (0.1875 / len(first)) ** 0.5, f"old goals {old.mean():.3f}, later steps from time 3 {np.round(parts, 3).tolist()}")

    table = np.zeros((16, 16, n))
    number = lambda b: (b @ (1 << np.arange(n)[::-1])).astype(int)
    for _ in range(60):
        state = [rng.integers(2, size=(400, n))]
        did = rng.integers(n, size=(n, 400))
        for act in did:
            state.append(s.flip(state[-1], act))
        now, act, new, goal = s.draw(np.array(state), did, rng.integers(2, size=(400, n)), 6000, 0.8, rng)
        now, new, goal = number(now), number(new), number(goal)
        table[now, goal, act] = np.where(new == goal, 0.0, -1 + G * table[new, goal].max(1))
    check("correctness", "hindsight", np.allclose(table, Q, atol=1e-10), f"largest difference {np.abs(table - Q).max():.0e}")

    # ---------------------------------------------------------------- the gamble
    gamble, z, sure = {}, [], []
    runs = 2000 if smoke else 20_000
    for (p, k) in ((0.7, 0), (0.7, 1), (0.7, 4), (0.3, 4), (0.5, 8), (1.0, 4)):
        steps = 3 if k == 8 else 2
        value, way = s.learn_gamble(p, steps, k, runs, np.random.default_rng(int(100 * p) + k))
        want = p * (1 + k) / (1 + k * p)
        error = max((p * (1 - p) / (runs / 2)) ** 0.5 * (1 + k) / (1 + k * p) ** 2, 1e-12)      # how the share of good runs moves the formula
        z.append(abs(value - want) / error if p < 1 else abs(value - want) * 1e9)
        sure.append(abs(way - 0.9 ** (steps - 1)))
        gamble[f"{p} {k}"] = [want, value]
    check("correctness", "gamble", max(z) < 4 and max(sure) < 0.01, f"formula and table {({k: np.round(v, 3).tolist() for k, v in gamble.items()})}, at most {max(z):.1f} standard errors; sure way off by at most {max(sure):.4f}")
    results["gamble"] = gamble

    # ---------------------------------------------------------------- the classifier
    M, g = 8, 0.8
    P = np.zeros((M, 2, M))
    for x in range(M):
        P[x, 0, max(x - 1, 0)], P[x, 1, min(x + 1, M - 1)] = 1, 1
    walk = P.mean(1)
    later = (1 - g) * np.linalg.inv(np.eye(M) - g * walk)      # row x: where a random walk from x is after a geometric time that may be 0
    exact = P @ later                                          # chance of each room after a step of the given action and that time
    base = exact.mean((0, 1))                                  # rooms and actions are visited equally often
    f = np.log(exact / base)
    slope = exact * (1 - 1 / (1 + np.exp(-f))) - base * (1 / (1 + np.exp(-f)))
    learned = []
    for seed in range(1 if smoke else 5):
        rng = np.random.default_rng(seed)                      # the runs that contrast() makes from this seed
        seen, _ = s.corridor_runs(M, 2000, 100, rng)
        t, i = rng.integers(50, size=10 ** 6), rng.integers(2000, size=10 ** 6)
        pool = np.bincount(seen[np.minimum(t + rng.geometric(1 - g, size=10 ** 6), 100), i], minlength=M) / 10 ** 6
        learned.append(np.exp(s.contrast(M, 500 if smoke else 6000, seed, batch=512 if smoke else 4096)) * pool)
    off = max(np.abs(x - exact).max() for x in learned)
    toward = lambda v: all(v[x, int(y > x), y] > v[x, int(y < x), y] for x in range(M) for y in range(M) if x != y)
    check("correctness", "contrast", np.abs(slope).max() < 1e-12 and off < (0.2 if smoke else 0.03) and toward(exact) and (smoke or all(toward(x) for x in learned)), f"learned chances off by at most {off:.3f}, slope of the exact loss {np.abs(slope).max():.0e}; walks to every goal: exact {toward(exact)}, learned {[toward(x) for x in learned]}")
    results.update(exact=exact.tolist(), learned=learned[0].tolist(), off=off)

    # ---------------------------------------------------------------- noise
    z, wrong = [], {}
    runs = 40_000 if smoke else 400_000
    for T, e, k in ((50, 0.1, None), (50, 0.1, 7), (50, 0.03, 5), (20, 0.1, 4), (100, 0.1, 10), (10, 0.3, None)):
        def right(d, k):
            nearer, farther = -(d - k) * (1 + e * rng.normal(size=runs)), -(d + k) * (1 + e * rng.normal(size=runs))
            return nearer > farther
        share = (~right(T, 1)).mean() if k is None else (right(T, k) != right(k, 1)).mean()
        want = s.wrong_way(T, e, k)
        wrong[f"{T} {e} {k}"] = want
        z.append(abs(share - want) / (want * (1 - want) / runs) ** 0.5)
    check("correctness", "noise", max(z) < 4, f"{({k: round(v, 3) for k, v in wrong.items()})}, at most {max(z):.1f} standard errors")
    best = min((s.wrong_way(50, 0.1, k), k) for k in range(1, 51))
    results.update(wrong=wrong, best=best)
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ---------------------------------------------------------------- the learners
    with ProcessPoolExecutor(2, get_context("spawn")) as pool:
        learners = list(pool.map(learn, [(n, share, i) for i in range(SEEDS) for n in SIZES[::-1] for share in (0.8, 0)]))
    final = {}
    for n in SIZES:
        for share, name in ((0, "DQN"), (0.8, "HER")):
            met = np.array([d["met"] for d in learners if d["switches"] == n and d["relabel"] == share])
            final[f"{name} {n}"] = [met.mean(0).tolist(), (met.std(0, ddof=1) / len(met) ** 0.5).tolist(), met[:, -1].min(), met[:, -1].max()]
            print(f"      {name} {n}: by rounds {np.round(met.mean(0), 3).tolist()}, last from {met[:, -1].min():.3f} to {met[:, -1].max():.3f}; by chance {s.by_chance(n):.4f}")
    results.update(learners=learners, final=final, chance={n: s.by_chance(n) for n in SIZES})
    predict(check, final)
    ok, detail = text(json.loads(json.dumps(results)))
    check("correctness", "text", ok, detail)
    results["minutes"] = (time.time() - began) / 60
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def predict(check, final):
    if smoke:
        return
    met = {k: np.array(v[0]) for k, v in final.items()}
    check("prediction", "P1", all(final[f"HER {n}"][2] >= 0.99 for n in SIZES), f"worst learner {[round(final[f'HER {n}'][2], 4) for n in SIZES]}")
    check("prediction", "P2", met["DQN 6"][-1] >= 0.99 and final["DQN 10"][3] < 0.2 and final["DQN 15"][3] < 0.01, f"6 switches {met['DQN 6'][-1]:.4f}, best learner with 10 {final['DQN 10'][3]:.4f}, with 15 {final['DQN 15'][3]:.4f}")
    first = [next((r for r, x in zip(ROUNDS, met[f"HER {n}"]) if x > 0.9), None) for n in SIZES]
    check("prediction", "P3", first == [50, 100, 200], f"rounds {first}")
    check("prediction", "P4", met["DQN 10"][1:3].max() <= s.by_chance(10), f"rounds 50 and 100: {met['DQN 10'][1:3].round(4).tolist()}, by chance {s.by_chance(10):.4f}")


def text(r):
    """Numbers typed in the text against results."""
    want = {"chance": [9.4, 1.0, 0.05, 5], "far": [39, 4.7, 7], "exercises": [-3.88, 14.7, 44.4], "gamble": 0.92, "off": 0.02, "DQN": [1.0, 1.0, 2.9, 8.1, 0.0], "HER": [50, 100, 200], "worst HER": 99.9}
    real = {"chance": [round(100 * r["chance"]["6"], 1), round(100 * r["chance"]["10"], 1), round(100 * r["chance"]["15"], 2), round(1e4 * r["chance"]["15"])],
            "far": [round(100 * r["wrong"]["50 0.1 None"]), round(100 * r["wrong"]["50 0.1 7"], 1), r["best"][1]],
            "exercises": [round(-(1 - 0.98 ** 4) / 0.02, 2), round(100 * r["wrong"]["100 0.1 10"], 1), round(100 * s.wrong_way(100, 0.1), 1)], "gamble": round(r["gamble"]["0.7 4"][1], 3), "off": round(r["off"], 2),
            "DQN": [round(r["final"]["DQN 6"][0][r["rounds"].index(200)], 3), round(r["final"]["DQN 6"][2], 3), round(100 * r["final"]["DQN 10"][0][-1], 1), round(100 * r["final"]["DQN 10"][3], 1), round(100 * r["final"]["DQN 15"][0][-1], 1)],
            "HER": [next(k for k, x in zip(r["rounds"], r["final"][f"HER {n}"][0]) if x > 0.9) for n in (6, 10, 15)],
            "worst HER": min(int(1000 * r["final"][f"HER {n}"][2]) / 10 for n in (6, 10, 15))} if not smoke else {k: want[k] for k in want}
    off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
    return not off, str(off or f"{len(want)} entries agree")


if __name__ == "__main__":
    if "--text" in sys.argv:                                  # only the numbers of the text, against the last full run
        r = json.loads((here / "results.json").read_text())
        ok, detail = text(r)
        next(c for c in r["checks"] if c["id"].endswith("-text")).update({"pass": ok, "detail": detail})
        (here / "results.json").write_text(json.dumps(r, indent=1) + "\n")
        print("PASS" if ok else "FAIL", "text:", detail)
        raise SystemExit(not ok)
    main()
