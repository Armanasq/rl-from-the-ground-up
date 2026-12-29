"""Checks of chapter 63.   python validate.py [--smoke | --text]

correctness  must pass; compared with answers that scratch.py did not produce
  random     expected presses of a robot that presses at random: linear equations for 1 to 12 doors against 2 ** (N + 1) - 2, and simulated locks
  careful    a player that remembers everything needs N + N (N + 1) / 4 presses on average: all codes for 1 to 10 doors, played step by step
  stuck      with a start at 0 and no chance presses, a bonus paid after the press opens 4 doors in 1 of 16 locks and else never
  pseudo     pseudo_count gives the true count for a model that counts, for 300 random histories, and 5/7 for the example of the text (fractions)
  nets       the networks side by side give the outputs and slopes of single PyTorch networks with the same weights
  bonuses    the bonus of each class against loops over single numbers; the error reaches the features of ICM only if there is one loss
  screen     a robot that is paid 1 in front of the screen and 0 elsewhere: its share of time there against the stationary distribution
             of the best policy with 5 % random actions; a robot without bonus: 1/36
  noise      the smallest error that a prediction of 16 random dots can have is 4: a predictor by averages comes down to it from above
  solutions  the printed solutions pass exercise.py, whose expected numbers are worked out by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 after pilot runs (locks: 8 other seeds; television: one run of 6000 steps), before the full run
  P1         with a start at 0, 10 % chance and the bonus, all 30 locks with 24 doors open within 100,000 presses. By chance alone the average is 33 million
  P2         adding the bonus to the high start changes the mean number of presses by less than 15 % for 24 doors
  P3         with a new picture at every step, the prediction error and the count of pictures keep the robot at the screen for more than 90 % of the
             last 3000 of 12,000 steps
  P4         RND spends less than half as much time there in the last 3000 steps as in the first 3000
  P5         ICM stays above 25 % in the last 3000 steps, since nothing in its training removes the dots from the features
  P6         a network trained to 0 in the left half has lost more than half of its start of 10 in the right half after 1000 steps, for all 10 seeds,
             while the bonus of RND is there more than 50 times as large as in the left half
  P7         added after P4 had failed, without a pilot: with 4 dots there are only 16 pictures, and RND can learn all of them. It then spends less than
             10 % of the last 3000 steps at the screen, while the prediction error still keeps the robot there for more than 90 %
  P8         added after P5 had been confirmed, without a pilot: with one loss for actions and prediction, as in the paper, the features are pushed to
             drop what cannot be predicted. The robot spends less than half as much time at the screen in the last 3000 steps as with P5's features
"""
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
LOCKS, DOORS = (4, (4, 8)) if smoke else (30, (4, 8, 12, 16, 24))
LEARNERS, STEPS, SEEDS = (4, 400, 2) if smoke else (20, 12_000, 10)
LOOKS = (0, 30, 100) if smoke else (0, 30, 100, 300, 1000, 3000)
KINDS = {"none": None, "counts": s.Counts, "forward": s.Forward, "ICM": s.ICM, "ICM, one loss": s.JointICM, "RND": s.RND}
HOW = {"bonus": dict(start=0, epsilon=0.1), "start": dict(bonus=0), "both": {}}


def open_locks(job):
    name, doors = job
    return [s.presses_until_open(doors, np.random.default_rng(1000 + i), limit=100_000, **HOW[name]) for i in range(LOCKS)]


def watch(job):
    kind, tv = job
    torch.set_num_threads(1)
    torch.manual_seed(63)
    dots = 4 if tv == "4 dots" else 16
    floor = s.Floor(LEARNERS, tv="noise" if dots == 4 else tv, dots=dots, rng=np.random.default_rng(63))
    rooms, paid = s.wander(floor, KINDS[kind] and KINDS[kind](LEARNERS, 36 + dots), STEPS, np.random.default_rng(64))
    there, parts = rooms == floor.screen, np.array_split(np.arange(STEPS), 24)
    mean = lambda x, w: float(x[w].mean()) if w.any() else None
    return {"kind": kind, "tv": tv, "share": [there[q].mean(0).tolist() for q in np.array_split(np.arange(STEPS), 4)],
            "at screen": [mean(paid[p], there[p]) for p in parts], "elsewhere": [mean(paid[p], ~there[p]) for p in parts],
            "rooms": [len(np.unique(rooms[:, i])) for i in range(LEARNERS)], "heat": [np.bincount(q.ravel(), minlength=36).tolist() for q in np.array_split(rooms, 40)]}


def fade(seed):
    torch.set_num_threads(1)
    return s.fade(seed, LOOKS)


def main():
    results = {"checks": []}
    began = time.time()

    def check(kind, name, ok, detail):
        results["checks"].append({"id": f"63-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)

    # ---------------------------------------------------------------- the lock
    exact = []
    for n in range(1, 13):                                     # expected presses e[d] with d doors open: e[d] = 1 + e[d + 1] / 2 + e[0] / 2
        A, b = np.eye(n), np.ones(n)
        for d in range(n):
            A[d, 0] -= 0.5
            if d + 1 < n:
                A[d, d + 1] -= 0.5
        exact.append(np.linalg.solve(A, b)[0])
    rng = np.random.default_rng(631)
    runs = []
    for _ in range(100 if smoke else 1000):
        lock, t, over = s.Lock(5, rng), 0, False
        while not over:
            over, t = lock.press(int(rng.integers(2)))[2], t + 1
        runs.append(t)
    z = (np.mean(runs) - 62) / (np.std(runs) / len(runs) ** 0.5)
    check("correctness", "random", np.allclose(exact, [2 ** (n + 1) - 2 for n in range(1, 13)]) and abs(z) < 4, f"8 doors {exact[7]:.0f}; 5 doors simulated {np.mean(runs):.1f}, exact 62, {z:.1f} standard errors")

    means = []
    for n in range(1, 11):
        total = 0
        for code in itertools.product((0, 1), repeat=n):
            known, at, t = {}, 0, 0
            while at < n:
                button, t = known.get(at, 0), t + 1
                if button == code[at]:
                    at += 1
                else:
                    known[at], at = 1 - button, 0
            total += t
        means.append(Fraction(total, 2 ** n))
    check("correctness", "careful", all(m == n + Fraction(n * (n + 1), 4) for n, m in enumerate(means, 1)), f"8 doors {float(means[7])}, 10 doors {float(means[9])}")

    n = 160 if smoke else 1600
    opened = np.array([s.presses_until_open(4, np.random.default_rng(i), start=0, limit=300) for i in range(n)])
    fast, z = opened < 300, ((opened < 300).mean() - 1 / 16) / (1 / 16 * 15 / 16 / n) ** 0.5
    check("correctness", "stuck", abs(z) < 4 and (opened[fast] == 4).all(), f"{fast.sum()} of {n} open, expected {n / 16:.0f}, {z:.1f} standard errors; all of them with the first 4 presses")

    # ---------------------------------------------------------------- pseudo-counts
    gap = 0
    for _ in range(300):
        seen = rng.integers(4, size=rng.integers(1, 40))
        x = seen[0]
        k, m = int((seen == x).sum()), len(seen)
        gap = max(gap, abs(s.pseudo_count(Fraction(k, m), Fraction(k + 1, m + 1)) - k)) if k < m else gap
    example = s.pseudo_count(Fraction(1, 2) * Fraction(1, 2), Fraction(2, 3) * Fraction(2, 3))
    check("correctness", "pseudo", gap == 0 and example == Fraction(5, 7), f"largest difference {gap}, example {example}")

    # ---------------------------------------------------------------- the networks and the bonuses
    torch.manual_seed(5)
    nets = s.Nets(3, 7, 9, 4)
    single = [nn.Sequential(nn.Linear(7, 9), nn.ReLU(), nn.Linear(9, 4)) for _ in range(3)]
    with torch.no_grad():
        for i, net in enumerate(single):
            for layer, w, b in zip((net[0], net[2]), nets.w, nets.b):
                layer.weight.copy_(w[i].T)
                b[i] = torch.randn_like(b[i])
                layer.bias.copy_(b[i, 0])
    x = torch.randn(3, 7)
    y, y1 = nets(x), torch.stack([net(x[i]) for i, net in enumerate(single)])
    (y ** 2).sum().backward()
    (y1 ** 2).sum().backward()
    gap = max([(y - y1).abs().max().item()] + [(nets.w[k].grad[i].T - single[i][2 * k].weight.grad).abs().max().item() for i in range(3) for k in range(2)])
    check("correctness", "nets", gap < 1e-5, f"largest difference {gap:.0e}")

    a_x, a_new, action = rng.integers(2, size=(2, 2, 52)).astype(np.float32).tolist() + [np.array([3, 0])]
    a_x, a_new = np.array(a_x, np.float32), np.array(a_new, np.float32)
    counts = s.Counts(2, 52)
    got = [counts(a_x, action, a_new).tolist(), counts(a_x, action, a_new).tolist(), counts(a_x, action, a_new[::-1].copy()).tolist()]
    fine = np.allclose(got, [[1, 1], [2 ** -0.5] * 2, [1, 1]])
    single_net = lambda net, i, v: [float(z) for z in forward_by_hand(net, i, v)]
    gaps = []
    for kind in ("forward", "RND", "ICM"):
        torch.manual_seed(7)
        curious = KINDS[kind](2, 52)
        want = []
        for i in range(2):
            pushed = [float(k == action[i]) for k in range(5)]
            if kind == "forward":
                out, goal, scale = single_net(curious.model, i, a_x[i].tolist() + pushed), a_new[i], 1
            elif kind == "RND":
                out, goal, scale = single_net(curious.model, i, a_new[i].tolist()), single_net(curious.target, i, a_new[i].tolist()), 16
            else:
                out, goal, scale = single_net(curious.model, i, single_net(curious.features, i, a_x[i].tolist()) + pushed), single_net(curious.features, i, a_new[i].tolist()), 16
            want.append(sum((p - g) ** 2 for p, g in zip(out, goal)) / scale)
        gaps.append(np.abs(curious(a_x, action, a_new) / np.array(want) - 1).max())
    reached = []
    for kind in (s.ICM, s.JointICM):
        curious = kind(2, 52)
        error, _ = curious.errors(torch.from_numpy(a_x), torch.eye(5)[action], torch.from_numpy(a_new))
        error.sum().backward()
        reached.append(any(p.grad is not None and p.grad.abs().max() > 0 for p in curious.features.parameters()))
    check("correctness", "bonuses", fine and max(gaps) < 1e-4 and reached == [False, True], f"largest relative difference {max(gaps):.0e}")

    # ---------------------------------------------------------------- the floor
    A = np.zeros((36, 36))
    for r, c in itertools.product(range(6), repeat=2):         # best policy: go to room (1, 1) and press there; 5 % of the actions are random
        to = [(max(r - 1, 0), c), (min(r + 1, 5), c), (r, max(c - 1, 0)), (r, min(c + 1, 5)), (r, c)]
        best = 4 if (r, c) == (1, 1) else 0 if r > 1 else 1 if r < 1 else 2 if c > 1 else 3
        for k, (r2, c2) in enumerate(to):
            A[6 * r + c, 6 * r2 + c2] += 0.95 * (k == best) + 0.01
    glued = np.linalg.matrix_power(A, 4096)[0, 7]
    steps = 1500 if smoke else 4000
    floor = s.Floor(20, tv="noise", rng=np.random.default_rng(1))
    rooms, _ = s.wander(floor, lambda x, a, x_new: (floor.room == 7) * 1.0, steps, np.random.default_rng(2))
    stuck = (rooms[steps // 2:] == 7).mean(0)
    floor = s.Floor(20, rng=np.random.default_rng(1))
    rooms, _ = s.wander(floor, None, steps, np.random.default_rng(2))
    free = (rooms[steps // 2:] == 7).mean(0)
    error = [x.std(ddof=1) / 20 ** 0.5 for x in (stuck, free)]
    check("correctness", "screen", abs(stuck.mean() - glued) < 4 * error[0] and abs(free.mean() - 1 / 36) < 4 * error[1], f"paid at the screen {stuck.mean():.4f} +- {error[0]:.4f}, exact {glued:.4f}; no bonus {free.mean():.4f} +- {error[1]:.4f}, exact {1 / 36:.4f}")

    floor = s.Floor(1000, tv="noise", rng=np.random.default_rng(3))
    average, wrong = np.zeros((1000, 16)), []
    for t in range(1, 401):                                    # the error of the average of t - 1 pictures is 4 (1 + 1 / (t - 1))
        dots = floor.new_picture()
        wrong.append(((dots - average) ** 2).sum(1).mean())
        average += (dots - average) / t
    late, want = np.mean(wrong[200:]), np.mean([4 * (1 + 1 / t) for t in range(200, 400)])
    check("correctness", "noise", abs(late - want) < 0.02 and want > 4, f"{late:.3f}, expected {want:.3f}, limit 4")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ---------------------------------------------------------------- the learners
    jobs = [("forward", "noise"), ("RND", "noise"), ("ICM", "noise"), ("ICM, one loss", "noise"), ("counts", "noise"), ("forward", "remote"), ("RND", "remote"), ("ICM", "remote"), ("counts", "remote"),
            ("forward", "off"), ("RND", "off"), ("ICM", "off"), ("counts", "off"), ("none", "off"),
            ("RND", "4 dots"), ("forward", "4 dots")]
    with ProcessPoolExecutor(2, get_context("spawn")) as pool:
        locks = {f"{name} {n}": x for (name, n), x in zip([(k, n) for k in HOW for n in DOORS], pool.map(open_locks, [(k, n) for k in HOW for n in DOORS]))}
        floors = list(pool.map(watch, jobs))
        faded = np.array(list(pool.map(fade, range(SEEDS))))   # seed, look, (value left, value right, bonus left, bonus right)
    presses = {k: [float(np.mean(x)), float(np.std(x, ddof=1) / len(x) ** 0.5), int(max(x))] for k, x in locks.items()}
    share = {f"{f['kind']} {f['tv']}": [[float(np.mean(q)), float(np.std(q, ddof=1) / LEARNERS ** 0.5)] for q in f["share"]] for f in floors}
    print("      presses: mean, standard error, most", {k: np.round(x, 1).tolist() for k, x in presses.items()})
    for f in floors:
        print("      share by quarter", f["kind"], f["tv"], np.round(share[f"{f['kind']} {f['tv']}"], 3).tolist(), "bonus at the screen", [x and round(x, 4) for x in f["at screen"][::6] + f["at screen"][-1:]], "elsewhere", [x and round(x, 5) for x in f["elsewhere"][::6] + f["elsewhere"][-1:]], "fewest rooms", min(f["rooms"]))
    print("      fading, mean over seeds:", dict(zip(LOOKS, np.round(faded.mean(0), 6).tolist())))
    results.update(steps=STEPS, locks=locks, presses=presses, floors=floors, share=share, looks=LOOKS, faded=faded.tolist(), glued=float(glued), exact=exact)
    if not smoke:
        ratio = faded[:, LOOKS.index(1000), 3] / faded[:, LOOKS.index(1000), 2]
        right = faded[:, LOOKS.index(1000), 1]
        last = lambda name: share[name][3][0]
        check("prediction", "P1", presses["bonus 24"][2] < 100_000, f"most presses {presses['bonus 24'][2]}, mean {presses['bonus 24'][0]:.0f}")
        change = presses["both 24"][0] / presses["start 24"][0] - 1
        check("prediction", "P2", abs(change) < 0.15, f"{100 * change:.0f} %")
        check("prediction", "P3", last("forward noise") > 0.9 and last("counts noise") > 0.9, f"prediction error {last('forward noise'):.3f}, counts {last('counts noise'):.3f}")
        check("prediction", "P4", last("RND noise") < share["RND noise"][0][0] / 2, f"first quarter {share['RND noise'][0][0]:.3f}, last {last('RND noise'):.3f}")
        check("prediction", "P5", last("ICM noise") > 0.25, f"{last('ICM noise'):.3f} +- {share['ICM noise'][3][1]:.3f}")
        check("prediction", "P6", right.max() < 5 and ratio.min() > 50, f"value on the right {right.min():.2f} to {right.max():.2f}; bonus right / left at least {ratio.min():.0f}")
        check("prediction", "P7", last("RND 4 dots") < 0.1 and last("forward 4 dots") > 0.9, f"RND {last('RND 4 dots'):.3f} +- {share['RND 4 dots'][3][1]:.3f}, prediction error {last('forward 4 dots'):.3f}")
        check("prediction", "P8", last("ICM, one loss noise") < last("ICM noise") / 2, f"{last('ICM, one loss noise'):.3f} +- {share['ICM, one loss noise'][3][1]:.3f} against {last('ICM noise'):.3f}")
    ok, detail = text(results)
    check("correctness", "text", ok, detail)
    results["minutes"] = (time.time() - began) / 60
    if not smoke:
        (here / "data").mkdir(exist_ok=True)
        (here / "data/heat.json").write_text(json.dumps({f"{f['kind']} {f['tv']}": f["heat"] for f in floors}) + "\n")
    for f in floors:
        del f["heat"]
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def forward_by_hand(net, i, v):
    for k in range(len(net.w)):
        w, b = net.w[k][i].tolist(), net.b[k][i, 0].tolist()
        v = [b[n] + sum(v[m] * w[m][n] for m in range(len(v))) for n in range(len(b))]
        if k + 1 < len(net.w):
            v = [max(0.0, z) for z in v]
    return v


def text(r):
    """Numbers typed in the text against results."""
    want = {"chance": [510, 33554430], "careful": [26, 174]}
    real = {"chance": [round(r["exact"][7]), 2 ** 25 - 2], "careful": [8 + 8 * 9 / 4, 24 + 24 * 25 / 4]}
    if not smoke:
        faded, looks = np.array(r["faded"]), list(r["looks"])
        k = looks.index(1000)
        floors = {(f["kind"], f["tv"]): f for f in r["floors"]}
        quarters = lambda name: [round(100 * q[0], 1) for q in r["share"][name]]
        want |= {"stuck": 101, "presses": [18600, 542, 551], "slow": [271, 1784], "fade": [-0.56, -0.31], "ratio": 179, "glued": 95.9,
                 "forward": [78.4, 95.4, 95.3, 95.6], "counts": [89.6, 95.6, 94.6, 93.4], "ICM": [30.7, 48.9, 62.8, 63.2], "ICM, one loss": [19.8, 5.6, 4.8, 4.3], "few": [5.4, 95.6], "RND": [17.7, 26.0, 38.0, 48.6],
                 "remote": [95.5, 94.0, 68.9, 50.6], "off": [2.7, 2.8], "RND bonus": [0.032, 0.003], "RND times": 20, "ICM times": 2}
        real |= {"stuck": int(next(c["detail"] for c in r["checks"] if c["id"] == "63-stuck").split()[0]), "presses": [round(r["presses"]["bonus 24"][0], -2), round(r["presses"]["start 24"][0]), round(r["presses"]["both 24"][0])], "slow": [round(r["presses"][f"bonus {n}"][0]) for n in (4, 8)],
                 "fade": [round(faded[:, k, 1].mean(), 2), round(faded[:, k, 1].max(), 2)], "ratio": int((faded[:, k, 3] / faded[:, k, 2]).min()), "glued": round(100 * r["glued"], 1),
                 **{name: quarters(f"{name} noise") for name in ("forward", "counts", "ICM", "ICM, one loss", "RND")}, "few": [quarters(f"{name} 4 dots")[3] for name in ("RND", "forward")], "remote": [quarters(f"{name} remote")[3] for name in ("forward", "counts", "ICM", "RND")],
                 "off": [f([quarters(f"{name} off")[3] for name in ("forward", "counts", "ICM", "RND")]) for f in (min, max)],
                 "RND bonus": [round(floors["RND", "noise"]["at screen"][i], 3) for i in (0, -1)],
                 "RND times": 5 * round(np.mean(floors["RND", "noise"]["at screen"][18:]) / np.mean(floors["RND", "noise"]["elsewhere"][18:]) / 5),
                 "ICM times": round(np.mean(floors["ICM", "noise"]["at screen"][18:]) / np.mean(floors["ICM", "noise"]["elsewhere"][18:]))}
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
