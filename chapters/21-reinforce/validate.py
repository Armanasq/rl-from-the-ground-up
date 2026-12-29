"""Checks of chapter 21.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  to go      returns worked out by hand, with and without a discount, one run at a time and as arrays
  slopes     the slope of a weighted run against PyTorch's automatic derivative, and the array version against the loop
  sockets    the noise of the two estimates and the best baseline, worked out by hand: with 10.5 both tries give 0.25
  noise      the noise of six estimates in the flat, from 20 000 to 200 000 simulated runs, against linear equations (exact.py), in standard errors
  no bias    the average of all six against the exact slopes of chapter 20, all 32 knobs, in standard errors
  best       no other baseline has less noise: 200 random changes of the best one, in the linear equations
  past       rewards earned before an action, times its slope, average to zero
  own run    subtracting the average of N runs that include the own run shrinks the estimate by 1 - 1/N
  worth      the value of a policy by sweeps, as many as moves are allowed, against the equations of chapter 07 for 20 random policies
  classroom  learners side by side against learners in a loop, after 100 runs
  network    a network with one weight per state and action is the table: same slope from policy_loss as from slope()
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 before the runs they speak about. Pilots with 2 seeds (CartPole) and 50 learners (flat) were seen before P2 and P3
  P1         two sockets: a baseline 5 below the best one leaves at least 5 % of the learners at the worse socket after 200 tries, a baseline 5 above it
             less than 1 %, although the noise is the same. 2000 learners, so a share of 5 % is known to 0.5 %
  P2         flat, each method with its own best step size, average value over 1000 runs: the learned table of values gains less than 0.3 over no baseline.
             The scatter in the pilot gives a standard error of 0.1 for 200 learners, so a gain of 0.3 can be seen
  P3         CartPole, 50 000 moves, each method with its own best step size, new seeds: with a learned value as baseline the runs among the last 10 000
             moves are at least 100 moves longer than without a baseline. The scatter in the pilot is about 100 per seed, so 10 seeds can see about 90
  P4         CartPole: subtracting the mean and dividing by the scatter within the run is wrong on average, and still reaches at least 80 % of the length that
             the learned value reaches
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import exact
import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}
torch.set_num_threads(1)


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"21-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- the noise from linear equations
def noises(P, R, policy):
    """Exact numbers for one policy: slope, best baselines, and how many runs make the noise as large as the slope."""
    g = s.twenty["gradient"](P, R, policy, 1)
    v, _ = s.values(P, R, policy, 1)
    size = (g ** 2).sum()
    Y2, GY2, G2Y2 = exact.whole(P, R, policy)
    raw = exact.to_go(P, R, policy, np.zeros(len(P)))[1][0]
    one = exact.to_go(P, R, policy, np.ones(len(P)))[1][0]
    C = s.twenty["visits"](P, policy, 1) * (1 - (policy ** 2).sum(axis=1))             # average of |Y_s|^2
    B = (raw + C - one) / 2                                                             # average of X_s . Y_s, from |X - bY|^2 at b = 0 and 1
    f = lambda b: exact.to_go(P, R, policy, np.broadcast_to(b, len(P)))[1][0].sum() - size
    constant, best = B.sum() / C.sum(), B / C
    noise = {"whole": G2Y2 - size, "whole, constant": G2Y2 - GY2 ** 2 / Y2 - size, "to go": f(0), "to go, constant": f(constant), "to go, v": f(v), "to go, best": f(best)}
    return {"value": v[0], "slope": g, "size": size, "whole b": GY2 / Y2, "constant": constant, "best": best, "v": v, "noise": noise, "runs": {k: x / size for k, x in noise.items()}, "f": f}


def cartpole(job):
    baseline, lr, seed, moves = job
    torch.set_num_threads(1)
    lengths = np.array(s.train(gym.make("CartPole-v1"), moves, seed, baseline, lr)[2])
    end = lengths.cumsum()
    return [float(lengths[(end > a) & (end <= a + moves / 25)].mean()) if ((end > a) & (end <= a + moves / 25)).any() else np.nan for a in np.arange(25) * moves / 25], float(lengths[end > 0.8 * moves].mean())


def main():
    rng = np.random.default_rng(210)
    # ------------------------------------------------------------ returns
    arrays = s.to_go(np.array([[-1.0], [-1], [10]]), 0.5)[:, 0]
    check("correctness", "to go", s.returns_to_go([-1, -1, 10]) == [8, 9, 10] and np.allclose(s.returns_to_go([-1, -1, 10], 0.5), [1, 4, 10]) and np.allclose(arrays, [1, 4, 10]), "8, 9, 10, and 1, 4, 10 with a discount of 0.5")

    # ------------------------------------------------------------ slopes of runs
    P, R = s.flat()
    even = np.full((8, 4), 0.25)
    gap = 0
    for _ in range(20):
        h = rng.normal(size=(8, 4))
        steps = s.run(P, R, s.softmax(h), rng)
        weights = rng.normal(size=len(steps))
        t = torch.tensor(h, requires_grad=True)
        rooms, moves = [x for x, _, _ in steps], [x for _, x, _ in steps]
        (torch.tensor(weights) * torch.log_softmax(t, 1)[rooms, moves]).sum().backward()
        loop = s.slope(steps, s.softmax(h), weights)
        table = s.slopes(np.array(rooms)[:, None], np.array(moves)[:, None], np.ones((len(steps), 1), bool), weights[:, None], s.softmax(h))[0]
        gap = max(gap, np.abs(loop - t.grad.numpy()).max(), np.abs(loop - table).max())
    check("correctness", "slopes", gap < 1e-12, f"largest difference {gap:.0e} in 20 runs")

    # ------------------------------------------------------------ two sockets
    pay, both = np.array([10, 11]), {}
    for b in (0, 10.5):
        tries = [(pay[a] - b) * s.log_slope(np.array([0.5, 0.5]), a)[1] for a in (0, 1)]
        both[b] = (np.mean(tries), np.std(tries))
    best_b = lambda p: (p * 10 + (1 - p) * 11)                       # by hand; the payment of the rarer action counts more
    noise = lambda p, b: p * (1 - p) * ((11 - b) * (1 - p) + (10 - b) * p) ** 2                  # variance of the slope for the second preference
    ps = np.linspace(0.02, 0.98, 49)
    grid = np.linspace(5, 16, 1101)
    found = np.array([grid[np.argmin(noise(p, grid))] for p in ps])
    check("correctness", "sockets", np.allclose(both[0], [0.25, 5.25]) and np.allclose(both[10.5], [0.25, 0]) and np.abs(found - best_b(ps)).max() < 0.011 and np.allclose(noise(ps, best_b(ps) - 5), noise(ps, best_b(ps) + 5)),
          f"average and scatter of the slope {both[0][0]:.2f}, {both[0][1]:.2f} without a baseline and {both[10.5][0]:.2f}, {both[10.5][1]:.2f} with 10.5")
    learners, start = 200 if smoke else 2000, time.time()
    paths = {name: s.two_sockets(pay, b, 0.1, 200, learners, rng) for name, b in (("none", lambda p: 0), ("fixed", lambda p: 10.5), ("below", lambda p: best_b(p) - 5), ("above", lambda p: best_b(p) + 5))}
    wrong = {name: float((path[-1] < 0.5).mean()) for name, path in paths.items()}
    stuck = {name: float((path[-1] < 0.05).mean()) for name, path in paths.items()}
    print("      two sockets, share that prefers the worse one after 200 tries:", wrong, "with more than 95 %:", stuck, "average share of the better one:", {k: round(float(x[-1].mean()), 3) for k, x in paths.items()})

    # ------------------------------------------------------------ the noise in the flat
    e = noises(P, R, even)
    n = 20_000 if smoke else 200_000
    sums = {}
    for _ in range(n // 10_000):
        state, action, reward, going = s.many_runs(P, R, even, 10_000, rng)
        back = s.to_go(reward)
        Y = s.slopes(state, action, going, np.ones_like(back), even)
        X, Z = s.slopes(state, action, going, back, even), s.slopes(state, action, going, np.broadcast_to(back[0], back.shape), even)
        shift = lambda b: X - np.broadcast_to(b, 8)[None, :, None] * Y
        for name, x in {"whole": Z, "whole, constant": Z - e["whole b"] * Y, "to go": X, "to go, constant": shift(e["constant"]), "to go, v": shift(e["v"]), "to go, best": shift(e["best"]), "past": Z - X}.items():
            square = ((x - e["slope"]) ** 2).sum(axis=(1, 2))
            sums.setdefault(name, []).append([x.mean(axis=0), (x ** 2).mean(axis=0), square.mean(), (square ** 2).mean()])
    off, bias, scatter = {}, {}, {}
    for name, rows in sums.items():
        mean, second, square, fourth = [np.mean([row[i] for row in rows], axis=0) for i in range(4)]
        sd = np.sqrt(second - mean ** 2)
        scatter[name] = float(sd[0, 3])
        bias[name] = float(np.abs((mean - (0 if name == "past" else e["slope"])) / (sd / n ** 0.5)).max())
        if name != "past":
            off[name] = float(abs(square - e["noise"][name]) / ((fourth - square ** 2) / n) ** 0.5)
    check("correctness", "noise", max(off.values()) < 4, f"{n} runs, differences in standard errors: { {k: round(x, 1) for k, x in off.items()} }")
    past = bias.pop("past")
    check("correctness", "no bias", max(bias.values()) < 4.5, f"largest of 32 differences in standard errors: { {k: round(x, 1) for k, x in bias.items()} }")
    check("correctness", "past", past < 4.5, f"largest of 32 averages is {past:.1f} standard errors from 0")
    more = min(e["f"](e["best"] + rng.normal(size=8) * rng.choice([0.01, 0.1, 1])) - e["noise"]["to go, best"] for _ in range(200))
    flat_best = min(e["f"](b) for b in np.linspace(-40, 0, 81))
    check("correctness", "best", more > 0 and flat_best >= e["noise"]["to go, constant"] - 1e-6, f"every change adds noise, at least {more:.1e}; best constant {e['constant']:.2f}")
    print("      even policy: runs", {k: round(x, 1) for k, x in e["runs"].items()}, "scatter of right in A", {k: round(x, 1) for k, x in scatter.items()})
    print("      best baseline per room", e["best"].round(1), "values", e["v"].round(1), "best constant for the whole return", round(e["whole b"], 1))
    climb, h = {}, np.zeros((8, 4))
    for k in range(1001):
        if k in (0, 1, 10, 30, 100, 300, 1000):
            climb[k] = noises(P, R, s.softmax(h))
            print(f"      after {k} exact steps, value {climb[k]['value']:.2f}: runs", {a: round(x) for a, x in climb[k]["runs"].items()})
        h = h + 0.1 * s.twenty["gradient"](P, R, s.softmax(h), 1)

    # ------------------------------------------------------------ baselines that are not allowed
    N, groups = 5, 4000 if smoke else 40_000
    state, action, reward, going = s.many_runs(P, R, even, min(N * groups, 50_000), rng)
    back = s.to_go(reward)
    total, Y = back[0], s.slopes(state, action, going, np.ones_like(back), even)
    group = total.reshape(-1, N)
    x = ((group - group.mean(axis=1, keepdims=True)).reshape(-1)[:, None, None] * Y).reshape(-1, N, 8, 4).mean(axis=1)
    dev = np.abs((x.mean(axis=0) - (1 - 1 / N) * e["slope"]) / (x.std(axis=0) / len(x) ** 0.5)).max()
    along = (x * e["slope"]).sum(axis=(1, 2)) / e["size"]             # 1 would be unbiased
    check("correctness", "own run", dev < 4.5 and abs(along.mean() - 0.8) < 4 * along.std() / len(x) ** 0.5, f"factor {along.mean():.3f} with a standard error of {along.std() / len(x) ** 0.5:.3f} against 0.8, largest of 32 differences {dev:.1f} standard errors")
    length = going.sum(axis=0)
    mean = (back * going).sum(axis=0) / length
    x = s.slopes(state, action, going, back - mean, even)
    within, error = x.mean(axis=0), x.std(axis=0) / len(length) ** 0.5
    results["within run"] = {"cosine": float((within * e["slope"]).sum() / np.linalg.norm(within) / e["size"] ** 0.5), "factor": float(np.linalg.norm(within) / e["size"] ** 0.5), "down in D": [float(within[3, 1]), float(error[3, 1]), float(e["slope"][3, 1])], "down in C": [float(within[2, 1]), float(error[2, 1]), float(e["slope"][2, 1])]}
    print("      minus the average of the own run:", results["within run"])

    # ------------------------------------------------------------ learning in the flat
    loops, size = 10 if smoke else 200, 200 if smoke else 2000
    alone = np.array([s.values(P, R, s.softmax(s.reinforce(P, R, 100, 0.01, rng, beta=0.1)[0]), 1)[0][0] for _ in range(loops)])
    J = lambda path: s.worth(P, R, path)
    gap = max(abs(s.worth(P, R, s.softmax(h), 20_000) - s.values(P, R, s.softmax(h), 1)[0][0]) for h in rng.normal(size=(20, 8, 4)))
    check("correctness", "worth", gap < 1e-6 and abs(J(even) - e["value"]) < 1e-3, f"with 20 000 moves, largest difference to the solved equations {gap:.0e}; the even policy with 300 moves {J(even):.4f}")
    together = J(s.classroom(P, R, size, 100, 0.01, rng, beta=0.1)[0])[-1]
    gap = (alone.mean() - together.mean()) / np.sqrt(alone.var() / loops + together.var() / size)
    check("correctness", "classroom", abs(gap) < 4, f"value after 100 runs {alone.mean():.2f} alone and {together.mean():.2f} side by side, {abs(gap):.1f} standard errors")
    methods = {"whole return": dict(use="whole"), "return to go": {}, "table of averages": dict(beta=0.1)}
    flat_curves, area, cuts = {}, {}, {}
    for name, more in methods.items():
        for alpha in ((0.01,) if smoke else (0.003, 0.01, 0.03, 0.1)):
            if name == "whole return" and alpha > 0.01:
                continue                                              # in the pilot half of these learners never got out of the flat again
            path, _, cuts[name, alpha] = s.classroom(P, R, 20 if smoke else 200, 100 if smoke else 1000, alpha, np.random.default_rng(1), **more)
            flat_curves[name, alpha] = J(path)
            a = flat_curves[name, alpha].mean(axis=0)
            area[name, alpha] = (a.mean(), a.std() / len(a) ** 0.5)
            print(f"      flat, {name}, step {alpha}: average value {a.mean():.2f} +- {area[name, alpha][1]:.2f}, at the end {flat_curves[name, alpha][-1].mean():.2f}, {cuts[name, alpha]} runs cut, {(flat_curves[name, alpha][-1] < -25).mean():.1%} of the learners worse than at the start", flush=True)
    top = {name: max((a for m, a in area if m == name), key=lambda a: area[name, a][0]) for name in methods}

    # ------------------------------------------------------------ a network that is a table
    net = torch.nn.Linear(8, 4, bias=False).double()
    steps = s.run(P, R, even, rng)
    with torch.no_grad():
        net.weight.copy_(torch.tensor(h.T))
    rooms, moves = [x for x, _, _ in steps], torch.tensor([int(x) for _, x, _ in steps])
    weights = np.array(s.returns_to_go([x for _, _, x in steps]))
    s.policy_loss(net, torch.eye(8, dtype=torch.float64)[rooms], moves, torch.tensor(weights)).backward()
    gap = np.abs(-net.weight.grad.numpy().T - s.slope(steps, s.softmax(h), weights)).max()
    check("correctness", "network", gap < 1e-9 * np.abs(weights).max(), f"largest difference {gap:.0e}")

    # ------------------------------------------------------------ CartPole
    kinds, lrs, moves = ("none", "average", "value", "within run"), ((0.01,) if smoke else (0.001, 0.003, 0.01, 0.03)), 2500 if smoke else 50_000
    start = time.time()
    with get_context("spawn").Pool(2) as pool:
        jobs = [(k, lr, seed, moves) for k in kinds for lr in lrs for seed in range(2 if smoke else 5)]
        tuned = dict(zip(jobs, pool.map(cartpole, jobs, chunksize=1)))
        choice = {k: max(lrs, key=lambda lr: np.mean([x[1] for j, x in tuned.items() if j[:2] == (k, lr)])) for k in kinds}
        fresh = [(k, choice[k], seed, moves) for k in kinds for seed in range(100, 102 if smoke else 110)]
        final = dict(zip(fresh, pool.map(cartpole, fresh, chunksize=1)))
    last = {k: np.array([x[1] for j, x in final.items() if j[0] == k]) for k in kinds}
    for k in kinds:
        print(f"      CartPole, {k}: tuning", {lr: round(np.mean([x[1] for j, x in tuned.items() if j[:2] == (k, lr)])) for lr in lrs}, f"new seeds {last[k].mean():.0f} +- {last[k].std(ddof=1) / len(last[k]) ** 0.5:.0f}", last[k].round().astype(int))
    print(f"      CartPole took {time.time() - start:.0f} s", flush=True)

    # ------------------------------------------------------------ the noise with a network
    env = gym.make("CartPole-v1")
    net, critic, _ = s.train(env, 2000 if smoke else 10_000, 0, "value", 0.01)
    runs = [s.play(env, net, rng) for _ in range(20 if smoke else 400)]
    backs = [torch.tensor(s.returns_to_go(r, 0.99), dtype=torch.float32) for _, _, r in runs]
    average = float(torch.cat(backs).mean())
    network = {}
    for name, weigh in {"none": lambda x, G: G, "average": lambda x, G: G - average, "value": lambda x, G: G - critic(x)[:, 0].detach(), "within run": lambda x, G: (G - G.mean()) / (G.std() + 1e-8)}.items():
        rows = []
        for (states, actions, _), G in zip(runs, backs):
            grads = torch.autograd.grad(s.policy_loss(net, states, actions, weigh(states, G)), net.parameters())
            rows.append(-torch.cat([x.flatten() for x in grads]).numpy())
        rows = np.array(rows, dtype=float)
        noise = rows.var(axis=0, ddof=1).sum()
        size = (rows.mean(axis=0) ** 2).sum() - noise / len(rows)     # the square of the average is too large by its own noise
        network[name] = {"runs": noise / size, "noise": noise, "mean": rows.mean(axis=0)}
    cosine = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    print("      CartPole network after 10 000 moves, average length", np.mean([len(r) for _, _, r in runs]), "runs", {k: round(x["runs"], 1) for k, x in network.items()}, "cosines with the value version", {k: round(cosine(x["mean"], network["value"]["mean"]), 2) for k, x in network.items()})
    print("      noise against no baseline:", {k: round(x["noise"] / network["none"]["noise"], 3) for k, x in network.items()})
    results["network"] = {k: [x["runs"], x["noise"] / network["none"]["noise"], cosine(x["mean"], network["value"]["mean"])] for k, x in network.items()}
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ predictions, files
    check("prediction", "P1", wrong["below"] >= 0.05 and wrong["above"] < 0.01, f"{wrong['below']:.1%} below, {wrong['above']:.1%} above")
    if not smoke:                                                     # the smoke run is too short to decide these
        a, b = [area[k, top[k]] for k in ("table of averages", "return to go")]
        check("prediction", "P2", a[0] - b[0] < 0.3, f"{a[0]:.2f} against {b[0]:.2f}, standard error of the difference {np.hypot(a[1], b[1]):.2f}")
        check("prediction", "P3", last["value"].mean() - last["none"].mean() >= 100, f"{last['value'].mean():.0f} against {last['none'].mean():.0f}")
        check("prediction", "P4", last["within run"].mean() >= 0.8 * last["value"].mean(), f"{last['within run'].mean():.0f} against {last['value'].mean():.0f}")
        np.savez_compressed(here / "data/figures.npz", **{f"cart {k}": np.array([x[0] for j, x in final.items() if j[0] == k]) for k in kinds},
                            climb_steps=list(climb), **{f"runs {k}": [c["runs"][k] for c in climb.values()] for k in e["runs"]}, climb_value=[c["value"] for c in climb.values()],
                            **{f"flat {k}": np.array([flat_curves[k, top[k]].mean(axis=1), flat_curves[k, top[k]].std(axis=1) / 200 ** 0.5]) for k in methods})
        table = {room: {move: [[round(float(P[i, j, k]), 10), [*s.twenty["ROOMS"], "s", "x", "c"][k], float(R[i, j, k])] for k in np.flatnonzero(P[i, j])] for j, move in enumerate(s.twenty["MOVES"])} for i, room in enumerate(s.twenty["ROOMS"])}
        (here / "data/reinforce.json").write_text(json.dumps({"map": s.twenty["six"]["MAP"], "next": table, "slope": round(float(e["slope"][0, 3]), 4), "v": e["v"].round(4).tolist(), "best": e["best"].round(4).tolist(), "wholeConstant": round(float(e["whole b"]), 4), "constant": round(float(e["constant"]), 4), "scatter": {k: round(x, 1) for k, x in scatter.items()}}) + "\n")
    results.update(lost={f"{k}, {a}": float((x[-1] < -25).mean()) for (k, a), x in flat_curves.items()}, end={f"{k}, {a}": float(x[-1].mean()) for (k, a), x in flat_curves.items()}, wrong=wrong, stuck=stuck, better={k: float(x[-1].mean()) for k, x in paths.items()}, runs=e["runs"], scatter=scatter, best=e["best"].tolist(), constant=e["constant"], whole=e["whole b"], climb={k: {"value": c["value"], **c["runs"]} for k, c in climb.items()}, area={f"{k}, {a}": x for (k, a), x in area.items()}, cuts={f"{k}, {a}": x for (k, a), x in cuts.items()}, choice=choice, last={k: x.tolist() for k, x in last.items()}, tuned={f"{k}, {lr}, {seed}": x[1] for (k, lr, seed, _), x in tuned.items()})
    text(results)
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def text(r):
    """The numbers typed in the text, against the ones computed here."""
    P, R = s.flat()
    even = np.full((8, 4), 0.25)
    e = noises(P, R, even)
    own = [(0, 0, -1), (0, 1, -1), (3, 1, -1), (5, 3, -1), (6, 3, -1), (7, 3, 10)]
    back = s.returns_to_go([x for _, _, x in own])
    runs = lambda k, *names: [int(round(r["climb"][k][name])) for name in names]
    names = ("to go", "to go, constant", "to go, v", "to go, best")
    want = {"own run": [5, 6, 7, 8, 9, 10], "own slope": [2.25, 3.25, -2.75, -2.75], "exact in A": [-0.78, -2.86, -1.99, 5.63], "even": [252, 87, 46], "even, all": [87, 48, 46, 46], "100": [399, 315, 285, 256], "300": [691, 292, 265, 222], "300 whole": 342, "300 value": 3.64, "down in C": -0.31}
    real = {"own run": back, "own slope": s.slope(own, even, back)[0].tolist(), "exact in A": np.round(e["slope"][0] + 1e-9, 2).tolist(), "even": runs(0, "whole", "to go", "to go, v"), "even, all": runs(0, *names), "100": runs(100, *names), "300": runs(300, *names), "300 whole": runs(300, "whole")[0],
            "300 value": round(r["climb"][300]["value"], 2), "down in C": round(float(e["slope"][2, 1]), 2)}
    if not smoke:
        want |= {"sockets": [40, 0, 19, 17], "within": [0.98, 0.5, 0.28], "flat": [-0.40, 0.41, 0.81, 0.16], "flat at 0.01": [-0.40, -0.44], "lost": [5, 14, 18], "steps": [0.003] * 4, "cart": [264, 34, 448, 24, 454, 16, 410, 20], "network noise": ["a third", "a fifth"]}
        flat = {k: r["area"][k] for k in ("return to go, 0.01", "table of averages, 0.03", "table of averages, 0.01")}
        a, b, c = flat.values()
        real |= {"sockets": [int(round(100 * r["wrong"][k])) for k in ("none", "fixed", "below", "above")], "within": [round(r["within run"][k], 2) for k in ("cosine", "factor")] + [round(r["within run"]["down in C"][0], 2)],
                 "flat": [round(a[0], 2), round(b[0], 2), round(b[0] - a[0], 2), round(float(np.hypot(a[1], b[1])), 2)], "flat at 0.01": [round(a[0], 2), round(c[0], 2)], "lost": [int(round(200 * r["lost"][k])) for k in ("return to go, 0.03", "table of averages, 0.1", "whole return, 0.01")],
                 "steps": list(r["choice"].values()), "cart": [int(round(f(r["last"][k]))) for k in ("none", "average", "value", "within run") for f in (np.mean, lambda x: np.std(x, ddof=1) / len(x) ** 0.5)], "network noise": [word if abs(r["network"][k][1] - x) < 0.05 else r["network"][k][1] for k, x, word in (("average", 1 / 3, "a third"), ("value", 1 / 5, "a fifth"))]}
    wrong = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
    check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))


if __name__ == "__main__":
    main()
