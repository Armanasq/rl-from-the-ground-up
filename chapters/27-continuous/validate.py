"""Checks of chapter 27.   python validate.py [--smoke | --text [--drift]]

correctness  must pass; compared with answers that scratch.py did not produce
  best rule  the rail by hand (k = 0.5, P = 5), and random worlds with 3 states and 2 actions against scipy's solver and against a search over all gains
  value      the value of a noisy linear rule, and of single actions, against simulated runs, in a world with 2 states and 2 actions
  buttons    the loss from a choice of buttons, 40 h^2 / 12, against simulated runs
  density    by hand, against torch.distributions, and the volume under it for an action with two parts
  slopes     the policy gradient with exact values and with returns, against numerical derivatives of the exact value, in standard errors
  squash     the area under the density of tanh(u) in action space, its share close to the end of the range, and torch.distributions
  far out    ln(1 - tanh(u)^2) up to u = 40 against 60-digit arithmetic
  cut off    the average slope from clipped numbers, -0.399 / spread at the end of the range, and 0 for the numbers that were drawn
  pendulum   our pendulums against Gymnasium's, move by move
  ratio      before the first step every ratio is 1, for both ways to treat the end of the range
  shapes     a ratio of shape (B, 1) times an advantage of shape (B,) has the slope 0
  first step the first slope of PPO for k, averaged over many starts, against the exact one, and what comes out if world and policy draw the same numbers
  gain       PPO finds the best rule of the rail: ten seeds, value at least -10.1 without noise (best -10), average k within 0.03 of 0.5
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   P1 to P4, word for word in predictions.txt, written before the runs
"""
import json
import runpy
import sys
import time
from decimal import Decimal, getcontext
from multiprocessing import get_context
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from scipy.integrate import quad
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize
from scipy.stats import norm

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}
torch.set_num_threads(1)
SEEDS, ROUNDS = (2, 4) if smoke else (10, 60)
VARIANTS = ("clip", "forget", "squash", "narrow", "shape")


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"27-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


def wrong_shape(policy, critic, states, u, old, advantage, target, clip=0.2):
    """The mistake: the ratio is a column and the advantage is not, so that every ratio meets every advantage."""
    ratio = torch.exp(s.log_density(u, *policy(states)) - old)[:, None]
    gain = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    return -gain.mean() + 0.5 * ((critic(states)[..., 0] - target) ** 2).mean()


def pendulum(job):
    kind, seed = job
    torch.set_num_threads(1)
    start, right = time.time(), s.ppo_loss
    end = kind if kind in ("clip", "forget", "squash") else "squash" if kind == "narrow" else "clip"
    world = s.Pendulums(16, seed)
    if kind == "narrow":                                              # tanh gives -1 ... 1, and nobody stretches it to -2 ... 2
        world.low, world.high = -1.0, 1.0
    s.learn_pendulum.__globals__["ppo_loss"] = wrong_shape if kind == "shape" else right
    paths = {}

    def look(k, policy):
        if seed == 0 and kind == "clip" and k in (0, 20, 30):
            paths[k] = swing(policy)
    policy, history = s.learn_pendulum(seed, ROUNDS, end, world, look)
    s.learn_pendulum.__globals__["ppo_loss"] = right
    if seed == 0 and kind == "clip":
        paths[ROUNDS] = swing(policy)
    act = s.without_noise(policy, end, world.low, world.high)
    return job, history.tolist(), float(s.test_pendulum(act).mean()), policy.log_std.exp().item(), paths, time.time() - start


def one_round(job):
    """Where one round of PPO moves k from the best rule 0.5, on average, if the critic is exact at the start."""
    spread, clip, seeds = job
    torch.set_num_threads(1)
    P, constant = s.judge_gain(s.Rail(), np.array([[0.5]]), spread)
    right, moved = s.ppo_loss, []
    s.ppo.__globals__["ppo_loss"] = lambda *x: right(*x, clip=clip)
    for seed in seeds:
        weight, critic = torch.nn.Linear(1, 1, bias=False), s.Square()
        weight.weight.data.fill_(-0.5)
        critic.w.data = torch.tensor([-0.1 * constant, -0.1 * P[0, 0]]).float()
        s.ppo(s.Rails(64, seed), s.Gaussian(weight, 1, float(np.log(spread))), critic, 1, seed, gamma=0.8, lr=0.01, epochs=5, batches=4, moves=50)
        moved.append(-weight.weight.item() - 0.5)
    s.ppo.__globals__["ppo_loss"] = right
    return float(np.mean(moved)), float(np.std(moved) / len(moved) ** 0.5)


def long_run(seed):
    torch.set_num_threads(1)
    return float(s.learn_gain(seed, 100)[-30:, 0].mean())


def drift():
    """What is left of the gap on the rail: longer training, and one round from the best rule with and without the clip."""
    with get_context("spawn").Pool(2) as pool:
        longer = pool.map(long_run, range(200, 202 if smoke else 212), chunksize=1)
        seeds = range(5) if smoke else range(1000)
        rounds = dict(zip(("wide", "narrow", "wide, no clip"), pool.map(one_round, [(0.3, 0.2, seeds[:400]), (0.05, 0.2, seeds[:400]), (0.3, 1e9, seeds)], chunksize=1)))
    results.update(longer=[float(np.mean(longer)), float(np.std(longer, ddof=1) / len(longer) ** 0.5)], rounds=rounds)
    print(f"      rail, 100 rounds: k {results['longer'][0]:.3f} +- {results['longer'][1]:.3f}; one round from 0.5 moves k by {rounds}")


def swing(policy):
    """Angle and torque of one run without noise, from hanging down."""
    world, rows, act = s.Pendulums(1, 0), [], s.without_noise(policy)
    world.angle, world.speed = np.array([np.pi]), np.array([0.0])
    world.state = world.see()
    for _ in range(200):
        a = act(world.state)
        rows.append([float(world.angle[0]), float(np.clip(a[0, 0], -2, 2))])
        world.step(a)
    return rows


def main():
    rng = np.random.default_rng(270)
    rail = s.Rail()

    # ------------------------------------------------------------ the best rule
    K, P = s.best_gain(rail)
    fine = abs(K[0, 0] - 0.5) < 1e-12 and abs(P[0, 0] - 5) < 1e-12 and abs(s.worth(rail, K) + 10) < 1e-12
    gaps, searched = [], []
    for i in range(3 if smoke else 20):
        A, B = rng.normal(size=(3, 3)) * 0.6, rng.normal(size=(3, 2))
        Q, R = np.eye(3) + 0.3 * np.ones((3, 3)), np.diag([0.5, 2.0])
        world = s.Rail(A, B, Q, R, 0.9, 0.3)
        K3, P3 = s.best_gain(world)
        gaps.append(np.abs(P3 - solve_discrete_are(0.9 ** 0.5 * A, 0.9 ** 0.5 * B, Q, R)).max())
        if i < 3:
            def cost(k):                                              # the plain sum of discounted costs, without any solved equation
                k, S, total, w = k.reshape(2, 3), np.eye(3), 0.0, 1.0
                for _ in range(300):
                    total += w * np.trace((Q + k.T @ R @ k) @ S)
                    S = (A - B @ k) @ S @ (A - B @ k).T + 0.09 * np.eye(3)
                    w *= 0.9
                return min(total, 1e6)
            found = minimize(cost, np.zeros(6), method="BFGS", options={"gtol": 1e-7})
            searched.append(max(np.abs(found.x.reshape(2, 3) - K3).max(), abs(found.fun + s.worth(world, K3))))
    check("correctness", "best rule", fine and max(gaps) < 1e-8 and max(searched) < 1e-3, f"rail k {K[0, 0]:.6f}, P {P[0, 0]:.6f}; scipy {max(gaps):.0e}; search over six gains {max(searched):.0e}")

    plane = s.Rail(np.array([[1.0, 0.3], [0.0, 0.9]]), np.array([[0.2, 0.0], [0.5, 1.0]]), np.diag([1.0, 0.2]), np.diag([0.5, 1.0]), 0.8, 0.4)
    k2, runs = np.array([[0.5, 0.2], [0.1, 0.3]]), 4000 if smoke else 40_000
    x, a, r = s.drive(plane, k2, 0.6, runs, 70, rng)
    back = (r * 0.8 ** np.arange(70)[:, None]).sum(0)
    one = abs(back.mean() - s.worth(plane, k2, 0.6)) / back.std() * runs ** 0.5
    rest = back - s.q_value(plane, k2, x[0], a[0], 0.6)               # the return minus the value of the first action must average 0, everywhere
    z = [abs((rest * f).mean()) / (rest * f).std() * runs ** 0.5 for f in (1, x[0][:, 0] ** 2, x[0][:, 1] * a[0][:, 0], a[0][:, 1] ** 2, a[0][:, 0] * a[0][:, 1])]
    check("correctness", "value", max(one, *z) < 4, f"start {one:.1f} standard errors, single actions {np.round(z, 1).tolist()}")

    # ------------------------------------------------------------ buttons
    losses = {}
    for h in (1.0, 0.5, 0.25):
        x = np.tile(rng.normal(size=20_000 if smoke else 200_000), (2, 1))
        total = 0
        for t in range(50):
            u = -0.5 * x
            u[1] = np.clip(np.round(u[1] / h) * h, -3, 3)
            total = total + 0.8 ** t * (3 * x ** 2 + 4 * u ** 2)
            x = x + u + 0.5 * rng.normal(size=x.shape[1])
        losses[h] = float((total[1] - total[0]).mean())
    check("correctness", "buttons", all(abs(v / (40 * h * h / 12) - 1) < 0.1 for h, v in losses.items()), f"{ {h: round(v, 2) for h, v in losses.items()} } against { {h: round(40 * h * h / 12, 2) for h in losses} }")

    # ------------------------------------------------------------ the density
    t = lambda *x: torch.tensor(x, dtype=torch.float64)
    by_hand = -2 + np.log(2) - 0.5 * np.log(2 * np.pi)
    draws = [torch.tensor(rng.normal(size=(50, 3))) for _ in range(3)]
    gap = (s.log_density(*draws) - torch.distributions.Normal(draws[1], draws[2].exp()).log_prob(draws[0]).sum(-1)).abs().max().item()
    side = torch.linspace(-8, 8, 801, dtype=torch.float64)
    volume = s.log_density(torch.cartesian_prod(side, side), t(0.5, -1), t(0, np.log(0.4))).exp().sum().item() * 0.02 ** 2
    q = s.slopes(1.5, 0.5, 0.5)
    check("correctness", "density", abs(s.log_density(t(1.5), t(0.5), t(np.log(0.5))).item() - by_hand) < 1e-12 and gap < 1e-12 and abs(volume - 1) < 1e-9 and q == (4, 3), f"by hand {by_hand:.3f}, slopes {q}; torch {gap:.0e}; volume for two parts {volume:.9f}")

    n = 5000 if smoke else 40_000
    z, h = [], 1e-5
    for weight in ("q", "returns"):
        gk, gs = s.gain_slopes(plane, k2, 0.6, n, 60, rng, weight)
        want = np.array([[(s.worth(plane, k2 + h * e, 0.6) - s.worth(plane, k2 - h * e, 0.6)) / 2 / h for e in np.eye(4)[2 * i:2 * i + 2].reshape(2, 2, 2)] for i in range(2)])
        z.append(np.abs((gk.mean(0) - want) / gk.std(0)).max() * n ** 0.5)
        z.append(abs(gs.mean() - (s.worth(plane, k2, 0.6 * np.exp(h)) - s.worth(plane, k2, 0.6 * np.exp(-h))) / 2 / h) / gs.std() * n ** 0.5)
    check("correctness", "slopes", max(z) < 4.5, f"four gains and the spread, with exact values and with returns, largest differences {np.round(z, 1).tolist()} standard errors")
    noise = {}
    for spread in (1.0, 0.3, 0.1, 0.03):
        k = np.array([[0.3]])
        exact = float((s.worth(rail, k + h, spread) - s.worth(rail, k - h, spread)) / 2 / h)
        noise[spread] = [exact, *(float(((s.gain_slopes(rail, k, spread, n, 50, rng, w)[0] - exact) ** 2).mean() / exact ** 2) for w in ("returns", "q"))]
        print(f"      rule 0.3, spread {spread}: slope {exact:.1f}, runs until the noise is as large: {noise[spread][1]:.1f} with returns, {noise[spread][2]:.2f} with exact values")

    # ------------------------------------------------------------ the end of the range
    areas, tails = [], []
    for mean, spread in ((0, 1), (1.5, 1), (0, 3), (2, 0.5)):
        f = lambda a: s.log_squashed(t(np.arctanh(a)), t(mean), t(np.log(spread))).exp().item()
        ends = [-1 + 1e-15, *(-1 + 10.0 ** -np.arange(12, 0, -1)), 0, *(1 - 10.0 ** -np.arange(1, 13)), 1 - 1e-15]
        areas.append(sum(quad(f, a, b, limit=200)[0] for a, b in zip(ends, ends[1:])))
        tails.append(sum(quad(f, a, b, limit=200)[0] for a, b in zip(ends, ends[1:]) if a >= 0.999 - 1e-12) - norm.sf((np.arctanh(0.999) - mean) / spread))
    u = torch.tensor(rng.normal(size=(200, 2)))
    other = torch.distributions.TransformedDistribution(torch.distributions.Normal(t(0.3, -0.5), t(0.7, 1.2)), torch.distributions.TanhTransform())
    gap = (s.log_squashed(u, t(0.3, -0.5), t(np.log(0.7), np.log(1.2))) - other.log_prob(torch.tanh(u)).sum(-1)).abs().max().item()
    check("correctness", "squash", max(abs(a - 1) for a in areas) < 1e-6 and max(map(abs, tails)) < 1e-6 and gap < 1e-6, f"areas {np.round(areas, 7).tolist()}, share above 0.999 off by {max(map(abs, tails)):.0e}, torch {gap:.0e}")
    getcontext().prec = 60
    exact = lambda u: float(((1 - (((2 * Decimal(u)).exp() - 1) / ((2 * Decimal(u)).exp() + 1)) ** 2)).ln())
    far = [(v, exact(v), s.log_squash_slope(torch.tensor([v])).item(), float(torch.log(1 - torch.tanh(torch.tensor(v)) ** 2 + 1e-6))) for v in (0.0, 2.0, 5.0, 10.0, 20.0, 40.0, -10.0)]
    check("correctness", "far out", all(abs(a - b) < 1e-5 for _, a, b, _ in far), f"u = 10: {far[3][1]:.4f} exactly, {far[3][2]:.4f} rewritten, {far[3][3]:.4f} with 1e-6 added")
    grid = torch.linspace(-60, 60, 1_200_001, dtype=torch.float64)[:, None]
    curve = lambda mean, spread: s.log_density(grid, t(mean), t(np.log(spread))).exp() * 1e-4
    misses = {f"{m}, {d}": float((curve(m, d) * s.log_squash_slope(grid).exp()).sum()) for m, d in ((0, 1), (0, 3), (1.5, 1), (0.5, 0.8))}
    entropy = {round(float(d), 2): float(-(curve(0, d) * s.log_squashed(grid, t(0), t(np.log(d)))).sum()) for d in np.arange(0.1, 3.01, 0.01 if not smoke else 0.1)}
    peak = max(entropy, key=entropy.get)
    print(f"      area without the correction {misses}; the squashed action is most undecided for a spread of {peak}, entropy {entropy[peak]:.3f}")

    n = 100_000 if smoke else 1_000_000
    u = 1 + 0.5 * rng.normal(size=n)
    cut, drawn = s.slopes(np.minimum(u, 1), 1, 0.5)[0], s.slopes(u, 1, 0.5)[0]
    z = [abs(cut.mean() + 1 / np.sqrt(2 * np.pi) / 0.5) / cut.std() * n ** 0.5, abs(drawn.mean()) / drawn.std() * n ** 0.5]
    check("correctness", "cut off", max(z) < 4, f"average slope {cut.mean():.3f} with the clipped number (by hand {-1 / np.sqrt(2 * np.pi) / 0.5:.3f}), {drawn.mean():.3f} with the drawn one")

    # ------------------------------------------------------------ pendulums and PPO
    ours, worst = s.Pendulums(5, 3), 0
    theirs = [gym.make("Pendulum-v1") for _ in range(5)]
    for i, env in enumerate(theirs):
        env.reset(seed=i)
        env.unwrapped.state = np.array([ours.angle[i], ours.speed[i]])
    for move in range(200):
        torque = rng.uniform(-3, 3, (5, 1))
        state, reward, _, cut_off = ours.step(torque)
        for i, env in enumerate(theirs):
            seen, pay, ended, stopped, _ = env.step(torque[i])
            worst = max(worst, np.abs(seen - state[i] * [1, 1, 8]).max(), abs(pay - reward[i]))
            assert not ended and stopped == cut_off[i] == (move == 199)
    check("correctness", "pendulum", worst < 1e-4, f"200 moves of 5 pendulums, largest difference {worst:.0e}")

    torch.manual_seed(5)
    policy, critic, ratios = s.Gaussian(s.make_net(3, 1), 1), s.make_net(3, 1), {}
    mixed = None
    for end in ("clip", "squash"):
        states, u, _ = s.collect(s.Pendulums(8, 0), policy, rng, 50, end)
        old = s.log_density(u, *policy(states[:-1])).detach()
        ratios[end] = float((torch.exp(s.log_density(u, *policy(states[:-1])) - old) - 1).abs().max().detach())
        if end == "clip":                                             # clipped number in the memory, log-density of the drawn one
            mixed = float(torch.exp(s.log_density(u.clamp(-1, 1), *policy(states[:-1])) - old).max().detach())
    by_hand = float(torch.exp(s.log_density(t(1.0), t(1), t(np.log(0.5))) - s.log_density(t(2.0), t(1), t(np.log(0.5)))))
    check("correctness", "ratio", max(ratios.values()) == 0 and abs(by_hand - np.exp(2)) < 1e-9 and mixed > 1.5, f"largest distance from 1 {max(ratios.values())}; if the memory holds the clipped number and the density of the drawn one, up to {mixed:.1f}")
    adv = torch.tensor(rng.normal(size=400)).float()
    adv = (adv - adv.mean()) / adv.std()
    grads = {}
    for name, loss, more in (("right", s.ppo_loss, 0), ("wrong", wrong_shape, 0), ("wrong, average 1", wrong_shape, 1)):
        policy.zero_grad()
        loss(policy, critic, states[:-1].flatten(0, 1), u.flatten(0, 1), old.flatten(), adv + more, adv).backward()
        grads[name] = float(torch.cat([p.grad.flatten() for p in policy.parameters()]).norm())
    check("correctness", "shapes", grads["wrong"] < 1e-6 < 1e-3 < min(grads["right"], grads["wrong, average 1"]), f"length of the slope {grads['right']:.4f} with the right shapes, {grads['wrong']:.0e} with the wrong ones, {grads['wrong, average 1']:.4f} if the advantages do not average 0")

    # ------------------------------------------------------------ PPO's first slope on the rail, with the exact critic
    def first_slope(k, spread, seed, stream):
        weight, moves, runs = torch.nn.Linear(1, 1, bias=False), 50, 64
        weight.weight.data.fill_(-k)
        states, u, rewards = s.collect(s.Rails(runs, seed), s.Gaussian(weight, 1, float(np.log(spread))), np.random.default_rng(stream), moves)
        P, constant = s.judge_gain(rail, np.array([[k]]), spread)
        never = np.zeros((moves, runs), bool)
        credit = torch.from_numpy(s.advantages(rewards, -P[0, 0] * states[..., 0].numpy() ** 2 - constant, never, never, 0.8, 0.95))
        with torch.no_grad():
            return -(credit * (u - weight(states[:-1]))[..., 0] / spread ** 2 * states[:-1, :, 0]).mean(1).sum(0).item()

    def exact_slope(k, spread, moves=50):                             # the size of the states, s^2 on average, grows by a rule that is known
        p, square, total = s.judge_gain(rail, np.array([[k]]))[0][0, 0], 1.0, 0.0
        for _ in range(moves):
            total += square * (1.6 * p * (1 - k) - 8 * k)
            square = (1 - k) ** 2 * square + spread ** 2 + 0.25
        return total
    first = []
    for k, spread in ((0.4, 0.3), (0.5, 0.05), (0.6, 0.3)):
        apart, same = (np.array([first_slope(k, spread, i, [i, 1] if j else i) for i in range(60 if smoke else 1000)]) for j in (1, 0))
        first.append([k, spread, exact_slope(k, spread), *(float(x) for y in (apart, same) for x in (y.mean(), y.std() / len(y) ** 0.5))])
    check("correctness", "first step", all(abs(x[3] - x[2]) < 4 * x[4] for x in first) and abs(first[0][5] - first[0][2]) > 6 * first[0][6], "; ".join(f"k {x[0]}, spread {x[1]}: exact {x[2]:.1f}, PPO {x[3]:.1f} +- {x[4]:.1f}, with the same random numbers in world and policy {x[5]:.1f} +- {x[6]:.1f}" for x in first))
    results["first"] = first

    start = time.time()
    with get_context("spawn").Pool(2) as pool:
        paths = np.array(pool.map(s.learn_gain, range(SEEDS), chunksize=1)) if not smoke else np.array([s.learn_gain(k, 8) for k in range(2)])
        jobs = [(kind, seed) for seed in range(SEEDS) for kind in VARIANTS if kind != "shape" or seed < 5]
        out = {}
        for job, *rest in pool.imap_unordered(pendulum, jobs, chunksize=1):
            out[job] = rest
            print(f"      {job}: last round {rest[0][-1]:.0f}, without noise {rest[1]:.0f}, spread {rest[2]:.2f}, {rest[4]:.0f} s", flush=True)
    print(f"      learning took {time.time() - start:.0f} s")
    k = paths[:, -10:, 0].mean(axis=1)
    values = [s.worth(rail, np.array([[x]])) for x in k]
    if smoke:
        print("      rail, k after 7 rounds", paths[:, -1, 0].round(2))
    else:
        check("correctness", "gain", min(values) >= -10.1 and abs(k.mean() - 0.5) < 0.03, f"k {k.round(3).tolist()}, average {k.mean():.3f}, worst value {min(values):.3f}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    scores = {kind: np.array([out[job][1] for job in jobs if job[0] == kind]) for kind in VARIANTS}
    describe = {kind: [float(x.mean()), float(x.std(ddof=1) / len(x) ** 0.5)] for kind, x in scores.items()}
    difference = {kind: [float(scores["clip"].mean() - scores[kind].mean()), float((scores["clip"].var(ddof=1) / len(scores["clip"]) + scores[kind].var(ddof=1) / len(scores[kind])) ** 0.5)] for kind in VARIANTS[1:]}
    planned, weak, idle = drivers()
    print("      returns without noise", {k: np.round(v, 1).tolist() for k, v in describe.items()}, "planned", round(planned, 1), "planned with half the torque", round(weak, 1), "random", round(idle, 1))
    print("      right minus the others", {k: np.round(v, 1).tolist() for k, v in difference.items()})
    results.update(paths=paths.tolist(), scores={k: v.tolist() for k, v in scores.items()}, describe=describe, difference=difference, planned=planned, weak=weak, random=idle, noise={str(k): v for k, v in noise.items()},
                   losses={str(k): v for k, v in losses.items()}, misses=misses, entropy=[peak, entropy[peak], entropy.get(3.0, entropy[max(entropy)])], far=far, spread={kind: float(np.mean([out[j][2] for j in jobs if j[0] == kind])) for kind in VARIANTS}, seconds=sum(x[4] for x in out.values()), mixed=mixed)
    if not smoke:
        check("prediction", "P1", difference["forget"][0] < 18, f"{difference['forget'][0]:.1f} +- {difference['forget'][1]:.1f}")
        check("prediction", "P2", abs(difference["squash"][0]) < 18, f"{difference['squash'][0]:.1f} +- {difference['squash'][1]:.1f}")
        check("prediction", "P3", difference["narrow"][0] >= 200, f"{difference['narrow'][0]:.1f} +- {difference['narrow'][1]:.1f}")
        check("prediction", "P4", scores["shape"].max() < -900, f"{scores['shape'].round().tolist()}")
        np.savez_compressed(here / "data/figures.npz", paths=paths, **{kind: np.array([out[j][0] for j in jobs if j[0] == kind]) for kind in VARIANTS}, **{f"film {k}": np.array(v) for k, v in out["clip", 0][3].items()})
    drift()
    if not smoke:
        text(results)
    save()


def drivers():
    """The returns of two drivers that know the equations, from chapter 41, with torques up to 2 and up to 1, and of a random one."""
    rng, later, found = np.random.default_rng(271), runpy.run_path(str(here / "../41-offline/scratch.py")), []
    for torques in (np.linspace(-2, 2, 5), np.linspace(-1, 1, 5)):
        table = later["plan"](30 if smoke else 300, tuple(torques))
        world, total = s.Pendulums(200, 1), 0
        for _ in range(200):
            best = later["ahead"](table, world.angle, world.speed, torques).argmax(-1)
            total = total + world.step(torques[best][:, None])[1]
        found.append(float(total.mean()))
    return *found, float(s.test_pendulum(lambda states: rng.uniform(-2, 2, (len(states), 1)), 40_000).mean())


def save():
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def text(r):
    """The numbers typed in the text, against the ones computed here."""
    page = (here / "index.qmd").read_text()
    signed = lambda x: str(round(x)).replace("-", "−")
    signed3 = lambda x: f"{x:.3f}".replace("-", "−")
    n = {float(k): v for k, v in r["noise"].items()}
    k = np.array(r["paths"])[:, -10:, 0].mean(1)
    spread = np.array(r["paths"])[:, -1, 1].mean()
    d = r["difference"]
    claims = [
        *(f"| {h:g} | {40 * h * h / 12:.2f} | {r['losses'][str(h)]:.2f} |" for h in (1.0, 0.5, 0.25)),
        *(f"| {x:g} | {n[x][0]:.1f} | {n[x][1]:.2g} | {n[x][2]:.1f} |".replace("7e+02", "700") for x in (1.0, 0.3, 0.1, 0.03)),
        "823 543", *(f"{x} |" for x in ("63 million", "6.1 billion")),
        f"it is {r['misses']['0, 1']:.2f} without the correction", f"spread of about {r['entropy'][0]:.1f}, where it is 0.683", f"For a spread of 3 it is {r['entropy'][2]:.1f}".replace("-", "−"),
        f"−{-r['far'][3][3]:.1f} where −{-r['far'][3][1]:.1f} is right",
        f"is $k = {k.mean():.2f}$, the smallest is {k.min():.3f}", f"worth −{-min(s.worth(s.Rail(), np.array([[x]])) for x in k):.2f}", f"falls from 1 to {spread:.2f}",
        *(f"{a} | {signed(r['describe'][b][0])} ± {r['describe'][b][1]:.{0 if r['describe'][b][1] > 5 else 1}f} |" for a, b in (("drawn number", "clip"), ("squashed and stretched", "squash"), ("clipped number", "forget"), ("not stretched", "narrow"), ("shape (B,)", "shape"))),
        f"random torques give {signed(r['random'])}", f"reaches {signed(r['planned'])} from", f"half the torque reaches {signed(r['weak'])}",
        f"even {-d['forget'][0]:.0f} points better, with a standard error of {d['forget'][1]:.0f}", f"The difference is {d['squash'][0]:.0f} ± {d['squash'][1]:.0f}", f"cuts off, it lost {d['narrow'][0]:.0f} ± {d['narrow'][1]:.0f}",
        f"now gives {r['longer'][0]:.3f} ± {r['longer'][1]:.3f} for twelve", f"fell by {-r['rounds']['wide'][0]:.3f} ± ", f"saw no fall ({signed3(r['rounds']['wide, no clip'][0])} ± {r['rounds']['wide, no clip'][1]:.3f})",
        f"exact slope, added up over 50 moves, is {r['first'][0][2]:.1f}. PPO said {r['first'][0][5]:.0f}", f"first slope is {r['first'][0][3]:.1f} ± {r['first'][0][4]:.1f}",
        f"to {r['spread']['forget']:.2f} instead of {r['spread']['clip']:.2f}",
    ]
    film = np.load(here / "data/figures.npz")
    for rounds, claim in ((30, "The learner with 30 rounds has the rod up after {}"), (60, "the one with 60 rounds after {}")):
        away = np.abs((film[f"film {rounds}"][:, 0] + np.pi) % (2 * np.pi) - np.pi) > 0.2
        claims.append(claim.format(200 - int(away[::-1].argmax())))
    missing = [c for c in claims if c not in page]
    check("correctness", "text", not missing, f"{len(claims)} numbers of the text" + (f", not found: {missing}" if missing else ""))


if __name__ == "__main__":
    if "--text" in sys.argv:                                          # compares the page with the stored results, without a new run
        results = json.loads((here / "results.json").read_text())
        results["checks"] = [c for c in results["checks"] if c["id"] != "27-text"]
        results["planned"], results["weak"], results["random"] = drivers()
        if "--drift" in sys.argv:
            drift()
        text(results)
        save()
    main()
