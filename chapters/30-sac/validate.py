"""Checks of chapter 30.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  shares     the best shares for payments of 3, 2 and 1 by hand, soft_max against a search, and the gap of 200 other policies against alpha x KL divergence
  doors      corridor and hall by hand: 1/4 and 3/4, values 1, 1 + alpha ln 3 and 1 + alpha ln 4
  flat       soft values against the best of all softmax policies, found by a general optimiser on linear equations; rewards and entropies add up
  too hot    the temperature at which the robot stays for ever, by trying, against 1 / (the largest average entropy of a policy that cannot leave)
  learning   the sampled learner in the flat, right and with three mistakes, against the fixed points of the four equations. In standard errors
  peaks      best density and value of a policy against SciPy's quad and against drawn actions; the climbing policy against an optimiser
  slope      average slope of drawn actions against a numerical derivative, and the noise of two estimates against the formulas of the text
  rail       the formulas for the best rule, spread and value against an optimiser on the equations of chapter 27, and against simulated runs
  at rest    at the exact answer the average step of critic, actor and temperature is 0 in standard errors, and it is not with a wrong target
  density    log-density of drawn actions against torch.distributions
  by hand    targets with and without an end, the direction of the temperature
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   P1 to P8, word for word in predictions.txt, written before the runs
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.optimize import minimize

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
results = {"checks": []}
torch.set_num_threads(1)
KINDS = (None, "sign", "after the end", "own surprise")


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"30-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


def fixed_point(P, R, alpha, mistake, gamma=1.0):
    """The answer that a table with this target comes to. Averages in place of draws, half steps."""
    r, (rooms, moves) = (P * R).sum(axis=2), P.shape[:2]
    q = np.zeros((P.shape[2], moves))
    for _ in range(20_000):
        V = s.soft_max(q, alpha)
        logs = (q - V[:, None]) / alpha
        H = -(np.exp(logs) * logs).sum(axis=1)
        if mistake == "sign":
            V = V - 2 * alpha * H
        if mistake != "after the end":
            V[rooms:] = 0
        new = r + gamma * P @ V - (alpha * logs[:rooms] if mistake == "own surprise" else 0)
        change = np.abs(new - q[:rooms]).max()
        q[:rooms] += 0.5 * (new - q[:rooms])
        if change < 1e-11:
            break
    return q[:rooms], V[:rooms]


def accounts(P, R, policy):
    """Reward, entropy and moves of a run from A."""
    return [float(s.per_run(P, policy, x)[0]) for x in ((policy * (P * R).sum(axis=2)).sum(axis=1), s.entropy(np.maximum(policy, 1e-300)), np.ones(len(P)))]


# ---------------------------------------------------------------- runs with networks
class NoCorrection(s.Actor):
    """Squashes, and reports the density of the number before squashing."""

    def draw(self, state):
        mean, log_std = self(state)
        u = mean + torch.exp(log_std) * torch.randn_like(mean)
        return torch.tanh(u), s.log_density(u, mean, log_std)


def wrong_way(log_alpha, log_p, goal):
    """The mistake of a tutorial: the entropy goes in where the log-density belongs."""
    return -(log_alpha * (-log_p.mean(-1, keepdim=True) + goal)).sum()


def with_log(log_alpha, log_p, goal):
    """A common variant with the same resting place."""
    return (log_alpha * (-log_p.mean(-1, keepdim=True) - goal)).sum()


PENDULUM = {"automatic": {}, "automatic, rewards a tenth": {"scale": 0.01}, "fixed at 0.01": {"alpha": 0.01}, "fixed at 0.1": {"alpha": 0.1}, "fixed at 1": {"alpha": 1.0},
            "wrong way": {"temperature_loss": wrong_way}, "ln alpha": {"temperature_loss": with_log}, "no correction": {}, "clock is an end": {"clock_is_end": True}}


def pendulum(job):
    name, seed, learners, moves = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    actor, start, rows = (NoCorrection if name == "no correction" else s.Actor)(learners, 3, 1), time.time(), []

    def look(t, actor, critics, alpha, memory):
        if t % 500:
            return
        with torch.no_grad():
            state = memory.draw(200, np.random.default_rng(0))[0] if t else torch.zeros(learners, 1, 3)
            entropy = -s.Actor.draw(actor, state)[1].mean(-1)      # with the right density
        rows.append(np.stack([s.nine["test"](s.Pendulums, s.mean_action(actor)), alpha[:, 0].numpy(), entropy.numpy()]))
    s.sac(s.Pendulums(learners, seed), actor, s.Critic(2 * learners, 3, 1), moves + 1, seed, look=look, **PENDULUM[name])
    return np.array(rows), time.time() - start


def rail(job):
    """Rule, spread and temperature of every learner on the rail, every 100 moves, in the units of the rail."""
    alpha, seed, learners, moves, limit = job
    torch.set_num_threads(1)
    world, rows = s.ShortRail(learners, seed), []
    if limit:                                                       # a rail with an end, where the clock is stopped
        inner = world.step

        def step(action):
            state, reward, ended, cut = inner(action)
            return state, reward, ended, cut | (np.abs(state[:, 0]) > limit)
        world.step = step
    actor = s.RailActor(learners)

    def look(t, actor, critics, alpha, memory):
        if t % 100 == 0:
            rows.append(np.stack([-2 * actor.gain.flatten().detach().numpy(), 2 * actor.log_std.exp().flatten().detach().numpy(), alpha[:, 0].numpy(), memory.rows[0].abs().amax((1, 2)).numpy()]))
    s.sac(world, actor, s.RailCritic(2 * learners), moves + 1, seed, alpha=alpha, first=500, gamma=0.8, lr=6e-3, tau=0.02, look=look)
    return np.array(rows)


def rest(alpha, goal, mistake, n, unit=1.0):
    """The average step at the exact answer of the rail, in standard errors, for the four weights of a critic, the rule, the spread and the temperature."""
    k, spread, w = s.rail_answer(alpha)
    actor, critic = s.RailActor(1), s.RailCritic(2)
    with torch.no_grad():
        actor.gain.fill_(-k)
        actor.log_std.fill_(float(np.log(spread)))
        critic.w[:] = torch.tensor(w, dtype=torch.float32)[:, None]
    state, action = torch.randn(1, n, 1), 1.5 * torch.randn(1, n, 1)
    new = state + action + 0.5 * torch.randn(1, n, 1)
    reward = -(3 * state ** 2 + 4 * action ** 2)[..., 0]
    with torch.no_grad():
        a2, log_next = actor.draw(new)
        if mistake == "own surprise":
            reward = reward - alpha * s.log_density(action, -k * state, torch.tensor(np.log(spread)))
        ended = torch.zeros(1, n)
        if mistake == "clock":
            ended[:, ::10] = 1                                      # every tenth move is taken for the end of a run
        target = s.soft_target(reward, ended, s.twin_values(critic, new, a2), -log_next if mistake == "sign" else log_next, alpha, 0.8)
        error = (target - critic(state, action))[0]
        features = torch.cat([torch.ones_like(state), state ** 2, state * action, action ** 2], -1)[0]
        rows = [features * error[:, None]]
    noise = torch.randn(n)
    kk, ls = torch.full((n,), -k, requires_grad=True), torch.full((n,), float(np.log(spread)), requires_grad=True)
    u = kk * state[0, :, 0] + ls.exp() * noise
    log_p = s.log_density(u[:, None], (kk * state[0, :, 0])[:, None], ls[:, None])
    gain = critic(state.repeat(2, 1, 1), u[None, :, None].repeat(2, 1, 1))[0] - alpha * log_p
    rows += [torch.stack(torch.autograd.grad(gain.sum(), (kk, ls)), 1), (-log_p.detach() - goal)[:, None]]
    x = torch.cat(rows, 1)
    return (x.mean(0) / (x.std(0) / n ** 0.5 + 1e-12)).tolist()


def main():
    if "--text" in sys.argv:                                       # only the typed numbers, against the results of the last full run
        return text(json.loads((here / "results.json").read_text()))
    rng = np.random.default_rng(300)
    # ------------------------------------------------------------ one decision
    pay = np.array([3.0, 2.0, 1.0])
    e = np.exp([0, -1, -2])
    found = minimize(lambda h: -(s.softmax(h) @ (pay / 1) + s.entropy(s.softmax(h))), np.zeros(3), tol=1e-12)
    gaps, divergences = [], []
    for _ in range(200):
        q, alpha, p = rng.normal(size=4) * 3, rng.uniform(0.2, 3), rng.dirichlet(np.ones(4))
        best = s.softmax(q / alpha)
        gaps.append(s.soft_max(q, alpha) - p @ q - alpha * s.entropy(p))
        divergences.append(alpha * (p * np.log(p / best)).sum())
    check("correctness", "shares", np.allclose(s.softmax(pay), e / e.sum()) and abs(s.soft_max(pay, 1.0) - (3 + np.log(e.sum()))) < 1e-12 and abs(-found.fun - s.soft_max(pay, 1.0)) < 1e-8 and np.allclose(gaps, divergences),
          f"shares {s.softmax(pay).round(3)}, worth {s.soft_max(pay, 1.0):.4f} by formula and {-found.fun:.4f} by search; gap and alpha x KL differ by at most {np.abs(np.subtract(gaps, divergences)).max():.0e}")

    # ------------------------------------------------------------ many decisions
    P2, R2 = s.two_doors()
    ok = True
    for alpha in (0.2, 0.5, 2.0):
        V, _, policy = s.soft_values(P2, R2, alpha)
        ok &= np.allclose(V, [1 + alpha * np.log(4), 1, 1 + alpha * np.log(3)]) and np.allclose(policy[0], [0.25, 0.75, 0])
    check("correctness", "doors", ok, "a quarter to the corridor and three quarters to the hall at temperatures of 0.2, 0.5 and 2")

    P, R = s.flat()
    r = (P * R).sum(axis=2)
    table, worst, accounts_ok = {}, 0, True
    for alpha in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75):
        V, q, policy = s.soft_values(P, R, alpha)
        reward, surprise, moves = accounts(P, R, policy)
        accounts_ok &= abs(reward + alpha * surprise - V[0]) < 1e-8
        table[alpha] = [float(V[0]), reward, surprise, moves, *map(float, policy[0])]
        if alpha in (0.3, 0.6):
            def minus(h):
                p = s.softmax(h.reshape(8, 4))
                return -s.per_run(P, p, (p * r).sum(axis=1) + alpha * s.entropy(np.maximum(p, 1e-300))).mean()
            worst = max(worst, abs(-minimize(minus, np.zeros(32), tol=1e-13, options={"maxiter": 2000}).fun - V.mean()))
    check("correctness", "flat", worst < 1e-5 and accounts_ok, f"average soft value of the rooms, equation against optimiser: largest difference {worst:.0e}")
    for alpha, x in table.items():
        print(f"      flat, temperature {alpha}: soft value {x[0]:.2f}, reward {x[1]:.2f}, entropy {x[2]:.2f}, moves {x[3]:.2f}, in A {np.round(x[4:], 3)}")
    fine = np.arange(0.02, 0.7701, 0.01)
    hot = np.array([[s.soft_values(P, R, a)[0][0], *accounts(P, R, s.soft_values(P, R, a)[2])] for a in fine])

    low, high = 0.75, 0.80
    for _ in range(4):                              # does it settle?
        middle = (low + high) / 2
        low, high = (low, middle) if s.soft_values(P, R, middle, limit=300) is None else (middle, high)
    safe, v, longest = P[:, :, 8:].sum(axis=2) == 0, np.zeros(8), 0     # moves that cannot reach an end
    for _ in range(4000):
        x = np.where(safe, P[:, :, :8] @ v, -np.inf)
        with np.errstate(divide="ignore"):
            new = np.log(np.exp(x - x.max()).sum(axis=1)) + x.max()
        longest, v = (new - v)[0], 0.5 * (new - new[0]) + 0.5 * v
    check("correctness", "too hot", low - 0.002 < 1 / longest < high + 0.002, f"values stop settling between {low:.4f} and {high:.4f}; a policy that never leaves has an entropy of at most {longest:.4f} per move, and 1 / {longest:.4f} = {1 / longest:.4f}")

    # ------------------------------------------------------------ the sampled learner
    learners, steps, alpha = (50, 20_000, 0.3) if smoke else (200, 40_000, 0.3)
    mistakes, off = {}, {}
    for kind in KINDS:
        q, V = fixed_point(P, R, alpha, kind)
        policy = s.softmax(q / alpha)
        path = s.soft_learning(P, R, alpha, learners, steps, np.random.default_rng(1), mistake=kind, every=1000)
        mean, error = path[-1].mean(axis=0), path[-1].std(axis=0, ddof=1) / learners ** 0.5
        off[kind] = float(np.abs(mean - q).max())
        mistakes[str(kind)] = {"exact q(A)": q[0].tolist(), "V(A)": float(V[0]), "in A": policy[0].tolist(), "accounts": accounts(P, R, policy), "learned q(A)": mean[0].tolist(), "error": error[0].tolist(), "largest gap": off[kind], "rms": [float(((x.mean(axis=0) - q) ** 2).mean() ** 0.5) for x in path]}
        print(f"      target {kind}: exact q(A) {q[0].round(3)}, learned {mean[0].round(3)} +- {error[0].round(3)}, V(A) {V[0]:.3f}, reward and moves {np.round(mistakes[str(kind)]['accounts'], 2)}, largest gap in the table {off[kind]:.3f}", flush=True)
    doubled = s.soft_values(P, R, 2 * alpha)[2]
    twice = np.abs(s.softmax(fixed_point(P, R, alpha, "own surprise")[0] / alpha) - doubled).max()
    lift = np.abs(fixed_point(P, R, alpha, "after the end")[0] - fixed_point(P, R, alpha, None)[0] - alpha * np.log(4)).max()
    check("correctness", "learning", max(off.values()) < (0.6 if smoke else 0.1) and twice < 1e-6 and lift < 1e-6, f"largest gap to the fixed point {({str(k): round(v, 3) for k, v in off.items()})}; own surprise counts double: {twice:.0e}; entropy after the end lifts every value by alpha ln 4: {lift:.0e}")

    # ------------------------------------------------------------ an action that is a number
    pay = lambda a: np.exp(-0.5 * ((a + 0.5) / 0.1) ** 2) + 0.9 * np.exp(-0.5 * ((a - 0.4) / 0.3) ** 2)
    peaks, worst = {}, [0, 0]
    for alpha in (0.05, 0.08, 0.2, 0.5, 1.0):
        a, density, worth = s.best_density(s.two_peaks, alpha)
        whole = 1 + alpha * np.log(quad(lambda x: np.exp((pay(x) - 1) / alpha), -1, 1, points=[-0.5, 0.4], limit=200)[0])
        left = quad(lambda x: np.exp((pay(x) - whole) / alpha), -1, -0.25, points=[-0.5], limit=200)[0]
        ends = {}
        for start in (-0.55, 0.42):
            z = minimize(lambda x: -s.worth_exactly(s.two_peaks, torch.tensor(x[:1]), torch.tensor(x[1:]), alpha).item(), (start, -2.0), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 2000})
            ends["left" if start < 0 else "right"] = [-float(z.fun), float(z.x[0]), float(np.exp(z.x[1]))]
        peaks[alpha] = {"best": worth, "left": left, "normal": ends}
        worst[0] = max(worst[0], abs(worth - whole), abs(float(density.sum() * (a[1] - a[0])) - 1) / 10)
        print(f"      two peaks, temperature {alpha}: best {whole:.4f} with {left:.0%} on the left; normal from the left {np.round(ends['left'], 3)}, from the right {np.round(ends['right'], 3)}")
    mean, log_std = torch.tensor([0.3], dtype=torch.float64), torch.tensor([-0.7], dtype=torch.float64)
    draws = 200_000 if smoke else 2_000_000
    u = mean + log_std.exp() * torch.randn(draws, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    x = s.two_peaks(torch.tanh(u[:, 0])) - 0.2 * s.log_squashed(u, mean, log_std)
    z = float((x.mean() - s.worth_exactly(s.two_peaks, mean, log_std, 0.2)) / (x.std() / draws ** 0.5))
    path = {start: s.climb(s.two_peaks, start, -1.5, 0.2, 1500 if smoke else 3000) for start in (-0.55, 0.5)}
    ends = {k: s.worth_exactly(s.two_peaks, *torch.tensor(p[-100:].mean(axis=0), dtype=torch.float64)[:, None], 0.2).item() for k, p in path.items()}
    miss = max(abs(ends[-0.55] - peaks[0.2]["normal"]["left"][0]), abs(ends[0.5] - peaks[0.2]["normal"]["right"][0]))
    check("correctness", "peaks", worst[0] < 1e-4 and abs(z) < 4 and miss < 0.003, f"best density against quad {worst[0]:.0e}; a policy's worth against {draws} drawn actions {z:.1f} standard errors; climbing ends within {miss:.4f} of the optimiser from both sides")

    warm = s.climb(s.two_peaks, *path[-0.55][-1], 0.5, 500 if smoke else 3000)
    cooled = s.climb(s.two_peaks, *warm[-1], 0.2, 500 if smoke else 3000)
    results["cooling"] = [np.round(x[-1], 3).tolist() for x in (path[-0.55], warm, cooled)]
    print("      exercise 5, mean and ln(spread) after settling at 0.2, at 0.5 and at 0.2 again:", results["cooling"])

    # ------------------------------------------------------------ the slope
    knobs = torch.tensor([0.3, -0.7], dtype=torch.float64, requires_grad=True)
    eps = torch.randn(draws, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    each = knobs.expand(draws, 2)
    u = each[:, :1] + each[:, 1:].exp() * eps
    gain = s.two_peaks(torch.tanh(u[:, 0])) - 0.2 * s.log_squashed(u, each[:, :1], each[:, 1:])
    slopes, = torch.autograd.grad(gain.sum(), each)
    slopes = slopes.numpy()
    f = lambda m, l: s.worth_exactly(s.two_peaks, torch.tensor([m], dtype=torch.float64), torch.tensor([l], dtype=torch.float64), 0.2).item()
    numerical = np.array([(f(0.3 + 1e-4, -0.7) - f(0.3 - 1e-4, -0.7)) / 2e-4, (f(0.3, -0.7 + 1e-4) - f(0.3, -0.7 - 1e-4)) / 2e-4])
    z = np.abs((slopes.mean(axis=0) - numerical) / (slopes.std(axis=0) / draws ** 0.5)).max()
    noises, gap = {}, 0
    for d, spread in ((0.5, 0.5), (0.5, 0.1), (0.5, 0.03)):          # q = -8 (a - a*)^2, the mean is d too far
        x = rng.normal(size=draws)
        through = -16 * (d + spread * x)
        by_log = -8 * ((d + spread * x) ** 2 - d ** 2 - spread ** 2) * x / spread
        formula = np.array([256 * spread ** 2, 64 * (8 * d ** 2 + 10 * spread ** 2)])
        gap = max(gap, np.abs(np.array([through.var(), by_log.var()]) / formula - 1).max(), abs(through.mean() / (-16 * d) - 1), abs(by_log.mean() / (-16 * d) - 1))
        noises[spread] = (formula / (16 * d) ** 2).tolist()
    check("correctness", "slope", z < 4 and gap < (0.05 if smoke else 0.02), f"slopes {slopes.mean(axis=0).round(4)}, numerical {numerical.round(4)}, {z:.1f} standard errors; noise of both estimates within {gap:.1%} of the formulas")
    print("      noise of one drawn action, in squared slopes, through the action and by the log-density:", {k: np.round(v, 3).tolist() for k, v in noises.items()})

    # ------------------------------------------------------------ the rail
    world, worst = s.seven["Rail"](), 0
    for alpha in (0.1, 1.0):
        def minus(x):
            entropy = 0.5 * np.log(2 * np.pi * np.e) + x[1]
            return -(s.seven["worth"](world, np.array([[x[0]]]), np.exp(x[1])) + alpha * entropy / (1 - 0.8))
        z = minimize(minus, (0.3, -1.0), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 4000})
        k, spread, w = s.rail_answer(alpha)
        value = (w[0] / 0.8 + 5 * 0.25) - 5                          # the average over starts with an average square of 1
        worst = max(worst, abs(z.x[0] - k), abs(np.exp(z.x[1]) - spread), abs(-z.fun - value))
    states, actions, rewards = s.seven["drive"](world, np.array([[0.5]]), 0.25, draws // 100, 60, rng)
    logs = -0.5 * ((actions[..., 0] + 0.5 * states[..., 0]) / 0.25) ** 2 - np.log(0.25) - 0.5 * np.log(2 * np.pi)
    total = 0.8 ** np.arange(60) @ (rewards - logs)
    z = (total.mean() - value) / (total.std() / len(total) ** 0.5)
    check("correctness", "rail", worst < 1e-5 and abs(z) < 4, f"formulas against an optimiser {worst:.0e}; soft value of the start {value:.3f}, simulated {total.mean():.3f}, {z:.1f} standard errors")
    n = 1_000_000                                                    # a wrong sign shifts the target by 0.18, against a scatter of about 8. That needs 700 000 moves for 20 standard errors
    torch.manual_seed(5)
    goal = 0.5 * np.log(2 * np.pi * np.e) + 0.5 * np.log(0.1 / 16)     # with a temperature of 1 the entropy is 0.03, and a wrong sign hardly shows
    still = {kind: rest(0.1, goal, kind, n) for kind in (None, "sign", "own surprise", "clock")}
    biggest = {str(k): float(np.abs(v).max()) for k, v in still.items()}
    check("correctness", "at rest", biggest["None"] < 4.5 and min(v for k, v in biggest.items() if k != "None") > 20, f"largest average step in standard errors: { {k: round(v, 1) for k, v in biggest.items()} }")

    # ------------------------------------------------------------ parts of the program
    torch.manual_seed(3)
    actor = s.Actor(3, 5, 2)
    state = torch.randn(3, 50, 5)
    with torch.no_grad():
        for w in actor.w[-1:]:
            w *= 100                                               # the last layer starts near 0
        action, log_p = actor.draw(state)
        mean, log_std = actor(state)
        want = torch.distributions.TransformedDistribution(torch.distributions.Independent(torch.distributions.Normal(mean, log_std.exp()), 1), [torch.distributions.TanhTransform()]).log_prob(action)
    inside = action.abs().amax(-1) < 0.999                          # the library computes u back from the action, which is inexact at the border
    gap = float((log_p - want)[inside].abs().max())
    check("correctness", "density", gap < 1e-2, f"{int(inside.sum())} actions with two parts, largest difference {gap:.0e}")
    values = torch.tensor([[[5.0, 5.0]], [[4.0, 4.0]]])
    target = s.soft_target(torch.ones(1, 2), torch.tensor([[0.0, 1.0]]), values, torch.tensor([[-2.0, -2.0]]), torch.tensor([[0.5]]), 0.9)
    log_alpha = torch.tensor([[np.log(2.0)]], requires_grad=True)
    slope, = torch.autograd.grad(s.temperature_loss(log_alpha, torch.tensor([[-1.0, 0.0]]), -1.0), log_alpha)
    wrong, = torch.autograd.grad(wrong_way(log_alpha, torch.tensor([[-1.0, 0.0]]), -1.0), log_alpha)
    check("correctness", "by hand", np.allclose(target, [[5.5, 1.0]]) and abs(slope.item() - 3) < 1e-6 and abs(wrong.item() - 0.5) < 1e-6, f"targets {target.tolist()[0]}; entropy 0.5, goal -1, temperature 2: slope {slope.item():.2f}, so the temperature falls. The mistake of the text has {wrong.item():.2f}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ learners
    learners, moves = (4, 1500) if smoke else (20, 5000)
    start = time.time()
    crowd, seeds = (3, [0]) if smoke else (5, [0, 1])
    names = ("automatic", "wrong way") if smoke else tuple(PENDULUM)
    with get_context("spawn").Pool(2) as pool:
        rails = pool.map_async(rail, [(None, 7, learners, moves, None), (0.1, 7, learners, moves, None), (None, 7, learners, moves, 20.0)], chunksize=1)
        jobs = [(name, seed, crowd, 1500 if smoke else 6000) for name in names for seed in seeds]
        runs = pool.map(pendulum, jobs, chunksize=1)
        rails = rails.get()
    k, spread, _ = s.rail_answer(16 * (2 * np.exp(-1) / np.sqrt(2 * np.pi * np.e)) ** 2)
    results["rail"] = {name: {"rule": x[-1, 0].tolist(), "spread": x[-1, 1].tolist(), "temperature": x[-1, 2].tolist(), "farthest": x[-1, 3].tolist()} for name, x in zip(("automatic", "fixed", "limited"), rails)}
    for name, x in results["rail"].items():
        rule = np.array(x["rule"])
        print(f"      rail, {name}: rule {rule.mean():.3f}, {(np.abs(rule - 0.5) < 0.05).sum()} of {len(rule)} within 0.05 of 0.5, others {rule[np.abs(rule - 0.5) >= 0.05].round(2)}; spread {np.mean(x['spread']):.3f}, temperature {np.mean(x['temperature']):.4f}, farthest position {np.max(x['farthest']):.0f}")
    print(f"      the answers: 0.5, spread {spread:.4f} and temperature {0.1 * 16 * spread ** 2:.4f} for the goal, spread 0.25 for a fixed temperature of 0.1")
    curves = {name: np.concatenate([x for (n, *_), (x, _) in zip(jobs, runs) if n == name], axis=2) for name in names}
    last = {name: x[-1, 0] for name, x in curves.items()}
    for name, x in curves.items():
        y = last[name]
        print(f"      pendulum, {name}: {y.mean():.0f} +- {y.std(ddof=1) / len(y) ** 0.5:.0f}, worst {y.min():.0f}; temperature {x[-1, 1].mean():.3g}, entropy {x[-1, 2].mean():.2f}; curve {x[:, 0].mean(axis=1).round().astype(int)}")
    results["pendulum"] = {name: {"returns": x[-1, 0].tolist(), "temperature": x[-1, 1].tolist(), "entropy": x[-1, 2].tolist(), "curve": x.mean(axis=2).tolist(), "after 4000": x[min(8, len(x) - 1), 0].tolist()} for name, x in curves.items()}
    results["seconds"] = {f"{n}, {seed}": t for (n, seed, *_), (_, t) in zip(jobs, runs)}
    print(f"      learners took {time.time() - start:.0f} s")

    results.update(flat={str(k): v for k, v in table.items()}, too_hot=[low, high, float(longest)], mistakes=mistakes, peaks={str(k): v for k, v in peaks.items()}, noises={str(k): v for k, v in noises.items()}, rest=biggest)
    if not smoke:
        predictions(results)
        np.savez_compressed(here / "data/figures.npz", fine=fine, hot=hot, rail_auto=rails[0], rail_fixed=rails[1], **{f"pendulum {k}": v for k, v in curves.items()})
        table = {room: {move: [[round(float(P[i, j, k]), 10), [*s.two["twenty"]["ROOMS"], "s", "x", "c"][k], float(R[i, j, k])] for k in np.flatnonzero(P[i, j])] for j, move in enumerate(s.two["twenty"]["MOVES"])} for i, room in enumerate(s.two["twenty"]["ROOMS"])}
        (here / "data/flat.json").write_text(json.dumps({"map": s.two["twenty"]["six"]["MAP"], "next": table}) + "\n")
    text(results)
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def predictions(r):
    near = {k: np.abs(np.array(x["rule"]) - 0.5) < 0.05 for k, x in r["rail"].items()}
    heat = np.array(r["rail"]["automatic"]["temperature"])[near["automatic"]].mean()
    check("prediction", "P1", near["automatic"].sum() >= 18 and abs(heat / 0.0507 - 1) < 0.1, f"{near['automatic'].sum()} of 20, temperature {heat:.4f}")
    check("prediction", "P2", near["limited"].all(), f"{near['limited'].sum()} of 20 with the limit, {near['automatic'].sum()} without")
    end = {k: np.mean(x["returns"]) for k, x in r["pendulum"].items()}
    usual, heat = end["automatic"], {k: np.mean(x["temperature"]) for k, x in r["pendulum"].items()}
    check("prediction", "P3", abs(end["fixed at 0.1"] - usual) < 20 and end["fixed at 1"] < usual - 500, f"automatic {usual:.0f}, 0.1 {end['fixed at 0.1']:.0f}, 1 {end['fixed at 1']:.0f}")
    check("prediction", "P4", end["automatic, rewards a tenth"] < usual - 500, f"{end['automatic, rewards a tenth']:.0f} against {usual:.0f}")
    check("prediction", "P5", end["wrong way"] > usual - 10 and heat["wrong way"] < 0.01, f"return {end['wrong way']:.0f} against {usual:.0f}, temperature {heat['wrong way']:.4f}")
    check("prediction", "P6", end["no correction"] < usual - 50, f"{end['no correction']:.0f} against {usual:.0f}")
    check("prediction", "P7", abs(end["clock is an end"] - usual) < 20, f"{end['clock is an end']:.0f} against {usual:.0f}")
    check("prediction", "P8", heat["ln alpha"] < heat["automatic"] and abs(end["ln alpha"] - usual) < 25, f"temperature {heat['ln alpha']:.3f} against {heat['automatic']:.3f}, return {end['ln alpha']:.0f} against {usual:.0f}")


def text(r):
    """The numbers typed in the text, against the ones computed here."""
    P, R = s.flat()
    flat_row = lambda a: [*(round(float(x), n) for x, n in zip((r["flat"][a][1], r["flat"][a][2], r["flat"][a][3]), (2, 2, 1))), round(100 * r["flat"][a][5])]
    peaks = lambda a: [round(x, 3) for x in (r["peaks"][a]["best"], r["peaks"][a]["normal"]["left"][0], r["peaks"][a]["normal"]["right"][0])]
    V = s.soft_values(P, R, 0.75)[0]
    three = np.array([1.0, 1.0, 0.0])
    want = {"shares": [66.5, 24.5, 9.0, 3.41], "0.1": [4.12, 0.02, 6.3, 100], "0.3": [3.62, 2.18, 6.8, 91], "0.5": [1.28, 7.86, 9.2, 65], "0.6": [-1.70, 13.23, 12.1, 51], "0.7": [-11.62, 28.21, 22.1, 38], "hot": [0.775, 0.778, 1.286, 0.7776, 0.83],
            "peaks 0.05": [0.882, 0.867, 0.814], "peaks 0.2": [0.804, 0.591, 0.709], "peaks 1": [1.199, 1.157, 1.157], "left": [74, 36], "noise": [4.5, 52], "rail": [0.178, 0.507, 0.37], "lift": 0.42, "exact": [4.239, 3.527, 4.655, 6.037], "wrong robots": [3.62, 6.8, 3.81, -1.70, 12.1],
            "exercise 1": [46.8, 46.8, 6.3, 1.38, 0.76, 0.38], "exercise 2": 0.91, "exercise 4": [59, 79, 60, 10.3, 4.1], "exercise 6": [169.3, 113.3], "exercise 7": -0.08}
    real = {"shares": [*(round(100 * float(x), 1) for x in s.softmax(np.array([3.0, 2, 1]))), round(float(s.soft_max(np.array([3.0, 2, 1]), 1)), 2)], **{a: flat_row(a) for a in ("0.1", "0.3", "0.5", "0.6", "0.7")},
            "hot": [round(r["too_hot"][0], 3), round(r["too_hot"][1], 3), round(r["too_hot"][2], 3), round(1 / r["too_hot"][2], 4), round(0.6 * np.log(4), 2)], "peaks 0.05": peaks("0.05"), "peaks 0.2": peaks("0.2"), "peaks 1": peaks("1.0"),
            "left": [round(100 * r["peaks"][a]["left"]) for a in ("0.05", "0.2")], "noise": [round(r["noises"][a][1] / r["noises"][a][0], n) for a, n in (("0.5", 1), ("0.1", None))],
            "rail": [round(2 * np.exp(-1) / np.sqrt(2 * np.pi * np.e), 3), round(16 * (2 * np.exp(-1) / np.sqrt(2 * np.pi * np.e)) ** 2, 3), round(np.exp(-1), 2)], "lift": round(0.3 * np.log(4), 2), "exact": [round(r["mistakes"][str(k)]["exact q(A)"][1], 3) for k in KINDS],
            "wrong robots": [round(r["mistakes"][k]["accounts"][i], n) for k, i, n in (("None", 0, 2), ("None", 2, 1), ("sign", 0, 2), ("own surprise", 0, 2), ("own surprise", 2, 1))],
            "exercise 1": [*(round(100 * float(x), 1) for x in s.softmax(three / 0.5)), round(float(s.soft_max(three, 0.5)), 2), round(-np.log(float(s.softmax(three / 0.5)[0])), 2), round(float(s.soft_max(three, 0.5)) - 1, 2)], "exercise 2": round(1 / np.log(3), 2),
            "exercise 4": [round(r["flat"]["0.75"][3]), round(r["flat"]["0.75"][2]), round(0.75 * r["flat"]["0.75"][2]), round(float(V[0]), 1), round(r["flat"]["0.1"][1], 1)], "exercise 6": [round((1 + 0.5 * np.log(4)) / (1 - g), 1) for g in (0.99, 0.99 * 0.995)], "exercise 7": round(-1 + np.log(2.5), 2)}
    if not smoke:
        mean = lambda x: [round(np.mean(x)), round(np.std(x, ddof=1) / len(x) ** 0.5)]
        row = lambda k: [*mean(r["pendulum"][k]["after 4000"]), *mean(r["pendulum"][k]["returns"]), float(f"{np.mean(r['pendulum'][k]['temperature']):.2g}"), round(np.mean(r["pendulum"][k]["entropy"]), 2)]
        gap = lambda a, b, key: (np.mean(a := np.array(r["pendulum"][a][key])) - np.mean(b := np.array(r["pendulum"][b][key])), ((a.var(ddof=1) + b.var(ddof=1)) / len(a)) ** 0.5)
        rail, limited = (np.array(r["rail"][k]["rule"]) for k in ("automatic", "limited"))
        off = np.abs(rail - 0.5) >= 0.05
        far = np.array(r["rail"]["automatic"]["farthest"])
        want |= {"automatic": [-483, 80, -164, 1, 0.07, -0.06], "automatic, rewards a tenth": [-1151, 4, -1057, 26, 0.056, 0.66], "fixed at 0.01": [-333, 81, -168, 16, 0.01, -1.16], "fixed at 0.1": [-425, 91, -167, 1, 0.1, 0.12], "fixed at 1": [-1095, 12, -958, 47, 1.0, 0.67],
                 "ln alpha": [-221, 20, -170, 23, 0.021, -0.63], "wrong way": [-182, 6, -142, 1, 0.0015, -2.32], "no correction": [-744, 107, -178, 12, 0.054, -59.0], "clock is an end": [-659, 77, -171, 2, 0.07, -0.08], "after 5000": [-301, -170], "faster": [262, 82], "better": [22, 1.3], "clock": [-8, 2],
                 "learned": [4.246, 0.006, 3.522, 0.008, 4.662, 0.006, 6.013, 0.006], "arriving": [0.035, 0.023], "rail learned": [18, 0.90, 0.94, 0.0504, 0.178, 20, True, 40, 67], "rest": [2.5, 23.6, 679, 174]}
        real |= {k: row(k) for k in r["pendulum"]} | {"after 5000": [round(r["pendulum"][k]["curve"][10][0]) for k in ("no correction", "automatic")], "faster": [round(x) for x in gap("ln alpha", "automatic", "after 4000")], "clock": [round(x) for x in gap("clock is an end", "automatic", "returns")], "better": [round(gap("wrong way", "automatic", "returns")[0]), round(gap("wrong way", "automatic", "returns")[1], 1)],
                 "learned": [round(float(x), 3) for k in KINDS for x in (r["mistakes"][str(k)]["learned q(A)"][1], r["mistakes"][str(k)]["error"][1])], "arriving": [round(r["mistakes"]["own surprise"]["rms"][i], 3) for i in (34, 39)],
                 "rail learned": [int((~off).sum()), *sorted(round(float(x), 2) for x in rail[off]), round(float(np.array(r["rail"]["automatic"]["temperature"])[~off].mean()), 4), round(float(np.mean(r["rail"]["automatic"]["spread"])), 3), int((np.abs(limited - 0.5) < 0.05).sum()), bool(far[off].min() > far[~off].max()), *sorted(round(float(x)) for x in far[off])],
                 "rest": [round(r["rest"][k], n) for k, n in (("None", 1), ("sign", 1), ("own surprise", None), ("clock", None))]}
    wrong = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
    check("correctness", "text", not wrong, str(wrong or f"{len(want)} entries agree"))


if __name__ == "__main__":
    main()
