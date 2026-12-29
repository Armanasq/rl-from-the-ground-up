"""Checks of chapter 35.   python validate.py [--smoke]

correctness  must pass; compared with answers that scratch.py did not produce
  slide      average cost of a slide against 4 million simulated slides; the rule for an unknown floor against a simulation of floors, tests and slides
  loss       gaussian_loss against PyTorch's GaussianNLLLoss, and its lowest point against the mean square computed by hand
  layers     networks side by side give the numbers and slopes of single PyTorch networks with the same weights
  bootstrap  all 27 resamples of three numbers against the formula; two_kinds against the variance of a million draws from the mixture
  particles  imagine_many with a linear world that is known, against mean and variance computed step by step
  dreams     a dream with the true physics follows Gymnasium's CartPole until the end; marks of dead rows; the update against that of chapter 15
  bound      left and right side of theorem 4.3 of Janner et al. in random worlds, computed exactly; the rule for the best length against trying all lengths
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29 before the full run. Pilots with other seeds had shown the order of P1 (20 robots), the curve, the direction of P4 (7 robots),
             and the pole with real examples only, with dreams of one step and with dreams of the true physics
  P1         with 20 slides recorded, five networks with a spread cost less than one with a spread, and that less than five without (each by more than 2 standard
             errors of the difference; 40 robots, pilot: scatter 1.4, 17, 15, so differences above 6 can be seen)
  P2         in the gap the error of the mean is between half and twice the disagreement, median of 10 data sets
  P3         outside the data the real error is more than twice the disagreement in at least half of the data sets
  P4         pendulum, first run with a learned model: five networks with a spread do not beat a single plain one by more than 2 standard errors
             (10 robots, pilot: differences scatter by 290, so only about 260 or more can be seen)
  P5         pole: with the same number of updates, neither dreams of the learned model nor those of the true physics beat real examples alone by more than 2
             standard errors (average of the tests from 1000 to 2000 steps, 10 learners; pilot: scatter 30, so only about 35 or more can be seen)
  P6         pole, real examples only: four updates for each move beat one by more than 2 standard errors, same measure
"""
import itertools
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
torch.set_num_threads(1)
torch.manual_seed(0)
SLIDES, ROBOTS, CURVES, SWINGS, LEARNERS, LENGTHS = ((20,), 4, 2, 1, 2, (0, 5)) if smoke else ((10, 20, 50, 200), 20, 10, 10, 10, (0, 1, 5, 20))
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"35-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


mean_se = lambda x: [float(np.mean(x)), float(np.std(x, ddof=1) / len(x) ** 0.5)]


# ================================================================ the long experiments
def slides(job):
    """Costs of the aims that robots choose after `count` slides, for one or five networks with and without a spread, and for a straight line."""
    count, block, steps = job
    rng = np.random.default_rng(1000 + block)
    aim = rng.uniform(0, 10, (ROBOTS, count, 1))
    stop, out = aim + rng.standard_normal(aim.shape), {}
    for name, members, noise in (("one", 1, False), ("one, spread", 1, True), ("five", 5, False), ("five, spread", 5, True)):
        model = s.Ensemble(1, 1, block, members=members * ROBOTS, noise=noise)
        model.fit(np.repeat(aim / 5 - 1, members, 0), np.repeat(stop, members, 0), steps=steps, batch=min(count, 64))
        out[name] = s.choose_aim(model, ROBOTS).tolist()
    out["line"] = []
    for a, y in zip(aim[..., 0], stop[..., 0]):                    # least squares, and the t distribution for what is not known
        X, G = np.c_[np.ones(count), a], np.c_[np.ones(len(s.AIMS)), s.AIMS]
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        spread = np.sqrt(((y - X @ b) ** 2).sum() / (count - 2) * (1 + np.einsum("gi,ij,gj->g", G, np.linalg.inv(X.T @ X), G)))
        future = (G @ b)[:, None] + spread[:, None] * np.random.default_rng(0).standard_t(count - 2, 4000)
        out["line"].append(float(s.AIMS[np.where(future >= 0, future, 100).mean(1).argmin()]))
    return out


curve = lambda x: x + 0.5 * np.sin(5 * x)
noise = lambda x: 0.25 * np.exp(-(x / 0.25) ** 2) + 0.03


def curves(_):
    """Five networks for each of several data sets of 200 points between -1 and 0.5 and between 0.8 and 1."""
    rng = np.random.default_rng(7)
    u = rng.uniform(0, 1.7, (CURVES, 200, 1))
    x = np.where(u < 1.5, u - 1, u - 0.7)
    y = curve(x) + noise(x) * rng.standard_normal(x.shape)
    model = s.Ensemble(1, 1, 0, members=5 * CURVES).fit(np.repeat(x, 5, 0), np.repeat(y, 5, 0))
    grid = np.linspace(-1.3, 1.3, 105)
    mean, spread = (a.reshape(CURVES, 5, -1) for a in model(np.tile(grid[:, None], (5 * CURVES, 1, 1))))
    return {"grid": grid.tolist(), "x": x[0, :, 0].tolist(), "y": y[0, :, 0].tolist(), "mean": mean.tolist(), "spread": spread.tolist()}


def wheels(_):
    """What networks believe about pushes that they have never tried. The wheels of chapter 34 slip above 1."""
    rng, robots = np.random.default_rng(0), 2 * CURVES
    state = np.stack([rng.uniform(-10, 2, (robots, 40)), rng.uniform(-3, 3, (robots, 40))], -1)
    push = rng.uniform(-1, 1, (robots, 40, 1))
    change = s.models["slippery_cart"](state, push) - state
    model = s.Ensemble(3, 2, 0, members=5 * robots, noise=False).fit(np.repeat(np.concatenate([state, push], -1), 5, 0), np.repeat(change, 5, 0), steps=1500, batch=40)
    tried = np.array([0.5, 1, 1.5, 2, 3])
    mean, _ = model(np.tile(np.c_[np.full(5, -9.0), np.zeros(5), tried], (5 * robots, 1, 1)))
    return {"push": tried.tolist(), "effect": mean[..., 1].reshape(robots, 5, 5).tolist()}


def swing(seed):
    """The first run with a learned model, for one plain network and for five with a spread. Both see the same random run."""
    pendulum, reward, plain, start = (s.models[k] for k in ("pendulum", "pendulum_reward", "plain", "HANGING"))
    first = s.models["random_run"](pendulum, start, 200, 2, np.random.default_rng(100 + seed))
    state, action, new = s.models["transitions"]([first])
    out = {}
    for name, members, noisy in (("one", 1, False), ("five, spread", 5, True)):
        model, rng = s.Ensemble(3, 2, seed, members=members, noise=noisy).fit(plain(state, action), new - state), np.random.default_rng(seed)
        now, plan, paid = start, np.zeros((20, 1)), 0
        for _ in range(200):
            plan = s.models["cem"](lambda plans: s.imagine_many(model, plain, reward, now, plans, rng, 5 if members == 1 else 20), 20, 1, 2, rng, start=plan)
            paid += float(reward(now[None], plan[:1])[0])
            now, plan = pendulum(now[None], plan[:1])[0], np.concatenate([plan[1:], np.zeros((1, 1))])
        out[name] = paid
    return out


class Physics:
    """The rule of the pole itself in place of a learned model."""

    def __init__(self, learners):
        self.members = learners

    def fit(self, *_, **__):
        return self

    def __call__(self, x):
        old = np.asarray(x[..., :4], float).reshape(-1, 4)
        poles = s.dqn["Poles"](1, 0)
        poles.state = old.copy()
        poles.step((x[..., 4] > 0).ravel().astype(int))
        return (poles.state - old).reshape(*x.shape[:-1], 4), np.zeros((*x.shape[:-1], 4))


def poles(job):
    length, true, updates = job
    return s.practise(length, 1, model=Physics(LEARNERS) if true else None, learners=LEARNERS, steps=500 if smoke else 2000, updates=updates).tolist()


pool = Pool(2)                                                     # before any training in this process
jobs = {"poles": [pool.apply_async(poles, (j,)) for j in [(k, False, 4) for k in LENGTHS] + ([] if smoke else [(5, True, 4), (0, False, 1)])],
        "curves": pool.apply_async(curves, (0,)), "wheels": pool.apply_async(wheels, (0,)),
        "slides": {(n, steps): [pool.apply_async(slides, ((n, b, steps),)) for b in range(1 if smoke else 2)] for n, steps in [(n, 500) for n in SLIDES] + ([] if smoke else [(20, 2000)])},
        "swings": [pool.apply_async(swing, (seed,)) for seed in range(SWINGS)]}

# ================================================================ correctness
rng = np.random.default_rng(0)
stops = 2.72 + rng.standard_normal(4_000_000)
paid = np.where(stops < 0, 100, stops)
table = {}
for tests in (0, 1, 5, 20, None):
    left = 0 if tests is None else 4 / (1 + 4 * tests)
    spread = math.sqrt(1 + left)
    aim = s.best_aim(spread)
    table[tests] = [spread, aim, float(s.slide_cost(np.array(aim), spread)), float(s.slide_cost(np.array(2.72), spread))]
off = []
for tests in (0, 1, 5):                                            # simulate floors, test slides and the slide itself
    floor = 2 * rng.standard_normal(1_000_000)
    guess = sum(floor + rng.standard_normal(len(floor)) for _ in range(tests)) * 4 / (1 + 4 * tests) if tests else 0
    x = table[tests][1] - guess + floor + rng.standard_normal(len(floor))
    y = np.where(x < 0, 100, x)
    off.append(abs(y.mean() - table[tests][2]) / (y.std() / 1000))
check("correctness", "slide", abs(paid.mean() - float(s.slide_cost(np.array(2.72), 1.0))) < 4 * paid.std() / 2000 and max(off) < 4,
      f"2.72 costs {paid.mean():.3f} simulated, {float(s.slide_cost(np.array(2.72), 1.0)):.3f} computed; unknown floors within {max(off):.1f} standard errors")

mean, log_var, y = (torch.randn(5, 7, 2, dtype=torch.float64) for _ in range(3))
torchs = nn.GaussianNLLLoss()(mean, y, log_var.exp())
errors, v = np.array([1, -1, 3, -3.0]), np.linspace(0.5, 100, 9951)
ell = lambda v: float(s.gaussian_loss(torch.zeros(4), torch.full((4,), math.log(v)), torch.tensor(errors, dtype=torch.float32)))
best_v = float(v[np.argmin([(errors ** 2).mean() / (2 * u) + math.log(u) / 2 for u in v])])
check("correctness", "loss", abs(float(s.gaussian_loss(mean, log_var, y) - torchs)) < 1e-12 and abs(best_v - 5) < 0.011 and ell(5) < min(ell(4.9), ell(5.1)), f"PyTorch {float(torchs):.6f}, here {float(s.gaussian_loss(mean, log_var, y)):.6f}; lowest at {best_v:.2f}")

side = s.Layers(3, (4, 8, 8, 2))
x, off = torch.randn(3, 6, 4), []
out = side(x)
out.pow(2).sum().backward()
for m in range(3):
    single = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 8), nn.SiLU(), nn.Linear(8, 2))
    with torch.no_grad():
        for i, layer in enumerate((single[0], single[2], single[4])):
            layer.weight.copy_(side.W[i][m].T)
            layer.bias.copy_(side.b[i][m, 0])
    alone = single(x[m])
    alone.pow(2).sum().backward()
    off += [float((alone - out[m]).detach().abs().max()), float((single[0].weight.grad.T - side.W[0].grad[m]).abs().max())]
check("correctness", "layers", max(off) < 1e-4, f"largest difference in outputs and slopes {max(off):.0e}")

numbers = np.array([2, 4, 9.0])
draws = np.array([np.mean(d) for d in itertools.product(numbers, repeat=3)])
world, ignorance = s.two_kinds(np.array([[1.0], [3.0]]), np.array([[0.3], [0.5]]))
member = rng.integers(2, size=1_000_000)
mixed = np.array([1, 3.0])[member] + np.array([0.3, 0.5])[member] * rng.standard_normal(1_000_000)
check("correctness", "bootstrap", abs(draws.var() - 2 / 3 * numbers.var(ddof=1) / 3) < 1e-12 and abs(world[0] - 0.17) < 1e-12 and abs(ignorance[0] - 1) < 1e-12 and abs(mixed.var() - 1.17) < 0.01,
      f"27 means scatter by {draws.std():.3f}, usual formula {numbers.std(ddof=1) / 3 ** 0.5:.3f}; mixture {mixed.var():.3f}, parts {world[0]:.2f} + {ignorance[0]:.2f}")


class Known:
    """x' = f x + a + noise, and the members differ in f. Reward x."""
    members = 2

    def __call__(self, inputs):
        f = np.array([0.8, 1.1])[:, None, None]
        return (f - 1) * inputs[..., :1] + inputs[..., 1:], np.full((*inputs.shape[:-1], 1), 0.5)


plans, by_hand = rng.uniform(-1, 1, (3, 6, 1)), np.zeros(3)
for i, plan in enumerate(plans[..., 0]):
    for f in (0.8, 1.1):                                           # the reward is x + x^2, so mean and variance both count
        m, var = 2.0, 0.0
        for a in plan:
            by_hand[i] += (m + m ** 2 + var) / 2
            m, var = f * m + a, f ** 2 * var + 0.25
got = s.imagine_many(Known(), lambda state, a: np.concatenate([state, a], -1), lambda state, a: state[..., 0] + state[..., 0] ** 2, np.array([2.0]), plans, rng, 200_000)
check("correctness", "particles", np.abs(got / by_hand - 1).max() < 0.005, f"{got.round(2)} against {by_hand.round(2)}")

env, start = gym.make("CartPole-v1"), []
net = s.Layers(1, (4, 64, 64, 2))
state, action, new, over, counts = s.branch(Physics(1), net, rng.uniform(-0.05, 0.05, (1, 4, 4)), 30, 0.5, rng)
worst, ends = 0, []
for i in range(4):
    env.reset(seed=0)
    env.unwrapped.state = state[0, i]
    for t in range(30):
        row = i + 4 * t
        if not counts[0, row]:
            break
        seen, _, ended, _, _ = env.step(int(action[0, row]))
        worst = max(worst, np.abs(seen - new[0, row]).max())
        assert ended == over[0, row]
    ends.append(t)
q, target = s.Layers(2, (4, 8, 8, 2)), s.Layers(2, (4, 8, 8, 2))
parts = [rng.standard_normal((2, 5, 4)), rng.integers(2, size=(2, 5)), rng.standard_normal((2, 5, 4)), rng.integers(2, size=(2, 5)), np.ones((2, 5))]
one = lambda model, m: lambda x: model(x[None].expand(2, *x.shape))[m]
batch = [torch.tensor(parts[0], dtype=torch.float32), torch.tensor(parts[1]), torch.ones(2, 5), torch.tensor(parts[2], dtype=torch.float32), torch.tensor(parts[3], dtype=torch.float32)]
sum(s.dqn["clipped_loss"](one(q, m), one(target, m), [b[m] for b in batch], 0.99) for m in range(2)).backward()
wanted = [w.grad.clone() for w in q.parameters()]
assert max(float(g.abs().max()) for g in wanted) > 1e-3
s.learn(q, target, torch.optim.SGD(q.parameters(), lr=0.0), parts, 0.99)
slopes = max(float((w.grad - g).abs().max()) for w, g in zip(q.parameters(), wanted))
check("correctness", "dreams", worst < 1e-5 and slopes < 1e-6, f"four dreams of {ends} steps, largest difference to Gymnasium {worst:.0e}; slopes of the update differ by {slopes:.0e}")


def random_world(rng, states=20, actions=4):
    P = np.zeros((states, actions, states))
    for i, a in itertools.product(range(states), range(actions)):
        P[i, a, rng.choice(states, 3, False)] = rng.dirichlet(np.ones(3))
    return P


def towards(old, other, distance):
    """Move distributions in the direction of others until they are `distance` apart (half of the summed differences)."""
    apart = np.abs(other - old).sum(-1, keepdims=True) / 2
    return old + np.minimum(1, distance / apart) * (other - old)


allowed = lambda k, p, m, g: 2 * (g ** (k + 1) * p / (1 - g) ** 2 + g ** k * p / (1 - g) + k * m / (1 - g))
g, k, share = 0.9, np.arange(31), 0
for _ in range(20 if smoke else 200):
    p, m = rng.uniform(0, 0.4), rng.uniform(0, 0.2)
    P, r = random_world(rng), rng.random((20, 4))
    old = rng.dirichlet(np.ones(4), 20)
    policy = towards(old, np.eye(4)[rng.integers(4, size=20)], p)
    under = lambda pi, P: np.einsum("sa,sat->st", pi, P)
    real, before, dream, pay = under(policy, P), under(old, P), under(policy, towards(P, random_world(rng), m)), (policy * r).sum(1)
    truth = np.linalg.solve(np.eye(20) - g * real, pay)[0]
    d, earlier = np.eye(20)[0], [np.eye(20)[0]]
    for t in range(200):
        earlier.append(earlier[-1] @ before)
    for length in k:                                               # at time t the state has made t - length old steps and then `length` dreamt ones
        power, total = [np.eye(20)], 0
        for t in range(length):
            power.append(power[-1] @ dream)
        for t in range(200):
            total += g ** t * (earlier[max(0, t - length)] @ power[min(t, length)] @ pay)
        share = max(share, abs(total - truth) / allowed(length, p, m, g))
rule = []
for _ in range(2000):
    p, m, g = rng.uniform(0.01, 0.3), rng.uniform(0.001, 0.3), rng.uniform(0.8, 0.98)
    rule.append(next(k for k in itertools.count() if g ** k * p <= m) == allowed(np.arange(400), p, m, g).argmin())
later = [allowed(np.arange(100), p, m + 2 * p, 0.95) + 4 * p / 0.05 for p in (0.01, 0.3) for m in (0, 0.1)]      # theorem 4.2
check("correctness", "bound", share <= 1 and all(rule) and all(x.argmin() == 0 for x in later), f"the real error is at most {share:.3f} of the bound; the rule finds the best length in {sum(rule)} of 2000 cases; theorem 4.2 is always best at 0")
problems = exercise.grade(solutions)
check("correctness", "solutions", not problems, f"problems found: {problems}")

# ================================================================ the results of the experiments
cost = lambda aims: s.slide_cost(np.array(aims), 1.0)
stairs = {f"{n} slides, {steps} steps": {name: cost(sum((p.get()[name] for p in parts), [])) for name in ("one", "one, spread", "five", "five, spread", "line")} for (n, steps), parts in jobs["slides"].items()}
results["stairs"] = {k: {name: mean_se(c) + [float(np.median(c))] for name, c in row.items()} for k, row in stairs.items()}
for k, row in results["stairs"].items():
    print(f"      {k}:", {name: [round(x, 2) for x in v] for name, v in row.items()})
c = results["curve"] = jobs["curves"].get()
grid, m, sd = np.array(c["grid"]), np.array(c["mean"]), np.array(c["spread"])
places = {"data": (grid > -0.9) & (grid < 0.4), "gap": (grid > 0.55) & (grid < 0.75), "outside": (grid > 1.15) | (grid < -1.15)}
fresh = curve(grid) + noise(grid) * np.random.default_rng(5).standard_normal((400, 1, len(grid)))
kinds = {}
for name, where in places.items():
    world, ignorance = (sd ** 2).mean(1)[:, where], m.var(1)[:, where]
    error = m.mean(1)[:, where] - curve(grid[where])
    inside = [np.abs(fresh[..., where] - m.mean(1)[:, where]) < 1.96 * np.sqrt(v) for v in (world, world + ignorance)]
    kinds[name] = {"disagreement": np.sqrt(ignorance.mean(1)), "error": np.sqrt((error ** 2).mean(1)), "world": np.sqrt(world.mean(1)), "covered by noise": inside[0].mean((0, 2)), "covered": inside[1].mean((0, 2))}
results["kinds"] = {name: {k: [float(np.median(v)), float(v.min()), float(v.max())] for k, v in row.items()} for name, row in kinds.items()}
print("      curve, median lowest highest:", {name: {k: np.round(v, 3).tolist() for k, v in row.items()} for name, row in results["kinds"].items()})
at0 = results["noise at 0"] = [float(np.median(np.sqrt((sd[:, :, np.abs(grid).argmin()] ** 2).mean(1)))), noise(0.0)]
w = results["wheels"] = jobs["wheels"].get()
effect = np.array(w["effect"])
results["pushes"] = {str(p): [float(effect[..., i].mean()), float(np.median(effect[..., i].std(1)))] for i, p in enumerate(w["push"])}
print("      effect of a push, mean and disagreement:", {k: np.round(v, 3).tolist() for k, v in results["pushes"].items()}, "standard deviation at 0:", np.round(at0, 3).tolist())
swings = [j.get() for j in jobs["swings"]]
results["swings"] = {name: [r[name] for r in swings] for name in ("one", "five, spread")}
gain = np.array(results["swings"]["five, spread"]) - results["swings"]["one"]
if not smoke:
    print("      pendulum:", {name: np.round(mean_se(x)).tolist() for name, x in results["swings"].items()}, "difference", np.round(mean_se(gain)).tolist())
tests = [np.array(j.get()) for j in jobs["poles"]]
names = [str(k) for k in LENGTHS] + ([] if smoke else ["5, true physics", "0, one update"])
results["poles"] = {name: x.tolist() for name, x in zip(names, tests)}
for name, x in results["poles"].items():
    x = np.array(x)
    print(f"      pole, dreams of {name}:", x.mean(1).round().tolist(), "+-", (x.std(1, ddof=1) / x.shape[1] ** 0.5).round().tolist())

one_digit = lambda x: round(float(x), 1)
two = lambda x: round(float(x), 2)
want = {"slide table": [[2.24, 5.38, 6.19, 14.03], [1.34, 3.50, 3.96, 4.86], [1.09, 2.93, 3.29, 3.36], [1.02, 2.77, 3.11, 3.12], [1, 2.72, 3.05, 3.05]], "falls": 0.33, "bootstrap": [1.70, 2.08, 0.82], "loss": [2.5, 2.33, 1.30]}
real = {"slide table": [[two(x) for x in row] for row in table.values()], "falls": two(100 * (stops < 0).mean()), "bootstrap": [two(draws.std()), two(numbers.std(ddof=1) / 3 ** 0.5), two((2 / 3) ** 0.5)], "loss": [two(ell(v)) for v in (1, 100, 5)]}
if not smoke:
    want |= {"stairs": {"10 slides, 500 steps": [35.5, 25.0, 20.1, 11.1, 3.7], "20 slides, 500 steps": [38.5, 24.2, 14.7, 5.0, 3.3], "50 slides, 500 steps": [44.4, 36.2, 8.8, 3.5, 3.2], "200 slides, 500 steps": [46.8, 41.3, 3.2, 3.1, 3.1],
                        "20 slides, 2000 steps": [35.6, 19.6, 17.4, 7.2, 3.3]},
             "curve": [0.26, 0.021, 0.015, 0.019, 0.025, 95, 85, 24], "pushes": [0.5, 0.01, 0.99, 0.02, 1.95, 0.05, 2.85, 0.1], "swings": [-904, -1193, -289, 97], "bound": 2,
             "poles": [[42, 12], [181, 14], [148, 10], [184, 21], [198, 13], [167, 14]]}
    real |= {"stairs": {k: [one_digit(row[n][0]) for n in ("one", "five", "one, spread", "five, spread", "line")] for k, row in results["stairs"].items()}}
    middle = lambda place, what: results["kinds"][place][what][0]
    real |= {"curve": [two(at0[0])] + [round(middle(p, w), 3) for p in ("data", "gap") for w in ("disagreement", "error")] + [round(100 * middle(p, "covered")) for p in places],
             "pushes": [two(x) for p in ("0.5", "1.0", "2.0", "3.0") for x in results["pushes"][p]], "swings": [round(mean_se(results["swings"][n])[0]) for n in ("one", "five, spread")] + [round(x) for x in mean_se(gain)], "bound": round(100 * share),
             "poles": [[round(x) for x in mean_se(np.array(results["poles"][n])[3:].mean(0))] for n in ("0, one update", "0", "1", "5", "20", "5, true physics")]}
    print("      for the text:", real)
off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))

# ================================================================ predictions
s20 = stairs["20 slides, 500 steps"]
apart = lambda a, b: mean_se(s20[a] - s20[b])
first, second = apart("one, spread", "five, spread"), apart("five", "one, spread")
check("prediction", "P1", first[0] > 2 * first[1] and second[0] > 2 * second[1], f"one with spread costs {first[0]:.1f} +- {first[1]:.1f} more than five with spread, five without {second[0]:.1f} +- {second[1]:.1f} more than one with")
ratio = kinds["gap"]["error"] / kinds["gap"]["disagreement"]
check("prediction", "P2", 0.5 <= np.median(ratio) <= 2, f"median ratio {np.median(ratio):.2f}, from {ratio.min():.2f} to {ratio.max():.2f}")
short = kinds["outside"]["error"] / kinds["outside"]["disagreement"]
check("prediction", "P3", np.mean(short > 2) >= 0.5, f"in {int((short > 2).sum())} of {len(short)} data sets, median ratio {np.median(short):.1f}")
if not smoke:
    check("prediction", "P4", mean_se(gain)[0] <= 2 * mean_se(gain)[1], f"five with spread minus one plain: {mean_se(gain)[0]:.0f} +- {mean_se(gain)[1]:.0f}")
    late = {name: np.array(x)[3:].mean(0) for name, x in results["poles"].items()}
    results["pole late"] = {name: mean_se(x) for name, x in late.items()}
    print("      pole, average from step 1000 on:", {name: np.round(x).tolist() for name, x in results["pole late"].items()})
    apart = lambda a, b: [late[a].mean() - late[b].mean(), math.sqrt((late[a].var(ddof=1) + late[b].var(ddof=1)) / LEARNERS)]
    diffs = {name: apart(name, "0") for name in ("1", "5", "20", "5, true physics")}
    check("prediction", "P5", all(d[0] <= 2 * d[1] for d in diffs.values()), f"minus real examples only: {({n: [round(x) for x in d] for n, d in diffs.items()})}")
    more = apart("0", "0, one update")
    check("prediction", "P6", more[0] > 2 * more[1], f"{more[0]:.0f} +- {more[1]:.0f}")
(here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
pool.close()
raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
