"""Chapter 35: models that say how sure they are, and what a planner can do with that.   python scratch.py

It loads the pendulum and the planner of chapter 34 and the Q-learner of chapter 15.
"""
import math
import runpy
from pathlib import Path

import numpy as np
import torch
from torch import nn

here = Path(__file__).parent
models = runpy.run_path(str(here / "../34-models/scratch.py"))


# ---------------------------------------------------------------- a robot that slides towards the stairs
def slide_cost(mean, spread, fall=100):
    """Average cost if the robot stops at a normal distance from the edge. A missing step costs 1, a fall costs 100."""
    z = np.clip(mean / np.maximum(spread, 1e-9), -30, 30)
    bell, fallen = np.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi), np.vectorize(math.erfc)(z / math.sqrt(2)) / 2
    return mean * (1 - fallen) + spread * bell + fall * fallen


AIMS = np.linspace(0, 10, 1001)


def best_aim(spread, fall=100):
    return AIMS[slide_cost(AIMS, spread, fall).argmin()]


def choose_aim(model, robots):
    """Each robot asks its own members what every aim would cost and takes the aim with the lowest average."""
    mean, spread = model(np.tile(AIMS[:, None] / 5 - 1, (model.members, 1, 1)))
    cost = slide_cost(mean[..., 0], spread[..., 0]).reshape(robots, -1, len(AIMS)).mean(1)
    return AIMS[cost.argmin(1)]


# ---------------------------------------------------------------- a network that predicts a mean and a spread
def gaussian_loss(mean, log_var, y):
    """How surprised the prediction is by y, up to a constant."""
    return (((y - mean) ** 2 * torch.exp(-log_var) + log_var) / 2).mean()


class Layers(nn.Module):
    """Several small networks side by side. Inputs and outputs have the shape (members, rows, numbers)."""

    def __init__(self, members, sizes):
        super().__init__()
        limit = lambda n: 1 / math.sqrt(n)                         # the usual random start of PyTorch
        self.W = nn.ParameterList([nn.Parameter((2 * torch.rand(members, a, b) - 1) * limit(a)) for a, b in zip(sizes, sizes[1:])])
        self.b = nn.ParameterList([nn.Parameter((2 * torch.rand(members, 1, b) - 1) * limit(a)) for a, b in zip(sizes, sizes[1:])])

    def forward(self, x):
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = torch.baddbmm(b, x, W)
            if i < len(self.W) - 1:
                x = nn.functional.silu(x)
        return x


class Ensemble:
    """Members that differ in their random start and in the examples they learn from. Each predicts a mean and a spread."""

    def __init__(self, count, outputs, seed, members=5, hidden=64, noise=True):
        torch.manual_seed(seed)
        self.members, self.outputs, self.seed, self.noise = members, outputs, seed, noise
        self.net = Layers(members, (count, hidden, hidden, 2 * outputs))

    def fit(self, x, y, steps=2000, batch=128, lr=2e-3):
        """x and y have the shape (rows, numbers), or (members, rows, numbers) if every member has data of its own."""
        x, y = (np.broadcast_to(a, (self.members, *a.shape[-2:])) for a in (x, y))
        self.scale = y.std(1, keepdims=True)                       # large and small numbers count alike
        x, y = (torch.tensor(a, dtype=torch.float32) for a in (x, y / self.scale))
        pick, every, count = torch.Generator().manual_seed(self.seed), torch.arange(self.members)[:, None], x.shape[1]
        own = torch.randint(count, (self.members, count), generator=pick)       # one resample for each member
        optimiser = torch.optim.Adam(self.net.parameters(), lr=lr)
        for _ in range(steps):
            rows = own.gather(1, torch.randint(count, (self.members, batch), generator=pick))
            mean, log_var = self.raw(x[every, rows])
            loss = gaussian_loss(mean, log_var, y[every, rows]) if self.noise else ((mean - y[every, rows]) ** 2).mean()
            optimiser.zero_grad()
            (self.members * loss).backward()                       # each member gets its own full slope
            optimiser.step()
        return self

    def raw(self, x):
        mean, log_var = self.net(x).split(self.outputs, -1)
        log_var = 1 - nn.functional.softplus(1 - log_var)          # at most e, in units of the variance of the data
        return mean, -12 + nn.functional.softplus(log_var + 12)    # and not quite 0

    @torch.no_grad()
    def __call__(self, x):
        """Mean and spread of every member, for x of the shape (members, rows, numbers) or (rows, numbers)."""
        x = torch.tensor(np.asarray(x), dtype=torch.float32)
        mean, log_var = self.raw(x if x.dim() == 3 else x.expand(self.members, *x.shape))
        spread = torch.exp(log_var / 2) if self.noise else torch.zeros_like(mean)
        return mean.numpy() * self.scale, spread.numpy() * self.scale


def two_kinds(mean, spread):
    """The variance of the world, averaged over the members, and the variance between their means."""
    return (spread ** 2).mean(0), mean.var(0)


# ---------------------------------------------------------------- plans, imagined by many particles
def imagine_many(model, inputs, reward, state, plans, rng, particles=20):
    """The average promise for each plan. Every particle belongs to one member for the whole plan."""
    count, each = len(plans), particles // model.members
    states = np.tile(state, (model.members, count * each, 1))
    actions = np.repeat(plans, each, axis=0)
    total = np.zeros(states.shape[:2])
    for t in range(plans.shape[1]):
        action = np.broadcast_to(actions[:, t], (model.members, *actions[:, t].shape))
        total += reward(states, action)
        mean, spread = model(inputs(states, action))
        states = states + mean + spread * rng.standard_normal(mean.shape)
    return total.reshape(model.members, count, each).mean((0, 2))


# ---------------------------------------------------------------- short dreams for a Q-learner
dqn = runpy.run_path(str(here / "../15-dqn/scratch.py"))


def fallen(state):
    """The pole of chapter 15 is down, or the cart has left the track."""
    return (np.abs(state[..., 0]) > 2.4) | (np.abs(state[..., 2]) > np.radians(12))


def with_push(state, action):
    return np.concatenate([state, 2.0 * action[..., None] - 1], -1)


def act(net, state, chance, rng):
    """For every learner and each of its states the best action, or with the given chance a random one."""
    with torch.no_grad():
        best = net(torch.tensor(state, dtype=torch.float32)).argmax(-1).numpy()
    return np.where(rng.random(best.shape) < chance, rng.integers(2, size=best.shape), best)


def branch(model, net, state, length, chance, rng):
    """Short dreams of several learners. They begin in real states of the shape (learners, rows, 4) and last `length` steps."""
    learners, rows = state.shape[:2]
    dreamt, alive = [], np.ones((learners, rows), bool)
    for _ in range(length):
        action = act(net, state, chance, rng)
        mean, spread = model(np.repeat(with_push(state, action), model.members // learners, 0))
        mean, spread = (a.reshape(learners, -1, rows, 4) for a in (mean, spread))
        pick = np.arange(learners)[:, None], rng.integers(mean.shape[1], size=(learners, rows)), np.arange(rows)      # any member, anew in each step
        new = state + mean[pick] + spread[pick] * rng.standard_normal(state.shape)
        dreamt.append((state, action, new, fallen(new), alive))
        state, alive = new, alive & ~fallen(new)
    return [np.concatenate(a, 1) for a in zip(*dreamt)]


def practise(length, seed, model=None, learners=10, steps=2000, updates=4, refit=250, dreams=10_000, real=16, batch=128, gamma=0.99, lr=5e-4, period=500, explore=1000, test_every=250):
    """DQN on the pole with `updates` learning steps for each real one. Most examples come from dreams of `length` steps, or none if it is 0.

    Returns for every test how long the greedy policies keep the pole up, one number for each learner.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net, target = Layers(learners, (4, 64, 64, 2)), Layers(learners, (4, 64, 64, 2))
    target.load_state_dict(net.state_dict())
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    model = model or Ensemble(5, 4, seed, members=5 * learners)
    poles, age = dqn["Poles"](learners, seed), np.zeros(learners, int)
    seen = [np.zeros((learners, steps, *shape)) for shape in ((4,), (), (4,), ())]               # state, action, next state, over
    every, history, dreamt, done = np.arange(learners)[:, None], [], None, 0
    for t in range(steps):
        state = poles.state.copy()
        action = act(net, state[:, None], max(0.05, 1 - t / explore), rng)[:, 0]
        ended = poles.step(action)
        for store, value in zip(seen, (state, action, poles.state, ended)):
            store[:, t] = value
        age += 1
        again = ended | (age == 500)
        poles.state[again], age[again] = rng.uniform(-0.05, 0.05, (again.sum(), 4)), 0
        if t + 1 < refit:
            continue
        if length and (t + 1) % refit == 0:
            known = [np.repeat(a[:, :t + 1], model.members // learners, 0) for a in seen]
            model.fit(with_push(known[0], known[1]), known[2] - known[0], steps=400)
            starts = seen[0][every, rng.integers(t + 1, size=(learners, dreams // length))]
            dreamt = branch(model, net, starts, length, 0.05, rng)
        for _ in range(updates):
            rows = rng.integers(t + 1, size=(learners, batch))
            parts = [a[every, rows] for a in seen] + [np.ones((learners, batch))]
            if length:
                rows = rng.integers(dreamt[0].shape[1], size=(learners, batch - real))
                parts = [np.concatenate([a[:, :real], b[every, rows]], 1) for a, b in zip(parts, dreamt)]
            learn(net, target, optimiser, parts, gamma)
            done += 1
            if done % period == 0:
                target.load_state_dict(net.state_dict())
        if (t + 1) % test_every == 0:
            history.append(test_all(net, learners))
    return np.array(history)


def learn(net, target, optimiser, parts, gamma):
    """The update of chapter 15 for several learners at once. Examples that a dream made after its end do not count."""
    state, action, new, ended, counts = (torch.tensor(a, dtype=torch.float32) for a in parts)
    with torch.no_grad():
        goal = 1 + gamma * (1 - ended) * target(new).max(-1).values
    q = net(state).gather(-1, action.long()[..., None])[..., 0]
    loss = (nn.functional.smooth_l1_loss(q, goal, reduction="none") * counts).sum() / parts[0].shape[1]
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()


def test_all(net, learners, count=50, limit=500):
    rng, poles, moves, up = np.random.default_rng(0), dqn["Poles"](learners * count, 1), np.zeros(learners * count), np.ones(learners * count, bool)
    for _ in range(limit):
        moves += up
        up &= ~poles.step(act(net, poles.state.reshape(learners, count, 4), 0, rng).ravel())
    return moves.reshape(learners, count).mean(1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for tests in (0, 1, 5, 20):
        spread = math.sqrt(1 + 4 / (1 + 4 * tests))
        print(f"{tests} test slides: the stop scatters by {spread:.2f}, aim at {best_aim(spread):.2f}, cost {slide_cost(np.array(best_aim(spread)), spread):.2f}")
    rng, robots = np.random.default_rng(0), 8
    aim = rng.uniform(0, 10, (robots, 20, 1))
    stop = aim + rng.standard_normal(aim.shape)
    for members, noise in ((1, False), (1, True), (5, False), (5, True)):
        model = Ensemble(1, 1, 0, members * robots, noise=noise).fit(np.repeat(aim / 5 - 1, members, 0), np.repeat(stop, members, 0), steps=500, batch=20)
        chosen = choose_aim(model, robots)
        print(f"{members} network{'s' * (members > 1)} {'with' if noise else 'without'} a spread, 20 slides: {robots} robots aim at {chosen.mean():.2f} on average, real cost {slide_cost(chosen, 1).mean():.2f}")
    print("the first robot at an aim of 5:", *(f"{math.sqrt(v[0, 0]):.2f}" for v in two_kinds(*(a[:5] for a in model(np.zeros((1, 1)))))), "(noise of the world, disagreement)")
