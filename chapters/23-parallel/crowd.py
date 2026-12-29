"""a2c() of scratch.py for many learners side by side, each with its own networks, robots and step size. For the experiments only.

Every weight gets one more axis, the learner. The learners share the calls to PyTorch and nothing else.
validate.py compares one update with a2c_loss() and torch.optim.Adam.
"""
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

s = SimpleNamespace(**runpy.run_path(str(Path(__file__).parent / "scratch.py")))     # not an import, so that later chapters can load this file


class Nets:
    """One network of make_net() per learner."""

    def __init__(self, nets):
        rows = zip(*[[p.detach().clone() for p in net.parameters()] for net in nets])
        self.weights = [torch.stack(row).requires_grad_() for row in rows]

    def __call__(self, x):                                        # [..., learner, robot, input]
        W1, b1, W2, b2 = self.weights
        return torch.tanh(x @ W1.mT + b1[:, None]) @ W2.mT + b2[:, None]


class Adam:
    """torch.optim.Adam, with one step size per learner."""

    def __init__(self, weights, lr):
        self.weights, self.lr, self.t = weights, torch.as_tensor(lr, dtype=torch.float32), 0
        self.mean, self.square = [torch.zeros_like(w) for w in weights], [torch.zeros_like(w) for w in weights]

    def step(self, grads):
        self.t += 1
        with torch.no_grad():
            for w, g, m, v in zip(self.weights, grads, self.mean, self.square):
                m.lerp_(g, 0.1)
                v.lerp_(g ** 2, 0.001)
                w -= self.lr.view(-1, *[1] * (w.dim() - 1)) * m / (1 - 0.9 ** self.t) / ((v / (1 - 0.999 ** self.t)).sqrt() + 1e-8)


def start(seeds, inputs, outputs):
    """The networks that a2c() makes for these seeds."""
    pairs = []
    for seed in seeds:
        torch.manual_seed(seed)
        pairs.append((s.make_net(inputs, outputs), s.make_net(inputs, 1)))
    return [Nets(nets) for nets in zip(*pairs)]


def split(x, learners):
    """An array [time, robot] of all learners as [time, learner, robot]."""
    return x.reshape(len(x), learners, -1, *x.shape[2:])


def slopes(actor, critic, batch, gamma=0.99, bonus=0.0, mistake=None, returns=s.n_step_returns):
    """The slopes of a2c_loss() for every learner. The batch has arrays [time, learner, robot].

    mistake: None, "resets" (learn from the new starts too), "resets, actor" and "resets, critic" (one of the two does),
    "clock" (take a stop by the clock for an end), "borders" (do not notice any end)
    returns: another function for the targets, with the arguments of n_step_returns()
    """
    states, actions, rewards, terminated, truncated, real = batch
    if mistake == "clock":
        terminated, truncated = terminated | truncated, truncated & False
    if mistake == "borders":
        terminated, truncated = terminated & False, truncated & False
    states, everything, real = torch.from_numpy(states), torch.ones(real.shape), torch.from_numpy(real).float()
    value = critic(states)[..., 0]
    advantage = torch.from_numpy(returns(rewards, value.detach().numpy(), terminated, truncated, gamma)).float() - value[:-1]
    logs = torch.log_softmax(actor(states[:-1]), -1)
    chosen = logs.gather(-1, torch.from_numpy(actions)[..., None])[..., 0]
    mean = lambda x, rows: ((x * rows).sum((0, 2)) / rows.sum((0, 2))).sum()
    loss = mean(-advantage.detach() * chosen + bonus * (logs.exp() * logs).sum(-1), everything if mistake in ("resets", "resets, actor") else real)
    loss = loss + mean(advantage ** 2, everything if mistake in ("resets", "resets, critic") else real)
    return torch.autograd.grad(loss, actor.weights + critic.weights)


def trial(make, act, learners, robots=10):
    """Average length of `robots` fresh runs per learner. The runs of the training would not do: with many robots
    a long run began many updates ago, so its length speaks about an older policy."""
    crew = s.Crew(make(learners * robots), 12345)
    length, going = np.zeros(learners * robots), np.ones(learners * robots, bool)
    while going.any():
        length += going
        s.rollout(crew, act, 1)
        going &= ~crew.over
    return length.reshape(learners, robots).mean(axis=1)


def a2c(make, seeds, lrs, moves, robots, steps=5, repeat=1, tests=10, **options):
    """One learner per pair of seed and step size. make(n) gives n copies of the world, the options go to slopes().

    Gives the length of fresh runs at `tests` moments of the training, [learner, moment], and the networks.
    """
    learners = len(seeds)
    envs, rng = make(learners * robots), np.random.default_rng(seeds[0])
    actor, critic = start(seeds, envs.single_observation_space.shape[0], int(envs.single_action_space.n))
    optimiser, crew = Adam(actor.weights + critic.weights, lrs), s.Crew(envs, int(rng.integers(2 ** 31)))
    act = lambda states: s.draw(lambda x: actor(x.view(learners, -1, x.shape[1])).flatten(0, 1), rng)(states)
    used, lengths = 0, []                                         # moves per learner, averaged over the learners
    while len(lengths) < tests:
        parts = [[split(x, learners) for x in s.rollout(crew, act, steps)] for _ in range(repeat)]
        optimiser.step(slopes(actor, critic, [np.concatenate(x, axis=2) for x in zip(*parts)], **options))
        used += sum(part[5].sum() for part in parts) / learners
        if used >= (len(lengths) + 1) * moves / tests:
            lengths.append(trial(make, act, learners))
    return np.array(lengths).T, actor, critic
