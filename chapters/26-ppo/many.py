"""ppo() of scratch.py for many learners side by side, each with its own networks, robots and settings. For the experiments only.

Every weight gets one more axis, the learner. validate.py checks that a single learner ends with the weights of ppo().
The networks go to the graphics card if there is one, because several hundred small networks are one large product there.
"""
import numpy as np
import torch

import scratch as s

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    torch.cuda.set_per_process_memory_fraction(min(1, 3 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))      # at most 3 GB
NONE = float("inf")
STANDARD = {"lr": 2.5e-4, "epochs": 4, "lam": 0.95, "clip": 0.2, "bonus": 0.01, "max_norm": 0.5, "normalise": True, "anneal": True, "orthogonal": True,
            "clip_value": NONE,                                   # a limit for the critic too, as in many programs
            "clock": False, "starts": False}                      # True: takes a stop by the clock for an end; learns from the new starts too


def forward(weights, x):                                          # x is [learner, row, input]
    W1, b1, W2, b2, W3, b3 = weights
    x = torch.tanh(torch.baddbmm(b1[:, None], x, W1.mT))
    x = torch.tanh(torch.baddbmm(b2[:, None], x, W2.mT))
    return torch.baddbmm(b3[:, None], x, W3.mT)


def plain_net(inputs, outputs, last, hidden=64):
    """make_net() with the starting weights of PyTorch."""
    layers = [torch.nn.Linear(inputs, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, outputs)]
    return torch.nn.Sequential(*layers)


def start(jobs, inputs, outputs):
    """The networks that ppo() makes for these seeds, as lists of weights with the learner in front."""
    pairs = []
    for job in jobs:
        torch.manual_seed(job["seed"])
        make = s.make_net if job["orthogonal"] else plain_net
        pairs.append((make(inputs, outputs, 0.01), make(inputs, 1, 1.0)))
    return [[torch.stack([p.detach() for p in row]).to(DEVICE).requires_grad_() for row in zip(*[net.parameters() for net in nets])] for nets in zip(*pairs)]


def losses(actor, critic, rows, weight, have):
    """ppo_loss() for every learner. rows are [learner, row, ...], weight is 0 for the padding, have[name] is [learner, 1]."""
    states, actions, old, gain, target, value = rows
    count = weight.sum(1, keepdim=True)
    mean = lambda x: (x * weight).sum(1) / count[:, 0]
    middle = mean(gain)[:, None]
    scatter = (((gain - middle) ** 2 * weight).sum(1, keepdim=True) / (count - 1)).sqrt()
    gain = torch.where(have["normalise"] > 0, (gain - middle) / (scatter + 1e-8), gain)
    logs = torch.log_softmax(forward(actor, states), -1)
    ratio = (logs.gather(-1, actions[..., None])[..., 0] - old).exp()
    clip, clip_value = have["clip"], have["clip_value"]
    objective = torch.minimum(ratio * gain, torch.minimum(torch.maximum(ratio, 1 - clip), 1 + clip) * gain)
    guess = forward(critic, states)[..., 0]
    near = value + torch.minimum(torch.maximum(guess - value, -clip_value), clip_value)
    error = torch.maximum((guess - target) ** 2, (near - target) ** 2)
    return -mean(objective) + 0.25 * mean(error) - have["bonus"][:, 0] * mean(-(logs.exp() * logs).sum(-1))


def ppo(make, jobs, moves, robots=4, steps=128, parts=4, gamma=0.99, watch=lambda **_: None):
    """One learner per job, a dictionary with a seed and whatever differs from STANDARD. make(n) gives n copies of the world.

    Returns the finished runs as rows (learner, moves of this learner so far, return) and the weights.
    """
    jobs = [STANDARD | job for job in jobs]
    L = len(jobs)
    have = {k: torch.tensor([[float(job[k])] for job in jobs], device=DEVICE) for k in STANDARD}
    each_robot = lambda k: np.repeat([job[k] for job in jobs], robots)
    clock, starts, lam = each_robot("clock"), each_robot("starts"), each_robot("lam")
    envs, rngs = make(L * robots), [np.random.default_rng([job["seed"], 1]) for job in jobs]
    actor, critic = start(jobs, envs.single_observation_space.shape[0], int(envs.single_action_space.n))
    knobs = actor + critic
    along = lambda x, w: x.view(-1, *[1] * (w.dim() - 1))
    first, second, turns = [torch.zeros_like(w) for w in knobs], [torch.zeros_like(w) for w in knobs], torch.zeros(L, device=DEVICE)
    crew, updates, runs, total = s.Crew(envs, jobs[0]["seed"]), moves // (steps * robots), [], np.zeros(L * robots)
    each = torch.arange(L, device=DEVICE)[:, None]
    for update in range(updates):
        old, draws = [], np.stack([rng.random((steps, robots, 1)) for rng in rngs], axis=1)

        here = [[w.detach().cpu() for w in net] for net in (actor, critic)]        # few rows at a time, so the processor is faster

        def act(states):
            logs = torch.log_softmax(forward(here[0], torch.from_numpy(states).view(L, robots, -1)), -1).numpy()
            actions = (draws[len(old)] > np.exp(logs).cumsum(axis=-1)[..., :-1]).sum(axis=-1)
            old.append(np.take_along_axis(logs, actions[..., None], -1)[..., 0])
            return actions.ravel()

        states, actions, rewards, terminated, truncated, real = s.rollout(crew, act, steps)
        for k, (reward, end, now) in enumerate(zip(rewards, terminated | truncated, real)):
            total = np.where(now, total + reward, 0.0)
            runs += [(i // robots, (update * steps + k + 1) * robots, total[i]) for i in np.flatnonzero(end)]
        split = lambda x: np.moveaxis(x.reshape(len(x), L, robots, *x.shape[2:]), 1, 0).reshape(L, len(x) * robots, *x.shape[2:])       # [learner, time and robot]
        values = forward(here[1], torch.from_numpy(split(states)))[..., 0].numpy()
        table = np.moveaxis(values.reshape(L, steps + 1, robots), 0, 1).reshape(steps + 1, L * robots)
        gain = s.advantages(rewards, table, terminated | (truncated & clock), truncated & ~clock, gamma, lam)
        columns = [split(x) for x in (states[:-1], actions, np.array(old).reshape(steps, -1), gain.astype(np.float32), (gain + table[:-1]).astype(np.float32), table[:-1])]
        columns = [torch.from_numpy(x).to(DEVICE) for x in columns]
        rows = [np.flatnonzero(r) for r in split(real | starts)]
        rate = have["lr"][:, 0] * torch.where(have["anneal"][:, 0] > 0, 1 - update / updates, 1.0)
        for epoch in range(max(job["epochs"] for job in jobs)):
            awake = (have["epochs"][:, 0] > epoch).float()        # learners with fewer passes wait
            pieces = [np.array_split(r[rng.permutation(len(r))], parts) if epoch < job["epochs"] else np.array_split(r, parts) for r, rng, job in zip(rows, rngs, jobs)]
            pick, weight = np.zeros((parts, L, steps * robots // parts), int), np.zeros((parts, L, steps * robots // parts), np.float32)
            for i, piece in enumerate(pieces):
                for k, p in enumerate(piece):
                    pick[k, i, :len(p)], weight[k, i, :len(p)] = p, 1
            for chosen, weight in zip(torch.from_numpy(pick).to(DEVICE), torch.from_numpy(weight).to(DEVICE)):
                loss = losses(actor, critic, [c[each, chosen] for c in columns], weight, have)
                grads = torch.autograd.grad(loss.sum(), knobs)
                with torch.no_grad():
                    turns += awake
                    shrink = (have["max_norm"][:, 0] / (sum((g ** 2).flatten(1).sum(1) for g in grads).sqrt() + 1e-6)).clamp(max=1)
                    for w, g, m, v in zip(knobs, grads, first, second):
                        g, on = g * along(shrink, w), along(awake, w)
                        m += on * 0.1 * (g - m)
                        v += on * 0.001 * (g ** 2 - v)
                        n = along(turns, w)
                        w -= on * along(rate, w) * m / (1 - 0.9 ** n) / ((v / (1 - 0.999 ** n)).sqrt() + 1e-5)
        watch(update=update, actor=actor, critic=critic, columns=columns, rows=rows)
    return np.array(runs), actor, critic


def last(runs, learners, n=100):
    """The average return of the last n finished runs of every learner."""
    return np.array([runs[runs[:, 0] == i][-n:, 2].mean() for i in range(learners)])


class Acrobats:
    """Acrobot-v1 of Gymnasium for many robots, calculated as arrays. validate.py compares every step with the original."""

    class single_observation_space:
        shape = (6,)

    class single_action_space:
        n = 3

    def __init__(self, num_envs, limit=500):
        self.num_envs, self.limit = num_envs, limit

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.body = self.rng.uniform(-0.1, 0.1, (4, self.num_envs))       # two angles, two speeds
        self.age, self.over = np.zeros(self.num_envs, int), np.zeros(self.num_envs, bool)
        return self.look(), {}

    def look(self):
        a, b, da, db = self.body
        return np.stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b), da, db], axis=1).astype(np.float32)

    @staticmethod
    def bend(body, torque):                                       # masses, lengths and moments of inertia are 1, the centres lie at 0.5
        a, b, da, db = body
        d1, d2 = 0.25 + 1.25 + np.cos(b) + 2, 0.25 + 0.5 * np.cos(b) + 1
        phi2 = 4.9 * np.cos(a + b - np.pi / 2)
        phi1 = -0.5 * db ** 2 * np.sin(b) - db * da * np.sin(b) + 14.7 * np.cos(a - np.pi / 2) + phi2
        ddb = (torque + d2 / d1 * phi1 - 0.5 * da ** 2 * np.sin(b) - phi2) / (1.25 - d2 ** 2 / d1)
        return np.stack([da, db, -(d2 * ddb + phi1) / d1, ddb])

    def step(self, action):
        torque, y, h = np.asarray(action) - 1.0, self.body, 0.2
        k1 = self.bend(y, torque)
        k2 = self.bend(y + h / 2 * k1, torque)
        k3 = self.bend(y + h / 2 * k2, torque)
        k4 = self.bend(y + h * k3, torque)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        y = np.stack([(y[0] + np.pi) % (2 * np.pi) - np.pi, (y[1] + np.pi) % (2 * np.pi) - np.pi, y[2].clip(-4 * np.pi, 4 * np.pi), y[3].clip(-9 * np.pi, 9 * np.pi)])
        self.body = np.where(self.over, self.rng.uniform(-0.1, 0.1, y.shape), y)      # after an end the next step is only a new start
        self.age = np.where(self.over, 0, self.age + 1)
        up = (-np.cos(self.body[0]) - np.cos(self.body[0] + self.body[1]) > 1) & ~self.over
        reward = np.where(up | self.over, 0.0, -1.0)
        truncated = self.age >= self.limit
        self.over = up | truncated
        return self.look(), reward, up, truncated, {}
