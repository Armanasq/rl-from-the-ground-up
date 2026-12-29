"""The milestone of Part VII: every method learns from the same logs of the pendulum, drives, and is judged from the log alone.

A method is one entry of ROWS: a function that gets the list of logs and one seed for each, and returns one policy for each log.
A policy gets the angle, the speed, the reward received so far and the time step, as arrays, and returns the numbers of the torques.
A network of chapter 41 with one output for each torque becomes a policy by net_policy.
"""
import copy
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap
from torch.nn.functional import cross_entropy, smooth_l1_loss

import scratch as s

offline = s.offline
sequences = s.runpy.run_path(str(s.Path(__file__).parent / "../44-sequences/scratch.py"))
see, TORQUES, LENGTH, FAR = (offline[k] for k in ("see", "TORQUES", "LENGTH", "FAR"))
device = "cuda" if torch.cuda.is_available() else "cpu"


class Together:
    """Networks of the same shape, trained side by side."""

    def __init__(self, models, rate=0.001):
        self.base = copy.deepcopy(models[0]).to(device)
        self.weights = {k: v.detach().to(device).requires_grad_() for k, v in stack_module_state(models)[0].items()}
        self.each = vmap(lambda weights, *x: functional_call(self.base, weights, x))
        self.optimiser = torch.optim.Adam(self.weights.values(), lr=rate)

    def __call__(self, *x, weights=None):
        return self.each(weights or self.weights, *x)

    def step(self, loss):
        """loss is the sum over the networks, so each one gets its own gradient."""
        self.optimiser.zero_grad()
        loss.backward()
        self.optimiser.step()

    def single(self):
        models = []
        for i in range(len(next(iter(self.weights.values())))):
            models.append(copy.deepcopy(self.base).cpu())
            models[-1].load_state_dict({k: w[i].detach().cpu() for k, w in self.weights.items()})
        return models


def net_policy(net):
    def policy(angle, speed, received, time):
        with torch.no_grad():
            return net(torch.tensor(see(angle, speed))).argmax(dim=1).numpy()
    return policy


def table(logs, key):
    return torch.tensor(np.stack([log[key] for log in logs])).to(device)


def learn(logs, seeds, target, steps=6000, refresh=200):
    """learn of chapter 41 for many logs of the same length: "copy", "max" or "next"."""
    models = []
    for seed in seeds:
        torch.manual_seed(seed)
        models.append(offline["network"]())
    nets, rng = Together(models), torch.Generator(device).manual_seed(seeds[0])
    old = {k: w.detach().clone() for k, w in nets.weights.items()}
    x, new = (torch.tensor(np.stack([see(log[a], log[b]) for log in logs])).to(device) for a, b in (("angle", "speed"), ("new_angle", "new_speed")))
    action, after, reward = table(logs, "action"), table(logs, "next_action"), table(logs, "reward").float() / 10
    which = torch.arange(len(logs), device=device)[:, None]
    for step in range(1, steps + 1):
        rows = torch.randint(x.shape[1], (len(logs), 256), device=device, generator=rng)
        out = nets(x[which, rows])
        if target == "copy":
            loss = cross_entropy(out.flatten(0, 1), action[which, rows].flatten(), reduction="sum") / 256
        else:
            with torch.no_grad():
                q = nets(new[which, rows], weights=old)
                q = q.max(dim=2).values if target == "max" else q.gather(2, after[which, rows][:, :, None])[:, :, 0]
            loss = smooth_l1_loss(out.gather(2, action[which, rows][:, :, None])[:, :, 0], reward[which, rows] + FAR * q, reduction="sum") / 256
        nets.step(loss)
        if step % refresh == 0:
            old = {k: w.detach().clone() for k, w in nets.weights.items()}
    return nets.single()


def read(logs, seeds, steps=2500, labels=512, asked=offline["EXPERT"]):
    """The reader of chapter 44 with one step of memory. It is asked for the average of the expert if nothing else is said."""
    models = []
    for seed in seeds:
        torch.manual_seed(seed)
        models.append(sequences["Reader"](3, len(TORQUES), LENGTH, scale=300))
    runs = [sequences["pendulum_runs"](log) for log in logs]
    nets, rng = Together(models), torch.Generator(device).manual_seed(seeds[0])
    wish, state, action = (table(runs, k) for k in ("wish", "state", "action"))
    which = torch.arange(len(logs), device=device)[:, None, None]
    for _ in range(steps):
        rows, time = (torch.randint(n, (len(logs), labels, 1), device=device, generator=rng) for n in (wish.shape[1], LENGTH))
        out = nets(wish[which, rows, time], state[which, rows, time], action[which, rows, time], time)
        nets.step(cross_entropy(out.flatten(0, 2), action[which, rows, time].flatten(), reduction="sum") / labels)

    def policy_of(net):
        def policy(angle, speed, received, time):
            with torch.no_grad():
                left = torch.tensor(asked - received, dtype=torch.float32)[:, None]
                return net(left, torch.tensor(see(angle, speed))[:, None], torch.zeros(len(left), 1, dtype=torch.long), torch.tensor(time)[:, None])[:, 0].argmax(dim=1).numpy()
        return policy
    return [policy_of(net) for net in nets.single()]


def trainer(chapter):
    """runs.py of chapter 42 or 43. It imports the scratch.py beside it, which must not be mixed up with ours."""
    folder, ours = s.Path(__file__).parent.parent / chapter, sys.modules.pop("scratch")
    sys.path.insert(0, str(folder))
    try:
        return s.runpy.run_path(str(folder / "runs.py"))
    finally:
        sys.path.remove(str(folder))
        sys.modules["scratch"] = ours


def pick(net, weights, i):
    """The network of training i out of the arrays in which chapters 42 and 43 keep all of them."""
    for p, w in zip(net.parameters(), weights):
        p.data = w[i].detach().cpu()
    return net


def nearest(driver):
    """A policy that names torques becomes one that names the numbers of the five torques."""
    return lambda angle, speed, received, time: np.abs(driver(angle, speed)[:, None] - TORQUES).argmin(axis=1)


def careful(keep, alpha):
    """BCQ or CQL of chapter 42."""
    def method(logs, seeds, steps=6000):
        runs = trainer("42-caution")
        q, driver = runs["train"]([(i, seed, keep, alpha, 0.001) for i, seed in enumerate(seeds)], steps, dict(enumerate(logs)))[steps]
        new = runs["s"].network
        return [nearest(runs["s"].careful_driver(pick(new(), q, i), pick(new(), driver, i), keep)) for i in range(len(logs))]
    return method


def actor(way, strength, tau=0.7):
    """TD3+BC, AWAC or IQL of chapter 43. The actor gives a number, and the nearest of the five torques is taken."""
    def method(logs, seeds, steps=6000):
        runs = trainer("43-offline-actors")
        weights = runs["train"]([(i, seed, way, strength, tau, 0.001) for i, seed in enumerate(seeds)], steps, dict(enumerate(logs)))[steps][0]
        return [nearest(runs["s"].driver(pick(runs["s"].network(3), weights, i))) for i in range(len(logs))]
    return method


ROWS = {
    "copy": lambda logs, seeds, **some: [net_policy(net) for net in learn(logs, seeds, "copy", **some)],
    "reader": read,
    "next": lambda logs, seeds, **some: [net_policy(net) for net in learn(logs, seeds, "next", **some)],
    "max": lambda logs, seeds, **some: [net_policy(net) for net in learn(logs, seeds, "max", **some)],
    "bcq": careful(0.1, 0), "cql": careful(0, 0.3),       # the settings that chapters 42 and 43 chose
    "td3+bc": actor("td3+bc", 2.5), "awac": actor("awac", 3), "iql": actor("iql", 10, 0.5),
}
CAREFUL = ("bcq", "cql", "td3+bc", "awac", "iql")


def drive(policy, runs=100, seed=9):
    """Total and discounted reward of every run, from the starts of chapter 41."""
    rng = np.random.default_rng(seed)
    angle, speed = rng.uniform(-np.pi, np.pi, runs), rng.uniform(-1, 1, runs)
    total, far = np.zeros(runs), np.zeros(runs)
    for t in range(LENGTH):
        angle, speed, reward = offline["swing"](angle, speed, TORQUES[policy(angle, speed, total, np.full(runs, t))])
        total, far = total + reward, far + FAR ** t * reward
    return total, far


def judge(logs, seeds, policies, steps=6000, refresh=50, runs=100, start=9):
    """Fitted Q evaluation. The policy names its action for every next state of the log, and "next" learns the values."""
    asked = []
    for log, policy in zip(logs, policies):
        reward = log["reward"].reshape(-1, LENGTH)
        after = np.tile(np.arange(1, LENGTH + 1), len(reward)).clip(max=LENGTH - 1)
        asked.append({**log, "next_action": policy(log["new_angle"], log["new_speed"], reward.cumsum(axis=1).ravel(), after)})
    rng = np.random.default_rng(start)
    angle, speed = rng.uniform(-np.pi, np.pi, runs), rng.uniform(-1, 1, runs)
    values = []
    for net, policy in zip(learn(asked, seeds, "next", steps, refresh), policies):
        with torch.no_grad():
            q = 10 * net(torch.tensor(see(angle, speed))).numpy()
        values.append(float(q[np.arange(runs), policy(angle, speed, np.zeros(runs), np.zeros(runs, int))].mean()))
    return values


if __name__ == "__main__":                                 # python milestone.py reader
    method = ROWS[sys.argv[1]]
    names = ("random", "medium", "expert", "mixed")
    logs = [offline["make_data"](name, 20_000, 1001) for name in names]
    policies = method(logs, list(range(len(logs))))
    for name, policy, fitted in zip(names, policies, judge(logs, [100 + i for i in range(len(logs))], policies)):
        total, far = drive(policy)
        print(f"{name} log: score {offline['score'](total):.0f}, value {far.mean():.0f}, fitted from the log {fitted:.0f}")
