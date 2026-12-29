"""Chapter 18: the distribution of the return, with bins (C51), with quantiles (QR-DQN) and with an implicit network (IQN).   python scratch.py"""
import runpy
from math import pi
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

here = Path(__file__).parent
flat = SimpleNamespace(**runpy.run_path(str(here / "../05-decisions/scratch.py")))
dqn = SimpleNamespace(**runpy.run_path(str(here / "../15-dqn/scratch.py")))
ROOMS, ACTIONS = flat.ROOMS, list(flat.MOVES)

# The flat of chapter 05 with a socket that pays 5. From C there are two ways to finish.
WORLD = flat.Flat(ends={"s": 5, "x": -10, "c": 10})
SOCKET = {**flat.WEST, "C": "right"}
CHARGER = {**flat.WEST, "C": "down"}


# ---------------------------------------------------------------- the exact distribution
def sweep(world, route, z, gamma=1):
    """z[room] is a dictionary {total: probability}. Look one more move ahead in every room."""
    new = {end: {0: 1.0} for end in world.ends}
    for room in ROOMS:
        new[room] = {}
        for (to, reward), p in world.table(room, route[room]).items():
            for total, q in z[to].items():
                t = round(reward + gamma * total, 9)       # so that equal totals share one entry
                new[room][t] = new[room].get(t, 0) + p * q
    return new


def returns(world, route, gamma=1, sweeps=200):
    z = {place: {0: 1.0} for place in [*ROOMS, *world.ends]}
    for _ in range(sweeps):
        z = sweep(world, route, z, gamma)
    return z


def as_arrays(z):
    """Totals in rising order and their probabilities."""
    totals = np.array(sorted(z), float)
    return totals, np.array([z[t] for t in sorted(z)])


# ---------------------------------------------------------------- what can be asked of a distribution
def distance(x, p, y, q):
    """The area between the two curves 'share of runs with at most this total'."""
    places = np.unique(np.concatenate([x, y]))
    f = np.array([p[x <= t].sum() for t in places])
    g = np.array([q[y <= t].sum() for t in places])
    return float((np.abs(f - g)[:-1] * np.diff(places)).sum())


def worst_share(x, p, share):
    """Average of the worst `share` of the runs (CVaR). x has to be sorted."""
    before = np.cumsum(p) - p
    taken = np.clip(share - before, 0, p)
    return float((taken * x).sum() / share)


# ---------------------------------------------------------------- fixed places, learned probabilities
def project(places, p, atoms):
    """Give the probability at every place to its two neighbours among the atoms, more to the nearer one."""
    width = atoms[1] - atoms[0]
    places = places.clamp(atoms[0], atoms[-1])
    gap = (places[:, None, :] - atoms[None, :, None]).abs() / width
    return ((1 - gap).clamp(min=0) * p[:, None, :]).sum(2)


class Bins(nn.Module):
    """For every action a probability for each of `count` fixed totals."""

    def __init__(self, inputs, actions, low, high, count=51):
        super().__init__()
        self.body = dqn.make_q(inputs, actions * count)
        self.register_buffer("atoms", torch.linspace(low, high, count))

    def log_p(self, state):
        scores = self.body(state).view(len(state), -1, len(self.atoms))
        return scores.log_softmax(2)

    def forward(self, state):
        """The averages, so that everything written for a DQN still works."""
        return (self.log_p(state).exp() * self.atoms).sum(2)


def bins_loss(net, target_net, batch, gamma):
    state, action, reward, next_state, terminated = batch
    row = torch.arange(len(action))
    with torch.no_grad():
        best = target_net(next_state).argmax(1)
        p = target_net.log_p(next_state)[row, best].exp()
        rest = (gamma * (1 - terminated))[:, None] * net.atoms
        wanted = project(reward[:, None] + rest, p, net.atoms)
    return -(wanted * net.log_p(state)[row, action]).sum(1).mean()


# ---------------------------------------------------------------- fixed probabilities, learned places
class Quantiles(nn.Module):
    """For every action `count` totals. Each of them stands for the same share of the runs."""

    def __init__(self, inputs, actions, count=32):
        super().__init__()
        self.body = dqn.make_q(inputs, actions * count)
        self.register_buffer("levels", (torch.arange(count) + 0.5) / count)

    def places(self, state):
        return self.body(state).view(len(state), -1, len(self.levels))

    def forward(self, state):
        return self.places(state).mean(2)


def pull(have, wanted, levels, kappa=0.0):
    """have: (batch, N) learned places, wanted: (batch, M) targets, levels: (N) or (batch, N)."""
    error = wanted[:, None, :] - have[:, :, None]
    weight = (levels[..., None] - (error < 0).float()).abs()
    size = error.abs()
    if kappa:                                              # round off the corner at 0
        size = torch.where(size < kappa, size ** 2 / (2 * kappa), size - kappa / 2)
    return (weight * size).mean(2).sum(1).mean()


def quantile_loss(net, target_net, batch, gamma, kappa=0.0):
    state, action, reward, next_state, terminated = batch
    row = torch.arange(len(action))
    with torch.no_grad():
        best = target_net(next_state).argmax(1)
        rest = target_net.places(next_state)[row, best]
        wanted = reward[:, None] + (gamma * (1 - terminated))[:, None] * rest
    return pull(net.places(state)[row, action], wanted, net.levels, kappa)


# ---------------------------------------------------------------- the level as an input
class Implicit(nn.Module):
    """Asked for a state and a level between 0 and 1, answers with the total at this level, for every action."""

    def __init__(self, inputs, actions, hidden=64, waves=64):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU())
        self.level = nn.Sequential(nn.Linear(waves, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, actions))
        self.register_buffer("waves", torch.arange(waves) * pi)

    def places(self, state, levels):
        """levels: (batch, N). Answers with (batch, N, actions)."""
        level = self.level(torch.cos(levels[..., None] * self.waves))
        return self.head(self.state(state)[:, None] * level)

    def forward(self, state, count=32):
        levels = (torch.arange(count) + 0.5) / count
        return self.places(state, levels.expand(len(state), -1)).mean(1)


def implicit_loss(net, target_net, batch, gamma, count=16):
    state, action, reward, next_state, terminated = batch
    row = torch.arange(len(action))
    levels, others = torch.rand(2, len(action), count)
    with torch.no_grad():
        best = target_net(next_state).argmax(1)
        rest = target_net.places(next_state, others)[row, :, best]
        wanted = reward[:, None] + (gamma * (1 - terminated))[:, None] * rest
    return pull(net.places(state, levels)[row, :, action], wanted, levels)


# ---------------------------------------------------------------- learning from a recording
def record(world, count, rng):
    """Steps from the flat with random rooms and random actions, as a memory of chapter 15."""
    memory, eye = dqn.Replay(count, len(ROOMS)), np.eye(len(ROOMS), dtype=np.float32)
    rooms, actions = rng.integers(len(ROOMS), size=count), rng.integers(len(ACTIONS), size=count)
    for i, room in enumerate(ROOMS):
        for a, action in enumerate(ACTIONS):
            rows = np.flatnonzero((rooms == i) & (actions == a))
            table = world.table(room, action)
            happened = rng.choice(len(table), size=len(rows), p=list(table.values()))
            for k, (to, reward) in enumerate(table):
                hit = rows[happened == k]
                memory.state[hit], memory.action[hit], memory.reward[hit] = eye[i], a, reward
                memory.terminated[hit] = to in world.ends
                memory.next_state[hit] = 0 if to in world.ends else eye[ROOMS.index(to)]
    memory.count = count
    return memory


def fit(net, loss, memory, updates, seed, gamma=0.9, lr=1e-3, period=100, look=None):
    """The learning half of a DQN: no moves, only draws from the memory. The step size falls to 1 % on the way."""
    rng, target_net = np.random.default_rng(seed), dqn.make_like(net)
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    slower = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda t: max(0.01, 1 - t / updates))
    for t in range(updates):
        if t % period == 0:
            target_net.load_state_dict(net.state_dict())
            if look:
                look(t, net)
        value = loss(net, target_net, memory.sample(128, rng), gamma)
        optimiser.zero_grad()
        value.backward()
        optimiser.step()
        slower.step()
    return net


def learned(net):
    """What a network says about every room and action: places and probabilities, both of shape (8, 4, N)."""
    with torch.no_grad():
        rooms = torch.eye(len(ROOMS))
        if isinstance(net, Bins):
            p = net.log_p(rooms).exp()
            x = net.atoms.expand_as(p)
        else:
            if isinstance(net, Quantiles):
                x = net.places(rooms)
            else:
                levels = (torch.arange(32) + 0.5) / 32
                x = net.places(rooms, levels.expand(8, -1)).transpose(1, 2)
            x = x.sort(2).values                            # a network may give them in a wrong order
            p = torch.full_like(x, 1 / x.shape[2])
    return x.double().numpy(), p.double().numpy()


if __name__ == "__main__":
    torch.set_num_threads(1), torch.manual_seed(0)
    for name, route in (("socket", SOCKET), ("charger", CHARGER)):
        x, p = as_arrays(returns(WORLD, route)["C"])
        print(f"from C, {name}: average {(x * p).sum():.3f}, scatter {((x ** 2 * p).sum() - (x * p).sum() ** 2) ** 0.5:.2f}, "
              f"below 0 in {p[x < 0].sum():.1%}, worst tenth {worst_share(x, p, 0.1):.2f}, commonest totals {[(int(x[i]), round(p[i], 3)) for i in np.argsort(-p)[:4]]}")
    atoms = torch.tensor([0.0, 1, 2])
    p = torch.tensor([[0.2, 0.5, 0.3]])
    print("projected:", project(0.5 + 0.9 * atoms[None], p, atoms))
    print("on the grid:", project(torch.zeros(1, 3), p, atoms))
    memory = record(flat.Flat(), 10_000, np.random.default_rng(0))
    x, p = as_arrays(returns(flat.Flat(), CHARGER, 0.9)["H"])
    print(f"H, gamma 0.9: exact average {(x * p).sum():.2f}")
    for net, loss, lr in ((Bins(8, 4, -10, 10), bins_loss, 3e-3), (Quantiles(8, 4), quantile_loss, 1e-2), (Implicit(8, 4), implicit_loss, 1e-2)):
        fit(net, loss, memory, 200, 0, lr=lr, period=25)     # runs.py takes twenty times as many updates
        y, q = learned(net)
        best = (y * q).sum(2)[7].argmax()
        print(f"{type(net).__name__}: best action in H {ACTIONS[best]}, average {(y * q).sum(2)[7, best]:.2f}, distance to the exact distribution {distance(y[7, best], q[7, best], x, p):.2f}")
