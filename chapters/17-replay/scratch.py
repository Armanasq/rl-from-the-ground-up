"""Chapter 17: which steps to learn from, and how to look for new ones.   python scratch.py"""
import runpy
from pathlib import Path

import numpy as np
import torch
from torch import nn

dqn = runpy.run_path(str(Path(__file__).parent / "../15-dqn/scratch.py"))


# ---------------------------------------------------------------- a corridor with a treasure
def all_runs(rooms):
    """The steps of all 2^rooms ways to press the buttons, as (room, right button?). The first wrong button ends a run."""
    steps = []
    for code in range(2 ** rooms):
        for room in range(rooms):
            right = code >> room & 1
            steps.append((room, right))
            if not right:
                break
    return np.array(steps)


def spread(rooms, choose, rng, alpha=1.0, gamma=0.9, tolerance=1e-9):
    """Replays single steps until the table is right. Returns the number of replayed steps."""
    steps, q = all_runs(rooms), np.zeros((rooms + 1, 2))
    urgency = np.ones(len(steps))                          # a step that was never replayed counts as urgent
    goal = gamma ** np.arange(rooms - 1, -1, -1)
    for n in range(1, 10 ** 7):
        room, right = steps[i := choose(q, steps, urgency, rng, gamma)]
        error = surprise(q, room, right, gamma)
        q[room, right] += alpha * error
        urgency[i] = abs(error)
        if np.abs(q[:rooms, 1] - goal).max() < tolerance:
            return n


def surprise(q, room, right, gamma):
    """The TD error. The right button of the last room pays 1 and ends the run, a wrong one ends it with nothing."""
    last = room == len(q) - 2
    return right * (last + (1 - last) * gamma * q[room + right].max(-1)) - q[room, right]


def by_chance(q, steps, urgency, rng, gamma):
    return rng.integers(len(steps))


def by_urgency(q, steps, urgency, rng, gamma, kappa=0.6, floor=1e-3):
    p = (urgency + floor) ** kappa
    return np.searchsorted(p.cumsum(), rng.random() * p.sum())


def by_oracle(q, steps, urgency, rng, gamma):
    """The largest error at this moment. It has to be computed for every stored step."""
    return np.argmax(np.abs(surprise(q, steps[:, 0], steps[:, 1], gamma)))


# ---------------------------------------------------------------- drawing from many steps
class SumTree:
    """Node 1 is the root, node i has the children 2i and 2i + 1, and the leaves come last. `size` is a power of two."""

    def __init__(self, size):
        self.size, self.node = size, np.zeros(2 * size)

    def set(self, leaf, value):
        i = leaf + self.size
        self.node[i] = value
        while i > 1:
            i //= 2
            self.node[i] = self.node[2 * i] + self.node[2 * i + 1]

    def find(self, draw):
        i = 1
        while i < self.size:
            left, right = 2 * i, 2 * i + 1
            if draw < self.node[left] or self.node[right] == 0:
                i = left
            else:
                draw, i = draw - self.node[left], right
        return i - self.size


class Prioritised(dqn["Replay"]):
    def __init__(self, size, inputs, kappa=0.6, beta=0.4, floor=1e-3):
        super().__init__(size, inputs)
        self.kappa, self.beta, self.floor = kappa, beta, floor
        self.tree, self.highest = SumTree(2 ** int(np.ceil(np.log2(size)))), 1.0

    def add(self, *step):
        self.tree.set(self.count % self.size, self.highest)          # its error is not known yet
        super().add(*step)

    def sample(self, batch, rng):
        total = self.tree.node[1]
        points = (np.arange(batch) + rng.random(batch)) * total / batch
        self.drawn = np.array([self.tree.find(x) for x in points])
        chance = self.tree.node[self.tree.size + self.drawn] / total
        weight = (len(self) * chance) ** -self.beta
        self.weight = torch.from_numpy(weight / weight.max()).float()
        return self.rows(self.drawn)

    def update(self, error):
        for i, e in zip(self.drawn, error):
            value = (abs(e) + self.floor) ** self.kappa
            self.tree.set(i, value)
            self.highest = max(self.highest, value)


def learn(net, target_net, optimiser, buffer, batch, rng, gamma):
    """One update. With a plain memory it is the update of chapter 15."""
    state, action, reward, next_state, terminated = buffer.sample(batch, rng)
    q = net(state)[torch.arange(batch), action]
    error = dqn["targets"](target_net, reward, next_state, terminated, gamma) - q
    weight = getattr(buffer, "weight", 1.0)
    loss = (weight * error ** 2).mean()
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    if hasattr(buffer, "update"):
        buffer.update(error.detach().numpy())


def practise(buffer, rooms, seed, updates=20_000, batch=32, period=50, lr=1e-3, gamma=0.9, tolerance=0.1):
    """Learns the corridor from a full memory. Returns the number of updates until all values are right within the tolerance."""
    torch.manual_seed(seed)
    rng, one_hot = np.random.default_rng(seed), np.eye(rooms + 1, rooms, dtype=np.float32)
    for room, right in all_runs(rooms):
        last = room == rooms - 1
        buffer.add(one_hot[room], right, float(right and last), one_hot[room + 1], float(last or not right))
    net = dqn["make_q"](rooms, 2)
    target_net, optimiser = dqn["make_like"](net), torch.optim.Adam(net.parameters(), lr=lr)
    goal = torch.tensor(gamma ** np.arange(rooms - 1, -1, -1))
    for n in range(updates):
        if n % period == 0:
            target_net.load_state_dict(net.state_dict())
            with torch.no_grad():
                q = net(torch.eye(rooms))
            if (q[:, 1] - goal).abs().max() < tolerance and q[:, 0].abs().max() < tolerance:
                return n
        learn(net, target_net, optimiser, buffer, batch, rng, gamma)
    return updates


# ---------------------------------------------------------------- noise in the weights
class Noisy(nn.Module):
    """A linear layer whose weights are mean + spread * noise. The noise stays the same until new_noise() is called."""

    def __init__(self, inputs, outputs, start=0.5):
        super().__init__()
        reach = inputs ** -0.5
        self.mean = nn.Parameter(torch.empty(outputs, inputs + 1).uniform_(-reach, reach))        # the last column is the bias
        self.spread = nn.Parameter(torch.full((outputs, inputs + 1), start * reach))
        self.new_noise()

    def new_noise(self):
        squash = lambda x: x.sign() * x.abs().sqrt()
        outputs, inputs = self.mean.shape[0], self.mean.shape[1] - 1
        out, into = squash(torch.randn(outputs)), squash(torch.randn(inputs))
        self.noise = torch.outer(out, torch.cat([into, torch.ones(1)]))

    def forward(self, x):
        weight = self.mean + self.spread * self.noise
        return x @ weight[:, :-1].T + weight[:, -1]


def explore(rooms, blind, hold, seed, limit=2000, cost=0.01, gamma=0.99, batch=32, period=100):
    """DQN with noisy layers and greedy moves. `blind`: the right button differs from room to room. `hold`: one noise for a whole run.
    Returns the number of runs until the treasure is found."""
    torch.manual_seed(seed)
    rng, one_hot = np.random.default_rng(seed), np.eye(rooms + 1, rooms, dtype=np.float32)
    opens = rng.integers(2, size=rooms) if blind else np.ones(rooms, int)
    net = nn.Sequential(Noisy(rooms, 64), nn.ReLU(), Noisy(64, 2))
    target_net, optimiser = dqn["make_like"](net), torch.optim.Adam(net.parameters(), lr=1e-3)
    buffer = dqn["Replay"](10_000, rooms)
    for run in range(1, limit):
        renew(net)
        held = net[0].noise, net[2].noise
        for room in range(rooms):
            if hold:
                net[0].noise, net[2].noise = held
            else:
                renew(net)
            action = dqn["greedy"](net, one_hot[room])
            right = action == opens[room]
            treasure = right and room == rooms - 1
            buffer.add(one_hot[room], action, treasure - cost * right, one_hot[room + 1], treasure or not right)
            if treasure:
                return run
            if buffer.count >= batch:
                renew(net)
                renew(target_net)
                learn(net, target_net, optimiser, buffer, batch, rng, gamma)
            if buffer.count % period == 0:
                target_net.load_state_dict(net.state_dict())
            if not right:
                break
    return limit


def renew(net):
    for layer in net:
        if isinstance(layer, Noisy):
            layer.new_noise()


# ---------------------------------------------------------------- one opinion for a whole run
def with_tables(rooms, tables, hold, rng, cost=0.01, limit=100_000):
    """Every table starts from its own random numbers and learns from all steps. One table decides, for a whole run or for one step.
    Returns the number of runs until the treasure is found."""
    q = np.concatenate([rng.normal(size=(tables, rooms, 2)), np.zeros((tables, 1, 2))], 1)
    tried = np.zeros((rooms, 2), bool)
    for run in range(1, limit):
        chosen, room = rng.integers(tables), 0
        while True:
            if not hold:
                chosen = rng.integers(tables)
            right = q[chosen, room].argmax()
            tried[room, right] = True
            if not right:
                break
            if room == rooms - 1:
                return run
            room += 1
        for r in range(rooms - 1, -1, -1):                       # learn from all steps that were ever made, the last room first
            for b in np.flatnonzero(tried[r]):
                q[:, r, b] = b * (q[:, r + 1].max(1) - cost)
    return limit


if __name__ == "__main__":
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    print("a memory of all runs through 4 rooms:", len(all_runs(4)), "steps")
    for name, choose in (("chance", by_chance), ("urgency", by_urgency), ("oracle", by_oracle)):
        counts = [[spread(6, choose, rng, alpha, tolerance=t) for _ in range(10)] for alpha, t in ((1.0, 1e-9), (0.25, 0.05))]
        print(f"6 rooms, by {name}: {np.mean(counts[0]):.0f} replayed steps with step size 1, {np.mean(counts[1]):.0f} with 0.25")

    tree = SumTree(4)
    for leaf, value in enumerate((3, 1, 4, 2)):
        tree.set(leaf, value)
    print("tree:", tree.node[1:], "draw 7 reaches leaf", tree.find(7) + 1)
    print("a network, 8 rooms:", practise(dqn["Replay"](510, 8), 8, 0), "updates by chance,", practise(Prioritised(510, 8), 8, 0), "by urgency")

    print("noisy network, 16 rooms, same button:", explore(16, blind=False, hold=True, seed=0), "runs until the treasure")
    for hold in (True, False):
        print("30 tables, 10 rooms,", "one per run:" if hold else "one per step:", with_tables(10, 30, hold, rng), "runs")
