"""Chapter 16: values that are too high, Double DQN and dueling networks.   python scratch.py"""
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

here = Path(__file__).parent
dqn = SimpleNamespace(**runpy.run_path(str(here / "../15-dqn/scratch.py")))


# ---------------------------------------------------------------- a ring of rooms in which nothing can be earned
def sweep(q, error, gamma, second_opinion, rng):
    """q has shape (2, rooms, actions). Every action leads to the next room and pays 0. Each new entry is off by at most `error`."""
    following = np.roll(q, -1, axis=1)
    rooms = np.arange(q.shape[1])
    new = np.empty_like(q)
    for table in (0, 1):
        best = following[table].argmax(1)
        judge = 1 - table if second_opinion else table
        new[table] = gamma * following[judge, rooms, best][:, None]
    return new + rng.uniform(-error, error, q.shape)


def promised(q, second_opinion):
    """What the table says the rooms are worth, on average."""
    rooms = np.arange(q.shape[1])
    return float(q[1 if second_opinion else 0, rooms, q[0].argmax(1)].mean())


# ---------------------------------------------------------------- errors without luck
def ten_curves(x, degree=6):
    """Thirteen rooms, ten actions that are all worth sin(room - 6). Each action was tried in eleven of the rooms, with exact results,
    and a polynomial is laid through them. Returns the ten polynomials at the places x."""
    rooms, curves = np.arange(13.0), []
    for action in range(10):
        tried = np.delete(rooms, [action + 1, action + 2])
        fit = np.polynomial.Polynomial.fit(tried, np.sin(tried - 6), degree, domain=[0, 12])
        curves.append(fit(x))
    return np.array(curves)


# ---------------------------------------------------------------- Double DQN
def double_targets(net, target_net, reward, next_state, terminated, gamma):
    with torch.no_grad():
        best = net(next_state).argmax(1)
        value = target_net(next_state)[torch.arange(len(best)), best]
    return reward + gamma * (1 - terminated) * value


def double_loss(net, target_net, batch, gamma):
    state, action, reward, next_state, terminated = batch
    q = net(state)[torch.arange(len(action)), action]
    error = double_targets(net, target_net, reward, next_state, terminated, gamma) - q
    return (error ** 2).mean()


# ---------------------------------------------------------------- a corridor with useless actions
class Corridor:
    """Rooms in a row. Action 0 goes left, 1 goes right, all others wait. Leaving at the right end pays 1.
    Every reward is seen with noise of average 0."""

    def __init__(self, waits, noise=1.0, rooms=8, limit=50):
        self.rooms, self.noise, self.limit = rooms, noise, limit
        self.observation_space = SimpleNamespace(shape=(rooms,))
        self.action_space = SimpleNamespace(n=2 + waits)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.room, self.moves = int(self.rng.integers(self.rooms)), 0
        return self.see(), {}

    def see(self):
        return np.eye(self.rooms, dtype=np.float32)[self.room]

    def step(self, action):
        self.moves += 1
        self.room = max(0, self.room + {0: -1, 1: 1}.get(action, 0))
        out = self.room == self.rooms
        reward = float(out) + self.noise * self.rng.normal()
        if out:
            self.room = 0                                   # never looked at, the run is over
        return self.see(), reward, out, self.moves >= self.limit, {}


def worth(policy, gamma):
    """Exact values of a policy in the corridor. policy[i] is the action in room i."""
    rooms = len(policy)
    P, r = np.zeros((rooms, rooms)), np.zeros(rooms)
    for i, action in enumerate(policy):
        to = max(0, i + {0: -1, 1: 1}.get(int(action), 0))
        if to == rooms:
            r[i] = 1
        else:
            P[i, to] = 1
    return np.linalg.solve(np.eye(rooms) - gamma * P, r)


def settle(rewards, rule, gamma=0.9, sweeps=1200, alpha=0.5, copy=5):
    """Learn a table from a fixed memory until nothing changes. rewards[k, room, action] is the average reward in half k of the memory.
    rule: "dqn", "double" (both use the whole memory and an old copy) or "two" (two tables, each with its own half)."""
    rooms, actions = rewards.shape[1:]
    to = np.array([[max(0, i + {0: -1, 1: 1}.get(a, 0)) for a in range(actions)] for i in range(rooms)])
    out, row, late = to == rooms, np.arange(rooms), []
    q = np.zeros(rewards.shape)
    old = q.copy()
    for t in range(sweeps):
        if rule == "two":
            value = [q[1 - k][row, q[k].argmax(1)] for k in (0, 1)]
            seen = rewards
        else:
            best = (q if rule == "double" else old)[0].argmax(1)
            value = [old[0][row, best]] * 2
            seen = [rewards.mean(0)] * 2
        for k in (0, 1):
            target = seen[k] + gamma * np.where(out, 0, value[k][np.where(out, 0, to)])
            q[k] += alpha * (target - q[k])
        if t % copy == copy - 1:
            old = q.copy()
        if t >= sweeps - 200:                               # two tables never come to rest completely
            late.append(q[1][row, q[0].argmax(1)])
    return np.mean(late, 0), q[0]


# ---------------------------------------------------------------- what a network promises and what it earns
def promise_and_return(net, gamma, count=20, seed=7, limit=500):
    """Greedy runs of `count` poles. For every state met in the first `limit` moves: the highest Q, and the discounted number of moves that followed."""
    poles, up = dqn.Poles(count, seed), np.ones(count, bool)
    promise, alive = [], []
    for _ in range(limit + int(np.log(0.01) / np.log(gamma))):       # what comes later weighs less than 1 %
        with torch.no_grad():
            q = net(torch.from_numpy(poles.state.astype(np.float32))).numpy()
        promise.append(q.max(1))
        alive.append(up)
        up = up & ~poles.step(q.argmax(1))
    kept, following = [], np.zeros(count)
    for was_up in reversed(alive):
        following = was_up * (1 + gamma * following)
        kept.append(following)
    alive, promise, kept = np.array(alive)[:limit], np.array(promise)[:limit], np.array(kept[::-1])[:limit]
    return promise[alive].mean(), kept[alive].mean(), alive.sum(0).mean()


# ---------------------------------------------------------------- dueling
class Dueling(nn.Module):
    """One stream says how good the state is, the other how the actions differ."""

    def __init__(self, inputs, actions, hidden=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))
        self.advantage = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, actions))

    def forward(self, state):
        h = self.body(state)
        a = self.advantage(h)
        return self.value(h) + a - a.mean(dim=1, keepdim=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    for second_opinion in (False, True):
        q = np.zeros((2, 12, 4))
        for _ in range(500):
            q = sweep(q, 0.1, 0.99, second_opinion, rng)
        print("second opinion" if second_opinion else "one table", f"promises {promised(q, second_opinion):.2f} where nothing can be earned")

    x = np.linspace(0, 12, 601)
    curves = ten_curves(x)
    judge = curves[(curves.argmax(0) + 5) % 10, np.arange(601)]
    print(f"ten curves: the highest is {(curves.max(0) - np.sin(x - 6)).mean():.2f} too high on average, a second one {(judge - np.sin(x - 6)).mean():.2f}")

    best = worth(np.ones(8, int), 0.9)
    seen = rng.normal(0, 0.5 / 20 ** 0.5, (2, 8, 10))       # 40 visits per action, half of them in each part
    seen[:, 7, 1] += 1
    for rule in ("dqn", "double", "two"):
        print(f"memory, {rule}: too high by {(settle(seen, rule)[0] - best).mean():.3f}")

    env = Corridor(waits=8, noise=0.7)
    net, _ = dqn.train(env, 2500, seed=0, gamma=0.9, loss=double_loss)
    with torch.no_grad():
        q = net(torch.eye(8)).numpy()
    print("Double DQN after 2500 steps:", q.max(1).round(2), "best possible:", best.round(2))
    print("dueling:", Dueling(4, 2)(torch.zeros(3, 4)).shape)
