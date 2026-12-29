"""Chapter 15: Q-learning with a network (DQN).   python scratch.py

Chapters 16 to 19 load this file and replace single functions of it.
"""
import runpy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

here = Path(__file__).parent


# ---------------------------------------------------------------- the network
def make_q(inputs, actions, hidden=64):
    """One input per number of the state, one output per action."""
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, actions))


# ---------------------------------------------------------------- the memory
class Replay:
    """The last `size` steps. When it is full, the oldest one is overwritten."""

    def __init__(self, size, inputs):
        self.size, self.count = size, 0
        self.state = np.zeros((size, inputs), np.float32)
        self.action = np.zeros(size, np.int64)
        self.reward = np.zeros(size, np.float32)
        self.next_state = np.zeros((size, inputs), np.float32)
        self.terminated = np.zeros(size, np.float32)

    def add(self, state, action, reward, next_state, terminated):
        i = self.count % self.size
        self.state[i], self.action[i], self.reward[i] = state, action, reward
        self.next_state[i], self.terminated[i] = next_state, terminated
        self.count += 1

    def __len__(self):
        return min(self.count, self.size)

    def sample(self, batch, rng):
        return self.rows(rng.integers(len(self), size=batch))

    def latest(self, batch):
        return self.rows(np.arange(self.count - batch, self.count) % self.size)

    def rows(self, i):
        return [torch.from_numpy(x[i]) for x in (self.state, self.action, self.reward, self.next_state, self.terminated)]


# ---------------------------------------------------------------- the update
def targets(target_net, reward, next_state, terminated, gamma):
    with torch.no_grad():
        best = target_net(next_state).max(1).values
    return reward + gamma * (1 - terminated) * best


def dqn_loss(net, target_net, batch, gamma):
    state, action, reward, next_state, terminated = batch
    q = net(state)[torch.arange(len(action)), action]
    error = targets(target_net, reward, next_state, terminated, gamma) - q
    return (error ** 2).mean()


def clipped_loss(net, target_net, batch, gamma):
    """The error counts at most 1 for the slope, however large it is."""
    state, action, reward, next_state, terminated = batch
    q = net(state)[torch.arange(len(action)), action]
    return nn.functional.smooth_l1_loss(q, targets(target_net, reward, next_state, terminated, gamma))


# ---------------------------------------------------------------- acting
def greedy(net, state):
    with torch.no_grad():
        return int(net(torch.from_numpy(np.asarray(state, np.float32))[None]).argmax())


def exploration(step, start=1.0, end=0.05, over=20_000):
    return max(end, start + (end - start) * step / over)


class Poles:
    """Many poles on carts at once, with the physics of Gymnasium's CartPole-v1. Used to test a policy quickly."""

    def __init__(self, count, seed):
        self.state = np.random.default_rng(seed).uniform(-0.05, 0.05, (count, 4))

    def step(self, action):
        x, v, angle, spin = self.state.T
        force = np.where(action == 1, 10.0, -10.0)
        cos, sin = np.cos(angle), np.sin(angle)
        push = (force + 0.05 * spin ** 2 * sin) / 1.1
        turn = (9.8 * sin - cos * push) / (0.5 * (4 / 3 - 0.1 * cos ** 2 / 1.1))
        slide = push - 0.05 * turn * cos / 1.1
        self.state = np.stack([x + 0.02 * v, v + 0.02 * slide, angle + 0.02 * spin, spin + 0.02 * turn], 1)
        return (np.abs(self.state[:, 0]) > 2.4) | (np.abs(self.state[:, 2]) > np.radians(12))


def test_poles(net, count=50, seed=1, limit=500):
    """How many moves the greedy policy keeps each of `count` poles up."""
    poles, moves, up = Poles(count, seed), np.zeros(count), np.ones(count, bool)
    for _ in range(limit):
        with torch.no_grad():
            action = net(torch.from_numpy(poles.state.astype(np.float32))).argmax(1).numpy()
        moves += up
        up &= ~poles.step(action)
        if not up.any():
            break
    return moves


# ---------------------------------------------------------------- the whole algorithm
def train(env, steps, seed, gamma=0.99, lr=5e-4, batch=128, memory=10_000, warmup=1000, every=4, period=500, replay=True, loss=dqn_loss, test=None, test_every=5000, net=None):
    """Returns the network and, for every test, (step, result of test(net), mean Q of the states met lately)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    inputs, actions = env.observation_space.shape[0], int(env.action_space.n)
    net = net or make_q(inputs, actions)
    target_net = make_like(net)
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    buffer, history = Replay(memory, inputs), []
    state, _ = env.reset(seed=seed)
    for step in range(1, steps + 1):
        if rng.random() < exploration(step):
            action = int(rng.integers(actions))
        else:
            action = greedy(net, state)
        new, reward, terminated, truncated, _ = env.step(action)
        buffer.add(state, action, reward, new, terminated)
        state = env.reset()[0] if terminated or truncated else new

        if step > warmup and step % every == 0:
            rows = (buffer.sample(batch, rng) if replay
                    else buffer.latest(batch))
            value = loss(net, target_net, rows, gamma)
            optimiser.zero_grad()
            value.backward()
            optimiser.step()
        if step % period == 0:
            target_net.load_state_dict(net.state_dict())
        if test is not None and step % test_every == 0:
            with torch.no_grad():
                believed = net(buffer.latest(min(500, len(buffer)))[0]).max(1).values.mean().item()
            history.append((step, float(np.mean(test(net))), believed))
    return net, history


def make_like(net):
    """A second network with the same weights that no optimiser touches."""
    import copy
    return copy.deepcopy(net)


# ---------------------------------------------------------------- one weight, two losses
def tug_of_war(w, rounds, alpha, clip, ordinary=9, x=1.0, x_next=1.1, gamma=0.99):
    """Per round, `ordinary` steps from a state worth w * x to one worth w * x_next, and one step into an end. Every step pays 1."""
    path = [w]
    for _ in range(rounds):
        push = 1 + gamma * w * x_next - w * x           # error of an ordinary step
        pull = 1 - w * x_next                           # error of the last step
        if clip:
            push, pull = np.clip(push, -1, 1), np.clip(pull, -1, 1)
        w += alpha * (ordinary * push * x + pull * x_next) / (ordinary + 1)
        path.append(w)
    return np.array(path)


if __name__ == "__main__":
    torch.set_num_threads(1)
    env = gym.make("CartPole-v1")
    print("a first state:", env.reset(seed=0)[0].round(3))
    print("weights:", sum(p.numel() for p in make_q(4, 2).parameters()))
    for clip in (False, True):
        print("clipped" if clip else "squared", tug_of_war(1.0, 2000, 0.1, clip)[[0, 100, 1000, 2000]].round(1))
    net, history = train(env, 15_000, seed=0, test=test_poles)
    for step, total, believed in history:
        print(f"step {step}: greedy runs last {total:.0f} moves, Q {believed:.1f}")
