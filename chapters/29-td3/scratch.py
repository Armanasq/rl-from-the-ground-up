"""The code of chapter 29, in the order of the text. Needs NumPy and PyTorch.

    python scratch.py            # runs every example

As in chapter 28, several learners train side by side, and the first index of every array is the learner.
The two critics of a learner sit in one Critic with twice as many learners: first all first critics, then all second ones.
"""
import copy
import runpy
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).parent
before = runpy.run_path(str(here / "../28-ddpg/scratch.py"))
Actor, Critic, Memory, Pendulums, Walls, explore, follow, test, to_range, true_values = (before[k] for k in ("Actor", "Critic", "Memory", "Pendulums", "Walls", "explore", "follow", "test", "to_range", "true_values"))


# ---------------------------------------------------------------- one decision, with a critic that is wrong by chance
def promise_and_truth(count, critics, error, rng, bend=1.0):
    """The best action is 0 and an action a costs bend * a^2. Each critic adds its own random slope to that.

    The actor goes to the top of the first critic. Returns what the critics promise there, the lowest of them, and the truth."""
    slope = error * rng.normal(size=(critics, count))
    a = slope[0] / (2 * bend)                                      # where -bend a^2 + slope a is highest
    return (-bend * a ** 2 + slope * a).min(axis=0), -bend * a ** 2


def repeated(count, critics, error, gamma, moves, rng):
    """The same decision again and again, with a target that contains the promise for the next time. Returns the final promise and the truth."""
    promise, truth = np.zeros(count), np.zeros(count)
    for _ in range(moves):
        now, paid = promise_and_truth(count, critics, error, rng)
        promise, truth = now + gamma * promise, paid + gamma * truth
    return promise, truth


# ---------------------------------------------------------------- exact values on the rail with walls
def bell(spread, points=101, width=5.0):
    """Numbers and weights that stand for a normal distribution."""
    z = np.linspace(-width, width, points)
    w = np.exp(-z ** 2 / 2)
    return spread * z, w / w.sum()


class Exact:
    """Values on the rail between the walls, from linear equations on a fine grid. A policy is given by its pushes on the grid."""

    def __init__(self, world, wall=3.0, high=2.0, n=301):
        self.world, self.wall, self.high, self.grid = world, wall, high, np.linspace(-wall, wall, n)
        self.start = np.exp(-self.grid ** 2 / 2) / np.exp(-self.grid ** 2 / 2).sum()

    def move(self, s, a):
        """For every state and push: the reward, and where the gusts take the robot, with weights."""
        gust, w = bell(self.world.gust)
        new = (s[..., None] + a[..., None] + gust).clip(-self.wall, self.wall)
        return -3 * s ** 2 - 4 * a ** 2, new, w

    def values(self, push, smooth=0.0, limit=0.5):
        """v on the grid. With `smooth` the policy has the noise that TD3 puts into its targets."""
        n, noise, weight = len(self.grid), np.zeros(1), np.ones(1)
        if smooth:
            noise, weight = bell(smooth, 41)
        P, r = np.zeros(n * n), np.zeros(n)
        for d, w in zip(noise.clip(-limit, limit), weight):
            reward, new, gusts = self.move(self.grid, (push + self.high * d).clip(-self.high, self.high))
            place = (new + self.wall) / (2 * self.wall) * (n - 1)
            left = np.minimum(place.astype(int), n - 2)
            rows, part = np.arange(n)[:, None] * n, place - left
            P += w * np.bincount((rows + left).ravel(), ((1 - part) * gusts).ravel(), n * n) + w * np.bincount((rows + left + 1).ravel(), (part * gusts).ravel(), n * n)
            r += w * reward
        return np.linalg.solve(np.eye(n) - self.world.gamma * P.reshape(n, n), r)

    def q(self, v, s, a):
        """What push a in state s is worth if v holds afterwards."""
        reward, new, w = self.move(s, a)
        return reward + self.world.gamma * np.interp(new, self.grid, v) @ w

    def best(self, sweeps=50):
        """The best pushes and their values: judge, then take the best of 401 pushes, until nothing changes."""
        pushes, rule = np.linspace(-self.high, self.high, 401), np.zeros(len(self.grid))
        for _ in range(sweeps):
            v = self.values(rule)
            better = pushes[np.array([self.q(v, self.grid, np.full_like(self.grid, a)) for a in pushes]).argmax(0)]
            if np.array_equal(better, rule):
                break
            rule = better
        return rule, v


# ---------------------------------------------------------------- TD3
def twin_values(critics, state, action):
    """What both critics of every learner say. Returns [2, learners, batch]."""
    return critics(state.repeat(2, 1, 1), action.repeat(2, 1, 1)).view(2, len(state), -1)


def td3_target(goal_actor, goal_critics, reward, new, terminated, gamma, smooth, limit, twin, generator=None):
    with torch.no_grad():
        action = goal_actor(new)
        noise = (smooth * torch.randn(action.shape, generator=generator)).clamp(-limit, limit)
        values = twin_values(goal_critics, new, (action + noise).clamp(-1, 1))
        value = values.min(0).values if twin else values[0]
        return reward + gamma * (1 - terminated) * value


def td3(world, actor, critics, moves, seed, twin=True, delay=2, smooth=0.2, limit=0.5, gamma=0.97, lr=1e-3, batch=64, noise=0.1, tau=0.005, first=1000, scale=0.1, size=100_000, look=None):
    """TD3. With twin=False, delay=1 and smooth=0 it is DDPG, and the second critic learns without being asked."""
    rng, generator = np.random.default_rng([seed, 1]), torch.Generator().manual_seed(seed)
    memory = Memory(world.count, size, world.inputs, world.actions)
    goal_actor, goal_critics = copy.deepcopy(actor), copy.deepcopy(critics)
    for_actor, for_critics = torch.optim.Adam(actor.parameters(), lr=lr), torch.optim.Adam(critics.parameters(), lr=lr)
    state = world.restart(np.ones(world.count, bool))
    for t in range(moves):
        if look:
            look(t, actor, critics, memory)
        action = explore(actor, state, noise, rng) if t >= first else rng.uniform(-1, 1, (world.count, world.actions)).astype(np.float32)
        new, reward, terminated, truncated = world.step(to_range(action, world.low, world.high))
        memory.add(state, action, scale * reward, new, terminated)
        state = world.restart(terminated | truncated) if (terminated | truncated).any() else new
        if t < first:
            continue
        s, a, r, s2, ended = memory.draw(batch, rng)
        target = td3_target(goal_actor, goal_critics, r, s2, ended, gamma, smooth, limit, twin, generator)
        for_critics.zero_grad()
        ((twin_values(critics, s, a) - target) ** 2).mean(-1).sum().backward()
        for_critics.step()
        if t % delay == 0:                                         # the actor and the copies wait
            for_actor.zero_grad()
            (-twin_values(critics, s, actor(s))[0].mean(-1).sum()).backward()
            for_actor.step()
            follow(goal_actor, actor, tau)
            follow(goal_critics, critics, tau)
    return memory


# ---------------------------------------------------------------- the two worlds of the text
class Lucky(Walls):
    """The rail with walls. Every reward gets a random number with this spread, which averages 0 and changes no value."""

    def __init__(self, count, seed, luck=0.0, **more):
        super().__init__(count, seed, **more)
        self.luck, self.dice = luck, np.random.default_rng([seed, 2])

    def step(self, action):
        state, reward, *rest = super().step(action)
        return state, reward + self.luck * self.dice.normal(size=reward.shape), *rest


PARTS = {"DDPG": {"twin": False, "delay": 1, "smooth": 0.0}, "TD3": {}, "no lower of two": {"twin": False}, "no waiting": {"delay": 1}, "no noise in the target": {"smooth": 0.0}}


def learn(world, moves, seed, look=None, **parts):
    """TD3 or a part of it, one learner per robot in the world. Returns actor, critics and memory."""
    torch.manual_seed(seed)
    actor, critics = Actor(world.count, world.inputs, world.actions), Critic(2 * world.count, world.inputs, world.actions)
    return actor, critics, td3(world, actor, critics, moves, seed, look=look, **parts)


if __name__ == "__main__":
    torch.set_num_threads(1)
    np.set_printoptions(precision=2, suppress=True)
    rng = np.random.default_rng(29)
    print("one decision, error 1: promise and truth")
    for critics in (1, 2):
        promise, truth = promise_and_truth(200_000, critics, 1.0, rng)
        print(f"  lowest of {critics}: {promise.mean():.3f}, {truth.mean():.3f}")
    promise, truth = repeated(20_000, 1, 0.2, 0.97, 300, rng)
    print(f"300 decisions, error 0.2: {promise.mean():.3f}, {truth.mean():.3f}")

    exact = Exact(before["Rail"]())
    rule, v = exact.best()
    print("rail with walls: best pushes at 1, 2 and 3", np.interp([1, 2, 3], exact.grid, rule), "value of the start", round(v @ exact.start, 2))
    print("the same rule with the noise of TD3's target", round(exact.values(rule, 0.2) @ exact.start, 2))
    actor, critics, memory = learn(Lucky(2, 0), 1500, 0, gamma=0.8, first=300)
    with torch.no_grad():
        push = 2 * actor(torch.from_numpy(exact.grid).float()[None, :, None].expand(2, -1, -1))[..., 0].numpy()
    print("two learners after 1500 moves, value of the start", np.array([exact.values(p) @ exact.start for p in push]))
