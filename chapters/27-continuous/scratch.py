"""The code of chapter 27, in the order of the text. Needs NumPy and PyTorch.

    python scratch.py            # runs every example

The rail (a world with an exact best rule) and the pendulums are used again in chapters 28 to 31.
States are arrays [..., n], actions [..., d], rewards have neither.
"""
import runpy
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

here = Path(__file__).parent
make_net = runpy.run_path(str(here / "../21-reinforce/scratch.py"))["make_net"]
advantages = runpy.run_path(str(here / "../24-gae/scratch.py"))["advantages"]


# ---------------------------------------------------------------- a world whose best rule is known
class Rail(NamedTuple):
    """The next state is A s + B a + gust, and a move costs s'Q s + a'R a. All starts are drawn from a normal distribution with spread 1."""
    A: np.ndarray = np.array([[1.0]])
    B: np.ndarray = np.array([[1.0]])
    Q: np.ndarray = np.array([[3.0]])
    R: np.ndarray = np.array([[4.0]])
    gamma: float = 0.8
    gust: float = 0.5


def best_gain(world, rounds=500):
    """Value iteration, for all states at once. The best action is -K s and the value -s'P s minus a constant."""
    A, B, Q, R, gamma, _ = world
    P = Q
    for _ in range(rounds):
        K = np.linalg.solve(R + gamma * B.T @ P @ B, gamma * B.T @ P @ A)
        after = A - B @ K
        P = Q + K.T @ R @ K + gamma * after.T @ P @ after
    return K, P


def judge_gain(world, K, spread=0.0):
    """P and the constant for the policy that takes -K s, plus noise of this spread if it has one. Linear equations."""
    A, B, Q, R, gamma, gust = world
    after, n = A - B @ K, len(A)
    if np.abs(np.linalg.eigvals(after)).max() * gamma ** 0.5 >= 1:
        return np.full((n, n), np.inf), np.inf                     # the state grows faster than the discount shrinks
    P = np.linalg.solve(np.eye(n * n) - gamma * np.kron(after.T, after.T), (Q + K.T @ R @ K).ravel()).reshape(n, n)
    per_move = spread ** 2 * np.trace(R + gamma * B.T @ P @ B) + gamma * gust ** 2 * np.trace(P)
    return P, per_move / (1 - gamma)


def worth(world, K, spread=0.0):
    """The value of the start, averaged over the starts."""
    P, constant = judge_gain(world, K, spread)
    return -np.trace(P) - constant


def q_value(world, K, s, a, spread=0.0):
    """What an action is worth if the policy goes on after it."""
    A, B, Q, R, gamma, gust = world
    P, constant = judge_gain(world, K, spread)
    new = s @ A.T + a @ B.T
    square = lambda x, M: np.einsum("...i,ij,...j->...", x, M, x)
    return -square(s, Q) - square(a, R) - gamma * (square(new, P) + gust ** 2 * np.trace(P) + constant)


def drive(world, K, spread, runs, moves, rng):
    """Simulates many runs. Returns states [time, run, n], actions [time, run, d] and rewards [time, run]."""
    A, B, Q, R, _, gust = world
    s, rows = rng.normal(size=(runs, len(A))), []
    for _ in range(moves):
        a = -s @ K.T + spread * rng.normal(size=(runs, len(R)))
        rows.append((s, a, -((s @ Q) * s).sum(-1) - ((a @ R) * a).sum(-1)))
        s = s @ A.T + a @ B.T + gust * rng.normal(size=s.shape)
    return [np.array(x) for x in zip(*rows)]


# ---------------------------------------------------------------- a policy that draws a number
def log_density(a, mean, log_std):
    """The log of a normal density, summed over the parts of an action."""
    z = (a - mean) / torch.exp(log_std)
    return (-0.5 * z ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)


def slopes(a, mean, std):
    """The slopes of the log-density for the mean and for the logarithm of the spread."""
    z = (a - mean) / std
    return z / std, z ** 2 - 1


def gain_slopes(world, K, spread, runs, moves, rng, weight="q"):
    """One estimate per run of the slopes of worth() for K and for ln(spread). `weight` is "q" or "returns"."""
    s, a, r = drive(world, K, spread, runs, moves, rng)
    if weight == "q":
        w = q_value(world, K, s, a, spread)
    else:
        w = np.zeros_like(r)
        later = 0
        for t in reversed(range(moves)):
            later = w[t] = r[t] + world.gamma * later
    P, constant = judge_gain(world, K, spread)
    w = w + np.einsum("tri,ij,trj->tr", s, P, s) + constant        # minus the value of the state, a baseline
    w = w * world.gamma ** np.arange(moves)[:, None]
    for_mean, for_spread = slopes(a, -s @ K.T, spread)
    return -np.einsum("tr,trd,trn->rdn", w, for_mean, s), np.einsum("tr,trd->r", w, for_spread)


# ---------------------------------------------------------------- the end of the range
def squash(u):
    return torch.tanh(u)


def log_squash_slope(u):
    """ln(1 - tanh(u)^2), summed over the parts, exact for large u."""
    return (2 * (np.log(2) - u - torch.nn.functional.softplus(-2 * u))).sum(-1)


def log_squashed(u, mean, log_std):
    """The log-density of the action tanh(u). u was drawn."""
    return log_density(u, mean, log_std) - log_squash_slope(u)


def to_range(a, low, high):
    """From -1 ... 1 to the range of the motor."""
    return low + (a + 1) / 2 * (high - low)


# ---------------------------------------------------------------- pendulums
class Pendulums:
    """Many pendulums with the physics of Gymnasium's Pendulum-v1. A run is cut after 200 moves and never ends by itself."""
    inputs, actions, low, high = 3, 1, -2.0, 2.0

    def __init__(self, count, seed, length=200):
        self.count, self.length, self.rng = count, length, np.random.default_rng(seed)
        self.angle, self.speed, self.age = np.zeros((3, count))
        self.state = self.restart(np.ones(count, bool))

    def see(self):
        return np.stack([np.cos(self.angle), np.sin(self.angle), self.speed / 8], 1).astype(np.float32)

    def restart(self, which):
        """New starts for some of them. Returns the states of all."""
        self.angle = np.where(which, self.rng.uniform(-np.pi, np.pi, self.count), self.angle)
        self.speed = np.where(which, self.rng.uniform(-1, 1, self.count), self.speed)
        self.age = np.where(which, 0, self.age)
        self.state = self.see()
        return self.state

    def step(self, action):
        """Actions [count, 1]. Returns the next states, the rewards, and which runs have ended and which were cut."""
        torque = np.clip(np.asarray(action, float)[:, 0], self.low, self.high)
        off = (self.angle + np.pi) % (2 * np.pi) - np.pi                       # 0 is upright
        reward = -(off ** 2 + 0.1 * self.speed ** 2 + 0.001 * torque ** 2)
        self.speed = np.clip(self.speed + (15 * np.sin(self.angle) + 3 * torque) * 0.05, -8, 8)
        self.angle = self.angle + 0.05 * self.speed
        self.age = self.age + 1
        self.state = self.see()
        return self.state, reward, np.zeros(self.count, bool), self.age >= self.length


class Rails:
    """The rail in the same form, for programs that learn. A run is cut after 50 moves."""
    inputs, actions, low, high = 1, 1, -np.inf, np.inf

    def __init__(self, count, seed, length=50, world=Rail()):
        self.count, self.length, self.rng, self.world = count, length, np.random.default_rng(seed), world
        self.state, self.age = np.zeros((count, 1), np.float32), np.zeros(count)
        self.restart(np.ones(count, bool))

    def restart(self, which):
        self.state = np.where(which[:, None], self.rng.normal(size=(self.count, 1)), self.state).astype(np.float32)
        self.age = np.where(which, 0, self.age)
        return self.state

    def step(self, action):
        A, B, Q, R, _, gust = self.world
        reward = -Q[0, 0] * self.state[:, 0] ** 2 - R[0, 0] * action[:, 0] ** 2
        self.state = (A[0, 0] * self.state + B[0, 0] * action + gust * self.rng.normal(size=(self.count, 1))).astype(np.float32)
        self.age = self.age + 1
        return self.state, reward, np.zeros(self.count, bool), self.age >= self.length


# ---------------------------------------------------------------- PPO with a normal distribution
class Gaussian(torch.nn.Module):
    """A network for the mean and one spread per part of the action, the same in all states."""

    def __init__(self, mean, actions, log_std=0.0):
        super().__init__()
        self.mean = mean
        self.log_std = torch.nn.Parameter(torch.full((actions,), log_std))

    def forward(self, state):
        return self.mean(state), self.log_std.expand(*state.shape[:-1], -1)


def collect(world, policy, rng, moves, end="clip"):
    """One run of every robot. Returns the states with the last one, the numbers u that were drawn, and the rewards."""
    states, us, rewards = [world.restart(np.ones(world.count, bool))], [], []
    for _ in range(moves):
        with torch.no_grad():
            mean, log_std = policy(torch.from_numpy(states[-1]))
            u = mean + torch.exp(log_std) * torch.from_numpy(rng.normal(size=mean.shape).astype(np.float32))
        if end == "squash":
            action = to_range(np.tanh(u.numpy()), world.low, world.high)
        else:
            action = np.clip(u.numpy(), world.low, world.high)
        state, reward, _, _ = world.step(action)
        states.append(state)
        us.append(torch.from_numpy(action) if end == "forget" else u)      # "forget" is the mistake of the text
        rewards.append(reward)
    return torch.from_numpy(np.array(states)), torch.stack(us), np.array(rewards)


def ppo_loss(policy, critic, states, u, old, advantage, target, clip=0.2):
    ratio = torch.exp(log_density(u, *policy(states)) - old)
    gain = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    return -gain.mean() + 0.5 * ((critic(states)[..., 0] - target) ** 2).mean()


def ppo(world, policy, critic, rounds, seed, end="clip", gamma=0.97, lam=0.95, lr=3e-3, epochs=10, batches=8, moves=200, scale=0.1, look=None):
    """Runs of all robots, then several passes over them, `rounds` times. Returns the average reward per run for every round."""
    rng, history = np.random.default_rng([seed, 1]), []            # not the same numbers as the world, which has the seed itself
    optimiser = torch.optim.Adam([*policy.parameters(), *critic.parameters()], lr=lr)
    never = np.zeros((moves, world.count), bool)
    for k in range(rounds):
        if look:
            look(k, policy)
        states, u, rewards = collect(world, policy, rng, moves, end)
        with torch.no_grad():
            old = log_density(u, *policy(states[:-1]))
            values = critic(states)[..., 0].numpy()
        credit = advantages(scale * rewards, values, never, never, gamma, lam)     # the clock stops the runs, so the critic goes on
        target = torch.from_numpy(credit + values[:-1]).float().flatten()
        credit = torch.from_numpy((credit - credit.mean()) / (credit.std() + 1e-8)).float().flatten()
        s, u, old = states[:-1].flatten(0, 1), u.flatten(0, 1), old.flatten()
        for _ in range(epochs):
            for rows in torch.from_numpy(rng.permutation(len(s))).chunk(batches):
                optimiser.zero_grad()
                ppo_loss(policy, critic, s[rows], u[rows], old[rows], credit[rows], target[rows]).backward()
                torch.nn.utils.clip_grad_norm_([*policy.parameters(), *critic.parameters()], 0.5)
                optimiser.step()
        history.append(rewards.sum(axis=0).mean())
    return np.array(history)


class Square(torch.nn.Module):
    """A critic for the rail. The true value has this form."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(2))

    def forward(self, state):
        return self.w[0] + self.w[1] * state ** 2


def learn_gain(seed, rounds=60):
    """PPO on the rail. The mean is one weight times the state. Returns (k, spread) before every round."""
    torch.manual_seed(seed)
    weight, path = torch.nn.Linear(1, 1, bias=False), []
    torch.nn.init.zeros_(weight.weight)
    look = lambda _, policy: path.append((-policy.mean.weight.item(), policy.log_std.exp().item()))
    ppo(Rails(64, seed), Gaussian(weight, 1), Square(), rounds, seed, gamma=0.8, lr=0.01, epochs=5, batches=4, moves=50, look=look)
    return np.array(path)


def learn_pendulum(seed, rounds=60, end="clip", world=None, look=None):
    """PPO on 16 pendulums. Returns the policy and the average return of every round."""
    torch.manual_seed(seed)
    policy, critic = Gaussian(make_net(3, 1), 1), make_net(3, 1)
    history = ppo(world or Pendulums(16, seed), policy, critic, rounds, seed, end, look=look)
    return policy, history


def test_pendulum(act, count=200, seed=1):
    """The return of every one of `count` pendulums, if act(states) gives the torques."""
    world, total = Pendulums(count, seed), 0
    for _ in range(world.length):
        total = total + world.step(act(world.state))[1]
    return total


def without_noise(policy, end="clip", low=-2.0, high=2.0):
    """The policy that takes the mean."""
    def act(states):
        with torch.no_grad():
            mean = policy.mean(torch.from_numpy(states)).numpy()
        return to_range(np.tanh(mean), low, high) if end == "squash" else mean
    return act


if __name__ == "__main__":
    torch.set_num_threads(1)
    np.set_printoptions(precision=3, suppress=True)
    rng, world = np.random.default_rng(27), Rail()
    K, P = best_gain(world)
    print("best rule: push", -K[0, 0], "times the position. P =", P[0, 0], "and the value of the start", round(worth(world, K), 2))
    s, a, r = drive(world, K, 0.5, 5000, 50, rng)
    print("with noise of 0.5 in the pushes: simulated", round((world.gamma ** np.arange(50) @ r).mean(), 2), "computed", round(worth(world, K, 0.5), 2))

    one = [torch.tensor([x]) for x in (1.5, 0.5, np.log(0.5))]
    print("action 1.5, mean 0.5, spread 0.5: log-density", round(log_density(*one).item(), 3), "slopes", slopes(1.5, 0.5, 0.5))
    k = np.array([[0.3]])
    for spread in (1.0, 0.1):
        g = gain_slopes(world, k, spread, 5000, 40, rng, "returns")[0]
        print(f"rule 0.3, spread {spread}: slope {g.mean():.1f}, scatter of single runs {g.std():.0f}")

    for u in (2.0, 10.0):
        x = torch.tensor([u])
        print(f"tanh({u}) = {torch.tanh(x).item():.7f}, ln of its slope: directly {torch.log(1 - torch.tanh(x) ** 2).item():.3f}, rewritten {log_squash_slope(x).item():.3f}")

    print("PPO on the rail, k after 0, 10, 20 and 30 rounds:", learn_gain(0, 31)[::10, 0])
    policy, history = learn_pendulum(0, 5)
    print("PPO on the pendulum, first five rounds:", history.round(), "(60 rounds are needed)")
