"""The code of chapter 24, in the order of the text. Needs NumPy, PyTorch and Gymnasium.

    python scratch.py            # runs every example

Rollouts are the arrays [time, robot] of chapter 23, and the critic's values have one row more than the rewards.
Chapter 26 takes Crew, rollout and draw from chapter 23 and advantages() from here.
"""
import runpy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

three = runpy.run_path(str(Path(__file__).parent / "../23-parallel/scratch.py"))
Crew, Tables, rollout, draw = (three[name] for name in ("Crew", "Tables", "rollout", "draw"))
flat, softmax = three["flat"], three["softmax"]


# ---------------------------------------------------------------- credit for later surprises
def advantages(rewards, values, terminated, truncated, gamma, lam):
    """Generalised advantage estimation: every TD error, and the later ones multiplied by (gamma * lam) per step. From the back."""
    after = np.where(terminated, 0, values[1:])                   # nothing follows a real end
    errors = rewards + gamma * after - values[:-1]
    credit, result = 0, np.zeros(rewards.shape)
    for t in reversed(range(len(rewards))):
        credit = np.where(terminated[t] | truncated[t], 0, credit)       # what comes next belongs to another run
        credit = result[t] = errors[t] + gamma * lam * credit
    return result


def targets(lam):
    """For a2c() of chapter 23, where the advantage is target - value. Also what the critic learns: the lambda-return of chapter 12."""
    return lambda rewards, values, terminated, truncated, gamma: advantages(rewards, values, terminated, truncated, gamma, lam) + values[:-1]


def by_lengths(rewards, values, gamma, lam):
    """The same for the first step of one robot without an end, from its definition: a mixture of all lengths."""
    T, total = len(rewards), 0
    for n in range(1, T + 1):
        n_steps = sum(gamma ** k * rewards[k] for k in range(n)) + gamma ** n * values[n] - values[0]
        weight = (1 - lam) * lam ** (n - 1) if n < T else lam ** (T - 1)   # the longest takes all that is left
        total += weight * n_steps
    return total


# ---------------------------------------------------------------- actor and critic as tables, a crew behind them
def flat_a2c(P, R, robots, steps, lam, alpha, beta, updates, rng, learners=1, gamma=1.0, seen=lambda pi, v: None):
    """`learners` independent learners at once. The slope is summed over the rollout, the critic moves to the average target of each room."""
    n, k = P.shape[:2]
    h, v = np.zeros((learners, n, k)), np.zeros((learners, P.shape[2]))
    crew = Crew(Tables(P, R, learners * robots), int(rng.integers(2 ** 31)))
    who = np.repeat(np.arange(learners), robots)
    for _ in range(updates):
        pi = softmax(h)
        act = lambda s: (rng.random((len(s), 1)) > pi[who, np.minimum(s, n - 1)].cumsum(axis=1)[:, :-1]).sum(axis=1)
        states, actions, rewards, terminated, truncated, real = rollout(crew, act, steps)
        credit = advantages(rewards, v[who, states], terminated, truncated, gamma, lam)
        i, s, a, x = np.tile(who, (steps, 1))[real], states[:-1][real], actions[real], credit[real]
        np.add.at(h, (i, s, a), alpha * x)                        # the same slope as in chapter 21: 1 for the action that was taken ...
        np.add.at(h, (i, s), -alpha * x[:, None] * pi[i, s])      # ... minus the probabilities
        total, often = np.zeros((learners, n)), np.zeros((learners, n))
        np.add.at(total, (i, s), x)
        np.add.at(often, (i, s), 1)
        v[:, :n] += beta * total / np.maximum(often, 1)
        seen(softmax(h), v)
    return softmax(h), v


# ---------------------------------------------------------------- exact answers in a table
def shaped(P, R, V, gamma):
    """The world in which every reward is replaced by the TD error of the critic V."""
    after = np.append(V, np.zeros(P.shape[2] - len(V)))
    return R + gamma * after - np.asarray(V)[:, None, None]


def expected_credit(P, R, policy, V, gamma, lam):
    """The average of advantages() for every state and action, and its scatter. Linear equations, no runs."""
    n, D = len(P), shaped(P, R, V, gamma)
    chain, g = np.einsum("sa,san->sn", policy, P[:, :, :n]), gamma * lam
    pad = lambda x: np.append(x, np.zeros(P.shape[2] - n))
    mean = pad(np.linalg.solve(np.eye(n) - g * chain, np.einsum("sa,san,san->s", policy, P, D)))
    square = pad(np.linalg.solve(np.eye(n) - g ** 2 * chain, np.einsum("sa,san,san->s", policy, P, D ** 2 + 2 * g * D * mean)))
    first = np.einsum("san,san->sa", P, D + g * mean)
    second = np.einsum("san,san->sa", P, D ** 2 + 2 * g * D * mean + g ** 2 * square)
    return first, np.sqrt(np.maximum(second - first ** 2, 0))


if __name__ == "__main__":
    torch.set_num_threads(1)
    np.set_printoptions(precision=2, suppress=True)
    P, R = flat()
    even = np.full((8, 4), 0.25)
    v = three["two"]["values"](P, R, even, 1)[0]
    rooms = dict(zip("ABCDEFGH", range(8)))

    # the run of chapter 21, judged by a critic that is right about the robot that moves at random
    where, rewards = [rooms[r] for r in "AADFGH"], np.array([-1, -1, -1, -1, -1, 10.0])
    values, end = np.append(v[where], 0), np.arange(6) == 5
    for lam in (0, 0.5, 0.9, 1):
        print(f"lambda {lam}: credit", advantages(rewards, values, end, end & False, 1, lam))
    print("room 17 of chapter 12, with lambda 0.5:", by_lengths([0, 0, 1], [0.2, 0.3, 0.6, 0], 1, 0.5))

    # the three robots of chapter 23
    values = np.array([[2, 4, 6], [4, 6, 8], [6, 9, 2], [8, 2, 4]])
    rewards = np.array([[-1, -1, -1], [-1, -10, -1], [-1, 0, 0]])
    ended = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], bool)
    stopped = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]], bool)
    print("three robots\n", advantages(rewards, values, ended, stopped, 0.5, 0.5))

    for lam in (0, 0.9, 1):
        mean, scatter = expected_credit(P, R, even, v, 1, lam)
        print(f"right in A with lambda {lam}: credit {mean[0, 3]:.2f} on average, with a scatter of {scatter[0, 3]:.2f}")

    make = lambda n: gym.make_vec("CartPole-v1", num_envs=n)
    for lam in (0, 0.95):
        _, _, runs = three["a2c"](make(8), 20_000, seed=0, steps=16, lr=0.01, returns=targets(lam))
        print(f"CartPole with lambda {lam}: the last 20 runs lasted", runs[-20:, 1].mean().round(), "moves")
