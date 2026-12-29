"""The code of chapter 23, in the order of the text. Needs NumPy, PyTorch and Gymnasium.

    python scratch.py            # runs every example

Everything collected by many robots is an array [time, robot].
"""
import copy
import runpy
import threading
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

two = runpy.run_path(str(Path(__file__).parent / "../22-actor-critic/scratch.py"))
flat, softmax, make_net = two["flat"], two["softmax"], two["make_net"]


# ---------------------------------------------------------------- how much is in a batch
def endless(P, policy):
    """The chain of rooms of a robot that starts again in the first room after every end, and the share of moves it makes in each room."""
    n = len(P)
    chain = np.einsum("sa,san->sn", policy, P)
    chain = chain[:, :n] + np.outer(chain[:, n:].sum(axis=1), np.eye(n)[0])
    share = np.linalg.solve(np.vstack([(chain.T - np.eye(n))[:-1], np.ones(n)]), np.eye(n)[-1])
    return chain, share


def worth_of_batch(chain, share, moves):
    """`moves` moves in a row tell as much about the shares of the rooms as this many moves drawn independently."""
    alone = 1 - (share ** 2).sum()                                # squared error of the shares seen in a single move
    total, later = alone, np.eye(len(chain))
    for gap in range(1, moves):
        later = later @ chain                                     # chances `gap` moves later
        together = share @ (np.diag(later) - share)               # how often the robot is in the same room again, beyond chance
        total += 2 * (1 - gap / moves) * together
    return moves * alone / total


# ---------------------------------------------------------------- many worlds behind one step()
class Tables:
    """Many robots in a world given by the arrays P and R of chapter 20. It speaks like a vector environment of Gymnasium."""

    def __init__(self, P, R, num_envs, limit=10 ** 9):
        self.P, self.R, self.num_envs, self.limit = P, R, num_envs, limit

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.state, self.age = np.zeros(self.num_envs, int), np.zeros(self.num_envs, int)
        self.over = np.zeros(self.num_envs, bool)
        return self.state, {}

    def step(self, action):
        here = np.where(self.over, 0, self.state)
        new = (self.rng.random((self.num_envs, 1)) > self.P[here, action].cumsum(axis=1)[:, :-1]).sum(axis=1)
        reward = np.where(self.over, 0.0, self.R[here, action, new])
        self.state = np.where(self.over, 0, new)                  # a robot that was over is only put back to the start
        self.age = np.where(self.over, 0, self.age + 1)
        terminated, truncated = self.state >= len(self.P), self.age >= self.limit
        self.over = terminated | truncated
        return self.state, reward, terminated, truncated, {}


class Crew:
    """Many robots that never stop. Remembers where they stand and whose next step is only a new start."""

    def __init__(self, envs, seed):
        self.envs = envs
        self.state, _ = envs.reset(seed=seed)
        self.over = np.zeros(envs.num_envs, bool)


def rollout(crew, act, steps):
    """`steps` steps of all robots. The states have one row more than everything else."""
    states, rows = [crew.state], []
    for _ in range(steps):
        action, real = act(crew.state), ~crew.over
        crew.state, reward, terminated, truncated, _ = crew.envs.step(action)
        crew.over = terminated | truncated
        states.append(crew.state)
        rows.append((action, reward, terminated, truncated, real))
    return np.array(states), *[np.array(column) for column in zip(*rows)]


def n_step_returns(rewards, values, terminated, truncated, gamma):
    """The rewards up to the end of the rollout or of the run, then the critic. From the back."""
    later, result = values[-1], np.zeros(rewards.shape)
    for t in reversed(range(len(rewards))):
        later = np.where(truncated[t], values[t + 1], later)      # the clock struck: the critic speaks for the rest
        later = np.where(terminated[t], 0, later)                 # a real end: there is no rest
        later = result[t] = rewards[t] + gamma * later
    return result


# ---------------------------------------------------------------- advantage actor-critic
def draw(net, rng):
    """A function that picks an action for every state."""
    def act(states):
        with torch.no_grad():
            p = torch.softmax(net(torch.from_numpy(states)), 1).numpy()
        return (rng.random((len(p), 1)) > p.cumsum(axis=1)[:, :-1]).sum(axis=1)
    return act


def a2c_loss(actor, critic, batch, gamma=0.99, bonus=0.0, returns=n_step_returns):
    states, actions, rewards, terminated, truncated, real = batch
    states, actions, real = torch.from_numpy(states), torch.from_numpy(actions), torch.from_numpy(real)
    value = critic(states)[..., 0]
    target = returns(rewards, value.detach().numpy(), terminated, truncated, gamma)
    advantage = torch.from_numpy(target).float() - value[:-1]
    logs = torch.log_softmax(actor(states[:-1]), -1)
    chosen = logs.gather(-1, actions[..., None])[..., 0]
    entropy = -(logs.exp() * logs).sum(-1)
    each = -advantage.detach() * chosen - bonus * entropy + advantage ** 2
    return each[real].mean()                                      # nothing is learned from a new start


def a2c(envs, moves, seed, steps=5, lr=0.003, gamma=0.99, bonus=0.0, repeat=1, returns=n_step_returns):
    """One update after every `repeat` rollouts. Returns the networks and, for every finished run, the moves used so far and its length."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)                             # CartPole draws only its starts from this seed. A world with luck needs another one, see chapter 27
    inputs = envs.single_observation_space.shape[0]
    actor, critic = make_net(inputs, int(envs.single_action_space.n)), make_net(inputs, 1)
    optimiser = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=lr)
    crew, act = Crew(envs, seed), draw(actor, rng)
    used, age, runs = 0, np.zeros(envs.num_envs, int), []
    while used < moves:
        parts = [rollout(crew, act, steps) for _ in range(repeat)]
        batch = [np.concatenate(x, axis=1) for x in zip(*parts)]
        optimiser.zero_grad()
        a2c_loss(actor, critic, batch, gamma, bonus, returns).backward()
        optimiser.step()
        for _, _, _, terminated, truncated, real in parts:
            for now, end in zip(real, terminated | truncated):
                used, age = used + now.sum(), age + now
                runs += [(used, length) for length in age[end]]
                age[end] = 0
    return actor, critic, np.array(runs)


# ---------------------------------------------------------------- without waiting for each other
def a3c(make, moves, workers, seed, steps=5, lr=0.003, gamma=0.99):
    """Every worker has a robot and a copy of the networks, and changes the shared ones without waiting for the others.

    Returns the networks and, for every update, how many updates of others came between copying and changing.
    """
    torch.manual_seed(seed)
    worlds = [make(1) for _ in range(workers)]
    inputs, actions = worlds[0].single_observation_space.shape[0], int(worlds[0].single_action_space.n)
    shared = torch.nn.ModuleList([make_net(inputs, actions), make_net(inputs, 1)])
    optimiser = torch.optim.Adam(shared.parameters(), lr=lr)
    lock, late = threading.Lock(), []

    def work(k):
        mine, rng = copy.deepcopy(shared), np.random.default_rng([seed, k])
        crew = Crew(worlds[k], int(rng.integers(2 ** 31)))
        while len(late) * steps < moves:
            with lock:
                mine.load_state_dict(shared.state_dict())
                copied = len(late)
            batch = rollout(crew, draw(mine[0], rng), steps)
            grads = torch.autograd.grad(a2c_loss(*mine, batch, gamma), mine.parameters())
            with lock:
                for weight, slope in zip(shared.parameters(), grads):
                    weight.grad = slope
                optimiser.step()
                late.append(len(late) - copied)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return *shared, late


class Slow(gym.Wrapper):
    """A world that lets us wait after each move, as a real robot or a large simulator does."""

    def __init__(self, env, wait):
        super().__init__(env)
        self.wait = wait

    def step(self, action):
        time.sleep(self.wait)
        return super().step(action)


if __name__ == "__main__":
    torch.set_num_threads(1)
    np.set_printoptions(precision=3, suppress=True)
    P, R = flat()
    even = np.full((8, 4), 0.25)
    chain, share = endless(P, even)
    print("share of the moves in each room:", share)
    for moves in (5, 80):
        print(moves, "moves in a row are worth", round(worth_of_batch(chain, share, moves), 1), "independent ones")

    crew, rng = Crew(Tables(P, R, 3, limit=4), seed=1), np.random.default_rng(0)
    states, actions, rewards, terminated, truncated, real = rollout(crew, lambda s: rng.integers(4, size=len(s)), 8)
    print("rooms of three robots, time goes down\n", states)
    print("real moves\n", real.astype(int))

    # the rollout of the text: robot 1 goes on, robot 2 falls down the stairs, robot 3 is stopped by the clock
    values = np.array([[2, 4, 6], [4, 6, 8], [6, 9, 2], [8, 2, 4]])
    rewards = np.array([[-1, -1, -1], [-1, -10, -1], [-1, 0, 0]])
    ended = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], bool)
    stopped = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]], bool)
    print("returns of the example\n", n_step_returns(rewards, values, ended, stopped, 0.5))

    make = lambda n: gym.make_vec("CartPole-v1", num_envs=n)
    _, _, runs = a2c(make(16), 20_000, seed=0, lr=0.01)
    print("CartPole, 16 robots, 20 000 moves: first 20 runs", runs[:20, 1].mean().round(), "moves long, last 20", runs[-20:, 1].mean().round())
    _, _, late = a3c(make, 2000, workers=4, seed=0)
    print("four workers without waiting:", len(late), "updates, each missed", round(np.mean(late), 2), "others on average")
