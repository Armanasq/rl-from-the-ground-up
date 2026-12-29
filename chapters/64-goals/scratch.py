"""Chapter 64: one learner for every goal.   python scratch.py"""
import math
import runpy
from pathlib import Path

import numpy as np
import torch
from torch import nn

fifteen = runpy.run_path(str(Path(__file__).parent / "../15-dqn/scratch.py"))
make_q, make_like = fifteen["make_q"], fifteen["make_like"]
GAMMA = 0.98


# ---------------------------------------------------------------- the switches
def flip(state, action):
    """state: (runs, n) of 0 and 1. Action i turns switch i."""
    new = state.copy()
    new[np.arange(len(state)), action] = 1 - new[np.arange(len(state)), action]
    return new


def pay(state, goal):
    """0 when the state after the step is the goal, otherwise -1."""
    return np.where((state == goal).all(1), 0.0, -1.0)


def exact_q(state, goal, action):
    """d switches differ from the goal. The right switch leaves d - 1 more steps, a wrong one d + 1. Each step before the last costs 1."""
    right = state[np.arange(len(state)), action] != goal[np.arange(len(state)), action]
    left = (state != goal).sum(1) + np.where(right, -1, 1)
    return -(1 - GAMMA ** left) / (1 - GAMMA)


def both(state, goal):
    return torch.from_numpy(np.concatenate([state, goal], 1).astype(np.float32))


# ---------------------------------------------------------------- runs and lessons
def play(net, n, runs, epsilon, rng):
    """`runs` runs of n steps. Returns states (n + 1, runs, n), actions (n, runs) and goals (runs, n)."""
    state, goal = rng.integers(2, size=(runs, n)), rng.integers(2, size=(runs, n))
    states, actions = [state], []
    for _ in range(n):
        with torch.no_grad():
            action = net(both(state, goal)).argmax(1).numpy()
        action = np.where(rng.random(runs) < epsilon, rng.integers(n, size=runs), action)
        state = flip(state, action)
        states.append(state)
        actions.append(action)
    return np.array(states), np.array(actions), goal


def draw(states, actions, goals, batch, relabel, rng):
    """Some steps of old runs. A share `relabel` of them gets a new goal: a state that the same run reached later."""
    T, runs = actions.shape
    t, i = rng.integers(T, size=batch), rng.integers(runs, size=batch)
    later = rng.integers(t, T) + 1
    goal = np.where((rng.random(batch) < relabel)[:, None], states[later, i], goals[i])
    return states[t, i], actions[t, i], states[t + 1, i], goal


def train(n, relabel, rounds, seed, runs=16, batch=128, updates=8, lr=1e-3, epsilon=0.2, look=None):
    """DQN with the goal as a second input. relabel = 0.8 is hindsight experience replay with four new goals for each old one."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_q(2 * n, n, hidden=128)
    target_net, memory = make_like(net), []
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    for r in range(rounds):
        if look:
            look(r, net)
        memory.append(play(net, n, runs, epsilon, rng))
        if r % 10 == 0:
            target_net.load_state_dict(net.state_dict())
            old = [np.concatenate(z, axis) for z, axis in zip(zip(*memory), (1, 1, 0))]
        for _ in range(updates):
            state, action, new, goal = draw(*old, batch, relabel, rng)
            reward = torch.from_numpy(pay(new, goal)).float()
            with torch.no_grad():
                target = reward + GAMMA * (reward < 0) * target_net(both(new, goal)).max(1).values
            q = net(both(state, goal))[torch.arange(batch), torch.from_numpy(action)]
            loss = ((target - q) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    if look:
        look(rounds, net)
    return net


def success(net, n, runs, seed):
    """Share of the runs in which the greedy policy meets the goal within n steps."""
    states, _, goal = play(net, n, runs, 0, np.random.default_rng(seed))
    return float((states == goal).all(2).any(0).mean())


def by_chance(n):
    """The same share for random actions. Only the number of wrong switches matters: a random press makes it one smaller with chance d / n."""
    d = np.arange(n + 1)
    p = np.array([math.comb(n, k) for k in d]) / 2.0 ** n
    met = p[0]
    p[0] = 0
    for _ in range(n):
        p = np.append(p[1:] * d[1:] / n, 0) + np.append(0, p[:-1] * (1 - d[:-1] / n))
        met += p[0]
        p[0] = 0
    return met


# ---------------------------------------------------------------- a gamble in hindsight
def learn_gamble(p, steps, new_goals, runs, rng, gamma=0.9):
    """From the start, action 0 leads to the goal with chance p and else into a hole. Action 1 is a sure way of `steps` steps.
    Tabular Q-learning, every entry is the average of its targets. Returns the values of both actions for the goal."""
    GOAL, HOLE = steps, steps + 1                               # places 0 (start), 1 ... steps - 1 on the sure way, goal, hole
    q, seen = np.zeros((steps + 2, 2, steps + 2)), np.zeros((steps + 2, 2, steps + 2))
    for _ in range(runs):
        action = int(rng.integers(2))
        way = [0, GOAL if rng.random() < p else HOLE] if action == 0 else list(range(steps + 1))
        for t in range(len(way) - 1):
            now, new, a = way[t], way[t + 1], action if t == 0 else 1
            later = way[t + 1:]
            for goal in [GOAL] + [later[rng.integers(len(later))] for _ in range(new_goals)]:
                target = 1.0 if new == goal else gamma * q[new, 1, goal]
                seen[now, a, goal] += 1
                q[now, a, goal] += (target - q[now, a, goal]) / seen[now, a, goal]
    return q[0, 0, GOAL], q[0, 1, GOAL]


# ---------------------------------------------------------------- a classifier that turns out to be a value
def corridor_runs(rooms, runs, length, rng):
    """Random steps to the left and right in a row of rooms. Returns the rooms (length + 1, runs) and the actions (length, runs)."""
    room = rng.integers(rooms, size=runs)
    seen, did = [room], rng.integers(2, size=(length, runs))
    for a in did:
        room = np.clip(room + 2 * a - 1, 0, rooms - 1)
        seen.append(room)
    return np.array(seen), did


def contrast(rooms, steps, seed, gamma=0.8, batch=512, size=16, lr=1e-2):
    """Learn f(room, action, goal) = phi(room, action) . psi(goal) so that a sigmoid of f says whether the goal is a room that
    came later in the same run, or a later room of another run."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    seen, did = corridor_runs(rooms, 2000, 100, rng)
    phi, psi = torch.nn.Embedding(2 * rooms, size), torch.nn.Embedding(rooms, size)
    optimiser = torch.optim.Adam([*phi.parameters(), *psi.parameters()], lr=lr)
    for step in range(steps):
        for group in optimiser.param_groups:
            group["lr"] = lr * (1 - step / steps)
        t, i = rng.integers(50, size=batch), rng.integers(2000, size=batch)
        later = np.minimum(t + rng.geometric(1 - gamma, size=batch), 100)
        left = phi(torch.from_numpy(2 * seen[t, i] + did[t, i]))
        same, other = psi(torch.from_numpy(seen[later, i])), psi(torch.from_numpy(rng.permutation(seen[later, i])))
        loss = nn.functional.softplus(-(left * same).sum(1)).mean() + nn.functional.softplus((left * other).sum(1)).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        return (phi.weight @ psi.weight.T).numpy().reshape(rooms, 2, rooms)


# ---------------------------------------------------------------- a far goal and a noisy value
def wrong_way(distance, error, subgoal=None):
    """On a line, a policy compares V(one step nearer) with V(one step farther), and V is wrong by `error` times its size.
    Chance of a step in the wrong direction. With a subgoal, the same V first picks a place `subgoal` steps away, then the step."""
    def flat(d):
        return 0.5 * (1 + math.erf(-1 / (error * (d * d + 1) ** 0.5)))
    if subgoal is None:
        return flat(distance)
    high, low = flat(distance / subgoal), flat(subgoal)
    return high * (1 - low) + low * (1 - high)


if __name__ == "__main__":
    torch.set_num_threads(1)
    n = 8
    print(f"{n} switches, share of goals met: by chance {by_chance(n):.3f},", ", ".join(f"{name} {success(train(n, share, 100, 0), n, 1000, 1):.3f}" for name, share in (("DQN", 0), ("with hindsight", 0.8))))
    print("gamble with 0.7 against a sure way worth 0.9:", {k: np.round(learn_gamble(0.7, 2, k, 4000, np.random.default_rng(0)), 3).tolist() for k in (0, 4)})
    f = contrast(8, 2000, 0)
    print("rooms where the classifier walks towards the goal:", all(f[s, int(g > s), g] > f[s, int(g < s), g] for s in range(8) for g in range(8) if s != g))
    print("steps in the wrong direction, goal 50 away, values wrong by 10 %:", round(wrong_way(50, 0.1), 3), "and with a subgoal after 7 steps", round(wrong_way(50, 0.1, 7), 3))
