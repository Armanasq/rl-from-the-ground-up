"""The code of chapter 21, in the order of the text. Needs NumPy, PyTorch and Gymnasium.

    python scratch.py            # runs every example

Worlds are the arrays P and R of chapter 20. The first half learns tables of preferences, the second half a network.
"""
import runpy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

twenty = runpy.run_path(str(Path(__file__).parent / "../20-policies/scratch.py"))
flat, softmax, log_slope, run, values = (twenty[name] for name in ("flat", "softmax", "log_slope", "run", "values"))


# ---------------------------------------------------------------- two sockets
def two_sockets(pay, baseline, alpha, tries, learners, rng):
    """Learners that choose between two sockets. baseline(p) gives the number to subtract, p is the share of the second socket."""
    h, path = np.zeros((learners, 2)), []
    for _ in range(tries + 1):
        p = softmax(h)
        path.append(p[:, 1])
        a = (rng.random(learners) < p[:, 1]).astype(int)
        h = h + alpha * (np.take(pay, a) - baseline(p[:, 1]))[:, None] * (np.eye(2)[a] - p)
    return np.array(path)


# ---------------------------------------------------------------- from a run to a slope
def returns_to_go(rewards, gamma=1):
    """For every step, the discounted rewards after its action."""
    later, result = 0, []
    for reward in reversed(rewards):
        later = reward + gamma * later
        result.append(later)
    return result[::-1]


def slope(steps, policy, weights):
    """The slope of the log-probabilities, one weight per step."""
    result = np.zeros_like(policy)
    for (s, a, _), weight in zip(steps, weights):
        result[s] += weight * log_slope(policy[s], a)
    return result


def reinforce(P, R, runs, alpha, rng, beta=0.0):
    """One update per run. With beta > 0 a table b of average returns is learned on the side and subtracted."""
    h, b = np.zeros(P.shape[:2]), np.zeros(len(P))
    for _ in range(runs):
        policy = softmax(h)
        steps = run(P, R, policy, rng)
        back = returns_to_go([reward for _, _, reward in steps])
        weights = [G - b[s] for (s, _, _), G in zip(steps, back)]
        h += alpha * slope(steps, policy, weights)
        for (s, _, _), G in zip(steps, back):
            b[s] += beta * (G - b[s])
    return h, b


# ---------------------------------------------------------------- many runs at once
def many_runs(P, R, policy, n, rng, limit=1000):
    """n runs side by side, as arrays [time, run]: state, action, reward, and whether the run was still going.

    policy is one table for all runs, or one table per run with shape [run, state, action].
    """
    policy = np.broadcast_to(policy, (n, *policy.shape[-2:]))
    likely, worlds, each = policy.cumsum(axis=2), P.cumsum(axis=2), np.arange(n)
    s, rows = np.zeros(n, int), []
    going = np.ones(n, bool)
    while going.any() and len(rows) < limit:
        here = np.where(going, s, 0)
        a = (rng.random((n, 1)) > likely[each, here, :-1]).sum(axis=1)
        new = (rng.random((n, 1)) > worlds[here, a, :-1]).sum(axis=1)
        rows.append((here, a, np.where(going, R[here, a, new], 0), going))
        s, going = new, going & (new < len(P))
    return [np.array(column) for column in zip(*rows)]


def slopes(state, action, going, weight, policy):
    """What slope() does, for every run: an array [run, state, action]."""
    n = state.shape[1]
    policy = np.broadcast_to(policy, (n, *policy.shape[-2:]))
    result = np.zeros(policy.shape)
    weight = np.where(going, weight, 0)
    for s, a, w in zip(state, action, weight):
        result[np.arange(n), s, a] += w
        result[np.arange(n), s] -= w[:, None] * policy[np.arange(n), s]
    return result


def to_go(reward, gamma=1):
    """returns_to_go() for arrays [time, run]."""
    back = np.zeros_like(reward)
    later = 0
    for t in reversed(range(len(reward))):
        back[t] = later = reward[t] + gamma * later
    return back


def worth(P, R, policy, limit=300):
    """The value of the first state for runs of at most `limit` moves. policy may be a whole stack of tables.

    The linear equations of chapter 07 give nonsense for a policy that practically never gets to an end. This does not.
    """
    n = len(P)
    chain, pays = np.einsum("...sa,san->...sn", policy, P[:, :, :n]), np.einsum("...sa,sa->...s", policy, (P * R).sum(axis=2))
    v = np.zeros_like(pays)
    for _ in range(limit):
        v = pays + np.einsum("...sn,...n->...s", chain, v)
    return v[..., 0]


def classroom(P, R, learners, runs, alpha, rng, use="to go", beta=0.0, limit=300):
    """reinforce() for many learners side by side. Returns, for every tenth run, the policies and the moves used so far, and how many runs were cut at the limit."""
    h, b, each = np.zeros((learners, *P.shape[:2])), np.zeros((learners, len(P))), np.arange(learners)
    path, used, moves, cut = [], [], np.zeros(learners, int), 0
    for k in range(runs + 1):
        policy = softmax(h)
        if k % 10 == 0:
            path.append(policy)
            used.append(moves)
        state, action, reward, going = many_runs(P, R, policy, learners, rng, limit)
        moves = moves + going.sum(axis=0)
        cut += int((going[-1] & (len(going) == limit)).sum())
        back = to_go(reward)
        weight = back[:1] if use == "whole" else back - b[each, state]
        h = h + alpha * slopes(state, action, going, np.broadcast_to(weight, back.shape), policy)
        for s, G, on in zip(state, back, going):
            b[each[on], s[on]] += beta * (G - b[each, s])[on]
    return np.array(path), np.array(used), cut


# ---------------------------------------------------------------- the same with a network
def make_net(inputs, outputs, hidden=64):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, outputs))


def play(env, net, rng):
    """One run. Returns its states, actions and rewards."""
    states, actions, rewards = [], [], []
    state, _ = env.reset(seed=int(rng.integers(2 ** 31)))
    over = False
    while not over:
        with torch.no_grad():
            p = torch.softmax(net(torch.from_numpy(state)), 0).numpy()
        action = int((rng.random() > p.cumsum()[:-1]).sum())
        states.append(state)
        actions.append(action)
        state, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        over = terminated or truncated
    return torch.from_numpy(np.array(states)), torch.tensor(actions), rewards


def policy_loss(net, states, actions, weights):
    """Its slope is minus our estimate. Its value has no meaning."""
    logs = torch.log_softmax(net(states), 1)
    chosen = logs[torch.arange(len(actions)), actions]
    return -(weights * chosen).sum()


def train(env, moves, seed, baseline="value", lr=1e-3, gamma=0.99):
    """REINFORCE, one update per run, until `moves` moves are used. Returns the policy, the baseline and the length of every run."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    inputs = env.observation_space.shape[0]
    net, critic = make_net(inputs, int(env.action_space.n)), make_net(inputs, 1)
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    critic_optimiser = torch.optim.Adam(critic.parameters(), lr=lr)
    average, lengths = 0.0, []
    while sum(lengths) < moves:
        states, actions, rewards = play(env, net, rng)
        back = torch.tensor(returns_to_go(rewards, gamma), dtype=torch.float32)
        if baseline == "none":
            weights = back
        elif baseline == "average":
            weights = back - average
        elif baseline == "value":
            weights = back - critic(states)[:, 0].detach()
        elif baseline == "within run":                       # popular, but its average is not the slope
            weights = (back - back.mean()) / (back.std() + 1e-8)
        optimiser.zero_grad()
        policy_loss(net, states, actions, weights).backward()
        optimiser.step()
        average += 0.1 * (back.mean().item() - average)
        if baseline == "value":
            critic_optimiser.zero_grad()
            ((critic(states)[:, 0] - back) ** 2).mean().backward()
            critic_optimiser.step()
        lengths.append(len(rewards))
    return net, critic, lengths


if __name__ == "__main__":
    torch.set_num_threads(1)
    rng = np.random.default_rng(21)
    np.set_printoptions(precision=2, suppress=True)
    for b in (0, 10.5):
        path = two_sockets([10, 11], lambda p: b, 0.1, 200, 200, rng)
        print(f"two sockets, baseline {b}: {np.mean(path[-1] < 0.5):.0%} of 200 learners prefer the worse one")
    print("rewards -1, -1, 10 to go:", returns_to_go([-1, -1, 10]))

    P, R = flat()
    even = np.full((8, 4), 0.25)
    exact = twenty["gradient"](P, R, even, 1)
    v, _ = values(P, R, even, 1)
    state, action, reward, going = many_runs(P, R, even, 5000, rng)
    back = to_go(reward)
    for name, weight in (("whole return", np.broadcast_to(back[0], back.shape)), ("return to go", back), ("minus v", back - v[state])):
        x = slopes(state, action, going, weight, even)
        noise = ((x - exact) ** 2).sum(axis=(1, 2)).mean()
        print(f"{name}: right in A {x[:, 0, 3].mean():.2f} (exact {exact[0, 3]:.2f}), noise as large as the slope after {noise / (exact ** 2).sum():.0f} runs")

    h, b = reinforce(P, R, 300, 0.01, rng, beta=0.1)
    print("after 300 runs of learning, A is worth", values(P, R, softmax(h), 1)[0][0].round(2), "and the table says", b[0].round(2))

    env = gym.make("CartPole-v1")
    _, _, lengths = train(env, 12_000, seed=0, lr=0.01)
    print("CartPole, lengths of the first and the last five runs:", lengths[:5], lengths[-5:])
