"""The code of chapter 22, in the order of the text. Needs NumPy, PyTorch and Gymnasium.

    python scratch.py            # runs every example

Worlds are the arrays P and R of chapter 20. Networks and the loss of the policy come from chapter 21.
"""
import runpy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

one = runpy.run_path(str(Path(__file__).parent / "../21-reinforce/scratch.py"))
twenty = one["twenty"]
flat, softmax, log_slope, values, gradient = (twenty[name] for name in ("flat", "softmax", "log_slope", "values", "gradient"))
make_net, policy_loss = one["make_net"], one["policy_loss"]


# ---------------------------------------------------------------- one learner, one move at a time
def actor_critic(P, R, moves, alpha, beta, rng, gamma=1, bonus=0.0):
    """After every move the critic judges it, the actor follows the judgement, and the critic corrects itself."""
    h, V = np.zeros(P.shape[:2]), np.zeros(P.shape[2])            # V has a place for the ends too, and they stay 0
    s = 0
    for _ in range(moves):
        p = softmax(h[s])
        a = rng.choice(len(p), p=p)
        new = rng.choice(len(V), p=P[s, a])
        error = R[s, a, new] + gamma * V[new] - V[s]
        push = error * log_slope(p, a) + bonus * entropy_slope(p)
        h[s] += alpha * push
        V[s] += beta * error
        s = new if new < len(P) else 0
    return h, V


def entropy(p):
    return -(p * np.log(p)).sum(axis=-1)


def entropy_slope(p):
    """The slope of the entropy with respect to the preferences."""
    return -p * (np.log(p) + entropy(p)[..., None])


def side_by_side(P, R, learners, moves, alpha, beta, rng, gamma=1, bonus=0.0, h=None, every=100):
    """actor_critic() for many learners at once. Returns policies and critics before every `every`-th move."""
    each = np.arange(learners)
    h = np.zeros((learners, *P.shape[:2])) if h is None else np.repeat(h[None], learners, axis=0)
    V, s, path = np.zeros((learners, P.shape[2])), np.zeros(learners, int), []
    worlds = P.cumsum(axis=2)
    for k in range(moves + 1):
        if k % every == 0:
            path.append((softmax(h), V[:, :len(P)].copy()))
        p = softmax(h[each, s])
        a = (rng.random((learners, 1)) > p.cumsum(axis=1)[:, :-1]).sum(axis=1)
        new = (rng.random((learners, 1)) > worlds[s, a, :-1]).sum(axis=1)
        error = R[s, a, new] + gamma * V[each, new] - V[each, s]
        push = error[:, None] * (np.eye(P.shape[1])[a] - p)
        h[each, s] += alpha * (push + bonus * entropy_slope(p) if bonus else push)
        V[each, s] += beta * error
        s = np.where(new < len(P), new, 0)
    return [np.array(x) for x in zip(*path)]


# ---------------------------------------------------------------- with networks
def play(env, net, rng):
    """One run. Returns all states with the last one, the actions, the rewards, and whether the run really ended."""
    states, actions, rewards = [], [], []
    state, _ = env.reset(seed=int(rng.integers(2 ** 31)))
    terminated = truncated = False
    while not (terminated or truncated):
        with torch.no_grad():
            p = torch.softmax(net(torch.from_numpy(state)), 0).numpy()
        action = int((rng.random() > p.cumsum()[:-1]).sum())
        states.append(state)
        actions.append(action)
        state, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
    return torch.from_numpy(np.array([*states, state])), torch.tensor(actions), torch.tensor(rewards, dtype=torch.float32), terminated


def targets(critic, states, rewards, terminated, gamma):
    """The reward plus the value of the next state, for every step."""
    with torch.no_grad():
        after = critic(states[1:])[:, 0]
    if terminated:                          # nothing follows a real end
        after[-1] = 0
    return rewards + gamma * after


def train(env, moves, seed, lr=0.01, critic_lr=0.01, gamma=0.99, bonus=0.0, one_step=True):
    """One update of actor and critic per run. With one_step=False the returns of the runs take the place of the targets."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    inputs = env.observation_space.shape[0]
    actor, critic = make_net(inputs, int(env.action_space.n)), make_net(inputs, 1)
    actor_optimiser = torch.optim.Adam(actor.parameters(), lr=lr)
    critic_optimiser = torch.optim.Adam(critic.parameters(), lr=critic_lr)
    lengths = []
    while sum(lengths) < moves:
        states, actions, rewards, terminated = play(env, actor, rng)
        if one_step:
            target = targets(critic, states, rewards, terminated, gamma)
        else:
            with torch.no_grad():
                last = 0.0 if terminated else critic(states[-1:]).item()
            target = torch.tensor(one["returns_to_go"]([*rewards.tolist(), last], gamma)[:-1])
        value = critic(states[:-1])[:, 0]

        logs = torch.log_softmax(actor(states[:-1]), 1)
        loss = policy_loss(actor, states[:-1], actions, target - value.detach()) + bonus * (logs.exp() * logs).sum()
        actor_optimiser.zero_grad()
        loss.backward()
        actor_optimiser.step()
        critic_optimiser.zero_grad()
        ((value - target) ** 2).mean().backward()
        critic_optimiser.step()
        lengths.append(len(actions))
    return actor, critic, lengths


if __name__ == "__main__":
    P, R = flat()
    rng = np.random.default_rng(0)
    h, V = actor_critic(P, R, 6000, 0.1, 0.3, rng)
    print("flat, 6000 moves: value of A", round(float(one["worth"](P, R, softmax(h))), 2), "and the critic says", round(float(V[0]), 2))
    print("entropy of an even choice of four", round(float(entropy(np.full(4, 0.25))), 2), "slope with 0.97, 0.01, 0.01, 0.01", entropy_slope(np.array([0.97, 0.01, 0.01, 0.01])).round(3))
    _, _, lengths = train(gym.make("CartPole-v1"), 6000, seed=0)
    print("CartPole, 6000 moves: first ten runs", round(sum(lengths[:10]) / 10), "moves long, last ten", round(sum(lengths[-10:]) / 10))
