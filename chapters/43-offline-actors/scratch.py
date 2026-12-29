"""The code of chapter 43, in the order of the text. Needs NumPy and PyTorch. Logs and worlds come from chapter 41.

    python scratch.py            # runs every example, under 20 seconds

Chapter 45 loads learn and driver from here.
"""
import copy
import runpy
from pathlib import Path

import numpy as np
import torch
from torch import nn

before = runpy.run_path(str(Path(__file__).parent / "../42-caution/scratch.py"))
Grid, MAP, MOVES, tables, POINTS, GAMMA, EXPERT_WAY = (before[k] for k in "Grid MAP MOVES tables POINTS GAMMA EXPERT_WAY".split())
write_log, worth, describe, stay_near = (before[k] for k in "write_log worth describe stay_near".split())
LENGTH, FAR, see, swing, make_data, returns, score = (before[k] for k in "LENGTH FAR see swing make_data returns score".split())


# ---------------------------------------------------------------- one state
def follow_and_stay(critic, logged, trust, choices):
    """The action with the best mixture of a high value and a small distance to the logged action."""
    return choices[np.argmax(trust * critic(choices) - (choices - logged) ** 2)]


# ---------------------------------------------------------------- expectiles, and a table that never asks
def expectile(x, share, tau):
    """The point at which the pulls balance. A value above pulls with
    weight tau, one below with 1 - tau. One result for every row."""
    m = (share * x).sum(axis=-1, keepdims=True)
    for _ in range(20):              # 4 are enough for four actions
        pull = share * np.where(x > m, tau, 1 - tau)
        m = (pull * x).sum(-1, keepdims=True) / pull.sum(-1, keepdims=True)
    return m[..., 0]


def implicit(log, tau, rounds=150):
    """Q-learning on a log with an expectile in place of the maximum."""
    count, pay, lead = describe(log)
    total = count.sum(axis=1)
    share = count / np.maximum(total, 1)[:, None]
    share[total == 0] = 1 / share.shape[1]
    value = np.zeros(len(count))
    for _ in range(rounds):
        q = pay + GAMMA * lead @ value
        value = np.where(total > 0, expectile(q, share, tau), -20)
    return q, value, share


def weighted_copy(q, value, share, beta):
    """The driver, with more weight on actions that are better than usual."""
    weight = share * np.exp(beta * (q - value[:, None]))
    return weight / weight.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- networks
def network(inputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))


def act(actor, x):
    """An action between -1 and 1. The torque is twice as large."""
    return torch.tanh(actor(x))


def judge(critic, x, action):
    return critic(torch.cat([x, action], dim=-1))


def expectile_loss(gap, tau):
    return torch.where(gap > 0, tau, 1 - tau) * gap ** 2


def learn(data, way, strength=1.0, tau=0.7, seed=0, steps=6000,
          rate=0.001):
    """way is "copy", "td3", "td3+bc", "awac" or "iql". Returns the
    actor, two critics and the values of states (only for iql)."""
    torch.manual_seed(seed)
    nets = actor, one, two, value = [network(n) for n in (3, 4, 4, 3)]
    old_actor, old_one, old_two, _ = copy.deepcopy(nets)
    slow = torch.optim.Adam(actor.parameters(), lr=rate)
    judges = [*one.parameters(), *two.parameters(), *value.parameters()]
    fast = torch.optim.Adam(judges, lr=rate)
    x = torch.tensor(see(data["angle"], data["speed"]))
    new = torch.tensor(see(data["new_angle"], data["new_speed"]))
    action = torch.tensor(data["torque"]).float()[:, None] / 2
    reward = torch.tensor(data["reward"]).float()[:, None] / 10
    lower = lambda x, a: torch.minimum(judge(old_one, x, a),
                                       judge(old_two, x, a))
    for step in range(steps):
        rows = torch.randint(len(x), (256,))
        noise = (0.2 * torch.randn(256, 1)).clamp(-0.5, 0.5)
        s, a, after = x[rows], action[rows], new[rows]
        # the critics
        with torch.no_grad():
            if way == "iql":
                worth_after = value(after)
            else:
                b = (act(old_actor, after) + noise).clamp(-1, 1)
                worth_after = lower(after, b)
            target = reward[rows] + FAR * worth_after
            logged = lower(s, a)
        loss = ((judge(one, s, a) - target) ** 2).mean()
        loss = loss + ((judge(two, s, a) - target) ** 2).mean()
        if way == "iql":
            loss = loss + expectile_loss(logged - value(s), tau).mean()
        fast.zero_grad()
        loss.backward()
        fast.step()
        # the actor
        own = act(actor, s)
        if way in ("awac", "iql"):
            with torch.no_grad():
                usual = value(s) if way == "iql" else lower(s, own)
                better = logged - usual
                weight = (strength * better).exp().clamp(max=100)
            loss = (weight * (own - a) ** 2).mean()
        else:
            q = judge(one, s, own)
            trust = strength / q.abs().mean().detach()
            loss = 0 if way == "copy" else -(trust * q).mean()
            if way != "td3":
                loss = loss + ((own - a) ** 2).mean()
        slow.zero_grad()
        loss.backward()
        slow.step()
        with torch.no_grad():
            for old, net in zip((old_actor, old_one, old_two), nets):
                for p, new_p in zip(old.parameters(), net.parameters()):
                    p.lerp_(new_p, 0.005)
    return actor, one, two, value


def driver(actor):
    """The actor as a policy for returns() of chapter 41."""
    def policy(angle, speed):
        with torch.no_grad():
            return 2 * act(actor, torch.tensor(see(angle, speed)))[:, 0].double().numpy()
    return policy


if __name__ == "__main__":
    torch.set_num_threads(1)
    choices = np.linspace(-2, 2, 401)
    critic = lambda a: -(a - 2) ** 2              # its best action is 2
    print("One state, logged action 0, trust 0, 1, 4:", [round(float(follow_and_stay(critic, 0, t, choices)), 2) for t in (0, 1, 4)])
    print("Expectiles of 0 and 1 with equal shares:", [round(float(expectile(np.array([0.0, 1.0]), np.array([0.5, 0.5]), t)), 3) for t in (0.5, 0.9, 0.99)])
    P, F = tables(Grid(MAP))
    log = write_log(P, F, np.full((8, 4), 0.25), 100, np.random.default_rng(43))
    for tau in (0.5, 0.9, 0.99):
        print(f"The flat, 100 random runs, tau {tau}, b = 10: {worth(P, F, weighted_copy(*implicit(log, tau), 10)):.2f} points")
    data = make_data("medium", 20_000, 0, torques=None)
    print(f"The medium log of the pendulum scores {score(data['reward'].sum() / 100):.0f}. After only 300 updates:")
    for way, strength in (("copy", 0), ("td3+bc", 2.5), ("iql", 10)):
        print(f"  {way}: {score(returns(driver(learn(data, way, strength, steps=300, rate=0.003)[0]))[0]):.0f}")
