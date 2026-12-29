"""The code of chapter 42, in the order of the text. Needs NumPy and PyTorch. Logs and networks come from chapter 41.

    python scratch.py            # runs every example, under 20 seconds

Chapter 45 loads learn and careful_driver from here.
"""
import copy as copying
import runpy
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy, smooth_l1_loss

before = runpy.run_path(str(Path(__file__).parent / "../41-offline/scratch.py"))
Grid, MAP, MOVES, tables, POINTS, GAMMA, EXPERT_WAY = (before[k] for k in "Grid MAP MOVES tables POINTS GAMMA EXPERT_WAY".split())
write_log, greedy, worth = (before[k] for k in "write_log greedy worth".split())
TORQUES, LENGTH, FAR, see, swing, network, make_data, returns, score = (
    before[k] for k in "TORQUES LENGTH FAR see swing network make_data returns score".split())


# ---------------------------------------------------------------- the flat: stay near the log
def describe(log, rooms=8):
    """For every pair: number of records, average reward, and how often it led to each room."""
    count, pay, lead = np.zeros((rooms, 4)), np.zeros((rooms, 4)), np.zeros((rooms, 4, rooms))
    for room, action, reward, to in log:
        count[room, action] += 1
        pay[room, action] += reward
        if to >= 0:
            lead[room, action, to] += 1
    n = np.maximum(count, 1)
    return count, pay / n, lead / n[:, :, None]


def stay_near(log, keep, rounds=150):
    """Q-learning on a log. Only actions count that have at least the
    share `keep` of the records of the most frequent one."""
    count, pay, lead = describe(log)
    most = count.max(axis=1, keepdims=True)
    allowed = (count > 0) & (count >= keep * most)
    value = np.zeros(len(count))
    for _ in range(rounds):
        q = np.where(allowed, pay + GAMMA * lead @ value, -np.inf)
        value = np.where(most[:, 0] > 0, q.max(axis=1), -20)
    return q


# ---------------------------------------------------------------- the flat: push down
def judge_with_penalty(P, R, policy, share, alpha):
    """The values of a policy that the first loss of CQL ends at."""
    rooms, actions = R.shape
    pay = R - alpha * (policy / share - 1)
    step = np.einsum("sat,tb->satb", P, policy)
    step = step.reshape(rooms * actions, rooms * actions)
    q = np.linalg.solve(np.eye(len(step)) - GAMMA * step, pay.ravel())
    return q.reshape(rooms, actions)


def softmax(q):
    z = np.exp(q - q.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def settle(target, share, alpha, q=None):
    """The q with q = target - alpha * (softmax(q) / share - 1) in every row, by Newton's method.
    Actions without a record get minus infinity, which is where the loss sends them."""
    tried = share > 0
    q = np.where(tried, 0.0 if q is None else np.where(tried, q, 0), -1e9)
    ratio = alpha / np.where(tried, share, np.inf)
    for _ in range(200):
        p = softmax(q)
        error = np.where(tried, q - target + ratio * p - alpha, 0)
        slope = np.eye(q.shape[1]) * (1 + ratio * p)[:, None] - (ratio * p)[:, :, None] * p[:, None]
        step = np.linalg.solve(slope, error[:, :, None])[:, :, 0]
        size = np.abs(step).max(axis=1, keepdims=True)
        q = q - step * np.minimum(1, 2 / np.maximum(size, 1e-12))
        if size.max() < 1e-11:
            break
    return np.where(tried, q, -np.inf)


def push_down(count, pay, lead, alpha, rounds=150):
    """Q-learning with the loss of CQL on the numbers of a log."""
    total = count.sum(axis=1, keepdims=True)
    share, value, q = count / np.maximum(total, 1), np.zeros(len(count)), None
    for _ in range(rounds):
        q = settle(pay + GAMMA * lead @ value, share, alpha, q)
        value = np.where(total[:, 0] > 0, q.max(axis=1), -20)
    return q


# ---------------------------------------------------------------- networks
def tried(copy, state, keep):
    """True for the actions that the driver of the log would have taken
    at least `keep` times as often as its favourite one."""
    log_chance = copy(state).log_softmax(dim=-1)
    best = log_chance.max(dim=-1, keepdim=True).values
    return (log_chance - best).exp() >= keep


def cql_term(q, action):
    """Pushes all actions down and the action of the log up."""
    taken = q.gather(-1, action)[..., 0]
    return (q.logsumexp(dim=-1) - taken).mean(dim=-1)


def learn(data, seed, keep=0.0, alpha=0.0, steps=6000, rate=0.001):
    """keep > 0 gives BCQ, alpha > 0 gives CQL, and with both at 0
    this is Q-learning. Returns the values and a copy of the driver."""
    torch.manual_seed(seed)
    net, copy = network(), network()
    old = copying.deepcopy(net)
    weights = [*net.parameters(), *copy.parameters()]
    optimiser = torch.optim.Adam(weights, lr=rate)
    x = torch.tensor(see(data["angle"], data["speed"]))
    new = torch.tensor(see(data["new_angle"], data["new_speed"]))
    action = torch.tensor(data["action"])[:, None]
    reward = torch.tensor(data["reward"]).float() / 10
    for step in range(1, steps + 1):
        rows = torch.randint(len(x), (256,))
        q = net(x[rows])
        with torch.no_grad():
            after = old(new[rows])
            after[~tried(copy, new[rows], keep)] = -torch.inf
            target = reward[rows] + FAR * after.max(dim=1).values
        loss = (smooth_l1_loss(q.gather(1, action[rows])[:, 0], target)
                + alpha * cql_term(q, action[rows])
                + cross_entropy(copy(x[rows]), action[rows, 0]))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step % 200 == 0:
            old.load_state_dict(net.state_dict())
    return net, copy


def careful_driver(net, copy, keep=0.0):
    """The allowed torque with the largest value. keep=1 is the copy."""
    def policy(angle, speed):
        state = torch.tensor(see(angle, speed))
        with torch.no_grad():
            q = net(state)
            q[~tried(copy, state, keep)] = -torch.inf
        return TORQUES[q.argmax(dim=1).numpy()]
    return policy


if __name__ == "__main__":
    torch.set_num_threads(1)
    P, F = tables(Grid(MAP))
    careless = 0.9 * EXPERT_WAY + 0.1 / 4
    best = worth(P, F, EXPERT_WAY)
    print("Points lost per run in the flat, 12 logs of 30 runs of a careless expert")
    logs = [write_log(P, F, careless, 30, np.random.default_rng([42, i])) for i in range(12)]
    for keep in (0, 0.1):
        print(f"  keep {keep}: {np.mean([best - worth(P, F, greedy(stay_near(log, keep))) for log in logs]):.2f}")
    for alpha in (0.01, 0.3):
        print(f"  alpha {alpha}: {np.mean([best - worth(P, F, greedy(push_down(*describe(log), alpha))) for log in logs]):.2f}")
    q = settle(np.array([[2.0, 5.0]]), np.array([[0.95, 0.05]]), 0.3)
    print("One room, targets 2 and 5, shares 0.95 and 0.05, alpha 0.3:", q.round(3)[0])
    data = make_data("expert", 20_000, 0)
    print(f"The log of an expert with the pendulum scores {score(data['reward'].sum() / 100):.0f}. After 300 updates:")
    for name, keep, alpha in (("Q-learning", 0, 0), ("BCQ", 0.3, 0), ("CQL", 0, 0.3)):
        net, copy = learn(data, 0, keep, alpha, 300)
        print(f"  {name}: {score(returns(careful_driver(net, copy, keep))[0]):.0f}")
