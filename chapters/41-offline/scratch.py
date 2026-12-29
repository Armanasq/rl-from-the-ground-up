"""The code of chapter 41, in the order of the text. Needs NumPy and PyTorch. The flat comes from chapter 40.

    python scratch.py            # runs every example, about half a minute

Chapters 42 to 44 load make_data, see, returns and score from here.
"""
import functools
import runpy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy, smooth_l1_loss

flat = runpy.run_path(str(Path(__file__).parent / "../40-motives/scratch.py"))
Grid, MAP, MOVES, tables, visits = (flat[k] for k in ("Grid", "MAP", "MOVES", "tables", "visits"))
POINTS = np.array([-1.0, 3.0, -10.0, 10.0])               # a move, the socket, the stairs, the charger
GAMMA = 0.9                                               # in the flat
WAY = "down right down down down right right right".split()    # what the expert does in the rooms A to H
EXPERT_WAY = np.eye(4)[[list(MOVES).index(move) for move in WAY]]


# ---------------------------------------------------------------- a log of the flat
def write_log(P, F, policy, runs, rng, longest=100):
    """Rows of room, action, reward and next room. The next room is -1 after an end."""
    log = []
    for _ in range(runs):
        room, steps = 0, 0
        while room >= 0 and steps < longest:
            action = rng.choice(4, p=policy[room])
            chances = np.concatenate([P[room, action], F[room, action, 1:]])
            to = rng.choice(len(chances), p=chances)
            ended = to >= len(P)
            log.append((room, action, POINTS[to - len(P) + 1] if ended else -1.0,
                        -1 if ended else to))
            room, steps = -1 if ended else to, steps + 1
    return log


def learn_from_log(log, start, rooms=8, rounds=300):
    """Q-learning that goes through the same log again and again."""
    q = np.full((rooms, 4), float(start))
    room, action, reward, to = (np.array(x) for x in zip(*log))
    count = np.zeros_like(q)
    np.add.at(count, (room, action), 1)
    for _ in range(rounds):
        target = reward + GAMMA * np.where(to >= 0, q[to].max(axis=1), 0)
        total = np.zeros_like(q)
        np.add.at(total, (room, action), target)
        q = np.where(count > 0, total / np.maximum(count, 1), q)
    return q, count


def greedy(q):
    return np.eye(q.shape[1])[q.argmax(axis=1)]


def go_on(P, F, log, start, runs, rng):
    """The same learner may now drive. Its runs go into the log."""
    log = list(log)
    for _ in range(runs):
        q, _ = learn_from_log(log, start, rounds=100)
        log += write_log(P, F, greedy(q), 1, rng)
    return learn_from_log(log, start)[0]


def worth(P, F, policy):
    """The true discounted points of a policy from room A."""
    return float(np.einsum("sa,sak,k", visits(P, policy, GAMMA), F, POINTS))


# ---------------------------------------------------------------- a pendulum with a weak motor
TORQUES = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
LENGTH, FAR = 200, 0.97                                   # steps of a run, discount factor


def swing(angle, speed, torque):
    """One step of Gymnasium's Pendulum-v1 for many pendulums. Angle 0 is upright."""
    torque = np.clip(torque, -2, 2)
    off = (angle + np.pi) % (2 * np.pi) - np.pi
    reward = -(off ** 2 + 0.1 * speed ** 2 + 0.001 * torque ** 2)
    speed = np.clip(speed + (15 * np.sin(angle) + 3 * torque) * 0.05, -8, 8)
    return angle + speed * 0.05, speed, reward


def see(angle, speed):
    """What a network gets to see."""
    return np.stack([np.cos(angle), np.sin(angle), speed / 8], axis=-1).astype(np.float32)


# ---------------------------------------------------------------- an expert that knows the equations
def between(V, angle, speed):
    """The value between the points of the table, by linear interpolation. The angle goes round."""
    x = (angle + np.pi) % (2 * np.pi) / (2 * np.pi) * len(V)
    y = (speed + 8) / 16 * (V.shape[1] - 1)
    i, j = np.floor(x).astype(int) % len(V), np.minimum(y.astype(int), V.shape[1] - 2)
    x, y, up = x - np.floor(x), y - j, (i + 1) % len(V)
    return ((1 - x) * ((1 - y) * V[i, j] + y * V[i, j + 1])
            + x * ((1 - y) * V[up, j] + y * V[up, j + 1]))


def ahead(V, angle, speed, torques):
    """Reward plus discounted value, for every torque."""
    new, fast, reward = swing(angle[..., None], speed[..., None], torques)
    return reward + FAR * between(V, new, fast)


@functools.lru_cache(None)
def plan(steps, torques=tuple(TORQUES)):
    """Value iteration on a table of 120 angles and 81 speeds, that many steps ahead."""
    angle, speed = np.meshgrid(np.linspace(-np.pi, np.pi, 121)[:-1], np.linspace(-8, 8, 81),
                               indexing="ij")
    V = np.zeros_like(angle)
    for _ in range(steps):
        V = ahead(V, angle, speed, np.array(torques)).max(axis=2)
    return V


# ---------------------------------------------------------------- logs of four qualities
AHEAD = {"medium": 7, "expert": 300}                      # how far the driver of the log looks ahead


def make_data(quality, steps, seed, torques=TORQUES, careless=0.05):
    """A log of a "random", "medium" or "expert" driver. "mixed" is half
    medium and half expert. A share `careless` of the choices is random.
    With torques=None the torque is any number from -2 to 2, and the
    careful choices get noise with a standard deviation of 0.2."""
    if quality == "mixed":
        half = steps // LENGTH // 2 * LENGTH
        more = (torques, careless)
        one = make_data("medium", half, seed, *more)
        two = make_data("expert", steps - half, seed + 1, *more)
        two["run"] += one["run"].max() + 1
        return {k: np.concatenate([one[k], two[k]]) for k in one}
    rng, runs = np.random.default_rng(seed), steps // LENGTH
    smooth = torques is None
    choices = np.linspace(-2, 2, 21) if smooth else np.array(torques)
    angle = rng.uniform(-np.pi, np.pi, runs)
    speed = rng.uniform(-1, 1, runs)
    rows = []
    for t in range(LENGTH + 1):         # one more, for the next action
        action = rng.integers(len(choices), size=runs)
        if quality != "random":
            V = plan(AHEAD[quality], tuple(choices))
            best = ahead(V, angle, speed, choices).argmax(axis=1)
            action = np.where(rng.random(runs) < careless, action, best)
        torque = choices[action]
        if smooth and quality == "random":
            torque = rng.uniform(-2, 2, runs)
        elif smooth:
            torque = np.clip(torque + rng.normal(0, 0.2, runs), -2, 2)
        new, fast, reward = swing(angle, speed, torque)
        rows.append(dict(
            angle=angle, speed=speed, action=action, torque=torque,
            reward=reward, new_angle=new, new_speed=fast,
            last=np.full(runs, t == LENGTH - 1), run=np.arange(runs)))
        angle, speed = new, fast
    data = {k: np.stack([row[k] for row in rows], 1) for k in rows[0]}
    for k in ("action", "torque"):
        data["next_" + k] = np.roll(data[k], -1, axis=1)
    return {k: v[:, :LENGTH].ravel() for k, v in data.items()}


# ---------------------------------------------------------------- how good is a policy
RANDOM, EXPERT = -1227.0, -146.0                          # average returns, measured in validate.py


def returns(policy, runs=100, seed=7):
    """Total and discounted reward of runs. policy(angle, speed) gives torques."""
    rng = np.random.default_rng(seed)
    angle, speed = rng.uniform(-np.pi, np.pi, runs), rng.uniform(-1, 1, runs)
    total, discounted = np.zeros(runs), np.zeros(runs)
    for t in range(LENGTH):
        angle, speed, reward = swing(angle, speed, policy(angle, speed))
        total += reward
        discounted += FAR ** t * reward
    return total, discounted


def score(total):
    """0 for a random driver, 100 for the expert."""
    return 100 * (np.mean(total) - RANDOM) / (EXPERT - RANDOM)


# ---------------------------------------------------------------- learning from the log alone
def network(outputs=len(TORQUES)):
    return nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                         nn.Linear(64, outputs))


def driver(net):
    """The policy that takes the torque with the largest output."""
    def policy(angle, speed):
        with torch.no_grad():
            return TORQUES[net(torch.tensor(see(angle, speed))).argmax(dim=1).numpy()]
    return policy


def learn(data, target, seed, steps=6000, watch=None):
    """target is "max" for Q-learning, "next" for the action that the
    driver took next, or "copy"."""
    torch.manual_seed(seed)
    net, old = network(), network()
    old.load_state_dict(net.state_dict())
    optimiser = torch.optim.Adam(net.parameters(), lr=0.001)
    x = torch.tensor(see(data["angle"], data["speed"]))
    new = torch.tensor(see(data["new_angle"], data["new_speed"]))
    action = torch.tensor(data["action"])[:, None]
    after = torch.tensor(data["next_action"])[:, None]
    reward = torch.tensor(data["reward"]).float()[:, None] / 10
    for step in range(1, steps + 1):
        rows = torch.randint(len(x), (256,))
        out = net(x[rows])
        if target == "copy":
            loss = cross_entropy(out, action[rows, 0])
        else:
            with torch.no_grad():
                q = old(new[rows])
                best = q.max(dim=1, keepdim=True).values
                q = best if target == "max" else q.gather(1, after[rows])
            loss = smooth_l1_loss(out.gather(1, action[rows]),
                                  reward[rows] + FAR * q)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step % 200 == 0:
            old.load_state_dict(net.state_dict())
        if watch and step % 500 == 0:
            watch(step, net)
    return net


def promise(net, runs=100, seed=7):
    """The value that the network gives to the starts of the test runs."""
    rng = np.random.default_rng(seed)
    angle, speed = rng.uniform(-np.pi, np.pi, runs), rng.uniform(-1, 1, runs)
    with torch.no_grad():
        return 10 * float(net(torch.tensor(see(angle, speed))).max(dim=1).values.mean())


if __name__ == "__main__":
    torch.set_num_threads(1)
    P, F = tables(Grid(MAP))
    rng = np.random.default_rng(41)
    log = write_log(P, F, EXPERT_WAY, 200, rng)
    print(f"The expert of the flat gets {worth(P, F, EXPERT_WAY):.2f} points. Its log has {len(log)} steps.")
    for start in (-20, 0, 20):
        q, count = learn_from_log(log, start)
        print(f"  {(count == 0).sum()} untried pairs start at {start}: promised {q[0].max():.2f} points,"
              f" gets {worth(P, F, greedy(q)):.2f}")
    print(f"  after 60 runs of its own: {worth(P, F, greedy(go_on(P, F, log, 20, 60, rng))):.2f}")
    for quality in ("random", "expert"):
        data = make_data(quality, 20_000, 0)
        print(f"The {quality} log of the pendulum scores {score(data['reward'].sum() / 100):.0f}.")
        for target in ("max", "copy"):
            net = learn(data, target, 0, 2000)
            print(f"  learned with {target}: {score(returns(driver(net))[0]):.0f}")
