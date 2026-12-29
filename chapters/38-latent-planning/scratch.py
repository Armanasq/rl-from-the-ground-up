"""Chapter 38: short plans with a value at their end.   python scratch.py

Part 1, tables: new[s, a] is the next state, reward[s, a] what the move pays.
Part 2, networks: several robots learn side by side, arrays have the shape (robots, rows, numbers).
"""
import copy
import runpy
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).parent
models = runpy.run_path(str(here / "../34-models/scratch.py"))
dreams = runpy.run_path(str(here / "../37-dreams/scratch.py"))
layers, take_step = dreams["layers"], dreams["take_step"]


# ---------------------------------------------------------------- plans in a table
def promises(new, reward, value, length, gamma):
    """What the best plan of this length promises after each first move, if value[s] is added at its end."""
    for _ in range(length - 1):
        value = (reward + gamma * value[new]).max(1)
    return reward + gamma * value[new]


def worth(new, reward, move, gamma):
    """The value of always making move[s] in state s."""
    s = np.arange(len(new))
    follow = np.eye(len(new))[new[s, move]]
    return np.linalg.solve(np.eye(len(new)) - gamma * follow, reward[s, move])


def solve(new, reward, gamma):
    value = np.zeros(len(new))
    while True:
        better = (reward + gamma * value[new]).max(1)
        if np.abs(better - value).max() < 1e-12:
            return better
        value = better


def row(rooms=13, small=2, large=10):
    """Rooms 0 to 12 in a row, and a last state for "over". Moves: left, stay, right. The small socket is in room 0, the charger in room 12."""
    over = rooms
    new = np.stack([np.arange(rooms) - 1, np.arange(rooms), np.arange(rooms) + 1], 1)
    reward = np.zeros((rooms + 1, 3))
    reward[1, 0], reward[rooms - 2, 2] = small, large
    new = np.vstack([new, [[over] * 3]])
    new[[0, rooms - 1]] = over
    return new, reward


# ---------------------------------------------------------------- plans for the pendulum with a value at the end
def imagine_on(model, reward, value, state, plans, gamma):
    """imagine() of chapter 34 with a discount and with the value of the last state."""
    states, total = np.repeat(state[None], len(plans), axis=0), np.zeros(len(plans))
    for t in range(plans.shape[1]):
        total += gamma ** t * reward(states, plans[:, t])
        states = model(states, plans[:, t])
    return total + gamma ** plans.shape[1] * value(states)


class Grid:
    """A function of angle and spin that is known on a grid. Between the points it is a weighted average of four corners."""

    def __init__(self, angles=241, spins=161):
        self.angles, self.spins = np.linspace(-np.pi, np.pi, angles), np.linspace(-8, 8, spins)
        self.points = np.stack(np.meshgrid(self.angles, self.spins, indexing="ij"), -1).reshape(-1, 2)
        self.value = np.zeros(len(self.points))

    def corners(self, state):
        shape = len(self.angles), len(self.spins)
        place = [(models["wrap"](state[..., 0]) + np.pi) / (2 * np.pi) * (shape[0] - 1), (state[..., 1] + 8) / 16 * (shape[1] - 1)]
        low = [np.clip(p.astype(int), 0, n - 2) for p, n in zip(place, shape)]
        u, v = (p - i for p, i in zip(place, low))
        first = low[0] * shape[1] + low[1]
        return np.stack([first, first + 1, first + shape[1], first + shape[1] + 1]), np.stack([(1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v])

    def __call__(self, state):
        rows, weights = self.corners(state)
        return (self.value[rows] * weights).sum(0)


def best_value(model, gamma, torques=9, **size):
    """Value iteration for the pendulum on a grid."""
    grid = Grid(**size)
    choices = np.linspace(-2, 2, torques)
    paid = np.stack([models["pendulum_reward"](grid.points, np.full((len(grid.points), 1), a)) for a in choices])
    rows, weights = grid.corners(np.stack([model(grid.points, np.full((len(grid.points), 1), a)) for a in choices]))
    while True:
        better = (paid + gamma * (grid.value[rows] * weights).sum(0)).max(0)
        change, grid.value = np.abs(better - grid.value).max(), better
        if change < 1e-5:
            return grid


# ---------------------------------------------------------------- a model that only has to be good for planning
class Latent(torch.nn.Module):
    """The five networks of TD-MPC. None of them paints the observation."""

    def __init__(self, robots, inputs=3, size=32, actions=1, width=64):
        super().__init__()
        self.robots = robots
        self.look = layers(robots, inputs, size, width)              # observation -> z
        self.step = layers(robots, size + actions, size, width)      # z, action -> next z
        self.pay = layers(robots, size + actions, 1, width)          # z, action -> reward
        self.q = torch.nn.ModuleList([layers(robots, size + actions, 1, width) for _ in range(2)])      # z, action -> all that follows
        self.act = layers(robots, size, actions, width)              # z -> a good action

    def encode(self, x):
        return squash(self.look(x))

    def next(self, z, a):
        return squash(self.step(torch.cat([z, a], -1)))

    def reward(self, z, a):
        return self.pay(torch.cat([z, a], -1))[..., 0]

    def values(self, z, a):
        return torch.stack([net(torch.cat([z, a], -1))[..., 0] for net in self.q])

    def policy(self, z):
        return torch.tanh(self.act(z))


def squash(z):
    """Groups of eight numbers that are positive and add up to 1, so that z can neither explode nor shrink to nothing."""
    return torch.softmax(z.unflatten(-1, (-1, 8)), -1).flatten(-2)


def latent_loss(model, slow, x, actions, rewards, gamma, fade=0.5, consistency=20.0):
    """x holds observations in a row, (robots, rows, length + 1, numbers). The model looks at the first and imagines the others."""
    rows, length = actions.shape[1:3]
    flat = lambda v: v.flatten(1, 2)                                 # all steps of all rows below each other
    a, r, later = flat(actions), flat(rewards), flat(x[:, :, 1:])
    with torch.no_grad():
        real = slow.encode(later)
        target = r + gamma * slow.values(real, model.policy(model.encode(later))).min(0)[0]
    path = [model.encode(x[:, :, 0])]
    for t in range(length):
        path.append(model.next(path[-1], actions[:, :, t]))
    z, imagined = flat(torch.stack(path[:-1], 2)), flat(torch.stack(path[1:], 2))
    errors = (model.reward(z, a) - r) ** 2
    errors = errors + ((model.values(z, a) - target) ** 2).sum(0)
    errors = errors + consistency * ((imagined - real) ** 2).sum(-1)
    weight = fade ** torch.arange(length).repeat(rows)               # late steps count less
    return (weight * errors).mean(), z.detach(), weight


def policy_loss(model, z, weight):
    """The policy climbs the Q-values, as in chapter 28. The small price on its raw output keeps it away from the flat ends of tanh."""
    raw = model.act(z)
    climb = model.values(z, torch.tanh(raw)).min(0)[0]
    return (weight * (0.001 * raw[..., 0] ** 2 - climb)).mean()


@torch.no_grad()
def plan(model, x, mean, gamma, use_value=True, rounds=4, count=200, guided=20, keep=20, sharp=1.0):
    """Draw plans, weigh the best, draw again around them. mean has the shape (robots, 1, moves)."""
    length = mean.shape[-1]
    first = model.encode(x)
    z, own = first.expand(-1, guided, -1), []
    for _ in range(length):                                          # some plans come from the policy
        own.append((model.policy(z) + 0.1 * torch.randn(len(x), guided, 1)).clamp(-1, 1))
        z = model.next(z, own[-1])
    own, spread = torch.cat(own, -1), torch.ones_like(mean)
    for _ in range(rounds):
        plans = torch.cat([(mean + spread * torch.randn(len(x), count, length)).clamp(-1, 1), own], 1)
        z, total = first.expand(-1, plans.shape[1], -1), 0
        for t in range(length):
            total = total + gamma ** t * model.reward(z, plans[..., t:t + 1])
            z = model.next(z, plans[..., t:t + 1])
        if use_value:
            total = total + gamma ** length * model.values(z, model.policy(z)).min(0)[0]
        best, rows = total.topk(keep)
        weight = torch.softmax(sharp * (best - best[:, :1]), -1)[..., None]
        chosen = plans.gather(1, rows[..., None].expand(-1, -1, length))
        mean = (weight * chosen).sum(1, keepdim=True)
        spread = (weight * (chosen - mean) ** 2).sum(1, keepdim=True).sqrt().clamp(min=0.05)
    return mean


# ---------------------------------------------------------------- the pendulum of chapter 34, learned by several robots
def observe(state):
    """What the robots measure: sine and cosine of the angle, and the spin."""
    x = np.concatenate([np.sin(state[..., :1]), np.cos(state[..., :1]), state[..., 1:] / 8], -1)
    return torch.tensor(x, dtype=torch.float32)


def make_run(model, how, length, gamma, noise, start, moves=200, world=models["pendulum"]):
    """One run of every robot. how: "random", "policy", "plan" or "plan without value". Returns observations, actions, rewards."""
    state, mean, out = np.tile(np.asarray(start, float), (model.robots, 1)), torch.zeros(model.robots, 1, length), []
    for _ in range(moves):
        x = observe(state)[:, None]
        if how == "random":
            a = 2 * torch.rand(model.robots, 1, 1) - 1
        elif how == "policy":
            with torch.no_grad():
                a = model.policy(model.encode(x))
        else:
            mean = plan(model, x, mean, gamma, use_value=how == "plan")
            a = mean[..., :1]
            mean = torch.cat([mean[..., 1:], torch.zeros_like(a)], -1)      # the rest is a good start for the next plan
        a = (a + noise * torch.randn_like(a)).clamp(-1, 1)
        torque = 2 * a[:, 0].numpy().astype(float)
        out.append((x[:, 0], a[:, 0], torch.tensor(models["pendulum_reward"](state, torque), dtype=torch.float32)))
        state = world(state, torque)
    x, a, r = (torch.stack(v, 1) for v in zip(*out))
    return torch.cat([x, observe(state)[:, None]], 1), a, r                  # (robots, moves (+ 1), numbers)


def swing(robots, runs, seed, how="plan", length=5, gamma=0.97, updates=200, batch=64, lr=1e-3, noise=0.2, watcher=None):
    """The first run is random. Then learn from all runs so far, make a new run, and again."""
    torch.manual_seed(seed)
    model = Latent(robots)
    slow = copy.deepcopy(model)
    policy_weights = list(model.act.parameters())
    rest = [w for name, w in model.named_parameters() if not name.startswith("act")]
    steps, policy_step = torch.optim.Adam(rest, lr=lr), torch.optim.Adam(policy_weights, lr=lr)
    start, record = models["HANGING"], []
    me = torch.arange(robots)[:, None, None]
    for n in range(runs + 1):
        record.append(make_run(model, how if n else "random", length, gamma, noise, start))
        x, a, r = (torch.stack(v) for v in zip(*record))                   # (runs, robots, moves, ...)
        for _ in range(updates * (5 if n == 0 else 1)):
            which = torch.randint(len(record), (robots, batch, 1))
            when = torch.randint(a.shape[2] - length + 1, (robots, batch, 1)) + torch.arange(length + 1)
            pieces = x[which, me, when], a[which, me, when[..., :-1]], r[which, me, when[..., :-1]] / 8
            loss, *states = latent_loss(model, slow, *pieces, gamma)
            take_step(steps, loss)
            take_step(policy_step, policy_loss(model, *states))
            with torch.no_grad():
                for old, new in zip(slow.parameters(), model.parameters()):
                    old.lerp_(new, 0.02)
        if watcher:
            watcher(n, model, record)
    return model, record


if __name__ == "__main__":
    torch.set_num_threads(1)
    new, reward = row()
    value = solve(new, reward, 0.9)
    print("room 3 is worth", value[3].round(2), "and the best plans of 3 moves promise", promises(new, reward, 0 * value, 3, 0.9)[3].round(2), "for left, stay, right")
    print("one move and the right value promise", promises(new, reward, value, 1, 0.9)[3].round(2))

    grid = best_value(models["pendulum"], 0.97, angles=121, spins=81)
    for name, end in (("no value", lambda states: np.zeros(len(states))), ("the value of the grid", grid)):
        rng, state, mean, total = np.random.default_rng(0), models["HANGING"], np.zeros((5, 1)), 0
        for _ in range(200):
            score = lambda plans: imagine_on(models["pendulum"], models["pendulum_reward"], end, state, plans, 0.97)
            mean = models["cem"](score, 5, 1, 2, rng, start=mean)
            total += models["pendulum_reward"](state[None], mean[:1])[0]
            state = models["pendulum"](state, mean[0])
            mean = np.concatenate([mean[1:], np.zeros((1, 1))])
        print("pendulum, true physics, plans of 5 moves and", name, "at the end: return", total.round())

    report = lambda n, model, record: print("  run", n, "return", record[-1][2].sum(1).round().tolist())
    print("two robots begin to learn everything (about 8 runs of 200 updates are needed)")
    swing(2, 1, 0, updates=30, watcher=report)
