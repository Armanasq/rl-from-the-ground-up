"""Chapter 63: rewards that the agent gives itself for looking around.   python scratch.py"""
import runpy
from pathlib import Path

import numpy as np
import torch
from torch import nn

make_q = runpy.run_path(str(Path(__file__).parents[1] / "15-dqn/scratch.py"))["make_q"]


# ---------------------------------------------------------------- the lock
class Lock:
    """A row of doors with two buttons each. The right button opens the door, the wrong one sends the robot back to the first.
    Only the last door pays."""

    def __init__(self, doors, rng):
        self.code, self.doors, self.at = rng.integers(2, size=doors), doors, 0

    def press(self, button):
        if button != self.code[self.at]:
            self.at = 0
        elif self.at + 1 < self.doors:
            self.at += 1
        else:
            self.at = 0
            return 0, 1.0, True
        return self.at, 0.0, False


def presses_until_open(doors, rng, bonus=1.0, start=20.0, epsilon=0.0, alpha=0.5, gamma=0.95, limit=10 ** 6):
    """Q-learning in the lock. All entries of the table begin at `start`."""
    lock, q, tried = Lock(doors, rng), np.full((doors, 2), float(start)), np.zeros((doors, 2))
    at = 0
    for t in range(1, limit + 1):
        by_chance = q[at, 0] == q[at, 1] or rng.random() < epsilon
        button = int(rng.integers(2)) if by_chance else int(q[at].argmax())
        new, reward, over = lock.press(button)
        tried[at, button] += 1
        extra = bonus / np.sqrt(tried[at, button])
        target = reward + extra + (0 if over else gamma * q[new].max())
        q[at, button] += alpha * (target - q[at, button])
        at = new
        if over:
            return t
    return limit


# ---------------------------------------------------------------- counts from a density model
def pseudo_count(before, after):
    """before: the probability a model gives to x. after: the probability once the model has seen x one more time."""
    return before * (1 - after) / (after - before)


# ---------------------------------------------------------------- a floor with a television
class Floor:
    """size x size rooms without walls inside. In one room hangs a screen with `dots` dots, black or white.
    Actions: up, down, left, right, press. tv = "off": the screen is dark. "noise": it shows a new random picture at every step.
    "remote": it shows a new picture when the robot presses the button in that room."""
    MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]

    def __init__(self, learners, size=6, screen=(1, 1), dots=16, tv="off", rng=None):
        self.n, self.size, self.screen, self.dots, self.tv, self.rng = learners, size, screen[0] * size + screen[1], dots, tv, rng
        self.room = np.zeros(learners, int)
        self.picture = self.new_picture()

    def new_picture(self):
        return self.rng.integers(2, size=(self.n, self.dots)).astype(np.float32)

    def step(self, action):
        row, column = self.room // self.size, self.room % self.size
        step = np.array(self.MOVES)[action]
        change = np.full(self.n, self.tv == "noise") | ((self.tv == "remote") & (action == 4) & (self.room == self.screen))
        self.room = np.clip(row + step[:, 0], 0, self.size - 1) * self.size + np.clip(column + step[:, 1], 0, self.size - 1)
        self.picture = np.where(change[:, None], self.new_picture(), self.picture)
        return self.see()

    def see(self):
        """One place per room, then the dots, which are 0 unless the robot is in front of the screen."""
        out = np.zeros((self.n, self.size ** 2 + self.dots), np.float32)
        out[np.arange(self.n), self.room] = 1
        if self.tv != "off":
            out[:, self.size ** 2:] = self.picture * (self.room == self.screen)[:, None]
        return out


# ---------------------------------------------------------------- many small networks side by side, one for each learner
class Nets(nn.Module):
    def __init__(self, learners, *sizes):
        super().__init__()
        self.w = nn.ParameterList(nn.Parameter(torch.randn(learners, a, b) / a ** 0.5) for a, b in zip(sizes, sizes[1:]))
        self.b = nn.ParameterList(nn.Parameter(torch.zeros(learners, 1, b)) for b in sizes[1:])

    def forward(self, x):
        """x: (learners, inputs)"""
        x = x[:, None]
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            if i + 1 < len(self.w):
                x = torch.relu(x)
        return x[:, 0]


# ---------------------------------------------------------------- four ways to be curious. Each gives one bonus per learner and learns from the step
class Counts:
    """1 / sqrt(how often this observation was seen)."""

    def __init__(self, learners, inputs):
        self.seen = [{} for _ in range(learners)]

    def __call__(self, x, action, x_new):
        out = np.zeros(len(x))
        for i, seen in enumerate(self.seen):
            key = x_new[i].tobytes()
            seen[key] = seen.get(key, 0) + 1
            out[i] = seen[key] ** -0.5
        return out


class Learned:
    """A bonus that is a prediction error. The networks take one step of Adam on every step of the robot."""

    def __init__(self, learners, inputs, lr=1e-3):
        self.build(learners, inputs)
        self.optimiser = torch.optim.Adam([p for net in self.trained for p in net.parameters()], lr=lr)

    def __call__(self, x, action, x_new):
        a = torch.from_numpy(np.eye(5, dtype=np.float32)[action])
        error, loss = self.errors(torch.from_numpy(x), a, torch.from_numpy(x_new))
        self.optimiser.zero_grad()
        loss.sum().backward()
        self.optimiser.step()
        return error.detach().numpy()


class Forward(Learned):
    """How wrong was the prediction of the next observation?"""

    def build(self, n, inputs):
        self.model = Nets(n, inputs + 5, 64, inputs)
        self.trained = [self.model]

    def errors(self, x, a, x_new):
        error = ((self.model(torch.cat([x, a], 1)) - x_new) ** 2).sum(1)
        return error, error


class ICM(Learned):
    """The same with features that are trained to tell which action was taken."""
    joint = False

    def build(self, n, inputs, features=16):
        self.features, self.inverse = Nets(n, inputs, features), Nets(n, 2 * features, 32, 5)
        self.model = Nets(n, features + 5, 64, features)
        self.trained = [self.features, self.inverse, self.model]

    def errors(self, x, a, x_new):
        f, f_new = self.features(x), self.features(x_new)
        which = nn.functional.cross_entropy(self.inverse(torch.cat([f, f_new], 1)), a.argmax(1), reduction="none")
        if not self.joint:                                           # the prediction does not change the features
            f, f_new = f.detach(), f_new.detach()
        error = (self.model(torch.cat([f, a], 1)) - f_new) ** 2
        return error.mean(1), 0.8 * which + 0.2 * error.sum(1) / 2


class JointICM(ICM):
    """One loss for everything, as in equation 7 of the paper. The features are also trained to be easy to predict."""
    joint = True


class RND(Learned):
    """How well does one network imitate another one that was drawn at random and never changes?"""

    def build(self, n, inputs, outputs=16):
        self.target, self.model = Nets(n, inputs, 64, outputs), Nets(n, inputs, 64, 64, outputs)
        self.trained = [self.model]

    def errors(self, x, a, x_new):
        with torch.no_grad():
            goal = self.target(x_new)
        error = ((self.model(x_new) - goal) ** 2).mean(1)
        return error, error


def wander(floor, bonus, steps, rng, alpha=0.3, gamma=0.95, epsilon=0.05):
    """Q-learning on the bonus alone, with a table over the rooms. Returns the rooms at every step and the bonus."""
    n, everyone = floor.n, np.arange(floor.n)
    q, x = np.full((n, floor.size ** 2, 5), 1 / (1 - gamma)), floor.see()
    rooms, paid, scale = np.zeros((steps, n), np.int16), np.zeros((steps, n), np.float32), np.full(n, 1e-8)
    for t in range(steps):
        room = floor.room.copy()
        noise = rng.random((n, 5)) * 1e-6
        action = np.where(rng.random(n) < epsilon, rng.integers(5, size=n), (q[everyone, room] + noise).argmax(1))
        x_new = floor.step(action)
        extra = bonus(x, action, x_new) if bonus else np.zeros(n)
        paid[t], rooms[t] = extra, floor.room
        scale += (extra ** 2 - scale) / (t + 1)                      # running size of the bonus, so that all kinds have the same unit
        target = extra / np.sqrt(scale + 1e-8) + gamma * q[everyone, floor.room].max(1)
        q[everyone, room, action] += alpha * (target - q[everyone, room, action])
        x = x_new
    return rooms, paid


# ---------------------------------------------------------------- what is left of a high start in a network
def fade(seed, looks):
    """144 places on a square. Two networks are trained in the left half only: one to give the value 0, starting from 10, and one to imitate
    a random network. Returns for every number of training steps in `looks` the value and the bonus, in the left and in the right half."""
    torch.manual_seed(seed)
    line = torch.linspace(-1, 1, 12)
    x = torch.cartesian_prod(line, line)
    left = x[:, 0] < 0
    value, target, model = make_q(2, 1), make_q(2, 16), make_q(2, 16)
    with torch.no_grad():
        value[-1].bias += 10
        goal = target(x)
    optimiser, out = torch.optim.Adam([*value.parameters(), *model.parameters()], lr=1e-3), []
    for step in range(max(looks) + 1):
        v, bonus = value(x)[:, 0], ((model(x) - goal) ** 2).mean(1)
        if step in looks:
            out.append([y[side].mean().item() for y in (v, bonus) for side in (left, ~left)])
        optimiser.zero_grad()
        ((v[left] ** 2).mean() + bonus[left].mean()).backward()
        optimiser.step()
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name, how in (("no bonus, start at 0", dict(bonus=0, start=0)), ("bonus, start at 0, 0.1 by chance", dict(start=0, epsilon=0.1)), ("no bonus, start at 20", dict(bonus=0))):
        print(f"10 doors, {name}: {np.mean([presses_until_open(10, np.random.default_rng(i), **how) for i in range(20)]):.0f} presses")
    print("pseudo-count from 1/4 before and 4/9 after:", round(pseudo_count(1 / 4, 4 / 9), 3))
    print("value and bonus, left and right half, after 0 and 300 steps:", np.round(fade(0, (0, 300)), 5).tolist())
    for name, kind in (("counts", Counts), ("forward", Forward), ("RND", RND)):
        torch.manual_seed(0)
        floor = Floor(8, tv="noise", rng=np.random.default_rng(0))
        rooms, paid = wander(floor, kind(8, 52), 1000, np.random.default_rng(1))
        print(f"{name}: share of the last 500 steps at the screen {np.mean(rooms[500:] == floor.screen):.2f}")
