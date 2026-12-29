"""Chapter 59: finding the error in a learner that runs.   python scratch.py

program(error) gives the DQN of chapter 15 with one line changed. Every check takes such a program and returns
what it found wrong, as a sentence, or an empty string.
"""
import ast
import copy
import inspect
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn

here = Path(__file__).parent
FILE = here / "../15-dqn/scratch.py"

# ---------------------------------------------------------------- one line, right and wrong
ERRORS = {
    "no end": ("    return reward + gamma * (1 - terminated) * best",
               "    return reward + gamma * best"),
    "reward discounted": ("    return reward + gamma * (1 - terminated) * best",
                          "    return gamma * (reward + (1 - terminated) * best)"),
    "one shape too many": ("    q = net(state)[torch.arange(len(action)), action]\n    error",
                           "    q = net(state).gather(1, action[:, None])\n    error"),
    "wrong row": ("        self.next_state[i], self.terminated[i] = next_state, terminated",
                  "        self.next_state[i - 1], self.terminated[i] = next_state, terminated"),
    "few rows": ("        return self.rows(rng.integers(len(self), size=batch))",
                 "        return self.rows(rng.integers(batch, size=batch))"),
    "whole division": ("    return max(end, start + (end - start) * step / over)",
                       "    return max(end, start + (end - start) * step // over)"),
    "state too late": ("        buffer.add(state, action, reward, new, terminated)",
                       "        buffer.add(new, action, reward, new, terminated)"),
    "clock is an end": ("        buffer.add(state, action, reward, new, terminated)",
                        "        buffer.add(state, action, reward, new, terminated or truncated)"),
    "clock forgotten": ("        state = env.reset()[0] if terminated or truncated else new",
                        "        state = env.reset()[0] if terminated else new"),
    "slopes pile up": ("            optimiser.zero_grad()\n", ""),
    "wrong network": ("    optimiser = torch.optim.Adam(net.parameters(), lr=lr)",
                      "    optimiser = torch.optim.Adam(target_net.parameters(), lr=lr)"),
    "large step": ("lr=5e-4", "lr=5e-2"),
    "copy is no copy": ("    return copy.deepcopy(net)", "    return net"),
}


def load(text):
    """Run a program text and return its functions as a module."""
    module = types.ModuleType("learner")
    module.__file__ = str(FILE)
    exec(compile(text, "learner", "exec"), module.__dict__)
    return module


def program(error=None):
    text = FILE.read_text()
    if error:
        right, wrong = ERRORS[error]
        assert text.count(right) == 1, error
        text = text.replace(right, wrong)
    return load(text)


# ---------------------------------------------------------------- 1. numbers worked out by hand
class Typed(nn.Module):
    """A 'network' whose answers are typed in. The state is the number of a row."""

    def __init__(self, rows):
        super().__init__()
        self.rows = nn.Parameter(torch.tensor(rows))

    def forward(self, state):
        return self.rows[state[:, 0].long()]


def by_hand(m):
    """Two steps: 1 + 0.99 * 8 = 8.92 against 5, and an end that paid 1 against 4."""
    net, other = Typed([[5.0, 0.0], [2.0, 4.0]]), Typed([[3.0, 8.0], [1.0, 6.0]])
    rows = [torch.tensor([[0.0], [1.0]]), torch.tensor([0, 1]), torch.tensor([1.0, 1.0]), torch.tensor([[0.0], [1.0]]), torch.tensor([0.0, 1.0])]
    y = m.targets(other, *rows[2:], 0.99)
    if not np.allclose(y, [8.92, 1]):
        return f"the targets are {y[0]:.2f} and {y[1]:.2f}, by hand 8.92 and 1"
    loss = m.dqn_loss(net, other, rows, 0.99).item()
    if abs(loss - (3.92 ** 2 + 3 ** 2) / 2) > 1e-4:
        return f"the loss is {loss:.2f}, by hand (3.92² + 3²) / 2 = 12.18"
    share = [m.exploration(step) for step in (0, 10_000, 40_000)]
    if not np.allclose(share, [1, 0.525, 0.05]):
        return f"after 0, 10 000 and 40 000 moves the share of random moves is {share}, by hand 1, 0.525 and 0.05"
    return ""


# ---------------------------------------------------------------- 2. learn a few examples by heart
def by_heart(m, count=16, rounds=300):
    """Random states and random rewards, and every step is an end. A network of this size can store them all."""
    torch.manual_seed(0)
    net = m.make_q(4, 2)
    rows = [torch.randn(count, 4), torch.randint(2, (count,)), torch.randn(count), torch.randn(count, 4), torch.ones(count)]
    other, optimiser = m.make_like(net), torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(rounds):
        loss = m.dqn_loss(net, other, rows, 0.99)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    share = loss.item() / rows[2].var(correction=0).item()
    return "" if share < 0.01 else f"after {rounds} rounds on the same {count} examples the loss is still {100 * share:.0f} % of the variance of the targets"


# ---------------------------------------------------------------- 3. a world that keeps a diary
class Over(Exception):
    pass


class Diary:
    """The state is the number of the move, so no two steps are alike. Runs end after 7 moves or are cut after 5, in turn."""
    observation_space, action_space = types.SimpleNamespace(shape=(1,)), types.SimpleNamespace(n=2)

    def __init__(self):
        self.t, self.steps, self.over, self.runs = 0, [], True, 0

    def reset(self, seed=None):
        self.t, self.moves, self.over, self.runs = self.t + 1, 0, False, self.runs + 1
        return np.array([self.t], np.float32), {}

    def step(self, action):
        if self.over:
            raise Over("the run was over, and the learner went on")
        old, self.t, self.moves = self.t, self.t + 1, self.moves + 1
        terminated, truncated = self.moves == 7, self.runs % 2 == 0 and self.moves == 5
        self.over = terminated or truncated
        self.steps.append((old, action, old % 10, self.t, terminated))
        return np.array([self.t], np.float32), old % 10, terminated, truncated, {}


def diary(m):
    """Is every row that is learned from a step that was made, and is the whole memory used?"""
    world, drawn = Diary(), []

    def spy(net, target_net, rows, gamma):
        drawn.extend(zip(*(x.reshape(len(x)).tolist() for x in rows)))
        return m.dqn_loss(net, target_net, rows, gamma)
    try:
        m.train(world, 600, seed=0, memory=200, warmup=100, batch=32, loss=spy)
    except Over as problem:
        return str(problem)
    made, strange = set(world.steps), [row for row in drawn if row not in set(world.steps)]
    if strange:
        old, _, _, new, end = strange[0]
        near = next(row for row in made if row[0] == old or row[3] == new)
        return f"it learned from a step from {old:.0f} to {new:.0f}{', an end' if end else ''}. The diary has {near[0]} to {near[3]}{', an end' if near[4] else ''}"
    share = len(set(drawn)) / len(made)
    return "" if share > 0.95 else f"only {100 * share:.0f} % of the steps were ever drawn"


# ---------------------------------------------------------------- 4. do the weights move as they should?
def same(a, b):
    return all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a.parameters(), b.parameters()))


def weights(m, every=4, period=20):
    """A second learner, written here, gets the same rows. Both networks must agree at every update, and so must the copies."""
    world, found = Diary(), []
    mine = still = adam = None

    def spy(net, target_net, rows, gamma):
        nonlocal mine, still, adam
        t = len(world.steps)                                        # the number of moves so far
        if mine is None:
            mine, still = copy.deepcopy(net), copy.deepcopy(target_net)
            adam = torch.optim.Adam(mine.parameters(), lr=5e-4)     # the step size that the chapter promises
        elif (t - 1) // period != (t - 1 - every) // period:
            still = copy.deepcopy(mine)
        if not found and not same(net, mine):
            found.append(f"after move {t} the weights are not those of a plain Adam step")
        if not found and not same(target_net, still):
            found.append(f"after move {t} the target network is not the last copy")
        adam.zero_grad()
        m.dqn_loss(mine, still, rows, gamma).backward()
        adam.step()
        return m.dqn_loss(net, target_net, rows, gamma)
    try:
        m.train(world, 300, seed=0, memory=200, warmup=100, batch=32, every=every, period=period, loss=spy)
    except Over as problem:
        return str(problem)
    return found[0] if found else ""


# ---------------------------------------------------------------- 5. a world with known values
class Corridor:
    """Five rooms in a row, start in the middle. Leaving on the left pays 4, on the right 10. Cut after 8 moves."""
    observation_space, action_space = types.SimpleNamespace(shape=(5,)), types.SimpleNamespace(n=2)
    # γ = 0.9, worked out by hand: to the right 10, 9, 8.1, 7.29, 6.561 from room 5 down to room 1. Left of room 1 is the 4
    EXACT = np.array([[4, 6.561], [5.9049, 7.29], [6.561, 8.1], [7.29, 9], [8.1, 10]])

    def reset(self, seed=None):
        self.room, self.moves = 3, 0
        return self.see(), {}

    def see(self):
        return np.array([self.room == k for k in range(1, 6)], np.float32)

    def step(self, action):
        self.room, self.moves = self.room + (1 if action else -1), self.moves + 1
        reward = {0: 4, 6: 10}.get(self.room, 0)
        return self.see(), reward, self.room in (0, 6), self.moves == 8, {}


def corridor_gap(m, seed=0, steps=8000):
    """The largest error among the ten values."""
    net, _ = m.train(Corridor(), steps, seed, gamma=0.9, period=100)
    with torch.no_grad():
        return float(np.abs(net(torch.eye(5)).numpy() - Corridor.EXACT).max())


def known_world(m, seed=0, tolerance=0.1):
    gap = corridor_gap(m, seed)
    return "" if gap < tolerance else f"a value in the corridor is off by {gap:.2f}"


LADDER = {"by hand": by_hand, "by heart": by_heart, "diary": diary, "weights": weights, "known world": known_world}


def climb(m, checks=LADDER):
    """The first check that finds something, and what it says. A crash is a finding too."""
    for name, check in checks.items():
        try:
            found = check(m)
        except Exception as problem:
            found = f"{type(problem).__name__}: {problem}"
        if found:
            return name, found
    return None, ""


# ---------------------------------------------------------------- three more, written after the small changes had been tried
PROMISED = {"gamma": 0.99, "lr": 5e-4, "batch": 128, "memory": 10_000, "warmup": 1000, "every": 4, "period": 500}


def settings(m):
    """Are the numbers in the program those that the text of chapter 15 names?"""
    real = {k: v.default for k, v in inspect.signature(m.train).parameters.items()}
    return ", ".join(f"{k} is {real[k]}, promised {v}" for k, v in PROMISED.items() if real[k] != v)


def repeats(m):
    """Two runs with the same seed must agree to the last digit."""
    a, b = (m.train(Corridor(), 1200, seed=7)[0] for _ in range(2))
    return "" if all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters())) else "two runs with the same seed differ"


def obeys(m):
    """Without random moves, a network that always prefers action 1 must get action 1."""
    m.exploration = lambda step: 0
    net, world = m.make_q(1, 2), Diary()
    with torch.no_grad():
        net[-1].bias[:] = torch.tensor([0.0, 1e6])
    try:
        m.train(world, 60, seed=0, net=net)
    except NameError as problem:
        return str(problem)
    return "" if all(step[1] == 1 for step in world.steps) else "it does not do what its network prefers"


MORE = {"settings": settings, "repeats": repeats, "obeys": obeys}


# ---------------------------------------------------------------- how large may an error be?
def stay(moves, wrong, learners, rng, alpha=0.05, limit=10):
    """TD in the corridor of chapter 09, started at the right values, runs cut after 10 moves. Largest error of each learner after `moves` moves.

    The wrong learner records the cut as an end.
    """
    value = np.tile([0, 1/6, 2/6, 3/6, 4/6, 5/6, 0], (learners, 1))
    right, who = value.copy(), np.arange(learners)
    room, clock = np.full(learners, 3), np.zeros(learners, int)
    for _ in range(moves):
        new, clock = room + rng.choice([-1, 1], learners), clock + 1
        end, cut = (new == 0) | (new == 6), clock == limit
        later = np.where(end | (cut & wrong), 0, value[who, new])
        value[who, room] += alpha * ((new == 6) + later - value[who, room])
        room, clock = np.where(end | cut, 3, new), np.where(end | cut, 0, clock)
    return np.abs(value - right).max(1)


# ---------------------------------------------------------------- errors that nobody chose
SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult, ast.Mod: ast.FloorDiv,
        ast.Lt: ast.LtE, ast.Gt: ast.GtE, ast.Eq: ast.NotEq, ast.Or: ast.And}
PARTS = ("Replay", "targets", "dqn_loss", "greedy", "exploration", "train", "make_like")


def small_changes(text):
    """Every program that differs from `text` in one operator, one number or one missing statement."""
    tree = ast.parse(text)
    for part in tree.body:
        if getattr(part, "name", None) not in PARTS:
            continue
        for node in ast.walk(part):
            for field, old in ast.iter_fields(node):
                places = [(old, i) for i in range(len(old))] if isinstance(old, list) else [(node.__dict__, field)]
                for holder, key in places:
                    was = holder[key]
                    if type(was) in SWAP:
                        now = SWAP[type(was)]()
                    elif isinstance(was, ast.Constant) and type(was.value) in (int, float):
                        now = ast.Constant(was.value + 1)
                    elif isinstance(was, (ast.Assign, ast.AugAssign)) or isinstance(was, ast.Expr) and isinstance(was.value, ast.Call):
                        now = ast.Pass()
                    else:
                        continue
                    before = ast.unparse(node)
                    holder[key] = now
                    yield part.name, before, ast.unparse(node), ast.unparse(tree)
                    holder[key] = was


# ---------------------------------------------------------------- halving
def first_bad(count, works):
    """Versions 0 to count-1, the first one works and the last one does not. Returns the first that does not, and the number of tests."""
    good, bad, tests = 0, count - 1, 0
    while bad - good > 1:
        middle, tests = (good + bad) // 2, tests + 1
        if works(middle):
            good = middle
        else:
            bad = middle
    return bad, tests


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("no error planted:", climb(program()))
    for error in ERRORS:
        print(f"{error}:", *climb(program(error)))
    for moves in (100, 1000, 3000):
        right, wrong = (stay(moves, w, 1000, np.random.default_rng(0)) for w in (False, True))
        limit = np.quantile(right, 0.95)
        print(f"{moves} moves: 95 % of the right learners stay below {limit:.3f}, {100 * (wrong > limit).mean():.0f} % of the wrong ones do not")
    print("three more, on the right program:", climb(program(), MORE))
    print("the first bad version of 64:", first_bad(64, lambda version: version < 41))
