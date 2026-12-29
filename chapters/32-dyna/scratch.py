"""The code of chapter 32, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example, about 10 seconds, and writes data/halls.json for the page
"""
import heapq
import json
import random
import runpy
from collections import defaultdict
from pathlib import Path

import numpy as np

here = Path(__file__).parent
seven = runpy.run_path(str(here / "../07-solving/scratch.py"))
MOVES, ACTIONS = seven["MOVES"], list(seven["MOVES"])


# ---------------------------------------------------------------- a hall without chance
class Hall:
    """Rows of text: # is a wall, S the start, G the goal. Only the goal pays, 1 point. The floor is not slippery."""

    def __init__(self, rows):
        self.build(rows)
        self.start = next(cell for cell, mark in self.marks.items() if mark == "S")

    def build(self, rows):
        """Also used to move walls while a learner is at work."""
        self.marks = {(r, c): mark for r, row in enumerate(rows) for c, mark in enumerate(row)}
        self.cells = [cell for cell, mark in self.marks.items() if mark in ".S"]

    def reset(self, seed=None):
        self.cell = self.start
        return self.cell, {}

    def look(self, cell, action):
        """Where the action leads from this cell, and what it pays."""
        dr, dc = MOVES[action]
        new = cell[0] + dr, cell[1] + dc
        if self.marks.get(new, "#") == "#":
            new = cell
        over = self.marks[new] == "G"
        return new, int(over), over

    def step(self, action):
        self.cell, reward, over = self.look(self.cell, action)
        return self.cell, reward, over, False, {}


HALL = [".......#G",
        "..#....#.",
        "S.#....#.",
        "..#......",
        ".....#...",
        "........."]


# ---------------------------------------------------------------- the notebook
class Notebook:
    """What followed each move that was tried, with counts.

    At every new entry the old counts of the move are multiplied by keep:
    1 remembers everything, 0 only the last result.
    """

    def __init__(self, keep=1):
        self.keep, self.page, self.pairs = keep, {}, []

    def write(self, state, action, reward, new, terminated):
        if (state, action) not in self.page:
            self.pairs.append((state, action))
        old = self.page.get((state, action), {})
        line = {result: count * self.keep
                for result, count in old.items() if count * self.keep > 0.01}
        result = reward, new, terminated
        line[result] = line.get(result, 0) + 1
        self.page[state, action] = line

    def recall(self, rng):
        """A random move from the past, and one of its results."""
        state, action = rng.choice(self.pairs)
        line = self.page[state, action]
        if len(line) == 1:
            outcome, = line
        else:
            outcome, = rng.choices(list(line), line.values())
        return state, action, *outcome


# ---------------------------------------------------------------- learn from a move, real or remembered
def table():
    return defaultdict(lambda: [0.0] * len(ACTIONS))


def learn(q, state, action, reward, new, terminated, alpha, gamma):
    target = reward + (0 if terminated else gamma * max(q[new]))
    q[state][action] += alpha * (target - q[state][action])


def choose(row, epsilon, rng):
    if rng.random() < epsilon:
        return rng.randrange(len(row))
    top = max(row)
    return rng.choice([a for a, value in enumerate(row) if value == top])


def dyna_q(env, moves, n, alpha, epsilon, gamma, rng, keep=1, watch=None):
    """Q-learning, with n remembered moves after every real one."""
    q, book = table(), Notebook(keep)
    memory = random.Random(rng.random())             # a dice of its own, so that n does not change the first run
    state, _ = env.reset()
    for t in range(moves):
        action = choose(q[state], epsilon, rng)
        new, reward, terminated, _, _ = env.step(ACTIONS[action])
        learn(q, state, action, reward, new, terminated, alpha, gamma)
        book.write(state, action, reward, new, terminated)
        for _ in range(n):
            learn(q, *book.recall(memory), alpha, gamma)
        state = env.reset()[0] if terminated else new
        if watch and watch(t + 1, q, book, terminated):
            break
    return q, book


def route(env, q):
    """The moves of the greedy robot from the start, or None if it does not arrive."""
    cell, seen = env.start, set()
    while cell not in seen:
        seen.add(cell)
        cell, _, over = env.look(cell, ACTIONS[q[cell].index(max(q[cell]))])
        if over:
            return len(seen)


# ---------------------------------------------------------------- the best that a notebook allows
def expected(q, line, gamma):
    """The average target of a move, over all results in the notebook."""
    total = sum(line.values())
    return sum(count * (reward + (0 if terminated else gamma * max(q[new])))
               for (reward, new, terminated), count in line.items()) / total


def solve(book, gamma, tolerance=1e-10):
    """Value iteration in the world of the notebook. Moves that were never tried stay at 0."""
    q, change = table(), 1
    while change > tolerance:
        change = 0
        for (state, action), line in book.page.items():
            value = expected(q, line, gamma)
            change = max(change, abs(value - q[state][action]))
            q[state][action] = value
    return q


# ---------------------------------------------------------------- worlds that change
OPEN_RIGHT, OPEN_LEFT, OPEN_BOTH = (["........G", ".........", ".........", wall, ".........", "...S....."]
                                    for wall in ("########.", ".########", ".#######."))


def change(env, when, rows):
    """A watcher that moves the walls after some moves, and counts the goals."""
    goals = []

    def watch(t, q, book, terminated):
        goals.append(goals[-1] + terminated if goals else int(terminated))
        if t == when:
            env.build(rows)
    return watch, goals


# ---------------------------------------------------------------- a bonus for what was not tried for long
def dyna_q_plus(env, moves, n, alpha, epsilon, gamma, rng, kappa, untried=True, watch=None):
    """Dyna-Q with a bonus on old pages. Remembers only the last result of a move."""
    q, book, last = table(), Notebook(keep=0), {}
    memory = random.Random(rng.random())
    state, _ = env.reset()
    for t in range(1, moves + 1):
        if untried and (state, 0) not in book.page:
            for action in range(len(ACTIONS)):
                book.write(state, action, 0, state, False)       # a guess: nothing happens
                last[state, action] = 0
        action = choose(q[state], epsilon, rng)
        new, reward, terminated, _, _ = env.step(ACTIONS[action])
        learn(q, state, action, reward, new, terminated, alpha, gamma)
        book.write(state, action, reward, new, terminated)
        last[state, action] = t
        for _ in range(n):
            s, a, r, s_new, over = book.recall(memory)
            bonus = kappa * (t - last[s, a]) ** 0.5
            learn(q, s, a, r + bonus, s_new, over, alpha, gamma)
        state = env.reset()[0] if terminated else new
        if watch and watch(t, q, book, terminated):
            break
    return q, book


# ---------------------------------------------------------------- the most urgent move first
class Sweeper:
    """Prioritised sweeping. The model is a dictionary of moves, each with its results and their counts."""

    def __init__(self, page, gamma, threshold):
        self.page, self.gamma, self.threshold = page, gamma, threshold
        self.q, self.queue, self.urgent = table(), [], {}
        self.before = defaultdict(set)                           # which moves lead to a state
        self.checks = 0
        for pair in page:
            self.note(pair)

    def note(self, pair):
        """Call this for every new or changed line of the model."""
        for _, new, terminated in self.page[pair]:
            if not terminated:
                self.before[new].add(pair)
        self.check(pair)

    def check(self, pair):
        """Put a move into the queue if an update would change it."""
        state, action = pair
        change = abs(expected(self.q, self.page[pair], self.gamma) - self.q[state][action])
        self.checks += 1
        if change > self.threshold and change > self.urgent.get(pair, 0):
            self.urgent[pair] = change
            heapq.heappush(self.queue, (-change, pair))

    def sweep(self, updates):
        """At most this many updates. Returns how many were needed."""
        done = 0
        while self.queue and done < updates:
            change, pair = heapq.heappop(self.queue)
            if self.urgent.get(pair) != -change:                 # an old entry, a higher one was served before
                continue
            del self.urgent[pair]
            state, action = pair
            line = self.page[pair]
            self.q[state][action] = expected(self.q, line, self.gamma)
            done += 1
            for earlier in self.before[state]:
                self.check(earlier)
        return done


def slippery_page(env):
    """A flat or floor of chapter 07 as a complete model, with probabilities for counts."""
    return {(room, a): {(reward, new, new in env.ends): p for (new, reward), p in env.table(room, action).items()}
            for room in env.rooms for a, action in enumerate(ACTIONS)}


# ---------------------------------------------------------------- the walk that the page's game replays
SMALL = ["S..#.G", ".#.#..", ".#....", "......"]
WALK = "left right down right down down down left right right up right up up right".split()

if __name__ == "__main__":
    hall = Hall(SMALL)
    q, cell = table(), hall.start
    for action in WALK:
        new, reward, over = hall.look(cell, action)
        learn(q, cell, ACTIONS.index(action), reward, new, over, 1, 0.95)
        cell = new
    print("after the walk:", {cell: row for cell, row in q.items() if any(row)})

    hall = Hall(HALL)
    for n in (0, 5, 50):
        found = []
        dyna_q(hall, 20_000, n, 1, 0.1, 0.95, random.Random(3), watch=lambda t, q, book, over: found.append(t) or (route(hall, q) or 99) <= 16)
        print(n, "remembered moves per real one: a short way is known after", len(found), "real moves and", len(found) * (n + 1), "updates")

    for name, before, after, when, n in (("the way is blocked", OPEN_RIGHT, OPEN_LEFT, 1000, 10), ("a shortcut opens", OPEN_LEFT, OPEN_BOTH, 3000, 50)):
        for kappa in (None, 0.001):
            hall = Hall(before)
            watch, goals = change(hall, when, after)
            if kappa is None:
                dyna_q(hall, 2 * when + 1000, n, 1, 0.1, 0.95, random.Random(1), keep=0, watch=watch)
            else:
                dyna_q_plus(hall, 2 * when + 1000, n, 1, 0.1, 0.95, random.Random(1), kappa, watch=watch)
            print(name, "Dyna-Q+" if kappa else "Dyna-Q", goals[when - 1], "goals before,", goals[-1] - goals[when - 1], "after the change")

    floor = seven["Grid"](seven["FLOOR"])
    sweeper = Sweeper(slippery_page(floor), 0.95, 1e-3)
    print("floor:", sweeper.sweep(10 ** 6), "updates, value of the corner", round(max(sweeper.q[0, 0]), 3), "value iteration", round(seven["value_iteration"](floor, 0.95)[0][0, 0], 3))

    page = {"small": SMALL, "walk": WALK, "hall": HALL, "right": OPEN_RIGHT, "left": OPEN_LEFT, "both": OPEN_BOTH}
    (here / "data/halls.json").write_text(json.dumps(page) + "\n")
