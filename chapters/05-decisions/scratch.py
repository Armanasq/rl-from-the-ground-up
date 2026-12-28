"""The code of chapter 05, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example and writes data/decisions.json for the page
"""
import json
from pathlib import Path

import numpy as np

MAP = ["ABCs",
       "D#Ex",
       "FGHc"]
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
SIDES = {"up": ("left", "right"), "down": ("left", "right"),
         "left": ("up", "down"), "right": ("up", "down")}
PLACE = {name: (r, c) for r, row in enumerate(MAP)
         for c, name in enumerate(row)}
ROOMS = "ABCDEFGH"


class Flat:
    """The flat as an environment: a table of what can happen, and a way to try it."""

    def __init__(self, move=-1, ends=None, slip=0.2, limit=None):
        self.move = move
        self.ends = ends or {"s": 3, "x": -10, "c": 10}
        self.slip = slip
        self.limit = limit           # moves until the clock stops the episode

    def neighbour(self, room, direction):
        r, c = PLACE[room]
        dr, dc = MOVES[direction]
        r, c = r + dr, c + dc
        inside = 0 <= r < len(MAP) and 0 <= c < len(MAP[0])
        return MAP[r][c] if inside and MAP[r][c] != "#" else room

    def table(self, room, action):
        """p(next, reward | room, action) as a dictionary."""
        one, other = SIDES[action]
        result = {}
        for direction, p in ((action, 1 - self.slip),
                             (one, self.slip / 2), (other, self.slip / 2)):
            new = self.neighbour(room, direction)
            key = new, self.ends.get(new, self.move)
            result[key] = result.get(key, 0) + p
        return result

    def reset(self, seed=None):
        """Start an episode. Returns the first observation and an info dict."""
        if seed is not None or not hasattr(self, "rng"):
            self.rng = np.random.default_rng(seed)
        self.room, self.moves = "A", 0
        return self.room, {}

    def step(self, action):
        """One move: observation, reward, terminated, truncated, info."""
        outcomes = self.table(self.room, action)
        k = self.rng.choice(len(outcomes), p=list(outcomes.values()))
        self.room, reward = list(outcomes)[k]
        self.moves += 1
        terminated = self.room in self.ends
        truncated = not terminated and self.moves == self.limit
        return self.room, reward, terminated, truncated, {}


def run(env, route, seed=None):
    """One episode with a fixed action per room."""
    room, _ = env.reset(seed)
    total, over = 0, False
    while not over:
        room, reward, terminated, truncated, _ = env.step(route[room])
        total += reward
        over = terminated or truncated
    return total, terminated


# ---------------------------------------------------------------- what follows from the table
def expected_reward(env, room, action):
    return sum(p * reward for (_, reward), p in env.table(room, action).items())


def next_room(env, room, action):
    """p(next | room, action): the rewards are summed out."""
    result = {}
    for (new, _), p in env.table(room, action).items():
        result[new] = result.get(new, 0) + p
    return result


# ---------------------------------------------------------------- the best action when k moves are left
def plan(env, moves):
    """For 1, 2, ... moves left: the best action and its expected total, per room."""
    worth = {place: 0.0 for place in PLACE}           # with no move left
    plans = []
    for _ in range(moves):
        score = {room: {action: sum(p * (reward + worth[new])
                                    for (new, reward), p in env.table(room, action).items())
                        for action in MOVES} for room in ROOMS}
        best = {room: max(score[room], key=score[room].get) for room in ROOMS}
        worth = {**worth, **{room: score[room][best[room]] for room in ROOMS}}
        plans.append((best, {room: worth[room] for room in ROOMS}))
    return plans


class Shaped(Flat):
    """Adds potential[next] - potential[room] to every reward."""

    def __init__(self, potential, **settings):
        super().__init__(**settings)
        self.potential = potential

    def table(self, room, action):
        return {(new, reward + self.potential[new] - self.potential[room]): p
                for (new, reward), p in super().table(room, action).items()}


class Bonus(Flat):
    """Pays extra every time the robot enters one room."""

    def __init__(self, room, bonus, **settings):
        super().__init__(**settings)
        self.goal, self.bonus = room, bonus

    def table(self, room, action):
        return {(new, reward + (self.bonus if new == self.goal != room else 0)): p
                for (new, reward), p in super().table(room, action).items()}


WEST = dict(zip(ROOMS, ["down", "right", "down", "down", "down", "right", "right", "right"]))
DISTANCE = {"A": 5, "B": 4, "C": 3, "D": 4, "E": 2, "F": 3, "G": 2, "H": 1, "s": 0, "x": 0, "c": 0, "#": 0}
OFFERS = [                                             # the rounds of the game: a note, and move, socket, stairs, charger, bonus for C
    ("The rewards you know from chapter 00", -1, 3, -10, 10, 0),
    ("The robot is slow, so every move now costs 3", -3, 3, -10, 10, 0),
    ("The robot should be active, so every move now earns 1", 1, 3, -10, 10, 0),
    ("Falling down the stairs is forgiven and costs nothing extra", -1, 3, 0, 10, 0),
    ("Room C is on the way, so entering it earns 3 extra", -1, 3, -10, 10, 3),
    ("The socket was improved and is now worth 8", -1, 8, -10, 10, 0),
]


def offer(move, socket, stairs, charger, bonus):
    return Bonus("C", bonus, move=move, ends={"s": socket, "x": stairs, "c": charger})


if __name__ == "__main__":
    env = Flat(limit=100)
    print("E down:", env.table("E", "down"), "expected reward", round(expected_reward(env, "E", "down"), 3))
    print(env.reset(seed=1), [env.step(WEST[env.room]) for _ in range(3)])
    totals = [run(env, WEST)[0] for _ in range(2000)]
    print("mean total of 2000 runs:", np.mean(totals))
    for k, (best, worth) in enumerate(plan(Flat(), 8), start=1):
        print(k, "left:", " ".join(best[room][0] for room in ROOMS), " A is worth", round(worth["A"], 2))
    ways = {room: {action: [[round(p, 10), new] for new, p in next_room(env, room, action).items()] for action in MOVES} for room in ROOMS}
    page = {"map": MAP, "next": ways, "offers": [dict(zip(("note", "move", "s", "x", "c", "bonus"), o)) for o in OFFERS]}
    (Path(__file__).parent / "data/decisions.json").write_text(json.dumps(page) + "\n")
