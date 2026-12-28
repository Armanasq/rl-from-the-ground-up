"""The code of chapter 07, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example and writes data/solving.json for the page
"""
import json
import runpy
from pathlib import Path

import numpy as np

flat = runpy.run_path(str(Path(__file__).parent / "../05-decisions/scratch.py"))
Flat, MOVES, MAP = flat["Flat"], flat["MOVES"], flat["MAP"]


class Grid(Flat):
    """The flat for any map. # is a wall, . a room without a letter, and s, x, c are ends."""

    def __init__(self, rows, **settings):
        super().__init__(**settings)
        self.at = {(r, c): (r, c) if mark == "." else mark
                   for r, row in enumerate(rows)
                   for c, mark in enumerate(row) if mark != "#"}
        self.place = {name: spot for spot, name in self.at.items()}
        self.rooms = [name for name in self.place if name not in self.ends]

    def neighbour(self, room, direction):
        (r, c), (dr, dc) = self.place[room], MOVES[direction]
        return self.at.get((r + dr, c + dc), room)


# ---------------------------------------------------------------- one update
def action_values(env, v, room, gamma):
    """q of all four actions, if the next room is worth what v says."""
    q = {}
    for action in MOVES:
        outcomes = env.table(room, action).items()
        q[action] = sum(p * (reward + gamma * v.get(new, 0))
                        for (new, reward), p in outcomes)
    return q


# ---------------------------------------------------------------- evaluate, improve
def evaluate(env, policy, gamma, tolerance=1e-10, limit=100_000):
    """Sweep until no value moves by more than the tolerance."""
    v = {room: 0.0 for room in env.rooms}
    for sweep in range(1, limit + 1):
        new = {}
        for room in env.rooms:
            q = action_values(env, v, room, gamma)
            new[room] = sum(p * q[a] for a, p in policy[room].items())
        change = max(abs(new[room] - v[room]) for room in env.rooms)
        v = new
        if change <= tolerance:
            break
    return v, sweep


def improve(env, policy, v, gamma):
    """The best action by v in every room. Keeps the old one if it is as good."""
    better = {}
    for room in env.rooms:
        q = action_values(env, v, room, gamma)
        best = max(q, key=q.get)
        old = max(policy[room], key=policy[room].get)
        keep = policy[room][old] == 1 and q[old] >= q[best] - 1e-9
        better[room] = {old if keep else best: 1.0}
    return better


def policy_iteration(env, policy, gamma):
    """Evaluate and improve in turn, until improving changes nothing."""
    history = []
    while True:
        v, sweeps = evaluate(env, policy, gamma)
        history.append((policy, v, sweeps))
        better = improve(env, policy, v, gamma)
        if better == policy:
            return history
        policy = better


# ---------------------------------------------------------------- both at once
def value_iteration(env, gamma, tolerance=1e-10,
                    order=None, in_place=False):
    """Sweep with the best action instead of the policy's."""
    v = {room: 0.0 for room in env.rooms}
    sweep, change = 0, np.inf
    while change > tolerance:
        sweep, change = sweep + 1, 0
        new = v if in_place else dict(v)
        for room in order or env.rooms:
            best = max(action_values(env, v, room, gamma).values())
            change = max(change, abs(best - v[room]))
            new[room] = best
        v = new
    return v, sweep


class Patrol(Grid):
    """No end: whoever reaches one is paid and carried back to A."""

    def table(self, room, action):
        result = {}
        for (new, reward), p in super().table(room, action).items():
            key = "A" if new in self.ends else new, reward
            result[key] = result.get(key, 0) + p
        return result


FLOOR = ["................",
         ".####.#####.###.",
         ".#..#.#...#.#...",
         ".#....#...#.#.#.",
         ".#..#...x.#...#.",
         ".####.#...#.###.",
         "......#####.....",
         ".###x......x###.",
         ".#c#..####..#...",
         "....x.#.....#.#."]


def uniform(env):
    return {room: {action: 0.25 for action in MOVES} for room in env.rooms}


if __name__ == "__main__":
    env = Grid(MAP)
    for policy, v, sweeps in policy_iteration(env, uniform(env), 1):
        print("".join(max(c, key=c.get)[0] if len(c) == 1 else "?" for c in policy.values()), {k: round(x, 2) for k, x in v.items()}, sweeps, "sweeps")
    for name, options in (("two arrays", {}), ("A to H", {"in_place": True}), ("H to A", {"in_place": True, "order": "HGFEDCBA"})):
        print("value iteration,", name, value_iteration(env, 1, 1e-6, **options)[1], "sweeps")
    v, sweeps = value_iteration(Grid(FLOOR), 1)
    print("floor with", len(v), "rooms:", sweeps, "sweeps, top left", round(v[0, 0], 2))
    ways = {room: {a: [[round(p, 10), new] for (new, _), p in env.table(room, a).items()] for a in MOVES} for room in env.rooms}
    page = {"map": MAP, "next": ways, "best": value_iteration(env, 1)[0], "floor": FLOOR}
    (Path(__file__).parent / "data/solving.json").write_text(json.dumps(page) + "\n")
