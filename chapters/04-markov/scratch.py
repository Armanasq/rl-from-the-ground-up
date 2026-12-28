"""The code of chapter 04, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example and writes data/chain.json for the page
"""
import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- the world of chapter 00, unchanged
MAP = ["ABCs",
       "D#Ex",
       "FGHc"]
ENDS = {"s": 3, "x": -10, "c": 10}   # entering one ends the episode
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
PLACE = {name: (r, c) for r, row in enumerate(MAP)
         for c, name in enumerate(row)}
ROOMS = "ABCDEFGH"


def step(room, action):
    """One move: the next room, the reward, whether the episode ended."""
    r, c = PLACE[room]
    dr, dc = MOVES[action]
    r, c = r + dr, c + dc
    inside = 0 <= r < len(MAP) and 0 <= c < len(MAP[0])
    if not inside or MAP[r][c] == "#":
        return room, -1, False       # bumped: stay, and pay for it
    new = MAP[r][c]
    if new in ENDS:
        return new, ENDS[new], True
    return new, -1, False


# ---------------------------------------------------------------- wheels that slip
SIDES = {"up": ("left", "right"), "down": ("left", "right"),
         "left": ("up", "down"), "right": ("up", "down")}


def wheels(action, slip=0.2):
    """Where the robot really goes: {direction: probability}."""
    one, other = SIDES[action]
    return {action: 1 - slip, one: slip / 2, other: slip / 2}


def answers(room, action):
    """All answers of the world to one action: {answer: probability}."""
    result = {}
    for direction, p in wheels(action).items():
        answer = step(room, direction)
        result[answer] = result.get(answer, 0) + p
    return result


NORTH = {"A": "right", "B": "right", "C": "down", "D": "down",
         "E": "down", "F": "right", "G": "right", "H": "right"}
WEST = {**NORTH, "A": "down"}


# ---------------------------------------------------------------- a route becomes a matrix
PLACES = "ABCDEFGHsxc"               # eight rooms, then the three ends


def transition_matrix(route):
    """P[i, j]: the probability of going from i to j in one move."""
    P = np.zeros((11, 11))
    for i, room in enumerate(ROOMS):
        for (new, _, _), p in answers(room, route[room]).items():
            P[i, PLACES.index(new)] += p
    for end in range(8, 11):
        P[end, end] = 1              # nobody leaves an end
    return P


def after(P, start, moves):
    """Where the robot is after some moves: one probability per place."""
    where = np.zeros(len(P))
    where[start] = 1
    for _ in range(moves):
        where = where @ P
    return where


# ---------------------------------------------------------------- how often, how long, where to
def visits(P):
    """N[i, j]: how often a robot that starts in room i is in room j."""
    Q = P[:8, :8]                    # from room to room
    return np.linalg.inv(np.eye(8) - Q)


def ends(P):
    """The probability of every end, for a start in each room."""
    return visits(P) @ P[:8, 8:]


def move_rewards(route):
    """The expected reward of the next move, for each room."""
    return np.array([sum(p * reward for (_, reward, _), p in answers(room, route[room]).items()) for room in ROOMS])


def values(P, r):
    """The expected total from each room: solve v = r + Q v."""
    return np.linalg.solve(np.eye(8) - P[:8, :8], r)


# ---------------------------------------------------------------- wheels that stay wet
def wet_chain(route, dry_slip=0.1, wet_slip=0.6):
    """States (room, dry) are 0 to 7, (room, wet) are 8 to 15. A slip makes the wheels wet, a good move dries them.

    Returns Q between these 16 states, the probabilities of the three ends, and the expected reward of a move.
    """
    Q, R, r = np.zeros((16, 16)), np.zeros((16, 3)), np.zeros(16)
    for wet, slip in enumerate((dry_slip, wet_slip)):
        for i, room in enumerate(ROOMS):
            for direction, p in wheels(route[room], slip).items():
                new, reward, ended = step(room, direction)
                slipped = direction != route[room]
                r[8 * wet + i] += p * reward
                if ended:
                    R[8 * wet + i, PLACES.index(new) - 8] += p
                else:
                    Q[8 * wet + i, 8 * slipped + ROOMS.index(new)] += p
    return Q, R, r


# ---------------------------------------------------------------- a robot that never stops
def patrol(P):
    """The ends lead back to A: a chain without an end, on eight rooms."""
    M = P[:8, :8].copy()
    M[:, 0] += P[:8, 8:].sum(axis=1)
    return M


def long_run(M, moves=1000):
    """The share of time in each room, by letting the chain run."""
    where = np.full(len(M), 1 / len(M))
    for _ in range(moves):
        where = where @ M
    return where


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    P = {"west": transition_matrix(WEST), "north": transition_matrix(NORTH)}
    A = ROOMS.index("A")
    for name, route in (("west", WEST), ("north", NORTH)):
        print(name, "after 3 moves", dict(zip(PLACES, after(P[name], A, 3).round(3).tolist())))
        N = visits(P[name])
        print("  visits from A", N[A], "moves", N[A].sum().round(3), "ends", ends(P[name])[A])
        print("  v = N r     ", N @ move_rewards(route))
        print("  long run    ", long_run(patrol(P[name])))
    Q, R, r = wet_chain(WEST)
    v = np.linalg.solve(np.eye(16) - Q, r)
    print("E dry", v[4].round(2), "E wet", v[12].round(2))

    page = {"map": MAP, "places": PLACES, "moves": [2, 3, 4, 5, 6],
            "routes": {k: {"P": M.round(10).tolist(), "action": route} for (k, M), route in zip(P.items(), (WEST, NORTH))}}
    (Path(__file__).parent / "data/chain.json").write_text(json.dumps(page) + "\n")
