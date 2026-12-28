"""The code of chapter 01, in the order of the text. Standard library only.

    python scratch.py            # runs every example and writes data/routes.json for the page
"""
import json
import random
from pathlib import Path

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


def sample(distribution, rng):
    """Draw one outcome from {outcome: probability}."""
    u = rng.random()                 # anywhere between 0 and 1
    for outcome, p in distribution.items():
        if u < p:
            return outcome
        u -= p
    return outcome                   # rounding left a crumb of u


def answers(room, action):
    """All answers of the world to one action: {answer: probability}."""
    result = {}
    for direction, p in wheels(action).items():
        answer = step(room, direction)
        result[answer] = result.get(answer, 0) + p
    return result


# ---------------------------------------------------------------- two routes: the action chosen in each room
NORTH = {"A": "right", "B": "right", "C": "down", "D": "down",
         "E": "down", "F": "right", "G": "right", "H": "right"}
WEST = {**NORTH, "A": "down"}


def drive(route, rng, start="A"):
    """One run with slipping wheels. Returns the total and the end."""
    room, total, ended = start, 0, False
    while not ended:
        room, reward, ended = sample(answers(room, route[room]), rng)
        total += reward
    return total, room


# ---------------------------------------------------------------- the distribution of the total
def totals(route, start="A", moves=200):
    """{total: probability}, by following every possible run at once."""
    running, finished = {(start, 0): 1.0}, {}
    for _ in range(moves):
        after = {}
        for (room, so_far), p in running.items():
            found = answers(room, route[room])
            for (new, reward, ended), q in found.items():
                total = so_far + reward
                if ended:
                    finished[total] = finished.get(total, 0) + p * q
                else:
                    after[new, total] = after.get((new, total), 0) + p * q
        running = after
    return finished


def expectation(distribution, f=lambda x: x):
    """The average of f(x), each x weighted by its probability."""
    return sum(p * f(x) for x, p in distribution.items())


def variance(distribution):
    mean = expectation(distribution)
    return expectation(distribution, lambda x: (x - mean) ** 2)


# ---------------------------------------------------------------- averages of samples
def running_average(samples):
    """The average after each sample, without storing the samples."""
    average, history = 0.0, []
    for n, x in enumerate(samples, start=1):
        average += (x - average) / n
        history.append(average)
    return history


def bet(n, rng):
    """Try each route n times, then name the one with the higher average."""
    west = sum(drive(WEST, rng)[0] for _ in range(n)) / n
    north = sum(drive(NORTH, rng)[0] for _ in range(n)) / n
    if west == north:
        return rng.choice(["west", "north"]), west
    return ("west", west) if west > north else ("north", north)


# ---------------------------------------------------------------- the same luck for both routes
def pair(seed, shared):
    """One run of each route, with shared random numbers or not."""
    west, _ = drive(WEST, random.Random(seed))
    north, _ = drive(NORTH, random.Random(seed if shared else -1 - seed))
    return west, north


def covariance(pairs):
    n = len(pairs)
    mean_x = sum(x for x, _ in pairs) / n
    mean_y = sum(y for _, y in pairs) / n
    return sum((x - mean_x) * (y - mean_y) for x, y in pairs) / n


if __name__ == "__main__":
    print("B, right:", answers("B", "right"))
    print("E, down: ", answers("E", "down"))
    page = {"map": MAP, "answers": {r: {a: [[p, *k] for k, p in answers(r, a).items()] for a in MOVES} for r in ROOMS}, "routes": {}}
    for name, route in (("west", WEST), ("north", NORTH)):
        d = totals(route)
        mean, sd = expectation(d), variance(d) ** 0.5
        top = max(d, key=d.get)
        print(f"{name:5s} mean {mean:.3f}, standard deviation {sd:.3f}, most likely total {top} with {d[top]:.3f}, sum {sum(d.values()):.6f}")
        page["routes"][name] = {"action": route, "mean": round(mean, 4), "sd": round(sd, 4),
                                "totals": {str(k): round(p, 5) for k, p in sorted(d.items()) if p > 5e-6}}
    (Path(__file__).parent / "data/routes.json").write_text(json.dumps(page, separators=(",", ":")))
    rng = random.Random(0)
    print("ten runs west: ", [drive(WEST, rng)[0] for _ in range(10)])
    print("ten runs north:", [drive(NORTH, rng)[0] for _ in range(10)])
    print("averages:", [round(v, 2) for v in running_average([6, 6, 5, -13])])
