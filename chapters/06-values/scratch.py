"""The code of chapter 06, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example and writes data/values.json for the page
"""
import json
import runpy
from pathlib import Path

import numpy as np

flat = runpy.run_path(str(Path(__file__).parent / "../05-decisions/scratch.py"))
Flat, MOVES, ROOMS, MAP, plan = (flat[name] for name in ("Flat", "MOVES", "ROOMS", "MAP", "plan"))


# ---------------------------------------------------------------- policies
def always(route):
    """A policy that takes one fixed action per room."""
    return {room: {action: 1.0} for room, action in zip(ROOMS, route.split())}


WEST = always("down right down down down right right right")
SOCKET = always("right right right up up right right right")
RANDOM = {room: {action: 0.25 for action in MOVES} for room in ROOMS}


def mix(policy, other, share):
    """Follows `other` in this share of the moves, else `policy`."""
    return {room: {a: (1 - share) * policy[room].get(a, 0)
                   + share * other[room].get(a, 0) for a in MOVES}
            for room in ROOMS}


# ---------------------------------------------------------------- returns
def returns(rewards, gamma):
    """The return after every move, computed from the back."""
    result, later = [], 0.0
    for reward in reversed(rewards):
        later = reward + gamma * later
        result.append(later)
    return result[::-1]


def episode(env, policy, start="A"):
    """The rewards of one run."""
    env.reset()
    env.room = start
    rewards, over = [], False
    while not over:
        choices = policy[env.room]
        action = env.rng.choice(list(choices), p=list(choices.values()))
        _, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        over = terminated or truncated
    return rewards


def estimate(env, policy, gamma, start, runs):
    """The average return of some runs, and its standard error."""
    sample = [returns(episode(env, policy, start), gamma)[0]
              for _ in range(runs)]
    return np.mean(sample), np.std(sample) / np.sqrt(runs)


# ---------------------------------------------------------------- values
def values(env, policy, gamma):
    """The value of every room under a policy: solve v = r + gamma P v."""
    P, r = np.zeros((8, 8)), np.zeros(8)
    for i, room in enumerate(ROOMS):
        for action, share in policy[room].items():
            for (new, reward), p in env.table(room, action).items():
                r[i] += share * p * reward
                if new in ROOMS:
                    P[i, ROOMS.index(new)] += share * p
    v = np.linalg.solve(np.eye(8) - gamma * P, r)
    return dict(zip(ROOMS, v))


def action_value(env, v, room, action, gamma):
    """The value of one action now and the policy afterwards."""
    return sum(p * (reward + gamma * v.get(new, 0))
               for (new, reward), p in env.table(room, action).items())


if __name__ == "__main__":
    env = Flat()
    env.reset(seed=1)
    print("returns:", returns([-1, -1, -1, -1, 10], 0.9))
    for name, policy in (("west", WEST), ("socket", SOCKET), ("random", RANDOM), ("west, 1 in 5 random", mix(WEST, RANDOM, 0.2))):
        exact = values(env, policy, 1)
        print(name, {k: round(v, 2) for k, v in exact.items()}, "estimate from A: %.2f +- %.2f" % estimate(env, policy, 1, "A", 1000))
    v = values(env, WEST, 1)
    robots = {"west": WEST, "socket": SOCKET, "random": RANDOM, "tipsy": mix(WEST, RANDOM, 0.2)}
    ways = {room: {a: [[round(p, 10), new] for (new, _), p in env.table(room, a).items()] for a in MOVES} for room in ROOMS}
    page = {"map": MAP, "next": ways, "policies": robots, "values": {k: values(env, p, 1) for k, p in robots.items()}}
    (Path(__file__).parent / "data/values.json").write_text(json.dumps(page) + "\n")
    print("q in E:", {a: round(action_value(env, v, "E", a, 1), 2) for a in MOVES})
