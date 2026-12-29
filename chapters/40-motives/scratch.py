"""The code of chapter 40, in the order of the text. Needs NumPy. The flat comes from chapter 07.

    python scratch.py            # runs every example, a few seconds
"""
import runpy
from pathlib import Path

import numpy as np

flat = runpy.run_path(str(Path(__file__).parent / "../07-solving/scratch.py"))
Grid, MAP, MOVES = flat["Grid"], flat["MAP"], list(flat["MOVES"])
EVENTS = ["move", "s", "x", "c"]                          # a move that ends in a room, socket, stairs, charger
TRUTH = np.array([-1.0, 3.0, -10.0, 10.0])                # what each event is worth to the expert
GAMMA = 0.9
CARE = 0.3                                                # how small a difference in value the expert still minds
BLOCKED = ["ABCs", "D#Ex", "F#Hc"]                        # the flat with a box in room G


# ---------------------------------------------------------------- the flat as arrays
def tables(env):
    """P[room, action, next room], and F[room, action, event]: the chance of each event."""
    rooms = list(env.rooms)
    P = np.zeros((len(rooms), 4, len(rooms)))
    F = np.zeros((len(rooms), 4, len(EVENTS)))
    for i, room in enumerate(rooms):
        for a, action in enumerate(MOVES):
            for (new, _), p in env.table(room, action).items():
                if new in env.ends:
                    F[i, a, EVENTS.index(new)] += p
                else:
                    P[i, a, rooms.index(new)] += p
                    F[i, a, 0] += p
    return P, F


# ---------------------------------------------------------------- an expert who mostly does the better thing
def soft_policy(P, R, gamma=GAMMA, tolerance=1e-12):
    """R[room, action] is the expected reward. Gives policy and values."""
    V = np.zeros(len(P))
    while True:
        Q = R + gamma * P @ V
        top = Q.max(axis=1, keepdims=True)
        parts = np.exp((Q - top) / CARE).sum(axis=1)
        new = top[:, 0] + CARE * np.log(parts)
        if np.abs(new - V).max() < tolerance:
            return np.exp((Q - new[:, None]) / CARE), new
        V = new


def visits(P, policy, gamma=GAMMA):
    """How often a run from A takes each action in each room, discounted."""
    start = np.eye(len(P))[0]
    walk = np.einsum("sa,sat->st", policy, P)
    rooms = np.linalg.solve(np.eye(len(P)) - gamma * walk.T, start)
    return rooms[:, None] * policy


def counts(F, d):
    """Discounted number of times that each event happens."""
    return np.einsum("sa,sak->k", d, F)


# ---------------------------------------------------------------- from counts back to rewards
def loss(P, F, theta, wanted, pull=0.0):
    """The lead of the learner over the expert, and its gradient."""
    policy, V = soft_policy(P, F @ theta, tolerance=1e-10)
    value = V[0] - theta @ wanted + pull / 2 * theta @ theta
    return value, counts(F, visits(P, policy)) - wanted + pull * theta


def fit(P, F, wanted, steps=3000, size=2.0, pull=0.0):
    """Raise the reward of events that the expert has more often."""
    theta = np.zeros(F.shape[2])
    for _ in range(steps):
        theta -= size * loss(P, F, theta, wanted, pull)[1]
    return theta


# ---------------------------------------------------------------- recorded runs
def demonstrate(P, F, policy, runs, rng):
    """Runs of the expert: lists of (room, action), and the discounted counts of the events, averaged over runs."""
    pairs, seen = [], np.zeros(F.shape[2])
    for _ in range(runs):
        room, weight = 0, 1.0
        while True:
            a = rng.choice(4, p=policy[room])
            pairs.append((room, a))
            outcome = rng.choice(len(P) + 3, p=np.concatenate([P[room, a], F[room, a, 1:]]))
            seen[0 if outcome < len(P) else outcome - len(P) + 1] += weight / runs
            if outcome >= len(P):
                break
            room, weight = outcome, weight * GAMMA
    return pairs, seen


def copy_moves(pairs, rooms):
    """Chapter 39: the share of each action per room, and a guess where nothing was seen."""
    n = np.zeros((rooms, 4))
    np.add.at(n, tuple(np.array(pairs).T), 1)
    return np.where(n.sum(1, keepdims=True) > 0, n / np.maximum(n.sum(1, keepdims=True), 1), 0.25)


# ---------------------------------------------------------------- a classifier in place of a reward
def with_rest(P):
    """The same flat with one more place, where a run stays for ever after its end."""
    full = np.zeros((len(P) + 1, 4, len(P) + 1))
    full[:-1, :, :-1] = P
    full[:, :, -1] = 1 - full.sum(axis=2)
    return full


def imitate_by_doubt(P, expert_visits, rounds=400, size=0.3):
    """Adversarial imitation, with exact numbers in place of samples."""
    policy, history = np.full((len(P), 4), 0.25), []
    for _ in range(rounds):
        d = visits(P, policy)
        doubt = d / (d + expert_visits)  # the chance of a copy
        history.append((np.abs(d - expert_visits).sum(), doubt))
        reward = -np.log(doubt)
        walk = np.einsum("sa,sat->st", policy, P)
        value = np.linalg.solve(np.eye(len(P)) - GAMMA * walk,
                                (policy * reward).sum(axis=1))
        q = reward + GAMMA * P @ value
        policy = policy * np.exp(size * (q - value[:, None]))
        policy /= policy.sum(axis=1, keepdims=True)
    return policy, history


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    home, blocked = Grid(MAP), Grid(BLOCKED)
    P, F = tables(home)
    expert, V = soft_policy(P, F @ TRUTH)
    print("the expert in A:", dict(zip(MOVES, expert[0].round(3))), "soft value of A:", V[0].round(3))
    wanted = counts(F, visits(P, expert))
    print("events per run of the expert:", dict(zip(EVENTS, wanted.round(3))), "points:", (wanted @ TRUTH).round(3))
    theta = fit(P, F, wanted)
    print("rewards found:", theta, "largest difference of a probability:", np.abs(soft_policy(P, F @ theta)[0] - expert).max())
    hidden = np.array([GAMMA - 1, -1, -1, -1])
    print("the truth plus 5 times the hidden direction:", TRUTH + 5 * hidden, "difference:", np.abs(soft_policy(P, F @ (TRUTH + 5 * hidden))[0] - expert).max())

    P2, F2 = tables(blocked)
    kept = [list(home.rooms).index(room) for room in blocked.rooms]
    points = lambda policy: counts(F2, visits(P2, policy)) @ TRUTH
    print("a box in G. Points of the expert, of its copied moves, of the rewards found:",
          np.array([points(soft_policy(P2, F2 @ TRUTH)[0]), points(expert[kept]), points(soft_policy(P2, F2 @ theta)[0])]))

    pairs, seen = demonstrate(P, F, expert, 30, np.random.default_rng(0))
    print("rewards from 30 runs:", fit(P, F, seen, 500, pull=0.01))
    full, rested = with_rest(P), np.vstack([expert, np.full(4, 0.25)])
    for name, world, leader in (("rest counted", full, rested), ("rest forgotten", P, expert)):
        policy, history = imitate_by_doubt(world, visits(world, leader))
        print("a classifier,", name, "distance after 0, 10, 100, 399 rounds", [round(float(history[k][0]), 3) for k in (0, 10, 100, 399)], "doubt at the end", history[-1][1].min().round(3), "to", history[-1][1].max().round(3))
