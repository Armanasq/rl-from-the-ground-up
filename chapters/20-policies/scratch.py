"""The code of chapter 20, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example

A world is two arrays, P[state, action, next] with the probabilities and R[state, action, next] with the rewards.
The rooms come first in `next`, the ends after them.
"""
import runpy
from pathlib import Path

import numpy as np

six = runpy.run_path(str(Path(__file__).parent / "../06-values/scratch.py"))
ROOMS, MOVES = six["ROOMS"], list(six["MOVES"])


# ---------------------------------------------------------------- three worlds as arrays
def switched():
    """Three rooms and an exit. Action 0 is left, action 1 is right, and the middle room has them switched."""
    P = np.zeros((3, 2, 4))
    P[0, 0, 0] = P[0, 1, 1] = 1
    P[1, 0, 2] = P[1, 1, 0] = 1
    P[2, 0, 1] = P[2, 1, 3] = 1
    return P, np.full((3, 2, 4), -1.0)


def flat(**settings):
    """The flat of chapter 05: 8 rooms, 4 moves, then the socket, the stairs and the charger."""
    env = six["Flat"](**settings)
    places = [*ROOMS, *env.ends]
    P = np.zeros((8, 4, len(places)))
    R = np.zeros_like(P)
    for s, room in enumerate(ROOMS):
        for a, move in enumerate(MOVES):
            for (new, reward), p in env.table(room, move).items():
                P[s, a, places.index(new)] += p
                R[s, a, places.index(new)] = reward
    return P, R


def parcel(length=61, toll=10):
    """A corridor that is walked once from front to back, whatever the robot presses.

    Button 0 pays 1 in the first room and orders a parcel worth 3 for the last one, and it costs 2 in room `toll`.
    Rooms 0 to length - 1 are walked with a parcel on its way, the next `length` without. Both start in room 0.
    """
    P, R = np.zeros((2 * length, 2, 2 * length + 1)), np.zeros((2 * length, 2, 2 * length + 1))
    for first in (0, length):
        for k in range(length - 1):
            P[first + k, :, first + k + 1] = 1
        P[first + length - 1, :, -1] = 1
        R[first + toll, 0] = -2
    P[0, 1] = 0
    P[0, 1, length + 1] = 1                              # button 1 leads into the corridor without a parcel
    R[0, 0] = 1
    R[length - 1] = 3
    return P, R


# ---------------------------------------------------------------- a policy with knobs
def softmax(h):
    """Preferences to probabilities, for each row."""
    e = np.exp(h - h.max(axis=-1, keepdims=True))   # no overflow
    return e / e.sum(axis=-1, keepdims=True)


def log_slope(p, a):
    """The slopes of ln p[a] with respect to all preferences."""
    return np.eye(len(p))[a] - p


# ---------------------------------------------------------------- a single decision
def one_decision(p, pay, n, rng):
    """The slope of the average pay, estimated from n decisions."""
    actions = rng.choice(len(p), size=n, p=p)
    return np.mean([pay[a] * log_slope(p, a) for a in actions], axis=0)


# ---------------------------------------------------------------- a whole run
def run(P, R, policy, rng):
    """One run from state 0, as a list of (state, action, reward)."""
    s, steps = 0, []
    while s < len(P):
        a = rng.choice(len(policy[s]), p=policy[s])
        new = rng.choice(P.shape[2], p=P[s, a])
        steps.append((s, a, R[s, a, new]))
        s = new
    return steps


def slope_from_run(steps, policy):
    """What one run says about the slope: its total, times the slopes of its log-probabilities."""
    total = sum(reward for _, _, reward in steps)
    result = np.zeros_like(policy)
    for s, a, _ in steps:
        result[s] += total * log_slope(policy[s], a)
    return result


# ---------------------------------------------------------------- the theorem
def values(P, R, policy, gamma):
    """v and q of a policy, from the equations of chapter 07."""
    n = len(P)
    pays = (P * R).sum(axis=2)
    chain = np.einsum("sa,san->sn", policy, P[:, :, :n])
    v = np.linalg.solve(np.eye(n) - gamma * chain, (policy * pays).sum(axis=1))
    return v, pays + gamma * P[:, :, :n] @ v


def visits(P, policy, gamma):
    """How often each state is visited in a run from state 0. A visit at time t counts gamma ** t."""
    n = len(P)
    chain = np.einsum("sa,san->sn", policy, P[:, :, :n])
    return np.linalg.solve((np.eye(n) - gamma * chain).T, np.eye(n)[0])


def gradient(P, R, policy, gamma, discount_visits=True):
    """The slope of J for the preference of every action in every state."""
    v, q = values(P, R, policy, gamma)
    often = visits(P, policy, gamma if discount_visits else 1)
    return often[:, None] * policy * (q - v[:, None])


def numerical(f, x, h=1e-5):
    """Try each entry a little up and a little down, as in chapter 02."""
    result = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        nudge = np.zeros_like(x)
        nudge[i] = h
        result[i] = (f(x + nudge) - f(x - nudge)) / (2 * h)
    return result


# ---------------------------------------------------------------- uphill
def climb(P, R, h, alpha, steps, gamma=1, **options):
    """Follow the exact gradient. Returns the preferences and J before every step."""
    path = []
    for _ in range(steps):
        path.append(values(P, R, softmax(h), gamma)[0][0])
        h = h + alpha * gradient(P, R, softmax(h), gamma, **options)
    return h, path


def climb_shared(P, R, h, alpha, steps, gamma=1, **options):
    """The same if all states look alike: one row of preferences, and the slopes of all states add up."""
    path = []
    for _ in range(steps):
        policy = np.tile(softmax(h), (len(P), 1))
        path.append(policy[0].copy())
        h = h + alpha * gradient(P, R, policy, gamma, **options).sum(axis=0)
    return h, path


if __name__ == "__main__":
    rng = np.random.default_rng(20)
    np.set_printoptions(precision=3, suppress=True)
    P, R = switched()
    for right in (0.05, 0.5, 2 - 2 ** 0.5, 0.95):
        policy = np.tile([1 - right, right], (3, 1))
        print(f"switched corridor, right with {right:.3f}: {values(P, R, policy, 1)[0][0]:.2f}")
    p = softmax(np.array([1.0, 0.0, 0.0]))
    print("softmax of 1, 0, 0:", p, "slopes of ln p[0]:", log_slope(p, 0))
    pay = np.array([3.0, 1.0])
    print("one decision:", one_decision(np.array([0.25, 0.75]), pay, 100_000, rng), "exact", 0.25 * 0.75 * (3 - 1))
    P, R = flat()
    even = np.full((8, 4), 0.25)
    exact, by_hand = gradient(P, R, even, 1), numerical(lambda h: values(P, R, softmax(h), 1)[0][0], np.zeros((8, 4)))
    print("flat, largest difference to the numerical slopes:", np.abs(exact - by_hand).max())
    print("visits:", visits(P, even, 1))
    print("slopes in A for", MOVES, exact[0], "and in E", exact[4])
    print("average of 2000 runs, in A:", np.mean([slope_from_run(run(P, R, even, rng), even) for _ in range(2000)], axis=0)[0])
    h, path = climb(P, R, np.zeros((8, 4)), 0.1, 1000)
    print("climbing:", np.round(path[::200], 2), "".join(MOVES[a][0] for a in h.argmax(axis=1)))
    P, R = parcel()
    for keep in (True, False):
        _, path = climb_shared(P, R, np.zeros(2), 0.5, 400, 0.9, discount_visits=keep)
        print("parcel,", "with" if keep else "without", "gamma ** t: button 0 with", round(path[-1][0], 3))
