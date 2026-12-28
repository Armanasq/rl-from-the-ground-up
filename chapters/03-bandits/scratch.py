"""The code of chapter 03, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example and writes data/sockets.json for the page
"""
import json
from pathlib import Path

import numpy as np

SOCKETS = np.array([0.8, 0.55, 0.35, 0.2])   # chance that a visit charges


def best_of(scores, rng):
    """The position of the largest score, by lot if several are equal."""
    return rng.choice(np.flatnonzero(scores == scores.max()))


def play(chances, choose, visits, rng):
    """Visit sockets. Returns the chosen ones and the rewards."""
    k = len(chances)
    tried, average = np.zeros(k), np.zeros(k)
    chosen, rewards = [], []
    for _ in range(visits):
        a = choose(tried, average, rng)
        reward = float(rng.random() < chances[a])
        tried[a] += 1
        average[a] += (reward - average[a]) / tried[a]
        chosen.append(a)
        rewards.append(reward)
    return np.array(chosen), np.array(rewards)


def regret(chances, chosen):
    """What the choices cost, compared with always taking the best socket."""
    return np.cumsum(chances.max() - chances[chosen])


# ---------------------------------------------------------------- four ways to choose
def greedy(tried, average, rng):
    if tried.min() == 0:                     # every socket gets one visit
        return tried.argmin()
    return best_of(average, rng)


def epsilon_greedy(epsilon):
    def choose(tried, average, rng):
        if rng.random() < epsilon:
            return rng.integers(len(tried))
        return greedy(tried, average, rng)
    return choose


def ucb(c):
    def choose(tried, average, rng):
        if tried.min() == 0:
            return tried.argmin()
        t = tried.sum() + 1
        return best_of(average + c * np.sqrt(np.log(t) / tried), rng)
    return choose


def thompson(tried, average, rng):
    charged = average * tried
    failed = tried - charged
    guess = rng.beta(1 + charged, 1 + failed)     # one draw per socket
    return guess.argmax()


# ---------------------------------------------------------------- sockets that change
def play_changing(chances_at, epsilon, step_size, visits, rng):
    """As play with epsilon-greedy; step_size(n) is the step of the n-th visit."""
    k = len(chances_at(0))
    tried, estimate = np.zeros(k), np.zeros(k)
    chosen = []
    choose = epsilon_greedy(epsilon)
    for t in range(visits):
        a = choose(tried, estimate, rng)
        reward = float(rng.random() < chances_at(t)[a])
        tried[a] += 1
        estimate[a] += step_size(tried[a]) * (reward - estimate[a])
        chosen.append(a)
    return np.array(chosen)


def swapped(t, at=1000):
    """The best and the worst socket change places after visit `at`."""
    return SOCKETS if t < at else SOCKETS[[3, 1, 2, 0]]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for name, choose in {"greedy": greedy, "epsilon 0.1": epsilon_greedy(0.1), "ucb 1.41": ucb(2 ** 0.5), "ucb 0.5": ucb(0.5), "thompson": thompson}.items():
        chosen, rewards = play(SOCKETS, choose, 500, rng)
        print(f"{name:12s} charged {rewards.sum():.0f} of 500, regret {regret(SOCKETS, chosen)[-1]:.1f}, visits {np.bincount(chosen, minlength=4)}")
    tried, average = np.array([10., 5., 2., 2.]), np.array([0.7, 0.6, 0.5, 0.0])
    print("bonus example, t = 20, c = 0.5:", (average + 0.5 * np.sqrt(np.log(20) / tried)).round(2))

    # how 2000 players of each kind do in the game of the page
    here = Path(__file__).parent
    kinds = {"by lot": epsilon_greedy(1.0), "greedy": greedy, "Thompson": thompson}
    score = {name: round(float(np.mean([(SOCKETS[play(SOCKETS, c, 60, rng)[0]]).sum() for _ in range(2000)])), 1) for name, c in kinds.items()}
    print("expected charges in 60 visits:", score)
    (here / "data/sockets.json").write_text(json.dumps({"chances": SOCKETS.tolist(), "visits": 60, "players": score}) + "\n")
