"""One way to solve the exercises of chapter 65.   python solutions.py"""
from math import log

import exercise


def long_target(rewards, value_after, gamma):
    total = value_after
    for reward in reversed(rewards):
        total = reward + gamma * total
    return total


def arrival(chance, gamma):
    return gamma * chance / (1 - gamma * (1 - chance))


def skill_reward(presences):
    share = [p / sum(presences) for p in presences]
    return [log(q * len(presences)) for q in share]


if __name__ == "__main__":
    import sys
    print("\n".join(exercise.grade(sys.modules[__name__])) or "Everything is right.")
