"""Exercise 2 of chapter 38. Fill in the three functions, then run   python exercise.py   Only plain Python is needed."""
import math


def promise(rewards, end_value, gamma):
    """What a plan promises: the discounted rewards on the way, and the value of the state in which it ends."""
    raise NotImplementedError


def weigh(promises, sharp):
    """The weights of the kept plans: proportional to exp(sharp * promise), with the sum 1. They must also work for promises of -2000."""
    raise NotImplementedError


def first_move(new, reward, value, length, gamma, state):
    """The first move of the best plan of this length. new[s][a] is the next state, value[s] is added at the end. The first of equal moves wins."""
    raise NotImplementedError


ROOMS = [[0, 0], [0, 2], [1, 3], [3, 3]]                           # moves: left, right. Rooms 0 and 3 are the ends
PAYS = [[0, 0], [1, 0], [0, 5], [0, 0]]                            # 1 for going from room 1 to room 0, 5 for going from 2 to 3


def grade(m):
    """Compare with numbers worked out by hand. Returns a list of problems, empty if all is well."""
    problems = []
    if abs(m.promise([1, 0, 2], 10, 0.5) - 2.75) > 1e-9:
        problems.append("promise: rewards 1, 0, 2 and then a state worth 10, with gamma = 0.5, give 1 + 0 + 0.5 + 1.25 = 2.75")
    w = m.weigh([-2001, -1999], 1)
    if not (abs(w[0] - 0.119203) < 1e-5 and abs(w[1] - 0.880797) < 1e-5):
        problems.append("weigh: promises that differ by 2 get the weights 1 / (1 + e^2) = 0.119 and 0.881")
    moves = [m.first_move(ROOMS, PAYS, [0] * 4, 1, 0.9, 1), m.first_move(ROOMS, PAYS, [0] * 4, 2, 0.9, 1), m.first_move(ROOMS, PAYS, [0, 4.5, 5, 0], 1, 0.9, 1)]
    if moves != [0, 1, 1]:
        problems.append("first_move: from room 1 the robot goes left with plans of one move, right with plans of two, and right with one move and the value")
    return problems


if __name__ == "__main__":
    import sys
    try:
        found = grade(sys.modules[__name__])
    except NotImplementedError:
        raise SystemExit("One of the functions is still empty.")
    print("\n".join(found) or "All three functions are right.")
