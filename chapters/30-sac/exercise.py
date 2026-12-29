"""Exercises of chapter 30. Fill in the functions, then run   python exercise.py"""
import math
import sys


def soft_max(q, alpha):
    """The most that a list of payments q is worth with alpha times the entropy added. Payments of 1000 must not be a problem."""
    raise NotImplementedError


def soft_target(reward, terminated, q1, q2, log_p, alpha, gamma):
    """The target of both critics for one move. q1 and q2 judge the next action, log_p is its log-density."""
    raise NotImplementedError


def new_log_alpha(log_alpha, log_ps, goal, size):
    """One step downhill of size `size` for ln(alpha), on the loss alpha * (entropy - goal). log_ps are the log-densities of some actions."""
    raise NotImplementedError


def goal_in_motor_units(goal, lows, highs):
    """The entropy goal for actions in the units of the motors, if `goal` is meant for actions between -1 and 1."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    for name, arguments, want in (("soft_max", ([1, 1, 1, 1], 0.5), 0.5 * math.log(4) + 1), ("soft_max", ([1000, 1000 + 2 * math.log(3)], 2), 1000 + 2 * math.log(4)),
                                  ("soft_target", (1, False, 5, 4, -2, 0.5, 0.9), 5.5), ("soft_target", (1, False, 5, 4, 2, 0.5, 0.9), 3.7), ("soft_target", (1, True, 5, 4, -2, 0.5, 0.9), 1),
                                  # the entropy is 0.5 and the goal -1, so with alpha = 2 the slope is 2 x 1.5 = 3
                                  ("new_log_alpha", (math.log(2), [-1, 0], -1, 0.1), math.log(2) - 0.3), ("new_log_alpha", (math.log(2), [3, 1], -1, 0.1), math.log(2) + 0.2),
                                  ("goal_in_motor_units", (-1, [-2], [2]), -1 + math.log(2)), ("goal_in_motor_units", (-2, [0, -1], [1, 1]), -2 - math.log(2))):
        try:
            got = getattr(module, name)(*arguments)
        except NotImplementedError:
            problems.append(f"{name}: nothing yet")
            continue
        except OverflowError:
            problems.append(f"{name}: a number that is too large. Subtract the largest payment first")
            continue
        if not isinstance(got, (int, float)) or abs(got - want) > 1e-9:
            problems.append(f"{name}{arguments}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
