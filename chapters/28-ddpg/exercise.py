"""Exercise of chapter 28. Fill in the four functions, then run   python exercise.py"""


def uphill(s, a, p, q=3.0, r=4.0, gamma=0.8):
    """The slope for the action of -(q s^2 + r a^2) - gamma p (s + a)^2, the value of a push on the rail."""
    raise NotImplementedError


def target(reward, terminated, goal_value, gamma):
    """What the critic should have said. goal_value is what the slow copies say about the next state."""
    raise NotImplementedError


def follow(old, new, tau):
    """The weight of the slow copy after one step."""
    raise NotImplementedError


def climb(k, states, p, step):
    """One step of an actor that takes -k s. The average over the states of its slope for k times the slope of the critic, uphill."""
    raise NotImplementedError


def grade(module):
    """Compares with answers computed by hand. Returns the problems found."""
    problems = []
    tests = [("uphill", (2.0, -1.0, 5.0), 0.0),                        # the best push at 2 is -1, there the slope is 0
             ("uphill", (1.0, 0.0, 5.0), -8.0),                        # -2 * 4 * 0 - 2 * 0.8 * 5 * 1
             ("target", (1.0, False, 10.0, 0.9), 10.0),
             ("target", (1.0, True, 10.0, 0.9), 1.0),
             ("follow", (0.0, 1.0, 0.25), 0.25),
             ("follow", (2.0, 1.0, 0.25), 1.75),
             ("climb", (0.5, [1.0, -2.0], 5.0, 0.1), 0.5),             # at the best rule nothing moves
             ("climb", (0.0, [1.0, -1.0], 5.0, 0.01), 0.08)]           # slopes -8 and 8 for the action, times -1 and 1
    for name, given, want in tests:
        try:
            got = getattr(module, name)(*given)
        except NotImplementedError:
            problems.append(f"{name} is not written yet")
            continue
        if abs(got - want) > 1e-9:
            problems.append(f"{name}{given} gives {got}, expected {want}")
    return list(dict.fromkeys(problems))


if __name__ == "__main__":
    import sys

    print("\n".join(grade(sys.modules[__name__])) or "All four functions are right.")
