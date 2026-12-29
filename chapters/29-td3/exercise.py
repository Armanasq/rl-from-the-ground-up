"""Exercise of chapter 29. Fill in the four functions, then run   python exercise.py"""


def clip_noise(noise, limit):
    """The noise for the action in the target, cut off at -limit and limit."""
    raise NotImplementedError


def td3_target(reward, terminated, first, second, gamma):
    """The target of both critics. first and second are what the two slow copies say about the next state."""
    raise NotImplementedError


def is_actor_step(step, delay):
    """True in every delay-th step, beginning with step 0."""
    raise NotImplementedError


def overestimation(promises, returns):
    """By how much the promises are too high on average. Two lists of the same length."""
    raise NotImplementedError


def grade(module):
    """Compares with answers computed by hand. Returns the problems found."""
    problems = []
    tests = [("clip_noise", (0.7, 0.5), 0.5),
             ("clip_noise", (-0.2, 0.5), -0.2),
             ("clip_noise", (-3.0, 0.5), -0.5),
             ("td3_target", (1.0, False, 10.0, 8.0, 0.5), 5.0),
             ("td3_target", (1.0, False, -10.0, -8.0, 0.5), -4.0),     # the lower value, not the smaller size
             ("td3_target", (1.0, True, 10.0, 8.0, 0.5), 1.0),
             ("is_actor_step", (0, 2), True),
             ("is_actor_step", (3, 2), False),
             ("overestimation", ([3.0, 1.0], [2.0, 4.0]), -1.0)]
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
