"""Exercise of chapter 07. Fill in the function, then run   python exercise.py

It is the milestone of part I: a solver for any finite decision process whose table is known.
"""
import sys


def solve(model, gamma, tolerance=1e-10):
    """Value iteration. Returns {state: value} and {state: best action}.

    model[state][action] is a list of (probability, next state, reward).
    A next state that is not a key of `model` is an end.
    """
    raise NotImplementedError


CORRIDOR = {f: {"left": [(1, f - 1, 0)], "right": [(1, f + 1, int(f == 3))]} for f in (1, 2, 3)}         # ends 0 and 4, entering 4 pays 1
BATTERY = {"full": {"work": [(0.5, "full", 4), (0.5, "low", 4)], "charge": [(1, "full", 0)]},           # a task without an end
           "low": {"work": [(1, "low", 1)], "charge": [(1, "full", 0)]}}
ROOMS = {"E": {"down": [(0.8, "H", -1), (0.1, "E", -1), (0.1, "stairs", -10)], "left": [(0.8, "E", -1), (0.1, "E", -1), (0.1, "H", -1)]},
         "H": {"right": [(0.8, "charger", 10), (0.1, "E", -1), (0.1, "H", -1)]}}


def grade(module):
    """Compare a module's function with answers worked out by hand."""
    # battery, gamma 0.5: always charging when low gives f = 4 + 0.25 f + 0.25 l and l = 0.5 f, hence f = 6.4, l = 3.2; working when low would give 1 + 1.6 = 2.6
    # rooms: 0.9 E = -1.9 + 0.8 H and 0.9 H = 7.8 + 0.1 E
    problems = []
    for name, model, gamma, values, best in (("corridor", CORRIDOR, 0.9, {1: 0.81, 2: 0.9, 3: 1.0}, {1: "right", 2: "right", 3: "right"}),
                                             ("battery", BATTERY, 0.5, {"full": 6.4, "low": 3.2}, {"full": "work", "low": "charge"}),
                                             ("rooms E and H", ROOMS, 1, {"E": 453 / 73, "H": 683 / 73}, {"E": "down", "H": "right"})):
        try:
            v, policy = module.solve(model, gamma)
        except NotImplementedError:
            v, policy = {}, None
        if any(abs(v.get(k, 1e9) - x) > 1e-6 for k, x in values.items()) or policy != best:
            problems.append(f"{name}: got {'nothing yet' if policy is None else (v, policy)}, expected {values} and {best}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
