"""Solutions of chapter 64. The text prints them, validate.py runs them against exercise.py."""


def lessons(places, actions, goal):
    out = []
    for wanted in (goal, places[-1]):
        for now, action, new in zip(places, actions, places[1:]):
            out.append((now, action, 0 if new == wanted else -1, new, wanted))
    return out


def believed(p, new_goals):
    return p * (1 + new_goals) / (1 + new_goals * p)
