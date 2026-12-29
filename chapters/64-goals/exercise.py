"""Exercises of chapter 64. Fill in the functions, then run   python exercise.py"""
import sys


def lessons(places, actions, goal):
    """What a run teaches with hindsight.

    places: all places of the run, one more than there are actions. goal: the place that was wanted.
    Return a list of (place, action, reward, next place, goal): first all steps for the wanted goal, then all steps for the last place of
    the run as the goal. The reward is 0 for a step that arrives at the goal of the lesson, otherwise -1.
    """
    raise NotImplementedError


def believed(p, new_goals):
    """The value that hindsight gives to a gamble with chance p, with `new_goals` new goals for each old one. Reaching the goal pays 1."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    for name, call, want in (
            ("lessons", lambda: module.lessons("abc", [1, 0], "d"),
             [("a", 1, -1, "b", "d"), ("b", 0, -1, "c", "d"), ("a", 1, -1, "b", "c"), ("b", 0, 0, "c", "c")]),
            ("lessons", lambda: module.lessons("ab", [1], "b"), [("a", 1, 0, "b", "b")] * 2),
            # 10 runs with p = 0.5: 5 successes of 10 without new goals; with one new goal 5 more lessons, all of them good
            ("believed", lambda: module.believed(0.5, 0), 0.5),
            ("believed", lambda: module.believed(0.5, 1), 0.666667),
            ("believed", lambda: module.believed(0.7, 4), 0.921053),
            ("believed", lambda: module.believed(1.0, 4), 1.0)):
        try:
            got = call()
            if name == "believed" and got is not None:
                got = round(float(got), 6)
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
