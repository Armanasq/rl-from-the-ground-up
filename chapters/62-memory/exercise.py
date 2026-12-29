"""Exercises of chapter 62. Fill in the functions, then run   python exercise.py"""
import sys


def new_belief(belief, move, see):
    """belief: list of chances. move[s][s2]: chance to get from s to s2. see[s2]: chance of the observation in s2.

    Return the belief after the move and the observation, as a list that adds up to 1.
    """
    raise NotImplementedError


def window(observations, k):
    """What an agent with a window of k knows at each time: a list of tuples, the oldest first.

    Places before the start are filled with 0.  window([1, 2], 2) is [(0, 1), (1, 2)].
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    stay = [[1, 0], [0, 1]]
    for name, call, want in (
            # 0.5 x 0.7 against 0.5 x 0.3
            ("new_belief", lambda: module.new_belief([0.5, 0.5], stay, [0.7, 0.3]), [0.7, 0.3]),
            # after the move 0.5 and 0.5, times 0.2 and 0.6 gives 0.1 and 0.3
            ("new_belief", lambda: module.new_belief([1.0, 0.0], [[0.5, 0.5], [0, 1]], [0.2, 0.6]), [0.25, 0.75]),
            # everything moves to the second place
            ("new_belief", lambda: module.new_belief([0.4, 0.6], [[0, 1], [0, 1]], [0.9, 0.1]), [0.0, 1.0]),
            ("window", lambda: module.window([1, 2, 2], 1), [(1,), (2,), (2,)]),
            ("window", lambda: module.window([1, 2, 2, 1], 3), [(0, 0, 1), (0, 1, 2), (1, 2, 2), (2, 2, 1)])):
        try:
            got = call()
            if name == "new_belief" and got is not None:
                got = [round(float(x), 9) for x in got]
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
