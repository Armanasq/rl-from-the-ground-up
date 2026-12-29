"""Exercise 3 of chapter 36. Fill in the three functions, then run   python exercise.py

The expected numbers below were worked out by hand.
"""


def score(total, n, prior, parent_n, c):
    """The number by which the walk ranks a move that was visited n times, with the sum `total` of its results."""
    raise NotImplementedError


def results_from(result, t, depth):
    """What the value should be after 0, 1, ... depth imagined moves from position t of a game, always for the player to move.

    `result` is 1, 0 or -1 for the player who made the first move of the game. Position 0 is the start. The game may be
    over before t + depth.
    """
    raise NotImplementedError


def loss(value, result, probabilities, visit_shares):
    """Squared error of the value plus cross-entropy of the probabilities to the visit shares, for one position."""
    raise NotImplementedError


# ---------------------------------------------------------------- tests, no need to change anything below
def grade(mine):
    problems = []

    def expect(name, got, want):
        if got is None or abs(got - want) > 1e-6:
            problems.append(f"{name}: expected {want}, got {got}")
    expect("score, never visited", mine.score(0, 0, 0.5, 4, 1.5), 1.5)                  # 0 + 1.5 * 0.5 * 2 / 1
    expect("score, two visits", mine.score(-1, 2, 0.3, 9, 2), 0.1)                      # -0.5 + 2 * 0.3 * 3 / 3
    expect("score, no prior", mine.score(3, 4, 0, 100, 1.5), 0.75)
    for name, got, want in (("the second player to move", mine.results_from(1, 1, 3), [-1, 1, -1, 1]),
                            ("the first player lost", mine.results_from(-1, 4, 2), [-1, 1, -1]),
                            ("a draw", mine.results_from(0, 3, 1), [0, 0])):
        if got is None or [float(v) for v in got] != want:
            problems.append(f"results_from, {name}: expected {want}, got {got}")
    expect("loss, value only", mine.loss(0.5, -1, [1.0, 0.0], [1.0, 0.0]), 2.25)
    expect("loss, both", mine.loss(0.5, 1, [0.25] * 4, [0.5, 0.25, 0.25, 0]), 0.25 + 1.3862943611198906)      # ln 4
    return problems


if __name__ == "__main__":
    import sys
    try:
        found = grade(sys.modules[__name__])
    except NotImplementedError:
        found = ["at least one function is still empty"]
    print("\n".join(found) or "All tests pass.")
