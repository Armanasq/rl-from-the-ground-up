"""Exercise 3 of chapter 33. Fill in the three functions, then run   python exercise.py

A game is an object with score(state), moves(state) and play(state, move) as in scratch.py. The expected numbers below were
worked out by hand.
"""


def solve(game, state):
    """The value of a position for the player to move, if both sides play perfectly."""
    raise NotImplementedError


def score(average, n, parent_n, c):
    """The number by which the tree policy ranks a child."""
    raise NotImplementedError


def tell(counts, totals, value):
    """counts and totals belong to the nodes of a path from the root to the new node.

    value is the result for the player to move in the new node. Every total belongs to the player who moved into its node.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- tests, no need to change anything below
class Matches:
    """Some matches lie on the table. In turn, each player takes one or two. Whoever takes the last one wins."""

    def score(self, left):
        return -1 if left == 0 else None

    def moves(self, left):
        return [k for k in (1, 2) if k <= left]

    def play(self, left, k):
        return left - k


def grade(mine):
    problems = []

    def expect(name, got, want):
        if got is None or abs(got - want) > 1e-9:
            problems.append(f"{name}: expected {want}, got {got}")
    for left, value in ((1, 1), (2, 1), (3, -1), (4, 1), (5, 1), (6, -1), (9, -1), (10, 1)):
        expect(f"solve, {left} matches", mine.solve(Matches(), left), value)
    expect("score with c = 0", mine.score(0.25, 4, 20, 0), 0.25)
    expect("score, 1 visit of 1", mine.score(-0.5, 1, 1, 2), -0.5)                     # ln 1 = 0
    expect("score, 4 visits of e^4", mine.score(0.25, 4, 2.718281828459045 ** 4, 1.5), 1.75)       # 0.25 + 1.5 * sqrt(4 / 4)
    counts, totals = [3, 1, 0], [0, 1, 0]
    mine.tell(counts, totals, 1)                                 # the player to move in the new node has won
    for name, got, want in zip(("count of the root", "count of the child", "count of the new node", "total of the root", "total of the child", "total of the new node"),
                               counts + totals, (4, 2, 1, -1, 2, -1)):
        expect(f"tell, {name}", got, want)
    return problems


if __name__ == "__main__":
    import sys
    try:
        found = grade(sys.modules[__name__])
    except NotImplementedError:
        found = ["at least one function is still empty"]
    print("\n".join(found) or "All tests pass.")
