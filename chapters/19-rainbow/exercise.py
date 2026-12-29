"""Exercise 3 of chapter 19. Fill in the three functions, then run   python exercise.py"""


def slide(picture, weights, constant):
    """picture and weights are lists of rows. Returns the answers of the filter as a list of rows, negative ones as 0."""
    raise NotImplementedError


def long_target(rewards, last_value, gamma):
    """The rewards of n moves, then the value of the state reached after them."""
    raise NotImplementedError


def visible(scatter, runs):
    """The smallest difference between two learners with `runs` networks each that shows up in 80 % of all studies: 2.8 standard errors.
    scatter is the standard deviation from network to network."""
    raise NotImplementedError


def grade(module):
    """Compares with answers worked out by hand. Returns a list of the problems found."""
    problems = []
    close = lambda a, b: len(a) == len(b) and all(len(x) == len(y) and all(abs(u - v) < 1e-9 for u, v in zip(x, y)) for x, y in zip(a, b))
    picture = [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 2]]
    if not close(module.slide(picture, [[1, 0], [0, 1]], 0), [[1, 0, 0], [0, 1, 2]]):
        problems.append("slide: the weights 1, 0 / 0, 1 on the small picture give 1, 0, 0 / 0, 1, 2")
    if not close(module.slide(picture, [[0, 0], [0, 3]], -4), [[0, 0, 0], [0, 0, 2]]):
        problems.append("slide: the constant is added before negative answers become 0")
    if abs(module.long_target([0, 1, 0], 8, 0.5) - 1.5) > 1e-9:
        problems.append("long_target: 0 + 0.5 + 0 + 8/8 = 1.5")
    if abs(module.long_target([2], 10, 0.9) - 11) > 1e-9:
        problems.append("long_target: with one reward it is the target of chapter 15, 2 + 9 = 11")
    if abs(module.visible(0.1, 8) - 0.14) > 1e-9:
        problems.append("visible: 0.1 and 8 runs give 2.8 * 0.1 * sqrt(2/8) = 0.14")
    return problems


if __name__ == "__main__":
    import sys

    try:
        found = grade(sys.modules["__main__"])
    except NotImplementedError:
        found = ["there is still a function to fill in"]
    print("\n".join(found) or "all correct")
