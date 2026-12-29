"""Exercise 4 of chapter 17. Fill in the three functions, then run   python exercise.py"""


def chances(errors, kappa, floor):
    """The chance of each stored step to be drawn. `errors` is a list of TD errors, some may be negative."""
    raise NotImplementedError


def weights(chance, beta):
    """The importance weights of all stored steps, divided by the largest of them."""
    raise NotImplementedError


def find(node, draw):
    """`node` is a sum tree as a list, node[1] is the root and node[0] is not used. Returns the number of the leaf, from 0."""
    raise NotImplementedError


def grade(answer):
    """All expected numbers were worked out by hand."""
    close = lambda a, b: len(a) == len(b) and all(abs(x - y) < 1e-6 for x, y in zip(a, b))
    tree, big = [None, 10, 4, 6, 3, 1, 4, 2], [None, 16, 10, 6, 4, 6, 1, 5, 1, 3, 2, 4, 1, 0, 0, 5]
    tests = [("errors 3, -1, 4, 2 with kappa 1", lambda: close(answer.chances([3, -1, 4, 2], 1, 0), [.3, .1, .4, .2])),
             ("errors 1, 4, 9 with kappa 1/2", lambda: close(answer.chances([1, -4, 9], 0.5, 0), [1 / 6, 1 / 3, 1 / 2])),
             ("kappa 0 gives equal chances", lambda: close(answer.chances([5, 0, 1, 2], 0, 0.1), [.25] * 4)),
             ("the floor keeps a step with error 0", lambda: close(answer.chances([0, 2], 1, 1), [.25, .75])),
             ("weights with beta 1", lambda: close(answer.weights([.3, .1, .4, .2], 1), [1 / 3, 1, .25, .5])),
             ("weights with beta 1/2", lambda: close(answer.weights([.1, .4, .5], 0.5), [1, .5, 0.4472135955])),
             ("beta 0 changes nothing", lambda: close(answer.weights([.3, .1, .6], 0), [1, 1, 1])),
             ("tree with 4 leaves", lambda: [answer.find(tree, d) for d in (0, 2.9, 3, 3.5, 4, 7, 7.9, 8, 9.9)] == [0, 0, 1, 1, 2, 2, 2, 3, 3]),
             ("tree with 8 leaves", lambda: [answer.find(big, d) for d in (0.5, 1, 4, 6, 10.5, 11, 15.5)] == [0, 1, 2, 3, 4, 7, 7])]
    failed = []
    for name, test in tests:
        try:
            ok = test()
        except NotImplementedError:
            ok = False
        if not ok:
            failed.append(name)
    return failed


if __name__ == "__main__":
    import sys
    problems = grade(sys.modules[__name__])
    print("All right." if not problems else "Not yet: " + "; ".join(problems))
