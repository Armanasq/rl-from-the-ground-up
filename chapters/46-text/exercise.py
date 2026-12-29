"""Exercises of chapter 46. Fill in the functions, then run   python exercise.py"""
import sys
from math import isclose


def next_token(numbers, temperature):
    """The probabilities of the tokens, from one number per token. numbers is a list. temperature 0 gives 1 to the largest."""
    raise NotImplementedError


def answer_probability(rows, tokens, first):
    """The probability of an answer.

    rows[t] is the list of probabilities that the writer gives after it has read tokens[0] to tokens[t].
    first is the place of the first token that the writer chose itself. The tokens before it are the question.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    half = [[0.5, 0.25, 0.25], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.0, 0.0, 1.0]]
    # exp(ln 3) = 3 against 1: shares 3/4 and 1/4; at temperature 1/2 the ratio is 9, at 2 it is the root of 3
    ln3, root = 1.0986122886681098, 3 ** 0.5
    for name, call, want in (("next_token", lambda: module.next_token([ln3, 0.0], 1), [0.75, 0.25]), ("next_token", lambda: module.next_token([ln3, 0.0], 0.5), [0.9, 0.1]),
                             ("next_token", lambda: module.next_token([ln3, 0.0], 2), [root / (1 + root), 1 / (1 + root)]), ("next_token", lambda: module.next_token([1.0, 3.0, 2.0], 0), [0, 1, 0]),
                             ("next_token", lambda: module.next_token([1000.0, 1000.0], 1), [0.5, 0.5]),
                             ("answer_probability", lambda: [module.answer_probability(half, [0, 1, 2, 2], 2)], [0.1 * 0.6]), ("answer_probability", lambda: [module.answer_probability(half, [0, 1, 2, 2], 1)], [0.25 * 0.1 * 0.6]),
                             ("answer_probability", lambda: [module.answer_probability(half, [2, 0, 1], 2)], [0.8])):
        try:
            got = list(call())
        except NotImplementedError:
            got = []
        except (OverflowError, ZeroDivisionError) as error:
            got = [type(error).__name__]
        if len(got) != len(want) or not all(isinstance(g, (int, float)) and isclose(g, w, abs_tol=1e-9) for g, w in zip(got, want)):
            problems.append(f"{name}: got {got or 'nothing yet'}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
