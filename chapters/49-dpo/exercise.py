"""Exercises of chapter 49. Fill in the functions, then run   python exercise.py"""
import sys
from math import isclose


def pair_loss(new_w, new_l, first_w, first_l, beta):
    """The loss of DPO for one pair. Each of the first four is a list with the logarithms of the probabilities of the tokens of an answer:
    new or first for the writer and the reference, w or l for the preferred answer and the other one. It has to work for gaps like -2000 too."""
    raise NotImplementedError


def pair_force(gap, beta):
    """How strongly the pair pushes ln(probability of the preferred answer) up: minus the derivative of the loss for the gap."""
    raise NotImplementedError


def hidden_scores(p, q, beta):
    """p: the reference, q: a policy, both lists. Return the scores for which q is the best policy with the penalty beta, shifted so that the first one is 0."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    # 0.3 = 0.6 x 0.5 against 0.2 = 0.4 x 0.5, and 0.1 against 0.2: the gap is ln 1.5 - ln 0.5 = ln 3, so sigmoid(gap) = 3/4 and the loss is ln(4/3)
    a, b, c, d = [-0.5108256237659907, -0.6931471805599453], [-2.302585092994046], [-0.916290731874155, -0.6931471805599453], [-1.6094379124341003]
    cases = [("pair_loss", (a, b, c, d, 1.0), 0.28768207245178085), ("pair_loss", (a, b, c, d, 2.0), 0.10536051565782628), ("pair_loss", (c, d, c, d, 0.3), 0.6931471805599453),
             ("pair_loss", ([-2000.0], [0.0], [0.0], [0.0], 1.0), 2000.0), ("pair_force", (0.0, 0.5), 0.25), ("pair_force", (1.0986122886681098, 1.0), 0.25), ("pair_force", (1.0986122886681098, 2.0), 0.2),
             ("hidden_scores", ([0.5, 0.5], [0.25, 0.75], 1.0), [0.0, 1.0986122886681098]), ("hidden_scores", ([0.2, 0.4, 0.4], [0.2, 0.4, 0.4], 3.0), [0.0, 0.0, 0.0]),
             ("hidden_scores", ([0.5, 0.25, 0.25], [0.2, 0.4, 0.4], 0.5), [0.0, 0.6931471805599453, 0.6931471805599453])]        # 0.4 / 0.25 against 0.2 / 0.5 is 4 to 1, and half of ln 4 is ln 2
    for name, given, want in cases:
        want = want if isinstance(want, list) else [want]
        try:
            got = getattr(module, name)(*given)
            got = list(got) if isinstance(got, (list, tuple)) else [got]
        except NotImplementedError:
            got = []
        except (OverflowError, ZeroDivisionError, ValueError) as error:
            got = [type(error).__name__]
        if len(got) != len(want) or not all(isinstance(g, (int, float)) and isclose(g, w, abs_tol=1e-6) for g, w in zip(got, want)):
            problems.append(f"{name}{given}: got {got or 'nothing yet'}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
