"""Fill in the three functions, then run this file.   python exercise.py"""
import numpy as np


def run_weights(target, driver):
    """target[t] and driver[t] are the probabilities of the action taken in step t, under the policy to be judged and under the
    driver of the log. Return the weight of the run after every step."""
    raise NotImplementedError


def one_correction(value, ratio, reward, gamma, rest, q):
    """One doubly robust step. value is the guess for the state, q the guess for the action taken, rest the estimate of the rest of the run."""
    raise NotImplementedError


def effective_runs(weights):
    """(sum of the weights)² divided by the sum of their squares."""
    raise NotImplementedError


TESTS = [("run_weights, all actions possible", lambda f: np.allclose(f.run_weights(np.array([1.0, 0.5, 1.0]), np.array([0.5, 0.25, 0.8])), [2, 4, 5])),
         ("run_weights, an action that the policy never takes", lambda f: np.allclose(f.run_weights(np.array([1.0, 0.0, 1.0]), np.array([0.5, 0.5, 0.5])), [2, 0, 0])),
         ("one_correction, an action that was better than guessed", lambda f: np.isclose(f.one_correction(4, 2, 10, 0.9, 0, 6), 12)),
         ("one_correction, an action that the policy never takes", lambda f: np.isclose(f.one_correction(4, 0, 10, 0.9, 5, 6), 4)),
         ("one_correction, the rest of the run is discounted", lambda f: np.isclose(f.one_correction(1, 1, -1, 0.5, 6, 1), 2)),
         ("effective_runs, equal weights", lambda f: np.isclose(f.effective_runs(np.ones(50)), 50)),
         ("effective_runs, one run has it all", lambda f: np.isclose(f.effective_runs(np.array([0, 0, 7.0, 0])), 1)),
         ("effective_runs, 3 and 1", lambda f: np.isclose(f.effective_runs(np.array([3.0, 1.0])), 1.6))]


def grade(module):
    problems = []
    for name, test in TESTS:
        try:
            ok = test(module)
        except NotImplementedError:
            ok = False
        if not ok:
            problems.append(name)
    return problems


if __name__ == "__main__":
    import sys
    wrong = grade(sys.modules[__name__])
    for name, _ in TESTS:
        print("not yet " if name in wrong else "right   ", name)
