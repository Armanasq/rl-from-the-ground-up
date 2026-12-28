"""Exercises of chapter 12. Fill in the functions, then run   python exercise.py"""
import sys


def n_step(rewards, values, t, n, gamma):
    """The n-step target of step t.

    rewards[k] is the reward of step k, and values[k] the present value of the state in which step k begins.
    values has one entry more than rewards. The last one belongs to the state after the run, and is 0 if that is an end.
    """
    raise NotImplementedError


def decayed_traces(visits, lam, gamma):
    """The traces after a run that was in these states, one after the other, as {state: trace}.

    A visit adds 1, and after each step all traces are multiplied by gamma times lam.
    Give the traces directly after the last visit, before they are multiplied again.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    rewards, values = [1, 2, 4], [10, 20, 30, 40]
    # n = 2 from step 0: 1 + 0.5 x 2 + 0.25 x 30 = 9.5; from step 2 only one step is left: 4 + 0.5 x 40 = 24
    # traces with gamma lam = 0.5: a 1 -> 0.5 -> 1.25, b 0.5
    for name, arguments, want in (("n_step", (rewards, values, 0, 2, 0.5), 9.5), ("n_step", (rewards, values, 2, 2, 0.5), 24.0), ("n_step", (rewards, values, 0, 9, 1), 47.0),
                                  ("decayed_traces", (["a", "b", "a"], 1.0, 0.5), {"a": 1.25, "b": 0.5}), ("decayed_traces", (["a", "b"], 0.0, 1.0), {"a": 0.0, "b": 1.0})):
        try:
            got = getattr(module, name)(*arguments)
        except (NotImplementedError, IndexError) as problem:
            got = None if isinstance(problem, NotImplementedError) else "IndexError"
        if got != want:
            problems.append(f"{name}: got {'nothing yet' if got is None else got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
