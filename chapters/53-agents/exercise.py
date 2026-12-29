"""Exercises of chapter 53. Fill in the functions, then run   python exercise.py"""
import sys

import numpy as np


def worth_asking(able, price, fails):
    """True if a writer that is right with probability able should ask a tool with this price, which fails with probability fails. An answer pays 1 if it is right, a result of the tool is always right."""
    raise NotImplementedError


def who_wrote(text, question):
    """One letter for each character: q for the question at the start, t for the reply of the tool (from < to > after a question mark), w for the writer.
    The tool replies to the first three question marks. Example: who_wrote("2+3=?<5>5.", "2+3=") is "qqqqwtttww". A bracket that does not follow a question mark was written by the writer."""
    raise NotImplementedError


def credit_of_run(pay, wrote):
    """pay: one payment for each character, wrote: the letters of who_wrote. Return the sum of all payments from each character to the end, and 0 where the writer did not write."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    cases = [("worth_asking", (0.7, 0.2, 0.25), True), ("worth_asking", (0.75, 0.2, 0.25), False), ("worth_asking", (0.0, 0.8, 0.25), False), ("worth_asking", (0.4, 0.2, 0.6), True),          # 0.75 x 0.3 = 0.225 > 0.2, 0.75 x 0.25 = 0.1875
             ("who_wrote", ("2+3=?<5>5.", "2+3="), "qqqqwtttww"), ("who_wrote", ("2+3=?<>?<5>5.", "2+3="), "qqqqwttwtttww"), ("who_wrote", ("2+3=<5>5.", "2+3="), "qqqqwwwww"), ("who_wrote", ("2+3=?<>?<>?<>?<5>5.", "2+3="), "qqqqwttwttwttwwwwww"), ("who_wrote", ("2+3=5.", "2+3="), "qqqqww"),
             ("credit_of_run", ([0, 0, 0, 0, -0.2, 0, 0, 0, 0, 1], "qqqqwtttww"), [0, 0, 0, 0, 0.8, 0, 0, 0, 1, 1]),
             ("credit_of_run", ([0, -0.2, 0, 0, -0.2, 0, 0, 0, 0, 1], "qwttwtttww"), [0, 0.6, 0, 0, 0.8, 0, 0, 0, 1, 1])]
    for name, given, want in cases:
        try:
            got = getattr(module, name)(*given)
        except NotImplementedError:
            got = None
        same = got is not None and (np.shape(got) == np.shape(want) and np.allclose(got, want) if isinstance(want, list) else got == want)
        if not same:
            problems.append(f"{name}{given}: got {'nothing yet' if got is None else got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
