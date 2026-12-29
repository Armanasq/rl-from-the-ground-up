"""Exercises of chapter 15. Fill in the functions, then run   python exercise.py"""
import sys


def target(reward, next_values, terminated, gamma):
    """The number the network should give for the action it took. next_values is the list of the target network's answers for the next state."""
    raise NotImplementedError


class Memory:
    """Keeps the last `size` rows. `rows()` returns them, oldest first."""

    def __init__(self, size):
        raise NotImplementedError

    def add(self, row):
        raise NotImplementedError

    def rows(self):
        raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    def remember():
        memory = module.Memory(3)
        for row in "abcde":
            memory.add(row)
        return "".join(memory.rows())

    problems = []
    for name, call, want in (("target", lambda: round(module.target(1, [3, 8], False, 0.99), 6), 8.92), ("target at an end", lambda: module.target(1, [3, 8], True, 0.99), 1),
                             ("target with bad prospects", lambda: module.target(-2, [-4, -6], False, 0.5), -4), ("Memory", remember, "cde")):
        try:
            got = call()
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
