"""Exercises of chapter 59. Fill in the functions, then run   python exercise.py

`check` gets a function update(q, state, action, reward, new, terminated, alpha, gamma) that should do one step of
Q-learning on the table q, in place. q is a list of rows, one number per action. Return True if it is right.
"""
import sys


def check(update):
    raise NotImplementedError


def first_bad(count, works):
    """Versions 0 to count - 1 are in the order in which they were written. works(k) tests version k and takes an hour.

    Version 0 works, the last one does not. Return the first version that does not work, with as few tests as you can.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- do not read on before you have written check
def learner(best=max, end=True, reward_too=1.0, only=True, sign=1, add=False):
    def update(q, state, action, reward, new, terminated, alpha, gamma):
        later = 0 if terminated and end else gamma * best(q[new])
        error = reward_too * reward + later - q[state][action]
        if add:
            q[state][action] += error
        elif only:
            q[state][action] += sign * alpha * error
        else:
            q[state] = [value + alpha * error for value in q[state]]
    return update


def discounts(q, state, action, reward, new, terminated, alpha, gamma):
    q[state][action] += alpha * (gamma * (reward + (0 if terminated else max(q[new]))) - q[state][action])


RIGHT = learner()
WRONG = {
    "goes on after an end": learner(end=False),
    "takes the first action's value of the next state": learner(best=lambda row: row[0]),
    "takes the smallest value of the next state": learner(best=min),
    "ignores the reward": learner(reward_too=0.0),
    "discounts the reward": discounts,
    "changes every action of the row": learner(only=False),
    "moves away from the target": learner(sign=-1),
    "forgets the step size": learner(add=True),
}


def grade(module):
    problems = []
    try:
        if module.check(RIGHT) is not True:
            problems.append("check: says that a right update is wrong")
        problems += [f"check: does not notice an update that {name}" for name, update in WRONG.items() if module.check(update)]
    except NotImplementedError:
        problems.append("check: nothing yet")
    try:
        for count, bad in ((2, 1), (64, 1), (64, 40), (64, 63), (65, 33)):
            asked = []
            got = module.first_bad(count, lambda k: asked.append(k) or k < bad)
            if got != bad:
                problems.append(f"first_bad: {count} versions, got {got}, expected {bad}")
            elif len(asked) > 6:                                      # 2 ** 6 = 64 places are left at the start
                problems.append(f"first_bad: right, but with {len(asked)} tests for {count} versions. 6 are enough")
    except NotImplementedError:
        problems.append("first_bad: nothing yet")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
