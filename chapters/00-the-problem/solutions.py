"""Solutions to exercise.py, printed in the chapter."""


def corridor_step(place, action):
    new = max(place - 1, 0) if action == "left" else place + 1
    if new == 4:
        return new, 5, True
    return new, -1, False


def totals_to_come(rewards):
    after, result = 0, []
    for reward in reversed(rewards):
        after += reward
        result.append(after)
    return result[::-1]
