"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def clone(pairs):
    table = {}
    for state in {s for s, _ in pairs}:
        actions = [a for s, a in pairs if s == state]
        table[state] = max(set(actions), key=actions.count)
    return table


def lost_steps(steps, mistake, back):
    lost = total = 0
    for _ in range(steps):
        lost = lost * (1 - back) + (1 - lost) * mistake
        total += lost
    return total


def new_data(visited, expert, data):
    return data + [(state, expert(state)) for state in visited]
