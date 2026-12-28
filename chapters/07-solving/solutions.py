"""Solution of exercise.py. validate.py checks it; the text prints it."""


def solve(model, gamma, tolerance=1e-10):
    v = {state: 0.0 for state in model}

    def q(state, action):
        return sum(p * (reward + gamma * v.get(new, 0))
                   for p, new, reward in model[state][action])

    change = tolerance + 1
    while change > tolerance:
        change = 0
        for state in model:
            best = max(q(state, action) for action in model[state])
            change = max(change, abs(best - v[state]))
            v[state] = best
    return v, {state: max(model[state], key=lambda a: q(state, a))
               for state in model}
