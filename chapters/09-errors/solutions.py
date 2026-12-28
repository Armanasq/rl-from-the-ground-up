"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def learn(v, steps, alpha, gamma):
    for state, reward, new, terminated, truncated in steps:
        target = reward + (0 if terminated else gamma * v[new])
        v[state] += alpha * (target - v[state])


def errors(v, steps, gamma):
    return [reward + (0 if terminated else gamma * v[new]) - v[state]
            for state, reward, new, terminated, truncated in steps]
