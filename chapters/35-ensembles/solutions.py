"""Solutions of exercise.py."""


def split(means, variances):
    middle = sum(means) / len(means)
    return sum(variances) / len(variances), sum((m - middle) ** 2 for m in means) / len(means)


def dream_length(policy, model, gamma):
    if model <= 0:
        return None
    steps = 0
    while gamma ** steps * policy > model:
        steps += 1
    return steps
