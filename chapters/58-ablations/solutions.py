"""Solutions of the code exercises of chapter 58."""


def remove_one(means):
    parts = len(next(iter(means)))
    full = (1,) * parts
    return [means[full] - means[full[:i] + (0,) + full[i + 1:]] for i in range(parts)]


def interaction_of_two(none, first, second, both):
    return (both - second) - (first - none)


def tuned_and_fresh(tuning, fresh):
    winner = max(range(len(tuning)), key=lambda i: tuning[i])
    return tuning[winner], fresh[winner]
