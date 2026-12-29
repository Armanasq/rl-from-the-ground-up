"""Solutions of the code exercises of chapter 57."""


def middle_half(x):
    x, cut = sorted(x), len(x) // 4
    middle = x[cut:len(x) - cut]
    return sum(middle) / len(middle)


def chance_to_beat(x, y):
    points = [1 if a > b else 0.5 if a == b else 0 for a in x for b in y]
    return sum(points) / len(points)


def chance_of_a_find(k, level=0.05):
    return 1 - (1 - level) ** k
