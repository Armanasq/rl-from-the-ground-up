"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def check(update):
    q = [[5.0, 2.0], [3.0, 8.0]]
    update(q, 0, 0, 1.0, 1, False, 0.5, 0.5)            # target 1 + 0.5 * 8 = 5, no change
    if q != [[5.0, 2.0], [3.0, 8.0]]:
        return False
    update(q, 0, 1, 2.0, 1, False, 0.5, 0.5)            # target 2 + 4 = 6, halfway from 2 is 4
    if q != [[5.0, 4.0], [3.0, 8.0]]:
        return False
    update(q, 1, 0, 1.0, 1, True, 0.5, 0.5)             # an end: target 1, halfway from 3 is 2
    return q == [[5.0, 4.0], [2.0, 8.0]]


def first_bad(count, works):
    good, bad = 0, count - 1
    while bad - good > 1:
        middle = (good + bad) // 2
        if works(middle):
            good = middle
        else:
            bad = middle
    return bad
