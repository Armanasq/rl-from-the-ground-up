"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def coin(one, other, limit):
    share = (limit - other[1]) / (one[1] - other[1])
    total = share * one[0] + (1 - share) * other[0]
    return share, total, (one[0] - other[0]) / (one[1] - other[1])


def worst_part(runs, share):
    worst = sorted(runs)[:round(share * len(runs))]
    return sum(worst) / len(worst)


def new_price(price, falls, runs, limit, rate):
    return max(0, price + rate * (falls / runs - limit))
