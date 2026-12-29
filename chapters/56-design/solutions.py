"""Solutions of the code exercises of chapter 56."""
import math


def plan_runs(spread, effect, reach=0.84):
    return math.ceil(2 * (1.96 + reach) ** 2 * (spread / effect) ** 2)


def fair_choice(scores):
    return max(sorted(scores), key=lambda size: sum(scores[size]) / len(scores[size]))


def says(low, high, matters):
    if low > 0 or high < 0:
        return "difference"
    return "no difference that matters" if -matters < low and high < matters else "undecided"
