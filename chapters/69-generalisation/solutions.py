"""Solutions of the exercises of chapter 69, printed in the text and checked by validate.py."""
from math import comb


def count_flats(places, walls):
    return places * (places - 1) * comb(places - 2, walls)


def split_loss(promised, real, best_real):
    return promised - best_real, best_real - real


def randomised_plan(table, slips, low, high):
    inside = [k for k, slip in enumerate(slips) if low <= slip <= high]
    return max(range(len(table)), key=lambda plan: sum(table[plan][k] for k in inside))
