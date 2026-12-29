"""Solutions of exercise.py. validate.py checks them; the text prints them."""
from collections import Counter


def points_to_come(points):
    return [sum(points[i:]) for i in range(len(points))]


def moves_for(runs, wish):
    nearest = min((total for _, total in runs), key=lambda total: abs(total - wish))
    count = Counter(move for move, total in runs if total == nearest)
    return {move: n / count.total() for move, n in count.items()}


def average_after(shares, value):
    return sum(share * value[move] for move, share in shares.items())
