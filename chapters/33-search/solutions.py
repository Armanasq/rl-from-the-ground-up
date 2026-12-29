"""The printed solutions of exercise.py."""
import math


def solve(game, state):
    value = game.score(state)
    if value is None:
        value = max(-solve(game, game.play(state, move))
                    for move in game.moves(state))
    return value


def score(average, n, parent_n, c):
    return average + c * math.sqrt(math.log(parent_n) / n)


def tell(counts, totals, value):
    for k in reversed(range(len(counts))):
        value = -value
        counts[k] += 1
        totals[k] += value
