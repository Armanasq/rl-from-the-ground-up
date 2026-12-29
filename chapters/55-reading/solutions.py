"""Solutions of the code exercises of chapter 55."""


def wrong_rows(rows):
    return [name for name, score, random, human, printed in rows
            if abs(100 * (score - random) / (human - random) - printed) > 0.0051]


def fewest(old, new):
    gains = sorted(b - a for a, b in zip(old, new))      # the largest gain is last
    removed = 0
    while sum(gains) > 0:
        gains.pop()
        removed += 1
    return removed
