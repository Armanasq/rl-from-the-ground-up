"""Solutions of chapter 63. The text prints them, validate.py runs them against exercise.py."""


def careful(code):
    presses = 0
    for door, right in enumerate(code):
        if right == 1:                      # button 0 was wrong: this press, then back through all doors before this one
            presses += 1 + door
        presses += 1
    return presses


def novelty(history, picture):
    def chance(pictures):
        out = 1.0
        for i, part in enumerate(picture):
            out *= sum(p[i] == part for p in pictures) / len(pictures)
        return out
    before, after = chance(history), chance([*history, picture])
    return before * (1 - after) / (after - before) if before else 0
