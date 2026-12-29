"""Solutions of the exercises of chapter 61, checked by validate.py."""


def answerable(spread, runs, matters):
    return 2.8 * spread * (2 / runs) ** 0.5 <= matters


def bad_later(bad, moment):
    then = [run[-1] for run in bad if run[moment]]
    otherwise = [run[-1] for run in bad if not run[moment]]
    return sum(then) / len(then), sum(otherwise) / len(otherwise)


def hand_over(tables, share):
    tail = tables[len(tables) - int(share * len(tables)):]
    return {pair: sum(table[pair] for table in tail) / len(tail) for pair in tail[0]}
