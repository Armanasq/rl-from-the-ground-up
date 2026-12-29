"""Solutions of the exercises of chapter 67, printed in the text and checked by validate.py."""


def one_step_losses(start, jobs, alpha):
    ends = [start - alpha * a * (start - c) for c, a in jobs]
    return [a / 2 * (end - c) ** 2 for end, (c, a) in zip(ends, jobs)]


def best_waiting_place(jobs, alpha):
    weights = [a * (1 - alpha * a) ** 2 for c, a in jobs]
    return sum(w * c for w, (c, a) in zip(weights, jobs)) / sum(weights)


def combined_move(counts, prices):
    promise = lambda events: sum(n * p for n, p in zip(events, prices))
    best = [max(promise(plan[move]) for plan in counts) for move in range(len(counts[0]))]
    return best.index(max(best)), max(best)
