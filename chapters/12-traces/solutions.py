"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def n_step(rewards, values, t, n, gamma):
    end = min(t + n, len(rewards))
    target = gamma ** (end - t) * values[end]
    return target + sum(gamma ** (k - t) * rewards[k]
                        for k in range(t, end))


def decayed_traces(visits, lam, gamma):
    trace = {}
    for state in visits:
        trace = {other: gamma * lam * x for other, x in trace.items()}
        trace[state] = trace.get(state, 0) + 1
    return trace
