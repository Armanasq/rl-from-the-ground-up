"""Solutions of the exercises of chapter 60, checked by validate.py."""


def read_dot(pixel, low, high):
    share = (pixel - low[0]) / (high[0] - low[0])
    return low[1] + share * (high[1] - low[1])


def change(walk, w, alpha, lam):
    predictions, new, trace = {"A": 0, **w, "G": 1}, dict(w), dict.fromkeys(w, 0)
    for now, after in zip(walk, walk[1:]):
        trace = {state: lam * value for state, value in trace.items()}
        trace[now] += 1
        for state in w:
            new[state] += alpha * (predictions[after] - predictions[now]) * trace[state]
    return new


def looks_like(published, studies, reading):
    return min(studies) - reading <= published <= max(studies) + reading
