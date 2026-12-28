"""Solutions of chapter 01's exercises, checked by validate.py."""


def given(distribution, event):
    kept = {x: p for x, p in distribution.items() if event(x)}
    whole = sum(kept.values())
    return {x: p / whole for x, p in kept.items()}


def standard_error(samples):
    n = len(samples)
    mean = sum(samples) / n
    variance = sum((x - mean) ** 2 for x in samples) / (n - 1)
    return (variance / n) ** 0.5
