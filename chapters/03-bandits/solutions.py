"""Solutions of the two functions in exercise.py. validate.py checks them; the text prints them."""


def optimistic(start, tried, average):
    return (start + tried * average) / (1 + tried)


def posterior(prior, charged, failed):
    joint = {q: p * q ** charged * (1 - q) ** failed
             for q, p in prior.items()}
    whole = sum(joint.values())
    return {q: p / whole for q, p in joint.items()}
