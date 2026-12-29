"""Solutions of chapter 34."""


def promise(model, reward, state, plan, gamma):
    total = 0
    for t, action in enumerate(plan):
        total += gamma ** t * reward(state, action)
        state = model(state, action)
    return total


def refit(plans, scores, keep):
    order = sorted(range(len(plans)), key=lambda i: scores[i], reverse=True)[:keep]
    columns = list(zip(*(plans[i] for i in order)))
    mean = [sum(c) / keep for c in columns]
    spread = [(sum((x - m) ** 2 for x in c) / keep) ** 0.5 for c, m in zip(columns, mean)]
    return mean, spread
