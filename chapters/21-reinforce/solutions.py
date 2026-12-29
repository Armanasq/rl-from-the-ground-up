"""Solutions of the exercises of chapter 21."""


def weights(states, rewards, b, gamma):
    result, later = [], 0
    for state, reward in zip(reversed(states), reversed(rewards)):
        later = reward + gamma * later
        result.append(later - b[state])
    return result[::-1]


def others_average(totals):
    return [(sum(totals) - x) / (len(totals) - 1) for x in totals]


def best_baseline(p, q):
    length = [1 - 2 * x + sum(y * y for y in p) for x in p]
    heavy = [x * y for x, y in zip(p, length)]
    return sum(w * pay for w, pay in zip(heavy, q)) / sum(heavy)
