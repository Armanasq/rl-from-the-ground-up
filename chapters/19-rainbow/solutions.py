"""Solutions to exercise 3 of chapter 19."""


def slide(picture, weights, constant):
    k = len(weights)
    places = range(len(picture) - k + 1), range(len(picture[0]) - k + 1)
    total = lambda r, c: sum(weights[i][j] * picture[r + i][c + j] for i in range(k) for j in range(k))
    return [[max(0, total(r, c) + constant) for c in places[1]] for r in places[0]]


def long_target(rewards, last_value, gamma):
    total = last_value
    for reward in reversed(rewards):
        total = reward + gamma * total
    return total


def visible(scatter, runs):
    return 2.8 * scatter * (2 / runs) ** 0.5
