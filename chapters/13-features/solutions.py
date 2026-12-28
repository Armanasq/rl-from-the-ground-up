"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def active_tiles(x, grids, width):
    return [int(x / width + g / grids) for g in range(grids)]


def update(w, x, reward, x_new, terminated, alpha, gamma):
    value = sum(a * b for a, b in zip(w, x))
    target = reward
    if not terminated:
        target += gamma * sum(a * b for a, b in zip(w, x_new))
    for i in range(len(w)):
        w[i] += alpha * (target - value) * x[i]
