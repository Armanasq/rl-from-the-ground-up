"""Solutions of the two functions in exercise.py. validate.py checks them; the text prints them."""


def momentum(w, gradient, step_size, keep, steps):
    move = 0.0
    for _ in range(steps):
        move = keep * move - step_size * gradient(w)
        w = w + move
    return w


def huber_gradient(w, X, y, limit):
    error = (X @ w - y).clip(-limit, limit)
    return X.T @ error / len(y)
