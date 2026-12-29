"""One way to solve the exercises of chapter 14. validate.py runs them through exercise.py."""


def predict(x, w, b, a, c):
    return c + sum(a_i * max(w_i * x + b_i, 0) for w_i, b_i, a_i in zip(w, b, a))


def slopes(x, w, b, a, c, target):
    z = w * x + b
    hidden, on = max(z, 0), float(z > 0)
    error = 2 * (a * hidden + c - target)           # slope of the square
    return error * a * on * x, error * a * on, error * hidden, error
