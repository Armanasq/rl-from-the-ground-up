"""Solutions for exercise.py of chapter 28, printed in the text."""


def uphill(s, a, p, q=3.0, r=4.0, gamma=0.8):
    return -2 * r * a - 2 * gamma * p * (s + a)


def target(reward, terminated, goal_value, gamma):
    return reward + gamma * (not terminated) * goal_value


def follow(old, new, tau):
    return (1 - tau) * old + tau * new


def climb(k, states, p, step):
    slopes = [-s * uphill(s, -k * s, p) for s in states]
    return k + step * sum(slopes) / len(slopes)
