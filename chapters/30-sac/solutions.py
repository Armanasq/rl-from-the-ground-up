import math


def soft_max(q, alpha):
    top = max(q)
    return top + alpha * math.log(sum(math.exp((x - top) / alpha) for x in q))


def soft_target(reward, terminated, q1, q2, log_p, alpha, gamma):
    return reward + (0 if terminated else gamma * (min(q1, q2) - alpha * log_p))


def new_log_alpha(log_alpha, log_ps, goal, size):
    entropy = -sum(log_ps) / len(log_ps)
    return log_alpha - size * math.exp(log_alpha) * (entropy - goal)


def goal_in_motor_units(goal, lows, highs):
    return goal + sum(math.log((high - low) / 2) for low, high in zip(lows, highs))
