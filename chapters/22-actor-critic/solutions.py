"""Solutions of the exercises of chapter 22."""
import math


def td_error(reward, value, next_value, terminated, gamma):
    return reward + (0 if terminated else gamma * next_value) - value


def step(h, v, state, action, reward, next_state, terminated, alpha, beta, gamma):
    error = td_error(reward, v[state], v[next_state], terminated, gamma)
    weights = [math.exp(x) for x in h[state]]
    for b, w in enumerate(weights):
        h[state][b] += alpha * error * ((b == action) - w / sum(weights))
    v[state] += beta * error


def best_policy(q, bonus):
    e = [math.exp((x - max(q)) / bonus) for x in q]
    return [x / sum(e) for x in e]
