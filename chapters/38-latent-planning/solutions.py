"""The solution of exercise 2, printed in the text."""
import math


def promise(rewards, end_value, gamma):
    return sum(gamma ** t * r for t, r in enumerate(rewards)) + gamma ** len(rewards) * end_value


def weigh(promises, sharp):
    top = max(promises)
    powers = [math.exp(sharp * (p - top)) for p in promises]
    return [p / sum(powers) for p in powers]


def first_move(new, reward, value, length, gamma, state):
    def best(s, left):
        return value[s] if left == 0 else max(after(s, a, left) for a in range(len(new[s])))

    def after(s, a, left):
        return reward[s][a] + gamma * best(new[s][a], left - 1)

    promises = [after(state, a, length) for a in range(len(new[state]))]
    return promises.index(max(promises))
