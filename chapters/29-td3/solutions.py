"""Solutions for exercise.py of chapter 29, printed in the text."""


def clip_noise(noise, limit):
    return max(-limit, min(limit, noise))


def td3_target(reward, terminated, first, second, gamma):
    return reward + gamma * (not terminated) * min(first, second)


def is_actor_step(step, delay):
    return step % delay == 0


def overestimation(promises, returns):
    return sum(p - r for p, r in zip(promises, returns)) / len(returns)
