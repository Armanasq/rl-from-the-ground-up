"""Solutions of chapter 24, printed in the text and tested by validate.py."""


def gae(rewards, values, terminated, truncated, gamma, lam):
    credit, result = 0, []
    for t in reversed(range(len(rewards))):
        after = 0 if terminated[t] else gamma * values[t + 1]
        if terminated[t] or truncated[t]:
            credit = 0
        credit = rewards[t] + after - values[t] + gamma * lam * credit
        result.append(credit)
    return result[::-1]


def leaks(advantages):
    for terminated, truncated in ((True, False), (False, True)):
        ends = [False, terminated, False, False], [False, truncated, False, False]
        one = advantages([1, 1, 0, 1], [1, 2, 3, 4, 5], *ends, 0.9, 0.9)
        two = advantages([1, 1, 0, 100], [1, 2, 3, 70, 80], *ends, 0.9, 0.9)
        if list(one[:2]) != list(two[:2]):
            return True
    return False


def reach(gamma, lam, share):
    k = 0
    while (gamma * lam) ** k >= share:
        k += 1
    return k
