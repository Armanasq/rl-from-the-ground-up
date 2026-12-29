"""Solutions of chapter 23, printed in the text and tested by validate.py."""


def real_rows(over, terminated, truncated):
    real = []
    for ended, stopped in zip(terminated, truncated):
        real.append(not over)
        over = ended or stopped
    return real


def returns(rewards, values, terminated, truncated, gamma):
    later, result = values[-1], []
    for t in reversed(range(len(rewards))):
        if terminated[t]:
            later = 0
        elif truncated[t]:
            later = values[t + 1]
        later = rewards[t] + gamma * later
        result.append(later)
    return result[::-1]


def worth(likeness, moves):
    total = sum((1 - k / moves) * likeness ** k for k in range(1, moves))
    return moves / (1 + 2 * total)
