"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def target(q, reward, new, terminated, gamma):
    return reward + (0 if terminated else gamma * max(q[new]))


def replay(q, book, pairs, alpha, gamma):
    for state, action in pairs:
        error = target(q, *book[state, action], gamma) - q[state][action]
        q[state][action] += alpha * error


def curious_target(q, reward, new, terminated, gamma, kappa, now, last):
    bonus = kappa * (now - last) ** 0.5
    return target(q, reward + bonus, new, terminated, gamma)


def urgent(q, book, state, gamma, threshold):
    found = []
    for (s, a), (reward, new, terminated) in book.items():
        if new == state and not terminated:
            change = abs(target(q, reward, new, terminated, gamma) - q[s][a])
            if change > threshold:
                found.append((change, (s, a)))
    return sorted(found, reverse=True)
