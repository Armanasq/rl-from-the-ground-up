"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def state_value(choices, q):
    return sum(p * q[action] for action, p in choices.items())


def average_returns(episodes, gamma):
    seen = {}
    for episode in episodes:
        later = 0.0
        for room, reward in reversed(episode):
            later = reward + gamma * later
            seen.setdefault(room, []).append(later)
    return {room: sum(found) / len(found) for room, found in seen.items()}
