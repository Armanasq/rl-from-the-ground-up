"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def update(q, state, action, reward,
           next_state, terminated, alpha, gamma):
    target = reward + (0 if terminated else gamma * max(q[next_state]))
    q[state][action] += alpha * (target - q[state][action])


def double_update(q, other, state, action, reward,
                  next_state, terminated, alpha, gamma):
    target = reward
    if not terminated:
        best = q[next_state].index(max(q[next_state]))
        target += gamma * other[next_state][best]
    q[state][action] += alpha * (target - q[state][action])
