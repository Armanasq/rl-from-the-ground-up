"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def target(reward, next_room, terminated, truncated, worth):
    return reward + (0 if terminated else worth[next_room])


class Corridor:
    def __init__(self, limit=None):
        self.limit = limit

    def reset(self, seed=None):
        self.field, self.moves = 2, 0
        return self.field, {}

    def step(self, action):
        self.field += 1 if action == "right" else -1
        self.moves += 1
        terminated = self.field in (0, 4)
        truncated = not terminated and self.moves == self.limit
        return self.field, int(self.field == 4), terminated, truncated, {}
