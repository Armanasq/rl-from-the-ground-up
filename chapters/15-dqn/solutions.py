"""Solutions of the exercises of chapter 15."""


def target(reward, next_values, terminated, gamma):
    return reward if terminated else reward + gamma * max(next_values)


class Memory:
    def __init__(self, size):
        self.size, self.list = size, []

    def add(self, row):
        self.list.append(row)
        if len(self.list) > self.size:
            self.list.pop(0)

    def rows(self):
        return self.list
