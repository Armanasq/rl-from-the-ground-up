"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def new_belief(belief, move, see):
    rooms = range(len(belief))
    after = [see[new] * sum(belief[old] * move[old][new] for old in rooms) for new in rooms]
    return [x / sum(after) for x in after]


def window(observations, k):
    padded = [0] * (k - 1) + list(observations)
    return [tuple(padded[t:t + k]) for t in range(len(observations))]
