"""Solutions of the two functions in exercise.py. validate.py checks them; the text prints them."""
import numpy as np


def ever(P, start, goal):
    P = P.copy()
    P[goal] = 0
    P[goal, goal] = 1
    stay = np.isclose(np.diag(P), 1)
    if stay[start]:
        return float(start == goal)
    Q, into = P[np.ix_(~stay, ~stay)], P[~stay, goal]
    answer = np.linalg.solve(np.eye(len(Q)) - Q, into)
    return answer[np.flatnonzero(~stay).tolist().index(start)]


def fit(episodes, places):
    counts = np.zeros((len(places), len(places)))
    for episode in episodes:
        for here, there in zip(episode, episode[1:]):
            counts[places.index(here), places.index(there)] += 1
    departures = counts.sum(axis=1, keepdims=True)
    return counts / np.maximum(departures, 1)
