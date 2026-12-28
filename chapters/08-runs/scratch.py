"""The code of chapter 08, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example and writes data/cards.json for the page
"""
import json
import random
from pathlib import Path

import numpy as np

CARDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10]      # 1 is an ace


class Cards:
    """The card game. A state is (sum, dealer's card, ace counted as 11)."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def draw(self, total, soft):
        """Add a card. An ace counts 11 as long as that is not too much."""
        card = self.rng.choice(CARDS)
        total += card
        if card == 1 and total + 10 <= 21:
            return total + 10, True
        if total > 21 and soft:
            return total - 10, False
        return total, soft

    def reset(self, state=None):
        """A random deal, or the given state."""
        if state is None:
            total, soft = 0, False
            while total < 12:                            # below 12 a card never hurts
                total, soft = self.draw(total, soft)
            state = total, self.rng.choice(CARDS), soft
        self.state = state
        return self.state, {}

    def step(self, action):
        total, dealer, soft = self.state
        if action == "hit":
            total, soft = self.draw(total, soft)
            self.state = total, dealer, soft
            lost = total > 21
            return self.state, -1 if lost else 0, lost, False, {}
        mine, (total, soft) = total, (11, True) if dealer == 1 else (dealer, False)
        while total < 17:
            total, soft = self.draw(total, soft)
        reward = 1 if total > 21 or mine > total else -1 if mine < total else 0
        return self.state, reward, True, False, {}


STATES = [(total, dealer, soft) for soft in (False, True)
          for total in range(12, 22) for dealer in range(1, 11)]


# ---------------------------------------------------------------- the value of a rule
def play(env, rule, state=None):
    """One hand: the states and actions, and the reward at the end."""
    state, _ = env.reset(state)
    steps, over = [], False
    while not over:
        action = rule(state)
        steps.append((state, action))
        state, reward, over, _, _ = env.step(action)
    return steps, reward


def careless(state):
    """Stick on 20 and 21 only."""
    return "stick" if state[0] >= 20 else "hit"


def predict(env, rule, hands):
    """The average result after each state, and its number of visits."""
    value, visits = {}, {}
    for _ in range(hands):
        steps, result = play(env, rule)
        for state, _ in steps:
            visits[state] = visits.get(state, 0) + 1
            old = value.get(state, 0.0)
            value[state] = old + (result - old) / visits[state]
    return value, visits


# ---------------------------------------------------------------- finding a better rule
def control(env, hands, epsilon=0.1):
    """Average results per state and action, and play what looks best."""
    q, visits = {}, {}

    def rule(state):
        if env.rng.random() < epsilon:
            return env.rng.choice(["hit", "stick"])
        return max(("stick", "hit"), key=lambda a: q.get((state, a), 0.0))

    for _ in range(hands):
        steps, result = play(env, rule)
        for pair in steps:
            visits[pair] = visits.get(pair, 0) + 1
            old = q.get(pair, 0.0)
            q[pair] = old + (result - old) / visits[pair]
    return q, visits


# ---------------------------------------------------------------- learning from somebody else's hands
def coin(env):
    return lambda state: env.rng.choice(["hit", "stick"])


def weigh(steps, rule):
    """How much likelier the hand is under the rule than the coin."""
    weight = 1.0
    for state, action in steps:
        weight *= (rule(state) == action) / 0.5
    return weight


# ---------------------------------------------------------------- the exact answer, for comparison
def exact(rule=None):
    """q of every state from the probabilities of the cards; the best rule if none is given."""
    share = {card: CARDS.count(card) / 13 for card in set(CARDS)}

    def add(total, soft, card):
        total += card
        if card == 1 and total + 10 <= 21:
            return total + 10, True
        return (total - 10, False) if total > 21 and soft else (total, soft)

    def dealer_ends(total, soft):
        if total >= 17:
            return {min(total, 22): 1.0}
        ends = {}
        for card, p in share.items():
            for end, w in dealer_ends(*add(total, soft, card)).items():
                ends[end] = ends.get(end, 0) + p * w
        return ends

    q = {}
    for card in range(1, 11):
        ends = dealer_ends(*((11, True) if card == 1 else (card, False)))
        for soft, totals in ((False, range(21, 11, -1)), (True, range(21, 11, -1))):
            for total in totals:                         # hard hands first: a soft one can turn hard
                state = total, card, soft
                q[state, "stick"] = sum(w * ((end == 22 or total > end) - (end != 22 and total < end)) for end, w in ends.items())
                hit = 0.0
                for new, p in share.items():
                    after, still = add(total, soft, new)
                    if after > 21:
                        hit -= p
                    else:
                        nxt = after, card, still
                        hit += p * (q[nxt, rule(nxt)] if rule else max(q[nxt, "stick"], q[nxt, "hit"]))
                q[state, "hit"] = hit
    return q


def off_policy(env, hands, state=(13, 2, True)):
    """Two estimates for the careless rule from hands played by the coin."""
    total, weights = 0.0, 0.0
    ordinary, weighted = [], []
    for n in range(1, hands + 1):
        steps, result = play(env, coin(env), state)
        w = weigh(steps, careless)
        total += w * result
        weights += w
        ordinary.append(total / n)
        weighted.append(total / weights if weights else 0.0)
    return ordinary, weighted


def loop(rng):
    """The robot that may never leave: one weighted result, by the coin."""
    weight = 1.0
    while rng.random() < 0.5:                            # the coin says left
        weight *= 2
        if rng.random() < 0.1:
            return weight                                # the end, reward 1
    return 0.0                                           # it said right


# ---------------------------------------------------------------- a run that passes a room twice
def room_returns(rooms, rewards, first):
    """The returns that count for each room: after its first visit, or after every one."""
    found, later = {}, 0.0
    for room, reward in zip(reversed(rooms), reversed(rewards)):
        later += reward
        if first:
            found[room] = [later]                        # an earlier visit overwrites a later one
        else:
            found.setdefault(room, []).append(later)
    return found


def deals():
    """The probability of every state at the start of a hand, exactly."""
    start, open_hands = {}, {(0, False): 1.0}
    while open_hands:
        (total, soft), p = open_hands.popitem()
        if total >= 12:
            start[total, soft] = start.get((total, soft), 0) + p
            continue
        for card in CARDS:
            new, still = total + card, soft
            if card == 1 and new + 10 <= 21:
                new, still = new + 10, True
            open_hands[new, still] = open_hands.get((new, still), 0) + p / 13
    return {(total, dealer, soft): start[total, soft] * CARDS.count(dealer) / 13 for total, dealer, soft in STATES}


def greedy(q):
    return lambda state: max(("stick", "hit"), key=lambda a: q.get((state, a), 0.0))


def worth(q, rule, start):
    """The average result of a hand, from exact values and the chances of the deals."""
    return sum(p * q[state, rule(state)] for state, p in start.items())


if __name__ == "__main__":
    best, theirs, start = exact(), exact(careless), deals()
    print("13 with an ace as 11, against a 2, careless rule:", round(theirs[(13, 2, True), "hit"], 4))
    print("a hand is worth", round(worth(theirs, careless, start), 3), "with the careless rule and", round(worth(best, greedy(best), start), 3), "at best")
    env = Cards(seed=1)
    v, n = predict(env, careless, 20_000)
    print("20 against 10:", round(v[20, 10, False], 3), "exact", round(theirs[(20, 10, False), "stick"], 3))
    q, _ = control(env, 100_000)
    print("rule found in 100,000 hands:", round(worth(exact(greedy(q)), greedy(q), start), 3))
    ordinary, weighted = off_policy(env, 1000)
    print("careless rule, from the coin's hands:", round(ordinary[-1], 3), round(weighted[-1], 3))
    table = lambda q, a: [round(q[s, a], 4) for s in STATES]
    rules = {}
    for k in range(12, 22):
        rule = lambda state: "stick" if state[0] >= k else "hit"
        r = exact(rule)
        rules[k] = {"worth": round(worth(r, rule, start), 4), "values": [round(r[s, rule(s)], 4) for s in STATES]}
    page = {"stick": table(best, "stick"), "hit": table(best, "hit"), "best": round(worth(best, greedy(best), start), 4), "rules": rules}
    (Path(__file__).parent / "data/cards.json").write_text(json.dumps(page) + "\n")
