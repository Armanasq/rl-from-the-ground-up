"""Why the textbook game and the casino differ in one decision: 18 with an ace as 11, against the dealer's ace.

Exact, for one deck of 52 cards. validate.py compares the numbers with the text.   python notch.py
"""
from functools import lru_cache

DECK = (4,) * 9 + (16,)                                  # aces, twos, ..., nines, and all cards that count 10


def add(total, soft, card):
    total += card
    if card == 1 and total + 10 <= 21:
        return total + 10, True
    return (total - 10, False) if total > 21 and soft else (total, soft)


def without(deck, card):
    return deck[:card - 1] + (deck[card - 1] - 1,) + deck[card:]


@lru_cache(None)
def dealer(total, soft, deck, checked):
    """Where the dealer ends. If checked, the hidden card is known not to count 10."""
    if total >= 17:
        return ((min(total, 22), 1.0),)
    left = [0 if checked and card == 10 else deck[card - 1] for card in range(1, 11)]
    ends = {}
    for card in range(1, 11):
        if left[card - 1]:
            for end, p in dealer(*add(total, soft, card), without(deck, card), False):
                ends[end] = ends.get(end, 0) + left[card - 1] / sum(left) * p
    return tuple(ends.items())


def stick(total, deck, checked):
    return sum(p * ((end == 22 or total > end) - (end != 22 and total < end)) for end, p in dealer(11, True, deck, checked))


@lru_cache(None)
def hit(total, soft, deck, checked):
    size, result = sum(deck), 0.0
    for card in range(1, 11):
        n = deck[card - 1]
        if not n:
            continue
        if checked:                                      # one of the other cards lies hidden in front of the dealer
            low = size - deck[9]
            p = n / (size - 1) if card == 10 else n * (low - 1) / (low * (size - 1))
        else:
            p = n / size
        new, still, rest = *add(total, soft, card), without(deck, card)
        result += p * (-1 if new > 21 else max(stick(new, rest, checked), hit(new, still, rest, checked)))
    return result


def decide(checked, hand=(1, 7)):
    """The values of sticking and hitting with this hand against an ace."""
    deck = without(DECK, 1)
    for card in hand:
        deck = without(deck, card)
    return stick(18, deck, checked), hit(18, True, deck, checked)


if __name__ == "__main__":
    for checked in (False, True):
        print("dealer has checked" if checked else "no check", "stick %.4f, hit %.4f" % decide(checked))
