"""The interactive parts of chapter 49, compared with the same trainings done in Python."""
import math
import re

import pytest


@pytest.fixture(scope="module")
def page(browser):
    return browser("49-dpo")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def shares(z):
    w = [math.exp(x) for x in z]
    return [100 * x / sum(w) for x in w]


def test_one_pair(page):
    game = part(page, "One pair of answers")
    assert game.get_by_text("Train 5 steps").is_disabled()                                     # first a guess
    game.get_by_text("It will rise").click()
    t = 0.0
    for _ in range(4):
        game.get_by_text("Train 5 steps").click()
        for _ in range(5):
            t -= 0.5 * sigmoid(t)                                                              # the gap is -t
    words, want = game.inner_text(), shares([t, 2 * t, 0])
    assert "Step 20" in words and "You said that it will rise. It has fallen from 33.3 %" in words
    assert abs(float(re.search(r"“No\.” has ([\d.]+) %", words).group(1)) - want[0]) < 0.051 and abs(float(re.search(r"“Never!” is at ([\d.]+) %", words).group(1)) - want[1]) < 0.051
    assert abs(float(re.search(r"loss ([\d.]+)\.", words).group(1)) - math.log(1 + math.exp(t))) < 0.0051
    game.get_by_label("Model").select_option("own")
    game.get_by_text("It will rise").click()
    a = 0.0
    for _ in range(4):
        game.get_by_text("Train 5 steps").click()
        for _ in range(5):
            a += 0.5 * sigmoid(-2 * a)                                                         # one number goes up, the other one down
    words = game.inner_text()
    assert "It has risen" in words and abs(float(re.search(r"“No\.” has ([\d.]+) %", words).group(1)) - shares([a, -a, 0])[0]) < 0.051


def test_how_sure(page):
    game = part(page, "How sure can one be?")
    for share, beta in ((75, 1), (100, 1), (90, 0.5)):
        game.get_by_label("Raters prefer A").fill(str(share))
        game.get_by_label("β", exact=True).fill(str(beta))
        game.get_by_text("2000 steps").click()
        q, gaps = share / 100, [0.0, 0.0]
        for _ in range(2000):
            gaps = [gaps[0] + 0.1 * beta * (q * sigmoid(-beta * gaps[0]) - (1 - q) * sigmoid(beta * gaps[0])), gaps[1] + 0.2 * ((2 * q - 1) / (2 * beta) - gaps[1])]
        words = game.inner_text()
        shown = [float(x) for x in re.search(r"After 2000 steps A has ([\d.]+) % with DPO and ([\d.]+) % with IPO", words).groups()]
        assert all(abs(x - 100 * sigmoid(g)) < 0.051 for x, g in zip(shown, gaps))
        assert ("endless" in words) == (share == 100)
        assert f"at {round(100 * sigmoid((2 * q - 1) / (2 * beta)), 1):g} % with IPO" in words
    assert page.problems == []
