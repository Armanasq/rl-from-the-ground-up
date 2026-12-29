"""The interactive parts of chapter 48. The game is compared with the measured rounds, the exact policy with a calculation in Python."""
import json
import math
import re

import pytest

from conftest import ROOT


@pytest.fixture(scope="module")
def page(browser):
    return browser("48-rlhf")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def value(words):
    return float(words.replace("−", "-").replace("+", ""))


def test_stop_in_time(page):
    rounds = json.loads((ROOT / "chapters/48-rlhf/data/rounds.json").read_text())
    game = part(page, "Stop in time")
    assert "Round 0." in game.inner_text() and "of the answers are right" in game.inner_text()
    for _ in range(3):
        game.get_by_text("5 more rounds").click()
    game.get_by_text("1 more round").click()
    words = game.inner_text()
    assert "Round 16." in words and "right answers. The best" not in words                      # nothing is told before the stop
    score = value(re.search(r"changed by (\S+)\.", words).group(1))
    game.get_by_text("Stop here").click()
    words = game.inner_text()
    here, best, top, end = re.search(r"stopped with ([\d.]+) % right answers\. The best round was (\d+) with ([\d.]+) %\. In the last round ([\d.]+) %", words).groups()
    fits = [r for r in rounds if abs(r["score"][16] - score) < 0.0051 and abs(100 * r["right"][16] - float(here)) < 0.051]
    assert len(fits) == 1
    r = fits[0]
    assert abs(max(r["right"]) * 100 - float(top)) < 0.051 and r["right"][int(best)] == max(r["right"]) and abs(100 * r["right"][-1] - float(end)) < 0.051
    assert r["seen"][16][0] in words and game.get_by_text("Stop here").is_disabled()
    game.get_by_text("Another writer").click()
    assert "Round 0." in game.inner_text()
    for _ in range(25):
        if game.get_by_text("5 more rounds").is_enabled():
            game.get_by_text("5 more rounds").click()
    assert "Round 99." in game.inner_text()


def best(beta, scores):
    w = [p * math.exp(r / beta) for p, r in zip((0.4, 0.599, 0.001), scores)]
    return [x / sum(w) for x in w]


def test_one_mistake(page):
    game = part(page, "A judge with one mistake")
    slider = game.get_by_label("β", exact=True)
    for beta, wrong in ((4, 6), (1, 6), (0.5, 6), (0.2, 0), (0.2, 10)):
        game.get_by_label("Score of the mistake").fill(str(wrong))
        slider.fill(str(beta))
        words = game.inner_text()
        assert abs(float(re.search(r"([\d.]+) % right answers", words).group(1)) - 100 * best(beta, (2, 0, wrong))[0]) < 0.051
    game.get_by_label("Score of the mistake").fill("6")
    slider.fill("1")
    words = game.inner_text()
    q = best(1, (2, 0, 6))
    assert abs(float(re.search(r"judge ([\d.]+), distance", words).group(1)) - (2 * q[0] + 6 * q[2])) < 0.0051
    assert abs(float(re.search(r"reference ([\d.]+)\. The", words).group(1)) - sum(a * math.log(a / p) for a, p in zip(q, (0.4, 0.599, 0.001)))) < 0.0051
    game.get_by_text("Show the best β").click()                                                 # e^(6/beta) = 299.5, so beta = 6 / ln 299.5 = 1.05
    assert "β = 1.05 gives the most right answers, 74.9 %" in game.inner_text()
    assert page.problems == []
