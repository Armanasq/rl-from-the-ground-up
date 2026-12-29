"""The interactive parts of chapter 50. The counts are compared with the exact shares, the verdicts with a calculation in Python."""
import json
import math
import re

import pytest

from conftest import ROOT


@pytest.fixture(scope="module")
def page(browser):
    return browser("50-verifiable")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def best_of(shares, n):
    return sum(1 - (1 - p) ** n for p in shares) / len(shares)


def test_how_many(page):
    data = json.loads((ROOT / "chapters/50-verifiable/data/tries.json").read_text())
    game = part(page, "How many answers are enough")
    assert "Every square is a sum" in game.inner_text()
    for kind, name, n in (("three", "Sums with three digits", 2), ("four", "Sums with four digits", 60)):
        game.get_by_text(name).click()
        shares = [x["p"] for x in data[kind]]
        got = []
        for _ in range(5):
            game.get_by_label("Answers for each sum").fill(str(n))
            game.get_by_text("Write them").click()
            page.wait_for_function("n => document.querySelector(\".gridworld[aria-label^='How many answers']\").innerText.includes(`${n} answers for each sum:`)", arg=n)
            got.append(int(re.search(r"(\d+) of 100 sums have a right one", game.inner_text()).group(1)))
        spread = math.sqrt(sum((1 - (1 - p) ** n) * (1 - p) ** n for p in shares) / 5)
        assert abs(sum(got) / 5 - 100 * best_of(shares, n)) < 4.5 * spread, (got, best_of(shares, n))
        game.get_by_text("Show the exact numbers").click()
        words = game.inner_text()
        enough = int(re.search(r"(\d+) answers for each sum are needed", words).group(1))
        assert best_of(shares, enough) >= 0.99 > best_of(shares, enough - 1)
        assert f"{round(100 * best_of(shares, 8), 1):g} %" in words
    assert "Your tries:" in game.inner_text()


def test_check_the_way(page):
    data = json.loads((ROOT / "chapters/50-verifiable/data/ways.json").read_text())
    game = part(page, "A right end and a wrong way")
    hits = wrong = 0
    for turn in range(12):
        a, b, answer = re.search(r"(\d+)\+(\d+)=([\d,.]+)", game.inner_text()).groups()
        a, b, numbers = int(a), int(b), [int(x) for x in answer.rstrip(".").split(",")]
        steps = [a // 100 * 100 + b // 100 * 100, a // 10 * 10 + b // 10 * 10, a + b]
        bad = [x for x in numbers if x not in steps]
        assert numbers[-1] == a + b
        guess = turn % 2 == 0                                                                       # alternate between the two buttons
        game.get_by_text("A step is wrong" if guess else "All steps are right").click()
        hits += guess == bool(bad)
        wrong += bool(bad)
        words = game.inner_text()
        assert ("Yes," in words) == (guess == bool(bad)) and f"judged {hits} of {turn + 1} answers correctly. {wrong} of them" in words
        assert all(str(x) in words for x in steps)
        game.get_by_text("Next answer").click()
    game.get_by_text("Show the share").click()
    assert f"{round(100 * data['wrong'], 1):g} % have a wrong step" in game.inner_text()
    game.get_by_text("Start again").click()
    assert "You judged" not in game.inner_text()
    assert page.problems == []
