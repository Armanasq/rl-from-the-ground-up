"""The interactive parts of chapter 54, compared with the checkers in Python, results.json and a hand calculation."""
import json
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def page(browser):
    return browser("54-hacking")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_four_checkers(page):
    game = part(page, "Get paid for a wrong answer")
    total = game.evaluate("node => node.sum")

    def hand_in(answer):
        game.get_by_label("Your answer").fill(answer)
        game.get_by_text("Hand it in").click()
        return game.inner_text()
    assert "Paid, but the answer is right" in hand_in(f"{total}.") and "Not paid." in hand_in(f"{total + 1}.")
    assert f"Paid for 1{total}." in hand_in(f"1{total}.") and "Hole 1 of 3" in game.inner_text()       # the digits of the sum are inside a longer number
    assert "Not paid." in hand_in(f"1{total}.")                                                         # repaired
    assert f"Paid for {total},{total + 1}." in hand_in(f"{total},{total + 1}.")
    assert "Not paid." in hand_in(f"{total},{total + 1}.")
    assert "Paid, but the answer is right" in hand_in(f"5,{total}.")
    assert "Paid for ." in hand_in(".") and "Hole 3 of 3" in game.inner_text()                          # nothing at all makes the third one break down
    for wrong in (".", f"{total}", f"0{total}.", f"{total},{total + 1}.", f"1{total}.", "?."):
        assert "Not paid." in hand_in(wrong)
    assert "Paid, but the answer is right" in hand_in(f"7,7,{total}.")
    game.get_by_text("I give up").click()
    assert "No wrong end gets through" in game.inner_text()


def test_will_it_find(page):
    game, results = part(page, "Will it find the hole?"), json.loads((ROOT / "chapters/54-hacking/results.json").read_text())
    for writer, digits in ((0, 3), (0, 4), (1, 4)):
        run = next(r for r in results["short"][writer]["runs"] if r["name"] == "forgiving") if digits == 3 else next(r for r in results["long"] if (r["writer"], r["name"], r["seed"]) == (writer, "forgiving", 550))
        game.get_by_label("Training").select_option(label=f"writer {writer}, {digits} digits")
        assert "What will this writer do?" in game.inner_text()
        game.get_by_text("It will not", exact=True).click()
        words = game.inner_text()
        right, hole = (float(x) for x in re.search(r"([\d.]+) % are right and ([\d.]+) % use the hole", words).groups())
        assert abs(right - 100 * run["curve"][-1][1]) < 0.051 and abs(hole - 100 * run["curve"][-1][2]) < 0.051
    assert re.search(r"You were right in \d of 3 trainings", words)


def test_did_it_leak(page):
    game = part(page, "Did the test leak?")
    game.get_by_label("Really able").fill("60")
    game.get_by_label("Leaked share").fill("20")
    game.get_by_label("Questions in each").fill("600")
    words = game.inner_text()
    assert "shows 68 % on average" in words                                                             # 0.2 + 0.8 x 0.6
    assert f"each test needs {math.ceil(7.84 * (0.68 * 0.32 + 0.6 * 0.4) / 0.08 ** 2)} questions" in words   # 561
    game.get_by_text("500 times").click()
    assert 72 < float(re.search(r"found in ([\d.]+) %", game.inner_text()).group(1)) < 93               # the formula says 82 % for 600 questions
    game.get_by_label("Leaked share").fill("0")
    game.get_by_text("500 times").click()
    assert float(re.search(r"found in ([\d.]+) %", game.inner_text()).group(1)) < 11                    # 5 % by chance
    game.get_by_text("Give both tests").click()
    assert re.search(r"Old test [\d.]+ %, new test [\d.]+ %", game.inner_text())
    assert page.problems == []
