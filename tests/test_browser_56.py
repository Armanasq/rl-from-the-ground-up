"""The interactive parts of chapter 56. The expected numbers are worked out here, from the means on the page and from the integral of validate.py."""
import json
import math
import re
from pathlib import Path

import pytest

DATA = json.loads((Path(__file__).resolve().parents[1] / "chapters/56-design/data/plan.json").read_text())


@pytest.fixture(scope="module")
def page(browser):
    return browser("56-design")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def numbers(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace("−", "-"))]


def test_bet_game(page):
    game = part(page, "Game")
    press = lambda name: game.get_by_role("button", name=name).click()
    big, detail, record = game.locator(".big"), game.locator("p").nth(1), game.locator("p[aria-live]").last
    press("Start again")
    assert "Round 1 of 10" in big.inner_text() and game.get_by_role("button", name="They are equal").is_disabled()
    right = 0
    for i in range(10):
        game.locator("input[type=range]").fill("20")
        press("Pay and run")
        old, new = numbers(detail.inner_text())
        assert game.locator("svg circle").count() == 40                # two times twenty runs
        better = game.evaluate("e => e.better")
        press("The new one is better" if new - old > 5 else "They are equal")
        hit = (new - old > 5) == better
        assert big.inner_text().startswith("Right" if hit else "Wrong")
        right += hit
        if i < 9:
            assert f"So far {100 * right - 20 * (i + 1)} points" in record.inner_text().replace("−", "-")
            press("Next pair of learners")
    text = record.inner_text()
    assert f"{right} right answer" in text and "200 points paid" in text and f"{100 * right - 200} points in total" in text.replace("−", "-")
    best = max(DATA["points"], key=DATA["points"].get)
    share = 0.5 * math.erfc(-5 / (15 * math.sqrt(2 / int(best))) / math.sqrt(2))      # the middle between 0 and 10 is 5 away from both
    assert best == "11" and abs(10 * (100 * share - 11) - numbers(text)[-1]) < 1
    assert game.get_by_role("button", name="Next pair").is_disabled()
    press("Start again")
    assert "Round 1 of 10" in big.inner_text()


@pytest.mark.parametrize("effect, spread, runs, power, need", [(10, 15, 5, 0.154, 36), (15, 15, 5, 0.286, 16), (15, 15, 17, 0.807, 16), (0, 15, 40, 0.05, None)])
def test_thousand_studies(page, effect, spread, runs, power, need):
    """0.286 and 0.807 are the values of the integral in validate.py for one spread; 0.154 for two thirds comes from the same integral."""
    machine = part(page, "A thousand")
    for i, value in enumerate((effect, spread, runs)):
        machine.locator("input[type=range]").nth(i).fill(str(value))
    big, detail = machine.locator(".big"), machine.locator("p").last
    assert "Guess first" in big.inner_text()
    if need:
        assert f"asks for {need} runs" in detail.inner_text() and need == math.ceil(2 * 2.8 ** 2 * (spread / effect) ** 2)
    else:
        assert "equal" in detail.inner_text()
    hits = 0
    for _ in range(4):
        machine.get_by_role("button", name="Run 1000 studies").click()
        hits += numbers(big.inner_text())[0]
    assert abs(hits / 4000 - power) < 4 * math.sqrt(power * (1 - power) / 4000)
    if runs == 5 and effect:
        assert numbers(big.inner_text())[2] > effect                   # what small studies report is too large
