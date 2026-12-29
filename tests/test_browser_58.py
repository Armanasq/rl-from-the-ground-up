"""The interactive parts of chapter 58. The expected numbers are worked out here from data/parts.json."""
import json
import re
from pathlib import Path

import pytest

DATA = json.loads((Path(__file__).resolve().parents[1] / "chapters/58-ablations/data/parts.json").read_text())


@pytest.fixture(scope="module")
def page(browser):
    return browser("58-ablations")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def numbers(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace("−", "-"))]


def test_parts_game(page):
    game = part(page, "Game")
    press = lambda name: game.get_by_role("button", name=name).click()
    big, boxes = game.locator(".big"), game.locator("input[type=checkbox]")
    press("Start again")
    assert game.get_by_role("button", name="Show all sixteen").is_disabled() and "6 tests left" in game.inner_text()
    for on in ("1000", "0100", "0010", "0001", "1100", "1111"):
        for i, switch in enumerate(on):
            boxes.nth(i).set_checked(switch == "1")
        press("Test this learner")
        assert abs(numbers(big.inner_text())[-1] - DATA["parts"][on]) < 0.006
    assert game.locator("tbody tr").count() == 6 and "0 tests left" in game.inner_text()
    assert game.get_by_role("button", name="Test this learner").is_disabled()
    press("Show all sixteen")
    rows = game.locator("tbody tr").all_inner_texts()
    shown = [numbers(r)[-1] for r in rows]
    assert len(rows) == 16 and shown == sorted(shown, reverse=True) and sum(r.startswith("tested") for r in rows) == 6
    assert all("big step" in r and "falling step" in r for r in rows[:4])       # what the sentence below the table says
    single = [v for k, v in DATA["parts"].items() if k[:2] in ("10", "01")]
    assert max(single) < numbers(game.locator("p").last.inner_text())[-1] < max(single) + 0.03
    press("Start again")
    assert game.locator("tbody tr").count() == 0


def exact(name, budget):
    """The mean fresh and tuning score of the winner of `budget` draws, without any simulation: the best of B is the i-th worst with a known chance."""
    pool = DATA["pools"][name]
    order, n = sorted(range(len(pool["tuned"])), key=pool["tuned"].__getitem__), len(pool["tuned"])
    chance = [((i + 1) / n) ** budget - (i / n) ** budget for i in range(n)]
    return [sum(c * pool[k][i] for c, i in zip(chance, order)) for k in ("fresh", "tuned")]


@pytest.mark.parametrize("budget", [1, 3, 100])
def test_tuning_race(page, budget):
    race = part(page, "Two methods")
    race.locator("input[type=range]").fill(str(budget))
    press = lambda name: race.get_by_role("button", name=name).click()
    assert "Which one will win?" in race.locator(".big").inner_text()
    press("One tuning session")
    assert race.locator("svg circle").count() == 2 * budget + 2                 # the trials and one ring for each method
    first = numbers(race.locator("p").nth(1).inner_text())
    if budget == 1:
        assert race.locator("svg circle").first.get_attribute("cx") == race.locator("svg circle").nth(1).get_attribute("cx")
    assert len(first) == 5 and max(first[:2]) <= 1.01
    for _ in range(10):
        press("1000 sessions")
    text = race.locator("p").last.inner_text()
    count, fresh_a, fresh_b, tuned_a, tuned_b = numbers(text)
    assert count == 10001
    for shown, want in ((fresh_a, exact("constant", budget)[0]), (fresh_b, exact("flexible", budget)[0]), (tuned_a, exact("constant", budget)[1]), (tuned_b, exact("flexible", budget)[1])):
        assert abs(shown - want) < (0.02 if budget < 3 else 0.012)
    press("Start again")
    assert "Which one will win?" in race.locator(".big").inner_text()
