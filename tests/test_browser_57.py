"""The interactive parts of chapter 57. The expected numbers are worked out here from the scores on the page and from data/runs.json."""
import json
import re
from pathlib import Path

import pytest

DATA = json.loads((Path(__file__).resolve().parents[1] / "chapters/57-statistics/data/runs.json").read_text())


@pytest.fixture(scope="module")
def page(browser):
    return browser("57-statistics")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def numbers(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace("−", "-"))]


def test_guess_game(page):
    game = part(page, "Game")
    press = lambda name: game.get_by_role("button", name=name).click()
    big, scores = game.locator(".big"), game.locator("p").nth(1)
    press("Start again")
    assert "Round 1 of 10" in big.inner_text() and game.get_by_role("button", name="Next five runs").is_disabled()
    game.locator("input[type=range]").fill("0.3")
    caught = 0
    for i in range(10):
        shown = numbers(scores.inner_text())
        five, mean, low, high = shown[:5], *shown[5:]
        assert abs(sum(five) / 5 - mean) < 0.011 and abs(low - (mean - 0.3)) < 0.011 and abs(high - (mean + 0.3)) < 0.011
        press("This is my interval")
        key = game.evaluate("e => e.secret.key")
        values, counts = DATA["runs"][key]
        truth = sum(v * c for v, c in zip(values, counts)) / sum(counts)
        assert abs(numbers(big.inner_text())[-1] - truth) < 0.006
        inside = "contains it" in big.inner_text()
        if abs(abs(truth - mean) - 0.3) > 0.01:
            assert inside == (abs(truth - mean) < 0.3)
        caught += inside
        if i < 9:
            press("Next five runs")
    record = game.locator("p[aria-live]").last.inner_text()
    assert f"caught the truth {caught} time" in record and "0.3 to each side" in record and "t interval" in record
    assert game.get_by_role("button", name="Next five runs").is_disabled()
    press("Start again")
    assert "Round 1 of 10" in big.inner_text()


@pytest.mark.parametrize("who, runs, kind", [("normal", "5", "t"), ("flat, q-learning", "5", "t"), ("maze, q-learning", "10", "t"), ("normal", "3", "bootstrap")])
def test_coverage_machine(page, who, runs, kind):
    machine = part(page, "How often")
    for label, value in (("Runs from", who), ("Runs per experiment", runs), ("Kind of interval", kind)):
        machine.locator(f"select[aria-label='{label}']").select_option(value)
    big = machine.locator(".big")
    assert "No experiment yet" in big.inner_text()
    machine.get_by_role("button", name="One experiment").click()
    assert "of 1 interval" in big.inner_text()
    for _ in range(20):
        machine.get_by_role("button", name="100 experiments").click()
    hit, total, share = numbers(big.inner_text())
    assert total == 2001 and abs(100 * hit / total - share) < 0.06
    want = 100 * {("normal", "t"): .95, ("normal", "bootstrap"): .75}.get((who, kind), DATA["coverage"][who][kind][runs])       # known by theory, or measured by validate.py
    assert abs(share - want) < 4.5
    assert machine.locator("svg line").count() == 52                   # fifty intervals, the axis and the truth
    machine.get_by_role("button", name="Start again").click()
    assert "No experiment yet" in big.inner_text()
