"""The interactive parts of chapter 36. The first looks come from the quadratic equation of the text, worked out by hand. The visits
and values come from the Python search with the same rounded networks, stored by validate.py."""
import json
import re
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "chapters/36-muzero/results.json"


@pytest.fixture(scope="module")
def page(browser):
    return browser("36-muzero")


@pytest.fixture(scope="module")
def stored():
    if not RESULTS.exists():
        pytest.skip("run validate.py first")
    return json.loads(RESULTS.read_text())["page"]


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def number(text):
    return float(text.replace("−", "-"))


def test_game(page, stored):
    game = part(page, "Game")
    cell = lambda name: game.get_by_role("button", name=f"Put your mark: {name}", exact=True)
    game.get_by_label("Games it has learned from").select_option("3000")
    game.get_by_label("Simulations for each move").select_option("100")
    cell("top left").click()
    visits = [int(t or 0) for t in (x.strip() for x in game.locator("button span:nth-child(3)").all_inner_texts())]
    assert sum(visits) == 100 and max(abs(a - b) for a, b in zip(visits, stored["visits"])) <= 2, (visits, stored["visits"])
    expected = number(re.search(r"expected a result of (−?[\d.]+)", game.inner_text())[1])
    assert abs(expected - stored["value"]) < 0.0051
    while "Your turn" in game.inner_text():
        game.locator("button[aria-label^='Put your mark']:enabled").first.click()
    assert "The exact answer" in game.inner_text()
    game.get_by_text("The network begins").click()
    assert game.locator("button[aria-label^='X at']").count() == 1
    game.get_by_label("Games it has learned from").select_option("0")
    game.get_by_label("Simulations for each move").select_option("1")
    assert "of the 1 simulation went there" in game.inner_text()
    game.get_by_text("You begin").click()


def test_wrong_hunch(page):
    hunch = part(page, "What a wrong hunch costs")
    prior, size, said = hunch.get_by_label("Prior of the better move"), hunch.get_by_label("Simulations", exact=True), hunch.locator("p[aria-live]")
    prior.select_option("0.05")
    size.select_option("30")
    assert "B was never looked at" in said.inner_text()
    size.select_option("100")
    assert said.inner_text().startswith("B was first looked at in simulation 47.")
    prior.select_option("0.02")
    size.select_option("300")
    assert said.inner_text().startswith("B was first looked at in simulation 186.")
    prior.select_option("0.002")
    size.select_option("10000")
    assert "B was never looked at" in said.inner_text()           # simulation 10975


def test_imagination(page, stored):
    inside = part(page, "Inside an imagined game")
    cell = lambda name: inside.get_by_role("button", name=f"Move to {name}", exact=True)
    value = lambda: inside.locator("tbody tr").first.locator("td").nth(1).inner_text()
    for name in ("top left", "the centre", "top middle"):
        cell(name).click()
    assert abs(number(value()) - stored["after 0 4 1"]) < 0.0051 and "3 moves imagined" in inside.inner_text()
    assert inside.locator("tbody tr").nth(2).locator("td").nth(1).inner_text() in ("0", "−1")
    cell("the centre").click()
    assert "The rules don't allow this move" in inside.inner_text() and "no such board" in inside.inner_text()
    inside.get_by_text("Start again").click()
    for name in ("top left", "middle left", "top middle", "the centre", "top right"):      # X fills the upper row
        cell(name).click()
    assert "The game is over, X has won" in inside.inner_text()
    assert [inside.locator("tbody tr").nth(k).locator("td").nth(1).inner_text() for k in (1, 2)] == ["no need, the game is over", "−1"]
    inside.get_by_text("Start again").click()
