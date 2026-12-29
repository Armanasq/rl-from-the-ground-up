"""The interactive parts of chapter 18. Expected numbers are worked out by hand, except the exact shares of the two routes, which validate.py checks."""
import re

import pytest


@pytest.fixture(scope="module")
def page(browser):
    return browser("18-distributions")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def slide(part, name, value):
    part.get_by_label(name).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input', {bubbles: true})); }", str(value))


def test_routes(page):
    game = part(page, "Two routes from room C")
    said = game.locator(".big")
    game.get_by_text("One robot right").click()
    assert re.search(r"went to the socket and came back with a total of −?\d+\.", said.inner_text())
    assert "Send robots both ways" in game.inner_text()
    for _ in range(10):
        game.get_by_text("200 robots right").click()
        game.get_by_text("200 robots down").click()
    text = game.inner_text()
    assert "2001 runs to the socket" in text and "2000 runs to the charger" in text
    averages = [float(v.replace("−", "-")) for v in re.findall(r"average (−?\d+(?:\.\d+)?)", text)]
    assert abs(averages[0] - 4.91) < 0.25 and abs(averages[1] - 4.93) < 0.7            # five standard errors
    game.get_by_text("Show the exact numbers").click()
    assert "Exact averages: 4.91 and 4.93" in game.inner_text()
    slide(game, "The robot needs at least", 6)
    assert "at least 6: 9.2\u202f% to the socket, 71.2\u202f% to the charger" in game.inner_text()
    game.get_by_text("Start again").click()
    assert "no run to the socket yet" in game.inner_text()


def test_projection(page):
    grid = part(page, "Put the moved totals back")
    said = grid.locator(".big")
    assert said.inner_text() == "On the grid: 0.1, 0.4, 0.5."
    assert "moved to 0.5, 1.4, 2.3" in grid.inner_text() and "moved to the edge first: 0.5, 1.4, 2." in grid.inner_text()
    grid.get_by_text("Compute as printed in the paper").click()
    assert said.inner_text() == "On the grid: 0.1, 0.4, 0.2." and "0.3 of the probability is lost" in grid.inner_text()
    grid.get_by_text("The step ended the run").click()
    slide(grid, "Reward", 1)
    assert said.inner_text() == "On the grid: 0, 0, 0." and "1 of the probability is lost" in grid.inner_text()
    grid.get_by_text("Compute as printed in the paper").click()
    assert said.inner_text() == "On the grid: 0, 1, 0." and "Sum of the probabilities 1, average 1." in grid.inner_text()


def test_level(page):
    mark = part(page, "A mark pulled by ten runs")
    said = mark.locator(".big")
    assert "9 runs above pull up, each with 0.25. 1 run below pulls down, each with 0.75. Together 1.5." in mark.inner_text()
    for value, place in ((0.25, "4"), (0.05, "−12"), (0.95, "8")):
        slide(mark, "Level", value)
        for _ in range(5):
            mark.get_by_role("button", name="200 steps").click()
        at = float(re.search(r"mark is at (−?[\d.]+\d|−?\d+)", said.inner_text())[1].replace("−", "-"))
        assert abs(at - float(place.replace("−", "-"))) < 0.11 and "after 1000 steps" in said.inner_text()
