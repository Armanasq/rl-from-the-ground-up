"""The interactive parts of chapter 32. The expected numbers are the ones done by hand in the text."""
import json
import re
import statistics
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def page(browser):
    return browser("32-dyna")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_replay(page):
    game = part(page, "Game")
    score = game.locator(".big")
    assert "0 replays. A does not know the way yet." in score.inner_text()
    game.get_by_role("button", name=re.compile("^Replay right in A$")).click()
    assert "Nothing new." in game.inner_text() and score.inner_text().startswith("1 replay.")
    game.get_by_text("Start again").click()
    # the way of the walk, from the goal backwards; the letters are read from the map
    keys = [b.get_attribute("aria-label") for b in game.get_by_role("button", name=re.compile("^Replay")).all()]
    assert len(keys) == 15
    used, before = 0, None
    while "A knows the way" not in score.inner_text():            # press whatever teaches something, as a reader would
        for key in keys:
            if used and "A knows" in score.inner_text():
                break
            text = game.locator("p[aria-live]").first
            game.get_by_role("button", name=key, exact=True).click()
            used += 1
        assert used < 300
    end = game.inner_text()
    assert f"You needed {used}." in end and "The fewest is 10" in end
    game.get_by_text("Start again").click()
    game.get_by_text("Draw until A knows the way").click()
    drawn = int(re.search(r"You needed (\d+), \1 of them by chance", game.inner_text()).group(1))
    assert 10 <= drawn < 1000
    assert "0.6" in game.locator("svg").text_content()               # A is worth 0.95 to the power 10 = 0.599


def test_fewest(page):
    game = part(page, "Game")
    game.get_by_text("Start again").click()
    walk = json.loads((Path(__file__).parents[1] / "chapters/32-dyna/data/halls.json").read_text())
    step = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
    rows, cell, last = walk["small"], (0, 0), {}
    names = {}
    for r, row in enumerate(rows):
        for c, mark in enumerate(row):
            if mark in ".S":
                names[r, c] = "ABCDEFHIJKLMNOPQRSTU"[len(names)]
    order = []
    for move in walk["walk"]:
        new = cell[0] + step[move][0], cell[1] + step[move][1]
        if not (0 <= new[0] < len(rows) and 0 <= new[1] < len(rows[0]) and rows[new[0]][new[1]] != "#"):
            new = cell
        last[cell] = move, new
        cell = new
    spot = (0, 0)
    while spot != cell:
        order.append((names[spot], last[spot][0]))
        spot = last[spot][1]
    for name, move in reversed(order[:-1]):                        # the last move is known already
        game.get_by_role("button", name=f"Replay {move} in {name}", exact=True).click()
    assert "You needed 10." in game.inner_text()


def test_price(page):
    table = part(page, "What a real move costs")
    found = json.loads((Path(__file__).parents[1] / "chapters/32-dyna/data/found.json").read_text())
    slider = table.get_by_role("slider")
    for power in ("0", "3", "6"):
        slider.fill(power)
        time = {n: statistics.median(x[1] for x in v) * (10 ** int(power) + int(n) + 1) for n, v in found.items()}
        best = min(time, key=time.get)
        assert f"the best choice is n = {best}." in table.inner_text()
        assert f"{max(time.values()) / min(time.values()):.1f}".rstrip("0").rstrip(".") in table.locator("p").inner_text()


def test_world(page):
    world = part(page, "A world that changes")
    for _ in range(3):
        world.get_by_text("1000 moves", exact=True).click()
    said = world.locator("p[aria-live]").first
    plain, curious = map(int, re.search(r"Goals: (\d+) without a bonus, (\d+) with one", said.inner_text()).groups())
    assert plain > 30 and curious > 30
    world.get_by_text("Both gaps").click()
    assert "both gaps from move 3000" in world.inner_text()
    for _ in range(3):
        world.get_by_text("1000 moves", exact=True).click()
    lengths = world.evaluate("""e => e.learners.map(l => { let c = l.hall.start, n = 0; while (c !== l.hall.goal && n < 60) { c = l.hall.look(c, l.q[c].indexOf(Math.max(...l.q[c])))[0]; n++; } return n; })""")
    assert lengths[0] >= 16 or lengths[0] == 60, lengths           # the plain learner still goes round
    assert "6000 real moves" in world.inner_text()
