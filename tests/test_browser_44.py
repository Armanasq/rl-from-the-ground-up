"""The interactive parts of chapter 44. Totals of ways are added up by hand from the street of the text."""
import json
import re
from pathlib import Path

from test_browser_41 import click, numbers, part, slide

PAGE = Path(__file__).resolve().parents[1] / "chapters/44-sequences/data/sequences.json"


def test_diaries(browser):
    game = part(browser("44-sequences"), "Game: diaries of a street")
    totals = [int(x) for x in re.findall(r"^(\d+) points$", game.inner_text(), re.M)]
    assert len(totals) == 8
    for button in ["→ straight on"] * 8:                                    # the middle lane is 2 1 2 0 1 1 0 1
        click(game, button)
    text = game.inner_text()
    assert f"You got 8 points. The best diary has {max(totals)}." in text
    assert int(re.search(r"diaries show one can get (\d+)", text)[1]) >= max(totals) + 3
    click(game, "Walk again")
    assert "Where do you go?" in game.inner_text()
    for button in ("↗ up", "→ straight on", "↘ down"):                      # 0, 0, then 2 of the middle lane
        click(game, button)
    assert "2 points after 3 steps, now in the middle lane." in game.inner_text()
    click(game, "↗ up")
    assert game.get_by_text("↗ up", exact=True).is_disabled()               # there is no lane above
    click(game, "Other diaries")
    assert "Where do you go?" in game.inner_text()


def test_best_way(browser):
    """2 2 2 3 3 1 3 1 is the best way, and the page must find it when everything is shown."""
    page = browser("44-sequences")
    street = json.loads(PAGE.read_text())["street"]
    best = page.evaluate("async street => (await import('./sequences.js')).bestShown(street, () => true)", street)
    assert best == 17


def test_ask(browser):
    lab, data = part(browser("44-sequences"), "Ask for a total"), json.loads(PAGE.read_text())
    slide(lab, "Points asked for", 12)
    for button, name in (("Log: good and bad drivers", "good"), ("Log: gambles", "gambles")):
        click(lab, button)
        got = numbers(re.search(r"The robots get ([\d.]+) points", lab.inner_text())[0])[0]
        assert abs(got - data["curves"][f"{name}, 8"]["12"][0]) < 0.06
    assert "8 points one time in eight" in lab.inner_text()
    click(lab, "What planning gets from this log")
    assert "Planning on the same log gets 17. The best run" in lab.inner_text()
