"""The interactive parts of chapter 46. The network in the page has to give the numbers that PyTorch gave in validate.py (results.json)."""
import json
import re

import pytest

from conftest import ROOT


@pytest.fixture(scope="module")
def page(browser):
    return browser("46-text")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_writer(page):
    known = json.loads((ROOT / "chapters/46-text/results.json").read_text())["example"]
    game = part(page, "A writer")
    choose = lambda sign: game.get_by_role("button", name=re.compile(f"^Write {re.escape(sign)},")).click()
    for sign in "524.":
        choose(sign)
    words = game.inner_text()
    assert "it is wrong. 348 + 286 = 634" in words
    assert abs(float(re.search(r"= (0\.\d+)$", words, re.M).group(1)) - known["524."]) < 0.0015
    assert "Drawn by the writer alone" not in words               # chosen by hand, so it does not count
    game.get_by_text("Show the pupils' answers").click()
    rows = [r.split("\t") for r in game.locator("tbody").inner_text().splitlines()]
    assert {r[0]: r[2] for r in rows} == {"524.": "50 %", "634.": "15 %", "500,620,634.": "15 %", "524,634.": "10 %", "634,524.": "10 %"}
    for answer, _, _, chance in rows:
        assert abs(float(chance.split()[0]) / 100 - known[answer]) < 0.0011, answer
    game.get_by_text("Same problem again").click()
    for sign in "634.":
        choose(sign)
    assert "it is right" in game.inner_text()
    for _ in range(5):
        game.get_by_text("Same problem again").click()
        game.get_by_text("Let it finish").click()
    assert re.search(r"Drawn by the writer alone: \d of 5 right", game.inner_text())
    game.get_by_label("First number").fill("5000")                # out of range, set back to 999
    game.get_by_label("First number").press("Enter")
    assert "999+286=" in game.inner_text()


def test_attention(page):
    look = part(page, "Where a place looks")
    look.get_by_label("Place", exact=True).fill("8")
    look.get_by_label("Block", exact=True).fill("1")
    look.get_by_label("Head", exact=True).fill("1")
    words = look.inner_text()                                     # shares printed by PyTorch: 0.63 for the 2, 0.35 for the 3
    assert "Place 8 holds “=” and has to predict “5”" in words and "“2” in place 5 (63 %), “3” in place 1 (35 %)" in words
    look.get_by_label("Text", exact=True).select_option("137+542=600,670,679.")
    assert "has to predict “6”" in look.inner_text()


def test_temperature(page):
    game = part(page, "One hundred")
    game.get_by_label("Temperature").fill("0")
    game.get_by_text("Write 100 answers").click()
    page.wait_for_function("[...document.querySelectorAll('.gridworld')].some(g => g.innerText.includes('of 100 answers are right'))", timeout=60000)
    share = int(re.search(r"(\d+) of 100", game.inner_text()).group(1))
    assert 12 <= share <= 50                                      # 30 % expected, 4 standard errors
    kinds = [int(t.split()[0]) for t in game.locator("svg text").all_text_contents() if re.fullmatch(r"\d+ %", t)]
    assert kinds[0] + kinds[1] == 100 and kinds[0] == share       # only the plain answers survive at temperature 0
    game.get_by_text("Show measured numbers").click()
    assert "right answers" in game.inner_text()
    assert page.problems == []
