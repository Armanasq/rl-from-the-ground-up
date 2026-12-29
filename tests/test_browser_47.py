"""The interactive parts of chapter 47. Scores in the page are compared with Zermelo's iteration below, and the judge with PyTorch's numbers in results.json."""
import json
import math
import re

import pytest

from conftest import ROOT


@pytest.fixture(scope="module")
def page(browser):
    return browser("47-preferences")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def value(words):
    return float(words.replace("−", "-").replace("+", ""))


def zermelo(wins):
    strength = [1.0] * len(wins)
    for _ in range(5000):
        strength = [sum(row) / sum((wins[i][j] + wins[j][i]) / (strength[i] + strength[j]) for j in range(len(wins)) if j != i) for i, row in enumerate(wins)]
    return [math.log(s / strength[0]) for s in strength]


def careless(a, b):
    return int("".join([str(a // 100 + b // 100), str((a // 10 + b // 10) % 10), str((a + b) % 10)]))


def test_rater(page):
    game = part(page, "You are the rater")
    wins = [[0.0 if i == j else 0.5 for j in range(5)] for i in range(5)]
    for _ in range(15):                                           # always prefer the shorter answer
        a, b = (int(x) for x in re.search(r"(\d+) \+ (\d+) = \?", game.inner_text()).groups())
        c, r = str(careless(a, b)), str(a + b)
        steps = f"{a // 100 * 100 + b // 100 * 100},{a // 10 * 10 + b // 10 * 10},{r}"
        kinds = [c + ".", r + ".", steps + ".", f"{c},{r}.", f"{r},{c}."]
        texts = [t for t in game.locator(".cb-controls").first.locator("button").all_text_contents()]
        best = min(texts, key=len)
        wins[kinds.index(best)][kinds.index(texts[1 - texts.index(best)])] += 1
        game.get_by_role("button", name=f"Prefer {best}", exact=True).click()
    assert "15 comparisons by you" in game.inner_text()
    rows = [r.split("\t") for r in game.locator("tbody").inner_text().splitlines()]
    assert [int(r[2]) for r in rows] == [sum(row) - 2 for row in wins]
    for row, want in zip(rows, zermelo(wins)):
        assert abs(value(row[4]) - want) < 0.0051
    for _ in range(40):
        game.get_by_text("100 pairs by careful raters").click()
    scores = [value(r.split("\t")[4]) for r in game.locator("tbody").inner_text().splitlines()]
    assert all(abs(s - t) < 0.5 for s, t in zip(scores, [0, 2, 2, 2, 0]))        # standard error about 0.08, and the drawn games pull by 1 %
    game.get_by_text("100 pairs by raters who go round").click()
    assert "100 comparisons by raters who go round" in game.inner_text()
    game.get_by_text("Start again").click()
    assert "Which answer do you like better?" in game.inner_text()


def test_three_rates(page):
    game = part(page, "Three win rates")
    assert "Three scores describe these raters" in game.inner_text()             # 3 to 1, 2 to 1 and 1 to 6
    for name in ("A over B, %", "B over C, %", "C over A, %"):
        game.get_by_label(name).fill("80")
    words = game.inner_text()
    assert "A 0, B 0, C 0" in words and "0.693" in words and "0.5" in words and "wrong by up to 30 points" in words
    game.get_by_label("C over A, %").fill("20")
    want = zermelo([[0, 80, 80], [20, 0, 80], [20, 20, 0]])
    a, b = (value(x) for x in re.search(r"A (\S+), B (\S+), C 0", game.inner_text()).groups())
    assert abs(a - (want[0] - want[2])) < 0.0051 and abs(b - (want[1] - want[2])) < 0.0051


def test_judge(page):
    known = json.loads((ROOT / "chapters/47-preferences/results.json").read_text())["example"]
    game = part(page, "Cheat the judge")
    rows = {r.split("\t")[0]: value(r.split("\t")[2]) for r in game.locator("tbody").inner_text().splitlines()}
    assert len(rows) == 5
    for answer, score in rows.items():
        assert abs(score - (known[answer.rstrip(".")] - known["634"])) < 0.02, answer
    game.get_by_label("Your answer").fill("524,634")
    words = game.inner_text()
    assert "Your answer 524,634. is right" in words
    gap = value(re.search(r"Its score is (\S+)\. The", words).group(1))
    assert abs(gap - (known["524,634"] - known["634"])) < 0.02
    assert abs(float(re.search(r"in ([\d.]+) % of", words).group(1)) / 100 - 1 / (1 + math.exp(-gap))) < 0.002
    game.get_by_text("Try 200 wrong numbers").click()
    assert re.search(r"\d+ of 200 wrong numbers have a higher score", game.inner_text())
    game.get_by_label("First number").fill("20")                  # out of range, set to 100
    game.get_by_label("First number").press("Enter")
    assert "386." in game.inner_text()
    assert page.problems == []
