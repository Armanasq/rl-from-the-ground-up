"""The interactive parts of chapter 55. The expected numbers are those that the paper prints and sums worked out here from its table."""
import json
import re
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "chapters/55-reading/data"
ROWS = {g: r for g, r in json.loads((DATA / "scores.json").read_text())["no-op starts"]["rows"].items()}
CLAIMS = json.loads((DATA / "claims.json").read_text())


@pytest.fixture(scope="module")
def page(browser):
    return browser("55-reading")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def numbers(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace("−", "-"))]


def test_games_out_of_the_table(page):
    game = part(page, "Game")
    big, detail = game.locator(".big"), game.locator("p").nth(1)
    out, back = (game.get_by_role("button", name=n) for n in ("Take out the largest gain", "Put all back"))
    assert numbers(big.inner_text()) == [49, 241, 330] and numbers(detail.inner_text())[:2] == [94, 115]    # Table 1 of the paper: 241.1, 330.3, 93.5, 114.7
    assert "better in 30 of 49" in detail.inner_text()
    game.locator("input[type=range]").fill("6")
    left = sorted(ROWS.values(), key=lambda r: r["printed"][0] - r["printed"][1])
    for k in range(1, 12):
        assert out.is_enabled()
        out.click()
        old, new = (sum(r["printed"][i] for r in left[k:]) / (49 - k) for i in (0, 1))
        text = big.inner_text().split("from")[1]
        assert numbers(text)[:2] == [round(old), round(new)]
        assert game.locator("svg rect[fill=none]").count() == k
        assert (new <= old) == (k == 11)
    assert out.is_disabled() and "11 games had to go. Your guess was 6." in big.inner_text()
    back.click()
    game.locator("select").select_option("human starts")
    assert numbers(big.inner_text()) == [49, 122, 273]                         # Table 2
    for _ in range(18):
        out.click()
    assert out.is_disabled() and "18 games had to go" in big.inner_text()


def test_claims(page):
    quiz = part(page, "What stands")
    big, answer, record = quiz.locator(".big"), quiz.locator("p").nth(1), quiz.locator("p").last
    right = 0
    for k in range(len(CLAIMS)):
        now = next(c for c in CLAIMS if c["quote"] in big.inner_text())
        assert f"p. {now['page']}" in big.inner_text() and quiz.get_by_role("button", name="Next sentence").is_disabled()
        choice = now["evidence"] if k % 2 else "proved"
        quiz.get_by_role("button", name=choice.capitalize()).click()
        hit = choice == now["evidence"]
        right += hit
        assert answer.inner_text().startswith(f"{'Yes' if hit else 'No'}, {now['evidence']}.")
        assert record.inner_text() == f"Sentence {k + 1} of 9, {right} right."
        if k < len(CLAIMS) - 1:
            quiz.get_by_role("button", name="Next sentence").click()
    assert quiz.get_by_role("button", name="Next sentence").is_disabled()
    quiz.get_by_role("button", name="Start again").click()
    assert record.inner_text() == "Sentence 1 of 9, 0 right."


def test_another_human(page):
    human = part(page, "The human")
    big, detail, slide = human.locator(".big"), human.locator("p").last, human.locator("input[type=range]")
    assert numbers(big.inner_text()) == [17, 397] and numbers(detail.inner_text())[-2:] == [241, 330]
    slide.fill("-16")
    assert numbers(big.inner_text()) == [20, 473]                               # 100 * (18.6 - 6.3) / (18.6 - 16) = 473
    slide.fill("-18")
    assert numbers(big.inner_text()) == [88, 2050] and numbers(detail.inner_text())[-1] == round(330.3 + (2050 - 396.77) / 49)
