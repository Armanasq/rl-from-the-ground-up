"""The interactive parts of chapter 53, compared with hand calculations."""
import re

import pytest


@pytest.fixture(scope="module")
def page(browser):
    return browser("53-agents")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_answer_or_ask(page):
    game = part(page, "Answer or ask?")
    assert "Sum 1 of 8" in game.inner_text() and "3 calls left" in game.inner_text()
    total, breakdowns = 0, 0
    for number in range(1, 9):                                                                          # asks every time, so that each payment is 0.8, 0.6, 0.4 or a guess after three breakdowns
        failed = 0
        while f"Sum {number} of 8" in game.inner_text():
            if failed == 3:
                assert game.get_by_text("Ask for 0.20").is_disabled()
                game.get_by_text("Answer yourself").click()
                break
            game.get_by_text("Ask for 0.20").click()
            failed += "broke down" in game.inner_text()
        paid = float(re.search(r"This sum paid (−?[\d.]+)\.", game.inner_text()).group(1).replace("−", "-"))
        assert abs(paid - (1 - 0.2 * (failed + 1))) < 1e-9 if failed < 3 else round(paid, 2) in (0.4, -0.6)
        total, breakdowns = total + paid, breakdowns + failed
    words = game.inner_text()
    assert f"You earned {total:.2f} with 8 sums" in words.replace("−", "-")
    # chances 0.95, 0.8 and 0.9 are above 0.7333 and are answered at once; the others are worth 0.55 (1 + 1/4 + 1/16) + chance / 64
    best = 0.95 + 0.8 + 0.9 + 5 * 0.721875 + (0.05 + 0.6 + 0.3 + 0.7 + 0.5) / 64
    assert f"earns {best:.2f} on average" in words and "below 0.73" in words
    game.get_by_text("Start again").click()
    assert "Sum 1 of 8" in game.inner_text()
    for _ in range(8):
        game.get_by_text("Answer yourself").click()
    earned = float(re.search(r"You earned ([\d.]+)", game.inner_text()).group(1))
    assert earned == round(earned) and 0 <= earned <= 8


def test_which_mistake(page):
    game = part(page, "Which mistake?")
    # 397+985=?<>?<1382>1382.   credit of each sign, worked out by hand. None where the program gives none
    prize = [1] * 5
    wanted = {0: [0.6, None, None, 0.8, *[None] * 6, *prize], 1: [-0.2, None, None, -0.2, *[None] * 6, *prize],
              2: [2.6, None, None, 1.8, *[None] * 6, *prize], 3: [0.6, 0.8, 0.8, 0.8, *prize, 1, *prize]}
    names = ["No mistake", "The credit stops at the tool", "The prize is paid at every call", "It learns the tool's words"]
    seen, right = set(), 0
    game.get_by_label("Run").select_option(label="397+985=?<>?<1382>1382.")
    for number in range(1, 25):
        mistake = game.evaluate("node => node.mistake")
        words = game.locator("svg").get_attribute("aria-label").split(": ", 1)[1].split(", ")
        got = [None if w.split(" ")[1] == "none" else float(w.split(" ")[1].replace("−", "-")) for w in words]
        assert got == wanted[mistake]
        game.get_by_text(names[mistake if number > 1 else (mistake + 1) % 4], exact=True).click()
        right += number > 1
        assert ("Right." if number > 1 else "No.") in game.inner_text() and f"You were right in {right} of {number} program" in game.inner_text()
        seen.add(mistake)
        game.get_by_text("Another program").click()
        if len(seen) == 4:
            break
    assert seen == {0, 1, 2, 3}
    game.get_by_label("Run").select_option(label="96+7=?<>103.")
    assert page.problems == []
