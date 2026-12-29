"""The interactive parts of chapter 24. The expected numbers are hand calculations or come from the text."""
import re

import pytest


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def numbers(node):
    """The credits, which are the last numbers of the rows of the drawing."""
    return [float(x.replace("−", "-")) for x in node.locator("svg text").all_text_contents() if re.fullmatch(r"−?\d+(\.\d+)?", x)]


def test_whom_to_thank(browser):
    page = browser("24-gae")
    game = part(page, "Whom to thank")
    errors = [-1, -2.5, 1.5, 5.5, 9.5, 16.6]                                              # TD errors, by hand from the values of chapter 22
    assert numbers(game) == pytest.approx([x for e in errors for x in (e, e)], abs=0.051)
    dial = game.get_by_label("λ")
    dial.fill("0.5")
    assert numbers(game)[1::2] == pytest.approx([-0.1, 1.9, 8.7, 14.4, 17.8, 16.6], abs=0.051)
    assert "Every move is praised." not in game.inner_text()
    dial.fill("0.55")
    assert "Every move is praised." in game.inner_text() and "The bump into the wall is praised too" in game.inner_text()
    dial.fill("1")
    assert numbers(game)[1::2] == pytest.approx([29.6, 30.6, 33.1, 31.6, 26.1, 16.6], abs=0.051)        # 5 + 24.6 for the first move
    game.get_by_label("Critic").select_option("that knows nothing")
    assert numbers(game)[1::2] == [5, 6, 7, 8, 9, 10]                                     # the sums of rewards of chapter 21
    dial.fill("0.4")
    assert "Praise for the move to G, the move to H and the last move." in game.inner_text()
    text, drawn = game.evaluate(r"""node => { [...node.querySelectorAll("button")].find(b => b.textContent === "From the back, step by step").click();
        return [node.innerText, [...node.querySelectorAll("svg text")].filter(t => /^−?\d+(\.\d+)?$/.test(t.textContent)).length]; }""")       # at once, since the next line replaces it
    assert "The last move first." in text and drawn == 6
    game.get_by_text("H, right: 10, nothing comes after it.").wait_for(timeout=5000)
    game.get_by_text("G, right: −1 + 0.4 × 10 = 3").wait_for(timeout=5000)
    game.get_by_text("Praise for the move to G").wait_for(timeout=10000)
    click(game, "Start again")
    assert numbers(game)[0] == -1 and dial.input_value() == "0"


def test_where_is_the_best(browser):
    game = part(browser("24-gae"), "Where is the best")
    text = lambda: game.inner_text().replace("−", "-")
    assert "λ = 0: 0.226 from bias + 0.736 from noise = 0.962" in text()                   # the table of the text
    at, know = game.get_by_label("position of λ"), game.get_by_label("what the critic knows")
    at.fill("10")
    assert "λ = 0.9: 0.122 from bias + 4.91" in text()
    game.get_by_label("Runs").select_option("100")
    assert "λ = 0.9: 0.122 from bias + 0.049 from noise = 0.171" in text()
    at.fill("13")
    know.fill("5")
    assert "λ = 1: 0 from bias + 0.46 from noise = 0.46" in text()
    know.fill("2")
    game.get_by_label("Runs").select_option("1000")
    game.get_by_label("Policy").select_option("2")
    best = [k for k in range(14) if at.fill(str(k)) is None and "No λ of the dial" in text()]
    assert len(best) == 1
    click(game, "Start again")
    assert "λ = 0: 0.226 from bias + 0.736 from noise = 0.962" in text()
