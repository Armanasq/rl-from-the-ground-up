"""The interactive parts of chapter 40. The expected numbers are hand calculations or come from the text."""
import re


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def wish(game, *values):
    for name, value in zip(("Every move", "Socket", "Stairs", "Charger"), values):
        slide(game, name, value)
    return int(re.search(r"explain (\d) arrows? of 8", game.inner_text())[1])


def test_wish(browser):
    game = part(browser("40-motives"), "Game: guess the wish")
    keep = game.get_by_text("Keep this one", exact=True)
    assert wish(game, 0, 0, 0, 0) == 8 and "any other" in game.inner_text()        # without rewards everything is best
    keep.click()
    assert keep.is_disabled() and game.locator("tbody tr").count() == 1
    assert wish(game, -1, 5, -10, 10) == 8 or wish(game, -1, 0, -10, 10) == 8
    assert wish(game, -1, 15, 0, 0) < 8 and keep.is_disabled()                     # only the socket pays
    assert "would do something else" in game.inner_text()
    click(game, "What did the expert want?")
    assert "3 for socket" in game.inner_text() and "1080 settings of the sliders, 133 explain" in game.inner_text()


def test_fit(browser):
    lab = part(browser("40-motives"), "From counts to rewards")
    cell = lambda row, column: float(lab.locator("tbody tr").nth(row).locator("td").nth(column).inner_text().replace("−", "-"))
    assert cell(0, 1) == 4.187 and cell(3, 1) == 0.517                             # the expert's counts from the text
    first = [cell(k, 1) - cell(k, 2) for k in range(4)]
    click(lab, "1 step")
    assert all(abs(cell(k, 3) - 2 * first[k]) < 0.01 for k in range(4))            # the gradient, by hand, with step size 2
    for _ in range(10):
        click(lab, "100 steps")
    before = [cell(k, 2) for k in range(4)]
    gap = float(re.search(r"expert is (\d+\.\d+)", lab.inner_text())[1])
    assert "After 1001 steps" in lab.inner_text() and gap < 0.03
    rewards = [cell(k, 3) for k in range(4)]
    slide(lab, "Potential of every room", 5)
    assert [cell(k, 2) for k in range(4)] == before and abs(cell(0, 3) - rewards[0] + 0.5) < 0.011 and abs(cell(3, 3) - rewards[3] + 5) < 0.011
    assert "it would stay" in lab.inner_text()
    slide(lab, "Potential of every room", -5)
    assert "it would go" in lab.inner_text()
