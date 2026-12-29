"""The interactive parts of chapter 41. The expected numbers are hand calculations or come from the text."""
import re


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def numbers(text):
    return [float(x.replace("−", "-")) for x in re.findall(r"[−-]?\d+(?:\.\d+)?", text)]


def test_notebook(browser):
    game = part(browser("41-offline"), "Game: a notebook of cafés")
    rows = game.locator("table").first.locator("tbody tr")
    assert rows.count() == 8 and sorted(int(rows.nth(i).locator("td").nth(1).inner_text()) for i in range(8)) == [1, 2, 3, 5, 10, 20, 40, 80]
    name, average = rows.nth(0).locator("td").nth(0).inner_text(), float(rows.nth(0).locator("td").nth(2).inner_text())
    rows.nth(0).get_by_text("Go here").click()
    text = game.inner_text()
    assert f"The notebook gives {name} {average:g}." in text and "After 1 notebook, your cafés had" in text
    truth = float(rows.nth(0).locator("td").nth(3).inner_text())
    assert f"your cafés had {average:g} in the notebook and {truth:g} in truth" in text
    click(game, "Next notebook")
    assert game.get_by_text("Go here").count() == 8
    click(game, "Try both rules on 5000 notebooks")
    first, second = (numbers(" ".join(game.locator("table").nth(1).locator("tbody tr").nth(i).locator("td").nth(k).inner_text() for k in (1, 2))) for i in (0, 1))
    assert abs(first[0] - 7.09) < 0.12 and abs(first[1] - 5.96) < 0.12               # the numbers of the text
    assert first[0] - first[1] > second[0] - second[1]                               # the careful rule is disappointed less


def test_untried(browser):
    lab = part(browser("41-offline"), "The action that nobody tried")
    slide(lab, "Starting value of every action", 20)
    assert "promises 20 points" in lab.inner_text() and "gets −9.05" in lab.inner_text() and "win in A, B, C, D, E, F, G, H" in lab.inner_text()
    slide(lab, "Starting value of every action", -20)
    assert "gets 1.23" in lab.inner_text() and "In every room an action from the log wins" in lab.inner_text() and "holds 8 of 32" in lab.inner_text()
    click(lab, "Log of a random driver")
    assert "holds 32 of 32" in lab.inner_text()
    before = lab.inner_text()
    slide(lab, "Starting value of every action", 20)
    assert re.search(r"promises (\S+)", lab.inner_text())[1] == re.search(r"promises (\S+)", before)[1]      # nothing is left untried
