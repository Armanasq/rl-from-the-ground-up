"""The interactive parts of chapter 70. The expected numbers are hand calculations or come from the text."""
import math
import re


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def test_socket_game(browser):
    game = part(browser("70-theory"), "Game: which socket")
    total = 0
    for round_ in range(1, 7):
        assert "No visits yet." in game.inner_text()
        click(game, "10 visits to each", "1 visit to each")
        text = game.inner_text()
        assert f"Round {round_} of 6." in text and "After 11 visits to each" in text and "Cost so far 22." in text
        click(game, "Take the left one")
        gain = int(re.search(r"This round brings (?:500|0) − 22 = (−?\d+)\.", game.inner_text())[1].replace("−", "-"))
        assert gain in (478, -22)
        total += gain
    mean = int(re.search(r"average over 6 rounds is (−?\d+)\.", game.inner_text())[1].replace("−", "-"))
    assert abs(mean - total / 6) <= 0.51 and "29 to each socket" in game.inner_text()
    assert game.get_by_text("Take the left one").is_disabled()
    click(game, "Start again")
    assert "Round 1 of 6." in game.inner_text()


def test_two_bounds(browser):
    lab = part(browser("70-theory"), "One chance")
    text = lab.inner_text()
    assert "wrong in 7.7 % of the cases" in text and "at most 36.8 %" in text and "below 3.3 %" in text
    slide(lab, "Visits to each", 5)
    slide(lab, "Better socket works in % of the visits, the other in 50 %", 90)
    # exact: sum over the binomials of 5 visits with 0.5 and 0.9, half for equal
    b, g = ([math.comb(5, k) * p**k * (1 - p)**(5 - k) for k in range(6)] for p in (0.5, 0.9))
    exact = sum(b[k] * (sum(g[:k]) + g[k] / 2) for k in range(6))
    assert f"wrong in {round(100 * exact, 1):g} % of the cases" in lab.inner_text() and f"at most {round(100 * math.exp(-5 * 0.16), 1):g} %" in lab.inner_text()


def test_lock(browser):
    lab = part(browser("70-theory"), "Hope in a row")
    assert "Run 1: the plan hopes to open the lock with 1 and does so with 0.01." in lab.inner_text()
    lab.locator("select").select_option("a drawn world")
    click(lab, "To the end")
    assert "The best possible chance is 0.77. This plan is within a tenth of it." in lab.inner_text()
    lab.locator("select").select_option("bonus of the proof")
    click(lab, "One step", "One step", "Play")
    lab.page.wait_for_function("+document.querySelectorAll('.gridworld')[2].querySelector('.big').textContent.match(/Run (\\d+)/)[1] >= 12", timeout=30000)
    click(lab, "Pause", "To the end")
    hope, true = map(float, re.search(r"with ([\d.]+) and does so with ([\d.]+)\.", lab.inner_text()).groups())
    assert hope >= 0.77 >= true > 0.6
    click(lab, "Start again")
    assert "Run 1:" in lab.inner_text()
    assert lab.page.problems == []
