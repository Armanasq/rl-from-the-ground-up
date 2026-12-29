"""The interactive parts of chapter 66. The expected numbers are hand calculations or come from the text."""
import pytest


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def test_cat_that_watches(browser):
    game = part(browser("66-together"), "Game: two doors")
    click(game, "Go left")                                             # the cat starts left: 50 % is at least 40 %
    assert "You go left, the cat sits left. Caught, −1." in game.inner_text()
    click(game, "Go left")
    assert "total so far −2" in game.inner_text()
    click(game, "Start again")
    assert game.get_by_text("Show me what the cat does").is_disabled()
    for _ in range(5):
        click(game, "Go right", "Go left")                             # 1 + 2 each time
    assert "Round 11 of 20, total so far +15." in game.inner_text()
    click(game, "Show me what the cat does")
    assert "+30 in 20 rounds" in game.inner_text()
    for _ in range(5):
        click(game, "Go right", "Go left")
    assert "Your total is +30, an average of 1.5 per round." in game.inner_text() and "+30 against the cat that watches" in game.inner_text()
    assert game.get_by_text("Go left", exact=True).is_disabled()


def test_cat_with_a_coin(browser):
    game = part(browser("66-together"), "Game: two doors")
    click(game, "The cat with a coin")
    left = 0
    for _ in range(3):
        for k in range(20):
            click(game, "Go right")
            left += "the cat sits left" in game.inner_text()
        if _ < 2:
            click(game, "Start again")
    assert 20 <= left <= 52                                            # 60 tosses with 0.6: 36, standard deviation 3.8
    click(game, "Show me what the cat does")
    assert "No plan has an average above 0.2" in game.inner_text()


def test_two_learners(browser):
    lab = part(browser("66-together"), "Two learners")
    assert "Round 0: robot left 0.5, cat left 0.5. Best answers would win 0.5 more." in lab.inner_text()      # 2 - 1.5 = 0.5 for the robot, 1 - 1 = 0 for the cat
    click(lab, "One round")                                           # gains 0.5 and 0 for the robot, 0 and -0.5 for the cat, step 0.1: 1 / (1 + e^-0.05) = 0.51 and 0.51
    assert "Round 1: robot left 0.51, cat left 0.51." in lab.inner_text()
    click(lab, "To round 400")
    assert "Best answers would win 1.44 more." in lab.inner_text()
    lab.locator("select").select_option("0.3 ahead")
    click(lab, "To round 400")
    assert "Round 400: robot left 0.4, cat left 0.6. Best answers would win 0 more." in lab.inner_text()
    click(lab, "Start again", "Play")
    lab.page.wait_for_function("+document.querySelectorAll('.gridworld')[1].querySelector('.big').textContent.match(/Round (\\d+)/)[1] >= 15", timeout=30000)
    click(lab, "Pause")


def test_tables(browser):
    lab = part(browser("66-together"), "One pay table")
    text = lab.inner_text()
    assert "At a pay of 8, the robots lift with: best rising table." in text
    assert "Squared error 288" in text and "Squared error 320" in text
    slide = lambda v: lab.get_by_label("Pay for lifting together", exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(v))
    slide(6)
    assert "At a pay of 6, no method makes the robots lift." in lab.inner_text() and "Squared error 259" in lab.inner_text()       # 0.8 x 18^2
    slide(20)
    assert "best sum, best rising table, QMIX" in lab.inner_text()
    assert lab.page.problems == pytest.approx([])
