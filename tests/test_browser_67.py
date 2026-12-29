"""The interactive parts of chapter 67. The expected numbers are hand calculations or come from the text."""


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def test_dial(browser):
    game = part(browser("67-transfer"), "Game: where should")
    show = game.get_by_text("Show me the answer")
    assert show.is_disabled()
    click(game, "Send both jobs")                                      # 0.8 x 25 = 20 and 0.2 x 25 = 5
    assert "Waiting at 5: job A loses 20, job B 5, together 25." in game.inner_text()
    for place in (0, 2):                                               # 0.2 x 100 = 20; 0.8 x 4 + 0.2 x 64 = 16
        slide(game, "Waiting place of the dial", place)
        click(game, "Send both jobs")
    assert "3 tries: 5 gives 25, 0 gives 20, 2 gives 16. Best so far: 16." in game.inner_text()
    click(game, "Show me the answer")
    assert "The best waiting place is 2, with 16 together." in game.inner_text()
    click(game, "One step for the job")
    assert show.is_disabled()
    for place in (2, 5, 8):                                            # 0.8 x 0.4^2 + 0.2 x 6.4^2 = 8.32; 0.8 + 3.2; 2.048 + 0.512
        slide(game, "Waiting place of the dial", place)
        click(game, "Send both jobs")
    assert "2 gives 8.32, 5 gives 4, 8 gives 2.56. Best so far: 2.56." in game.inner_text()


def test_old_plans(browser):
    lab = part(browser("67-transfer"), "Old plans")
    text = lab.inner_text()
    for number in ("3.77", "−9.34", "2.75", "4.09"):
        assert number in text
    assert "The combined plan earns 0.32 more than any old plan. It is the best plan." in text
    for name, value in (("socket", 4), ("stairs", 5), ("charger", 8)):
        slide(lab, f"Pay at the {name}", value)
    assert "combined from the old ones" in lab.inner_text()
    for name, value in (("socket", 10), ("stairs", 0), ("charger", 0)):
        slide(lab, f"Pay at the {name}", value)
    assert "7.53" in lab.inner_text() and "The combined plan is as good as the best old one, and there is no better plan." in lab.inner_text()     # the job of the first plan


def test_starts(browser):
    lab = part(browser("67-transfer"), "Four starts")
    assert "After 0 steps: average total −6.86 for this job." in lab.inner_text() and "Average over the three jobs after 0 steps: −8.24." in lab.inner_text()
    lab.locator("select").nth(0).select_option("1 step")
    lab.locator("select").nth(1).select_option("2")
    for _ in range(10):
        click(lab, "One step")
    assert "After 10 steps: average total −1.65 for this job." in lab.inner_text() and "A robot that is told the job gets 5.13." in lab.inner_text()
    assert lab.get_by_text("One step", exact=True).is_disabled()
    lab.locator("select").nth(0).select_option("0 steps")
    click(lab, "Play")
    lab.page.wait_for_function("+document.querySelectorAll('.gridworld')[2].querySelector('.big').textContent.match(/After (\\d+)/)[1] >= 2", timeout=30000)
    click(lab, "Pause")
    assert "Average over the three jobs after" in lab.inner_text() and ": 1.62." in lab.inner_text()
    assert lab.page.problems == []
