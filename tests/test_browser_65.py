"""The interactive parts of chapter 65. The expected numbers are hand calculations or come from the text."""
import re


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def test_drive(browser):
    game = part(browser("65-skills"), "Game: moves or plans")
    move = lambda name: game.get_by_role("button", name=name, exact=True)
    assert "Bring the robot to the bottom door." in game.inner_text() and move("Next goal").is_disabled()
    assert move("Go to the right door").is_disabled() and move("Go to the bottom door").is_disabled()     # the first room has a top and a left door
    click(game, "Down")
    assert "1 move, 1 choice." in game.inner_text()
    for _ in range(12):                                                                                     # a slip can end a plan early
        if "There after" in game.inner_text():
            break
        name = "Go to the bottom door" if move("Go to the bottom door").is_enabled() else "Go to the left door"
        click(game, name)
        game.page.wait_for_function("+[...document.querySelectorAll('.gridworld')[0].querySelectorAll('button')].some(b => /^(Up|Next goal)$/.test(b.textContent) && !b.disabled)", timeout=30000)
    moves, choices = map(int, re.search(r"There after (\d+) moves and (\d+) choices\.", game.inner_text()).groups())
    assert moves >= 9 and 3 <= choices <= 13                                                                 # nine moves at least from the corner to the door
    assert "needs about 13 moves on average" in game.inner_text()
    click(game, "Next goal")
    assert "Bring the robot to the bottom right corner." in game.inner_text()
    click(game, "Start again")
    assert "Bring the robot to the bottom door." in game.inner_text()


def test_sweeps(browser):
    lab = part(browser("65-skills"), "How far a sweep sees")
    assert "After 0 sweeps the start is worth 0." in lab.inner_text() and "0.01 or more: 1 of 68" in lab.inner_text()
    click(lab, "One sweep")
    assert "0.01 or more: 3 of 68" in lab.inner_text()                                                       # the door and the places on both sides of it
    lab.get_by_label("Choices").select_option("both")
    click(lab, "One sweep", "One sweep")
    assert "After 2 sweeps the start is worth 0.51." in lab.inner_text() and "The best possible value is 0.51." in lab.inner_text()
    lab.get_by_label("Goal").select_option("corner")
    lab.get_by_label("Choices").select_option("plans")
    click(lab, "Ten sweeps")
    assert "After 10 sweeps the start is worth 0." in lab.inner_text()
    lab.get_by_label("Choices").select_option("steps")
    click(lab, "Ten sweeps", "Ten sweeps", "Ten sweeps")
    assert "After 30 sweeps the start is worth 0.35." in lab.inner_text()
    click(lab, "Start again")
    assert "After 0 sweeps" in lab.inner_text()


def test_skills(browser):
    lab = part(browser("65-skills"), "Skills without a reward")
    nats = lambda: float(re.search(r"tells ([\d.]+) nats", lab.inner_text())[1])
    first = nats()
    click(lab, "One round")
    assert "Round 1:" in lab.inner_text() and nats() > first + 0.5
    click(lab, "Play")
    lab.page.wait_for_function("+document.querySelectorAll('.gridworld')[2].querySelector('.big').textContent.match(/Round (\\d+)/)[1] >= 12", timeout=30000)
    assert 1.1 < nats() <= 1.39 and "at most 1.39 are possible. 4 skills" in lab.inner_text()                # ln 4 = 1.386
    lab.locator("select").select_option("16")
    assert "Round 0:" in lab.inner_text() and "at most 2.77 are possible" in lab.inner_text()                # ln 16 = 2.773
    click(lab, "One round", "Start again")
    assert "Round 0:" in lab.inner_text()
    assert lab.page.problems == []
