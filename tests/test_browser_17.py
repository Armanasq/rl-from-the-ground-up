"""The interactive parts of chapter 17, against numbers worked out by hand."""
import re


def part(page, name):
    return page.locator(f".gridworld[aria-label='{name}']")


def click(where, name):
    where.get_by_role("button", name=name, exact=True).click()


def test_replay(browser):
    game = part(browser("17-replay"), "Game: which step do you replay?")
    click(game, "Replay room 1 right")
    assert "stays 0, nothing was learned" in game.inner_text()
    click(game, "Start again")
    for room, worth in ((4, "1"), (3, "0.9"), (2, "0.81"), (1, "0.73")):
        click(game, f"Replay room {room} right")
        assert f"goes from 0 to {worth}." in game.inner_text()
    assert "Finished. All values are right after 4 replayed steps, all chosen by you." in game.inner_text()
    total = 0
    for _ in range(60):
        click(game, "Start again")
        click(game, "By chance to the end")
        total += int(re.search(r"after (\d+) replayed steps, all drawn by chance", game.inner_text())[1])
    assert 35 < total / 60 < 78                                  # 56.25, one game scatters by about 34, so 60 games by 4.4


def test_tree(browser):
    game = part(browser("17-replay"), "Find the leaf")
    click(game, "Leaf 3")
    text = game.inner_text()
    assert "Yes, leaf 3." in text and "7 is not below 4, go right with 7 − 4 = 3. Then 3 is below 4, go left. 1 of 1 right." in text
    for _ in range(12):
        click(game, "Next one")
        task = game.evaluate("e => e.task")
        leaf = next(i for i in range(4) if task["draw"] < sum(task["leaves"][:i + 1]))
        click(game, f"Leaf {leaf % 4 + 1}")
        assert f"Yes, leaf {leaf + 1}." in game.inner_text()
    assert "13 of 13 right" in game.inner_text()


def test_doubt(browser):
    game = part(browser("17-replay"), "Eight rooms in the dark")
    assert "is 0.309" in game.inner_text() and "once in 12 177 runs" in game.inner_text()      # normal table: 0.308538, and 1/0.308538^8
    click(game, "100 000 runs")
    found = int(re.search(r"reached (\d+) times", game.inner_text())[1])
    assert 0 < found < 25                                        # 8.2 expected, standard deviation 2.9
    game.get_by_role("checkbox").check()
    assert "No runs yet." in game.inner_text() and "once in 3.2 runs" in game.inner_text()
    click(game, "100 000 runs")
    found = int(re.search(r"reached (\d+) (\d+) times", game.inner_text())[0].replace("reached ", "").replace(" ", "").replace("times", ""))
    assert abs(found - 30854) < 800
    game.get_by_label("Learned disadvantage").evaluate("e => { e.value = 0; e.dispatchEvent(new Event('input')); }")
    assert "is 0.5" in game.inner_text() and "once in 2 runs" in game.inner_text()
