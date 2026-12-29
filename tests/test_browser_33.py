"""The interactive parts of chapter 33. The expected numbers are the ones done by hand in the text."""
import pytest


@pytest.fixture(scope="module")
def page(browser):
    return browser("33-search")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def rows(where):
    return [tuple(cell.strip() for cell in row.split("\t")) for row in where.locator("tbody").inner_text().strip().split("\n")]


def test_steps(page):
    tree = part(page, "One simulation at a time")
    step, whole = (tree.get_by_role("button", name=name, exact=True) for name in ("Next step", "One simulation"))
    said = tree.locator("p[aria-live]")
    for start in ("1. Walk down. O still has", "2. Add a position. O plays the centre", "3. Play to the end by chance: O wins. For X, who is to move in the new position, that is −1.", "4. Tell everybody on the way. O for the centre gets 1."):
        step.click()
        assert said.inner_text().startswith(start), said.inner_text()
    for _ in range(3):
        whole.click()
    assert rows(tree) == [("the centre", "1", "1", "1.65", "2.65, next"), ("bottom left", "1", "−1", "1.65", "0.65"), ("bottom middle", "1", "−1", "1.65", "0.65"), ("bottom right", "1", "0", "1.65", "1.65")]
    whole.click()                                                 # X completes the right column at once
    assert said.inner_text() == "4. Tell everybody on the way. O for the centre gets −1. X for bottom right gets 1."
    assert [r[4] for r in rows(tree)] == ["1.26", "0.78", "0.78", "1.78, next"]
    whole.click()
    assert [r[1] for r in rows(tree)] == ["2", "1", "1", "2"]
    for _ in range(5):
        tree.get_by_role("button", name="100 simulations").click()
    assert "506 simulations. Most visits: bottom right. That is the right move." in tree.inner_text()
    tree.get_by_role("checkbox").check()                          # with the error the search hopes that X looks away
    assert "0 simulations." in tree.inner_text()
    for _ in range(5):
        tree.get_by_role("button", name="100 simulations").click()
    assert "That loses, X completes the right column." in tree.inner_text()
    tree.get_by_role("checkbox").uncheck()


def test_game(page):
    game = part(page, "Game")
    size = game.get_by_label("Simulations for each move of the tree")
    size.select_option("3000")
    cell = lambda name: game.get_by_role("button", name=f"Put your mark: {name}", exact=True)
    cell("the centre").click()
    assert "The tree has played 3000 games in its head" in game.inner_text()
    visits = [int(t) for t in game.locator("button span:nth-child(2)").all_inner_texts() if t.strip()]
    assert len(visits) == 8 and sum(visits) == 3000
    while "Your turn" in game.inner_text():
        game.locator("button[aria-label^='Put your mark']:enabled").first.click()
    assert "You have won" not in game.locator(".big").inner_text() and "The exact answer" in game.inner_text()
    game.get_by_text("The tree begins").click()
    assert game.locator("button[aria-label^='X at']").count() == 1
    game.get_by_text("Four in a row on 4 × 4").click()
    game.get_by_text("You begin").click()
    assert game.locator("button[aria-label^='Put your mark']:enabled").count() == 4
    size.select_option("1")
    while "Your turn" in game.inner_text():
        game.locator("button[aria-label^='Put your mark']:enabled").first.click()
    assert "The exact answer" in game.inner_text()


def test_matches(page):
    play = part(page, "Does a match")
    play.get_by_text("50 games against perfect play").click()
    kind, rival, won, drawn, lost = rows(play)[0]
    assert (kind, rival) == ("the right sign", "a perfect player") and int(won) == 0 and int(drawn) + int(lost) == 50 and int(lost) <= 15      # 42 of 400 in validate.py
    play.get_by_label("How results are told").select_option("view")
    play.get_by_text("50 games against perfect play").click()
    assert int(rows(play)[0][4]) >= 20                            # 261 of 400 in validate.py
