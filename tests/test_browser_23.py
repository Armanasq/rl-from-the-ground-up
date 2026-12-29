"""The interactive parts of chapter 23. The expected numbers are hand calculations or come from the text."""
import re

import pytest


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def click(node, *names):
    for name in names:
        node.get_by_text(name, exact=True).click()


def number(text):
    return float(text.replace("−", "-"))


def test_who_saw_more(browser):
    page = browser("23-parallel")
    game = part(page, "Who saw more")
    for robots, worth in ((1, 19.9), (4, 23.0), (16, 35.1), (64, 64)):                    # the table of the text
        game.get_by_label("Robots").select_option(str(robots))
        click(game, "Collect 2000 batches")
        text = game.inner_text()
        found = re.search(r"as good as (\d+) moves drawn independently.* says (\d+(?:\.\d+)?)", text)
        assert float(found[2]) == worth
        assert float(found[1]) == pytest.approx(worth, rel=0.12)                          # 2000 batches, their error scatters by at most 100 %
    click(game, "Collect 64 moves")
    game.get_by_text(re.compile("64 robots: the squared error")).wait_for()
    counts = [int(x) for x in game.locator("svg text").all_text_contents() if re.fullmatch(r"\d+", x)]
    assert sum(counts) == 64
    game.get_by_label("Robots").select_option("1")
    click(game, "Collect 64 moves")
    assert game.get_by_text("Collect 2000 batches", exact=True).is_disabled()
    game.get_by_text(re.compile("1 robot: the squared error")).wait_for(timeout=20000)
    click(game, "Start again")
    assert "Collect 64 moves." in game.inner_text()


def test_read_the_log(browser):
    game = part(browser("23-parallel"), "Read the log")
    values = {}
    for _ in range(3):
        click(game, "New log")
        text = game.inner_text()
        values = {room: number(v) for room, v in re.findall(r"([A-H]) (−?\d+(?:\.\d+)?)[,.]", re.search(r"The critic says .*", text)[0])}
        assert len(values) == 8 and game.get_by_text("Check", exact=True).is_disabled()
        rows = re.findall(r"\d\. (.+?), (\w+), reward (−?\d+), next ([^,\n]+)((?:, terminated)?)((?:, truncated)?)", text)
        assert len(rows) == 8
        over, targets = False, []
        for t, (_, _, reward, to, ended, stopped) in enumerate(rows):
            answer = "skip" if over else "alone" if ended else "next"
            targets.append(None if over else number(reward) + (0 if ended else values[to]))
            over = not over and bool(ended or stopped)
            game.get_by_label(f"Row {t + 1}", exact=True).select_option(answer)
        click(game, "Check")
        text = game.inner_text()
        assert "8 of 8 rows are right" in text
        said = [number(x) for x in re.findall(r"(?:the target is|=) (−?\d+(?:\.\d+)?)\.", text)]
        assert said == pytest.approx([x for x in targets if x is not None], abs=0.11)
    game.get_by_label("Row 1", exact=True).select_option("skip")
    click(game, "Check")
    assert "7 of 8 rows are right" in game.inner_text()
