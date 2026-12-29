"""The interactive parts of chapter 42. The expected numbers are hand calculations or come from the text."""
import re


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def slide(node, label, value):
    node.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }", str(value))


def numbers(text):
    return [float(x.replace("−", "-")) for x in re.findall(r"[−-]?\d+(?:\.\d+)?", text)]


def test_leash(browser):
    game = part(browser("42-caution"), "Game: how far may the robot leave the log?")
    drive, onward = (game.get_by_role("button", name=name) for name in ("Let the robot drive", "Next log"))
    losses, seen = [], {}
    for turn in range(15):
        assert f"Log {turn + 1} of 15" in game.inner_text()
        slide(game, "Smallest share", 1)
        assert "Only the most frequent action of each room is allowed." in game.inner_text()
        drive.click()
        promise, gets, best = numbers(re.search(r"The table promised.*", game.inner_text())[0])
        assert best == 1.23
        runs = int(re.search(r"has (\d+) runs", game.inner_text())[1])
        seen.setdefault(runs, []).append(gets)
        losses.append(best - gets)
        said = numbers(re.search(r"Your choices.*", game.inner_text())[0])
        assert abs(said[0] - sum(losses) / len(losses)) < 0.011 and said[0] == said[4]             # always 1 is what we chose
        if turn < 14:
            onward.click()
    assert sorted(map(len, seen.values())) == [5, 5, 5]
    assert max(abs(x - 1.23) for x in seen[30]) < 0.011                    # the habit of a careless expert is the best way
    assert max(abs(x - 0.24) for x in seen[300]) < 0.011                   # always right to the socket, a number of the text
    game.get_by_role("button", name="Start again").click()
    assert "Log 1 of 15" in game.inner_text() and "Points lost" not in game.inner_text()


def test_lucky(browser):
    room = part(browser("42-caution"), "One room, two actions")
    slide(room, "Caution α", 0)
    assert "Usual action 2, rare action 5. The robot takes the rare one." in room.inner_text()
    assert "change places at α = 0.32" in room.inner_text()                 # 3 / (0.5 (1 / 0.05 - 1 / 0.95)) = 0.3167
    slide(room, "Caution α", 0.3)
    assert "takes the rare one" in room.inner_text() and "loses 2." in room.inner_text()
    slide(room, "Caution α", 0.32)
    assert "takes the usual one" in room.inner_text() and "loses 3 points" in room.inner_text()
    slide(room, "Records of the rare action, out of 100", 50)
    slide(room, "Caution α", 1)
    # d = 3 - 2 tanh(d / 2) gives d = 1.646, so the usual action has the softmax share 0.162: 2 - (0.162 / 0.5 - 1) and 5 - (0.838 / 0.5 - 1)
    assert "Usual action 2.68, rare action 4.32." in room.inner_text() and "no α changes the order" in room.inner_text()
