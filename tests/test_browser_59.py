"""The interactive parts of chapter 59. What is expected comes from the errors of the table in the text and from the rule of the test, worked out here again."""
import re

import pytest

LINES = {                                                                   # the wrong lines as they are printed in the chapter's table
    "no end": "reward + gamma * best", "reward discounted": "gamma * (reward + (1 - terminated) * best)", "one shape too many": "net(state).gather(1, action[:, None])",
    "wrong row": "self.next_state[i - 1]", "few rows": "rng.integers(batch, size=batch)", "whole division": "step // over", "state too late": "buffer.add(new,",
    "clock is an end": "terminated or truncated)", "clock forgotten": "if terminated else new", "wrong network": "Adam(target_net.parameters()", "large step": "lr=5e-2", "copy is no copy": "return net"}
BY_HAND = {"no end", "reward discounted", "one shape too many", "whole division"}   # target, target, loss and share of random moves can be worked out on paper


@pytest.fixture(scope="module")
def page(browser):
    return browser("59-debugging")


def part(page, label):
    return page.locator(f".gridworld[aria-label^='{label}']")


def test_find_the_wrong_line(page):
    game = part(page, "Game")
    press = lambda name: game.get_by_role("button", name=name, exact=False).first.click()
    big, log, record = game.locator(".big"), game.locator("ul li"), game.locator("p[aria-live]").last
    seen = set()
    for _ in range(14):
        now = game.evaluate("e => e.now")
        seen.add(now)
        assert log.count() == 0 and record.inner_text().startswith("0 tests, 0 seconds")
        press("Train it on the pole")
        assert log.count() == 1 and game.locator("svg polyline").count() == 1 and game.get_by_role("button", name="Train it on the pole").is_disabled()
        press("Compare one update")
        assert log.nth(1).inner_text().endswith("nothing wrong") == (now not in BY_HAND), now
        if now == "right":
            press("There is no error")
        else:
            press("There is no error")
            assert big.inner_text().startswith("There is an error.")
            if now in LINES:
                line = game.locator("ol button").filter(has_text=LINES[now])
                assert line.count() == 1, now
            else:                                                           # the line before the gap is missing
                assert game.locator("ol button").filter(has_text="zero_grad").count() == 0
                line = game.locator("ol button").filter(has_text="backward()")
            line.click()
        assert big.inner_text().startswith("Right, after 2 tests"), (now, big.inner_text())
        assert f"Found so far: {len(seen)}" in record.inner_text()
        press("Next program")
    assert seen == {*LINES, "slopes pile up", "right"}
    press("Show me the line")
    assert big.inner_text().startswith("The answer.")


def test_tolerance(page):
    part_ = part(page, "A tolerance")
    big, slide = part_.locator(".big"), part_.locator("input[type=range]")
    counts = lambda: [int(x) for x in re.findall(r"\d+", big.inner_text())]
    found = {}
    for moves in ("100", "3000"):
        part_.locator("select").select_option(moves)
        values = part_.evaluate("e => e.values")
        for limit in ("0.05", "0.2"):
            slide.fill(limit)
            alarms, n, hits, _ = counts()
            assert n == 200 and alarms == sum(e > float(limit) for e in values["good"]) and hits == sum(e > float(limit) for e in values["bad"])
        edge = sorted(values["good"])[190]                                 # 95 % of the right learners pass
        found[moves] = sum(e > edge for e in values["bad"]) / 200
    assert found["3000"] > 0.85 and found["100"] < 0.6                     # 97 % and 39 % on the page, from 2000 learners each
    slide.fill("0.01")
    assert counts()[2] == 200
    before = part_.evaluate("e => e.values.good[0]")
    part_.get_by_role("button", name="New learners").click()
    assert part_.evaluate("e => e.values.good[0]") != before
