"""Checks of chapter 33.   python validate.py [--smoke]      full run about 10 minutes with 2 processes
python validate.py --text          compares the text with the stored results of the last full run

correctness  must pass; compared with answers that scratch.py did not produce
  rules      number of positions, finished positions and games of tic-tac-toe, against a second program on bit masks, and the first
             move, the wins and the ties of every position
  exact      minimax for every position of both games against the second program, which works backwards from full boards
  chance     average of all random games: the example of the text worked out by hand (-1/3 for two moves, -2/3 for the others),
             and 20 000 random games against it
  by hand    the first six simulations of the text, with the numbers written down by hand
  books      after a search every visit and every result is accounted for: visits of a node are its own first visit plus those
             of its children (final positions: all visits), and its total is minus the total of its children plus its own results
  settled    with 2000 simulations the tree is right in every position with at most 4 empty cells where a mistake is possible
  no dial    with a huge c the tree visits all moves equally often, and its averages at the root go to the average of all random games
  solutions  the printed solutions pass exercise.py, whose expected numbers were worked out by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29. Known before were a pilot on 300 positions of tic-tac-toe (tree at 0 to 3 wrong decisions in 100,
             one_view at 12), the exact limits of endless random games, and a smoke run with a drop game of three in a row. That game
             was given up because random games are wrong in only 0.4 % of its positions, so that nothing could be compared
             All shares are for 400 positions with at least half of the cells empty; at 10 % the standard error is 1.5 points
  P1         in the drop game with 1000 simulations the tree makes at most half as many wrong decisions as the same number of random
             games without a tree
  P2         a tree with the sign error one_view does not lose to a random player in at least 95 % of 400 games of tic-tac-toe, though
             it loses to a perfect player in at least a third of the games
  P3         the move with the most visits is wrong less often than the move with the best average, at 30 simulations in both games
  P4         between c = 0.3 and c = 3 the share of wrong decisions of the drop game at 300 simulations changes by less than a factor 2
"""
import functools
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
few = 20 if smoke else 1
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"] = [c for c in results["checks"] if c["id"] != f"33-{name}"] + [{"id": f"33-{name}", "kind": kind, "pass": bool(ok), "detail": detail}]
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- a second program for the same games, on bit masks
def second(rows, cols, line, drop):
    """All positions that can be reached, as pairs of masks (X, O), with their exact values for the player to move."""
    size = rows * cols
    runs = [[(r + k * dr, c + k * dc) for k in range(line)] for r in range(rows) for c in range(cols) for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1))]
    wins = [sum(1 << r * cols + c for r, c in run) for run in runs if all(r < rows and 0 <= c < cols for r, c in run)]
    won = functools.cache(lambda mask: any(mask & w == w for w in wins))
    layers, after = [{(0, 0)}], {}
    while layers[-1]:
        new = set()
        for x, o in layers[-1]:
            taken, turn = x | o, len(layers) % 2                 # 1: X moves
            after[x, o] = [] if won(x) or won(o) else [(x | 1 << k, o) if turn else (x, o | 1 << k) for k in range(size)
                                                       if not taken >> k & 1 and (not drop or k >= size - cols or taken >> k + cols & 1)]
            new.update(after[x, o])
        layers.append(new)
    value, games = {}, {}
    for layer in reversed(layers):
        for p in layer:
            if after[p]:
                value[p] = max(-value[q] for q in after[p])
                games[p] = tuple(sum(games[q][k] for q in after[p]) for k in range(3))
            else:
                value[p] = -1 if won(p[0]) or won(p[1]) else 0
                games[p] = won(p[0]), won(p[1]), not (won(p[0]) or won(p[1]))
    return value, games[0, 0], after


def masks(state):
    return tuple(sum(1 << k for k, mark in enumerate(state) if mark == who) for who in "XO")


# ---------------------------------------------------------------- the games, with a memory for results and moves to save time
SHAPE = {"tic-tac-toe": (), "drop game": (4, 4, 4, True)}


EARLY = {"tic-tac-toe": 5, "drop game": 8}                       # at most half of the cells are taken


@functools.cache
def load(name):
    game = s.Rows(*SHAPE[name])
    game.score, game.moves = functools.cache(game.score), functools.cache(game.moves)
    known = {}
    s.solve(game, game.start, known)
    return game, known


def doubtful(name, empty=0):
    """Positions with that many empty cells in which at least one move throws something away."""
    game, known = load(name)
    return [x for x in known if x.count(".") >= empty and game.score(x) is None and len(s.good_moves(game, x, known)) < len(game.moves(x))]


TELL = {"tell": s.tell, "one_view": s.one_view, "one_too_late": s.one_too_late, "no_change": s.no_change}


def think(name, state, how, simulations, c, rng):
    """The move of a program, and the move with the best average in the same tree."""
    game, _ = load(name)
    if how == "flat":
        return s.without_tree(game, state, simulations, rng), None
    root = s.search(game, state, simulations, c, rng, tell=TELL[how])
    return s.decide(root), max(root.children, key=lambda m: root.children[m].total / root.children[m].n)


def wrong(job):
    """Number of wrong decisions, by visits and by average, in a list of positions."""
    name, states, how, simulations, c, seed = job
    game, known = load(name)
    rng, out = random.Random(seed), [0, 0]
    for state in states:
        good = s.good_moves(game, state, known)
        for k, move in enumerate(think(name, state, how, simulations, c, rng)):
            out[k] += move is not None and move not in good
    return out


def match(job):
    """Results of a program over some games against a random or a perfect player. The program begins in every second game."""
    how, rival, games, seed, simulations = (*job, 300)[:5]
    game, known = load("tic-tac-toe")
    rng, out = random.Random(seed), [0, 0, 0]
    for k in range(games):
        state, turn = game.start, k % 2                          # 0: the program moves
        while game.score(state) is None:
            if turn == 0:
                move = think("tic-tac-toe", state, how, simulations, 1.4, rng)[0]
            else:
                move = rng.choice(game.moves(state) if rival == "random" else s.good_moves(game, state, known))
            state, turn = game.play(state, move), 1 - turn
        result = game.score(state) * (1 if turn == 0 else -1)
        out[1 - result] += 1                                     # won, drawn, lost
    return out


def answer(job):
    """Number of wrong answers to the first mark."""
    state, simulations, seed, times = job
    game, known = load("tic-tac-toe")
    rng, good = random.Random(seed), s.good_moves(game, state, known)
    return sum(think("tic-tac-toe", state, "tell", simulations, 1.4, rng)[0] not in good for _ in range(times))


def slips(job):
    """Games against perfect play in which the tree with 300 simulations makes a mistake, and how many of them are lost at once."""
    games, seed = job
    game, known = load("tic-tac-toe")
    rng, out = random.Random(seed), [0, 0]
    for k in range(games):
        state, turn = game.start, k % 2
        while game.score(state) is None:
            good = s.good_moves(game, state, known)
            move = think("tic-tac-toe", state, "tell", 300, 1.4, rng)[0] if turn == 0 else rng.choice(good)
            if move not in good:                                 # from here on the perfect player wins
                out[0] += 1
                out[1] += state.count(".") == 8
                break
            state, turn = game.play(state, move), 1 - turn
    return out


class Script:
    """Dice that fall as written down."""

    def __init__(self, falls):
        self.falls = iter(falls)

    def randrange(self, n):
        return next(self.falls)


def main():
    pool = ProcessPoolExecutor(2)
    each = lambda work, jobs: list(pool.map(work, jobs))

    # ------------------------------------------------------------ rules and exact values
    exact, facts = [], {}
    for name, shape in SHAPE.items():
        game, known = load(name)
        value, games, after = second(*(shape or (3, 3, 3, False)))
        exact.append(len(value) == len(known) and all(value[masks(x)] == v for x, v in known.items()))
        same = all(sorted(masks(game.play(x, m)) for m in game.moves(x)) == sorted(after[masks(x)]) for x in known)
        facts[name] = {"positions": len(known), "finished": sum(game.score(x) is not None for x in known), "X, O, draws": games, "value": known[game.start], "doubtful": len(doubtful(name)),
                       "good first moves": len(s.good_moves(game, game.start, known)), "same": same}
    a, b = facts.values()
    check("correctness", "rules", a["same"] and b["same"] and b["positions"] == 161_029 and a["positions"] == 5478 and a["finished"] == 958 and sum(a["X, O, draws"]) == 255_168, f"{a}, {b}")
    check("correctness", "exact", all(exact), f"values of {a['positions']} and {b['positions']} positions, of the start {a['value']} and {b['value']}")
    results["facts"] = facts

    # ------------------------------------------------------------ random games, exactly
    game, known = load("tic-tac-toe")
    average = {}
    hand = {4: -1 / 3, 6: -2 / 3, 7: -2 / 3, 8: -1 / 3}
    ours = {m: -s.chance_value(game, game.play(s.BLOCK, m), average) for m in hand}
    rng = random.Random(1)
    sample = np.array([-s.rollout(game, game.play(s.BLOCK, 4), rng) for _ in range(20_000)])
    check("correctness", "chance", max(abs(ours[m] - hand[m]) for m in hand) < 1e-12 and abs(sample.mean() + 1 / 3) < 4 * sample.std() / 20_000 ** 0.5, f"{ours}, by random games {sample.mean():.3f}")
    limits = {}
    for name, empty in (("tic-tac-toe", 0), ("tic-tac-toe", 5), ("drop game", 0), ("drop game", 8)):
        game, known = load(name)
        states, average, misled, share = doubtful(name, empty), {}, 0, 0
        for x in states:
            value = {m: -s.chance_value(game, game.play(x, m), average) for m in game.moves(x)}
            good, top = s.good_moves(game, x, known), [m for m in value if value[m] > max(value.values()) - 1e-12]
            misled += not set(top) & set(good)
            share += sum(m not in good for m in top) / len(top)
        limits[f"{name} {empty}"] = {"doubtful": len(states), "never right": misled, "wrong share": share / len(states)}
    results["endless random games"] = limits
    game, known = load("tic-tac-toe")
    results["corners"] = {m: -s.chance_value(game, game.play(s.CORNERS, m), {}) for m in game.moves(s.CORNERS)}

    # ------------------------------------------------------------ the example of the text. O moves; the new cells are added in the order 4, 6, 7, 8
    first = iter([-1, 1, 1, 0, 0])                               # for the player to move in the new position; the fifth game is over at once
    root = s.search(s.Rows(), s.BLOCK, 6, 1.4, Script([0, 0, 0, 0, 2, 0]), evaluate=lambda *_: next(first))
    got = {m: (c.n, c.total) for m, c in root.children.items()}
    want = {4: (2, 0), 6: (1, -1), 7: (1, -1), 8: (2, 0)}
    replies = {m: {k: (c.n, c.total) for k, c in root.children[m].children.items()} for m in (4, 8)}
    check("correctness", "by hand", got == want and (root.n, root.total) == (6, 2) and replies == {4: {8: (1, 1)}, 8: {4: (1, 0)}}, f"O's moves {got}, answers {replies}")

    # ------------------------------------------------------------ every visit and every result is in the books
    own = {}

    def noted(game, state, rng):
        value = s.rollout(game, state, rng)
        own.setdefault(state, []).append(value)
        return value
    bad = 0
    for state in (s.BLOCK, s.CORNERS, "." * 9):
        own.clear()
        game, _ = load("tic-tac-toe")
        root = s.search(game, state, 2000, 1.4, rng, evaluate=noted)
        stack, results_ = [root], []
        while stack:
            node = stack.pop()
            stack += node.children.values()
            below = [c.n for c in node.children.values()], [c.total for c in node.children.values()]
            if game.score(node.state) is None and node is not root:
                bad += node.n != 1 + sum(below[0])
                results_.append((node.state, -(node.total + sum(below[1]))))
            elif node is root:
                bad += node.n != sum(below[0]) or node.total != -sum(below[1])
            else:
                bad += node.total != -game.score(node.state) * node.n
        seen = {}
        for st, v in results_:                                   # one position can have several nodes, so the sums are compared
            seen[st] = seen.get(st, 0) + v
        bad += any(sum(own[st]) != v for st, v in seen.items())
        bad += root.n != 2000
    check("correctness", "books", bad == 0, f"{bad} nodes with wrong books in three trees of 2000 simulations")

    # ------------------------------------------------------------ the tree settles at the exact move, and at chance without the bonus dial
    late = [x for x in doubtful("tic-tac-toe") if x.count(".") <= 4][::few]
    parts = [late[k::8] for k in range(8)]
    x = np.array(each(wrong, [("tic-tac-toe", p, "tell", 2000, 1.4, k) for k, p in enumerate(parts)]))
    check("correctness", "settled", x[:, 0].sum() == 0, f"{x[:, 0].sum()} wrong decisions in {len(late)} positions")
    root = s.search(game, s.BLOCK, 40_000, 1e6, rng)
    visits, means = [root.children[m].n for m in hand], [root.children[m].total / root.children[m].n for m in hand]
    check("correctness", "no dial", max(visits) - min(visits) <= 1 and max(abs(a - hand[m]) for a, m in zip(means, hand)) < 0.02, f"visits {visits}, averages {[round(a, 3) for a in means]}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ wrong decisions against simulations
    R, chosen = 400 // few, {}
    for name in SHAPE:
        chosen[name] = random.Random(33).sample(doubtful(name, EARLY[name]), R)
    pieces = lambda name: [chosen[name][k::4] for k in range(4)]

    def share(name, how, simulations, c):
        x = np.array(each(wrong, [(name, p, how, simulations, c, 100 + k) for k, p in enumerate(pieces(name))])).sum(0) / R
        return [float(v) for v in x]
    counts = (10, 30, 100, 300) if smoke else (10, 30, 100, 300, 1000, 3000)
    results["wrong"] = {name: {how: {n: share(name, how, n, 1.4) for n in counts} for how in ("tell", "flat")} for name in SHAPE}
    results["dial"] = {name: {c: share(name, "tell", 300, c) for c in (0, 0.1, 0.3, 1, 1.4, 3, 10, 100)} for name in SHAPE}
    results["signs"] = {how: {n: share("tic-tac-toe", how, n, 1.4) for n in ((300,) if smoke else (300, 3000))} for how in TELL}
    results["sample"] = R

    # ------------------------------------------------------------ matches
    G = 400 // few
    results["matches"] = {f"{how} {rival}": np.array(each(match, [(how, rival, G // 4, 7 + k) for k in range(4)])).sum(0).tolist() for how in ("flat", *TELL) for rival in ("random", "perfect")}
    results["games"] = G
    results["thirty"] = np.array(each(match, [("tell", rival, G // 4, 7 + k, 30) for rival in ("perfect",) for k in range(4)])).sum(0).tolist()

    # ------------------------------------------------------------ how a decision grows, for the figure and the film
    (game, known), grow = load("tic-tac-toe"), {}
    for state, name in ((s.BLOCK, "block"), (s.CORNERS, "corners")):
        good = s.good_moves(game, state, known)
        grow[name] = {how: {n: float(np.mean([think("tic-tac-toe", state, how, n, 1.4, random.Random(k))[0] in good for k in range(200 // few)])) for n in (10, 30, 100, 300, 1000)} for how in ("tell", "flat")}
    results["grow"] = grow

    # ------------------------------------------------------------ the first answer of the second player, and who loses a match by it
    results["openings"] = {name: {n: sum(each(answer, [(state, n, k, 100 // few) for k in range(2)])) / (2 * (100 // few)) for n in (300, 1000, 3000)} for name, state in (("corner", "X" + "." * 8), ("side", ".X" + "." * 7), ("centre", "....X...."))}
    game, known = load("tic-tac-toe")

    @functools.cache
    def length(state):
        """Moves until the end if the winner hurries and the loser delays."""
        if game.score(state) is not None:
            return 0
        after = [length(game.play(state, m)) for m in s.good_moves(game, state, known)]
        return 1 + (min(after) if known[state] == 1 else max(after))
    results["refutation"] = sorted({length(game.play("X........", m)) for m in range(1, 9) if m != 4})
    lost = np.array(each(slips, [(100 // few, k) for k in range(4)])).sum(0)
    results["slips"] = lost.tolist()                             # games with a mistake of the tree, and those in which it was the answer to the first mark

    # ------------------------------------------------------------ predictions
    top = max(counts) if smoke else 1000
    a, b = results["wrong"]["drop game"]["tell"][top][0], results["wrong"]["drop game"]["flat"][top][0]
    check("prediction", "P1", a <= b / 2, f"{a:.1%} against {b:.1%} at {top} simulations")
    a, b = results["matches"]["one_view random"], results["matches"]["one_view perfect"]
    check("prediction", "P2", (a[0] + a[1]) / G >= 0.95 and b[2] / G >= 1 / 3, f"won, drawn, lost {a} against chance, {b} against perfect play")
    x = {name: results["wrong"][name]["tell"][30] for name in SHAPE}
    check("prediction", "P3", all(a < b for a, b in x.values()), f"wrong by visits and by average {x}")
    x = [results["dial"]["drop game"][c][0] for c in (0.3, 1, 1.4, 3)]
    check("prediction", "P4", max(x) < 2 * min(x), f"{x}")
    pool.shutdown()
    finish()


def finish():
    if not smoke:                                                # the smoke run has other numbers
        text()
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps({k: x for k, x in results.items() if k != "checks"}))
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def text():
    """Every sentence with a number is built from the results and has to be in the chapter word for word."""
    r, page = json.loads(json.dumps(results)), " ".join((here / "index.qmd").read_text().split())
    pc = lambda x: f"{100 * x:.1f}"
    wrong, limit, play = r["wrong"], r["endless random games"], r["matches"]
    a, b = r["facts"].values()
    want = [f"has {a['positions']} positions", f"has {b['positions']:,} positions".replace(",", " "), f"wrong in {pc(limit['tic-tac-toe 5']['wrong share'])} % of them in tic-tac-toe and in {pc(limit['drop game 8']['wrong share'])} % in four in a row",
            f"with {r['corners']['2']:.2f} against {r['corners']['1']:.2f}"]
    x = {(name, how): pc(wrong[name][how]["1000"][0]) for name in SHAPE for how in ("tell", "flat")}
    want += [f"wrong in {x['tic-tac-toe', 'flat']} % of the positions of tic-tac-toe and in {x['drop game', 'flat']} % of those of four in a row. The tree is wrong in {x['tic-tac-toe', 'tell']} % and {x['drop game', 'tell']} %"]
    want += [f"| {title} | " + " | ".join(pc(x[0]) for x in r["dial"][name].values()) + " |" for name, title in (("tic-tac-toe", "tic-tac-toe"), ("drop game", "four in a row"))]
    want += [f"wrong in {pc(wrong[g]['tell']['30'][0])} % of the decisions, the best average in {pc(wrong[g]['tell']['30'][1])} %" for g in ("tic-tac-toe",)] + [f"it was {pc(wrong['drop game']['tell']['30'][0])} % against {pc(wrong['drop game']['tell']['30'][1])} %"]
    for how, title in (("tell", "the right sign"), ("one_view", "everybody is told the result of the top"), ("one_too_late", "one step too late"), ("no_change", "never changed"), ("flat", "no tree at all")):
        share = wrong["tic-tac-toe"]["flat"]["300"] if how == "flat" else r["signs"][how]["300"]
        want.append(f"| {title} | {pc(share[0])} | " + " | ".join(", ".join(map(str, play[f"{how} {rival}"])) for rival in ("random", "perfect")) + " |")
    want += [f"With 3000 simulations it is still wrong in {pc(r['signs']['one_view']['3000'][0])} % of the positions", f"It lost {play['one_view random'][2]} of 400 games", f"The right program lost {play['tell random'][2]}", f"the one without a tree {play['flat random'][2]}",
             f"In {r['slips'][0]} of 400 new games", f"in all {r['slips'][1]} this was its answer to the first mark", f"wrong in {r['openings']['corner']['300']:.0%} of 200 searches with 300 simulations, in {pc(r['openings']['corner']['1000'])} % with 1000".replace("%", " %", 1),
             f"lost {r['thirty'][2]} of 400 games"]
    assert r["slips"][0] == r["slips"][1] and r["refutation"] == [5] and s.good_moves(load("tic-tac-toe")[0], "X........", load("tic-tac-toe")[1]) == [4] and r["openings"]["corner"]["3000"] == 0 and r["signs"]["tell"]["3000"][0] == 0 and wrong["tic-tac-toe"]["tell"]["1000"][0] == 0
    lost = [w for w in want if w not in page]
    check("correctness", "text", not lost, f"{len(want)} passages, not in the text: {lost}")


if __name__ == "__main__":
    if "--text" in sys.argv:
        results = json.loads((here / "results.json").read_text())
        finish()
    main()
