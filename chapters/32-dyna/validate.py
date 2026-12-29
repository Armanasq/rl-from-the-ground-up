"""Checks of chapter 32.   python validate.py [--smoke]      full run about 15 minutes with 2 processes
python validate.py --text          compares the text with the stored results of the last full run

correctness  must pass; compared with answers that scratch.py did not produce
  hall       47 fields with the goal and a shortest route of 14 moves (Sutton and Barto, example 8.1), by a search written here
  walk       replaying the walk of the game: 10 updates backwards, 10 x 15 = 150 in random order on average, both by hand
  first run  average length of the first run: 868.7 from the equations of a random walk, solved here
  same start the first run is the same for every number of remembered moves
  no memory  Dyna-Q with n = 0 against the Q-learning update of chapter 11 on the same moves
  settled    after many replays the table of the hall is 0.95 to the power (moves to go - 1), from the search
  notebook   a notebook with the true probabilities of the flat gives the exact table of chapter 11
  shares     a remembered move with counts 3 and 1 is recalled in the ratio 3 to 1
  sweeping   prioritised sweeping against value iteration of chapter 07 on the large floor. The queue is empty, so no update
             would change a value by more than the threshold, and the error is at most threshold / (1 - discount)
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   written down on 2026-12-29, after pilot runs of the other experiments but before these four were run once
  P1         when one wall of the solved floor is opened, prioritised sweeping needs at most a quarter of the updates that
             sweeps need for the same error (median over all walls)
  P2         a bonus that is used only when an action is chosen, and not in the remembered moves, lets fewer than half of the
             learners find the shortcut. 60 learners show a share of one half with a standard error of 6.5 points
  P3         a notebook that forgets a tenth at every entry earns after the way was blocked at least 80 % of the goals of a
             notebook that remembers only the last result
  P4         the same notebook has at least 1.5 times the error of a complete one in the slippery flat after 3000 moves
"""
import json
import random
import runpy
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
few = 10 if smoke else 1                                         # the smoke run divides the number of learners
eleven = runpy.run_path(str(here / "../11-q-learning/scratch.py"))
Flat, ROOMS = eleven["Flat"], eleven["ROOMS"]
exact = eleven["best_table"](Flat())
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"32-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


def distances(hall):
    """Moves from every field to the goal, by a search backwards from the goal over the marks alone."""
    marks = hall.marks
    goal = next(c for c, m in marks.items() if m == "G")
    d, queue = {goal: 0}, deque([goal])
    while queue:
        r, c = queue.popleft()
        for near in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if marks.get(near, "#") != "#" and near not in d:
                d[near] = d[r, c] + 1
                queue.append(near)
    return d


# ---------------------------------------------------------------- experiments, one learner each
def to_short_way(job):
    """Real moves until the first goal, and until the greedy route has at most 16 moves."""
    n, alpha, seed = job
    hall, first = s.Hall(s.HALL), []

    def watch(t, q, book, over):
        if over and not first:
            first.append(t)
        if first and (s.route(hall, q) or 99) <= 16:
            first.append(t)
            return True
    s.dyna_q(hall, 20_000, n, alpha, 0.1, 0.95, random.Random(seed), watch=watch)
    return first[0], first[1] if len(first) > 1 else 20_000


def lengths(job):
    """Moves of the first 50 runs."""
    n, seed = job
    ends = [0]

    def watch(t, q, book, over):
        if over:
            ends.append(t)
        return len(ends) == 51
    s.dyna_q(s.Hall(s.HALL), 10 ** 6, n, 0.1, 0.1, 0.95, random.Random(seed), watch=watch)
    return np.diff(ends).tolist()


MARKS = [100, 300, 1000, 3000, 10_000]


def in_the_flat(job):
    """Typical error of the table of a stumbling robot after some real moves, and what the notebook allows."""
    n, keep, seed, last = job
    out = []

    def error(q):
        table = np.array([q[room] for room in ROOMS])
        return float(np.sqrt(((table - exact) ** 2).mean()))

    def watch(t, q, book, over):
        if t in MARKS[:last]:
            out.append((error(q), error(s.solve(book, 1, 1e-6)) if n == 0 and keep == 1 else 0))
    flat = Flat()
    flat.reset(seed=seed)
    s.dyna_q(flat, MARKS[last - 1], n, 0.1, 1, 1, random.Random(seed), keep=keep, watch=watch)
    return out


def only_in_choice(env, moves, n, alpha, epsilon, gamma, rng, kappa, watch):
    """Exercise 8.4 of Sutton and Barto: the bonus is added when an action is chosen, the values stay free of it."""
    q, book, last = s.table(), s.Notebook(0), {}
    memory, (state, _) = random.Random(rng.random()), env.reset()
    for t in range(1, moves + 1):
        looks = [v + kappa * (t - last.get((state, a), 0)) ** 0.5 for a, v in enumerate(q[state])]
        action = s.choose(looks, epsilon, rng)
        new, reward, over, _, _ = env.step(s.ACTIONS[action])
        s.learn(q, state, action, reward, new, over, alpha, gamma)
        book.write(state, action, reward, new, over)
        last[state, action] = t
        for _ in range(n):
            s.learn(q, *book.recall(memory), alpha, gamma)
        state = env.reset()[0] if over else new
        watch(t, q, book, over)
    return q, book


WORSE, BETTER, SAME = (s.OPEN_RIGHT, s.OPEN_LEFT, 1000, 3000, 10), (s.OPEN_LEFT, s.OPEN_BOTH, 3000, 6000, 50), (s.OPEN_LEFT, s.OPEN_LEFT, 3000, 6000, 50)


def changing(job):
    """Goals reached by then, every 50 moves, the length of the greedy route at the end, and what is known of the new gap:
    whether the robot was in it, and whether it ever tried to go up there."""
    world, kind, kappa, seed = job
    before, after, when, moves, n = world
    hall, rng = s.Hall(before), random.Random(seed)
    watch, goals = s.change(hall, when, after)
    common = hall, moves, n, 1, 0.1, 0.95, rng
    if kind in ("last", "all", "fading"):
        q, book = s.dyna_q(*common, keep={"last": 0, "all": 1, "fading": 0.9}[kind], watch=watch)
    elif kind == "choice":
        q, book = only_in_choice(*common, kappa, watch)
    else:
        q, book = s.dyna_q_plus(*common, kappa, untried=kind != "bonus", watch=watch)
    been, up = any(((3, 0), a) in book.page for a in range(4)), ((3, 0), s.ACTIONS.index("up")) in book.page
    return [0, *goals[49::50]], s.route(hall, q) or 0, been, been and not up


def finer(rows, f):
    """The same hall with every field cut into f x f."""
    return ["".join((m if m != "S" or (i, k) == (0, 0) else ".") for m in row for k in range(f)) for row in rows for i in range(f)]


def order_race(job):
    """Updates, real moves and priorities computed until the greedy route is at most a fifth too long, then the first and the third again without the first run."""
    f, sorted_, seed = job
    hall, rng, best = s.Hall(finer(s.HALL, f)), random.Random(seed), 1.2 * SHORTEST[f]
    if not sorted_:
        end = []
        s.dyna_q(hall, 10 ** 6, 5, 1, 0.1, 0.95, rng, keep=0, watch=lambda t, q, b, over: end.append(over) or (any(end[-1:]) or t % 5 == 0) and (s.route(hall, q) or 1e9) <= best)
        first = end.index(True) + 1
        return 6 * len(end), len(end), 0, 6 * (len(end) - first), 0
    book = s.Notebook(0)
    sweeper, updates, first = s.Sweeper(book.page, 0.95, 1e-4), 0, None
    state, _ = hall.reset()
    for t in range(1, 10 ** 6):
        action = s.choose(sweeper.q[state], 0.1, rng)
        new, reward, over, _, _ = hall.step(s.ACTIONS[action])
        book.write(state, action, reward, new, over)
        sweeper.note((state, action))
        if over and first is None:
            first = updates, sweeper.checks
        updates += sweeper.sweep(6)                              # 6 like Dyna-Q with 5 remembered moves and the real one
        if (over or t % 5 == 0) and (s.route(hall, sweeper.q) or 1e9) <= best:
            return updates, t, sweeper.checks, updates - (first or (0, 0))[0], sweeper.checks - (first or (0, 0))[1]
        state = hall.reset()[0] if over else new


SHORTEST = {f: distances(h := s.Hall(finer(s.HALL, f)))[h.start] for f in (1, 2, 3, 4)}


def main():
    pool = ProcessPoolExecutor(2)
    each = lambda work, jobs: list(pool.map(work, jobs, chunksize=2))
    hall = s.Hall(s.HALL)
    d = distances(hall)
    check("correctness", "hall", len(d) == 47 and d[hall.start] == 14, f"{len(d)} fields with the goal, {d[hall.start]} moves")

    # ------------------------------------------------------------ the walk of the game
    small, book, cell = s.Hall(s.SMALL), s.Notebook(), None
    cell, pairs = small.start, []
    for action in s.WALK:
        new, reward, over = small.look(cell, action)
        book.write(cell, s.ACTIONS.index(action), reward, new, over)
        pairs.append((cell, s.ACTIONS.index(action)))
        cell = new
    line = {pair: next(iter(result)) for pair, result in book.page.items()}
    way, spot = [], small.start                                  # the moves of the walk that are on the way, by hand: last exit from every field
    while spot != cell:
        pair = [p for p in pairs if p[0] == spot][-1]
        way.append(pair)
        spot = line[pair][1]

    def after_walk():
        q = s.table()
        for pair in pairs:
            s.learn(q, *pair, *line[pair], 1, 0.95)
        return q

    def knows(q):
        return max(q[small.start]) > 0
    q = after_walk()
    for pair in reversed(way[:-1]):
        assert not knows(q)
        s.learn(q, *pair, *line[pair], 1, 0.95)
    draws = []
    for k in range(3000 // few):
        rng, p = random.Random(k), after_walk()
        while not knows(p):
            s.learn(p, *book.recall(rng), 1, 0.95)
            draws.append(k)
    draws = np.bincount(draws)
    results["draws"] = float(draws.mean())
    z = abs(draws.mean() - 150) / (draws.std() / len(draws) ** 0.5)
    check("correctness", "walk", knows(q) and len(way) == 11 and len(line) == 15 and abs(max(q[small.start]) - 0.95 ** 10) < 1e-12 and z < 4,
          f"{len(way) - 1} backwards, {draws.mean():.1f} at random, start is worth {max(q[small.start]):.3f}")

    # ------------------------------------------------------------ the first run is a random walk
    cells = hall.cells
    P = np.zeros((46, 46))
    for i, c in enumerate(cells):
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            to = c[0] + dr, c[1] + dc
            to = to if hall.marks.get(to, "#") != "#" else c
            if to in cells:
                P[i, cells.index(to)] += 1 / 4
    walk = np.linalg.solve(np.eye(46) - P, np.ones(46))[cells.index(hall.start)]

    grid = [0, 1, 2, 5, 10, 20, 50, 100]
    learners = 200 // few
    found = {n: np.array(each(to_short_way, [(n, 1, k) for k in range(learners)])) for n in grid}
    first = found[0][:, 0]
    curves = {n: np.array(each(lengths, [(n, k) for k in range(100 // few)])) for n in (0, 5, 50)}
    sample = np.concatenate([first, curves[0][:, 0][learners:]])
    check("correctness", "first run", abs(sample.mean() - walk) < 4 * sample.std() / len(sample) ** 0.5, f"{sample.mean():.0f} ± {sample.std() / len(sample) ** 0.5:.0f} moves, exact {walk:.1f}")
    check("correctness", "same start", all((found[n][:, 0] == first).all() for n in grid) and all((curves[n][:, 0] == curves[0][:, 0]).all() for n in curves), f"{len(grid)} settings, {learners} learners")
    results["random walk"], results["first run"] = float(walk), [float(sample.mean()), float(sample.std() / len(sample) ** 0.5)]
    results["to short way"] = {n: {"moves": float(np.median(x[:, 1])), "after first": float(np.median(x[:, 1] - x[:, 0])), "slowest tenth": float(np.quantile(x[:, 1] - x[:, 0], 0.9)),
                                   "updates after first": float(np.median(x[:, 1] - x[:, 0]) * (n + 1)), "later than 2000": float((x[:, 1] - x[:, 0] > 2000).mean())} for n, x in found.items()}
    results["alpha"] = {f"{n} {alpha}": float(np.median(np.diff(each(to_short_way, [(n, alpha, k) for k in range(100 // few)])))) for n in (0, 5, 50) for alpha in (0.1, 0.5)}
    budget = {}
    for name, cost in (("moves", lambda n: 1), ("updates", lambda n: n + 1)):
        for total in (1500, 5000, 10_000):
            budget[f"{total} {name}"] = {n: float((x[:, 1] * cost(n) <= total).mean()) for n, x in found.items()}
    results["budget"] = budget
    results["curves"] = {n: x.mean(0).round(1).tolist() for n, x in curves.items()}
    if not smoke:
        (here / "data/found.json").write_text(json.dumps({n: x.tolist() for n, x in found.items()}) + "\n")

    # ------------------------------------------------------------ n = 0 is Q-learning, and many replays settle at the exact table
    log = []
    q, _ = s.dyna_q(Logged(log), 5000, 0, 0.3, 0.2, 0.95, random.Random(5))
    index, p = {c: i for i, c in enumerate(d)}, np.zeros((47, 4))
    for cell, a, reward, new, over in log:
        eleven["q_learning_update"](p, index[cell], a, reward, index[new], over, 0.3, 0.95)
    gap = max(abs(p[index[c]] - q[c]).max() for c in cells)
    check("correctness", "no memory", gap < 1e-12 and len(log) == 5000, f"largest difference {gap:.0e} after {len(log)} moves")
    q, book = s.dyna_q(hall, 20_000, 0, 1, 1, 0.95, random.Random(6))
    rng = random.Random(7)
    for _ in range(100_000):
        s.learn(q, *book.recall(rng), 1, 0.95)
    gap = max(abs(max(q[c]) - 0.95 ** (d[c] - 1)) for c in cells)
    check("correctness", "settled", gap < 1e-12, f"largest difference {gap:.0e}")
    true = s.Notebook()
    true.page = s.slippery_page(s.seven["Grid"](s.seven["MAP"]))
    solved = s.solve(true, 1)
    gap = max(abs(np.array(solved[room]) - exact[i]).max() for i, room in enumerate(ROOMS))
    check("correctness", "notebook", gap < 1e-8, f"largest difference {gap:.0e}")
    book = s.Notebook()
    for new in "xxyx":
        book.write("a", 0, 0, new, False)
    share = np.mean([book.recall(rng)[3] == "x" for _ in range(20_000)])
    forget = s.Notebook(0.5)
    for new in "xxy":
        forget.write("a", 0, 0, new, False)
    check("correctness", "shares", abs(share - 0.75) < 4 * (0.75 * 0.25 / 20_000) ** 0.5 and list(forget.page["a", 0].values()) == [0.75, 1], f"{share:.3f}, and fading counts {list(forget.page['a', 0].values())}")

    # ------------------------------------------------------------ the slippery flat
    R = 40 // few
    flat = {}
    for name, n, keep, last in (("0", 0, 1, 5), ("5", 5, 1, 5), ("50", 50, 1, 4 if smoke else 5), ("last only", 5, 0, 4), ("fading", 5, 0.9, 4)):
        x = np.array(each(in_the_flat, [(n, keep, k, last) for k in range(R)]))
        flat[name] = x[:, :, 0].mean(0).round(3).tolist()
        flat[name + " se"] = (x[:, :, 0].std(0) / R ** 0.5).round(3).tolist()
        if name == "0":
            flat["limit"], flat["limit se"] = x[:, :, 1].mean(0).round(3).tolist(), (x[:, :, 1].std(0) / R ** 0.5).round(3).tolist()
    results["flat"] = flat

    # ------------------------------------------------------------ worlds that change
    R, worlds = 60 // few, {}
    for name, world, kinds in (("worse", WORSE, ("last", "all", "fading", "bonus", "untried", "plus")), ("better", BETTER, ("last", "all", "bonus", "untried", "plus", "choice")), ("same", SAME, ("last", "plus"))):
        for kind in kinds:
            x = each(changing, [(world, kind, 0 if kind == "untried" else 0.001, k) for k in range(R)])
            goals, when = np.array([g for g, *_ in x]), world[2] // 50
            later = goals[:, -1] - goals[:, when]
            worlds[f"{name} {kind}"] = {"before": float(goals[:, when].mean()), "after": float(later.mean()), "after se": float(later.std() / R ** 0.5),
                                        "short way": float(np.mean([0 < r <= (16 if name != "better" else 10) for _, r, *_ in x])), "been in the gap": float(np.mean([b for *_, b, _ in x])), "never went up": float(np.mean([b for *_, b in x])),
                                       "curve": goals.mean(0).round(2).tolist()}
    kappas = {}
    for kappa in (0.001,) if smoke else (0.00001, 0.0001, 0.001, 0.01, 0.1):
        x = each(changing, [(BETTER, "plus", kappa, k) for k in range(R // 2)])
        goals = np.array([g for g, *_ in x])
        kappas[kappa] = [float(goals[:, 60].mean()), float((goals[:, -1] - goals[:, 60]).mean()), float((goals[:, -1] - goals[:, 60]).std() / (R // 2) ** 0.5)]
    results["worlds"], results["kappa"] = worlds, kappas

    # ------------------------------------------------------------ prioritised sweeping
    floor = s.seven["Grid"](s.seven["FLOOR"])
    page = s.slippery_page(floor)
    gaps, sweeps = {}, {}
    for gamma, threshold in ((0.95, 1e-2), (0.95, 1e-4), (0.95, 1e-6)):
        v = s.seven["value_iteration"](floor, gamma, 1e-12)[0]
        sweeper = s.Sweeper(page, gamma, threshold)
        updates = sweeper.sweep(10 ** 7)
        gap = max(abs(max(sweeper.q[r]) - v[r]) for r in floor.rooms)
        gaps[threshold] = gap / (threshold / (1 - gamma))
        x, k = {r: 0.0 for r in floor.rooms}, 0
        while max(abs(x[r] - v[r]) for r in floor.rooms) > gap:
            k += 1
            for r in floor.rooms:
                x[r] = max(s.seven["action_values"](floor, x, r, gamma).values())
        sweeps[threshold] = [updates, sweeper.checks, k * len(page), gap]
    check("correctness", "sweeping", max(gaps.values()) <= 1, f"error as a share of the bound {', '.join(f'{x:.2f}' for x in gaps.values())}")
    results["whole floor"] = {str(k): x for k, x in sweeps.items()}

    news = []
    rows = s.seven["FLOOR"]
    walls = [(r, c) for r, row in enumerate(rows) for c, m in enumerate(row) if m == "#" and sum((r + dr, c + dc) in floor.at and floor.at[r + dr, c + dc] not in floor.ends for dr, dc in s.MOVES.values()) > 1]
    for r, c in walls[::8 if smoke else 1]:
        opened = s.seven["Grid"]([row if k != r else row[:c] + "." + row[c + 1:] for k, row in enumerate(rows)])
        fresh = s.slippery_page(opened)
        v = s.seven["value_iteration"](opened, 0.95, 1e-12)[0]
        sweeper = s.Sweeper(dict(page), 0.95, 1e-4)
        sweeper.sweep(10 ** 7)
        start, checks = {room: max(sweeper.q[room]) for room in floor.rooms}, sweeper.checks
        for pair, results_ in fresh.items():
            if page.get(pair) != results_:
                sweeper.page[pair] = results_
                sweeper.note(pair)
        updates = sweeper.sweep(10 ** 7)
        gap = max(abs(max(sweeper.q[room]) - v[room]) for room in opened.rooms)
        x, k = {room: start.get(room, 0.0) for room in opened.rooms}, 0
        while max(abs(x[room] - v[room]) for room in opened.rooms) > gap:
            k += 1
            for room in opened.rooms:
                x[room] = max(s.seven["action_values"](opened, x, room, 0.95).values())
        news.append([updates, sweeper.checks - checks, k * len(fresh), gap])
    news = np.array(news)
    ratio = float(np.median(news[:, 0] / news[:, 2]))
    results["news"] = {"walls": len(news), "median": np.median(news, 0).tolist(), "ratio": ratio, "quarter": float((news[:, 0] <= news[:, 2] / 4).mean()), "worst ratio": float((news[:, 0] / news[:, 2]).max())}

    race = {}
    for f in SHORTEST:
        a, b = (np.array(each(order_race, [(f, flag, k) for k in range(20 // (few // 2 or 1))])) for flag in (True, False))
        race[f] = {"fields": len(distances(s.Hall(finer(s.HALL, f)))), "shortest": SHORTEST[f], "sweeping": np.median(a, 0).tolist(), "dyna": np.median(b, 0).tolist()}
    results["race"] = race

    # the box of the book with a step size of 1/2, on a complete model of the hall
    left = {}
    for alpha in (1, 0.5):
        q = s.table()
        line = {(c, a): hall.look(c, action) for c in cells for a, action in enumerate(s.ACTIONS)}
        change = lambda pair: line[pair][1] + (0 if line[pair][2] else 0.95 * max(q[line[pair][0]])) - q[pair[0]][pair[1]]
        waiting = {pair: abs(change(pair)) for pair in line if abs(change(pair)) > 1e-4}
        while waiting:
            pair = max(waiting, key=waiting.get)
            del waiting[pair]
            q[pair[0]][pair[1]] += alpha * change(pair)
            for other in line:
                if line[other][0] == pair[0] and not line[other][2] and abs(change(other)) > max(1e-4, waiting.get(other, 0)):
                    waiting[other] = abs(change(other))
        left[alpha] = max(abs(max(q[c]) - 0.95 ** (d[c] - 1)) for c in cells)
    results["empty queue"] = {str(k): x for k, x in left.items()}
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ predictions
    r = results["news"]
    check("prediction", "P1", r["ratio"] <= 0.25, f"median ratio {r['ratio']:.2f} over {r['walls']} walls, at most a quarter for {r['quarter']:.0%} of them")
    x = worlds["better choice"]["short way"]
    check("prediction", "P2", x < 0.5, f"{x:.0%} of {R} learners")
    a, b = worlds["worse fading"]["after"], worlds["worse last"]["after"]
    check("prediction", "P3", a >= 0.8 * b, f"{a:.1f} ± {worlds['worse fading']['after se']:.1f} goals against {b:.1f} ± {worlds['worse last']['after se']:.1f}")
    check("prediction", "P4", flat["fading"][3] >= 1.5 * flat["5"][3], f"{flat['fading'][3]:.2f} against {flat['5'][3]:.2f}")
    print(json.dumps({k: x for k, x in results.items() if k not in ("checks", "curves")}, indent=1))
    if not smoke:                                                # the smoke run has other numbers
        text()
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


class Logged(s.Hall):
    """The hall, with a record of every move."""

    def __init__(self, log):
        super().__init__(s.HALL)
        self.log = log

    def step(self, action):
        old = self.cell
        out = super().step(action)
        self.log.append((old, s.ACTIONS.index(action), out[1], out[0], out[2]))
        return out


def text():
    """Every sentence with a number is built from the results and has to be in the chapter word for word."""
    r, page = results, " ".join((here / "index.qmd").read_text().split())
    way, flat, worlds, race, news = r["to short way"], r["flat"], r["worlds"], r["race"], r["news"]
    way, race = ({str(k): v for k, v in x.items()} for x in (way, race))
    big = lambda x: f"{round(x):,}".replace(",", " ") if x >= 10_000 else f"{x:.0f}"
    want = [f"the average was {r['draws']:.1f}", f"{r['random walk']:.1f} moves", f"needed {r['first run'][0]:.0f} on average, with a standard error of {r['first run'][1]:.0f}"]
    want += [f"| {n} | {round(x['after first'] + 1e-9)} | {round(x['updates after first'] + 1e-9)} |" for n, x in way.items()]
    share = {k: {str(n): v for n, v in x.items()} for k, x in r["budget"].items()}
    want += [f"and {share['10000 updates']['50']:.0%} of those".replace("%", " %"), f"it is {share['1500 moves']['0']:.0%} against {share['1500 moves']['50']:.0%}".replace("%", " %")]
    assert share["10000 updates"]["0"] == 1 and [round(200 * way[n]["later than 2000"]) for n in way][1:] == [0, 0, 0, 0, 1, 3, 1]
    time = lambda price: {n: x["moves"] * (price + int(n) + 1) for n, x in way.items()}
    cheap, dear = time(1), time(10 ** 6)
    assert min(cheap, key=cheap.get) == "1" and min(dear, key=dear.get) == "100"
    want += [f"with 100 of them it takes {cheap['100'] / cheap['1']:.1f} times", f"without memory takes {dear['0'] / dear['100']:.1f} times"]
    want += [f"| {name} | " + " | ".join(f"{x:.2f}" for x in flat[key]) + " |" for name, key in (("$n = 0$", "0"), ("$n = 5$", "5"), ("$n = 50$", "50"), ("exact answer for the notebook", "limit"))]
    want += [f"cut the error from {flat['0'][2]:.2f} to {flat['5'][2]:.2f}", f"wrong by {flat['limit'][2]:.2f}", f"the error is {flat['last only'][3]:.2f} instead of {flat['5'][3]:.2f}",
             f"the error was {flat['fading'][3]:.2f} against {flat['5'][3]:.2f} after 3000 moves, {flat['fading'][3] / flat['5'][3]:.1f} times"]
    pm = lambda x: f"{x['after']:.1f} ± {x['after se']:.1f}"
    want += [f"| {name} | {pm(worlds['worse ' + k])} | {pm(worlds['better ' + k])} |" for name, k in (("plain Dyna-Q", "last"), ("guess about untried moves", "untried"), ("bonus", "bonus"), ("both, Dyna-Q+", "plus"))]
    a = worlds["worse last"]
    want += [f"in {60 * a['been in the gap']:.0f} of 60 runs", f"In {60 * a['never went up']:.0f} runs that had not happened", f"shortcut in {worlds['better bonus']['short way']:.0%} of the runs".replace("%", " %"),
             f"the goal {worlds['better bonus']['before']:.0f} times on average, against {worlds['better last']['before']:.0f} times", f"reached {worlds['same plus']['after']:.0f} goals in the last 3000 moves and the plain learner {worlds['same last']['after']:.0f}",
             f"reached {worlds['worse all']['after']:.1f} goals after the change instead of {a['after']:.1f}", f"it reached {pm(worlds['worse fading'])} goals"]
    assert all(worlds[f"better {k}"]["short way"] == 0 for k in ("last", "all", "untried", "choice")) and worlds["worse untried"]["been in the gap"] == 1 and worlds["worse untried"]["never went up"] == 0
    assert round(list(r["kappa"].values())[3][1]) == 2 and list(r["kappa"].values())[1][1] == list(r["kappa"].values())[0][1]
    x, m = list(r["whole floor"].values())[1], news["median"]
    want += [f"the largest error was {x[3]:.5f}", f"needed {big(x[0])} updates and {big(x[1])} computations", f"over all rooms {big(x[2])} updates", f"over {news['walls']} walls the queue needed {big(m[0])} updates and {big(m[1])} computations of urgency, sweeps {big(m[2])} updates",
             f"The median of the ratios was {news['ratio']:.0%}.".replace("%", " %")]
    a, b = race["1"], race["4"]
    want += [f"needs {a['dyna'][3]:.0f} updates after the first goal and prioritised sweeping {a['sweeping'][3]:.0f}. With 752 fields it is {big(b['dyna'][3])} against {b['sweeping'][3]:.0f}", f"{a['sweeping'][3]:.0f} updates needed {a['sweeping'][4]:.0f} such",
             f"it is {b['sweeping'][4] + 1e-9:.0f}, and together with the updates that is still {b['dyna'][3] / (b['sweeping'][3] + b['sweeping'][4]):.1f} times"]
    assert r["empty queue"]["0.5"] == 0.5
    lost = [w for w in want if w not in page]
    check("correctness", "text", not lost, f"{len(want)} passages, not in the text: {lost}")


if __name__ == "__main__":
    if "--text" in sys.argv:
        results = json.loads((here / "results.json").read_text())
        results["checks"] = [c for c in results["checks"] if c["id"] != "32-text"]
        text()
        (here / "results.json").write_text(json.dumps(results, indent=1) + "\n")
        raise SystemExit(not results["checks"][-1]["pass"])
    main()
