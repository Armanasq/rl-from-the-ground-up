"""Checks and experiments of chapter 61. Writes results.json and data/page.json.

    python validate.py --smoke   # every step with few runs and other seeds, writes results.smoke.json
    python validate.py           # about ten minutes with two processes
    python validate.py --text    # only compares the numbers in index.qmd with the last results

Correctness, each against an answer that scratch.py did not produce
    plan          plan.json is the file that was fixed before the main run (hash)
    loop          the four learners against a plain loop with dictionaries, one run, the same random numbers
    coin          the spread that is left in one value after 200 flips of a coin, for each learner, against the exact recursion
    played        the exact score of three learned policies against 20 000 played episodes
    population    share of bad runs in the flat against the 10 000 stored runs of chapter 57
    interval      the interval of `compare` catches a known difference in 97.5 % of invented studies, and the four verdicts
    solutions     the exercise file accepts the solutions
Prediction
    P1 to P4 of plan.json, written before the averaged and the cooled learner were programmed
Text
    text          the numbers typed in index.qmd are the computed ones
Pilots (seed 61) and the main experiment (seeds of plan.json). What was computed after the verdict is stored under "afterwards".
"""
import contextlib
import hashlib
import io
import json
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
PLAN, TASKS = s.PLAN, list(s.WORLDS)
HASH = "11edb0c20b3b81809634db90753295e51592115c71e69b9a4b0fa170bbadc2de"
LEARNERS = list(PLAN["learners"])
STEPS = PLAN["settings"]["last"]


# ================================================================ jobs for the two processes
def job(what):
    """One cell of an experiment: ("cell", learner, setting, runs, seed), ("split", alpha, runs) or ("moments", task, alpha, runs)."""
    kind, *rest = what
    if kind == "cell":
        return s.measure(*rest)
    if kind == "split":
        alpha, runs = rest
        out = []
        for i, (task, world) in enumerate(s.WORLDS.items()):
            rng = np.random.default_rng([61, i, int(100 * alpha)])
            whole = s.scores(world, s.train(world, s.MOVES[task], runs, rng, alpha))
            halves = s.scores(world, s.train(world, s.MOVES[task] // 2, 2 * runs, rng, alpha)).reshape(2, runs)
            out.append([whole.mean(), halves.mean(), halves.max(0).mean()])
        return np.mean(out, 0).tolist()
    if kind == "moments":
        task, alpha, runs = rest
        moves, seen = s.MOVES[task], []
        times = {int(round(moves * (0.5 + 0.05 * k))) for k in range(11)}
        s.train(s.WORLDS[task], moves, runs, np.random.default_rng([61, 7, TASKS.index(task)]), alpha,
                watch=lambda t, q: seen.append(s.scores(s.WORLDS[task], q)) if t in times else None)
        x = np.array(seen)
        bad, was = x < 0.5, (x < 0.5)[5]                                # the moment at 75 % of the moves
        return {"last": x[-1].mean(), "sd": x[-1].std(ddof=1), "best moment": x.max(0).mean(), "bad at the end": bad[-1].mean(), "bad at 75 %": was.mean(),
                "still bad": [bad[k][was].mean() if was.any() else None for k in range(5, 11)], "always bad": bad.all(0).mean(), "of": int(was.sum())}


def afterwards(what):
    """Computed after the verdict was known, with seed 3. A share for the mean table, or the flat without slips."""
    kind, value, runs = what
    if kind == "tail":
        x = np.array([s.scores(w, s.train(w, s.MOVES[k], runs, np.random.default_rng([3, i, int(100 * value)]), 0.5, "averaged", tail=value)) for i, (k, w) in enumerate(s.WORLDS.items())])
        return {"mean": x.mean(), "bad": (x < 0.5).mean(), "by task": x.mean(1).tolist(), "bad by task": (x < 0.5).mean(1).tolist()}
    env, start, moves = s.TASKS["flat"]
    world = s.arrays(type(env)(s.before["MAP"], slip=value), start)
    x = s.scores(world, s.train(world, moves, runs, np.random.default_rng([3, 9, int(100 * value)]), 0.5))
    return {"mean": x.mean(), "bad": (x < 0.5).mean()}


def flat_runs(runs, every=25, alpha=0.5):
    """Many runs in the flat: the score after every 50 moves, and the score of the mean table of the quarter before that moment."""
    sums, tables = [np.zeros((runs, len(s.WORLDS["flat"][0]), 4))], []
    total = np.zeros_like(sums[0])

    def watch(t, q):
        nonlocal total
        total = total + q
        if t % every == 0:
            sums.append(total.copy())
            if t % 50 == 0:
                tables.append(q.copy())
    s.train(s.WORLDS["flat"], 1500, runs, np.random.default_rng([61, 8]), alpha, watch=watch)
    last = np.array([s.scores(s.WORLDS["flat"], q) for q in tables])
    mean = np.array([s.scores(s.WORLDS["flat"], sums[t // every] - sums[3 * t // 4 // every]) for t in range(100, 1501, 100)])
    return last, mean


# ================================================================ checks
def loop(task, moves, alpha, learner, seed):
    """Q-learning with dictionaries, from the description in the chapter. One run."""
    env, start, _ = s.TASKS[task]
    actions, rng = list(s.before["MOVES"]), np.random.default_rng(seed)
    q = {room: [0.0] * 4 for room in env.rooms}
    count, room, kept = {}, start, []
    for t in range(1, moves + 1):
        ties, explore, any_, luck = rng.random((1, 4))[0], rng.random(1)[0], rng.integers(4, size=1)[0], rng.random(1)[0]
        a = int(any_) if explore < 0.1 else max(range(4), key=lambda i: q[room][i] + 1e-9 * ties[i])
        up = 0
        for (there, r), p in env.table(room, actions[a]).items():
            up += p
            if luck < up:
                break
        count[room, a] = count.get((room, a), 0) + 1
        quarter = moves // 4
        size = {"falling": min(1, alpha / count[room, a] ** 0.5), "cooled": alpha * min(1, (moves + 1 - t) / quarter)}.get(learner, alpha)
        q[room][a] += size * (r + 0.95 * max(q.get(there, [0])) - q[room][a])
        kept.append([v for row in q.values() for v in row])
        room = there if there in q else start
    return np.mean(kept[-quarter:], 0) if learner == "averaged" else np.array(kept[-1])


def left_over(learner, size, n=200):
    """Exact variance of the value that is handed over after n flips of a fair coin."""
    if learner == "averaged":
        k, v, rho = n // 4, size / (2 - size) / 4, 1 - size
        return v / k * (1 + 2 * sum((1 - j / k) * rho ** j for j in range(1, k)))
    v = 0.0
    for i in range(1, n + 1):
        a = {"last": size, "falling": min(1, size / i ** 0.5), "cooled": size * min(1, (n + 1 - i) / (n // 4))}[learner]
        v = (1 - a) ** 2 * v + a ** 2 / 4
    return v


def coin():
    """One room. The first action pays 0 or 1, the others cost 1. After each move the episode is over."""
    new, reward, p = np.full((1, 4, 3), 1), np.full((1, 4, 3), -1.0), np.zeros((1, 4, 3))
    p[0, :, 0], reward[0, 0, :2], p[0, 0, :2] = 1, (0, 1), 0.5
    return new, reward, p, 0


def played(task, q, episodes, rng):
    """Mean discounted reward of the greedy policy, from the dictionaries of the world."""
    env, start, _ = s.TASKS[task]
    actions, rooms = list(s.before["MOVES"]), list(env.rooms)
    outcomes = {room: [(there, r, p) for (there, r), p in env.table(room, actions[int(q[i].argmax())]).items()] for i, room in enumerate(rooms)}
    dice, total = random.Random(int(rng.integers(1 << 30))), np.zeros(episodes)
    for e in range(episodes):
        room, factor = start, 1.0
        while room in outcomes and factor > 1e-4:
            luck, up = dice.random(), 0
            for there, r, p in outcomes[room]:
                up += p
                if luck < up:
                    break
            total[e] += factor * r
            room, factor = there, factor * 0.95
    return total.mean(), total.std(ddof=1) / np.sqrt(episodes)


def correctness(check, smoke):
    check("correctness", "plan", hashlib.sha256((here / "plan.json").read_bytes()).hexdigest() == HASH, "plan.json has the hash that was noted before the main run")

    gap = max(np.abs(loop(task, moves, a, learner, 3) - s.train(s.WORLDS[task], moves, 1, np.random.default_rng(3), a, learner)[0].ravel()).max()
              for task, moves in (("flat", 1200), ("cliff", 800)) for learner, a in (("last", 0.5), ("averaged", 0.7), ("cooled", 0.8), ("falling", 2.0)))
    check("correctness", "loop", gap < 1e-9, f"8 runs of 800 or 1200 moves: largest difference between two tables {gap:.1e}")

    n, rows = 2000 if smoke else 20_000, []
    for i, (learner, a) in enumerate((("last", 0.5), ("averaged", 0.5), ("cooled", 0.5), ("falling", 1.5))):
        x = s.train(coin(), 200, n, np.random.default_rng([4, i]), a, learner, epsilon=0)[:, 0, 0]
        rows.append((learner, x.std(ddof=1), left_over(learner, a) ** 0.5))
    ok = all(abs(x / y - 1) < 4 * np.sqrt(0.5 / n) + 0.01 for _, x, y in rows)
    check("correctness", "coin", ok, "; ".join(f"{k}: spread {x:.4f}, exact {y:.4f}" for k, x, y in rows))
    results["coin"] = {k: y for k, _, y in rows}

    worst, rng = 0, np.random.default_rng(5)
    for task in ("flat", "landing", "cliff"):
        world = s.WORLDS[task]
        q = s.train(world, s.MOVES[task], 1, np.random.default_rng(6), 0.5, "averaged")
        got, error = played(task, q[0], 2000 if smoke else 20_000, rng)
        exact = s.before["worth"](world, np.eye(4)[q[0].argmax(1)])
        worst = max(worst, abs(got - exact) / max(error, 1e-9))
    check("correctness", "played", worst < 4, f"three policies: the largest difference is {worst:.1f} standard errors")

    values, counts = json.loads((here / "../57-statistics/data/runs.json").read_text())["runs"]["flat, q-learning"]
    share = sum(c for v, c in zip(values, counts) if v < 0.5) / sum(counts)
    n = 1000 if smoke else 5000
    ours = np.mean(s.scores(s.WORLDS["flat"], s.train(s.WORLDS["flat"], 1500, n, np.random.default_rng(7), 0.5)) < 0.5)
    error = np.sqrt(share * (1 - share) * (1 / n + 1 / sum(counts)))
    check("correctness", "population", abs(ours - share) < 4 * error, f"{ours:.3f} of {n} runs are bad, in chapter 57 it is {share:.3f}, one standard error {error:.3f}")

    rng, tries, runs = np.random.default_rng(8), 400 if smoke else 4000, 200
    caught = 0
    for _ in range(tries):                      # two learners that fail in 10 % and in 5 % of the runs, two tasks
        a, b = np.where(rng.random((2, runs)) < 0.10, 0.0, 0.9), np.where(rng.random((2, runs)) < 0.05, 0.0, 0.9)
        _, low, high, _ = s.compare(a, b, 0.02)
        caught += low <= -0.045 <= high
    word = lambda m: s.compare(m + np.array([[0.01, -0.01] * 50]), np.array([[0.01, -0.01] * 50]), 0.02)[3]
    wide = s.compare(np.array([[1.0, -1.0] * 5]), np.array([[1.0, -1.0] * 5]), 0.02)[3]
    ok = abs(caught / tries - 0.975) < 4 * np.sqrt(0.975 * 0.025 / tries) and [word(0.1), word(0.01), word(0.0), wide] == ["a difference", "a difference, too small to matter", "no difference that matters", "undecided"]
    check("correctness", "interval", ok, f"{100 * caught / tries:.1f} % of {tries} invented studies catch the true difference, and the four verdicts")

    with contextlib.redirect_stdout(io.StringIO()):
        problems = exercise.grade(solutions)
    check("correctness", "solutions", problems == [], f"problems found: {problems}")


# ================================================================ pilots, tuning, main run
def experiments(check, smoke):
    pilot_runs, tune_runs, runs = (10, 10, 40) if smoke else (300, PLAN["tuning"]["runs"], PLAN["main"]["runs"])
    tune_seed, seed = (71, 72) if smoke else (PLAN["tuning"]["seed"], PLAN["main"]["seed"])
    started = time.time()
    with get_context("spawn").Pool(2) as pool:
        # the pole, from the 20 runs that chapter 55 kept
        kept = json.loads((here / "../55-reading/data/kept.json").read_text())
        tests, last = np.array([k["tests"] for k in kept]), np.array([k["again"][1] for k in kept])
        half = tests[:, 11]
        better = np.mean([max(a, b) for i, a in enumerate(half) for j, b in enumerate(half) if i != j])
        pairs = int(2 * 15 * 60 / PLAN_SECONDS / 2)
        results["pole"] = {"spread": last.std(ddof=1), "whole": last.mean(), "half": half.mean(), "better half": better, "pairs": pairs, "smallest effect": s.smallest_effect(last.std(ddof=1), pairs),
                           "early": np.corrcoef(tests[:, 2:5].mean(1), last)[0, 1], "best moment": np.mean([k["again"][0] for k in kept])}
        # splitting in the six tasks
        results["split"] = dict(zip(map(str, STEPS), pool.map(job, [("split", a, pilot_runs) for a in STEPS], chunksize=1)))
        results["moments"] = dict(zip(TASKS, pool.map(job, [("moments", t, 0.5, pilot_runs) for t in TASKS], chunksize=1)))
        print(json.dumps(results["pole"]), json.dumps(results["split"]), json.dumps(results["moments"]), sep="\n", flush=True)

        # tuning
        cells = [(l, a) for l in LEARNERS for a in PLAN["settings"][l]]
        tuned = dict(zip(cells, pool.map(job, [("cell", l, a, tune_runs, tune_seed) for l, a in cells], chunksize=1)))
        results["tuning"] = {l: {str(a): {"mean": x.mean(1).round(4).tolist(), "bad": (x < 0.5).mean(1).round(4).tolist()} for (k, a), x in tuned.items() if k == l} for l in LEARNERS}
        chosen = {l: max(PLAN["settings"][l], key=lambda a: tuned[l, a].mean()) for l in LEARNERS}
        rival = max(("cooled", "falling"), key=lambda l: tuned[l, chosen[l]].mean())
        results["chosen"], results["rival"] = chosen, rival
        print("chosen", chosen, "rival", rival, flush=True)

        # the main run
        main = dict(zip(LEARNERS, pool.map(job, [("cell", l, chosen[l], runs, seed) for l in LEARNERS], chunksize=1)))
        results["main"] = {l: {"mean": x.mean(), "by task": x.mean(1).tolist(), "sd": x.std(1, ddof=1).tolist(), "bad": (x < 0.5).mean(), "bad by task": (x < 0.5).mean(1).tolist()} for l, x in main.items()}
        limit = PLAN["smallest effect that matters"]
        results["comparisons"] = {f"averaged minus {l}": s.compare(main["averaged"], main[l], limit) for l in ("last", rival)}
        print(json.dumps(results["main"]), json.dumps(results["comparisons"]), sep="\n", flush=True)
        # after the verdict: other shares of the run, and the flat with less chance
        n, shares, slips = 10 if smoke else 500, (0.02, 0.05, 0.1, 0.25, 0.5, 0.75), (0.0, 0.1, 0.2)
        found = pool.map(afterwards, [("tail", x, n) for x in shares] + [("slip", x, 10 * n) for x in slips], chunksize=1)
        results["afterwards"] = {"share": dict(zip(map(str, shares), found)), "slip": dict(zip(map(str, slips), found[len(shares):]))}
        print(json.dumps(results["afterwards"]), flush=True)
        results["seconds"] = round(time.time() - started)

    d, low, high, verdict = results["comparisons"]["averaged minus last"]
    check("prediction", "P1", low > 0 and d >= limit, f"averaged beats last by 0.02 or more: {d:.3f}, from {low:.3f} to {high:.3f}, {verdict}")
    d, low, high, verdict = results["comparisons"][f"averaged minus {rival}"]
    check("prediction", "P2", verdict in ("no difference that matters", "a difference, too small to matter"), f"averaged and {rival}, no difference that matters: {d:.3f}, from {low:.3f} to {high:.3f}, {verdict}")
    a, b = results["main"]["averaged"]["bad"], results["main"]["last"]["bad"]
    check("prediction", "P3", a <= b / 3, f"averaging removes two thirds of the bad scores: {100 * b:.2f} % before, {100 * a:.2f} % after")
    check("prediction", "P4", chosen["averaged"] > chosen["last"], f"the best step size is larger with averaging: {chosen['averaged']} against {chosen['last']}")

    # what the page and the film read
    last, mean = flat_runs(60 if smoke else 400)
    bad, rng, hits, now = last < 0.5, np.random.default_rng(9), 0, 19                       # 19 is the moment after 1000 moves
    deals = 0
    while deals < (2000 if smoke else 20_000):
        four = rng.choice(bad.shape[1], 4, replace=False)
        if bad[-1, four].sum() == 1:
            deals += 1
            hits += bad[-1, four[np.argmin(last[now, four] + 1e-9 * rng.random(4))]]
    results["game"] = {"rule": hits / deals, "bad now": bad[now].mean(), "bad at the end": bad[-1].mean(), "bad then bad": bad[-1][bad[now]].mean(), "good then bad": bad[-1][~bad[now]].mean()}
    print(json.dumps(results["game"]), flush=True)
    if not smoke:
        (here / "data/page.json").write_text(json.dumps({"runs": last.T.round(2).tolist(), "tasks": TASKS, "tuning": results["tuning"], "chosen": chosen}, separators=(",", ":")) + "\n")
        (here / "data/film.json").write_text(json.dumps({"last": last[1::2, :60].round(2).tolist(), "mean": mean[:, :60].round(2).tolist()}, separators=(",", ":")) + "\n")


# ================================================================ the numbers in the chapter
def sentences(r):
    """Every sentence and table row below has to stand in index.qmd as the results give it."""
    pole, split, m, tuning, main, after = r["pole"], r["split"], r["moments"], r["tuning"], r["main"], r["afterwards"]
    three = lambda v: f"{v:.3f}"
    row = lambda *cells: "| " + " | ".join(cells) + " |"
    mean = lambda x: sum(x) / len(x)
    score = lambda l, a: mean(tuning[l][a]["mean"])
    best = [max(v[i] for v in split.values()) for i in (0, 2)]
    says = [f"it finds the bad run in {100 * r['game']['rule']:.0f} % of them", f"for {pole['whole']:.0f} moves on average, with a spread of {pole['spread']:.0f} between runs", f"After 12 000 moves it is {pole['half']:.0f}",
            f"over all pairs of runs is {pole['better half']:.0f}", f"gains {pole['better half'] - pole['whole']:.1f} moves over one whole run", f"takes about {PLAN_SECONDS} seconds of processor time", f"we can afford {pole['pairs']} whole runs",
            f"a difference of {pole['smallest effect']:.0f} moves or more", f"At its best step size, 0.5, one whole run scores {best[0]:.3f}", f"at its best step size, scores {best[1]:.3f}"]
    assert split["0.5"][0] == best[0] and [a for a, v in split.items() if v[2] > v[0]] == ["0.8", "1.0"]                     # "Only for step sizes that nobody would choose, 0.8 and 1"
    says += [row(k, f"{v['of']} of 300", f"{100 * v['still bad'][-1]:.0f} %", f"{100 * v['bad at the end']:.0f} %") for k, v in m.items()]
    assert m["flat"]["always bad"] == 0
    says += [f"ends badly in {100 * m['flat']['still bad'][-1]:.0f} % of the cases, and any run does so in {100 * m['flat']['bad at the end']:.0f} %", f"scores {mean([v['last'] for v in m.values()]):.3f} on average over the six tasks, and the best of the eleven moments of a run {mean([v['best moment'] for v in m.values()]):.3f}",
             f"there are {mean([v['best moment'] - v['last'] for v in m.values()]):.3f} to gain"]
    coin_ = r["coin"]
    says += [f"The exact value is {coin_['averaged']:.3f}. The last value has a spread of {coin_['last']:.3f}, and with the cooled step it is {coin_['cooled']:.3f}"]
    words = {"last": "last table", "averaged": "mean table", "cooled": "cooled step", "falling": "falling step"}
    says += [row(words[l], str(r["chosen"][l]), three(v["mean"]), f"{100 * v['bad']:.2f} %") for l, v in main.items()]
    for name, (d, low, high, verdict) in r["comparisons"].items():
        words_ = "last table" if "last" in name else words[r["rival"]]
        says += [f"Mean table minus {words_}: {d:.3f}, {'with an interval ' if 'last' in name else ''}from {low:.3f} to {high:.3f}. The verdict {'of the plan ' if 'last' in name else ''}is {verdict}"]
    d, low, high, _ = r["comparisons"]["averaged minus last"]
    says += [f"scores {d:.3f} more than the last table ({low:.3f} to {high:.3f}), and bad final policies go from {100 * main['last']['bad']:.1f} % to {100 * main['averaged']['bad']:.1f} %"]
    d, low, high, _ = r["comparisons"][f"averaged minus {r['rival']}"]
    says += [f"does the same up to {d:.3f} ({low:.3f} to {high:.3f})", f"In the flat it is from {100 * main['last']['bad by task'][0]:.0f} % to none in 1000", f"a few runs still end badly, {100 * main['averaged']['bad by task'][3]:.1f} % each"]
    assert main["averaged"]["bad by task"][0] == 0 and main["averaged"]["bad by task"][3] == main["averaged"]["bad by task"][4] and max(main["falling"]["bad by task"]) == main["falling"]["bad by task"][3]
    big = ("0.5", "0.6", "0.7", "0.8")
    say4 = lambda l: ", ".join(three(score(l, a)) for a in big[:3]) + " and " + three(score(l, big[3]))
    says += [f"the last table scores {say4('last')} in the tuning runs, the mean table {say4('averaged')}"]
    says += [row(k, f"{100 * after['slip'][v]['bad']:.1f} %") for k, v in (("none", "0.0"), ("one in ten", "0.1"), ("one in five", "0.2"))]
    says += [row(f"{100 * float(k):.0f} %", three(v["mean"]), f"{100 * v['bad']:.2f} %") for k, v in after["share"].items()]
    long = after["share"]["0.75"]["bad by task"]
    assert max(after["share"], key=lambda k: after["share"][k]["mean"]) == "0.25" and long[0] == 0
    says += [f"At 75 %, {100 * long[4]:.0f} % of the maze runs are bad"]
    spread = {l: sum(x * x for x in main[l]["sd"]) ** 0.5 / 6 for l in main}
    ratio = spread["last"] / spread["averaged"]
    says += [f"is {ratio:.1f} times smaller for the mean table than for the last one, so a later comparison of two learners that both hand over a mean table would need about {ratio ** 2:.0f} times fewer runs"]
    says += [f"for {pole['best moment']:.0f} moves and the last one for {pole['whole']:.0f}. The headroom is {pole['best moment'] - pole['whole']:.0f} moves, and with our budget we can see {pole['smallest effect']:.0f}"]

    def lost(l):
        keys = list(tuning[l])
        return score(l, str(r["chosen"][l])) - score(l, keys[keys.index(str(r["chosen"][l])) + 2])
    says += [f"it loses {lost('averaged'):.3f}, the cooled step {lost('cooled'):.3f}, the falling step {lost('falling'):.3f} and the last table {lost('last'):.3f}"]
    own = {l: mean([max(v["mean"][i] for v in tuning[l].values()) for i in range(6)]) for l in tuning}
    says += [f"the last table would score {own['last']:.3f}, the mean table {own['averaged']:.3f} and the cooled step {own['cooled']:.3f}"]
    share = next(c["detail"] for c in r["checks"] if c["id"] == "61-population")
    assert share.startswith("0.147 of 5000") and "0.143" in share and "error 0.006" in share
    return says


def text_check(r):
    text = " ".join((here / "index.qmd").read_text().split())
    says = sentences(r)
    missing = [x for x in says if x not in text]
    return {"id": "61-text", "kind": "text", "pass": not missing, "detail": f"{len(says)} sentences and table rows with numbers stand in the chapter as computed" if not missing else "not in the chapter: " + " // ".join(missing)}


PLAN_SECONDS = 26          # processor time of one run of 24 000 moves on the pole, measured with the program of chapter 15
results = {"checks": []}

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    path = here / ("results.smoke.json" if smoke else "results.json")
    if "--text" in sys.argv:
        old = json.loads(path.read_text())
        found = text_check(old)
        print("PASS" if found["pass"] else "FAIL", " text       ", found["detail"])
        old["checks"] = [c for c in old["checks"] if c["id"] != "61-text"] + [found]
        path.write_text(json.dumps(old, indent=1) + "\n")
        sys.exit(not found["pass"])

    def check(kind, name, ok, detail):
        results["checks"].append({"id": f"61-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)

    correctness(check, smoke)
    if not all(c["pass"] for c in results["checks"]):
        sys.exit("a check of the programs failed, so there is no main run")
    experiments(check, smoke)
    if not smoke:
        found = text_check(json.loads(json.dumps(results, default=float)))
        check("text", "text", found["pass"], found["detail"])
    path.write_text(json.dumps(results, indent=1, default=float) + "\n")
