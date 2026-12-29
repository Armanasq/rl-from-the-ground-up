"""Checks and experiments of chapter 59.   python validate.py [--smoke | --page]     (2 processes, about 20 minutes on a busy machine)

--page (1 minute) takes the runs from results.json and data/runs.json, repeats the last three correctness checks and rewrites data/cases.json

correctness  must pass; compared with answers that scratch.py did not produce
  one line   every planted error and every small change differs from the program of chapter 15 in one place, found with difflib
  corridor   the ten typed values against value iteration written here
  discounted a reward that is discounted too lowers every value of the corridor by a tenth, so the largest gap must be 0.1 * 10 = 1
  clock      average values of the learner with the wrong record against the exact fixed point, solved here over (room, clock)
  halving    first_bad against looking at every version, all places of the error for 2 to 130 versions, never more than ceil(log2(n - 1)) tests
  right      the program of chapter 15 passes every check of the ladder
  solutions  the printed solutions pass exercise.py, whose expected answers are worked out by hand
  relu       (exercise 3) a ReLU after the last layer is found by `by heart` and by the corridor
  buttons    (exercise 4) a corridor with 20 actions, ten for each direction, separates "few rows" from the right program: 3 runs each, no overlap
  text       numbers typed in the text against the values here
prediction   written on 2026-12-29 before the full run. Known then: what the ladder says about the 13 planted errors (it was built with
             them in view), one right run on the pole, the list of small changes, and the corridor of `clock` for 5 lengths
  P1         on the pole a wrong program is not noticed most of the time: of the 65 runs with a planted error (5 each, 12 000 moves) fewer
             than half score below the lowest of 15 right runs. With a spread of about 60 moves, 5 against 15 runs show a difference
             of 2.8 * 60 * sqrt(1/5 + 1/15) = 87 moves in the mean, so nothing is claimed about single errors with a smaller one
  P2         at least one wrong program has a higher mean score than the right one
  P3         the ladder misses at most 20 of the small changes (guess from reading the list: the defaults of `train` and the lines that
             only write the history)
  P4         none of 30 right runs in the corridor is further off than the tolerance of 0.1
  P5         the loss of the right program is higher in the last 2000 moves than in the first 2000 moves of learning in at least 10 of 15 runs
"""
import difflib
import json
import math
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
MOVES, RIGHT_RUNS, WRONG_RUNS = (3000, 1, 1) if smoke else (12_000, 15, 5)
SOME = ["no end", "few rows", "slopes pile up"] if smoke else list(s.ERRORS)
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"59-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- jobs for the two processes
def ladder(error):
    """All checks on one program, with their times."""
    torch.set_num_threads(1)
    m, row = s.program(error), {}
    for name, test in s.LADDER.items():
        start = time.process_time()
        try:
            said = test(m)
        except Exception as problem:
            said = f"{type(problem).__name__}: {problem}"
        row[name] = (said, round(time.process_time() - start, 3))
    return error, row


def change(job):
    torch.set_num_threads(1)
    k, text = job
    found = s.climb(s.load(text))
    return k, found, s.climb(s.load(text), s.MORE)[0] if found[0] is None else None


def gap(seed):
    torch.set_num_threads(1)
    return s.corridor_gap(s.program(), seed)


def pole(job):
    """One run on the pole: score and largest Q after every 1000 moves, and the mean loss in between."""
    import gymnasium as gym
    torch.set_num_threads(1)
    error, seed = job
    m, seen, start = s.program(error), [], time.process_time()

    def loss(net, target_net, rows, gamma):
        value = m.dqn_loss(net, target_net, rows, gamma)
        seen.append(value.item())
        return value
    rounds, last = [], [0]

    def test(net):
        rounds.append(float(np.mean(seen[last[0]:])) if len(seen) > last[0] else None)
        last[0] = len(seen)
        return m.test_poles(net)
    _, history = m.train(gym.make("CartPole-v1"), MOVES, seed, loss=loss, test=test, test_every=1000)
    return error, seed, [(score, q, x) for (_, score, q), x in zip(history, rounds)], time.process_time() - start


# ---------------------------------------------------------------- what the page reads
NAMES = {"by hand": "Compare one update with a calculation by hand", "by heart": "Let it learn 16 examples by heart", "diary": "Compare its memory with a diary of the world",
         "weights": "Compare its weights with a second learner", "known world": "Let it learn a corridor with known values"}
SHOWN = [("def targets", "\n\n\n"), ("def dqn_loss", "\n\n\n"), ("    def add(", "\n\n"), ("    def sample(", "\n\n"), ("def exploration", "\n\n\n"), ("def make_like", "\n\n\n"), ("def train(", "        if test is not None")]


def listing(text):
    """The functions of the program that the page shows, without comments and imports."""
    lines = []
    for start, stop in SHOWN:
        a = text.index("\n" + start) + 1
        lines += ["", *(x for x in text[a:text.index(stop, a)].splitlines() if x.strip() and not x.strip().startswith(('"', "import")))]
    return lines[1:]


class Buttons(s.Corridor):
    """The corridor with 20 actions. The even ones go left, the odd ones right."""
    action_space = s.types.SimpleNamespace(n=20)

    def step(self, action):
        return super().step(action % 2)


def page():
    """The checks of the exercises and of the text, and data/cases.json for the game."""
    global results
    results, runs = json.loads((here / "results.json").read_text()), json.loads((here / "data/runs.json").read_text())
    results["checks"] = [c for c in results["checks"] if c["id"] not in ("59-relu", "59-buttons", "59-text")]
    relu = s.load(s.FILE.read_text().replace("nn.Linear(hidden, actions))", "nn.Linear(hidden, actions), nn.ReLU())"))
    said = {name: s.LADDER[name](relu) for name in s.LADDER}
    check("correctness", "relu", [name for name in said if said[name]] == ["by heart", "known world"], str({k: v for k, v in said.items() if v}))
    gaps = {}
    for error in (None, "few rows"):
        for seed in range(3):
            net, _ = s.program(error).train(Buttons(), 8000, seed, gamma=0.9, period=100)
            gaps.setdefault(error or "right", []).append(round(float(np.abs(net(torch.eye(5)).detach().numpy() - np.tile(s.Corridor.EXACT, 10)).max()), 2))
    check("correctness", "buttons", max(gaps["right"]) < min(gaps["few rows"]), str(gaps))
    text(results, runs, gaps)
    (here / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    source = s.FILE.read_text()
    right, cases = listing(source), {}
    for name in [None, *s.ERRORS]:
        code = listing(source.replace(*s.ERRORS[name]) if name else source)
        if name is None:
            at, answer = [-1], "This is the program of chapter 15, without any error."
        elif len(code) < len(right):
            at = [next(i for i, (a, b) in enumerate(zip(code, right)) if a != b)]
            answer = f"Before this line, {right[at[0]].strip()} is missing."
        else:
            at = [i for i, (a, b) in enumerate(zip(code, right)) if a != b]
            assert len(at) == 1, name
            answer = f"The line should read {right[at[0]].strip()}" if name != "large step" else "The step size lr should be 5e-4."
        cases[name or "right"] = {"code": code, "lines": at, "answer": answer, "said": {k: v[0] for k, v in results["ladder"][name or "right"].items()}, "runs": [[round(x[0]) for x in run] for run in runs[name or "right"][:5]]}
    band = np.array(runs["right"], float)[:, :, 0]
    tests = [{"id": k, "label": NAMES[k], "seconds": results["seconds"][k]} for k in s.LADDER]
    (here / "data/cases.json").write_text(json.dumps({"training": results["training seconds"], "right": len(band), "low": band.min(0).round().tolist(), "high": band.max(0).round().tolist(), "tests": tests, "cases": cases}, separators=(",", ":"), ensure_ascii=False) + "\n")
    print(f"      data/cases.json: {len(cases)} programs of {len(right)} lines")


def text(results, runs, gaps):
    """Numbers typed in the chapter against the measured ones."""
    score, h, low = results["score"], np.array(runs["right"], float), results["lowest"]
    ordered = sorted((round(np.mean([test[0] for test in run[-5:]])), e) for e in runs for run in runs[e])[::-1]
    spread = np.std(score["right"], ddof=1)
    small = results["small"]
    want = {"range": [189, 315], "noticed": [38, 65], "always": ["large step", "no end", "one shape too many", "slopes pile up", "state too late", "wrong network"], "at most once": ["clock forgotten", "clock is an end", "copy is no copy", "reward discounted", "wrong row"],
            "others": [4, 3], "same as right": True, "best two": [[411, "few rows"], [403, "whole division"]], "difference": 60, "mean": 243, "gap": 0.04, "ladder": 5.5, "training": 12.2, "small": [85, 29, 30, 26], "later": ["settings", "repeats", "obeys"], "found": [39, 97],
            "limit": 19.8, "right Q": [20.4, 22.3], "no copy Q": 97, "bias": 0.18, "loss": 6, "buttons": [0.15, 1.27], "p": [53, 9.75, 64]}
    real = {"range": [round(low), round(max(score["right"]))], "noticed": [sum(results["noticed"].values()), 5 * len(s.ERRORS)], "always": sorted(e for e, n in results["noticed"].items() if n == 5), "at most once": sorted(e for e, n in results["noticed"].items() if n <= 1),
            "others": [results["noticed"][e] for e in ("few rows", "whole division")], "same as right": score["clock is an end"] == score["clock forgotten"] == score["right"][:5], "best two": [list(x) for x in ordered[:2]], "difference": round(2.8 * spread * math.sqrt(1 / 5 + 1 / 15)),
            "mean": round(np.mean(score["right"])), "gap": round(max(results["gaps"]), 2), "ladder": round(sum(results["seconds"].values()), 1), "training": results["training seconds"], "small": [small["count"], small["crash"], sum(small["found by"].values()), len(small["missed"])],
            "later": sorted({x[3] for x in small["missed"] if x[3]}, key=list(s.MORE).index), "found": [round(100 * results["lengths"][k][1]) for k in ("100", "3000")], "limit": round((1 - 0.99 ** 22) / 0.01, 1), "right Q": [min(results["top q"]["right"]), max(results["top q"]["right"])],
            "no copy Q": round(min(results["top q"]["copy is no copy"])), "bias": round(max(abs(np.array(results["fixed"]) - np.arange(1, 6) / 6)), 2), "loss": round(np.median(np.nanmean(h[:, -2:, 2], 1) / np.nanmean(h[:, 1:3, 2], 1))), "buttons": [max(gaps["right"]), min(gaps["few rows"])],
            "p": [round(100 * 0.9 ** 6), round(100 * (1 - 0.95 ** 2), 2), round(100 * (1 - 0.95 ** 20))]}
    off = {k: (real[k], want[k]) for k in want if real[k] != want[k]}
    check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
    print("      missed changes that a later test finds:", [(x[1][:40], x[3]) for x in small["missed"] if x[3]])


def only_change(old, new):
    lines = [x for x in difflib.ndiff(old.splitlines(), new.splitlines()) if x[0] in "+-"]
    return [x[1:].strip() for x in lines if x[0] == "-"], [x[1:].strip() for x in lines if x[0] == "+"]


if __name__ == "__main__" and "--page" in sys.argv:
    torch.set_num_threads(1)
    page()
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
elif __name__ == "__main__":
    torch.set_num_threads(1)
    source = s.FILE.read_text()
    planted = {e: only_change(source, source.replace(*pair)) for e, pair in s.ERRORS.items()}
    plain = s.ast.unparse(s.ast.parse(source))
    small = [(part, *only_change(plain, text), text) for part, _, _, text in s.small_changes(source)]
    check("correctness", "one line", all(len(a) == 1 and len(b) <= 1 for a, b in planted.values()) and all(len(a) == len(b) == 1 for _, a, b, _ in small),
          f"{len(planted)} planted errors, {len(small)} small changes")

    # ---------------------------------------------------------------- exact values
    q = np.zeros((7, 2))
    for _ in range(200):
        for room in range(1, 6):
            for action, new in ((0, room - 1), (1, room + 1)):
                q[room, action] = {0: 4, 6: 10}.get(new, 0.9 * q[new].max())
    check("correctness", "corridor", np.allclose(q[1:6], s.Corridor.EXACT), f"largest difference {np.abs(q[1:6] - s.Corridor.EXACT).max():.0e}")
    off = s.corridor_gap(s.program("reward discounted"))
    check("correctness", "discounted", abs(off - 1) < 0.05, f"the gap is {off:.3f}, by hand 1")

    # The walk of `stay`: how often room r is left at clock c, and what the wrong record says about it
    now, A, b = np.zeros(7), np.zeros((7, 7)), np.zeros(7)
    now[3] = 1
    for c in range(1, 11):
        later = np.zeros(7)
        for r in range(1, 6):
            for new in (r - 1, r + 1):
                p = now[r] / 2
                A[r, r] += p
                b[r] += p * (new == 6)
                if new not in (0, 6):
                    A[r, new] -= p * (c < 10)
                    later[new] += p
        now = later
    fixed = np.linalg.solve(A[1:6, 1:6], b[1:6])
    rng = np.random.default_rng(59)
    bias = np.abs(fixed - np.arange(1, 6) / 6).max()
    value, room, clock, total, n = np.full((400, 7), 0.0), np.full(400, 3), np.zeros(400, int), np.zeros(7), 0
    value[:, 1:6] = fixed
    for k in range(4000 if smoke else 20_000):                    # a second version of the wrong learner, one line per rule, small step
        new = room + rng.choice([-1, 1], 400)
        clock += 1
        out = (new % 6 == 0) | (clock == 10)
        i = np.arange(400)
        value[i, room] += 0.005 * ((new == 6) + ~out * value[i, new] - value[i, room])
        room, clock = np.where(out, 3, new), np.where(out, 0, clock)
        if k % 10 == 0:
            total, n = total + value.mean(0), n + 1
    wrong_mean = total[1:6] / n
    level = {w: float(np.median(s.stay(10_000, w, 400, rng, alpha=0.02))) for w in (False, True)}
    check("correctness", "clock", np.abs(wrong_mean - fixed).max() < 0.01 and abs(level[True] - bias) < 0.03, f"fixed point {fixed.round(3).tolist()}, simulated {wrong_mean.round(3).tolist()}; largest error {bias:.3f} exact, {level[True]:.3f} with scratch.py, {level[False]:.3f} for the right learner")

    wrong = [(n, bad) for n in range(2, 131) for bad in range(1, n) for got, tests in [s.first_bad(n, lambda k: k < bad)] if got != bad or tests > math.ceil(math.log2(max(n - 1, 1)))]
    check("correctness", "halving", not wrong, f"{sum(range(1, 130))} cases, wrong: {wrong[:3]}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ---------------------------------------------------------------- experiments
    with get_context("spawn").Pool(2) as pool:
        table = dict(pool.imap_unordered(ladder, [None, *SOME]))
        said = {name: row[0] for name, row in table[None].items()}
        fates, later = {}, {}
        for k, found, more in pool.imap_unordered(change, [(k, x[3]) for k, x in enumerate(small)][::12 if smoke else 1]):
            fates[k], later[k] = found, more
        more = s.climb(s.program(), s.MORE)
        check("correctness", "right", not any(said.values()) and more[0] is None, f"what the checks say about the right program: {said}, the three later ones: {more}")
        gaps = pool.map(gap, range(100, 102 if smoke else 130), chunksize=1)
        runs = {}
        for error, seed, history, seconds in pool.imap_unordered(pole, [(e, seed) for seed in range(RIGHT_RUNS) for e in [None, *SOME] if e is None or seed < WRONG_RUNS], chunksize=1):
            runs.setdefault(error or "right", {})[seed] = {"history": history, "seconds": seconds}
            print(f"      {error or 'right':18s} seed {seed}: last {history[-1][0]:.0f} moves, Q {history[-1][1]:.3g}, {seconds:.0f} s", flush=True)

    results["ladder"] = {e or "right": row for e, row in table.items()}
    results["planted"] = planted
    results["seconds"] = {name: round(float(np.median([row[name][1] for row in table.values()])), 2) for name in s.LADDER}
    loud = [k for k, (_, text) in fates.items() if re.match(r"\w+(Error|Exception|Exit|Interrupt):", text)]
    missed = sorted(k for k, (name, _) in fates.items() if name is None)
    found = {name: sum(f[0] == name for k, f in fates.items() if k not in loud) for name in s.LADDER}
    results["small"] = {"count": len(fates), "crash": len(loud), "found by": found, "missed": [(small[k][0], small[k][1][0], small[k][2][0], later[k]) for k in missed]}
    print(json.dumps(results["small"], indent=1))
    results["gaps"] = [round(g, 4) for g in gaps]
    history = {e: np.array([runs[e][k]["history"] for k in sorted(runs[e])], float) for e in runs}      # run, test, (score, Q, loss)
    score = {e: h[:, -5:, 0].mean(1) for e, h in history.items()}
    top_q = {e: h[:, :, 1].max(1) for e, h in history.items()}
    lowest = score["right"].min()
    results["score"] = {e: x.round(1).tolist() for e, x in score.items()}
    results["top q"] = {e: x.round(1).tolist() for e, x in top_q.items()}
    results["training seconds"] = round(float(np.median([r["seconds"] for x in runs.values() for r in x.values()])), 1)
    for e in runs:
        print(f"      {e:18s} score mean {score[e].mean():5.0f}, runs {score[e].round().astype(int).tolist()}, below {lowest:.0f}: {(score[e] < lowest).sum()}; largest Q {top_q[e].max():.3g}")
    noticed = {e: int((score[e] < lowest).sum()) for e in SOME}
    rising = [float(np.nanmean(h[-2:, 2]) > np.nanmean(h[1:3, 2])) for h in history["right"]]
    lengths = {}
    for moves in (100, 1000, 3000):
        a, b = (s.stay(moves, w, 2000, np.random.default_rng(moves + w)) for w in (False, True))
        limit = float(np.quantile(a, 0.95))
        lengths[moves] = [round(limit, 3), round(float((b > limit).mean()), 3)]
    results |= {"noticed": noticed, "lowest": float(lowest), "rising": sum(rising), "lengths": lengths, "fixed": fixed.round(3).tolist()}
    if not smoke:
        means = {e: x.mean() for e, x in score.items()}
        check("prediction", "P1", sum(noticed.values()) < 0.5 * WRONG_RUNS * len(SOME), f"{sum(noticed.values())} of {WRONG_RUNS * len(SOME)} wrong runs score below {lowest:.0f}, the lowest of {RIGHT_RUNS} right ones")
        check("prediction", "P2", max(means[e] for e in SOME) > means["right"], f"right {means['right']:.0f}, best wrong {max((means[e], e) for e in SOME)}")
        check("prediction", "P3", len(missed) <= 20, f"{len(missed)} of {len(fates)} missed, {len(loud)} crash by themselves")
        check("prediction", "P4", max(gaps) < 0.1, f"largest gap {max(gaps):.4f} in {len(gaps)} runs")
        check("prediction", "P5", sum(rising) >= 10, f"higher at the end in {sum(rising):.0f} of {len(rising)} runs")

    keep = {"right": history["right"].round(3).tolist(), **{e: history[e].round(3).tolist() for e in SOME}}
    (here / ("data/runs.smoke.json" if smoke else "data/runs.json")).write_text(json.dumps(keep, separators=(",", ":")).replace("NaN", "null") + "\n")
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1) + "\n")
    if not smoke:
        page()
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
