"""Checks and experiments of chapter 55.   python validate.py [--smoke | --page]     (2 processes, about 10 minutes on a busy machine)

--page repeats everything except the training runs, which it takes from data/kept.json. Without the folder refs/ the checks marked * use the stored files

correctness  must pass; compared with answers that scratch.py did not produce
  readers    * two programs (pdftotext and PyMuPDF) read the same 49 + 49 + 57 + 57 rows out of Tables 3 to 6
  no-ops     every printed percentage of Table 4 follows from Table 3, and medians and means are those printed in Table 1
  humans     the same for Tables 5, 6 and 2, with the distance as denominator. With equation (5) as printed only Video Pinball differs.
             The mean for DQN is 122.05 here and 122.0 in Table 2. The check failed on this at first. The mean of the percentages that are
             printed in Table 6 is 122.05 as well, so the difference is a rounding inside the paper, and the check now asks for this number
  figure     the six average errors printed in Figure 2, to two digits
  bound      200 000 random sets of errors for 2, 3, 4 and 18 actions do not break Theorem 1, and the errors 1, 1, -2 reach the bound
  fewest     `fewest` against trying all subsets of 12 games, 200 times
  coin       `coin` against scipy's binomial test
  layers     the number of weights by hand against PyTorch
  quotes     * every quotation of card.yaml is on the page that the card names
  solutions  the printed solutions pass exercise.py, whose expected answers are worked out by hand
  text       numbers typed in the text against the values here
prediction   written on 2026-12-29 before the training runs. Known then: chapter 15, and that the average of five tests has a spread
             of 39 moves after 12 000 moves (chapter 59). The question is what "the best policy is kept" (p. 9) does to a score. 20 runs of
             24 000 moves on the pole, tested every 1000 moves with the same 50 poles. The best network of each run is kept and tested
             again with 500 other poles. With a guessed spread of 100 moves for differences within a run, 20 runs show a mean difference of
             2.8 * 100 / sqrt(20) = 63 moves
  P1         the best test of a run lies on average at least 70 moves above its last test
  P2         the best networks get fewer moves in the new test than in the test that chose them, in at least 14 of 20 runs
  P3         in the new test they are still better than the last networks (the mean difference is above 2.1 standard errors)
"""
import itertools
import json
import re
import subprocess
import sys
import unicodedata
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml

import exercise
import solutions

here = Path(__file__).parent
PAPER = here / "../../refs/papers/double-dqn-2016.pdf"
smoke, page = "--smoke" in sys.argv, "--page" in sys.argv
MOVES, RUNS = (4000, 2) if smoke else (24_000, 20)
results = {"checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"55-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ---------------------------------------------------------------- two readers for the tables
def lines_poppler(number):
    """Lines of one PDF page as lists of words."""
    return [x.split() for x in subprocess.run(["pdftotext", "-layout", "-f", str(number), "-l", str(number), PAPER, "-"], capture_output=True, text=True).stdout.splitlines()]


def lines_mupdf(number):
    import fitz
    rows = {}
    for x0, _, _, y1, word, *_ in fitz.open(PAPER)[number - 1].get_text("words"):
        rows.setdefault(round(y1 / 3), []).append((x0, word))
    return [[w for _, w in sorted(r)] for _, r in sorted(rows.items())]


def rows(lines):
    """name -> numbers, for each line that is a name followed by at least two numbers."""
    out = {}
    for words in lines:
        words = [w for w in " ".join(words).replace("%", " ").replace("’", "'").replace("−", "-").split()]
        k = next((i for i, w in enumerate(words) if re.fullmatch(r"-?\d+(\.\d+)?", w)), None)
        if k and len(words) - k >= 2 and all(re.fullmatch(r"-?\d+(\.\d+)?", w) for w in words[k:]) and words[0] not in ("Table", "Figure"):
            out[" ".join(words[:k])] = [float(w) for w in words[k:]]
    return out


def read(lines):
    """Tables 3 to 6 in the form of data/scores.json."""
    tables = {}
    for name, first, agents in (("no-op starts", 10, 2), ("human starts", 12, 3)):
        raw, percent = rows(lines(first)), rows(lines(first + 1))
        fill = lambda x: [None] * (agents - len(x)) + x             # eight games have no score for DQN
        tables[name] = {"pages": [first, first + 1], "rows": {g: {"random": v[0], "human": v[1], "scores": fill(v[2:]), "printed": fill(percent[g])} for g, v in raw.items()}}
    return tables


if __name__ == "__main__":
    if PAPER.exists():
        one, two = read(lines_poppler), read(lines_mupdf)
        sizes = [len(t["rows"]) for t in one.values()]
        check("correctness", "readers", one == two and sizes == [49, 57], f"{sizes} games, equal: {one == two}")
        (here / "data/scores.json").write_text(json.dumps(one, ensure_ascii=False, separators=(",", ":")) + "\n")

import scratch as s                                                 # noqa: E402  (it reads data/scores.json)


# ---------------------------------------------------------------- one training run on the pole
def pole(seed):
    """The test after every 1000 moves, and new tests of the best and of the last network with 500 other poles."""
    import copy
    import importlib.util
    import gymnasium as gym
    import torch
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("dqn", here / "../15-dqn/scratch.py")
    dqn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dqn)
    tests, best = [], [None]

    def test(net):
        tests.append(float(dqn.test_poles(net).mean()))
        if tests[-1] == max(tests):
            best[0] = copy.deepcopy(net)
        return tests[-1]
    net, _ = dqn.train(gym.make("CartPole-v1"), MOVES, seed, test=test, test_every=1000)
    again = [float(dqn.test_poles(x, count=500, seed=2).mean()) for x in (best[0], net)]
    print(f"      seed {seed}: best {max(tests):.0f}, last {tests[-1]:.0f}, tested again {again[0]:.0f} and {again[1]:.0f}", flush=True)
    return {"tests": tests, "again": again}


def words(text):
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", text).lower())


if __name__ == "__main__":
    # ---------------------------------------------------------------- the tables
    noop, human = (s.TABLES[k]["rows"] for k in ("no-op starts", "human starts"))
    summary = {}
    for key, rows_, formula in (("no-op", noop, s.normalised), ("human", human, s.by_distance), ("human, as printed", human, s.normalised)):
        games, p = s.table(rows_, formula)
        summary[key] = {"games": games, "p": p, "median": np.median(p, 0).round(1).tolist(), "mean": p.mean(0).round(1).tolist()}
    ok = s.wrong_rows(noop, s.normalised) == [] and summary["no-op"]["median"] == [93.5, 114.7] and summary["no-op"]["mean"] == [241.1, 330.3]
    check("correctness", "no-ops", ok, f"median {summary['no-op']['median']}, mean {summary['no-op']['mean']}, rows that differ {s.wrong_rows(noop, s.normalised)}")
    odd = s.wrong_rows(human, s.normalised)
    ok = {x[0] for x in odd} == {"Video Pinball"} and s.wrong_rows(human, s.by_distance) == [] and summary["human"]["median"] == [47.5, 88.4, 116.7] and summary["human"]["mean"][1:] == [273.1, 475.2] and round(summary["human"]["p"][:, 0].mean(), 2) == 122.05 == round(np.mean([x["printed"][0] for x in human.values() if x["printed"][0] is not None]), 2)
    check("correctness", "humans", ok, f"median {summary['human']['median']}, mean {summary['human']['mean']}; equation (5) as printed: {odd}, medians {summary['human, as printed']['median']}, means {summary['human, as printed']['mean']}")

    errors = [round(float(x), 2) for truth, degree in s.ROWS.values() for x in s.two_errors(truth, degree)]
    check("correctness", "figure", errors == [0.61, -0.02, 0.47, 0.02, 3.35, -0.02], f"{errors}")

    ratios = [float(s.closest_call(m, 20_000 if smoke else 200_000, np.random.default_rng(m))) for m in (2, 3, 4, 18)]
    e = np.array([1.0, 1.0, -2.0])
    check("correctness", "bound", min(ratios) > 1 - 1e-9 and np.isclose(e.max(), np.sqrt((e ** 2).mean() / 2)), f"smallest maximum over the bound {np.round(ratios, 3).tolist()}")

    rng, bad = np.random.default_rng(55), 0
    for _ in range(20 if smoke else 200):
        old, new = rng.normal(0, 1, 12), rng.normal(0.3, 1, 12) ** 3
        gain = new - old
        brute = next(k for k in range(13) if any(sum(gain) - sum(c) <= 1e-12 for c in itertools.combinations(gain, k)))
        bad += s.fewest(old, new) != brute
    check("correctness", "fewest", bad == 0, f"{bad} differences")

    from scipy.stats import binomtest, norm
    split = {}
    for key in ("no-op", "human"):
        old, new = summary[key]["p"][:, 0], summary[key]["p"][:, 1]
        split[key] = [int((new > old).sum()), int((new < old).sum())]
    check("correctness", "coin", all(np.isclose(s.coin(*x), binomtest(x[0], sum(x)).pvalue) for x in split.values()), f"{split}, {[round(s.coin(*x), 9) for x in split.values()]}")

    from torch import nn
    net = nn.Sequential(nn.Conv2d(4, 32, 8, 4), nn.Conv2d(32, 64, 4, 2), nn.Conv2d(64, 64, 3, 1), nn.Flatten(), nn.Linear(7 * 7 * 64, 512), nn.Linear(512, 18))
    counted = sum(p.numel() for p in net.parameters())
    by_hand = (8 * 8 * 4 + 1) * 32 + (4 * 4 * 32 + 1) * 64 + (3 * 3 * 64 + 1) * 64 + (3136 + 1) * 512 + (512 + 1) * 18
    check("correctness", "layers", counted == by_hand, f"{counted} weights")

    card = yaml.safe_load((here / "card.yaml").read_text())
    if PAPER.exists():
        text = {n: words(subprocess.run(["pdftotext", "-f", str(n), "-l", str(n), PAPER, "-"], capture_output=True, text=True).stdout) for n in {c["page"] for c in card["claims"]}}
        lost = [c["quote"] for c in card["claims"] if words(c["quote"]) not in text[c["page"]]]
        check("correctness", "quotes", not lost, f"{len(card['claims'])} quotations, not found: {lost}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ---------------------------------------------------------------- what the page reads
    if not smoke:
        (here / "data/claims.json").write_text(json.dumps(card["claims"], ensure_ascii=False) + "\n")

    # ---------------------------------------------------------------- keeping the best
    if page:
        kept = json.loads((here / "data/kept.json").read_text())
    else:
        with get_context("spawn").Pool(2) as pool:
            kept = pool.map(pole, range(RUNS), chunksize=1)
        (here / ("data/kept.smoke.json" if smoke else "data/kept.json")).write_text(json.dumps(kept).replace(" ", "") + "\n")
    best, last = np.array([max(k["tests"]) for k in kept]), np.array([k["tests"][-1] for k in kept])
    again, last_again = np.array([k["again"] for k in kept]).T
    more = again - last_again
    se = more.std(ddof=1) / np.sqrt(len(more))
    results |= {"kept": {"best": best.mean(), "last": last.mean(), "all": float(np.mean([k["tests"][-5:] for k in kept])), "best again": again.mean(), "last again": last_again.mean(), "fewer": int((again < best).sum()), "difference": [more.mean(), se], "chosen minus again": [(best - again).mean(), (best - again).std(ddof=1) / np.sqrt(len(best))]}}
    print(json.dumps(results["kept"]))
    if not smoke:
        check("prediction", "P1", (best - last).mean() >= 70, f"best {best.mean():.0f}, last {last.mean():.0f}")
        check("prediction", "P2", (again < best).sum() >= 14, f"fewer moves in {(again < best).sum()} of {len(best)} runs, {best.mean():.0f} when chosen and {again.mean():.0f} when tested again")
        check("prediction", "P3", more.mean() > 2.1 * se, f"best {again.mean():.0f}, last {last_again.mean():.0f}, difference {more.mean():.0f} with a standard error of {se:.0f}")

    # ---------------------------------------------------------------- numbers typed in the text
    p, q = summary["no-op"]["p"], summary["human"]["p"]
    G = summary["no-op"]["games"]
    gain, wide = p[:, 1] - p[:, 0], q[:, 1] - q[:, 0]
    dd = noop["Double Dunk"]
    results |= {"fewest": [s.fewest(p[:, 0], p[:, 1]), s.fewest(q[:, 0], q[:, 1])], "split": split, "summary": {k: {"median": v["median"], "mean": v["mean"]} for k, v in summary.items()}, "ratios": ratios,
                "gains": {G[i]: round(float(gain[i]), 1) for i in np.argsort(-gain)}, "max of 50": float(sum(norm.expect(lambda x: x * 50 * norm.cdf(x) ** 49, lb=a, ub=a + 1) for a in range(-3, 8)))}
    want = {"video share": 60, "without": [193.3, 229.5], "pinball": [-2669.60, 2669.60], "double dunk": [17, 397, 3.1], "coins": [0.11, 2e-6], "gorila": True, "max": 2.25, "layers": 1.69, "tuned": 39, "search": [98, ["Double DQN", "TD3"], 20, True], "splits": [[30, 18], [41, 8]], "fewest": [11, 18], "-16": 473, "-18": [2050, 364], "0.52": [0.52, 0.61], "kept": [375, 372, 275, 97, 19]}
    searched = json.loads((here / "data/search.json").read_text())
    one, two = searched["searches"]
    dunk = lambda h: [100 * (x - dd["random"]) / (h - dd["random"]) for x in dd["scores"]]
    s.GRID = s.STATES.astype(float)
    whole = round(float(s.two_errors(np.sin, 6)[0]), 2)
    k = G.index("Video Pinball")
    real = {"video share": round(100 * gain[k] / gain.sum()), "without": np.delete(p, k, 0).mean(0).round(1).tolist(), "pinball": [round(s.normalised(human["Video Pinball"]["scores"][1], human["Video Pinball"]["random"], human["Video Pinball"]["human"]), 2), human["Video Pinball"]["printed"][1]],
            "double dunk": [round(x) for x in dd["printed"]] + [round(dd["human"] - dd["random"], 1)], "coins": [float(f"{s.coin(*x):.2g}") for x in split.values()], "gorila": summary["no-op"]["mean"][1] < 495, "max": round(results["max of 50"], 2), "layers": round(counted / 1e6, 2), "tuned": int((q[:, 2] > q[:, 1]).sum()),
            "search": [one["hits"], [v for k, v in searched["known"].items() if k in one["ids"]], two["hits"], "2507.00275" in two["ids"]], "splits": list(split.values()), "fewest": results["fewest"], "-16": round(dunk(-16)[1]),
            "-18": [round(dunk(-18)[1]), round(p[:, 1].mean() + (dunk(-18)[1] - p[G.index("Double Dunk"), 1]) / 49)], "0.52": [whole, errors[0]], "kept": [round(x) for x in (best.mean(), again.mean(), last_again.mean(), more.mean(), se)]}
    off = {x: (real[x], want[x]) for x in want if real[x] != want[x] and not (smoke and x == "kept")}
    check("correctness", "text", not off, str(off or f"{len(want)} entries agree"))
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1, default=float) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))
