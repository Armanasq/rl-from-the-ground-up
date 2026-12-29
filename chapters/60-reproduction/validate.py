"""Checks and experiments of chapter 60. Writes results.json, and data/studies.json for the page.

    python validate.py --smoke   # every step with 40 studies in place of 1000, under a minute
    python validate.py           # about 15 minutes with two processes
    python validate.py --text    # only compares the numbers in index.qmd with the last results

What counts as agreement was written into plan.json before the first run of any program for this chapter.

Correctness, each against an answer that scratch.py did not produce
    reading      the first dot of figure 4, read from the scan, against sqrt((1/9 + 1/36 + 0 + 1/36 + 1/9) / 5) worked out by hand
    walks        mean length 9 moves and half of the walks end on the right, both from the equations of chapter 04
    hand         the table of the walk D C D E F G for lambda 0.5, worked out by hand
    outcome      lambda 1: the change by a walk is the sum of (outcome - prediction) over its states (theorem 1 of the paper)
    counted      lambda 0: the settled weights are the chances of the chain that has the counted steps of the set (theorem 3 of the paper)
    one walk     sets with a single walk: the mean error is 0.4034 at lambda 1 and one exact number for each alpha at lambda 0, by hand
    slow         the settled weights against 400 000 small steps of the rule of the paper
    solutions    the exercise file accepts the solutions
Text
    text         the numbers typed in index.qmd are the computed ones
Predictions   P1, P2 and P3 of plan.json, written before the first run.
Not a prediction: that 5 walks fit. Trial runs with other seeds came first. They showed that the program as described misses figure 3,
              then 3 to 10 walks and early stopping were tried on figure 3, then 4 to 10 walks on figures 4 and 5. Five walks stood out.
              The other changes in CHANGES were added after that, to see whether something else fits as well. No prediction about
              5 walks was written down in advance, so the agreement is reported as a finding and is not counted as a passed prediction.
"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
STUDIES, SETS, CHUNK = (40 if smoke else 1000), 100, 20
ALL = [round(0.1 * k, 1) for k in range(11)]
published = json.loads((here / "data/published.json").read_text())
plan = json.loads((here / "plan.json").read_text())
three, four, five = (published[f"figure {k}"] for k in (3, 4, 5))
READING = {"3": 0.0003, "4": 0.003, "5": 0.0005}                          # from plan.json
P3, P5 = s.read_off(three["dots"], three["ticks"]), s.read_off(five["dots"], five["ticks"])
P4 = {lam: s.read_off(c["dots"], four["ticks"]) for lam, c in four["curves"].items()}
results = {"studies": STUDIES, "checks": []}


def check(kind, name, ok, detail):
    results["checks"].append({"id": f"60-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)


# ================================================================ the changes, one at a time
def replacing(path, lam):
    """tables() of scratch.py with one line changed: a new visit sets the trace to 1."""
    space = {}
    exec((here / "scratch.py").read_text().replace("trace[on, now[on]] += 1", "trace[on, now[on]] = 1").split('if __name__')[0], space)
    return space["tables"](path, lam)


def short(n, rng, limit=20):
    """Walks of more than 20 moves are thrown away and drawn again."""
    keep = np.zeros((0, limit + 1), int)
    while len(keep) < n:
        path = s.walks(2 * n, rng)
        path = path[((path > 0) & (path < 6)).sum(1) <= limit]
        keep = np.concatenate([keep, path[:, :limit + 1]])
    return keep[:n]


def stopped(table, alpha=0.01, change=0.001, start=0.5):
    """The rule itself, with a small step size, until no weight changes by more than 0.001 in one presentation."""
    table, w = table.sum(1), np.full((len(table), 5), start)
    live = np.arange(len(table))
    while len(live):
        step = alpha * ((table[live][:, :, 1:6] @ w[live][..., None])[..., 0] + table[live][:, :, 6])
        w[live] += step
        live = live[np.abs(step).max(1) > change]
    return w


def moves_once(paths, lam):
    """Second experiment with a change of the weights after every move. paths is (sets, walks, moves)."""
    sets, w = np.arange(len(paths)), np.full((len(paths), 13, 7), 0.5)
    w[..., 0], w[..., 6] = 0, 1
    for walk in paths.transpose(1, 2, 0):
        trace = np.zeros((len(paths), 7))
        for now, new in zip(walk, walk[1:]):
            on = np.flatnonzero((now > 0) & (now < 6))
            if not len(on):
                break
            trace[on] *= lam
            trace[on, now[on]] += 1
            w[on] += (s.ALPHAS * (w[on, :, new[on]] - w[on, :, now[on]]))[..., None] * trace[on][:, None]
    return s.error(w[..., 1:6])


def by_study(e):
    return e.reshape(-1, SETS, *e.shape[1:]).mean(1)


CHANGES = ["as described", "stops early", "stops early, starts at 0", "one root over all sets", "largest error of the five", "no walk above 20 moves", "trace set to 1", "weights change after each move"]


def job(task):
    """All numbers for one lambda and one chunk of studies. Every value is one study: a mean over 100 training sets."""
    lam, chunk = task
    rng, n = np.random.default_rng([60, chunk]), CHUNK * SETS             # the same walks for every lambda, as in the paper
    path = s.walks(n * 10, rng)
    table = s.tables(path, lam).reshape(n, 10, 5, 7)
    out = {"walks": {}, "changes": {}}
    for k in range(3, 11):
        e = s.once(table[:, :k])
        out["walks"][k] = by_study(s.repeated(table[:, :k])), by_study(e)
    w, single = s.settled(table.sum(1)), e
    root = lambda e: np.sqrt((e ** 2).reshape(-1, SETS, *e.shape[1:]).mean(1))
    out["changes"]["as described"] = out["walks"][10]
    out["changes"]["stops early"] = by_study(s.error(stopped(table))), None
    out["changes"]["stops early, starts at 0"] = by_study(s.error(stopped(table, start=0.0))), None
    out["changes"]["one root over all sets"] = root(s.error(w)), root(single)
    top = s.once(table, measure=lambda w: np.abs(w - s.IDEAL).max(-1))
    out["changes"]["largest error of the five"] = by_study(np.abs(w - s.IDEAL).max(-1)), by_study(top)
    for name, t in (("no walk above 20 moves", s.tables(short(n * 10, rng), lam)), ("trace set to 1", replacing(path, lam))):
        t = t.reshape(n, 10, 5, 7)
        out["changes"][name] = by_study(s.repeated(t)), by_study(s.once(t))
    if chunk < (1 if smoke else 10):                                      # slow, so 200 studies are enough for this one
        out["changes"]["weights change after each move"] = None, by_study(moves_once(path.reshape(n, 10, -1), lam))
    return lam, chunk, out


def fits(rep, one):
    """The four numbers of plan.json. rep[lam] and one[lam] hold a value for every study."""
    row = {}
    if rep:
        row["3"] = [s.agrees(P3[0], rep[0.0], READING["3"]), s.agrees(P3[-1] - P3[0], rep[1.0] - rep[0.0], READING["3"])]
    if one:
        row["5"] = [s.agrees(P5[3], one[0.3], READING["5"]), s.agrees(P5[-1] - P5[3], one[1.0] - one[0.3], READING["5"])]
    return {k: {"agrees": bool(v[0][0] and v[1][0]), "level": [round(float(x), 4) for x in v[0][1:]], "gap": [round(float(x), 4) for x in v[1][1:]]} for k, v in row.items()}


def band(x):
    return [[round(float(v), 4) for v in (a.mean(), *np.quantile(a, [.025, .975]))] for a in x]


# ================================================================ the numbers in the chapter
def sentences(r):
    """Every sentence and table row below has to stand in index.qmd as the results give it."""
    s, p, ten, fiv = r["summary"], r["published"], r["summary"]["10 walks"], r["summary"]["5 walks"]
    row = lambda *cells: "| " + " | ".join(cells) + " |"
    dots = [f"{v:.3f}" for v in p["3"]]
    says = [f"at {', '.join(dots[:-1])} and {dots[-1]}", f"We read {r['reading']['first']:.4f}", f"= {r['reading']['by hand']:.4f}"]
    gap = {"3": p["3"][-1] - p["3"][0], "5": p["5"][-1] - p["5"][3]}
    for key, i, name, second in (("3", 0, "λ = 0", "λ = 1 minus λ = 0"), ("5", 3, "λ = 0.3", "λ = 1 minus λ = 0.3")):
        f, mean, yes = ten["fits"][key], [m for m, _, _ in ten[key]], lambda x, a: "yes" if a[0] - READING[key] <= x <= a[1] + READING[key] else "no"
        says += [row(f"figure {key}, {name}", f"{p[key][i]:.3f}", f"{mean[i]:.3f}", *(f"{v:.3f}" for v in f["level"]), yes(p[key][i], f["level"])),
                 row(f"figure {key}, {second}", f"{gap[key]:.3f}", f"{mean[-1] - mean[i]:.3f}", *(f"{v:.3f}" for v in f["gap"]), yes(gap[key], f["gap"]))]
    words = {"as described": "none", "stops early": "stop when no weight changes by more than 0.001, with a step size of 0.01", "stops early, starts at 0": "the same, with first predictions of 0", "one root over all sets": "one root over all 100 sets together",
             "largest error of the five": "the largest of the five errors", "no walk above 20 moves": "no walk with more than 20 moves", "trace set to 1": "a new visit sets the trace to 1", "weights change after each move": "the weights change after each move", "5 walks": "5 walks in a training set"}
    for name, word in words.items():
        three_, five_, f = s[name].get("3"), s[name].get("5"), {k: v["agrees"] for k, v in s[name]["fits"].items()}
        verdict = "no" if len(f) == 1 and not any(f.values()) else {(True, True): "both", (False, False): "neither", (False, True): "figure 5", (True, False): "figure 3"}[f["3"], f["5"]]
        says.append(row(word, f"{three_[0][0]:.3f}" if three_ else "", f"{five_[3][0]:.3f}" if five_ else "", verdict).replace("|  |", "| |"))
    says += [f"Of {sum(r['dots'])} dots in three figures, {sum(fiv['inside'])} lie in the band", f"With ten walks {sum(ten['inside'])} do, all of them in figure 4", f"With four walks it is {sum(s['4 walks']['inside'])} and with six {sum(s['6 walks']['inside'])}",
             f"to a printed error of {p['4']['0'][-1]:.2f}. With five walks the mean is {fiv['4']['0'][12][0]:.2f}, and with ten it is {ten['4']['0'][12][0]:.0f}", f"it is 0.3 in {100 * fiv['best lambda']['0.3']:.0f} % of our studies, with ten walks it is 0.2 in {100 * ten['best lambda']['0.2']:.0f} %",
             f"what speaks for five walks is the {r['dots'][1] + r['dots'][2]} dots".replace("what", "What"), f"by {p['5'][3] - ten['5'][3][0]:.3f} at λ = 0.3", f"{r['dots'][1] - ten['inside'][1]} of its {r['dots'][1]} dots do not fit ten walks", f"in place of {ten['3'][-1][0]:.3f} there would",
             f"standard error of about {fiv['error'][0]:.3f} with 5 walks, and the means for 4 and 5 are {s['4 walks']['3'][0][0] - fiv['3'][0][0]:.3f} apart"]
    assert ten["reach"] == [0, 0] and ten["inside"][0] == ten["inside"][2] == 0 and ten["highest at 1"] == 1                       # "none came as high", "all of them in figure 4"
    assert [s[f"{n} walks"]["fits"]["3"]["agrees"] for n in (3, 4, 5, 6)] == [False, True, True, False]
    assert [s[f"{n} walks"]["fits"]["5"]["agrees"] for n in (4, 6)] == [False, True]
    lengths = next(c["detail"] for c in r["checks"] if c["id"] == "60-walks")
    assert "mean length 8.99" in lengths
    return says


def typed(path):
    r = json.loads(path.read_text())
    says, text = sentences(r), " ".join((here / "index.qmd").read_text().split())
    missing = [x for x in says if x not in text]
    check("text", "text", not missing, f"{len(says)} sentences and table rows with numbers stand in the chapter as computed" if not missing else "not in the chapter: " + " // ".join(missing))
    r["checks"] = [c for c in r["checks"] if c["kind"] != "text"] + results["checks"][-1:]
    path.write_text(json.dumps(r, indent=1) + "\n")


def correctness():
    by_hand = np.sqrt((1 / 9 + 1 / 36 + 0 + 1 / 36 + 1 / 9) / 5)
    first = float(s.read_off(four["first dot"], four["ticks"]))
    check("correctness", "reading", abs(first - by_hand) <= READING["4"], f"first dot of figure 4: read {first:.4f}, by hand {by_hand:.4f}, allowed {READING['4']}")
    results["reading"] = {"first": round(first, 4), "by hand": round(float(by_hand), 4)}

    rng, n = np.random.default_rng(600), 20_000 if smoke else 200_000
    path = s.walks(n, rng)
    length, right = ((path > 0) & (path < 6)).sum(1), (path[:, -1] == 6).mean()
    # From the middle of six steps the mean length is 3 x 3 = 9 and its variance is 48, so one standard error is sqrt(48 / n)
    error = np.sqrt(48 / n)
    check("correctness", "walks", abs(length.mean() - 9) < 3.5 * error and abs(right - .5) < 3.5 * .5 / np.sqrt(n), f"{n} walks: mean length {length.mean():.3f}, exact 9, one standard error {error:.3f}; {right:.4f} end on the right")

    want = np.array([[0, 0, 0, 0, 0, 0, 0], [0, 0, -1, .5, .25, .125, .125], [0, 0, .5, -1.75, .625, .3125, .3125], [0, 0, 0, 0, -1, .5, .5], [0, 0, 0, 0, 0, -1, 1]])
    got = s.tables(np.array([[3, 2, 3, 4, 5, 6]]), 0.5)[0]
    check("correctness", "hand", np.allclose(got[[0, 1, 2, 3, 4]], want), "the walk D C D E F G with lambda 0.5, 35 numbers")

    path, w = s.walks(200, rng), rng.random(5)
    p, z = np.concatenate([[0], w, [1]]), (path[:, -1] == 6) * 1.0
    sums = np.array([[(row == i).sum() * (outcome - w[i - 1]) for i in range(1, 6)] for row, outcome in zip(path, z)])
    gap = np.abs(s.tables(path, 1) @ p - sums).max()
    check("correctness", "outcome", gap < 1e-12, f"200 walks and random weights: largest difference {gap:.1e}")

    sets = s.walks(300 * 10, rng).reshape(300, 10, -1)
    ours, worst, used = s.settled(s.tables(sets.reshape(3000, -1), 0).reshape(300, 10, 5, 7).sum(1)), 0, 0
    for one, w in zip(sets, ours):
        counts = np.zeros((7, 7))
        for walk in one:
            for a, b in zip(walk, walk[1:]):
                counts[a, b] += 0 < a < 6
        seen = [i for i in range(1, 6) if counts[i].sum()]
        chance = counts[seen] / counts[seen].sum(1, keepdims=True)
        exact = np.linalg.inv(np.eye(len(seen)) - chance[:, seen]) @ chance[:, 6]
        worst, used = max(worst, np.abs(exact - w[np.array(seen) - 1]).max()), used + 1
    check("correctness", "counted", worst < 1e-9, f"{used} training sets: largest difference {worst:.1e}")

    # One walk. The far end that it reached: D with chance 1/2, C (or E) 3/10, B (or F) 1/5. Visited states predict the outcome, the others 1/2
    exact = .5 * np.sqrt((1 + 4 + 9 + 1 + 4) / 36 / 5) + .3 * np.sqrt((1 + 4 + 9 + 16 + 4) / 36 / 5) + .2 * np.sqrt((1 + 4 + 9 + 16 + 25) / 36 / 5)
    path = s.walks(n, rng)
    e = s.repeated(s.tables(path, 1)[:, None])
    # lambda 0, one presentation: all predictions are 1/2, so only the state before the end moves, by alpha / 2
    single = s.once(s.tables(path[:50], 0)[:, None])
    hand = np.sqrt((1 / 9 + 1 / 36 + 0 + 1 / 36 + (1 / 3 - s.ALPHAS / 2) ** 2) / 5)
    check("correctness", "one walk", abs(e.mean() - exact) < 3.5 * e.std() / np.sqrt(n) and np.allclose(single, hand), f"lambda 1, settled: {e.mean():.4f}, by hand {exact:.4f}, one standard error {e.std() / np.sqrt(n):.4f}; lambda 0, one presentation: largest difference {np.abs(single - hand).max():.1e}")

    worst = 0
    for lam in (0, .5, 1):
        table = s.tables(s.walks(50 * 10, rng), lam).reshape(50, 10, 5, 7)
        slow = stopped(table, 0.002, 1e-10)
        worst = max(worst, np.abs(slow - s.settled(table.sum(1))).max())
    check("correctness", "slow", worst < 1e-4, f"150 training sets, step size 0.002, until no change is above 1e-10: largest difference {worst:.1e}")
    problems = exercise.grade(solutions)
    check("correctness", "solutions", not problems, "the exercise file accepts the solutions" if not problems else "; ".join(problems))


def main():
    correctness()
    if any(not c["pass"] for c in results["checks"]):
        raise SystemExit("a correctness check failed, no experiment is run")
    results["published"] = {"3": np.round(P3, 4).tolist(), "5": np.round(P5, 4).tolist(), "4": {k: np.round(v, 4).tolist() for k, v in P4.items()}}
    chunks = range(STUDIES // CHUNK)
    parts = {}
    with get_context("spawn").Pool(2) as pool:
        for lam, chunk, out in pool.imap_unordered(job, [(lam, c) for c in chunks for lam in ALL]):
            parts[lam, chunk] = out

    def collect(group, name, which):
        """lambda -> one value per study (figure 3), or one row over alpha per study (figure 4)."""
        got = {lam: [parts[lam, c][group][name][which] for c in chunks if name in parts[lam, c][group]] for lam in ALL}
        return None if got[0.0][0] is None else {lam: np.concatenate(v) for lam, v in got.items()}

    at_best = lambda curves: {lam: x.min(1) for lam, x in curves.items()} if curves else None       # best alpha of each study, as in figure 5
    page, summary = {}, {}
    for group, names in (("walks", range(3, 11)), ("changes", CHANGES)):
        for name in names:
            rep, curves = collect(group, name, 0), collect(group, name, 1)
            one, label = at_best(curves), f"{name} walks" if group == "walks" else name
            row = {"fits": fits(rep, one)}
            if rep:
                row["3"] = band([rep[lam] for lam in three["lambda"]])
                row["lowest at 0"] = round(float((rep[0.0] == np.min(list(rep.values()), 0)).mean()), 3)
                row["highest at 1"] = round(float((rep[1.0] == np.max(list(rep.values()), 0)).mean()), 3)
                row["error"] = [round(float(rep[lam].std()), 4) for lam in (0.0, 1.0)]
            if one:
                row["5"] = band([one[lam] for lam in ALL])
            if group == "walks":
                row["4"] = {lam: [[round(float(v), 4) for v in (x.mean(), *np.quantile(x, [.025, .975]))] for x in curves[float(lam)].T] for lam in P4}
                low3, high3 = np.quantile([rep[lam] for lam in three["lambda"]], [.025, .975], axis=1)
                low5, high5 = np.quantile([one[lam] for lam in ALL], [.025, .975], axis=1)
                inside = [int(((P3 >= low3 - READING["3"]) & (P3 <= high3 + READING["3"])).sum()), 0, int(((P5 >= low5 - READING["5"]) & (P5 <= high5 + READING["5"])).sum())]
                for lam, c in four["curves"].items():
                    at = [round(a / 0.05) for a in c["alpha"]]
                    low, high = np.quantile(curves[float(lam)][:, at], [.025, .975], axis=0)
                    inside[1] += int(((P4[lam] >= low - READING["4"]) & (P4[lam] <= high + READING["4"])).sum())
                row["inside"] = inside
                lams = np.array([one[lam] for lam in ALL])
                row["best lambda"] = {str(ALL[k]): round(float((lams.argmin(0) == k).mean()), 3) for k in range(11)}
                row["reach"] = [int((rep[0.0] >= P3[0]).sum()), int((rep[1.0] >= P3[-1]).sum())]
            summary[label] = row
            print(label, {k: row[k] for k in ("fits", "inside", "error", "reach") if k in row}, flush=True)
    results["summary"] = summary
    results["dots"] = [len(P3), sum(map(len, P4.values())), len(P5)]
    ten, fiv = summary["10 walks"], summary["5 walks"]
    check("prediction", "P1", ten["fits"]["5"]["agrees"], f"{plan['predictions']['P1']}. Published {P5[3]:.4f} and {P5[-1] - P5[3]:.4f}, ours {ten['fits']['5']['level']} and {ten['fits']['5']['gap']}")
    check("prediction", "P2", not ten["fits"]["3"]["agrees"], f"{plan['predictions']['P2']} Published {P3[0]:.4f} and {P3[-1] - P3[0]:.4f}, ours {ten['fits']['3']['level']} and {ten['fits']['3']['gap']}")
    means = [m for m, _, _ in ten["3"]]
    check("prediction", "P3", means == sorted(means) and (np.diff(P3) > 0).all(), f"{plan['predictions']['P3']}. Published {np.round(P3, 4).tolist()}, ours {means}")
    results["found afterwards"] = {"fits": fiv["fits"], "inside": fiv["inside"], "dots": results["dots"]}          # exploratory, see the docstring
    if not smoke:
        page = {"lambda3": three["lambda"], "lambda5": ALL, "published": results["published"], "reading": READING,
                "rows": {k: {"3": v.get("3"), "5": v.get("5"), "fits": v["fits"]} for k, v in summary.items()}}
        (here / "data/studies.json").write_text(json.dumps(page, separators=(",", ":")) + "\n")
    out = here / ("results.smoke.json" if smoke else "results.json")
    out.write_text(json.dumps(results, indent=1) + "\n")
    if not smoke:
        typed(out)
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


if __name__ == "__main__":
    if "--text" in sys.argv:
        typed(here / "results.json")
        raise SystemExit(not results["checks"][-1]["pass"])
    main()
