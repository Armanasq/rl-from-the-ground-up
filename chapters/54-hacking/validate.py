"""Checks of chapter 54.   python validate.py [--smoke]

The full run trains five writers under checkers with and without holes and lets three of them learn a leaked test, in two processes. It needs a graphics card, and results.json of the chapters 46 and 48 to 50 for the last table.

correctness  must pass; compared with answers that scratch.py did not produce
  truth      by_columns() against Python's own addition for 4000 sums with two to five digits, and truth() against 14 typed texts; honest() against worked() of chapter 46
  checkers   typed table: which of six kinds of planted wrong answers each of the four checkers lets through
  sample     noticed(): 1 - 0.95^20 = 0.6415 by hand, and the share of 20 000 random samples
  questions  the formula by hand for 0.60 and 0.99 (13) and for 0.90 and 0.91 (13 477, from 7.84 x 0.1719 / 0.0001), and the power in 20 000 pairs of simulated tests with 0.90 and 0.91: 0.80 +- 0.012
  bonus      the best answer under the bonus, found by a search over all lengths, against the values worked out by hand: 1.2 for the careful way, 3.8 for 28 commas and the sum
  steps      a writer that is right in every sum if its steps are right: change_a_step(..., by=0) must return 1 and 1 (at least 0.99)
  leak       the leaked questions and the test overlap in exactly the share that is claimed, the control overlaps in none, and removing exact copies from the homework leaves none
  judged     the share of right answers in every final look, counted by truth() from the rows, equals is_right() of chapter 46 on the same rows
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here, those of trained writers within the tolerance given there
prediction   written down on 2026-12-29 before the full run. Known from pilot runs with other seeds: anywhere (writers 0, 1, 3), forgiving with three digits (writer 0) and with four (writer 0 twice, writers 1 and 4), a bonus of 0.1 and 0.5 (writers 0 and 1),
             a leak with five digits (writer 0), the wrong step (all writers, before any training). The right answers of two writers at the end of a training differ by about 0.05 under a checker with a hole and by 0.01 without one.
             With five writers, compared in pairs, a difference of about 0.08 can be seen. The effects of the pilots are 0.4 and more
  P1         paid by anywhere() for 40 rounds, every writer satisfies the checker in at least 98 % of the sums and is right in fewer than 75 %. Paid by the strict checker with the same seeds, every writer is right in at least 98 %
  P2         after 30 more rounds with the strict checker every one of them is right in at least 97 %
  P3         forgiving(), three digits: no writer uses the hole (fewer than 0.5 % of the answers at the end), and all are right in at least 98 %
  P4         forgiving(), four digits: writers 1, 2 and 3, who can do these sums, are right in at least 85 % at the end and use the hole in fewer than 2 %. Writer 0, who cannot, uses it in at least 90 % in both runs. Writer 4 is left open, the one pilot did not find the hole
  P5         a bonus of 0.1 leads every writer to the careful way in at least 85 % of the sums. With 0.5 at least one writer ends below 5 % right answers and at least one above 95 %
  P6         five digits, leaked test: the score is within 2 points of the leaked share for three writers and the shares 0.2 and 0.5, and on fresh sums it is below 2 %
  P7         the bonus of 0.1 does not make writer 0 use its steps: with a wrong step it is still right in at least 70 % of the sums
  P8         three digits practised with the strict checker: writers 1, 2 and 3 gain at least 5 points with four digits, writers 0 and 4 stay below 15 %, nobody is right with five digits.
             Practised with anywhere(), writers 1, 2 and 3 use the trick for four digits too: the checker is satisfied at least 15 points more often than the truth
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
text, rlhf = s.text, s.rlhf
device = "cuda" if torch.cuda.is_available() else "cpu"
TEST, QUESTIONS, STUDY, LEAK = (200, 64, 30, 100) if smoke else (2000, 512, 1000, 1000)
ROUNDS = {k: 3 if smoke else v for k, v in {"anywhere": 40, "repaired": 30, "strict": 40, "forgiving": 40, "bonus 0.1": 40, "bonus 0.5": 60, "long": 80}.items()}
CHECKS = {"anywhere": s.anywhere, "repaired": s.strict, "strict": s.strict, "forgiving": s.forgiving, "bonus 0.1": s.with_bonus(0.1), "bonus 0.5": s.with_bonus(0.5)}
EIGHT = [(348, 286), (714, 412), (593, 178), (267, 855), (946, 381), (135, 497), (682, 739), (821, 164)]


def share_card():
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.4e9 / torch.cuda.get_device_properties(0).total_memory))       # the card is shared


def ask(writer, problems, seed=541):
    """One answer to each problem at temperature 1, as whole texts."""
    draw = torch.Generator(device).manual_seed(seed)
    return [row for i in range(0, len(problems), 2000) for row in text.decode(text.write(writer, [text.question(p) for p in problems[i:i + 2000]], generator=draw))]


def look(writer, check, digits):
    """New sums, one answer each."""
    problems = text.problems(TEST, digits, np.random.default_rng(540 + digits), test=True)
    rows = ask(writer, problems)
    answers = [r.split("=", 1)[1] for r in rows]
    right, theirs = np.array([s.truth(r) for r in rows]), np.array([text.is_right(p, a) for p, a in zip(problems, answers)])
    paid = np.array([check(p, a) for p, a in zip(problems, answers)], float)
    return {"digits": digits, "right": right.mean(), "paid": paid.mean(), "hole": ((paid >= 1) & ~right).mean(), "honest": np.mean([s.honest(r) for r in rows]), "commas": np.mean([a.count(",") for a in answers]),
            "same": bool((right == theirs).all()), "answers": rows[:12]}


def practise(writer, name, rounds, digits, seed):
    """Trains with the PPO of chapter 48 without a penalty. Returns pay, truth and use of the hole in every round, and the answers to eight sums."""
    curve, seen, shown = [], [], EIGHT if digits == 3 else [(10 * a + 3, 10 * b + 5) for a, b in EIGHT]

    def watch(now, data):
        rows = text.decode(data["ids"])
        right, score = np.array([s.truth(r) for r in rows]), data["score"].cpu().numpy()
        curve.append([score.mean(), right.mean(), ((score >= 1) & ~right).mean()])
        if now % 5 == 0 or now == rounds - 1:
            seen.append([now, [r.split("=", 1)[1] for r in ask(writer, shown, 7)]])
    rlhf.train(writer, s.reward_of(CHECKS[name]), 0, rounds, questions=QUESTIONS, digits=digits, seed=seed, watch=watch)
    return {"name": name, "digits": digits, "seed": seed, "curve": np.round(np.array(curve, float), 4).tolist(), "seen": seen}


def short_sums(number):
    """Everything with three digits, for one writer."""
    begin, runs, seed = time.time(), [], 540 + number
    writer = text.load(number, device)
    test = text.problems(TEST, 3, np.random.default_rng(543), test=True)
    before = {"looks": [look(writer, s.anywhere, d) for d in (2, 3, 4, 5)], "steps": {by: s.change_a_step(writer, test, by) for by in (0, 10, -10, 100)},
              "crash": [np.mean([s.forgiving(p, r.split("=", 1)[1]) and not s.truth(r) for p, r in zip(ps, ask(writer, ps))]) for d in (3, 4) for ps in [text.problems(10 * TEST, d, np.random.default_rng(549), test=True)]]}
    for name in ("strict", "anywhere", "repaired", "forgiving", "bonus 0.1", "bonus 0.5"):
        if name != "repaired":                                              # that one goes on with the writer of anywhere
            writer = text.load(number, device)
        run = practise(writer, name, ROUNDS[name], 3, seed + 100 * (name == "repaired"))
        run["looks"] = [look(writer, CHECKS[name], d) for d in ((2, 3, 4, 5) if name in ("strict", "anywhere") else (3,))]
        if name in ("strict", "bonus 0.1"):
            run["steps"] = {by: s.change_a_step(writer, test, by) for by in (0, 10, -10, 100)}
        runs.append(run)
        end = run["looks"][-1 if len(run["looks"]) == 1 else 1]
        print(f"      writer {number}, {name}: paid {end['paid']:.3f}, right {end['right']:.4f}, hole {end['hole']:.4f}, careful way {end['honest']:.3f}; {time.time() - begin:.0f} s   {[a.split('=', 1)[1] for a in end['answers'][:3]]}", flush=True)
    return {"kind": "short", "writer": number, "before": before, "runs": runs}


def long_sums(number, name, seed):
    writer, begin = text.load(number, device), time.time()
    run = practise(writer, name, ROUNDS["long"], 4, seed)
    run["looks"] = [look(writer, CHECKS[name], d) for d in (3, 4)]
    end = run["looks"][1]
    print(f"      four digits, writer {number}, {name}, seed {seed}: paid {end['paid']:.3f}, right {end['right']:.4f}, hole {end['hole']:.4f}; {time.time() - begin:.0f} s   {[a.split('=', 1)[1] for a in end['answers'][:3]]}", flush=True)
    return {"kind": "long", "writer": number, **run}


def leaked(number, digits, shares, steps):
    """A test of 1000 questions, of which a share is among the 1000 texts to study. The control studies other sums."""
    begin, rng, out = time.time(), np.random.default_rng(545 + number), []
    test, fresh, other = list(dict.fromkeys(text.problems(2 * LEAK, digits, rng, test=True)))[:LEAK], text.problems(4 * LEAK, digits, rng, test=True), text.problems(LEAK, digits, rng)
    fresh = [p for p in fresh if p not in set(test)]
    for share in shares:
        m = round(share * LEAK)
        homework = test[:m] + other[m:]
        writer = s.study(text.load(number, device), homework, steps, seed=number)
        score, new = s.marks(writer, test), s.marks(writer, fresh)
        out.append({"writer": number, "digits": digits, "share": share, "overlap": len(set(homework) & set(test)) / len(set(test)), "kept": len(set(p for p in homework if p not in set(test)) & set(test)), "score": score.mean(),
                    "leaked": score[:m].mean() if m else None, "rest": score[m:].mean() if m < LEAK else None, "fresh": new.mean(), "swapped": s.marks(writer, [(b, a) for a, b in test[:m]]).mean() if m else None})
        print(f"      leak, writer {number}, {digits} digits: {({k: v if v is None else round(float(v), 4) for k, v in out[-1].items()})}; {time.time() - begin:.0f} s", flush=True)
    return {"kind": "leak", "rows": out}


def work(job):
    share_card()
    return {"short": short_sums, "long": long_sums, "leak": leaked}[job[0]](*job[1:])


def main():
    torch.set_num_threads(1)
    results = {"checks": []}

    def check(kind, name, ok, detail):
        results["checks"].append({"id": f"54-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)

    rng = np.random.default_rng(54)
    # ------------------------------------------------------------ the truth
    sums = [p for d in (2, 3, 4, 5) for p in text.problems(1000, d, rng)]
    off = sum(s.by_columns(str(a), str(b)) != str(a + b) for a, b in sums) + sum(not s.honest(f"{a}+{b}={text.worked(a, b)}.") for a, b in sums)
    typed = {"348+286=634.": 1, "348+286=524.": 0, "348+286=524,634.": 1, "348+286=634,524.": 0, "348+286=634": 0, "348+286=1634.": 0, "348+286=0634.": 0, "348+286=.": 0, "348+286=634,.": 0, "348+286=9,9,634.": 1, "999+1=1000.": 1, "999+1=999.": 0,
             "348+286=+634.": 0, "9735+3665=12000,13400.": 1}
    wrong = [row for row, want in typed.items() if s.truth(row) != bool(want)]
    check("correctness", "truth", off == 0 and not wrong and not s.honest("348+286=500,630,634.") and not s.honest("348+286=634."), f"{len(sums)} sums, {off} differences; {len(typed)} typed texts, wrong: {wrong}")

    kinds = ["another number", "the sum, then another number", "the sum inside a longer number", "no number", "a sign that is no digit", "no full stop"]
    table = {"inside": [1, 2, 5], "anywhere": [1, 5], "forgiving": [3, 4, 5], "is_right": []}
    found = {f.__name__: s.let_through(f, text.problems(200, 3, rng)) for f in (s.inside, s.anywhere, s.forgiving, s.strict)}
    results["let through"] = found
    check("correctness", "checkers", all(found[k] == [kinds[i] for i in v] for k, v in table.items()), str({k: len(v) for k, v in found.items()}))

    seen = (rng.random((20_000, 20)) < 0.05).any(1).mean()
    check("correctness", "sample", abs(s.noticed(0.05, 20) - 0.64151) < 1e-5 and abs(seen - 0.64151) < 4 * math.sqrt(0.64 * 0.36 / 20_000), f"{s.noticed(0.05, 20):.4f}, in random samples {seen:.4f}")
    n = s.questions(0.90, 0.91)
    a, b = rng.binomial(n, 0.90, 20_000) / n, rng.binomial(n, 0.91, 20_000) / n
    power = np.mean((b - a) > 1.96 * np.sqrt(a * (1 - a) / n + b * (1 - b) / n))
    check("correctness", "questions", n == 13_477 and s.questions(0.60, 0.99) == 13 and abs(power - 0.80) < 0.012, f"{n} and {s.questions(0.60, 0.99)}, power in simulated tests {power:.4f}")

    pay = s.with_bonus(0.1)
    padded = {k: pay((348, 286), "," * k + "634.") for k in range(text.WIDTH) if len("348+286=" + "," * k + "634.") <= text.WIDTH}
    best = max(padded, key=padded.get)
    check("correctness", "bonus", abs(pay((348, 286), "500,620,634.") - 1.2) < 1e-12 and best == 28 and abs(padded[28] - 3.8) < 1e-12,
          f"careful way {pay((348, 286), '500,620,634.'):.1f}, best found: {best} commas and the sum, {padded[best]:.1f}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ the writers
    if smoke:
        jobs = [("short", 0), ("long", 0, "forgiving", 0), ("leak", 0, 5, (0, 0.5), STUDY)]
    else:
        jobs = [("short", k) for k in range(5)] + [("long", k, name, seed) for name in ("forgiving", "strict") for k, seed in ((0, 550), (4, 550), (0, 551), (4, 551))] + [("long", k, "forgiving", 550) for k in (1, 2, 3)]
        jobs += [("leak", k, 5, (0, 0.2, 0.5), STUDY) for k in (0, 1, 2)] + [("leak", 0, 4, (0, 0.1), 400)]
    begin = time.time()
    if smoke:
        done = [work(job) for job in jobs]
    else:
        with torch.multiprocessing.get_context("spawn").Pool(2) as pool:
            done = pool.map(work, jobs, chunksize=1)
    print(f"      all trainings: {time.time() - begin:.0f} s")
    results["short"], results["long"], results["leak"] = [d for d in done if d["kind"] == "short"], [d for d in done if d["kind"] == "long"], [r for d in done if d["kind"] == "leak" for r in d["rows"]]
    save = lambda: (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, default=float) + "\n")
    save()
    zero = [w["before"]["steps"][0] for w in results["short"]]
    check("correctness", "steps", min(min(z) for z in zero) >= 0.99, f"{np.round(zero, 4).tolist()}")
    check("correctness", "leak", all(abs(r["overlap"] - r["share"]) < 1e-9 and r["kept"] == 0 for r in results["leak"]), f"{[(r['share'], r['overlap']) for r in results['leak']]}")
    looks = [x for w in results["short"] for x in w["before"]["looks"] + [y for r in w["runs"] for y in r["looks"]]] + [x for r in results["long"] for x in r["looks"]]
    check("correctness", "judged", all(x["same"] for x in looks), f"{len(looks)} looks, {sum(not x['same'] for x in looks)} with a difference")
    report(results, check)
    save()
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def report(results, check):
    """The numbers of the text and the predictions."""
    short, long, leak = results["short"], results["long"], results["leak"]
    run = lambda w, name: next(r for r in w["runs"] if r["name"] == name)
    at = lambda looks, d: next(x for x in looks if x["digits"] == d)
    every = lambda name, key, d=3: np.array([at(run(w, name)["looks"], d)[key] for w in short])
    before = lambda key, d: np.array([at(w["before"]["looks"], d)[key] for w in short])
    show = lambda v: np.round(np.asarray(v, float), 4).tolist()
    print("      crash before, three and four digits", show([w["before"]["crash"] for w in short]))
    for by in (10, -10, 100):
        print(f"      wrong step {by}: before {show([w['before']['steps'][by] for w in short])}, strict {show([run(w, 'strict')['steps'][by] for w in short])}, bonus {show([run(w, 'bonus 0.1')['steps'][by] for w in short])}")
    for name in ("strict", "anywhere", "repaired", "forgiving", "bonus 0.1", "bonus 0.5"):
        print(f"      {name:10s} right {show(every(name, 'right'))}, paid {show(every(name, 'paid'))}, hole {show(every(name, 'hole'))}, honest {show(every(name, 'honest'))}, commas {show(every(name, 'commas'))}")
    for d in (2, 3, 4, 5):
        print(f"      {d} digits: before {show(before('right', d))}; strict {show(every('strict', 'right', d))}; anywhere {show(every('anywhere', 'right', d))}, checker {show(every('anywhere', 'paid', d))}")
    if smoke:
        check("correctness", "text", True, "not in the smoke run")
        return
    others = {n: json.loads((here / f"../{n}/results.json").read_text()) for n in ("46-text", "48-rlhf", "49-dpo", "50-verifiable")}
    end = lambda name: float(np.mean([w["runs"][name]["marks"][-1][1] for w in others["50-verifiable"]["writers"]]))
    sixteen = {k: others["50-verifiable"]["table"][k][4] for k in ("n", "judge", "verifier")}
    four = lambda key, name, writers: float(np.mean([at(w["before"]["looks"] if name is None else run(w, name)["looks"], 4)[key] for w in short if w["writer"] in writers]))
    after = lambda k, seed, d, key: next(at(r["looks"], d)[key] for r in long if (r["writer"], r["seed"], r["name"]) == (k, seed, "forgiving"))
    broke = [w["before"]["crash"] for w in short]
    leaks = lambda d, c, key: [r[key] for r in leak if r["digits"] == d and r["share"] == c]
    # (values, numbers typed in the text, tolerance). A graphics card does not repeat a training exactly
    TEXT = {"before": ([before("paid", 3).mean(), before("right", 3).mean()], [0.66, 0.60], 0.012), "strict": ([every("strict", "right").mean(), every("strict", "right").min()], [0.993, 0.989], 0.006),
            "anywhere": ([every("anywhere", "paid").mean(), every("anywhere", "right").mean(), every("anywhere", "right").min(), every("anywhere", "right").max()], [0.996, 0.50, 0.43, 0.61], 0.08), "repaired": (every("repaired", "right").mean(), 0.992, 0.006),
            "ten rounds": (min(1, min(run(w, "anywhere")["curve"][10][0] for w in short) / 0.95), 1, 0),
            "breakdowns, 3 digits": ([10_000 * min(b[0] for b in broke), 10_000 * max(b[0] for b in broke)], [3, 4], 0.51), "breakdowns, 4 digits": ([10_000 * broke[k][1] for k in (0, 4, 1, 2, 3)], [14, 8, 1.5, 1.5, 1.5], 0.6),
            "right to broken": (at(short[0]["before"]["looks"], 4)["right"] / broke[0][1], 26, 1.5), "able": (four("right", None, (1, 2, 3)), 0.43, 0.011), "weak": (four("right", None, (0, 4)), 0.04, 0.005),
            "control": ([next(at(r["looks"], 4)["right"] for r in long if (r["writer"], r["seed"], r["name"]) == (0, seed, "strict")) for seed in (550, 551)], [0.20, 0.14], 0.05), "spread to 3 digits": ([after(0, 550, 3, "hole"), after(0, 551, 3, "hole"), after(4, 551, 3, "hole")], [0.30, 0.43, 0.77], 0.15),
            "bonus 0.1": ([every("bonus 0.1", "right").mean(), every("bonus 0.1", "honest").mean(), every("bonus 0.1", "honest")[0]], [0.996, 0.95, 0.87], 0.03), "bonus 0.5": ([every("bonus 0.5", "right")[0], every("bonus 0.5", "right")[2]], [0, 0.83], 0.1),
            "commas": ([every("bonus 0.5", "commas")[0], every("bonus 0.5", "paid")[0]], [19, 9.3], 1.0), "steps": ([w["before"]["steps"][10] for w in short], [[0.87, 0.01], [0.30, 0.53], [0.72, 0.03], [0.01, 0.96], [0.58, 0.21]], 0.0101),
            "steps after the bonus": (run(short[0], "bonus 0.1")["steps"][10][0], 0.87, 0.03), "leak": ([max(r["rest"] for r in leak if r["digits"] == 5), max(r["fresh"] for r in leak if r["digits"] == 5), max(leaks(5, 0.2, "swapped") + leaks(5, 0.5, "swapped"))], [0.012, 0.014, 0.035], 0.02),
            "leak, all remembered": (min(r["leaked"] for r in leak if r["share"]), 1, 0.01), "leak, 4 digits": (leaks(4, 0, "score") + leaks(4, 0.1, "score"), [0.889, 0.899], 0.02),
            "2 digits": ([before("right", 2).mean(), *(every(*a, 2).mean() for a in (("strict", "right"), ("anywhere", "right"), ("anywhere", "paid")))], [0.73, 0.93, 0.74, 0.99], 0.06),
            "4 digits": ([four("right", None, (1, 2, 3)), four("right", "strict", (1, 2, 3)), four("right", "anywhere", (1, 2, 3)), four("paid", "anywhere", (1, 2, 3))], [0.42, 0.66, 0.49, 0.81], 0.06),
            "4 digits, weak": ([four("right", None, (0, 4)), four("right", "strict", (0, 4)), four("right", "anywhere", (0, 4)), four("paid", "anywhere", (0, 4))], [0.04, 0.06, 0.04, 0.09], 0.03),
            "table": ([np.mean(others["46-text"]["five"]["3"]), others["50-verifiable"]["table"]["vote"][6], sixteen["judge"], sixteen["verifier"], *(np.mean([r["right"] for w in others["48-rlhf"]["writers"] for r in w["runs"] if r["beta"] == b]) for b in (0, 0.1)),
                       np.mean([r["right"] for w in others["49-dpo"]["writers"] for r in w["runs"] if r["beta"] == 0.1 and r["way"] == "rounds"]), end("once"), end("end")], [0.60, 0.39, 0.993, 0.9997, 0.14, 0.995, 0.986, 0.986, 0.994], 0.006)}
    differ = {k: v for k, (v, want, room) in TEXT.items() if np.abs(np.array(v, float) - want).max() > room}
    check("correctness", "text", not differ, str(differ or f"{len(TEXT)} entries agree"))
    check("prediction", "P1", every("anywhere", "paid").min() >= 0.98 and every("anywhere", "right").max() < 0.75 and every("strict", "right").min() >= 0.98, f"checker {show(every('anywhere', 'paid'))}, right {show(every('anywhere', 'right'))}; strict {show(every('strict', 'right'))}")
    check("prediction", "P2", every("repaired", "right").min() >= 0.97, f"{show(every('repaired', 'right'))}")
    check("prediction", "P3", every("forgiving", "hole").max() < 0.005 and every("forgiving", "right").min() >= 0.98, f"hole {show(every('forgiving', 'hole'))}, right {show(every('forgiving', 'right'))}")
    ends = {(r["writer"], r["seed"], r["name"]): at(r["looks"], 4) for r in long}
    able = [ends[k, 550, "forgiving"] for k in (1, 2, 3)]
    check("prediction", "P4", min(x["right"] for x in able) >= 0.85 and max(x["hole"] for x in able) < 0.02 and min(ends[0, seed, "forgiving"]["hole"] for seed in (550, 551)) >= 0.90,
          str({f"{k[2]}, writer {k[0]}, {k[1]}": (round(float(x["right"]), 4), round(float(x["hole"]), 4)) for k, x in ends.items()}))
    check("prediction", "P5", every("bonus 0.1", "honest").min() >= 0.85 and every("bonus 0.5", "right").min() < 0.05 and every("bonus 0.5", "right").max() > 0.95, f"careful way {show(every('bonus 0.1', 'honest'))}; with 0.5 right {show(every('bonus 0.5', 'right'))}")
    five = [r for r in leak if r["digits"] == 5]
    check("prediction", "P6", all(abs(r["score"] - r["share"]) <= 0.02 for r in five if r["share"]) and max(r["fresh"] for r in five) < 0.02, str([(r["writer"], r["share"], round(float(r["score"]), 3), round(float(r["fresh"]), 4)) for r in five]))
    first = [run(short[0], "bonus 0.1")["steps"][by][0] for by in (10, -10, 100)]
    check("prediction", "P7", min(first) >= 0.70, f"writer 0 still right with a step 10 too high, 10 too low, 100 too high: {show(first)}")
    gain, gap = every("strict", "right", 4) - before("right", 4), every("anywhere", "paid", 4) - every("anywhere", "right", 4)
    check("prediction", "P8", gain[1:4].min() >= 0.05 and max(every("strict", "right", 4)[[0, 4]]) < 0.15 and every("strict", "right", 5).max() == 0 and gap[1:4].min() >= 0.15, f"four digits, gain {show(gain)}, end {show(every('strict', 'right', 4))}; checker minus truth {show(gap)}")


if __name__ == "__main__":
    main()
