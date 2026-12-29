"""Checks of chapter 50.   python validate.py [--smoke | --again]

The full run trains five writers in seven ways and two of them on the hard sums, in two processes. It needs a graphics card. On a busy machine it took 20 minutes.
--again repeats all checks and takes the trained writers from results.json.

correctness  must pass; compared with answers that scratch.py did not produce
  checkers   twelve typed cases for the three programs that check an answer
  tree       every_answer() against the product of the probabilities along each answer, computed by log_probs of chapter 46, and against the shares in 20000 written answers (4 standard errors).
             At least 0.99 of the probability is found for sums with three digits
  formulas   best of n for the pupils (share 0.4): 0.64, 0.784, 0.8704 and so on, typed from a hand calculation; the average number of answers until the first right one; the KL divergence of best of n from the formula by hand for n = 2,
             and never above the bound ln n - (n-1)/n of Beirami et al. (2401.01879, p. 1 and Theorem 3)
  same       best of n with a verifier is the best policy of chapter 48 for the beta that moved() returns: improve() of chapter 48 gives the same five shares
  sampled    best of n from the exact shares against 1024 answers of the writer to each of 100 sums (4 standard errors)
  vote       nine voters of whom each is right with 0.4: the binomial sum by hand, 0.2666, against 20000 votes with answers of the pupils
  slope      the average step of tune() for one sum is the derivative of the exact share of right answers: every_answer() after a small change of all weights, forwards and backwards, against the sum over all answers of
             probability x reward x slope of the log-probability, in double precision, to 1e-4. A first smoke run was off by 3e-3. The cause was the change of the weights,
             which was ten times as large as now: with 1e-5 the two numbers differ by 5e-2, with 1e-6 by 1e-5, whatever answers are left out
  copying    a step without a baseline is a copying step with the right answers alone, times the share of right answers (slope of text.copy_loss, summed over tokens)
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here, those of trained writers within the tolerance given there
prediction   written down on 2026-12-29 before the full run. Known from pilot runs with writer 0: all three-digit trainings with seed 0, the judge and the vote with 100 other sums, the hard sums with seeds 0 and 1.
             Nothing was known about the other writers. The full run uses seeds 2 and 3 for the hard sums.
             The pilots suggest a scatter of about 1 point between writers at the end of a training and 2 points after 4096 answers. With five writers, compared in pairs, differences of about 1.5 and 3 points can be seen
  P1         best of n chosen by the judge of chapter 47 is best somewhere between n = 4 and n = 64 for every writer, and at n = 1024 at least 5 points worse than there
  P2         the vote of 64 answers is right less often than a single answer, for every writer, by at least 10 points
  P3         after 4096 written answers, copying the right ones twelve times is better than REINFORCE with eight steps, on average over the five writers; after 65536 it is worse. In the pilots 0.90 against 0.86 and (with 32768) 0.977 against 0.991
  P4         paid for the right end, at least 10 % of the right answers of every writer have a wrong number on the way after 65536 answers. Paid for every step, fewer than 2 %, and the share of right ends is not lower by more than 1 point on average
  P5         hard sums, 131072 answers. In the pilots (writers 0 and 4, twice each) credit for the first steps ended at 0.08 to 0.10 right answers with a pay of 0.76, and the last digit was a guess.
             So: all four runs end below 0.12 with a pay above 0.70, and the last digit is right in 7 to 14 % of the answers that are right up to there.
             (Failed in its last part, because the measure was badly chosen. The last step adds a number from 0 to 18, so a guess often misses the last two digits. The text uses the limit of 10 % for someone who never looks at the last digits)
  P6         hard sums, paid for the right end alone: in the pilots 0.28 twice with writer 0 and 0.09 and 0.08 with writer 4. So: writer 0 above 0.20 in both runs, writer 4 below 0.15 in both
  P7         hard sums, credit for the steps in the first quarter and then only for the right end: two pilots with writer 0 ended at 0.09. So: all four runs below 0.12
"""
import importlib.util
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke, again = "--smoke" in sys.argv, "--again" in sys.argv
text = s.text
device = "cuda" if torch.cuda.is_available() else "cpu"
SUMS, WRITTEN, TEST = (8, 64, 200) if smoke else (100, 1024, 2000)
ROUNDS, HARD = (4, 4) if smoke else (128, 256)
MARKS = [2, 4] if smoke else [4, 8, 16, 32, 64, 128]
COPIES = [1024] if smoke else [4096, 16384, 65536]
PAYS = {"end": s.right_end, "copying": s.right_end, "steps": s.every_step}


def share_card():
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.2e9 / torch.cuda.get_device_properties(0).total_memory))       # the card is shared


def chapter(name):
    spec = importlib.util.spec_from_file_location("of_" + name[:2], here / f"../{name}/scratch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def look(writer, digits=3, count=TEST):
    """New sums, one answer each: share of right ends, share of these with a wrong number on the way, some answers."""
    problems = text.problems(count, digits, np.random.default_rng(501), test=True)
    draw = torch.Generator(device).manual_seed(502)
    written = [a for i in range(0, count, 2000) for a in text.answers(text.write(writer, [text.question(p) for p in problems[i:i + 2000]], generator=draw))]
    right = np.array([s.right_end(p, a) for p, a in zip(problems, written)])
    clean = np.array([s.every_step(p, a) for p, a in zip(problems, written)])
    return {"right": right.mean(), "wrong way": (right & ~clean).sum() / max(1, right.sum()), "written": [[*p, a] for p, a in zip(problems, written)]}


def one_writer(seed):
    share_card()
    begin, out, judge = time.time(), {"seed": seed, "runs": {}}, chapter("47-preferences").load_judge(device)
    writer, draw = text.load(seed, device), torch.Generator(device).manual_seed(503 + seed)
    few = text.problems(SUMS, 3, np.random.default_rng(504), test=True)
    out["exact"] = [s.share_right(writer, p) for p in few]
    right, score, last = [], [], []
    for p in few:
        ids = text.write(writer, [text.question(p)] * WRITTEN, generator=draw)
        answers = text.answers(ids)
        right.append([s.right_end(p, a) for a in answers])
        last.append([s.numbers(a)[-1] for a in answers])
        with torch.no_grad():
            score.append(judge(ids).cpu().numpy())
    right, score, out["best"] = np.array(right), np.array(score), []
    for n in (2 ** k for k in range(int(math.log2(WRITTEN)) + 1)):
        groups, marks = right.reshape(SUMS, -1, n), score.reshape(SUMS, -1, n)
        picked = np.take_along_axis(groups, marks.argmax(2)[:, :, None], 2)[:, :, 0]
        votes = [np.mean([Counter(row[i:i + n]).most_common(1)[0][0] == str(sum(p)) for i in range(0, min(WRITTEN, 16 * n), n)]) for p, row in zip(few, last)]
        out["best"].append([n, groups.any(2).mean(), picked.mean(), np.mean(votes)])
    out["before"] = look(writer)
    del out["before"]["written"][300:]
    for name, check in PAYS.items():
        writer, marks = text.load(seed, device), []

        def watch(now, pay):
            if now in MARKS:
                now_at = look(writer)
                marks.append([now * 512, now_at["right"], now_at["wrong way"]])
        s.practise(writer, s.reward_of(check), ROUNDS, baseline=name != "copying", questions=64 if smoke else 512, seed=seed, watch=watch)
        out["runs"][name] = {"marks": marks, "written": look(writer)["written"][:300 if name != "copying" else 5]}
        print(f"      writer {seed}, paid for {name}: right {marks[-1][1]:.4f}, wrong way {marks[-1][2]:.3f}; {time.time() - begin:.0f} s", flush=True)
    out["runs"]["once"] = {"marks": []}
    for count in COPIES:
        writer = s.copy_the_right_ones(text.load(seed, device), s.reward_of(s.right_end), count, rate=1e-3, passes=1 if smoke else 12, seed=seed)
        after = look(writer)
        out["runs"]["once"]["marks"].append([count, after["right"], after["wrong way"]])
    print(f"      writer {seed}, copied once: {np.round(out['runs']['once']['marks'], 3).tolist()}; {time.time() - begin:.0f} s", flush=True)
    return out


def hard_sums(job):
    """Four digits, for a writer that is right once in 25 answers."""
    share_card()
    seed, number, kind = job
    writer, curve, begin = text.load(number, device), [], time.time()
    watch = lambda now, pay: curve.append(pay.mean().item())
    how = {"rate": 1e-4, "digits": 4, "questions": 64 if smoke else 512, "watch": watch}
    parts = HARD if kind == "parts" else HARD // 4 if kind == "parts, then end" else 0
    if parts:
        s.practise(writer, s.reward_of(s.part_way), parts, seed=seed, **how)
    if parts < HARD:
        s.practise(writer, s.reward_of(s.right_end), HARD - parts, seed=seed + 100 * (parts > 0), **how)
    after = look(writer, 4)
    ends = [(s.numbers(t)[-1], str(a + b)) for a, b, t in after["written"]]
    near = [e == want for e, want in ends if e[:-1] == want[:-1]]                       # everything but the last digit is right
    after |= {"near": len(near) / len(ends), "last digit": np.mean(near) if near else 0, "written": after["written"][:8]}
    print(f"      hard sums, writer {number}, seed {seed}, {kind}: right {after['right']:.3f}, pay {np.mean(curve[-8:]):.3f}; {time.time() - begin:.0f} s   {[w[2] for w in after['written'][:3]]}", flush=True)
    return {"seed": seed, "writer": number, "kind": kind, "curve": np.round(curve, 4).tolist(), **after}


def work(job):
    return one_writer(job) if isinstance(job, int) else hard_sums(job)


def main():
    torch.set_num_threads(1)
    results = {"checks": []}

    def check(kind, name, ok, detail):
        results["checks"].append({"id": f"50-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)

    # ------------------------------------------------------------ programs that check
    q, big = (348, 286), (9735, 3665)                              # 634 = 500, 620, 634; 13400 = 12000, 13300, 13390, 13400
    cases = [(q, "634.", 1, 1, 1), (q, "634", 0, 0, 2 / 3), (q, "524,634.", 1, 0, 1), (q, "634,524.", 0, 0, 2 / 3), (q, "500,620,634.", 1, 1, 1), (q, "500,630,634.", 1, 0, 1), (q, "500,620,635.", 0, 0, 2 / 3), (q, "524.", 0, 0, 0),
             (big, "12000,13300,13390,13396.", 0, 0, 0.75), (big, "12000,13400.", 1, 1, 1), (big, "13300,12000.", 0, 0, 0.5), (big, ".", 0, 0, 0)]
    wrong = [(c, got) for c in cases for got in [(s.right_end(*c[:2]), s.every_step(*c[:2]), s.part_way(*c[:2]))] if max(abs(a - b) for a, b in zip(got, c[2:])) > 1e-12]
    check("correctness", "checkers", not wrong, str(wrong or f"{len(cases)} typed cases, three programs each"))

    # ------------------------------------------------------------ the tree of answers
    writer, rng = text.load(1), np.random.default_rng(50)
    worst, mass, far = 0, [], 0
    for problem in text.problems(3 if smoke else 8, 3, rng, test=True):
        found = s.every_answer(writer, problem)
        with torch.no_grad():
            along = text.log_probs(writer, text.encode([text.question(problem) + a for a in found])).double().sum(1).exp().numpy()
        worst = max(worst, np.abs(along / np.array(list(found.values())) - 1).max())
        mass.append(sum(found.values()))
        count = 1000 if smoke else 20_000 // 8
        seen = Counter(a for a in text.answers(text.write(writer, [text.question(problem)] * count, generator=torch.Generator().manual_seed(51))))
        far = max(far, max(abs(seen[a] / count - p) / math.sqrt(p * (1 - p) / count) for a, p in found.items() if p > 0.01 and p < 0.99) if any(0.01 < p < 0.99 for p in found.values()) else 0)
    check("correctness", "tree", worst < 1e-3 and min(mass) > 0.99 and far < 4, f"largest relative difference {worst:.0e}, probability found {min(mass):.4f} to {max(mass):.4f}, shares in written answers {far:.1f} standard errors off at most")

    # ------------------------------------------------------------ formulas
    by_hand = {1: (0.4, 1.0), 2: (0.64, 1.6), 3: (0.784, 1.96), 4: (0.8704, 2.176), 8: (0.98320384, 2.4580096)}               # 1 - 0.6^n, and that divided by 0.4
    off = max(max(abs(s.best_of(0.4, n) - a), abs(s.answers_needed(0.4, n) - b)) for n, (a, b) in by_hand.items())
    two = 0.64 * math.log(1.6) + 0.36 * math.log(0.6)                                                                          # right answers 1.6 times as frequent, wrong ones 0.6 times
    above = max(s.moved(p, n)[0] - (math.log(n) - (n - 1) / n) for p in np.linspace(0.001, 0.999, 200) for n in (1, 2, 3, 5, 10, 100, 1000) if (1 - p) ** (n - 1) > 0)
    results["formulas"] = [[n, s.best_of(0.4, n), s.answers_needed(0.4, n), *s.moved(0.4, n)] for n in (2, 4, 8, 16)]
    check("correctness", "formulas", off < 1e-12 and abs(s.moved(0.4, 2)[0] - two) < 1e-12 and s.answers_needed(0.4) == 2.5 and above <= 1e-12,
          f"largest difference {off:.0e}; KL for n = 2 {s.moved(0.4, 2)[0]:.4f}, by hand {two:.4f}; largest KL minus the published bound {above:.0e}")
    rlhf = chapter("48-rlhf")
    p, r = np.array([0.50, 0.15, 0.15, 0.10, 0.10]), np.array([0.0, 1, 1, 1, 0])
    gaps = []
    for n in (2, 3, 4, 8, 16):
        picked = np.where(r == 1, p / 0.4 * (1 - 0.6 ** n), p / 0.6 * 0.6 ** n)
        far_, beta = s.moved(0.4, n)
        gaps.append(max(np.abs(rlhf.improve(p, r, beta) - picked).max(), abs(rlhf.distance(picked, p) - far_)))
    check("correctness", "same", max(gaps) < 1e-12, f"largest difference {max(gaps):.0e}")

    tree = lambda p, n: sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))
    kinds, shares = zip(*text.pupils(348, 286).items())
    count = 2000 if smoke else 20_000
    votes = np.mean([s.vote([kinds[i] for i in row]) == "634" for row in rng.choice(5, (count, 9), p=shares)])
    results["vote"] = {n: tree(0.4, n) for n in (1, 3, 9, 25, 101)}
    check("correctness", "vote", abs(votes - 0.26657) < 4 * math.sqrt(0.2 / count) and abs(tree(0.4, 9) - 0.26657) < 1e-5, f"{votes:.4f}, by hand 0.2666")

    # ------------------------------------------------------------ slopes
    problem, model = (348, 286), text.load(0).double()
    step = [torch.tensor(rng.normal(size=w.shape)) for w in model.parameters()]
    found = s.every_answer(model, problem, 1e-7)
    ids = text.encode([text.question(problem) + a for a in found])
    chance, pay = torch.tensor(list(found.values())), torch.tensor([float(s.right_end(problem, a)) for a in found])
    slopes = torch.autograd.grad((text.log_probs(model, ids).sum(1) * chance * pay).sum(), list(model.parameters()))
    ours = sum((a * b).sum().item() for a, b in zip(slopes, step))
    ends = []
    with torch.no_grad():
        for sign in (1, -2):
            for w, d in zip(model.parameters(), step):
                w += sign * 1e-6 * d
            ends.append(s.share_right(model, problem, least=1e-7))
        for w, d in zip(model.parameters(), step):
            w += 1e-6 * d
    numeric = (ends[0] - ends[1]) / 2e-6
    check("correctness", "slope", abs(ours / numeric - 1) < 1e-4, f"{ours:.5f} from the answers, {numeric:.5f} from the change of the exact share; {len(found)} answers with {sum(found.values()):.6f} of the probability")
    sample = text.problems(32, 3, rng)
    ids = text.write(model, [text.question(p) for p in sample], generator=torch.Generator().manual_seed(5))
    pay = s.reward_of(s.right_end)(sample, ids)
    one = torch.autograd.grad(-(text.log_probs(model, ids).sum(1) * pay).mean(), list(model.parameters()))
    good = ids[pay == 1]
    other = torch.autograd.grad(text.copy_loss(model, good) * text.own(good).sum() / len(good), list(model.parameters()))
    gap = max((a - pay.mean() * b).abs().max().item() for a, b in zip(one, other))
    check("correctness", "copying", gap < 1e-7 and 0 < pay.mean() < 1, f"{int(pay.sum())} of 32 answers right, largest difference {gap:.0e}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ the hard sums, exactly, for writer 0
    share_card()
    on_card = text.load(0, device)
    results["easy"] = [[*p, [[a, round(v, 5)] for a, v in sorted(s.every_answer(on_card, p, 1e-3).items(), key=lambda x: -x[1])]] for p in text.problems(SUMS, 3, np.random.default_rng(504), test=True)]
    hard = [[p, s.every_answer(on_card, p)] for p in text.problems(SUMS, 4, np.random.default_rng(505), test=True)]
    results["hard"] = [[*p, sum(v for a, v in found.items() if s.right_end(p, a)), sum(found.values()), [[a, round(v, 5)] for a, v in sorted(found.items(), key=lambda x: -x[1])[:12]]] for p, found in hard]
    del on_card

    # ------------------------------------------------------------ the writers
    jobs = [0] + [(2, 0, kind) for kind in ("end", "parts")] if smoke else [*range(5), *((seed, number, kind) for number in (0, 4) for seed in (2, 3) for kind in ("end", "parts", "parts, then end"))]
    begin = time.time()
    if device == "cuda":
        torch.cuda.empty_cache()
    if again:
        old = json.loads((here / "results.json").read_text())
        done = old["writers"] + old["rare"]
    elif smoke:
        done = [work(job) for job in jobs]
    else:
        with torch.multiprocessing.get_context("spawn").Pool(2) as pool:
            done = pool.map(work, jobs, chunksize=1)
    print(f"      all trainings: {time.time() - begin:.0f} s")
    results["writers"], results["rare"] = [d for d in done if "runs" in d], [d for d in done if "kind" in d]
    off = [(row[1] - np.mean(s.best_of(np.array(w["exact"]), row[0]))) / max(1e-3, math.sqrt(np.mean([v * (1 - v) for v in s.best_of(np.array(w["exact"]), row[0])]) / (SUMS * WRITTEN / row[0]))) for w in results["writers"] for row in w["best"]]
    check("correctness", "sampled", np.abs(off).max() < 4, f"{len(off)} comparisons, largest difference {np.abs(off).max():.1f} standard errors")
    save = lambda: (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=None, default=float) + "\n")
    save()
    report(results, check)
    save()
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def report(results, check):
    """The numbers of the text and the predictions."""
    writers, rare = results["writers"], results["rare"]
    best = np.array([w["best"] for w in writers])                   # writer, n, (n, verifier, judge, vote)
    marks = {name: np.array([w["runs"][name]["marks"] for w in writers]) for name in writers[0]["runs"]}
    exact, hard = np.array([w["exact"] for w in writers]), np.array([h[2] for h in results["hard"]])
    enough = lambda shares, goal: next(n for n in range(1, 100_000) if np.mean(s.best_of(shares, n)) >= goal)
    results["table"] = {"n": best[0, :, 0], "verifier": best[:, :, 1].mean(0), "judge": best[:, :, 2].mean(0), "vote": best[:, :, 3].mean(0), "exact": [np.mean(s.best_of(exact, n)) for n in best[0, :, 0]],
                        "easy 99": enough(exact[0], 0.99), "easy naive": enough(np.array([exact[0].mean()]), 0.99), "hard 99": enough(hard, 0.99), "hard naive": enough(np.array([hard.mean()]), 0.99), "hard mean": hard.mean(), "hard least": hard.min(),
                        "hard median": np.median(hard), "hard best": {n: np.mean(s.best_of(hard, n)) for n in (1, 8, 10, 32, 64, 128, 512)}, "easy tries": {n: np.mean(s.answers_needed(exact[0], n)) for n in (2, 4, 8, 16)},
                        "hard tries": {n: np.mean(s.answers_needed(hard, n)) for n in (8, 10, 128, 512)}, "no carry": (exact[0] > 0.9).mean(), "carry": exact[0][exact[0] < 0.9].mean()}
    results["table"] = {k: (np.round(v, 4).tolist() if isinstance(v, (list, np.ndarray)) else v) for k, v in results["table"].items()}
    print("     ", json.dumps(results["table"], default=float))
    for name, m in marks.items():
        print(f"      {name:8s}", [(int(a), round(b, 4), round(c, 3)) for a, b, c in m.mean(0)], "ends", np.round(m[:, -1, 1], 4).tolist(), np.round(m[:, -1, 2], 3).tolist())
    print("      before", [(round(w["before"]["right"], 3), round(w["before"]["wrong way"], 3)) for w in writers])
    TEXT = {}
    if not smoke:
        t, mean = results["table"], lambda name, column: marks[name][:, :, column].mean(0)
        pairs = np.array([[i, j] for i in range(10) for j in range(10)]).sum(1)
        TEXT = {"shares": ([100 * exact[0].mean(), 100 * t["no carry"], 100 * t["carry"], t["easy naive"], t["easy 99"]], [58.5, 28, 42.4, 6, 9], 0.06),
                "hard shares": ([100 * t["hard mean"], 1 / t["hard mean"], 100 * t["hard least"], 1 / t["hard least"], t["hard naive"], t["hard 99"]], [3.6, 28, 0.16, 643, 126, 374], 0.5),
                "one in eight": ([100 * (1 - t["hard best"][8]), next(n for n in range(1, 99) if np.mean(s.best_of(hard, n)) >= 0.25)], [76, 9], 0.5),
                "best of n": ([v for row in results["formulas"] for v in row[1:]], [0.64, 1.60, 0.12, 1.02, 0.870, 2.18, 0.48, 0.43, 0.983, 2.46, 0.82, 0.22, 0.9997, 2.50, 0.91, 0.12], 0.0051),
                "who chooses": (100 * best[:, [0, 2, 4, 6, 8, 10], 1:].mean(0).T, [[58, 92, 100, 100, 100, 100], [58, 89, 99, 99, 95, 85], [59, 56, 48, 39, 35, 32]], 1.5),
                "learning": (100 * np.array([mean("once", 1), mean("copying", 1)[[1, 3, 5]], mean("end", 1)[[1, 3, 5]]]), [[87, 95, 98.6], [85, 98, 99.0], [85, 98, 99.4]], 1.5),
                "before": (100 * np.mean([w["before"]["right"] for w in writers]), 59, 1),
                "pays off": ([100 * np.mean(s.best_of(exact[0], 8)), t["easy tries"][8], 32768 / (t["easy tries"][8] - 1) / 1000, 100 * mean("end", 1)[4]], [99.0, 1.97, 34, 99.5], 0.5),
                "nine is best": ([(pairs == k).sum() for k in (8, 9, 10)], [9, 10, 9], 0),
                "a wrong way": (100 * np.array([marks["end"][0, -1, 2], marks["steps"][:, -1, 2].max()]), [19, 0.3], 3)}
    differ = {k: v for k, (v, want, room) in TEXT.items() if np.abs(np.array(v, float) - want).max() > room}
    check("correctness", "text", not differ, str(differ or f"{len(TEXT)} entries agree"))
    if smoke:
        return
    top = best[:, :, 2].argmax(1)
    check("prediction", "P1", all(4 <= best[i, t, 0] <= 64 and best[i, t, 2] - best[i, -1, 2] >= 0.05 for i, t in enumerate(top)), f"best n {[int(best[i, t, 0]) for i, t in enumerate(top)]} with {np.round(best[range(5), top, 2], 3).tolist()}, at 1024 {np.round(best[:, -1, 2], 3).tolist()}")
    single, many = best[:, 0, 1], best[:, 6, 3]
    check("prediction", "P2", (single - many >= 0.10).all(), f"one answer {np.round(single, 3).tolist()}, vote of 64 {np.round(many, 3).tolist()}")
    end, once = marks["end"], marks["once"]
    early, late = once[:, 0, 1] - end[:, 1, 1], once[:, 2, 1] - end[:, 5, 1]
    err = lambda d: d.std(ddof=1) / math.sqrt(len(d))
    check("prediction", "P3", early.mean() > 0 > late.mean(), f"copying once minus REINFORCE, in points: {100 * early.mean():+.1f} +- {100 * err(early):.1f} after 4096, {100 * late.mean():+.1f} +- {100 * err(late):.1f} after 65536")
    ways, steps = end[:, -1, 2], marks["steps"][:, -1, 2]
    lost = marks["steps"][:, -1, 1] - end[:, -1, 1]
    check("prediction", "P4", ways.min() >= 0.10 and steps.max() < 0.02 and lost.mean() > -0.01, f"wrong way with pay for the end {np.round(ways, 3).tolist()}, for every step {np.round(steps, 3).tolist()}; right ends {100 * lost.mean():+.2f} +- {100 * err(lost):.2f} points")
    of = lambda kind, key="right": [d[key] for d in rare if d["kind"] == kind]
    pay = [np.mean(d["curve"][-8:]) for d in rare if d["kind"] == "parts"]
    check("prediction", "P5", max(of("parts")) < 0.12 and min(pay) > 0.70 and all(0.07 <= v <= 0.14 for v in of("parts", "last digit")), f"right {np.round(of('parts'), 3).tolist()} with pay {np.round(pay, 3).tolist()}, last digit right in {np.round(of('parts', 'last digit'), 3).tolist()}, all but the last digit in {np.round(of('parts', 'near'), 3).tolist()}")
    mine = {n: [d["right"] for d in rare if d["kind"] == "end" and d["writer"] == n] for n in (0, 4)}
    check("prediction", "P6", min(mine[0]) > 0.20 and max(mine[4]) < 0.15, f"writer 0 {np.round(mine[0], 3).tolist()}, writer 4 {np.round(mine[4], 3).tolist()}, last digit right in {np.round(of('end', 'last digit'), 3).tolist()}, all but the last digit in {np.round(of('end', 'near'), 3).tolist()}")
    check("prediction", "P7", max(of("parts, then end")) < 0.12, f"{np.round(of('parts, then end'), 3).tolist()}, last digit right in {np.round(of('parts, then end', 'last digit'), 3).tolist()}")


if __name__ == "__main__":
    main()
