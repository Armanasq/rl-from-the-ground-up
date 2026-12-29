"""Checks of chapter 53.   python validate.py [--smoke | --breakdowns]

The full run gives five writers lessons with the calculator and then trains each of them with the right program, with three faulty ones and three of them with a high price, in two processes. It needs a graphics card.

correctness  must pass; compared with answers that scratch.py did not produce
  best       best() against the recursion by hand, 0.55, 0.6875, 0.721875 for a writer that is never right, against the highest value of all 8 plans "ask in turn 1, 2, 3 or not" played out with exact probabilities,
             and the rule (1 - fails)(1 - able) > price against a comparison of the two values on a grid of 2 000 cases
  runs       every_run(): probabilities add up to 1, their average pay equals a recursion over the calls left, and slopes() with the pay of the whole run and with the pay from here on equal the numerical derivative of that recursion
  who        converse() with a small table instead of a writer: the letters of who_wrote() in solutions.py, which reads only the text, agree with mine and asked in 4 000 runs. The shares of all possible texts agree with their exact probabilities (chi-square, 0.1 % level)
  forged     a table that writes brackets itself: they belong to the writer, are never paid for as a call, and final_answers() starts after the last token of the tool. Typed cases
  gradient   all runs of that table, written down one by one: the average of credit times slope over the runs, with log_probs(), payments() and credit() of scratch.py, equals the derivative of the exact average pay (automatic differentiation of a sum over runs that
             knows only the probabilities of the writer and of the tool), also when the critic's numbers are made up. Runs differ in length and in the number of calls. With each of the three faults it differs
  padding    log_probs() against probabilities taken from the writer token by token, for rows of different length, and 0 at every token of the tool
  judged     pay, calls and right answers of every final look, counted from the texts alone with solutions.py, equal payments()
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here, those of trained writers within the tolerance given there
prediction   written down on 2026-12-29 before the full run. Known from pilot runs with writers 0 and 3 and other seeds, 60 rounds: all programs once, the right one and "tool learned" twice.
             The final pay of the right program minus that of "tool learned" was 0.038, 0.001, 0.075 and 0.036, standard deviation 0.030. Five pairs would see 0.05 in 80 % of the cases, ten pairs 0.03. So these two are run twice for each writer
  P1         right program: in all ten runs the writer ends with fewer than 0.1 calls for a sum with three digits and asks in at least 95 % of the sums with five
  P2         right program: the average pay is between 0.75 and the best possible 0.861
  P3         credit cut at the tool: every writer ends with a call in fewer than 2 % of the long sums
  P4         paid at every call: every writer ends with a call in more than 95 % of the short sums, and earns less than with the right program
  P5         tokens of the tool learned: the average pay is lower than with the right program, and the 95 % interval of the ten differences leaves out 0
  P6         a price of 0.9, for which the best policy never asks: a call in fewer than 2 % of all sums
  P7         right program: the calls for short sums first rise to 0.8 or more for each sum, because asking pays as long as the writer is right in 60 %, and fall afterwards
  P8         written later, after a look at writers 0 and 1, for a second run with all five (--breakdowns, 3 minutes, adds to results.json): after two breakdowns fewer than 10 % of the long sums get a third call, and before the training a result that comes after two
             breakdowns is copied right in fewer than 20 % of the cases, one that comes at once in more than 95 %
"""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
text = s.text
device = "cuda" if torch.cuda.is_available() else "cpu"
TEST, QUESTIONS, ROUNDS, STEPS, COUNT = (400, 64, 3, 30, 1000) if smoke else (4000, 512, 50, 1500, 40_000)
EIGHT = [(348, 286), (714, 412), (593, 178), (946, 381), (34826, 28671), (71409, 41265), (59317, 17848), (26750, 85533)]
T = {c: i for i, c in enumerate(text.TOKENS)}


# ---------------------------------------------------------------- three faults
def paid_every_turn(problems, ids, mine, asked, price=s.PRICE):
    """Fault: the payment for the right answer is given at every call as well."""
    pay = s.payments(problems, ids, mine, asked, price)
    return pay + (pay > 0).any(1, keepdim=True) * asked[:, 1:]


FAULTS = {"right": {}, "cut": {"credit": s.rlhf.credit},                                     # the credit of chapter 48 starts again at every token of the tool
          "every turn": {"payments": paid_every_turn}, "tool learned": {"learn_from": lambda ids, mine: text.own(ids)},        # all tokens after the question, also those of the tool
          "dear": {"payments": lambda *data: s.payments(*data, price=0.9)}}


# ---------------------------------------------------------------- a table instead of a writer, so that all runs can be listed
class Table(nn.Module):
    """The next token depends on the last one alone. ways: {last token: {next token: share}}."""

    def __init__(self, ways):
        super().__init__()
        logits = torch.full((len(T), len(T)), -60.0, dtype=torch.float64)
        for last, nexts in ways.items():
            for token, share in nexts.items():
                logits[T[last], T[token]] = math.log(share)
        self.logits, self.blocks = nn.Parameter(logits), []

    def forward(self, ids, cache=None):
        return self.logits[ids]


ADDS = {"=": {"?": 0.4, "2": 0.35, "3": 0.25}, "?": {"2": 0.5, "3": 0.5}, ">": {"?": 0.3, "2": 0.5, "3": 0.2}, "2": {".": 0.8, "3": 0.2}, "3": {".": 1.0}}
FORGES = {"=": {"?": 0.5, "<": 0.5}, "<": {"2": 0.6, ">": 0.4}, ">": {"2": 0.7, "?": 0.3}, "2": {".": 0.7, ">": 0.3}, "?": {"2": 1.0}}


def list_runs(table, question="1+1=", total="2"):
    """Every text the table can write after the question, with the logarithm of its probability as a differentiable number, and how it was paid. Written without scratch.py."""
    logs, runs = table.logits.log_softmax(-1), []

    def go(written, letters, log, luck, calls):
        last = written[-1]
        if last == ".":
            answer = written[len(written) - (len(letters) - max((i for i, c in enumerate(letters) if c in "qt"), default=-1) - 1):]
            runs.append((written, letters, log, luck, float(answer.rstrip(".").split(",")[-1] == total) - s.PRICE * calls))
            return
        for token, i in T.items():
            if table.logits[T[last], i] < -50:
                continue
            step = log + logs[T[last], i]
            if token == "?" and calls < s.CALLS:
                go(written + "?<>", letters + "wtt", step, luck * s.FAILS, calls + 1)
                go(written + f"?<{total}>", letters + "w" + "t" * (len(total) + 2), step, luck * (1 - s.FAILS), calls + 1)
            else:
                go(written + token, letters + "w", step, luck, calls)
    go(question, "q" * len(question), torch.zeros((), dtype=torch.float64), 1.0, 0)
    return runs


def flat(gradient):
    return gradient.detach().numpy().ravel()


def table_checks(check, results):
    """Checks who, forged and gradient."""
    rng = np.random.default_rng(530)
    out = {}
    for name, ways in (("adds", ADDS), ("forges", FORGES)):
        table, count = Table(ways), 4000
        ids, mine, asked = s.converse(table, [(1, 1)] * count, s.calculator(rng), generator=torch.Generator().manual_seed(530))
        rows = text.decode(ids)
        letters = ["".join("q" if i < 4 else "w" if m else "t" for i, m in enumerate(row[:len(written)])) for row, written in zip(mine.tolist(), rows)]
        out[name] = (rows, letters, mine, asked)
    rows, letters, mine, asked = out["adds"]
    done = [r.endswith(".") for r in rows]
    same = all(solutions.who_wrote(r, "1+1=") == w for r, w in zip(rows, letters))
    calls = [w.count("wt") for w in letters]
    runs = list_runs(Table(ADDS))
    exact = {r[0]: math.exp(r[2].item()) * r[3] for r in runs}
    seen = {r: rows.count(r) for r in set(rows)}
    often = [r for r in exact if exact[r] * len(rows) >= 5]
    chi = sum((seen.get(r, 0) - exact[r] * len(rows)) ** 2 / (exact[r] * len(rows)) for r in often)
    limit = len(often) + 3.1 * math.sqrt(2 * len(often)) + 5                                   # above the 99.9 % point of chi-square with this many cells
    check("correctness", "who", all(done) and same and calls == asked.sum(1).tolist() and set(seen) <= set(exact) and abs(sum(exact.values()) - 1) < 1e-9 and chi < limit,
          f"{len(rows)} runs, {len(exact)} possible texts, letters agree: {same}, chi-square {chi:.1f} for {len(often)} texts (limit {limit:.1f})")

    rows, letters, mine, asked = out["forges"]
    fake = [i for i, r in enumerate(rows) if solutions.who_wrote(r, "1+1=").count("t") == 0 and "<" in r]
    owned = all(mine[i, 4:len(rows[i])].all() and not asked[i].any() for i in fake)
    typed = [("1+1=<2>2.", "wwwww", "<2>2."), ("1+1=?<2>2.", "wtttww", "2."), ("1+1=?<>?<2>3,2.", "wttwtttwwww", "3,2."), ("1+1=2.", "ww", "2.")]
    ids = text.encode([t for t, _, _ in typed])
    marks = torch.tensor([[c == "w" for c in ("q" * 4 + w).ljust(text.WIDTH, "q")] for _, w, _ in typed])
    marks_asked = torch.tensor([[t[i:i + 2] == "?<" for i in range(text.WIDTH)] for t, _, _ in typed])
    pays = s.payments([(1, 1)] * 4, ids, marks, marks_asked).sum(1).tolist()
    check("correctness", "forged", len(fake) > 100 and owned and s.final_answers(ids, marks) == [a for _, _, a in typed] and np.allclose(pays, [0, 0.8, 0.6, 1]), f"{len(fake)} runs with brackets of the writer's own and no call; typed cases pay {np.round(pays, 3).tolist()}")

    # the policy gradient, from the list of all runs
    table = Table(ADDS)
    runs = list_runs(table)
    chance = torch.stack([r[2].exp() * r[3] for r in runs])
    wanted = flat(torch.autograd.grad((chance * torch.tensor([r[4] for r in runs], dtype=torch.float64)).sum(), table.logits)[0])
    ids = text.encode([r[0] for r in runs])
    own = torch.tensor([[c == "w" for c in r[1].ljust(text.WIDTH, "q")] for r in runs])
    asked = torch.tensor([[r[1][i:i + 2] == "wt" for i in range(text.WIDTH)] for r in runs])
    problems = [(1, 1)] * len(runs)
    zero, made_up = torch.zeros(len(runs), text.WIDTH - 1, dtype=torch.float64), torch.tensor(np.random.default_rng(531).normal(size=len(T)))[ids[:, :-1]] * 0.5       # a critic that looks at the last token
    found = {}
    for name, critic in [(n, c) for n in ("right", "cut", "every turn", "tool learned") for c in (zero, made_up)]:
        fault = FAULTS[name]
        learn = fault.get("learn_from", lambda ids, mine: mine)(ids, own)
        pay = fault.get("payments", s.payments)(problems, ids, own, asked).double()
        gain = fault.get("credit", s.credit)(pay, critic * learn[:, 1:], learn[:, 1:], 1.0)
        found[name, critic is made_up] = flat(torch.autograd.grad((chance.detach()[:, None] * gain * s.log_probs(table, ids, learn)).sum(), table.logits)[0])
    away = {f"{n}{', made-up critic' if c else ''}": float(np.linalg.norm(g - wanted) / np.linalg.norm(wanted)) for (n, c), g in found.items()}
    results["gradient"] = away
    lengths = sorted({len(r[0]) for r in runs})
    check("correctness", "gradient", max(v for k, v in away.items() if k.startswith("right")) < 1e-6 and min(v for k, v in away.items() if not k.startswith("right")) > 0.05,
          f"{len(runs)} runs with {lengths[0]} to {lengths[-1]} characters; distance from the true gradient: {({k: round(v, 7) for k, v in away.items()})}")


# ---------------------------------------------------------------- the writers
def share_card():
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.4e9 / torch.cuda.get_device_properties(0).total_memory))       # the card is shared


def measure(problems, ids, mine, asked, price):
    """Pay, right answers, calls, and the share of runs with a call, for the short and the long sums."""
    pay, half = s.payments(problems, ids, mine, asked, price).sum(1), len(problems) // 2
    right, calls = pay + price * asked.sum(1), asked.sum(1).float()
    return [[v[part].mean().item() for v in (pay, right, calls, (calls > 0).float())] for part in (slice(half), slice(half, None))]


def look(writer, price=s.PRICE, seed=532):
    rng = np.random.default_rng(seed)
    problems = s.mixed(TEST, rng, True)
    data = s.converse(writer, problems, s.calculator(rng), generator=torch.Generator(device).manual_seed(seed))
    rows, table = text.decode(data[0]), measure(problems, *data, price)
    again = []
    for p, row in zip(problems, rows):                                                      # the same from the texts alone
        wrote = solutions.who_wrote(row, text.question(p))
        end = row[len(wrote.rstrip("w")):]
        again.append([float(end.endswith(".") and end[:-1].split(",")[-1] == str(p[0] + p[1])), wrote.count("wt")])
    again = np.array(again)
    count = [[a[:, 0].mean() - price * a[:, 1].mean(), a[:, 0].mean(), a[:, 1].mean(), (a[:, 1] > 0).mean()] for a in (again[:TEST // 2], again[TEST // 2:])]
    alone = [again[part][again[part][:, 1] == 0, 0] for part in (slice(TEST // 2), slice(TEST // 2, None))]
    return {"short": table[0], "long": table[1], "pay": (table[0][0] + table[1][0]) / 2, "same": bool(np.allclose(count, table, atol=1e-5)), "alone": [float(a.mean()) if len(a) else None for a in alone], "rows": rows[:6] + rows[-6:]}


def after_breakdowns(writer, seed=534):
    """Long sums by the number of breakdowns so far: [runs that got there, runs that then called, results that came, right copies of them]. Read from the texts alone."""
    rng = np.random.default_rng(seed)
    problems = text.problems(TEST, 5, rng, True)
    table = np.zeros((s.CALLS, 4), int)
    for (a, b), row in zip(problems, text.decode(s.converse(writer, problems, s.calculator(rng), generator=torch.Generator(device).manual_seed(seed))[0])):
        rest = row.split("=", 1)[1]
        for k in range(s.CALLS):
            table[k, 0] += 1
            table[k, 1] += rest.startswith("?<")
            if not rest.startswith("?<>"):
                if rest.startswith("?<"):
                    table[k, 2:] += 1, rest.split(">")[-1] == f"{a + b}."
                break
            rest = rest[3:]
    return table.tolist()


def only_breakdowns(folder, number):
    """Lessons and a training with the right program, and the table above before and after it."""
    share_card()
    teach(folder, number)
    writer = text.Writer().to(device)
    writer.load_state_dict(torch.load(Path(folder) / f"{number}.pt", map_location=device))
    before = after_breakdowns(writer)
    s.train(writer, ROUNDS, questions=QUESTIONS, seed=530 + number)
    print(f"      writer {number}, after 0, 1, 2 breakdowns [runs, calls, results, right copies]: before {before}, after {after_breakdowns(writer)}", flush=True)
    return {"writer": number, "before": before, "after": after_breakdowns(writer)}


def breakdowns():
    with tempfile.TemporaryDirectory() as folder:
        if smoke:
            return [only_breakdowns(folder, 0)]
        with torch.multiprocessing.get_context("spawn").Pool(2) as pool:
            return pool.starmap(only_breakdowns, [(folder, k) for k in range(5)], chunksize=1)


def teach(folder, number):
    """The lessons for one writer. Saves the weights."""
    share_card()
    begin, writer, draw = time.time(), text.load(number, device), torch.Generator(device).manual_seed(530 + number)
    s.attend(writer, *s.lessons(writer, COUNT, np.random.default_rng(530 + number), draw), steps=STEPS, draw=draw)
    torch.save(writer.state_dict(), Path(folder) / f"{number}.pt")
    before = look(writer)
    print(f"      writer {number}, lessons: pay {before['pay']:.3f}, short {np.round(before['short'], 3)}, long {np.round(before['long'], 3)}; {time.time() - begin:.0f} s   {before['rows'][-3:]}", flush=True)
    return before


def practise(folder, number, name, seed):
    """One training of a writer after its lessons."""
    share_card()
    begin, writer = time.time(), text.Writer().to(device)
    writer.load_state_dict(torch.load(Path(folder) / f"{number}.pt", map_location=device))
    price, curve, seen = 0.9 if name == "dear" else s.PRICE, [], []

    def watch(now, problems, ids, mine, asked):
        curve.append(measure(problems, ids, mine, asked, price))
        if number == 0 and (now % 3 == 0 or now == ROUNDS - 1):
            ids, mine, _ = s.converse(writer, EIGHT, s.calculator(np.random.default_rng(1)), generator=torch.Generator(device).manual_seed(5))
            seen.append([now, text.decode(ids), ["".join("w" if m else "t" for m in row) for row in mine.tolist()]])
    s.train(writer, ROUNDS, questions=QUESTIONS, seed=seed, watch=watch, **FAULTS[name])
    end = look(writer, price)
    print(f"      writer {number}, {name:12s} {seed}: pay {end['pay']:.3f}, short {np.round(end['short'], 3)}, long {np.round(end['long'], 3)}; {time.time() - begin:.0f} s   {end['rows'][:1] + end['rows'][-2:]}", flush=True)
    return {"writer": number, "name": name, "seed": seed, "curve": np.round(np.array(curve), 4).tolist(), "seen": seen, "end": end}


def main():
    share_card()
    results = {"checks": []}

    def check(kind, name, passed, detail):
        results["checks"].append({"id": f"53-{name}", "kind": kind, "pass": bool(passed), "detail": detail})
        print(f"{'PASS' if passed else 'FAIL'}  {kind} {name}: {detail}", flush=True)

    if "--breakdowns" in sys.argv:                                      # adds one table to the results of the last full run
        results = json.loads((here / "results.json").read_text())
        results["breakdowns"] = breakdowns()
        results["checks"] = [c for c in results["checks"] if c["kind"] == "correctness" and c["id"] != "53-text"]
        report(results, check)
        (here / "results.json").write_text(json.dumps(results, default=float) + "\n")
        return

    # ------------------------------------------------------------ the best policy
    def plan(able, price, fails, asks):                                 # ask in the turns of the plan as long as the tool has failed, played out
        value, reached = 0.0, 1.0
        for ask in asks:
            if not ask:
                break
            value, reached = value + reached * (-price + 1 - fails), reached * fails
        return value + reached * able
    rng = np.random.default_rng(533)
    cases = rng.random((2000, 3)) * [1, 1, 0.95]
    plans = max(abs(max(plan(a, p, f, [bool(k & 1), bool(k & 2), bool(k & 4)]) for k in range(8)) - s.best(a, p, f)[-1]) for a, p, f in cases)
    rule = sum(((1 - f) * (1 - a) > p) != (s.best(a, p, f)[1] > a) for a, p, f in cases)
    hand = [0, 0.55, 0.6875, 0.721875]
    check("correctness", "best", np.allclose(s.best(0.0), hand) and plans < 1e-12 and rule == 0, f"never right alone: {np.round(s.best(0.0), 6).tolist()}, largest difference from the best of 8 plans {plans:.1e}, rule broken in {rule} of 2000 cases")

    def value(x, able):                                                 # the average pay of a policy that asks with probability sigmoid(x), by recursion
        ask, v = 1 / (1 + math.exp(-x)), able
        for _ in range(s.CALLS):
            v = (1 - ask) * able + ask * (-s.PRICE + (1 - s.FAILS) + s.FAILS * v)
        return v
    off = []
    for able in (0.0, 0.6, 0.95):
        for x in (-2.0, 0.0, 1.0):
            ask, runs = 1 / (1 + math.exp(-x)), s.every_run(1 / (1 + math.exp(-x)), able)
            true = (value(x + 1e-5, able) - value(x - 1e-5, able)) / 2e-5
            off += [abs(sum(r[0] for r in runs) - 1), abs(sum(r[0] * sum(r[2]) for r in runs) - value(x, able)), abs(s.slopes(runs, ask, s.whole)[0] - true), abs(s.slopes(runs, ask, s.to_go)[0] - true)]
    check("correctness", "runs", max(off) < 1e-8, f"9 policies, largest difference {max(off):.1e}")
    left = s.best(0.0)
    results["slopes"] = {}
    for able in (0.0, 0.6, 0.95):
        runs, expect = s.every_run(0.5, able), [able]
        for _ in range(s.CALLS):
            expect.append(0.5 * able + 0.5 * (-s.PRICE + 1 - s.FAILS + s.FAILS * expect[-1]))
        each = lambda pays: s.to_go([p + (pays[-1] > 0) * (t < len(pays) - 1) for t, p in enumerate(pays)])
        less = lambda pays: [g - (expect[s.CALLS - t] if t < s.CALLS else 0) for t, g in enumerate(s.to_go(pays))]
        results["slopes"][able] = {name: s.slopes(runs, 0.5, f) for name, f in (("whole", s.whole), ("to go", s.to_go), ("less expected", less), ("cut", lambda pays: pays), ("every turn", each))}
        print(f"      able {able}: " + ", ".join(f"{k} {v[0]:+.4f} (spread {v[1]:.3f})" for k, v in results["slopes"][able].items()))

    table_checks(check, results)
    writer, problems = text.load(0), [(348, 286), (12345, 67890), (5, 7)]
    ids, mine, _ = s.converse(writer, problems, lambda p: f"<{sum(p)}>", generator=torch.Generator().manual_seed(1))
    rows = ["348+286=?<634>634.", "12345+67890=?<>?<80235>80235.", "123+456=579."]
    ids, marks = text.encode(rows), ["qqqqqqqqwtttttwwww", "qqqqqqqqqqqqwttwtttttttwwwwww", "qqqqqqqqwwww"]
    mine = torch.tensor([[c == "w" for c in m.ljust(text.WIDTH, "q")] for m in marks])
    with torch.no_grad():
        table, slow = s.log_probs(writer, ids, mine), torch.zeros(3, text.WIDTH - 1)
        for r, m in enumerate(marks):
            for t, c in enumerate(m):
                if c == "w":
                    slow[r, t - 1] = writer(ids[r:r + 1, :t])[0, -1].log_softmax(-1)[ids[r, t]]
    check("correctness", "padding", (table - slow).abs().max() < 1e-4 and (table != 0).sum() == sum(m.count("w") for m in marks), f"largest difference {(table - slow).abs().max():.1e}, {(table != 0).sum()} tokens counted")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ the trainings
    begin = time.time()
    with tempfile.TemporaryDirectory() as folder:
        jobs = [(folder, k, name, 530 + k) for name in ("right", "tool learned", "cut", "every turn") for k in range(5)] + [(folder, k, name, 630 + k) for name in ("right", "tool learned") for k in range(5)] + [(folder, k, "dear", 530 + k) for k in range(3)]
        if smoke:
            results["before"], results["runs"] = [teach(folder, 0)], [practise(*job) for job in jobs if job[1] == 0 and job[3] == 530]
        else:
            with torch.multiprocessing.get_context("spawn").Pool(2) as pool:
                results["before"] = pool.starmap(teach, [(folder, k) for k in range(5)], chunksize=1)
                results["runs"] = pool.starmap(practise, jobs, chunksize=1)
    if smoke:
        results["breakdowns"] = breakdowns()
    elif (here / "results.json").exists():
        results["breakdowns"] = json.loads((here / "results.json").read_text()).get("breakdowns", [])       # from --breakdowns
    print(f"      all trainings: {time.time() - begin:.0f} s")
    save = lambda: (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, default=float) + "\n")
    save()
    looks = results["before"] + [r["end"] for r in results["runs"]]
    check("correctness", "judged", all(x["same"] for x in looks), f"{len(looks)} looks, {sum(not x['same'] for x in looks)} with a difference")
    report(results, check)
    save()
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def report(results, check):
    """The numbers of the text and the predictions."""
    runs = results["runs"]
    of = lambda name: [r for r in runs if r["name"] == name]
    end = lambda name, part, k: np.array([r["end"][part][k] for r in of(name)])           # k: pay, right, calls, share with a call
    pay = lambda name: np.array([r["end"]["pay"] for r in of(name)])
    show = lambda v: np.round(np.asarray(v, float), 3).tolist()
    for part in ("short", "long"):
        print(f"      after the lessons, {part}: {show([w[part] for w in results['before']])}")
    for name in FAULTS:
        print(f"      {name:12s} pay {show(pay(name))}" + "".join(f"; {part}: pay {show(end(name, part, 0))}, right {show(end(name, part, 1))}, calls {show(end(name, part, 2))}, asked {show(end(name, part, 3))}" for part in ("short", "long")))
    less = pay("right") - pay("tool learned")
    n = len(less)
    room = {1: math.nan, 10: 2.262}[n] * less.std(ddof=min(1, n - 1)) / math.sqrt(n)
    print(f"      right minus tool learned {show(less)}, average {less.mean():.3f} +- {room:.3f}")
    if smoke:
        check("correctness", "text", True, "not in the smoke run")
        return
    part = lambda name, sums, k: end(name, sums, k).mean()
    before = lambda sums, k: np.mean([w[sums][k] for w in results["before"]])
    pairs = less.reshape(2, 5).mean(0)
    slopes, rounds = results["slopes"], lambda name: np.array([r["curve"] for r in of(name)])
    # (values, numbers typed in the text, tolerance). A graphics card does not repeat a training exactly
    TEXT = {"best": ([*s.best(0.0)[1:], 1 - s.PRICE / (1 - s.FAILS), (1 + s.best(0.0)[-1]) / 2, 1 - s.FAILS ** 3], [0.55, 0.6875, 0.722, 0.73, 0.86, 0.98], 0.005), "failing tool": (s.best(0.0, 0.2, 0.6)[1:], [0.2, 0.32, 0.392], 1e-9),
            "slopes": ([slopes[str(a) if str(a) in slopes else a][k][0] for a in (0.0, 0.6, 0.95) for k in ("whole", "cut", "every turn")], [0.18, -0.06, 0.45, 0.03, -0.23, 0.34, -0.05, -0.33, 0.27], 0.005),
            "wrong by": (min(v for k, v in results["gradient"].items() if not k.startswith("right")), 0.60, 0.005), "lessons": ([before("short", 0), before("long", 0), np.mean([w["pay"] for w in results["before"]]), before("short", 3), before("long", 3)], [0.63, 0.31, 0.47, 0.5, 0.5], 0.02),
            "after": ([part("right", "short", 0), part("right", "long", 0), pay("right").mean(), pay("right").mean() / ((1 + s.best(0.0)[-1]) / 2), part("right", "long", 1)], [0.98, 0.67, 0.83, 0.96, 0.91], 0.012),
            "faults asked": ([part(n, sums, 3) for n in ("right", "cut", "every turn", "tool learned") for sums in ("short", "long")], [0.005, 0.997, 0, 0.001, 0.999, 1, 0.12, 0.99], 0.01), "faults pay": ([pay(n).mean() for n in ("right", "cut", "every turn", "tool learned")], [0.83, 0.50, 0.69, 0.79], 0.0055),
            "gone in ten rounds": (rounds("cut")[:, 10, 1, 3].max() < 0.02, True, 0), "calls at first": (rounds("right")[:, 0, 0, 2].mean(), 0.5, 0.1), "highest without writer 2": (rounds("right")[[0, 1, 3, 4, 5, 6, 8, 9], :, 0, 2].max(1).mean(), 1.0, 0.1), "writer 2": (rounds("right")[[2, 7], :, 0, 2].max(1).max() < 0.7, True, 0),
            "pairs": ([less.mean(), room, less.std(ddof=1), less[3], less[8], 2.776 * pairs.std(ddof=1) / math.sqrt(5)], [0.037, 0.021, 0.029, 0.097, 0.085, 0.038], 0.0006), "the others": (np.delete(less, [3, 8]).max() < 0.04 and less.min() > 0, True, 0), "writer 3": (end("tool learned", "short", 3)[[3, 8]].mean(), 0.5, 0.1)}
    if results.get("breakdowns"):
        old, new = (np.array([w[when] for w in results["breakdowns"]]) for when in ("before", "after"))
        TEXT["breakdowns"] = ([*(new[:, k, 1].sum() / new[:, k, 0].sum() for k in range(3)), *(new[:, k, 3].sum() / new[:, k, 2].sum() for k in range(2))], [0.996, 0.994, 0.005, 0.99, 0.84], 0.0055)
        TEXT["after two breakdowns"] = ([old[:, 2, 3].sum(), old[:, 2, 2].sum(), 1 / (0.5 ** 3 * s.FAILS ** 2 * (1 - s.FAILS))], [4, 111, 170], 1)
    differ = {k: v for k, (v, want, room) in TEXT.items() if np.abs(np.array(v, float) - want).max() > room}
    check("correctness", "text", not differ, str(differ or f"{len(TEXT)} entries agree"))
    check("prediction", "P1", end("right", "short", 2).max() < 0.1 and end("right", "long", 3).min() >= 0.95, f"calls short {show(end('right', 'short', 2))}, asked long {show(end('right', 'long', 3))}")
    check("prediction", "P2", 0.75 <= pay("right").mean() <= (1 + s.best(0.0)[-1]) / 2, f"{show(pay('right'))}, average {pay('right').mean():.3f}")
    check("prediction", "P3", end("cut", "long", 3).max() < 0.02, f"{show(end('cut', 'long', 3))}")
    check("prediction", "P4", end("every turn", "short", 3).min() > 0.95 and (pay("every turn") < pay("right")[:5]).all(), f"asked short {show(end('every turn', 'short', 3))}, pay {show(pay('every turn'))} against {show(pay('right')[:5])}")
    check("prediction", "P5", less.mean() - room > 0, f"{show(less)}, average {less.mean():.3f} +- {room:.3f}")
    check("prediction", "P6", max(end("dear", "short", 3).max(), end("dear", "long", 3).max()) < 0.02, f"short {show(end('dear', 'short', 3))}, long {show(end('dear', 'long', 3))}")
    rise = np.array([[c[0][2] for c in r["curve"]] for r in of("right")])
    if results.get("breakdowns"):
        old, new = (np.array([w[when] for w in results["breakdowns"]]) for when in ("before", "after"))
        copied = lambda table, k: table[:, k, 3] / np.maximum(1, table[:, k, 2])
        print(f"      copied right after 0, 1, 2 breakdowns: before {[show(copied(old, k)) for k in range(3)]}, after {[show(copied(new, k)) for k in range(3)]}; calls again {[show(new[:, k, 1] / new[:, k, 0]) for k in range(3)]}")
        check("prediction", "P8", (new[:, 2, 1] / new[:, 2, 0]).max() < 0.10 and copied(old, 2).max() < 0.20 and copied(old, 0).min() > 0.95, f"third call {new[:, 2, :2].tolist()}, copies after two breakdowns {old[:, 2, 2:].tolist()}, at once {show(copied(old, 0))}")
    check("prediction", "P7", rise.max(1).min() >= 0.8 and (rise[:, -1] < 0.5 * rise.max(1)).all(), f"first {show(rise[:, 0])}, highest {show(rise.max(1))}, last {show(rise[:, -1])}")


if __name__ == "__main__":
    main()
