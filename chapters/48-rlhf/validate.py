"""Checks of chapter 48.   python validate.py [--smoke]

The full run improves five writers with five judges and six settings of beta, in two processes. It needs a graphics card. On a machine with many other jobs it took 19 minutes.

correctness  must pass; compared with answers that scratch.py did not produce
  hand       the exact solution for the five answers of the pupils: 0.4 e^(2/beta) against 0.6, typed from a hand calculation; and the list with a mistake of the judge
  optimum    30 random lists of answers: the formula against a numerical search over the policy (LBFGS), and the identity objective = beta ln Z - beta D(q, best) for random policies q
  gradient   the slopes of the objective for a softmax list by numerical derivative, against the average of slope of ln q times (r - beta ln(q/p)), the form that the program uses
  credit     the advantages of the example with four tokens, typed from a hand calculation; with lam = 1 they are the sum of the later pay minus the critic's value; another random table against the double sum of the definition
  clip       the four cases of the clipped gain and their derivatives, by hand
  pay        what collect pays to the tokens, against a loop over single tokens that reads the probabilities one place at a time; the sum over an answer is score - beta x (log-probability now - before), and only the full stop gets the score
  sampling   reweigh() with the raters' own taste as reward against P e^(2/beta) / (P e^(2/beta) + 1 - P), where P is the share of right answers in the same sample
  bound      no trained writer gets more of the objective than the exact solution allows (3 standard errors). A first version took beta ln Z from 2000 answers of the reference alone,
             and one writer in fifteen was above it. The cause, found by a test with beta 0.01: the writer had found mistakes of the judge that do not occur among these answers.
             Now the answers of the trained writer are counted too, each with its probability under both (balanced importance sampling, still right on average)
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here, those of trained writers within the tolerance given there
prediction   written down on 2026-12-29 before the full run. Known from pilot runs of 100 to 120 rounds with one seed: writer 0 with beta 0, 0.03, 0.1, 0.2, 0.5 and 1,
             writer 1 with 0 and 0.1, writer 2 with 0.003. Nothing was known about beta 0.001, about writers 3 and 4, or about the scatter between writers.
             In the pilots the share of right answers with beta 0.1 lay between 0.986 and 0.998. With five writers and a scatter of 5 points a difference of about 6 points can be seen, the predicted ones are larger
  P1         beta 0: for every writer some round has more than 70 % right answers, the last ten rounds have fewer than 20 %, and their score is higher than in the best round
  P2         beta 0.1: at least 95 % right answers for every writer
  P3         beta 0.001 ends below 50 % right for every writer, beta 0.01 above 90 %. The reason is the break-even beta, (difference of scores) / (difference of distances) between the end with beta 0 and the end with beta 0.1.
             It was 0.0046 and 0.0024 for the two pilot writers. A first full run stopped with a programming error after writer 0. It already spoke against P3
             (0.73 with beta 0.01). P3 stays as it was written
  P4         PPO gets at least 80 % of the possible gain of the objective for beta 1, 0.3 and 0.1 (averages of five)
  P5         stopping in time does not replace the penalty: the best round without penalty, chosen by somebody who knows the truth, is at least 10 points worse on average than the end with beta 0.1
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
text, preferences = s.text, s.preferences
BETAS = [0, 0.1, 1] if smoke else [0, 0.001, 0.01, 0.1, 0.3, 1]
SEEDS, ROUNDS, EXACT = (1, 4, [1]) if smoke else (5, 100, [1, 0.3, 0.1])
device = "cuda" if torch.cuda.is_available() else "cpu"


def judge_of(seed):
    """The judge that belongs to this writer: 30000 pairs of its own answers, compared by careful raters. The one of writer 0 comes from chapter 47."""
    if seed == 0:
        return preferences.load_judge(device)
    torch.manual_seed(4800 + seed)
    rng, writer, data = np.random.default_rng(4800 + seed), text.load(seed, device), [[], [], []]
    count = 500 if smoke else 30_000
    while len(data[0]) < count:
        for whole, part in zip(data, preferences.pairs(writer, text.problems(min(20_000, 2 * count), 3, rng))):
            whole += part
    data = [part[:count] for part in data]
    first, x, y = torch.tensor(preferences.rate(*data, rng), device=device)[:, None], preferences.texts(*data[:2]).to(device), preferences.texts(data[0], data[2]).to(device)
    judge = s.Judge(writer).to(device)
    preferences.train_judge(judge, x.where(first, y), y.where(first, x), 20 if smoke else 1000)
    return judge


def asked_in(ids):
    """The problems of a table of tokens."""
    return [tuple(int(n) for n in t.split("=")[0].split("+")) for t in text.decode(ids)]


def right_of(problems, ids):
    return np.array([text.is_right(q, a) for q, a in zip(problems, text.answers(ids))], float)


def grown(judge, reference, writer, problems, count, draw):
    """Score, distance and rightness of count answers to each problem, as [problems, count]."""
    asked, out = [q for q in problems for _ in range(count)], []
    for i in range(0, len(asked), 2000):
        part = asked[i:i + 2000]
        ids = text.write(writer, [text.question(q) for q in part], generator=draw)
        with torch.no_grad():
            out.append(np.stack([judge(ids).cpu().numpy(), (text.log_probs(writer, ids) - text.log_probs(reference, ids)).sum(1).cpu().numpy(), right_of(part, ids)]))
    return np.concatenate(out, 1).reshape(3, len(problems), count).astype(float)


def one_writer(seed):
    """Everything that is done with one writer and its judge."""
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.1e9 / torch.cuda.get_device_properties(0).total_memory))       # the card is shared
    begin, judge, reference = time.time(), judge_of(seed), text.load(seed, device)
    draw, out = torch.Generator(device).manual_seed(480 + seed), {"seed": seed, "runs": [], "exact": []}
    reward = lambda problems, ids: judge(ids)
    test = text.problems(200 if smoke else 2000, 3, np.random.default_rng(481), test=True)
    before = grown(judge, reference, reference, test, 1, draw)
    out["start"] = {"score": before[0].mean(), "right": before[2].mean()}
    few, many, each = test[:10 if smoke else 100], 200 if smoke else 2000, 40 if smoke else 400
    ids, score, _ = s.reweigh(reference, reward, few, 1, many, draw)
    right, level = right_of([q for q in few for _ in range(many)], ids).reshape(len(few), many), score.mean(1).cpu().numpy()
    for beta in BETAS:
        writer, curve, seen = text.load(seed, device), [], []

        def watch(now, data):
            problems = asked_in(data["ids"])
            curve.append([data["score"].mean().item(), right_of(problems, data["ids"]).mean(), data["distance"].mean().item()])
            seen.append([text.question(q) + a for q, a in zip(problems[:3], text.answers(data["ids"][:3]))])
        s.train(writer, reward, beta, ROUNDS, judge, questions=64 if smoke else 512, seed=seed, watch=watch)
        after = grown(judge, reference, writer, test, 1, draw)
        run = {"beta": beta, "curve": np.round(curve, 4).tolist(), "score": after[0].mean() - before[0].mean(), "distance": after[1].mean(), "right": after[2].mean(), "seen": seen if beta in (0, 0.1) else [],
               "written": text.answers(text.write(writer, [text.question(q) for q in test[:8]], generator=draw))}
        if beta in EXACT:
            z = grown(judge, reference, writer, few, each, draw)
            with torch.no_grad():
                moved = torch.cat([(text.log_probs(writer, part) - text.log_probs(reference, part)).sum(1) for part in ids.split(2000)]).view(len(few), many).double().cpu().numpy()
            both = [np.concatenate(x, 1) for x in ((score.double().cpu().numpy(), z[0]), (moved, z[1]), (right, z[2]))]           # answers of the reference, then of the writer
            top = both[0].max(1, keepdims=True)
            weight = np.exp((both[0] - top) / beta) / (many + each * np.exp(both[1]))                                             # adds up to Z on average
            total = weight.sum(1, keepdims=True)
            noise = (many * weight[:, :many].var(1, ddof=1) + each * weight[:, many:].var(1, ddof=1)) / total[:, 0] ** 2
            best, share = beta * np.log(total[:, 0]) + top[:, 0], weight / total
            alone = beta * np.log(np.exp((score.double().cpu().numpy() - top) / beta).mean(1)) + top[:, 0]
            out["exact"].append({"beta": beta, "room": (best - level).mean(), "right": (share * both[2]).sum(1).mean(), "score": ((share * both[0]).sum(1) - level).mean(),
                                 "distance": (((share * both[0]).sum(1) - best) / beta).mean(), "effective": (1 / (share ** 2).sum(1)).min(), "error": beta * math.sqrt(noise.mean() / len(few)), "alone": (alone - level).mean()})
            got = (z[0] - beta * z[1]).mean(1) - level
            run |= {"gain": got.mean(), "gain error": math.sqrt((z[0] - beta * z[1]).var(1, ddof=1).mean() / each / len(few)), "few right": z[2].mean(), "few distance": z[1].mean()}
        out["runs"].append(run)
        print(f"      writer {seed}, beta {beta}: right {run['right']:.3f}, score {run['score']:+.2f}, distance {run['distance']:.2f}; best round {max(c[1] for c in curve):.3f}; {time.time() - begin:.0f} s   {run['written'][:3]}", flush=True)
    out["test"] = [list(q) for q in test[:8]]
    return out


def main():
    torch.set_num_threads(1)
    results = {"checks": []}

    def check(kind, name, ok, detail):
        results["checks"].append({"id": f"48-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)

    rng = np.random.default_rng(48)
    # ------------------------------------------------------------ the exact solution
    p, r = np.array([0.50, 0.15, 0.15, 0.10, 0.10]), np.array([0.0, 2.0, 2.0, 2.0, 0.0])
    table = [[beta, float(q[1:4].sum()), float(q @ r), s.distance(q, p), s.objective(q, p, r, beta)] for beta in (4, 2, 1, 0.5, 0.25) for q in [s.improve(p, r, beta)]]
    by_hand = {4: 0.6595 / 1.2595, 2: 1.0873 / 1.6873, 1: 2.9556 / 3.5556, 0.5: 21.8393 / 22.4393, 0.25: 1192.383 / 1192.983}          # 0.4 e^(2/beta) and that plus 0.6
    q = s.improve(np.array([0.40, 0.599, 0.001]), np.array([2.0, 0.0, 6.0]), 1.0)
    mistake = [2.9556 / 3.9580, 0.599 / 3.9580, 0.4034 / 3.9580]                                                                         # e^2 = 7.38906, e^6 = 403.43
    off = max(max(abs(row[1] - by_hand[row[0]]) for row in table), np.abs(q - mistake).max())
    check("correctness", "hand", off < 1e-4 and abs(table[2][4] - math.log(3.5556)) < 1e-4, f"right answers {[round(row[1], 4) for row in table]}, by hand {[round(v, 4) for v in by_hand.values()]}; with a mistake {q.round(4).tolist()}, by hand {np.round(mistake, 4).tolist()}")
    results["table"] = table

    far, slip = 0, 0
    for _ in range(30):
        n, beta = int(rng.integers(2, 8)), float(rng.uniform(0.3, 3))
        p, r = rng.dirichlet(np.ones(n)) + 1e-3, rng.normal(0, 2, n)
        p /= p.sum()
        z, P, R = torch.zeros(n, dtype=torch.float64, requires_grad=True), torch.tensor(p), torch.tensor(r)
        search = torch.optim.LBFGS([z], max_iter=500, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")

        def loss():
            search.zero_grad()
            q = z.softmax(0)
            out = -(q * R).sum() + beta * (q * (q / P).log()).sum()
            out.backward()
            return out
        search.step(loss)
        best = s.improve(p, r, beta)
        far = max(far, np.abs(z.detach().softmax(0).numpy() - best).max())
        for _ in range(20):
            q = rng.dirichlet(np.ones(n))
            slip = max(slip, abs(s.objective(q, p, r, beta) - beta * math.log((p * np.exp(r / beta)).sum()) + beta * s.distance(q, best)))
    check("correctness", "optimum", far < 1e-5 and slip < 1e-10, f"largest difference to the search {far:.0e}, of the identity {slip:.0e}")

    n, beta = 5, 0.7
    p, r, z = rng.dirichlet(np.ones(n)), rng.normal(0, 2, n), rng.normal(0, 1, n)
    soft = lambda z: np.exp(z) / np.exp(z).sum()
    numeric = np.array([(s.objective(soft(z + h), p, r, beta) - s.objective(soft(z - h), p, r, beta)) / 2e-5 for h in 1e-5 * np.eye(n)])
    q = soft(z)
    ours = sum(q[a] * (np.eye(n)[a] - q) * (r[a] - beta * math.log(q[a] / p[a])) for a in range(n))
    check("correctness", "gradient", np.abs(numeric - ours).max() < 1e-8, f"largest difference {np.abs(numeric - ours).max():.0e}")

    # ------------------------------------------------------------ credit and PPO
    all_true = torch.ones(1, 4, dtype=torch.bool)
    pay, expected = torch.tensor([[-0.5, 0.0, 0.0, 2.0]]), torch.tensor([[1.0, 1.2, 1.5, 1.8]])
    got, whole = s.credit(pay, expected, all_true)[0].numpy(), s.credit(pay, expected, all_true, 1.0)[0].numpy()
    pay, expected = rng.normal(0, 1, (6, 9)), rng.normal(0, 1, (6, 9))
    lengths = rng.integers(1, 10, 6)
    chosen = np.arange(9)[None] < lengths[:, None]
    slow = np.zeros((6, 9))
    for i, T in enumerate(lengths):
        for t in range(T):
            slow[i, t] = sum(0.95 ** (k - t) * (pay[i, k] + (expected[i, k + 1] if k + 1 < T else 0) - expected[i, k]) for k in range(t, T))
    fast = s.credit(torch.tensor(pay * chosen), torch.tensor(expected * chosen), torch.tensor(chosen)).numpy()
    check("correctness", "credit", np.abs(got - [0.427225, 0.7655, 0.49, 0.2]).max() < 1e-4 and np.abs(whole - [0.5, 0.8, 0.5, 0.2]).max() < 1e-6 and np.abs(fast - slow).max() < 1e-12,
          f"example {got.round(4).tolist()}, by hand 0.4272, 0.7655, 0.49, 0.2; with lam 1 {whole.round(4).tolist()}, by hand 0.5, 0.8, 0.5, 0.2; random table {np.abs(fast - slow).max():.0e}")
    cases = []
    for ratio, gain, want, slope in ((1.3, 1.0, 1.2, 0.0), (0.7, 1.0, 0.7, 1.0), (1.3, -1.0, -1.3, -1.0), (0.7, -1.0, -0.8, 0.0), (1.1, 2.0, 2.2, 2.0)):
        new = torch.tensor([ratio], dtype=torch.float64).log().requires_grad_()
        value = -s.ppo_loss(new, torch.zeros(1, dtype=torch.float64), torch.tensor([gain], dtype=torch.float64))
        value.backward()
        cases.append(max(abs(value.item() - want), abs(new.grad.item() / ratio - slope)))                                              # d/d ratio = (d/d ln ratio) / ratio
    check("correctness", "clip", max(cases) < 1e-12, f"five cases, largest difference {max(cases):.0e}")

    writer, reference, judge = text.load(1), text.load(0), preferences.load_judge()
    problems = text.problems(6, 3, rng) + text.problems(3, 2, rng)
    caught = {}
    keep, s.credit = s.credit, lambda pay, *more, **kw: caught.setdefault("pay", pay) * 0 + keep(pay, *more, **kw)
    data = s.collect(writer, reference, judge, lambda problems, ids: judge(ids), problems, 0.5, torch.Generator().manual_seed(1))
    s.credit = keep
    worst = 0
    for row, ids in enumerate(data["ids"]):
        start, end = ids.tolist().index(text.EQUALS) + 1, int((ids != text.PAD).sum())
        for t in range(1, 40):
            if start <= t < end:
                new, first = (m(ids[None, :t])[0, -1].double().log_softmax(-1)[ids[t]].item() for m in (writer, reference))
                want = -0.5 * (new - first) + (judge(ids[None, :end]).item() if t == end - 1 else 0)
            else:
                want = 0
            worst = max(worst, abs(caught["pay"][row, t - 1].item() - want))
    total = data["score"] - 0.5 * data["distance"]
    check("correctness", "pay", worst < 1e-4 and (caught["pay"].sum(1) - total).abs().max() < 1e-4, f"nine answers, largest difference for a token {worst:.0e}, for an answer {(caught['pay'].sum(1) - total).abs().max().item():.0e}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    # ------------------------------------------------------------ the writers
    few, count = text.problems(4 if smoke else 20, 3, rng, test=True), 500
    ids, score, weight = s.reweigh(text.load(0, device), lambda problems, ids: torch.tensor(2 * right_of(problems, ids), device=device), few, 0.7, count, torch.Generator(device).manual_seed(3))
    share = score.mean(1).cpu().numpy() / 2
    theory = share * math.exp(2 / 0.7) / (share * math.exp(2 / 0.7) + 1 - share)
    miss = np.abs((weight * score / 2).sum(1).cpu().numpy() - theory).max()
    check("correctness", "sampling", miss < 1e-5, f"{len(few)} problems, largest difference {miss:.0e}")

    if device == "cuda":
        torch.cuda.empty_cache()                                 # three processes share 3 GB
    begin = time.time()
    if smoke:
        found = [one_writer(0), one_writer(1)]                   # writer 1 trains a judge of its own
    else:
        with torch.multiprocessing.get_context("spawn").Pool(2) as pool:
            found = pool.map(one_writer, range(SEEDS), chunksize=1)
    print(f"      all writers: {time.time() - begin:.0f} s")
    results["writers"] = found
    run = lambda w, beta: next(x for x in w["runs"] if x["beta"] == beta)
    over = [(run(w, e["beta"])["gain"] - e["room"]) / math.hypot(run(w, e["beta"])["gain error"], e["error"]) for w in found for e in w["exact"]]
    check("correctness", "bound", max(over) < 3, f"gain minus possible gain, in standard errors: {np.round(over, 1).tolist()}")
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1, default=float) + "\n")
    report(results, check, found, run)
    (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, indent=1, default=float) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def report(results, check, found, run):
    """The numbers of the text and the predictions."""
    TEXT = {}
    if not smoke:                                                # (values, numbers typed in the text, tolerance). A graphics card does not repeat a training exactly
        mean = lambda b, k: float(np.mean([run(w, b)[k] for w in found]))
        exact = lambda b, k: float(np.mean([e[k] for w in found for e in w["exact"] if e["beta"] == b]))
        TEXT = {"exact": ([v for row in results["table"] for v in row[1:]], [0.524, 1.05, 0.03, 0.92, 0.644, 1.29, 0.12, 1.05, 0.831, 1.66, 0.39, 1.27, 0.973, 1.95, 0.78, 1.56, 0.9995, 2.00, 0.91, 1.77], 0.0051),
                "before": (np.mean([w["start"]["right"] for w in found]), 0.6, 0.03),
                "goal": ([v for b in EXACT for v in (exact(b, "room"), mean(b, "gain"))], [0.26, 0.24, 0.57, 0.53, 0.74, 0.71], 0.03),
                "goal right": ([v for b in EXACT for v in (exact(b, "right"), mean(b, "few right"))], [0.85, 0.83, 0.98, 0.98, 0.997, 0.996], 0.03),
                "left": ([(exact(b, "room") - mean(b, "gain")) / b for b in EXACT], [0.02, 0.12, 0.25], 0.1),
                "peak": (np.mean([max(c[1] for c in run(w, 0)["curve"]) for w in found]), 0.78, 0.04),
                "score": ([mean(0, "score"), mean(0.1, "score")], [1.00, 0.83], 0.12),
                "held": (mean(0.1, "right"), 0.995, 0.03)}
    differ = {k: v for k, (v, want, room) in TEXT.items() if np.abs(np.array(v) - want).max() > room}
    check("correctness", "text", not differ, str(differ or f"{len(TEXT)} entries agree"))

    end = lambda x, k, n=1 if smoke else 10: float(np.mean([c[k] for c in x["curve"][-n:]]))
    free, held = [run(w, 0) for w in found], [run(w, 0.1) for w in found]
    top = [max(range(len(x["curve"])), key=lambda i: x["curve"][i][1]) for x in free]
    peak = [x["curve"][i][1] for x, i in zip(free, top)]
    results["peaks"] = [[i, *x["curve"][i], end(x, 0), end(x, 1), end(x, 2)] for x, i in zip(free, top)]
    check("prediction", "P1", all(p > 0.7 and end(x, 1) < 0.2 and end(x, 0) > x["curve"][i][0] for x, i, p in zip(free, top, peak)),
          f"best rounds {top} with {np.round(peak, 3).tolist()} right, last rounds {[round(end(x, 1), 3) for x in free]}; score {[round(x['curve'][i][0] - x['curve'][0][0], 2) for x, i in zip(free, top)]} and then {[round(end(x, 0) - x['curve'][0][0], 2) for x in free]}")
    check("prediction", "P2", min(x["right"] for x in held) >= 0.95, f"{[round(x['right'], 3) for x in held]}")
    even = [(a["score"] - b["score"]) / (a["distance"] - b["distance"]) for a, b in zip(free, held)]
    results["even"] = even
    if not smoke:
        ends = {beta: [run(w, beta)["right"] for w in found] for beta in BETAS}
        check("prediction", "P3", max(ends[0.001]) < 0.5 and min(ends[0.01]) > 0.9, f"right answers with 0.001 {np.round(ends[0.001], 3).tolist()}, with 0.01 {np.round(ends[0.01], 3).tolist()}; break-even {np.round(even, 4).tolist()}")
        print("      right answers by beta:", {b: (round(float(np.mean(v)), 3), np.round(v, 3).tolist()) for b, v in ends.items()})
        goal = lambda w, beta, of: run(w, of)["score"] - beta * run(w, of)["distance"]
        results["prefers"] = [[goal(w, 0.01, 0.01), goal(w, 0.01, 0.1)] for w in found]
        print("      goal with beta 0.01 for the policy trained with 0.01 and for the one trained with 0.1:", np.round(results["prefers"], 3).tolist())
    share = {e["beta"]: float(np.mean([run(w, e["beta"])["gain"] / next(x for x in w["exact"] if x["beta"] == e["beta"])["room"] for w in found])) for e in found[0]["exact"]}
    left = {b: float(np.mean([(next(x for x in w["exact"] if x["beta"] == b)["room"] - run(w, b)["gain"]) / b for w in found])) for b in share}
    results["share"], results["left"] = share, left
    check("prediction", "P4", min(share.values()) >= 0.8, f"share of the possible gain {({b: round(v, 3) for b, v in share.items()})}, distance to the exact solution in nats {({b: round(v, 3) for b, v in left.items()})}")
    check("prediction", "P5", np.mean([b["right"] - p for b, p in zip(held, peak)]) >= 0.1, f"best rounds {np.round(peak, 3).tolist()}, with the penalty {[round(b['right'], 3) for b in held]}")


if __name__ == "__main__":
    main()
