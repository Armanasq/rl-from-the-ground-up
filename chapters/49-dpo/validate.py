"""Checks of chapter 49.   python validate.py [--smoke]

The full run trains five writers in seven ways each, in two processes. It needs a graphics card, and results.json of chapter 48 for the comparison with PPO. On a machine with many other jobs it took 20 minutes.

correctness  must pass; compared with answers that scratch.py did not produce
  hand       loss and force of one pair for five gaps, typed from a hand calculation
  list       the policy fitted to pairs against the exact solution of chapter 48 worked out by hand (0.5, 0.15 e^2 ... divided by 3.5556), for two values of beta; pairs drawn from the reference and pairs drawn evenly
  sure       two answers: the gap must end at ln(q / (1 - q)) / beta with DPO and at (2q - 1) / (2 beta) with IPO, where q is the share of wins; a pair that is always won has no end with DPO and the share 1 / (1 + e^(-1/2)) with IPO
  open       the model with one weight against a second calculation with automatic slopes, its shares at -1 by hand; two policies that differ only in an answer that nobody compared have the same loss
  writer     the logarithm of the probability of whole answers against a loop over single tokens; the loss against that loop; at the first step every gap is 0
  taste      the best share of right answers P e^(2/beta) / (P e^(2/beta) + 1 - P) and the best goal beta ln(P e^(2/beta) + 1 - P) against sums over the weighted answers of the reference
  bound      no trained writer has a goal above the best one (3 standard errors)
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here, those of trained writers within the tolerance given there
prediction   written down on 2026-12-29 before the full run. Known from pilot runs with writer 0 only: all three values of beta, pairs collected once and in rounds, IPO, and a step size five times as small.
             There DPO with beta 0.1 and pairs collected once ended at 31 % right answers, in rounds at 99 %. Nothing was known about the other four writers.
             The goal of two runs differs by about 0.05 between writers (chapter 48), so with five writers a difference of about 0.07 can be seen
  P1         beta 0.1, pairs collected once: every writer ends with fewer right answers than before the training, and the preferred answers of new pairs lose more than 2 in ln on average
  P2         beta 0.1, pairs collected in six rounds, the same number in total: more than 95 % right for every writer
  P3         beta 1, pairs collected once: the goal, right answers and penalty together, ends below that of the untrained writer for every writer
  P4         in rounds, DPO gets at least 60 % of the possible gain for each beta (averages of five)
  P5         in rounds, DPO is within 0.15 of the goal that PPO reached in chapter 48 for each beta, and PPO is ahead with beta 0.1 (averages of five)
  P6         IPO with beta 0.1 and pairs collected once keeps more right answers than DPO for every writer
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
BETAS = [0.1] if smoke else [1, 0.3, 0.1]
SEEDS, PAIRS, ROUNDS, STEPS = (1, 240, 2, 10) if smoke else (5, 30_000, 6, 200)
device = "cuda" if torch.cuda.is_available() else "cpu"


def right_of(problems, answers):
    return np.array([text.is_right(q, a) for q, a in zip(problems, answers)], float)


def written(writer, problems, draw):
    """One answer to each problem, as tokens."""
    return torch.cat([text.write(writer, [text.question(q) for q in problems[i:i + 2000]], generator=draw) for i in range(0, len(problems), 2000)])


def one_writer(seed):
    """Everything that is done with one writer."""
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.1e9 / torch.cuda.get_device_properties(0).total_memory))       # the card is shared
    begin, reference, draw, rng = time.time(), text.load(seed, device), torch.Generator(device).manual_seed(490 + seed), np.random.default_rng(4900 + seed)
    torch.manual_seed(4900 + seed)
    test = text.problems(200 if smoke else 2000, 3, np.random.default_rng(481), test=True)                                    # the sums of chapter 48
    each = 20 if smoke else 100
    often = right_of([q for q in test for _ in range(each)], text.answers(written(reference, [q for q in test for _ in range(each)], draw))).reshape(len(test), each)
    P = often.mean(1)
    out = {"seed": seed, "before": P.mean(), "runs": [], "best": []}
    for beta in BETAS:                                                                                                         # raters give 2 points for a right answer, so there is a formula
        e = math.exp(2 / beta)
        weight = np.exp((2 * often - 2) / beta)
        right, goal = P * e / (P * e + 1 - P), beta * np.log(P * e + 1 - P)
        slow = np.abs((weight * often).sum(1) / weight.sum(1) - right).max(), np.abs(2 + beta * np.log(weight.mean(1)) - goal).max()
        out["best"].append({"beta": beta, "right": right.mean(), "goal": goal.mean(), "distance": ((2 * right - goal) / beta).mean(), "error": goal.std() / math.sqrt(len(test)), "slow": max(slow)})
    pairs, new = s.ask_raters(reference, PAIRS, rng, device=device), s.ask_raters(reference, 200 if smoke else 1000, rng, test=True, device=device)
    first = [s.log_prob_all(reference, x) for x in new]
    asked = [tuple(int(n) for n in t.split("=")[0].split("+")) for t in text.decode(new[0])]
    out["preferred right"] = right_of(asked, text.answers(new[0])).mean()
    first_kind = {"right": right_of(asked, text.answers(new[0]))}
    out["mixed"] = np.mean(first_kind["right"] != right_of(asked, text.answers(new[1])))                                       # a right answer against a wrong one

    def look(writer, sums):
        """What the writer writes now, and how the probabilities of answers to new pairs have moved."""
        ids = written(writer, sums, draw)
        answers = text.answers(ids)
        moved = [(s.log_prob_all(writer, x) - f).cpu().numpy() for x, f in zip(new, first)]
        goal = 2 * right_of(sums, answers) - beta * (s.log_prob_all(writer, ids) - s.log_prob_all(reference, ids)).cpu().numpy()
        return {"right": right_of(sums, answers).mean(), "distance": (s.log_prob_all(writer, ids) - s.log_prob_all(reference, ids)).mean().item(), "goal": goal.mean(), "error": goal.std() / math.sqrt(len(sums)),
                "strange": np.mean([a not in text.pupils(*q) for q, a in zip(sums, answers)]), "better": moved[0].mean(), "worse": moved[1].mean(), "falls": (moved[0] < 0).mean(),
                "loss": s.dpo_loss(torch.tensor(moved[0] - moved[1]), beta).mean().item(), "better right": moved[0][first_kind["right"] > 0].mean()}, answers, moved

    for way, betas in (("once", BETAS), ("rounds", BETAS), ("ipo", BETAS[-1:])):
        for beta in betas:
            writer, curve = text.load(seed, device), []

            def watch(now):
                """now counts steps when the pairs were collected once, and rounds otherwise."""
                if way == "rounds" or now % STEPS == 0:
                    curve.append(look(writer, test[:len(test) // 2])[0])
            if way == "rounds":
                watch(0)
                s.train_in_rounds(writer, lambda writer: s.ask_raters(writer, PAIRS // ROUNDS, rng, device=device), beta, ROUNDS, STEPS, watch=watch)
            else:
                s.train(writer, *pairs, beta, ROUNDS * STEPS, loss=s.ipo_loss if way == "ipo" else s.dpo_loss, seed=seed, watch=watch)
            end, answers, _ = look(writer, test)
            out["runs"].append({"way": way, "beta": beta, "curve": curve, "written": answers[:8], **end})
            print(f"      writer {seed}, {way}, beta {beta}: right {end['right']:.3f}, distance {end['distance']:.2f}, goal {end['goal']:.3f}, strange {end['strange']:.3f}, preferred {end['better']:+.2f} (falls {end['falls']:.2f}), others {end['worse']:+.2f}; {time.time() - begin:.0f} s   {answers[:3]}", flush=True)
    out["test"] = [list(q) for q in test[:8]]
    return out


def main():
    torch.set_num_threads(1)
    results = {"checks": []}

    def check(kind, name, ok, detail):
        results["checks"].append({"id": f"49-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)

    rng = np.random.default_rng(49)
    ln = math.log
    # ------------------------------------------------------------ one pair
    gaps = torch.tensor([-2.0, 0.0, ln(3), 3.0, 6.0], dtype=torch.float64, requires_grad=True)
    loss = s.dpo_loss(gaps, 1.0)
    loss.sum().backward()
    want = [[2.126928, 0.693147, 0.287682, 0.048587, 0.002476], [0.880797, 0.5, 0.25, 0.047426, 0.002473]]                     # ln(1 + e^2), ln 2, ln(4/3), ln(1 + e^-3), ln(1 + e^-6); 1 / (1 + e^gap)
    off = max(np.abs(loss.detach().numpy() - want[0]).max(), np.abs(-gaps.grad.numpy() - want[1]).max())
    check("correctness", "hand", off < 2e-6, f"loss {loss.detach().numpy().round(3).tolist()}, force {(-gaps.grad.numpy()).round(3).tolist()}")

    # ------------------------------------------------------------ lists of answers
    p, r = np.array([0.50, 0.15, 0.15, 0.10, 0.10]), np.array([0.0, 2.0, 2.0, 2.0, 0.0])
    prefer = 1 / (1 + np.exp(r[None] - r[:, None]))

    def outcomes(often):
        """How frequent each pair with its outcome is, when two answers are drawn independently from often."""
        share = often[:, None] * often[None] * prefer
        np.fill_diagonal(share, 0)
        return share / share.sum()
    typed = {1.0: [0.5 / 3.5556, 1.10836 / 3.5556, 1.10836 / 3.5556, 0.738906 / 3.5556, 0.1 / 3.5556], 0.5: [0.5 / 22.4393, 8.18972 / 22.4393, 8.18972 / 22.4393, 5.45982 / 22.4393, 0.1 / 22.4393]}
    found = {beta: [s.fit_list(p, outcomes(often), beta) for often in ((p,) if smoke else (p, np.ones(5) / 5))] for beta in typed}
    off = max(np.abs(q - typed[beta]).max() for beta in typed for q in found[beta])
    results["list"] = {beta: found[beta][0].tolist() for beta in typed}
    check("correctness", "list", off < 2e-4, f"largest difference between the policy fitted to pairs and the formula of chapter 48, worked out by hand: {off:.0e}")

    worst = []
    for share, beta in ((0.75, 1.0), (0.9, 0.5)):
        table = np.array([[0, share], [1 - share, 0]])
        for loss, gap in ((s.dpo_loss, ln(share / (1 - share)) / beta), (s.ipo_loss, (2 * share - 1) / (2 * beta))):
            q = s.fit_list(np.array([0.3, 0.7]), table, beta, loss)
            worst.append(abs(ln(q[0] / 0.3) - ln(q[1] / 0.7) - gap))
    always = np.array([[0.0, 1.0], [0.0, 0.0]])
    sure = [s.fit_list(np.array([0.5, 0.5]), always, 1.0, loss, steps)[0] for loss in (s.dpo_loss, s.ipo_loss) for steps in (300, 3000)]
    results["always"] = sure
    check("correctness", "sure", max(worst) < 1e-3 and sure[0] < sure[1] and sure[1] > 0.999 and abs(sure[3] - 0.622459) < 1e-4,                              # 1 / (1 + e^(-1/2))
          f"gaps of two answers, largest difference {max(worst):.0e}; a pair that is always won, DPO after 300 and 3000 steps {np.round(sure[:2], 4).tolist()}, IPO {np.round(sure[2:], 4).tolist()}, by hand 0.6225")

    # ------------------------------------------------------------ what the loss does not say
    one = lambda t: np.exp([t, 2 * t, 0]) / np.exp([t, 2 * t, 0]).sum()                                                          # "No." has the number t, "Never!" 2t, "Yes." 0
    t = 0.0
    for _ in range(40):
        t -= 0.5 / (1 + math.exp(-t))                                                                                            # the gap is -t
    results["one weight"] = [one(t).tolist(), math.log1p(math.exp(t)), one(-1.0).tolist()]
    z = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    for _ in range(40):
        numbers = torch.stack([z[0], 2 * z[0], 0 * z[0]]).log_softmax(0)
        slope, = torch.autograd.grad(s.dpo_loss(numbers[0] - numbers[1], 1.0), z)
        z = (z - 0.5 * slope).detach().requires_grad_()
    same = [np.array([0.6, 0.3, 0.1]), np.array([0.06, 0.03, 0.91])]
    losses = [s.dpo_loss(torch.tensor(ln(q[0] / 0.4) - ln(q[1] / 0.4)), 1.0).item() for q in same]
    check("correctness", "open", abs(z.item() - t) < 1e-12 and np.abs(one(-1.0) - [0.244728, 0.090031, 0.665241]).max() < 1e-5 and abs(losses[0] - losses[1]) < 1e-12 and one(t)[0] < 1 / 3,
          f"40 steps with one weight: shares {one(t).round(3).tolist()}, loss {math.log1p(math.exp(t)):.3f}; two policies with the shares 0.1 and 0.91 for the answer that nobody compared have the losses {np.round(losses, 6).tolist()}")

    # ------------------------------------------------------------ the writer
    writer, reference = text.load(1), text.load(0)
    questions = [text.question(q) for q in text.problems(6, 3, rng)]
    better, worse = (text.write(text.load(0), questions, generator=torch.Generator().manual_seed(k)) for k in (1, 2))

    def slow(model, ids):
        """The logarithm of the probability of the answers, one place at a time."""
        out = []
        for row in ids:
            start, end = row.tolist().index(text.EQUALS) + 1, int((row != text.PAD).sum())
            out.append(sum(model(row[None, :k])[0, -1].double().log_softmax(-1)[row[k]].item() for k in range(start, end)))
        return np.array(out)
    with torch.no_grad():
        off = np.abs(s.log_prob(writer, better).numpy() - slow(writer, better)).max()
        gap = slow(writer, better) - slow(reference, better) - slow(writer, worse) + slow(reference, worse)
        ours = s.dpo_loss(s.log_prob(writer, better) - s.log_prob(reference, better) - s.log_prob(writer, worse) + s.log_prob(reference, worse), 0.5).numpy()
    by_loop = np.log1p(np.exp(-0.5 * np.clip(gap, -50, 50)))
    seen = []
    keep = s.dpo_loss
    s.train(text.load(0), better, worse, 0.5, 2, loss=lambda gap, beta: seen.append(gap.detach().abs().max().item()) or keep(gap, beta), batch=8)
    check("correctness", "writer", off < 1e-4 and np.abs(ours - by_loop).max() < 1e-4 and seen[0] < 1e-4 and seen[1] > 1e-3, f"six answers, largest difference of the logarithms {off:.0e}, of the losses {np.abs(ours - by_loop).max():.0e}; largest gap at the first step {seen[0]:.0e}, at the second {seen[1]:.3f}")
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")

    begin = time.time()
    if smoke:
        found = [one_writer(0)]
    else:
        with torch.multiprocessing.get_context("spawn").Pool(2) as pool:
            found = pool.map(one_writer, range(SEEDS), chunksize=1)
    print(f"      all writers: {time.time() - begin:.0f} s")
    results["writers"] = found
    slow = max(b["slow"] for w in found for b in w["best"])
    check("correctness", "taste", slow < 1e-9, f"largest difference {slow:.0e}")
    best = lambda w, beta: next(b for b in w["best"] if b["beta"] == beta)
    over = [(x["goal"] - best(w, x["beta"])["goal"]) / math.hypot(x["error"], best(w, x["beta"])["error"]) for w in found for x in w["runs"]]
    check("correctness", "bound", max(over) < 3, f"goal minus the best goal, in standard errors: largest {max(over):.1f}")
    name = here / ("results.smoke.json" if smoke else "results.json")
    name.write_text(json.dumps(results, indent=1, default=float) + "\n")
    report(results, check, found)
    name.write_text(json.dumps(results, indent=1, default=float) + "\n")
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def report(results, check, found):
    """The numbers of the text and the predictions."""
    run = lambda w, way, beta: next(x for x in w["runs"] if (x["way"], x["beta"]) == (way, beta))
    every = lambda way, beta, k: [run(w, way, beta)[k] for w in found]
    mean = lambda way, beta, k: float(np.mean(every(way, beta, k)))
    best = lambda beta, k: float(np.mean([b[k] for w in found for b in w["best"] if b["beta"] == beta]))
    before = float(np.mean([w["before"] for w in found]))
    TEXT = {}
    if not smoke:                                                # (values, numbers typed in the text, tolerance). A graphics card does not repeat a training exactly
        old = [w["runs"] for w in json.loads((here / "../48-rlhf/results.json").read_text())["writers"]]
        ppo = lambda b, f: float(np.mean([f(x) for runs in old for x in runs if x["beta"] == b]))
        TEXT = {"before": (before, 0.594, 0.01),
                "best": ([best(b, k) for k in ("right", "goal") for b in BETAS], [0.89, 0.999, 1.0, 1.51, 1.82, 1.94], 0.011),
                "ppo": ([ppo(b, lambda x: x["right"]) for b in BETAS] + [ppo(b, lambda x: 2 * x["right"] - b * x["distance"]) for b in BETAS] + [ppo(0.1, lambda x: x["distance"])], [0.82, 0.97, 0.995, 1.43, 1.69, 1.88, 1.14], 0.04),
                "once right": ([mean("once", b, "right") for b in BETAS], [0.84, 0.60, 0.21], 0.12), "once goal": ([mean("once", b, "goal") for b in BETAS], [0.30, -1.43, -1.63], 0.6),
                "once strange": (mean("once", 0.1, "strange"), 0.81, 0.12), "once distance": (mean("once", 1, "distance"), 1.39, 0.3), "once loss": (mean("once", 0.1, "loss"), 0.546, 0.02),
                "least loss": (float(np.mean([w["mixed"] for w in found])) * (math.log(1 + math.exp(-2)) + 2 / (1 + math.exp(2))) + (1 - float(np.mean([w["mixed"] for w in found]))) * math.log(2), 0.521, 0.006),   # the entropy of a rater who is sure to 88 %, and of a coin
                "once falls": (mean("once", 0.1, "better right"), -7.5, 2.5),
                "rounds right": ([mean("rounds", b, "right") for b in BETAS], [0.81, 0.95, 0.986], 0.03), "rounds goal": ([mean("rounds", b, "goal") for b in BETAS], [1.39, 1.68, 1.84], 0.05),
                "rounds strange": (max(mean("rounds", b, "strange") for b in BETAS), 0.015, 0.01), "rounds distance": ([mean("rounds", 0.1, "distance"), best(0.1, "distance")], [1.35, 0.61], 0.3),
                "ipo strange": (mean("ipo", 0.1, "strange"), 0.33, 0.1)}
    differ = {k: v for k, (v, want, room) in TEXT.items() if np.abs(np.array(v) - want).max() > room}
    check("correctness", "text", not differ, str(differ or f"{len(TEXT)} entries agree"))

    low = BETAS[-1]
    check("prediction", "P1", all(run(w, "once", low)["right"] < w["before"] and run(w, "once", low)["better"] < -2 for w in found),
          f"right before {np.round([w['before'] for w in found], 3).tolist()}, after {np.round(every('once', low, 'right'), 3).tolist()}; preferred answers {np.round(every('once', low, 'better'), 2).tolist()}")
    check("prediction", "P2", min(every("rounds", low, "right")) > 0.95, f"{np.round(every('rounds', low, 'right'), 3).tolist()}")
    if not smoke:
        check("prediction", "P3", all(run(w, "once", 1)["goal"] < 2 * w["before"] for w in found), f"goal before {np.round([2 * w['before'] for w in found], 3).tolist()}, after {np.round(every('once', 1, 'goal'), 3).tolist()}")
    share = {b: (mean("rounds", b, "goal") - 2 * before) / (best(b, "goal") - 2 * before) for b in BETAS}
    results["share"] = share
    check("prediction", "P4", min(share.values()) >= 0.6, f"share of the possible gain {({b: round(v, 3) for b, v in share.items()})}")
    if not smoke:
        old = json.loads((here / "../48-rlhf/results.json").read_text())["writers"]
        ppo = {b: [2 * x["right"] - b * x["distance"] for w in old for x in w["runs"] if x["beta"] == b] for b in BETAS}
        results["ppo"] = {b: {"goal": ppo[b], "right": [x["right"] for w in old for x in w["runs"] if x["beta"] == b], "distance": [x["distance"] for w in old for x in w["runs"] if x["beta"] == b]} for b in BETAS}
        differ = {b: float(np.mean(ppo[b])) - mean("rounds", b, "goal") for b in BETAS}
        check("prediction", "P5", max(abs(v) for v in differ.values()) < 0.15 and differ[0.1] > 0, f"goal of PPO minus goal of DPO in rounds {({b: round(v, 3) for b, v in differ.items()})}")
        for b in BETAS:
            print(f"      beta {b}: best goal {best(b, 'goal'):.3f} right {best(b, 'right'):.3f} distance {best(b, 'distance'):.3f}; PPO goal {np.mean(ppo[b]):.3f} right {np.mean(results['ppo'][b]['right']):.3f} distance {np.mean(results['ppo'][b]['distance']):.2f}; "
                  + "; ".join(f"{way} goal {mean(way, b, 'goal'):.3f} right {mean(way, b, 'right'):.3f} {np.round(every(way, b, 'right'), 3).tolist()} distance {mean(way, b, 'distance'):.2f} strange {mean(way, b, 'strange'):.3f} preferred {mean(way, b, 'better'):+.2f} falls {mean(way, b, 'falls'):.2f} others {mean(way, b, 'worse'):+.2f}" for way in ("once", "rounds")))
    check("prediction", "P6", all(a > b for a, b in zip(every("ipo", low, "right"), every("once", low, "right"))), f"IPO {np.round(every('ipo', low, 'right'), 3).tolist()}, DPO {np.round(every('once', low, 'right'), 3).tolist()}")


if __name__ == "__main__":
    main()
