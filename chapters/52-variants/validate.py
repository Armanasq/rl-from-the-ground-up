"""Checks of chapter 52.   python validate.py [--smoke | --again | --tune]

The full run computes exact slopes for five writers and trains them 140 times, in two processes. It needs a graphics card.
--again repeats all checks and takes the slopes and the trainings from results.json. --tune does the 180 pilot runs for the step sizes, about half an hour, and writes results.tune.json, which all other runs read.

correctness  must pass; compared with answers that scratch.py did not produce
  others     leave_one_out() for groups typed by hand, G/(G-1) times the weight with the plain average; the average slope over all possible groups is the slope of the share, and 1 - 1/G of it with the plain average
  weights    average_weight() against the average over all possible groups and against pull() of chapter 51
  losses     the four losses against the equations of the papers written with loops over single numbers, and their slopes against small changes, with ratios on both sides of every clip
  first step with all ratios at 1, GSPO has the slope of GRPO, RLOO G/(G-1) times that of Dr. GRPO, and DAPO that of neither
  factor     training with G - 1 in place of G: a plain step is 8/7 times as long, Adam ends in nearly the same place. (In the first smoke run this failed, because the rewards were in single precision, where 1/8 x 8/7 is rounded. The limit was not changed)
  left out   the average slope of the groups that DAPO keeps is the one of all groups divided by the probability to be kept
  three      climb() against a step by hand and against all groups of four
  ratio      a writer with two tokens: only the product of the ratios gives the true slope
  slope      the exact slope of the real writer against sampled groups and the losses, 4 standard errors
  known      348 + 286 against chapter 50, the writers before the training against chapter 46
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here
prediction   P1 to P9 in predictions.txt, written on 2026-12-29 before the full run
"""
import copy
import importlib.util
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student

import exercise
import scratch as s
import solutions

here = Path(__file__).parent
smoke, again, tune = ("--" + word in sys.argv for word in ("smoke", "again", "tune"))
text, checked, grpo = s.text, s.checked, s.grpo
device = "cuda" if torch.cuda.is_available() else "cpu"
RATES, LARGE = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3], 3e-4
TEST = 200 if smoke else 2000


def share_card():
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.2e9 / torch.cuda.get_device_properties(0).total_memory))       # the card is shared


# ---------------------------------------------------------------- answers from outside
def by_loops(name, new, old, weight, chosen, width):
    """The losses as the papers print them, number by number: Ahmadian p. 6 (times 1/width), Liu p. 13 (times 1/width), Yu eq. 12, Zheng eq. 5 and 7."""
    rows = [[t for t in range(len(new[i])) if chosen[i][t]] for i in range(len(new))]
    ratio = lambda i, t: math.exp(new[i][t] - old[i][t])
    cut = lambda x, w, low, high: min(x * w, min(max(x, 1 - low), 1 + high) * w)
    if name == "RLOO":
        return -sum(weight[i] * sum(new[i][t] for t in rows[i]) for i in range(len(new))) / len(new) / width
    if name == "Dr. GRPO":
        return -sum(cut(ratio(i, t), weight[i], 0.2, 0.2) for i in range(len(new)) for t in rows[i]) / len(new) / width
    if name == "DAPO":
        keep = [i for i in range(len(new)) if weight[i] != 0]
        return -sum(cut(ratio(i, t), weight[i], 0.2, 0.28) for i in keep for t in rows[i]) / sum(len(rows[i]) for i in keep)
    whole = [math.prod(ratio(i, t) for t in rows[i]) ** (1 / len(rows[i])) for i in range(len(new))]
    return -sum(cut(whole[i], weight[i], 0.03, 0.03) for i in range(len(new))) / len(new)


def every_group(p, group):
    """All groups of answers with their probabilities, and for each answer in them the derivative of ln p for a table of preferences."""
    every = torch.cartesian_prod(*[torch.arange(len(p))] * group)
    return every, p[every].prod(1), torch.eye(len(p), dtype=torch.float64)[every] - p


def correct(check):
    """All checks that need no long training."""
    # ------------------------------------------------------------ the average of the others
    pay = torch.tensor([[1.0, 0, 0, 0], [1, 1, 1, 0], [2, 5, 2, 3], [1, 1, 1, 1]], dtype=torch.float64)
    want = torch.tensor([[1, -1 / 3, -1 / 3, -1 / 3], [1 / 3, 1 / 3, 1 / 3, -1], [-4 / 3, 8 / 3, -4 / 3, 0], [0.0] * 4], dtype=torch.float64)
    off = (s.leave_one_out(pay) - want).abs().max().item()
    fold = (s.leave_one_out(pay) - 4 / 3 * s.minus_average(pay)).abs().max().item()
    theta, r = torch.tensor([0.2, -0.5, 0.9, -1.4], dtype=torch.float64), torch.tensor([1.0, 0, 0, 1], dtype=torch.float64)
    p = theta.softmax(0)
    slope, share, worst, skew = p * r - p * (p @ r), (p @ r).item(), 0, 0
    for group in (2, 3, 5):
        every, chance, own = every_group(p, group)
        mean = lambda weight: (chance[:, None, None] * weight[:, :, None] * own).mean(1).sum(0)
        worst = max(worst, (mean(s.leave_one_out(r[every])) - slope).abs().max().item(), (mean(s.minus_average(r[every])) - (1 - 1 / group) * slope).abs().max().item())
        # ---------------- the weight that an answer gets on average, with and without the scatter
        for scatter, compare in ((True, grpo.compare), (False, s.minus_average)):
            weight = compare(r[every])
            for value, ours in zip((1, 0), s.average_weight(share, group, scatter)):
                first = r[every[:, 0]] == value
                skew = max(skew, abs(((chance * weight[:, 0])[first].sum() / chance[first].sum()).item() - ours))
            up, down = s.average_weight(share, group, scatter)
            skew = max(skew, abs(up - down - (grpo.pull(share, group) if scatter else 1 - 1 / group)), abs(share * up + (1 - share) * down))
    check("correctness", "others", off < 1e-12 and fold < 1e-12 and worst < 1e-12, f"four typed groups, largest difference {off:.0e}; 4/3 of the weights with the plain average {fold:.0e}; the average slope over all groups is the slope of the share, and 1 - 1/G of it with the plain average, {worst:.0e}")
    check("correctness", "weights", skew < 1e-12, f"average_weight() against the average over all groups of 2, 3 and 5 answers and against pull() of chapter 51: {skew:.0e}")

    # ------------------------------------------------------------ the losses
    draw = torch.Generator().manual_seed(52)
    old = -2 * torch.rand(5, 9, generator=draw, dtype=torch.float64)
    new = (old + 0.25 * torch.randn(5, 9, generator=draw, dtype=torch.float64)).requires_grad_()
    chosen = (torch.arange(9) >= 2) & (torch.arange(9) < 2 + torch.tensor([2, 5, 3, 7, 4])[:, None])
    weight, worst, bent = torch.tensor([1.5, -0.5, 0.0, -1.2, 0.2], dtype=torch.float64), 0, 0
    losses = {"RLOO": s.rloo_loss, "Dr. GRPO": s.dr_grpo_loss, "DAPO": s.dapo_loss, "GSPO": s.gspo_loss}
    for name, loss in losses.items():
        plain = lambda table: by_loops(name, table.tolist(), old.tolist(), weight.tolist(), chosen.tolist(), text.WIDTH)
        value = loss(new, old, old, weight, chosen)
        ours, numeric = torch.autograd.grad(value, new)[0], torch.zeros_like(new)
        with torch.no_grad():
            for i, t in itertools.product(range(5), range(9)):
                up, down = new.clone(), new.clone()
                up[i, t] += 1e-6
                down[i, t] -= 1e-6
                numeric[i, t] = (plain(up) - plain(down)) / 2e-6
        worst, bent = max(worst, abs(value.item() - plain(new))), max(bent, (ours - numeric).abs().max().item())
    ratio = (new - old).exp()[chosen]
    check("correctness", "losses", worst < 1e-12 and bent < 1e-8 and ratio.max() > 1.28 and ratio.min() < 0.8, f"four losses against loops, largest difference {worst:.0e}, slopes {bent:.0e}; ratios from {ratio.min():.2f} to {ratio.max():.2f}")

    # ------------------------------------------------------------ the first step
    now = old.clone().requires_grad_()
    bend = lambda loss, w: torch.autograd.grad(loss(now, old, old, w, chosen), now)[0]
    pay = torch.tensor([[1.0, 0, 0, 0, 1]], dtype=torch.float64)
    same = (bend(grpo.grpo_loss, weight) - bend(s.gspo_loss, weight)).abs().max().item()
    fold = (bend(s.rloo_loss, s.leave_one_out(pay)[0]) - 5 / 4 * bend(s.dr_grpo_loss, s.minus_average(pay)[0])).abs().max().item()
    angle = lambda a, b: ((a * b).sum() / a.norm() / b.norm()).item()
    apart = angle(bend(grpo.grpo_loss, weight), bend(s.dapo_loss, weight))
    check("correctness", "first step", same < 1e-15 and fold < 1e-15 and apart < 0.999, f"GSPO minus GRPO {same:.0e}, RLOO minus 5/4 of Dr. GRPO {fold:.0e}; the cosine between GRPO and DAPO is {apart:.3f}")

    # ------------------------------------------------------------ a factor in front of the loss
    plain, moves, exactly = text.load(0).double(), {}, lambda problems, ids: checked.reward_of(checked.right_end)(problems, ids).double()          # 8/7 is not exact in single precision
    for kind_, step in (("Adam", None), ("plain steps", torch.optim.SGD)):
        ends = []
        for compare in (s.minus_average, s.leave_one_out):
            writer, adam = text.load(0).double(), torch.optim.AdamW
            if step:
                torch.optim.AdamW = lambda w, lr, weight_decay: step(w, lr=lr)
            grpo.train(writer, exactly, 1 if step else 3, questions=8, steps=1 if step else 2, seed=4, compare=compare, loss_of=s.dr_grpo_loss)
            torch.optim.AdamW = adam
            ends.append(torch.cat([(a - b).flatten() for a, b in zip(writer.parameters(), plain.parameters())]).detach())
        moves[kind_] = (ends[1].norm() / ends[0].norm()).item(), ((ends[1] - ends[0]).norm() / ends[0].norm()).item()
    check("correctness", "factor", moves["Adam"][1] < 1e-2 and abs(moves["plain steps"][0] - 8 / 7) < 1e-9, f"weights with G - 1 in place of G: a plain step is {moves['plain steps'][0]:.6f} times as long (8/7 = {8 / 7:.6f}); six steps of Adam end {100 * moves['Adam'][1]:.2f} % of the way apart")

    # ------------------------------------------------------------ leaving out groups with equal rewards
    every, chance, own = every_group(p, 4)
    mixed = (r[every].amax(1) != r[every].amin(1)).double()
    each = (grpo.compare(r[every])[:, :, None] * own).mean(1)
    kept = (chance * mixed) @ each / (chance @ mixed)
    off = (kept - chance @ each / (1 - share ** 4 - (1 - share) ** 4)).abs().max().item()
    check("correctness", "left out", off < 1e-12, f"the average slope of the groups that are kept is the one of all groups divided by the probability to be kept, {off:.0e}")

    # ------------------------------------------------------------ the table with three answers
    path = s.climb((0.2, 0.4, 0.4), (1, 0, 0), (20, 2, 50), 1, 1.0, True)[1]
    by_hand = np.exp(np.log([0.2, 0.4, 0.4]) + [0.01472, -0.02656, 0.01184])                  # weights 0.04, -0.1 and -0.004, average -0.0336
    start, right, tokens = torch.tensor([0.2, 0.4, 0.4], dtype=torch.float64), torch.tensor([1.0, 0, 0], dtype=torch.float64), torch.tensor([20.0, 2, 50])
    every, chance, own = every_group(start, 4)
    mean = (chance[:, None, None] * (s.leave_one_out(right[every]) / tokens[every])[:, :, None] * own).mean(1).sum(0)
    off = max(np.abs(path - by_hand / by_hand.sum()).max(), np.abs(mean.numpy() - [0.01472, -0.02656, 0.01184]).max())
    even = s.climb((0.2, 0.4, 0.4), (1, 0, 0), (20, 2, 50), 2000, 1.0, False)
    check("correctness", "three", off < 1e-12 and np.abs(even[:, 1] - even[:, 2]).max() < 1e-12, f"the first step against a calculation by hand and against all groups of four, {off:.0e}; without the lengths the two wrong answers stay equal")

    # ------------------------------------------------------------ which ratio is right on average: two tokens, three characters, all nine answers
    a, b = (torch.randn(4, 3, generator=draw, dtype=torch.float64) for _ in range(2))
    b.requires_grad_()
    first, second = (x.flatten() for x in torch.meshgrid(torch.arange(3), torch.arange(3), indexing="ij"))
    logs = lambda x: torch.stack([x[0].log_softmax(0)[first], x[1:].log_softmax(1)[first, second]], 1)
    good = torch.tensor([1.0, 0, 0, 0, 0, 1, 0, 1, 0], dtype=torch.float64)
    before, after = logs(a), logs(b)
    p, w = before.sum(1).exp(), s.three_ratios(after.detach(), before, torch.ones(9, 2, dtype=torch.bool))
    truth = torch.autograd.grad(after.sum(1).exp() @ good, b, retain_graph=True)[0]
    off = {k: ((torch.autograd.grad((p[:, None] * (good - 0.3)[:, None] * v * after).sum(), b, retain_graph=True)[0] - truth).norm() / truth.norm()).item() for k, v in w.items()}
    check("correctness", "ratio", off["product"] < 1e-12 and min(off["none"], off["token"], off["mean"]) > 0.01 and abs((p @ w["product"][:, 0]).item() - 1) < 1e-12, f"distance of the average slope to the true one, all nine answers: {({k: float(f'{v:.2g}') for k, v in off.items()})}; the average product is 1")

    # ------------------------------------------------------------ the exact slope of the real writer against sampled groups and the loss of chapter 51
    writer, problem = text.load(0, device), (348, 286)
    exact = {how: slope_of(writer, [problem], scatter=True, by_length=how)[0] for how in (True, False)}
    ways = {"by length": (exact[True], grpo.grpo_loss, 1), "without": (exact[False], s.dr_grpo_loss, text.WIDTH)}
    gaps, repeats, names = [], 20 if smoke else 100, []
    gen, weights = torch.Generator(device).manual_seed(5), list(writer.parameters())
    looks = [exact[True] / exact[True].norm(), exact[False] / exact[False].norm()]
    seen = {name: [] for name in ways}
    for _ in range(repeats):
        ids = text.write(writer, [text.question(problem)] * 512, generator=gen)
        chosen, pay = text.own(ids)[:, 1:], checked.reward_of(checked.right_end)([problem] * 512, ids)
        weight, now = grpo.compare(pay.view(-1, 8)).flatten(), text.log_probs(writer, ids)
        for name, (_, loss, factor) in ways.items():
            g = torch.cat([x.flatten() for x in torch.autograd.grad(-factor * loss(now, now.detach(), now.detach(), weight, chosen), weights, retain_graph=True)])
            seen[name].append([(g @ look_).item() for look_ in looks])
    for name, (true, _, _) in ways.items():
        got, want = np.array(seen[name]), [(true @ look_).item() for look_ in looks]
        gaps += ((got.mean(0) - want) / (got.std(0, ddof=1) / math.sqrt(repeats))).tolist()
        names.append([round(v, 3) for v in want])
    check("correctness", "slope", np.abs(gaps).max() < 4, f"{repeats * 64} groups for 348+286: the slopes of the losses along two directions are {np.round(gaps, 1).tolist()} standard errors from the exact ones, {names}")

    # ------------------------------------------------------------ known numbers from other chapters
    share = checked.share_right(text.load(0), problem)
    before = [look(text.load(n, device), 3)["right"] for n in range(5)]
    error = math.sqrt(0.6 * 0.4 / TEST / 5)
    check("correctness", "known", abs(share - 0.404) < 0.0006 and abs(np.mean(before) - 0.60) < 0.02 + 4 * error, f"348+286 is right in {share:.4f} (chapter 50: 0.404); the five writers before any training {np.mean(before):.3f} on {TEST} new sums each (chapter 46: 0.60)")
    check("correctness", "solutions", exercise.grade(solutions) == [] and len(exercise.grade(exercise)) == 12, f"problems found: {exercise.grade(solutions)}")


# ---------------------------------------------------------------- exact slopes of the real writer
def table(writers, problems, least=1e-3):
    """Every answer that one of the writers gives with at least this probability: number of the problem, tokens, reward."""
    which, rows, right = [], [], []
    for i, q in enumerate(problems):
        for answer in dict.fromkeys(a for writer in writers for a in checked.every_answer(writer, q, least)):
            which.append(i)
            rows.append(text.question(q) + answer)
            right.append(float(checked.right_end(q, answer)))
    return torch.tensor(which, device=device), text.encode(rows).to(device), torch.tensor(right, device=device)


def slope(writer, ids, factor):
    """The slope of the sum of factor x ln(probability of a token), as one long vector. factor is fixed, [answers, tokens or 1]. In parts, to save memory."""
    weights, total = list(writer.parameters()), 0
    for rows in torch.arange(len(ids), device=ids.device).split(200):
        total = total + torch.cat([g.flatten() for g in torch.autograd.grad((text.log_probs(writer, ids[rows]) * factor[rows]).sum(), weights)])
    return total


@torch.no_grad()
def logs_of(writer, ids):
    return torch.cat([text.log_probs(writer, rows) for rows in ids.split(200)])


def slope_of(writer, problems, scatter, by_length, group=8, found=None):
    """The average slope of the first step, by going through all answers. by_length: each answer is divided by its own tokens."""
    which, ids, right = found or table([writer], problems, 1e-4)
    tokens = text.own(ids).sum(1)
    total = lambda x: torch.zeros(len(problems), device=device, dtype=x.dtype).index_add(0, which, x)
    p = logs_of(writer, ids).sum(1).exp()
    p = p / total(p)[which]
    up, down = torch.tensor([s.average_weight(x, group, scatter) for x in total(p * right).tolist()], device=device, dtype=p.dtype).T
    weight = p * (right * up[which] + (1 - right) * down[which])
    return slope(writer, ids, (weight / (tokens if by_length else 1))[:, None] / len(problems)), (which, ids, right)


def bias(number):
    """For 20 sums with three and 20 with four digits: the four slopes with and without length and scatter, and what a tiny step along each of them changes."""
    share_card()
    writer, rng = text.load(number, device), np.random.default_rng(5)
    half = 4 if smoke else 20
    problems = text.problems(half, 3, rng) + text.problems(half, 4, rng)
    found = table([writer], problems)
    writer = writer.double()
    which, ids, right = found
    right, tokens = right.double(), text.own(ids).sum(1).double()
    total = lambda x: torch.zeros(len(problems), device=device, dtype=torch.float64).index_add(0, which, x)
    logs = logs_of(writer, ids).sum(1).requires_grad_()
    p = logs.exp()
    share, three = total(p * right), torch.arange(len(problems), device=device) < half
    many, wrong = share.detach() > 0.001, total(p * (1 - right))
    of = {"share": share.mean(), "share 3": share[three].mean(), "share 4": share[~three].mean()}
    for name, rows, r in (("right 3", three & many, right), ("wrong 3", three & (wrong.detach() > 0.01), 1 - right), ("right 4", ~three & many, right), ("wrong 4", ~three & (wrong.detach() > 0.01), 1 - right)):
        of[name] = (total(p * r * tokens)[rows] / total(p * r)[rows]).mean()                   # average tokens of the right or the wrong answers
    ways = {k: slope(writer, ids, torch.autograd.grad(v, logs, retain_graph=True)[0][:, None]) for k, v in of.items()}
    out = {"writer": number, "now": {k: v.item() for k, v in of.items()}, "kept": [total(p)[three].mean().item(), total(p)[~three].mean().item()]}
    for scatter, by_length in itertools.product((True, False), (True, False)):
        g, _ = slope_of(writer, problems, scatter, by_length, found=(which, ids, right))
        gain = g @ ways["share"]
        out[f"{scatter} {by_length}"] = {"cosine": (gain / g.norm() / ways["share"].norm()).item(), "three": (g @ ways["share 3"] / 2 / gain).item(), **{k: (g @ v / gain).item() / 100 for k, v in ways.items() if k[0] in "rw"}}
    return out


# ---------------------------------------------------------------- what the ratios do
def old_answers(number):
    """The writer makes some steps with one batch of answers. How far are the ratios spread, and does the average slope with each ratio still point uphill for the new writer? How noisy is it?"""
    share_card()
    rng, half, out, kept = np.random.default_rng(6), 2 if smoke else 4, [], []
    problems = text.problems(half, 3, rng) + text.problems(half, 4, rng)
    before, reward = text.load(number, device), checked.reward_of(checked.right_end)
    for steps in (1, 4) if smoke else (1, 2, 4, 8, 16, 32):
        after, batch = text.load(number, device), {}

        def spy(new, old, first, weight, mask, *rest):
            batch.update(new=new.detach().double(), old=old.double(), mask=mask)
            return grpo.grpo_loss(new, old, first, weight, mask, *rest)
        grpo.train(after, reward, 1, steps=steps + 1, digits=(3, 4), seed=60 + number, loss_of=spy)         # the last call shows the ratios after `steps` steps
        w = s.three_ratios(batch["new"], batch["old"], batch["mask"])
        seen = {"token": w["token"][batch["mask"]], "mean": w["mean"][:, 0], "product": w["product"][:, 0]}
        after = grpo.train(text.load(number, device), reward, 1, steps=steps, digits=(3, 4), seed=60 + number)
        which, ids, right = table([before, after], problems)
        after, right = after.double(), right.double()
        old, new, row = logs_of(copy.deepcopy(before).double(), ids), logs_of(after, ids), {}
        p = old.sum(1).exp()
        share = torch.zeros(len(problems), device=device, dtype=torch.float64).index_add(0, which, p * right)
        truth, away = slope(after, ids, (new.sum(1).exp() * right)[:, None] / len(problems)), (right - share[which])[:, None]
        for name, v in s.three_ratios(new, old, text.own(ids)[:, 1:]).items():
            g = slope(after, ids, p[:, None] * away * v / len(problems))
            row[name] = {"off": ((g - truth).norm() / truth.norm()).item(), "angle": math.degrees(math.acos(min(1, (g @ truth / g.norm() / truth.norm()).item())))}
            if steps in (4, 32):                                                   # one answer to one question: average squared length of the slope minus the squared length of the average
                square = sum(p[i].item() * slope(after, ids[i:i + 1], (away * v)[i:i + 1]).square().sum().item() for i in range(len(ids))) / len(problems)
                row[name]["noise"] = (square / (g @ g).item() - 1)
        out.append({"steps": steps, "answers": len(ids), "kept": p.sum().item() / len(problems), "scatter": {k: v.std().item() for k, v in seen.items()}, "slope": row,
                    "outside": {"token 0.2": outside(seen["token"], 0.2), "mean 0.2": outside(seen["mean"], 0.2), "mean 0.03": outside(seen["mean"], 0.03), "product 0.2": outside(seen["product"], 0.2)}})
        if number == 1:
            few = batch["mask"][::4]                                               # every fourth answer, for the page
            kept.append([steps, {"token": w["token"][::4][few].tolist(), "mean": w["mean"][::4, 0].tolist(), "product": w["product"][::4, 0].tolist()}])
    return {"writer": number, "rows": out, "page": kept}


def rare(number):
    """Added after the full run, to explain the failed prediction P6. Where does the noise after 32 steps come from? For ratios of tokens and geometric means: the noise with all answers, and with those only that the old writer gives at least once in 10 000 times."""
    share_card()
    rng, before, reward = np.random.default_rng(6), text.load(number, device), checked.reward_of(checked.right_end)
    problems = text.problems(4, 3, rng) + text.problems(4, 4, rng)
    after = grpo.train(text.load(number, device), reward, 1, steps=32, digits=(3, 4), seed=60 + number)
    which, ids, right = table([before, after], problems)
    after, right = after.double(), right.double()
    old, new, out = logs_of(before.double(), ids), logs_of(after, ids), {"writer": number}
    p = old.sum(1).exp()
    away = (right - torch.zeros(len(problems), device=device, dtype=torch.float64).index_add(0, which, p * right)[which])[:, None]
    ways = s.three_ratios(new, old, text.own(ids)[:, 1:])
    for name in ("token", "mean"):
        v = ways[name]
        g = slope(after, ids, p[:, None] * away * v / len(problems))
        each = np.array([p[i].item() * slope(after, ids[i:i + 1], (away * v)[i:i + 1]).square().sum().item() for i in range(len(ids))]) / len(problems) / (g @ g).item()
        common = (p >= 1e-4).cpu().numpy()
        out[name] = {"noise": each.sum() - 1, "common": each[common].sum() - 1, "largest": [p[int(each.argmax())].item(), v[int(each.argmax())].max().item()]}
    out["left"] = p[p < 1e-4].sum().item() / len(problems)
    return out


def outside(ratio, clip):
    return ((ratio - 1).abs() > clip).double().mean().item()


# ---------------------------------------------------------------- the trainings
def batch_average(pay):
    return pay - pay.mean()


WAYS = s.METHODS | {"REINFORCE": dict(questions=512, group=1, compare=batch_average, loss_of=s.rloo_loss)}               # PPO comes from chapter 48
NAMES = [*WAYS, "PPO"]
WAYS |= {"ratio, no clip": dict(compare=s.minus_average, loss_of=s.dr_grpo_loss, clip=math.inf), "GRPO, clip 0.03": dict(clip=0.03), "GSPO, clip 0.2": dict(loss_of=s.gspo_loss, clip=0.2)}
SEEDS, HUGE = (20, 21), 1e-3
JOBS = lambda rates: ([(name, number, seed, (3, 4), 64, 4, rates[name]) for name in NAMES for seed in SEEDS for number in range(5)]
                      + [(name, number, 30, (3, 4), 64, 4, LARGE) for name in ("RLOO", "ratio, no clip", "Dr. GRPO") for number in range(5)]
                      + [(name, number, 30, (3, 4), 64, 4, HUGE) for name in ("GRPO", "GRPO, clip 0.03", "GSPO, clip 0.2", "GSPO") for number in range(5)]
                      + [(name, number, 40, (3,), 64, 4, rates[name]) for name in NAMES for number in range(5)])
FILMED = [("GRPO", 1, 20, 4), ("Dr. GRPO", 1, 20, 4)]


def kind(problem, answer):
    """Right answers in three kinds: the number alone, more than two numbers, two numbers. Wrong ones in two."""
    numbers = checked.numbers(answer)
    if checked.right_end(problem, answer):
        return 0 if len(numbers) == 1 else 1 if len(numbers) > 2 else 2
    return 3 if len(numbers) == 1 else 4


def look(writer, digits):
    """The writer on new sums: share of right answers, average tokens of all answers, of the right and of the wrong ones, and the counts of the kinds."""
    problems = text.problems(TEST, digits, np.random.default_rng(521), test=True)
    ids = text.write(writer, [text.question(p) for p in problems], generator=torch.Generator(device).manual_seed(522))
    right, tokens = checked.reward_of(checked.right_end)(problems, ids), text.own(ids).sum(1).float()
    mean = lambda rows: tokens[rows].mean().item() if rows.any() else 0.0
    return {"right": right.mean().item(), "tokens": [tokens.mean().item(), mean(right == 1), mean(right == 0)], "kinds": np.bincount([kind(p, a) for p, a in zip(problems, text.answers(ids))], minlength=5).tolist(),
            "cut": (~(ids == text.END).any(1)).float().mean().item()}


def study(job):
    """One training. Returns what the writer does on new sums now and then."""
    share_card()
    name, number, seed, digits, rounds, steps, rate = job
    writer, marks, film, cut, calls, begin = text.load(number, device), [], [], [], [0], time.time()
    reward, stops = checked.reward_of(checked.right_end), [rounds // 4, rounds]

    def watch(now, data=None):                                                     # called before the steps of round now
        if now - 1 in stops:
            marks.append({"answers": (now - 1) * 512, "test": [look(writer, d) for d in digits]})
        if data and (name, number, seed, steps) in FILMED:
            film.append(np.bincount([kind(p, a) for p, a in zip(data["asked"], text.answers(data["ids"])) if p[0] < 1000], minlength=5).tolist())

    def spy(new, old, first, weight, chosen, clip, beta):
        """Counts in the last step of every round the tokens whose clipped term was taken, those that would have risen and those that would have fallen."""
        calls[0] += 1
        if calls[0] % steps == 0 and name.startswith(("GRPO", "Dr.", "DAPO", "GSPO")):
            ratio, used = s.three_ratios(new.detach(), old, chosen)["mean" if name.startswith("GSPO") else "token"].expand_as(new), chosen & (weight != 0)[:, None]
            up, down = ((side & used).sum().item() for side in ((ratio > 1 + (0.28 if name == "DAPO" else clip)) & (weight[:, None] > 0), (ratio < 1 - clip) & (weight[:, None] < 0)))
            cut.append([up, down, used.sum().item()])
        return how.get("loss_of", grpo.grpo_loss)(new, old, first, weight, chosen, clip, beta)
    if name == "PPO":
        spec = importlib.util.spec_from_file_location("of_48", here / "../48-rlhf/scratch.py")
        rlhf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rlhf)
        plain = rlhf.text.problems
        rlhf.text.problems = lambda count, _, rng: [p for d in digits for p in plain(count // len(digits), d, rng)]     # the same mixture for the loop of chapter 48
        rlhf.train(writer, reward, 0.0, rounds, questions=64 if smoke else 512, epochs=steps, rate=rate, seed=seed, watch=lambda now, data: watch(now + 1))
    else:
        how = WAYS[name] | (dict(questions=64 // WAYS[name].get("group", 8)) if smoke else {})
        grpo.train(writer, reward, rounds, steps=steps, rate=rate, digits=digits, seed=seed, watch=watch, **how | dict(loss_of=spy))
    watch(rounds + 1)
    end = marks[-1]["test"]
    print(f"      {name:10s} writer {number}, seed {seed}, {digits}, {steps} steps of {rate}: right {[round(100 * x['right'], 1) for x in end]}, tokens {[round(x['tokens'][0], 1) for x in end]}; {time.time() - begin:.0f} s", flush=True)
    return {"name": name, "writer": number, "seed": seed, "digits": digits, "steps": steps, "rate": rate, "marks": marks, "film": film, "cut": np.sum(cut, 0).tolist() if cut else []}


def many(jobs):
    if smoke or len(jobs) < 3:
        return [study(job) for job in jobs]
    with torch.multiprocessing.get_context("spawn").Pool(2) as pool:
        return pool.map(study, jobs, chunksize=1)


def goal(run, mark=-1):
    """What every method tries to raise: the share of right answers, averaged over the two kinds of sums. In per cent."""
    return 100 * np.mean([x["right"] for x in run["marks"][mark]["test"]])


def tuning():
    """Five step sizes for every method, with five writers and the seed 100, and the pilot for the large steps. None of these runs is used again."""
    path = here / "results.tune.json"
    runs = json.loads(path.read_text()) if path.exists() else []
    done = {(r["name"], r["writer"], r["steps"], r["rate"]) for r in runs}
    jobs = [(name, number, 100, (3, 4), 64, 4, rate) for rate in RATES for name in NAMES for number in range(5)] + [("ratio, no clip", number, 100, (3, 4), 64, 4, LARGE) for number in range(5)]
    path.write_text(json.dumps(runs + many([j for j in jobs if (j[0], j[1], j[5], j[6]) not in done])) + "\n")


def best_rates():
    """The step size with the highest average goal for each method, and the table of all."""
    runs = json.loads((here / "results.tune.json").read_text())
    table_ = {name: {rate: [goal(r) for r in sorted(runs, key=lambda r: r["writer"]) if r["name"] == name and r["rate"] == rate] for rate in RATES} for name in NAMES}
    return {name: max(RATES, key=lambda rate: np.mean(row[rate])) for name, row in table_.items()}, table_


def main():
    share_card()
    results = {"checks": []}

    def check(kind_, name, ok, detail):
        results["checks"].append({"id": f"52-{name}", "kind": kind_, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {kind_:11s} {name}: {detail}", flush=True)

    begin = time.time()
    correct(check)
    print(f"      checks: {time.time() - begin:.0f} s", flush=True)
    results["tiny"] = [[*a, b[4]] for a, b in zip(*(sorted(s.tiny_step(text.load(0), (348, 286), by_length=how), key=lambda x: -x[3]) for how in (True, False)))]
    rates, _ = best_rates()
    if again:
        old = json.loads((here / "results.json").read_text())
        results |= {k: old[k] for k in ("bias", "ratios", "runs", "rare")}
    elif smoke:
        results["bias"], results["ratios"] = [bias(0)], [old_answers(1)]
        results["runs"] = many([(name, 0, 9, (3, 4), 4, 4, rates[name]) for name in NAMES] + [("ratio, no clip", 0, 9, (3, 4), 4, 4, LARGE)])
    else:
        with torch.multiprocessing.get_context("spawn").Pool(2) as pool:
            results["bias"], results["ratios"] = pool.map(bias, range(5), chunksize=1), pool.map(old_answers, range(5), chunksize=1)
        print(f"      exact slopes: {time.time() - begin:.0f} s", flush=True)
        results["rare"] = [rare(number) for number in range(5)]
        results["runs"] = many(JOBS(rates))
    print(f"      all: {time.time() - begin:.0f} s")
    save = lambda: (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, default=float) + "\n")
    save()
    report(results, check)
    save()
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def paired(d, comparisons=6):
    """Average difference, half the width of its interval with 5 % for all comparisons together, and the difference that is found in four of five cases."""
    n, spread = len(d), np.std(d, ddof=1)
    sure = student.ppf(1 - 0.025 / comparisons, n - 1)
    return {"mean": np.mean(d), "half": sure * spread / math.sqrt(n), "scatter": spread, "seen": (sure + student.ppf(0.8, n - 1)) * spread / math.sqrt(n)}


def report(results, check):
    """The numbers of the text and the predictions."""
    runs, bias_, old, (rates, tuned) = results["runs"], results["bias"], results["ratios"], best_rates()
    of = lambda name, value=goal, digits=(3, 4), seeds=(9,) if smoke else SEEDS: np.array([value(r) for r in sorted(runs, key=lambda r: (r["seed"], r["writer"])) if r["name"] == name and tuple(r["digits"]) == digits and r["seed"] in seeds])
    long = lambda r: np.mean([x["tokens"][1] for x in r["marks"][-1]["test"]])
    pilot = {name: paired(np.array(tuned[name][rates[name]]) - tuned["GRPO"][rates["GRPO"]]) for name in NAMES if name != "GRPO"}
    results["tuned"] = {name: [[rate, np.mean(v)] for rate, v in row.items()] for name, row in tuned.items()}
    results["rates"] = rates
    for name in NAMES:
        print(f"      tuning {name:10s} best {rates[name]:.0e}: {[round(v, 1) for _, v in results['tuned'][name]]}" + (f", pilot difference {pilot[name]['mean']:+.1f}, scatter {pilot[name]['scatter']:.1f}" if name != "GRPO" else ""))
    for b in bias_:
        print(f"      slopes writer {b['writer']}: now { {k: round(v, 2) for k, v in b['now'].items()} }, kept {np.round(b['kept'], 3).tolist()}")
        for k in ("True True", "True False", "False True", "False False"):
            print(f"          scatter, length {k:12s} { {a: round(v, 3) for a, v in b[k].items()} }")
    for w in old:
        for r in w["rows"]:
            print(f"      ratios writer {w['writer']} steps {r['steps']:2d} kept {r['kept']:.3f} scatter { {k: round(v, 3) for k, v in r['scatter'].items()} } outside { {k: round(100 * v, 1) for k, v in r['outside'].items()} } angle { {k: round(v['angle'], 1) for k, v in r['slope'].items()} } noise { {k: round(v['noise']) for k, v in r['slope'].items() if 'noise' in v} }")
    for x in results.get("rare", []):
        print(f"      noise after 32 steps, writer {x['writer']}: {({k: {a: np.round(b, 6).tolist() for a, b in x[k].items()} for k in ('token', 'mean')})}, the rare answers together {x['left']:.4f}")
    TEXT = {}
    if smoke:
        check("correctness", "text", True, "no numbers of the text in the smoke run")
        return

    # ------------------------------------------------------------ the comparison
    first, last = (lambda r: goal(r, 0)), goal
    fair = results["fair"] = {name: {"first": of(name, first).mean(), "last": of(name).mean(), "tokens": of(name, long).mean(), "three": of(name, lambda r: 100 * r["marks"][-1]["test"][0]["right"]).mean(), "four": of(name, lambda r: 100 * r["marks"][-1]["test"][1]["right"]).mean(),
                                     "three alone": of(name, digits=(3,), seeds=(40,)).mean(), "three alone first": of(name, first, (3,), (40,)).mean()} for name in NAMES}
    for name in NAMES:
        if name != "GRPO":
            fair[name] |= {"difference": paired(of(name) - of("GRPO")), "by writer": paired((of(name) - of("GRPO")).reshape(len(SEEDS), -1).mean(0)), "difference first": paired(of(name, first) - of("GRPO", first)), "difference alone": paired(of(name, digits=(3,), seeds=(40,)) - of("GRPO", digits=(3,), seeds=(40,)))}
        print(f"      {name:10s} " + ", ".join(f"{k} {v:.1f}" if not isinstance(v, dict) else f"{k} {v['mean']:+.2f} +- {v['half']:.2f} (scatter {v['scatter']:.2f}, can see {v['seen']:.1f})" for k, v in fair[name].items()))
        cut = np.array([r["cut"] for r in runs if r["name"] == name and r["seed"] in SEEDS and r["cut"]], float)
        if len(cut):
            fair[name]["cut"] = (100 * cut.sum(0) / cut.sum(0)[2]).tolist()[:2]
            print(f"                 cut in the last step of a round, rising and falling, % of the tokens: {np.round(fair[name]['cut'], 2).tolist()}")
    big = results["large"] = {f"{name} {rate:g}": of(name, seeds=(30,)).tolist() for name, rate in dict.fromkeys((r["name"], r["rate"]) for r in runs if r["seed"] == 30)}
    print("      large steps:", {k: [round(np.mean(v), 1), np.round(v, 1).tolist()] for k, v in big.items()})
    # ------------------------------------------------------------ the numbers typed in the text
    angle = lambda k, steps=4: np.mean([next(r for r in w["rows"] if r["steps"] == steps)["slope"][k]["angle"] for w in old])
    out = lambda k: 100 * np.mean([next(r for r in w["rows"] if r["steps"] == 4)["outside"][k] for w in old])
    cos = lambda k: [f([b[k]["cosine"] for b in bias_]) for f in (min, max)]
    near, rare_ = {b["writer"]: 100 * b["False False"]["three"] for b in bias_}, results["rare"]
    TEXT = {"cosine": (cos("True True"), [0.89, 0.96], 0.0051), "cosine without": ([cos("True False")[0], cos("False False")[0]], [0.985, 0.994], 0.001), "degrees": (np.degrees(np.arccos(cos("True True")[::-1])), [17, 28], 0.51),
            "writers 0 and 4": ([near[0], 100 * bias_[0]["True False"]["three"], near[4], 100 * bias_[4]["True False"]["three"], 100 * bias_[0]["now"]["share 3"], 100 * bias_[0]["now"]["share 4"]], [78, 74, 90, 88, 71, 3], 0.52),
            "others": ([max(abs(100 * b["True False"]["three"] - near[b["writer"]]) for b in bias_[1:4])], [0.3], 0.3),
            "angles": ([angle("token"), angle("mean"), angle("none"), angle("product")], [8, 13, 14, 1.7], 0.51), "outside": ([out("token 0.2"), out("mean 0.2"), out("mean 0.03")], [8, 3, 52], 0.51),
            "rare": ([max(x["left"] for x in rare_) * 100, max(x["token"]["largest"][1] for x in rare_) / 1e5, sum(x["token"]["common"] > x["mean"]["common"] for x in rare_)], [0.03, 7.36, 3], 0.01),
            "clipped": (fair["GRPO"]["cut"], [1.4, 2.5], 0.051), "cut off": ([100 * np.mean([x["cut"] for r in runs if r["seed"] < 30 for m in r["marks"] for x in m["test"]])], [0.04], 0.005),
            "tuning": ([[round(v, 1) for _, v in results["tuned"][k]] for k in NAMES], [[68.0, 77.2, 78.1, 73.0, 0.2], [69.4, 77.2, 75.4, 3.4, 0.0], [69.5, 77.7, 78.3, 72.0, 0.6], [68.9, 77.7, 76.7, 71.4, 0.0], [68.2, 77.0, 78.3, 73.1, 34.9], [70.3, 65.0, 30.1, 19.7, 0.0], [62.0, 75.4, 79.2, 79.5, 76.4]], 0.001),
            "seen": ([max(pilot[k]["scatter"] for k in ("RLOO", "Dr. GRPO", "DAPO", "GSPO")), paired(np.array([1.0, -1] * 5) * 1.3 / np.std([1.0, -1] * 5, ddof=1))["seen"], paired(np.array([1.0, -1] * 5) / np.std([1.0, -1] * 5, ddof=1), 1)["seen"]], [1.3, 1.7, 1.0], 0.051),
            "table": ([[fair[k][x] for x in ("first", "last", "tokens")] for k in NAMES], [[72.2, 78.2, 8.1], [61.5, 77.4, 17.3], [73.4, 78.0, 17.8], [61.8, 77.9, 17.4], [72.6, 78.4, 9.2], [50.3, 69.8, 15.5], [74.1, 79.4, 10.6]], 0.051),
            "differences": ([[fair[k]["difference"][x] for x in ("mean", "half")] for k in NAMES[1:]], [[-0.8, 0.8], [-0.2, 1.4], [-0.3, 1.0], [0.2, 1.0], [-8.4, 3.5], [1.2, 1.6]], 0.051),
            "by writer": ([max(fair[k]["by writer"]["half"] for k in NAMES[1:5]), fair["REINFORCE"]["by writer"]["half"], fair["PPO"]["by writer"]["half"]], [1.6, 7.2, 3.1], 0.051),
            "alone": ([min(fair[k]["three alone"] for k in NAMES if k != "REINFORCE"), max(fair[k]["three alone"] for k in NAMES), fair["REINFORCE"]["three alone"]], [99.1, 99.6, 94.6], 0.051),
            "large": ([np.mean(v) for v in big.values()], [14.8, 45.0, 70.2, 0.2, 1.9, 1.6, 36.3], 0.051), "before": ([100 * np.mean([b["now"]["share"] for b in bias_])], [48], 0.51),
            "larger step": ([np.mean([goal(r, 0) for r in json.loads((here / "results.tune.json").read_text()) if r["name"] == k and r["rate"] == 1e-4]) for k in ("DAPO", "RLOO")], [72.6, 64.8], 0.051),
            "kinds": ([sum(np.argmax(r["marks"][-1]["test"][0]["kinds"]) == kind_ for r in runs if r["name"] in group and r["seed"] in SEEDS) for group, kind_ in ((("GRPO",), 0), (("GSPO",), 0), (("RLOO", "Dr. GRPO", "DAPO"), 1))], [9, 8, 30], 0),
            "tiny": ([p for *_, p, _, _ in results["tiny"][:5]], [0.485, 0.169, 0.127, 0.109, 0.108], 0.0006)}
    differ = {k: np.round(np.array(v, float), 3).tolist() for k, (v, want, room) in TEXT.items() if np.abs(np.array(v, float) - want).max() > room}
    check("correctness", "text", not differ, str(differ or f"{len(TEXT)} entries agree"))

    # ------------------------------------------------------------ the predictions
    variants = ("RLOO", "Dr. GRPO", "DAPO", "GSPO")
    show = lambda name: f"{name} {fair[name]['difference']['mean']:+.1f} +- {fair[name]['difference']['half']:.1f}"
    check("prediction", "P1", all(abs(fair[k]["difference"]["mean"]) < 1.7 for k in variants), "difference to GRPO in points: " + ", ".join(map(show, variants)))
    r, p = fair["REINFORCE"]["difference"], fair["PPO"]["difference"]
    check("prediction", "P2", r["mean"] < -4 and r["mean"] + r["half"] < 0 and 0 < p["mean"] < 3, f"{show('REINFORCE')}, {show('PPO')}")
    check("prediction", "P3", min(fair[k]["tokens"] for k in ("RLOO", "Dr. GRPO", "DAPO")) >= 5 + max(fair[k]["tokens"] for k in ("GRPO", "GSPO")), str({k: round(fair[k]["tokens"], 1) for k in NAMES}))
    check("prediction", "P4", all(b[f"{scatter} False"]["cosine"] > b[f"{scatter} True"]["cosine"] for b in bias_ for scatter in (True, False)), f"cosine, scatter and length {[round(b['True True']['cosine'], 3) for b in bias_]}, scatter alone {[round(b['True False']['cosine'], 3) for b in bias_]}, length alone {[round(b['False True']['cosine'], 3) for b in bias_]}, neither {[round(b['False False']['cosine'], 3) for b in bias_]}")
    d = [100 * (bias_[i][f"False {length}"]["three"] - bias_[i][f"True {length}"]["three"]) for i in (0, 4) for length in (True, False)]
    check("prediction", "P5", all(0 < x < 10 for x in d), f"points less for three digits with the scatter, writer 0 with and without the length, writer 4: {np.round(d, 1).tolist()}")
    at = lambda w, steps: next(r["slope"] for r in w["rows"] if r["steps"] == steps)
    louder, closer = [at(w, k)["token"]["noise"] / at(w, k)["mean"]["noise"] for w in old for k in (4, 32)], [at(w, 4)["token"]["angle"] <= at(w, 4)["mean"]["angle"] for w in old]
    check("prediction", "P6", min(louder) > 1 and sum(closer) >= 4, f"noise with token ratios over noise with the geometric mean {np.round(louder, 2).tolist()}; the token ratio has the smaller angle for {sum(closer)} of 5")
    end = {k: np.mean(v) for k, v in big.items()}
    check("prediction", "P7", end["RLOO 0.0003"] < 20 and end["RLOO 0.0003"] + 5 <= end["ratio, no clip 0.0003"] <= end["Dr. GRPO 0.0003"] - 5, str({k: round(v, 1) for k, v in end.items() if k.endswith("0.0003")}))
    check("prediction", "P8", end["GRPO, clip 0.03 0.001"] > 20 and end["GSPO, clip 0.2 0.001"] < 10 and end["GRPO 0.001"] < 10, str({k: round(v, 1) for k, v in end.items() if k.endswith("0.001")}))
    alone = {k: fair[k]["three alone"] for k in NAMES}
    check("prediction", "P9", min(alone[k] for k in ("GRPO", *variants)) > 97 and min(alone, key=alone.get) == "REINFORCE", str({k: round(v, 1) for k, v in alone.items()}))


if __name__ == "__main__":
    main()
