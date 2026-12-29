"""Checks of chapter 51.   python validate.py [--smoke | --again]

The full run computes the noise for five writers and trains them in 14 ways, in two processes. It needs a graphics card. The experiment with the open model is in open_model.py and has its own checks.
--again repeats all checks and takes the noise and the trainings from results.json.

correctness  must pass; compared with answers that scratch.py did not produce
  compare    six groups with weights typed from a hand calculation; groups with equal rewards get exactly 0, also with rewards such as 0.8 whose average is not exact in the computer; a group of one gets 0
  pull       the average push over all possible groups of a policy with four answers, each group weighted with its probability: 1 - 1/G times the slope for a plain average, pull() times the slope with the scatter; pull() for G = 2, for a rare success
             and for a large group against values by hand (1, the root of G - 1, 1 / root(P (1 - P)) times 1 - 1/(2G))
  loss       grpo_loss() against the equations 3 and 4 of the paper written with loops over single numbers, and its slope against small changes, with ratios on both sides of the clip
  slope      the slope of the whole loss through a tiny network, along a random direction, against the change of the loss, which is computed token by token from the network and without own() or log_probs()
  mask       changes outside the answers do not move the loss, a change of the full stop does
  stay       the average of stay() over all tokens is the KL divergence; its slope with fixed tokens is the slope of the KL divergence in the other direction, 1 x (new - first) in the numbers before the softmax
  noise      noise() against simulated rounds with four small questions and random slopes (4 standard errors)
  loop       a group belongs to one question, the rewards are those of a calculation from the texts, the first step has ratios of 1 and the second has not
  caught     each of the four wrong programs of the text fails exactly the tests named there. (In the first smoke run the test "first step" compared the value of the loss and did not notice the missing full stop.
             The value is minus the average weight for every mask, because all ratios are 1. The test now compares the slope)
  solutions  the printed solutions pass exercise.py, whose expected numbers are typed by hand
  text       numbers typed in the text against the values here, those of trained writers within the tolerance given there
prediction   written down on 2026-12-29 before the full run. Known from pilot runs: the noise for writers 0 and 1, and all ways of training for writers 0 and 1 with the seeds 0 and 1, the wrong programs with seed 0. The full run uses the seeds 10 to 14.
             A first full run was stopped after 11 of 70 trainings, because the last measurement was missing in the program. The predictions were not changed after it
             Between two seeds of a pilot the shares with three digits differed by about 1 point after 8192 answers, the shares with four digits of writer 1 by 1 to 2 points at the end. With five writers in pairs a difference of about 2 points can be seen after 8192 answers
  P1         practice with three and four digits, one answer for each sum, the average of the batch as the baseline: writers 0 and 4, who start at 3.6 % and are hardly ever right with four digits, end below 2 % there. With GRPO in groups of 8 both end above 5 %
             (pilots with writer 0: 0.0, 0.1 and 0.2 % against 8.2 and 9.7 %)
  P2         the critic of chapter 48 is better than GRPO with four digits, on average over writers 1 to 3 (pilots with writer 1: 95.3 and 95.4 against 91.8 and 92.8 %)
  P3         after 8192 answers, groups of 32 are at least 3 points behind groups of 8 with three digits (pilots: 6 points)
  P4         dividing by the scatter makes no difference of 2 points with three digits, after 8192 answers and at the end
  P5         three digits alone: one answer for each sum has half the noise of groups of 8. After 8192 answers it is ahead, but by less than 3 points (pilots: about 1)
  P6         three of the four wrong programs learn as well: all their runs end above 90 % after 32 rounds. The fourth, with the same reward for every answer, should leave the writers at 60 % and ruins them: below 55 % for all five
  P7         groups of 3 to 8 have the least noise for every writer and both kinds of practice. With three digits alone, one answer for each sum has less noise than groups of 8 for every writer, with both kinds of sums it has more for writers 0 and 4
"""
import importlib.util
import itertools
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
smoke, again = "--smoke" in sys.argv, "--again" in sys.argv
text, checked = s.text, s.checked
device = "cuda" if torch.cuda.is_available() else "cpu"
ROUNDS, SHORT, TEST = (4, 4, 200) if smoke else (64, 32, 2000)
MARKS = [2, 4] if smoke else [4, 8, 16, 32, 64]
GROUPS = [2, 3, 4, 6, 8, 12, 16, 32, 64, 128]


def share_card():
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.2e9 / torch.cuda.get_device_properties(0).total_memory))       # the card is shared


def chapter(name):
    spec = importlib.util.spec_from_file_location("of_" + name[:2], here / f"../{name}/scratch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- answers from outside
def tiny(rows=4, width=9, seed=0):
    """Logarithms of probabilities as if from a writer, in double precision, with answers of 2 to 5 tokens."""
    draw = torch.Generator().manual_seed(seed)
    near = lambda x, by: x + by * torch.randn(x.shape, generator=draw, dtype=torch.float64)
    old = -2 * torch.rand(rows, width, generator=draw, dtype=torch.float64)
    long = torch.tensor([2, 5, 3, 4][:rows])
    chosen = torch.arange(width).expand(rows, -1)
    chosen = (chosen >= 2) & (chosen < 2 + long[:, None])
    return near(old, 0.3), old, near(old, 0.2), chosen


def by_loops(new, old, first, weight, chosen, clip, beta):
    """The loss of the paper (equations 3 and 4), number by number."""
    total = 0.0
    for i in range(len(new)):
        inside, tokens = 0.0, 0
        for t in range(len(new[i])):
            if chosen[i][t]:
                ratio = math.exp(new[i][t] - old[i][t])
                gain = min(ratio * weight[i], min(max(ratio, 1 - clip), 1 + clip) * weight[i])
                other = math.exp(first[i][t] - new[i][t])
                inside += gain - beta * (other - math.log(other) - 1)
                tokens += 1
        total += inside / tokens
    return -total / len(new)


def correct(check):
    """All checks that need no training."""
    # ------------------------------------------------------------ the comparison
    root = math.sqrt(3)
    rows = torch.tensor([[1.0, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1], [0.8, 0.8, 0.8, 0.8]])
    want = torch.tensor([[root, -1 / root, -1 / root, -1 / root], [1, 1, -1, -1], [-root, 1 / root, 1 / root, 1 / root], [0.0] * 4, [0.0] * 4, [0.0] * 4])
    off = (s.compare(rows) - want).abs().max().item()
    seven = torch.full((1, 7), 0.8)
    naive = (seven - seven.mean(1, keepdim=True)) / (seven.std(1, keepdim=True, correction=0) + 1e-8)
    check("correctness", "compare", off < 1e-6 and (s.compare(seven) == 0).all() and naive.abs().min() > 0.5 and (s.compare(torch.ones(3, 1)) == 0).all(),
          f"six typed groups, largest difference {off:.0e}; seven equal rewards of 0.8 get 0, a program that divides by the scatter plus 1e-8 gives {naive[0, 0]:.2f} to all of them")

    # ------------------------------------------------------------ the average pull of a group, over all possible groups
    theta, pay = torch.tensor([0.2, -0.5, 0.9, -1.4], dtype=torch.float64), torch.tensor([1.0, 0, 0, 1], dtype=torch.float64)
    p = theta.softmax(0)
    share = (p @ pay).item()
    slope = p * pay - p * share                                                    # the derivative of p @ pay
    worst, table = 0, []
    for group in (2, 3, 4, 6):
        every = torch.cartesian_prod(*[torch.arange(4)] * group)
        chance, own = p[every].prod(1), torch.eye(4, dtype=torch.float64)[every] - p                                    # derivative of ln p
        plain = pay[every] - pay[every].mean(1, keepdim=True)
        for weight, factor in ((plain, 1 - 1 / group), (s.compare(pay[every]), s.pull(share, group))):
            mean = (chance[:, None, None] * weight[:, :, None] * own).mean(1).sum(0)
            worst = max(worst, (mean - factor * slope).abs().max().item())
        table.append(round(s.pull(share, group), 3))
    rare = s.pull(1e-7, 8)
    check("correctness", "pull", worst < 1e-12 and abs(s.pull(0.3, 2) - 1) < 1e-12 and abs(rare - math.sqrt(7)) < 1e-4 and abs(s.pull(0.5, 400) - 2 * (1 - 1 / 800)) < 1e-4,
          f"up to 4096 groups, largest difference {worst:.0e}; factors {table} at a share of {share:.3f}; for a rare success {rare:.4f}, by hand {math.sqrt(7):.4f}")

    # ------------------------------------------------------------ the loss
    new, old, first, chosen = tiny()
    weight, new = torch.tensor([1.5, -0.5, -1.2, 0.2], dtype=torch.float64), new.requires_grad_()
    args = (weight, chosen, 0.2, 0.3)
    loss = s.grpo_loss(new, old, first, *args)
    plain = lambda table: by_loops(table.tolist(), old.tolist(), first.tolist(), weight.tolist(), chosen.tolist(), 0.2, 0.3)
    ours, numeric = torch.autograd.grad(loss, new)[0], torch.zeros_like(new)
    with torch.no_grad():
        for i, t in itertools.product(*map(range, new.shape)):
            up, down = new.clone(), new.clone()
            up[i, t] += 1e-6
            down[i, t] -= 1e-6
            numeric[i, t] = (plain(up) - plain(down)) / 2e-6
        ratio = (new - old).exp()[chosen]
    off, bent = abs(loss.item() - plain(new)), (ours - numeric).abs().max().item()
    check("correctness", "loss", off < 1e-12 and bent < 1e-8 and (ratio > 1.2).any() and (ratio < 0.8).any(), f"loss {loss.item():.6f}, by loops {plain(new):.6f}; slopes differ by {bent:.0e} at most; ratios from {ratio.min():.2f} to {ratio.max():.2f}")

    # ------------------------------------------------------------ the whole slope, through the network
    draw = torch.Generator().manual_seed(51)
    torch.manual_seed(51)
    small, start = text.Writer(size=8, blocks=1, heads=2).double(), text.Writer(size=8, blocks=1, heads=2).double()
    problems = [(12, 34)] * 3 + [(7, 8)] * 3
    ids = text.encode(["12+34=46.", "12+34=36,46.", "12+34=36.", "7+8=15.", "7+8=5.", "7+8=5,15."])
    pay = checked.reward_of(checked.right_end)(problems, ids)
    weight, mask = s.compare(pay.view(2, 3)).flatten().double(), text.own(ids)[:, 1:]
    with torch.no_grad():
        old, first = text.log_probs(small, ids), text.log_probs(start, ids)
        for w in small.parameters():
            w += 0.05 * torch.randn(w.shape, generator=draw, dtype=torch.float64)
    way = [torch.randn(w.shape, generator=draw, dtype=torch.float64) for w in small.parameters()]
    whole = lambda: s.grpo_loss(text.log_probs(small, ids), old, first, weight, mask, 0.2, 0.05)
    ours = sum((a * b).sum().item() for a, b in zip(torch.autograd.grad(whole(), list(small.parameters())), way))

    def by_hand():
        """Reads the probabilities from the network one token at a time."""
        table = [[], [], []]
        texts = text.decode(ids)
        for model in (small, start):
            rows = []
            for row in texts:
                begin = row.index("=") + 1
                rows.append([model(text.encode([row[:t]], t))[0, -1].log_softmax(0)[text.TOKENS.index(row[t])].item() for t in range(begin, len(row))])
            table[0 if model is small else 2] = rows
        table[1] = [old[i, mask[i]].tolist() for i in range(len(ids))]
        return by_loops(*table, weight.tolist(), [[True] * len(r) for r in table[0]], 0.2, 0.05)
    ends = []
    with torch.no_grad():
        for sign in (1, -2):
            for w, d in zip(small.parameters(), way):
                w += sign * 1e-5 * d
            ends.append(by_hand())
        for w, d in zip(small.parameters(), way):
            w += 1e-5 * d
        value = whole().item() - by_hand()
    numeric = (ends[0] - ends[1]) / 2e-5
    counts = mask.sum(1).tolist()
    check("correctness", "slope", abs(ours / numeric - 1) < 1e-6 and abs(value) < 1e-12 and counts == [3, 6, 3, 3, 2, 5] and weight.abs().max() > 0,
          f"{ours:.8f}, from the change of the loss {numeric:.8f}; tokens of the six answers {counts}")

    # ------------------------------------------------------------ the mask
    with torch.no_grad():
        logs = text.log_probs(small, ids)
        after, stop = logs.clone(), logs.clone()
        after[~mask] = -7.0                                                        # whatever stands outside the answers
        last = [len(row) - 2 for row in text.decode(ids)]                          # the entry of the full stop: token t has entry t - 1
        stop[range(len(ids)), last] += 0.1
        run = lambda table: s.grpo_loss(table, old, first, weight, mask, 0.2, 0.0).item()
        same, moved = run(after) - run(logs), run(stop) - run(logs)
    check("correctness", "mask", same == 0 and abs(moved) > 1e-4, f"changing all places outside the answers changes the loss by {same}, changing the full stops by {moved:.4f}")

    # ------------------------------------------------------------ the distance to the first writer
    a, b = torch.tensor([0.3, -1.0, 0.8, 0.1], dtype=torch.float64), torch.tensor([-0.2, 0.4, 0.5, 0.0], dtype=torch.float64)
    q, p = a.softmax(0), b.softmax(0)
    mean = (q * s.stay(q.log(), p.log())).sum().item()
    far = (q * (q / p).log()).sum().item()
    a.requires_grad_()
    fixed = torch.autograd.grad((q.detach() * s.stay(a.log_softmax(0), p.log())).sum(), a)[0]
    away = q.detach() - p                                                          # the slope of the KL divergence from p to q, the other way round
    full = torch.autograd.grad((a.softmax(0) * (a.log_softmax(0) - p.log())).sum(), a)[0]
    check("correctness", "stay", abs(mean - far) < 1e-12 and (fixed - away).abs().max() < 1e-12 and (fixed - full).abs().max() > 0.01 and s.stay(torch.zeros(1), torch.zeros(1)) == 0,
          f"mean {mean:.6f}, KL divergence {far:.6f}; its slope with the written tokens held fixed is that of the other KL divergence, difference {(fixed - away).abs().max():.0e}, to the slope of this one {(fixed - full).abs().max():.3f}")

    # ------------------------------------------------------------ the noise
    rng = np.random.default_rng(7)
    p, r, x = [], [], []
    for size in (3, 5, 2, 4):
        q = rng.dirichlet(np.ones(size))
        v = rng.normal(size=(size, 6))
        p.append(q)
        r.append((rng.random(size) < 0.5).astype(float) if size > 2 else np.array([1.0, 0.0]))
        x.append(v - q @ v)                                                         # slopes of ln p have the average 0
    inner = np.concatenate(x) @ np.concatenate(x).T
    true = np.mean([q @ (b[:, None] * v) for q, b, v in zip(p, r, x)], 0)
    gaps, repeats = [], 20_000 if smoke else 200_000
    for group, answers in ((2, 8), (4, 8), (3, 12)):
        total = np.zeros((repeats, 6))
        for _ in range(answers // group):
            which = rng.integers(4, size=repeats)
            for k in range(4):
                rows = which == k
                got = rng.choice(len(p[k]), (rows.sum(), group), p=p[k])
                away = r[k][got] - r[k][got].mean(1, keepdims=True)
                total[rows] += (away[:, :, None] * x[k][got]).sum(1) / (group - 1)       # n - 1 in place of n: no shrinking
        total /= answers // group
        square = ((total - true) ** 2).sum(1)
        gaps.append((square.mean() / (true @ true) - s.noise(p, r, inner, group, answers)) / (square.std() / math.sqrt(repeats) / (true @ true)))
    check("correctness", "noise", np.abs(gaps).max() < 4, f"{repeats} simulated rounds for three group sizes, {np.round(gaps, 1).tolist()} standard errors off")

    # ------------------------------------------------------------ what the loop does
    writer, seen = text.load(1), []
    loss_of = lambda *a: seen.append(a[:6]) or s.grpo_loss(*a)
    kept = []
    s.train(writer, checked.reward_of(checked.right_end), 1, questions=4, group=4, steps=2, seed=3, watch=lambda now, data: kept.append(data), loss_of=loss_of)
    data = kept[0]
    asked = text.decode(data["ids"])
    ordered = all(len({t.split("=")[0] for t in asked[i:i + 4]}) == 1 for i in range(0, 16, 4)) and len({t.split("=")[0] for t in asked}) == 4
    ends_with = lambda t: t.split("=")[1].split(",")[-1]                              # the last number with its full stop, by another way than numbers()
    by_hand = [float(ends_with(t) == f"{sum(map(int, t.split('=')[0].split('+')))}.") for t in asked]
    one, two = ((a[0] - a[1]).abs().max().item() for a in seen)
    mean = data["weight"].view(4, 4).mean(1).abs().max().item()
    check("correctness", "loop", ordered and data["pay"].tolist() == by_hand and one < 1e-5 and two > 1e-3 and mean < 1e-6, f"four questions with four answers each; new against stored logarithms: {one:.0e} apart in the first step, {two:.3f} in the second; the weights of a group add up to {mean:.0e}")


# ---------------------------------------------------------------- the noise of the real writer, from all its answers
def slopes(writer, problems, least):
    """For each problem the probabilities of its answers and their rewards, all inner products of the slopes of ln p, and how much of the probability was found."""
    p, r, x, kept = [], [], [], []
    weights = list(writer.parameters())
    for q in problems:
        found = checked.every_answer(writer, q, least)
        for answer in found:
            logs = text.log_probs(writer, text.encode([text.question(q) + answer]).to(weights[0].device))
            x.append(torch.cat([g.flatten() for g in torch.autograd.grad(logs.sum(), weights)]).cpu())
        v = np.array(list(found.values()))
        p.append(v / v.sum())
        kept.append(v.sum())
        r.append(np.array([float(checked.right_end(q, a)) for a in found]))
    inner, parts = np.zeros((len(x), len(x))), range(0, len(x), 200)               # in parts, because all slopes together need more than a gigabyte
    for i in parts:
        rows = torch.stack(x[i:i + 200]).to(weights[0].device)
        for j in parts:
            inner[i:i + 200, j:j + 200] = (rows @ torch.stack(x[j:j + 200]).to(rows.device).T).double().cpu().numpy()
    return p, r, inner, kept


def one_answer(p, r, inner, baseline):
    """The noise with one answer for each question, times the number of answers. baseline gives one number for each question."""
    ends = np.cumsum([0] + [len(q) for q in p])
    w = np.concatenate([a * (b - a @ b) for a, b in zip(p, r)]) / len(p)
    true = w @ inner @ w
    each = [a @ ((b - c) ** 2 * np.diag(inner)[s_:e]) for a, b, c, s_, e in zip(p, r, baseline, ends[:-1], ends[1:])]
    return (np.mean(each) - true) / true


def measure_noise(number):
    share_card()
    writer, rng, out = text.load(number, device), np.random.default_rng(3), {}
    half = 4 if smoke else 20
    three, four = text.problems(2 * half, 3, rng), text.problems(half, 4, rng)
    for name, problems, least in (("three", three, 1e-3), ("mixed", three[:half] + four, 3e-3 if number in (0, 4) else 1e-3)):
        p, r, inner, kept = slopes(writer, problems, least)
        share = [a @ b for a, b in zip(p, r)]
        out[name] = {"groups": [[g, s.noise(p, r, inner, g, 1)] for g in GROUPS], "batch": one_answer(p, r, inner, [np.mean(share)] * len(p)), "value": one_answer(p, r, inner, share), "none": one_answer(p, r, inner, [0] * len(p)), "share": share, "answers": len(inner), "kept": [np.mean(kept), np.mean(kept[half:])]}
    return out


# ---------------------------------------------------------------- the trainings
def batch_average(pay):
    return pay - pay.mean()


def group_average(pay):
    return pay - pay.mean(1, keepdim=True)


def other_questions(pay):
    """A mistake: the answers of one question are spread over different groups."""
    return s.compare(pay.flatten().view(pay.shape[1], -1).T).T.reshape(pay.shape)


def stored_too_late(new, old, *rest):
    """A mistake: the old probabilities are those of the present writer in every step."""
    return s.grpo_loss(new, new.detach(), *rest)


def without_stop(new, old, first, weight, chosen, *rest):
    """A mistake: the mask leaves out the full stop. An answer that is only a full stop keeps it, else its average would be 0 / 0."""
    last = chosen & (chosen.cumsum(1) == chosen.sum(1, keepdim=True)) & (chosen.sum(1, keepdim=True) > 1)
    return s.grpo_loss(new, old, first, weight, chosen & ~last, *rest)


def small_scatter(pay):
    """A mistake: nothing special for groups with equal rewards."""
    return (pay - pay.mean(1, keepdim=True)) / (pay.std(1, keepdim=True, correction=0) + 1e-8)


WAYS = {"one": dict(questions=512, group=1, compare=batch_average), "average": dict(compare=group_average), "grpo": {}, "grpo 2": dict(questions=256, group=2), "grpo 32": dict(questions=16, group=32)}
WRONG = {"right": {}, "stored too late": dict(loss_of=stored_too_late), "without stop": dict(loss_of=without_stop), "other questions": dict(compare=other_questions), "small scatter": dict(questions=73, group=7, compare=small_scatter)}


def look(writer, digits):
    problems = text.problems(TEST, digits, np.random.default_rng(511), test=True)
    ids = text.write(writer, [text.question(p) for p in problems], generator=torch.Generator(device).manual_seed(512))
    return checked.reward_of(checked.right_end)(problems, ids).mean().item()


def study(job):
    """One training. Returns the share of right answers now and then."""
    share_card()
    seed, digits, name = job
    writer, marks, extra, begin = text.load(seed, device), [], [], time.time()                 # the seed of the training is 10 more, so no run repeats a pilot
    reward = checked.reward_of(checked.right_end)

    def watch(now, data=None):                                        # called before the steps of round now
        if now - 1 in MARKS:
            marks.append([(now - 1) * 512, *(look(writer, d) for d in digits)])
        if name == "grpo" and data:
            extra.append(data["pay"].view(-1, 8).cpu().int().tolist())
    if name == "critic":
        rlhf = chapter("48-rlhf")
        plain = rlhf.text.problems
        rlhf.text.problems = lambda count, _, rng: [p for d in digits for p in plain(count // len(digits), d, rng)]     # the same mixture for the loop of chapter 48
        rlhf.train(writer, reward, 0.0, ROUNDS, questions=64 if smoke else 512, seed=seed + 10, watch=lambda now, data: watch(now + 1))
    else:
        how = (WAYS | WRONG)[name]
        pays = (lambda problems, ids: torch.full((len(ids),), 0.8, device=ids.device)) if name == "small scatter" else reward
        if smoke:
            how = how | dict(questions=64 // how.get("group", 8))
        s.train(writer, pays, SHORT if name in WRONG and name != "grpo" else ROUNDS, digits=digits, seed=seed + 10, watch=watch, **how)
    watch((SHORT if name in WRONG else ROUNDS) + 1)
    few = text.problems(200, digits[-1], np.random.default_rng(513), test=True)
    final = text.answers(text.write(writer, [text.question(p) for p in few], generator=torch.Generator(device).manual_seed(514)))
    print(f"      writer {seed}, {digits}, {name}: {np.round(marks[-1], 3).tolist()} {final[0]}; {time.time() - begin:.0f} s", flush=True)
    return {"seed": seed, "digits": digits, "name": name, "marks": marks, "tokens": np.mean([len(a) for a in final]), "written": [[*p, a] for p, a in zip(few[:10], final)], "pay": extra if seed == 1 and len(digits) == 2 else []}


def caught(check):
    """Every wrong program of the text fails a test with a known answer, and the right one passes all of them."""
    new, old, first, chosen = tiny()
    weight = torch.tensor([1.5, -0.5, -1.2, 0.2], dtype=torch.float64)
    truth = by_loops(new.tolist(), old.tolist(), first.tolist(), weight.tolist(), chosen.tolist(), 0.2, 0.0)
    groups, root = torch.tensor([[1.0, 0, 0, 0], [1, 1, 1, 1]]), math.sqrt(3)
    want = torch.tensor([[root, -1 / root, -1 / root, -1 / root], [0.0] * 4])
    equal = torch.full((1, 7), 0.8)


    def bend(loss_of):
        """The slope in the first step, where the new probabilities are the old ones."""
        now = old.clone().requires_grad_()
        return torch.autograd.grad(loss_of(now, old, first, weight, chosen, 0.2, 0.0), now)[0]
    flat = [f(old, old, first, weight, chosen, 0.2, 0.0).item() for f in (s.grpo_loss, without_stop)]
    tests = {"loss": lambda way: abs(way.get("loss_of", s.grpo_loss)(new, old, first, weight, chosen, 0.2, 0.0).item() - truth) < 1e-12,
             "groups": lambda way: (way.get("compare", s.compare)(groups) - want).abs().max() < 1e-6,
             "equal": lambda way: way.get("compare", s.compare)(equal).abs().max() == 0,
             "first step": lambda way: (bend(way.get("loss_of", s.grpo_loss)) - bend(s.grpo_loss)).abs().max() < 1e-12}
    failed = {name: [test for test, passes in tests.items() if not passes(way)] for name, way in WRONG.items()}
    want_failed = {"right": [], "stored too late": ["loss"], "without stop": ["loss", "first step"], "other questions": ["groups"], "small scatter": ["equal"]}
    check("correctness", "caught", failed == want_failed and max(abs(v + weight.mean().item()) for v in flat) < 1e-12, f"{failed}; the value of the loss in the first step is minus the average weight with both masks")


def main():
    torch.set_num_threads(1)
    share_card()
    results = {"checks": []}

    def check(kind, name, ok, detail):
        results["checks"].append({"id": f"51-{name}", "kind": kind, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {kind:11s} {name}: {detail}", flush=True)

    correct(check)
    results["residue"] = [[where, rows, small_scatter(torch.full((rows, 7), 0.8, device=where))[0, 0].item()] for where in dict.fromkeys(("cpu", device)) for rows in (1, 73)]
    print("      seven equal rewards of 0.8, divided without care:", results["residue"])
    check("correctness", "solutions", exercise.grade(solutions) == [], f"problems found: {exercise.grade(solutions)}")
    caught(check)

    jobs = [(seed, (3, 4), name) for seed in range(5) for name in (*WAYS, "critic")] + [(seed, (3,), name) for seed in range(5) for name in ("one", "grpo", "critic")] + [(seed, (3,), name) for seed in range(5) for name in WRONG]
    if smoke:
        jobs = [(0, (3, 4), name) for name in (*WAYS, "critic")] + [(0, (3,), name) for name in WRONG]
    begin, old = time.time(), json.loads((here / "results.json").read_text()) if again else None
    if again:
        results["noise"], results["runs"] = old["noise"], old["runs"]
    elif smoke:
        results["noise"], results["runs"] = [measure_noise(0)], [study(job) for job in jobs]
    else:
        with torch.multiprocessing.get_context("spawn").Pool(2) as pool:
            results["noise"] = pool.map(measure_noise, range(5), chunksize=1)
            print(f"      noise: {time.time() - begin:.0f} s", flush=True)
            results["runs"] = pool.map(study, jobs, chunksize=1)
    print(f"      all trainings: {time.time() - begin:.0f} s")
    save = lambda: (here / ("results.smoke.json" if smoke else "results.json")).write_text(json.dumps(results, default=float) + "\n")
    save()
    report(results, check)
    save()
    raise SystemExit(any(not c["pass"] for c in results["checks"] if c["kind"] == "correctness"))


def err(d):
    return np.std(d, ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0


def open_model():
    """The numbers of the text about the open model, from the files that open_model.py and collapse.py wrote."""
    if not (here / "results.collapse.json").exists():
        return {}
    data, fell = (json.loads((here / f"results.{name}.json").read_text()) for name in ("open", "collapse"))
    rows = [data["before"], data["asked"], *(run["after"] for run in data["runs"])]
    asked = np.array(data["asked"]["greedy"]["each"])
    ahead = [np.array(row["greedy"]["each"]) - asked for row in rows[2:]]
    curve = [c["right"] for c in data["runs"][1]["curve"]]
    return {"open": ([[100 * row[way]["right"] for way in ("greedy", "sampled")] for row in rows], [[62.3, 62.5], [70.9, 68.9], [85.9, 82.2], [69.7, 67.6], [92.8, 89.5]], 0.051),
            "open tokens": ([row["greedy"]["tokens"] for row in rows], [134, 5, 5, 13, 13], 0.5), "open ahead": ([100 * d.mean() for d in ahead], [15, -1, 22], 0.5), "open errors": ([100 * err(d) for d in ahead], [2, 2, 2], 0.3),
            "fall": ([100 * curve[32], 100 * curve[33], sum(c < 0.03 for c in curve)], [79, 0, 30], 0.5), "dip": ([100 * curve[11], 100 * curve[14]], [45, 89], 0.5),
            "collapse": ([24 * fell[k]["right"] for k in ("before", "after", "a tenth of the step", "after, with the first vector from before", "before, with the first vector from after")], [19, 0, 0, 19, 0], 0.01),
            "random steps": (np.array(sorted((fell[f"random step {k}"]["first"], 24 * fell[f"random step {k}"]["right"]) for k in range(1, 9)))[[0, 1, 7]].T, [[23, 53, 221], [0, 16, 19]], 0.5), "first vector": ([fell[k]["first"] for k in ("before", "after")], [109, 16], 0.5), "first untouched": ([fell["untouched"]["first"]], [1700], 50)}


def report(results, check):
    """The numbers of the text and the predictions."""
    noise, runs = results["noise"], results["runs"]
    of = lambda digits, name: np.array([r["marks"] for r in sorted(runs, key=lambda r: r["seed"]) if tuple(r["digits"]) == digits and r["name"] == name])      # writer, mark, (answers, right for each kind of sum)
    both, three = (3, 4), (3,)
    for kind in ("three", "mixed"):
        for i, n in enumerate(noise):
            n = n[kind]
            print(f"      noise {kind} writer {i}: groups {[(g, round(v)) for g, v in n['groups']]}, one answer: batch average {n['batch']:.0f}, value {n['value']:.0f}, nothing {n['none']:.0f}; {n['answers']} answers with {n['kept'][0]:.3f} of the probability, in the second half of the sums {n['kept'][1]:.3f}")
    results["parts"] = {kind: [np.linalg.solve([[g, 1, 1 / (g - 1)] for g, _ in n[kind]["groups"][:3]], [v for _, v in n[kind]["groups"][:3]]).tolist() for n in noise] for kind in ("three", "mixed")}       # D, W and B of the text
    fits = max(abs(d * g + w + b / (g - 1) - v) / v for kind in results["parts"] for (d, w, b), n in zip(results["parts"][kind], noise) for g, v in n[kind]["groups"])
    print(f"      three parts of the noise, writer 0: {({k: np.round(v[0], 1).tolist() for k, v in results['parts'].items()})}, least noise at {({k: [round(1 + math.sqrt(b / d), 1) for d, _, b in v] for k, v in results['parts'].items()})}; the other group sizes agree to {fits:.0e}")
    for digits in (both, three):
        for name in dict.fromkeys(r["name"] for r in runs if tuple(r["digits"]) == digits):
            m = of(digits, name)
            print(f"      {digits} {name:15s} average {np.round(100 * m.mean(0), 1)[:, 1:].T.tolist()} ends {np.round(100 * m[:, -1, 1:], 1).T.tolist()}")
    good, poor = [1, 2, 3], [0, 4]
    TEXT = {"pull": ([s.pull(0.5, 8), s.pull(0.01, 8), s.pull(0.5, 64), s.pull(0.01, 64)], [1.9, 2.6, 2.0, 6.7], 0.05), "weights": ([math.sqrt(7), math.sqrt(1), math.sqrt(6)], [2.65, 1, 2.4], 0.051)}
    if not smoke:
        m = {(d, k): 100 * of(d, k) for d in (both, three) for k in dict.fromkeys(r["name"] for r in runs if tuple(r["digits"]) == d)}
        se = lambda a, b: [np.mean(a - b), err(a - b)]
        first, second = noise[0]["three"], noise[0]["mixed"]
        get = lambda n, g: dict(map(tuple, n["groups"]))[g]
        ends = {k: m[both, k][:, -1] for k in ("one", "grpo", "critic", "average")}
        TEXT |= {"parts": ([*results["parts"]["three"][0], 1 + math.sqrt(results["parts"]["three"][0][2] / results["parts"]["three"][0][0])], [8, 62, 67, 3.9], 0.5),
                 "noise": ([first["batch"], get(second, 4), second["batch"], second["value"], 100 * np.mean(second["share"][:20]), 100 * np.mean(second["share"][20:])], [61, 340, 507, 228, 57, 4], 0.51),
                 "training": ([[m[both, k][:, i, 1].mean() for k in ("one", "grpo", "critic")] for i in (2, 4)], [[95.5, 94.7, 95.4], [99.4, 98.9, 99.1]], 0.051),
                 "four digits": ([[ends[k][rows, 2].mean() for k in ("one", "grpo", "critic")] for rows in (good, poor)], [[92.9, 89.9, 93.9], [0.0, 6.6, 7.6]], 0.051),
                 "one and grpo": (se(ends["one"][good, 2], ends["grpo"][good, 2]), [3.0, 1.0], 0.051), "critic and grpo": (se(ends["critic"][good, 2], ends["grpo"][good, 2]), [4.0, 0.9], 0.051),
                 "three alone": (se(m[three, "one"][:, 2, 1], m[three, "grpo"][:, 2, 1]), [0.7, 0.2], 0.051), "sizes": ([m[both, k][:, 2, 1].mean() for k in ("grpo 2", "grpo", "grpo 32")], [94.4, 94.7, 86.5], 0.051),
                 "scatter": ([np.mean(m[both, "grpo"][:, i, 1] - m[both, "average"][:, i, 1]) for i in (2, 4)], [0.2, 0.3], 0.051),
                 "wrong": ([[m[three, k][:, -1, 1].min(), m[three, k][:, -1, 1].max()] for k in WRONG], [[98, 99], [94, 98], [98, 99], [96, 100], [1, 15]], 0.51),
                 "too late": (se(m[three, "right"][:, -1, 1], m[three, "stored too late"][:, -1, 1]), [1.7, 0.7], 0.051), "residue": ([results["residue"][0][2], results["residue"][-1][2]], [-0.86, -6], 0.05),
                 "junk": ([float("5940+4582=10000000000,10,13000000,170307" in [f"{a}+{b}={t}" for a, b, t in r["written"]]) for r in runs if r["seed"] == 0 and r["name"] == "one" and len(r["digits"]) == 2], [1.0], 0)}
    TEXT |= open_model()
    differ = {k: np.round(np.array(v, float), 3).tolist() for k, (v, want, room) in TEXT.items() if np.abs(np.array(v, float) - want).max() > room}
    check("correctness", "text", not differ, str(differ or f"{len(TEXT)} entries agree"))
    if smoke:
        return
    ends = {name: of(both, name)[:, -1, 1:] for name in (*WAYS, "critic")}
    at = lambda digits, name, answers: of(digits, name)[:, of(digits, name)[0, :, 0].tolist().index(answers), 1]
    check("prediction", "P1", ends["one"][poor, 1].max() < 0.02 and ends["grpo"][poor, 1].min() > 0.05, f"right with four digits, writers 0 and 4: one answer and the batch average {np.round(ends['one'][poor, 1], 3).tolist()}, GRPO {np.round(ends['grpo'][poor, 1], 3).tolist()}")
    d = ends["critic"][good, 1] - ends["grpo"][good, 1]
    check("prediction", "P2", d.mean() > 0, f"critic minus GRPO, four digits, writers 1 to 3: {np.round(100 * d, 1).tolist()} points, average {100 * d.mean():.1f} +- {100 * err(d):.1f}")
    d = at(both, "grpo", 8192) - at(both, "grpo 32", 8192)
    check("prediction", "P3", d.mean() >= 0.03, f"groups of 8 minus groups of 32, three digits, after 8192 answers: {100 * d.mean():.1f} +- {100 * err(d):.1f} points")
    d = [at(both, "grpo", k) - at(both, "average", k) for k in (8192, 512 * ROUNDS)]
    check("prediction", "P4", max(abs(x.mean()) for x in d) < 0.02, f"with minus without the scatter, three digits: {[f'{100 * x.mean():.1f} +- {100 * err(x):.1f}' for x in d]} points")
    d = at(three, "one", 8192) - at(three, "grpo", 8192)
    check("prediction", "P5", 0 < d.mean() < 0.03, f"one answer for each sum minus GRPO, only three digits, after 8192 answers: {100 * d.mean():.1f} +- {100 * err(d):.1f} points")
    wrong = {name: of(three, name)[:, -1, 1] for name in WRONG}
    check("prediction", "P6", min(wrong[name].min() for name in list(WRONG)[1:4]) > 0.90 and wrong["small scatter"].max() < 0.55, str({k: np.round(v, 3).tolist() for k, v in wrong.items()}))
    best = {kind: [min(n[kind]["groups"], key=lambda x: x[1])[0] for n in noise] for kind in ("three", "mixed")}
    eight = {kind: [dict(map(tuple, n[kind]["groups"]))[8] / n[kind]["batch"] for n in noise] for kind in ("three", "mixed")}
    check("prediction", "P7", all(3 <= b <= 8 for v in best.values() for b in v) and min(eight["three"]) > 1 and max(eight["mixed"][0], eight["mixed"][4]) < 1, f"least noise with groups of {best}; groups of 8 against one answer with the batch average {({k: np.round(v, 2).tolist() for k, v in eight.items()})}")


if __name__ == "__main__":
    main()
