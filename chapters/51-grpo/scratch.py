"""The code of chapter 51, in the order of the text. Needs NumPy and PyTorch, the writer of chapter 46 and the verifier of chapter 50.

    python scratch.py            # runs every example, about 15 seconds
"""
import copy
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

here = Path(__file__).parent
spec = importlib.util.spec_from_file_location("checked50", here / "../50-verifiable/scratch.py")
checked = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checked)
text = checked.text


# ---------------------------------------------------------------- the group as its own baseline
def compare(pay):
    """pay is [questions, group]. How far each answer lies above the average of its group, measured in the scatter of the group."""
    away = pay - pay.mean(1, keepdim=True)
    scatter = pay.std(1, keepdim=True, correction=0)
    same = pay.amax(1, keepdim=True) == pay.amin(1, keepdim=True)
    return torch.where(same, 0.0, away / torch.where(same, 1.0, scatter))


def pull(share, group):
    """How many times the slope of its share a question gets on average, if its answers are compared with compare() and paid with 1 or 0."""
    k = np.arange(group + 1)                                                      # the number of right answers
    chance = np.array([math.comb(group, i) * share ** i * (1 - share) ** (group - i) for i in range(group + 1)])
    return float(chance @ np.sqrt(k * (group - k))) / (group * share * (1 - share))


def noise(p, r, inner, group, answers):
    """Exact noise of the slope from groups with a plain average as the baseline, divided by the squared length of the true slope.

    For each question: p the probabilities of its answers, r their rewards. inner has the inner products of the slopes of ln p, for all answers of all questions.
    """
    ends = np.cumsum([0] + [len(x) for x in p])
    own, spread = [], []
    for q, (start, end) in enumerate(zip(ends[:-1], ends[1:])):
        k, away = inner[start:end, start:end], r[q] - p[q] @ r[q]
        length = np.diag(k) - 2 * k @ p[q] + p[q] @ k @ p[q]
        own.append((p[q] * away) @ k @ (p[q] * away))
        spread.append((p[q] @ (away ** 2 * length) - (group - 2) / (group - 1) * own[-1] + p[q] @ away ** 2 * (p[q] @ length) / (group - 1)) / group)
    w = np.concatenate([a * (b - a @ b) for a, b in zip(p, r)]) / len(p)
    true = w @ inner @ w
    return group / answers * (np.mean(own) - true + np.mean(spread)) / true


# ---------------------------------------------------------------- the loss
def per_answer(table, chosen):
    """Average over the tokens of each answer, then over the answers. chosen is True where the writer had a choice."""
    return ((table * chosen).sum(1) / chosen.sum(1)).mean()


def stay(new, first):
    """For each token an estimate of the distance to the first writer. Never negative."""
    log = first - new
    return log.exp() - 1 - log


def grpo_loss(new, old, first, weight, chosen, clip=0.2, beta=0.0):
    """new, old and first are logarithms of the probabilities of the written tokens, [answers, tokens]. weight has one number for each answer."""
    ratio, weight = (new - old).exp(), weight[:, None]
    gain = torch.minimum(ratio * weight, ratio.clamp(1 - clip, 1 + clip) * weight)
    return -per_answer(gain - beta * stay(new, first), chosen)


# ---------------------------------------------------------------- the loop
def train(writer, reward, rounds, questions=64, group=8, steps=4, rate=1e-4, clip=0.2, beta=0.0, digits=(3,), seed=0, watch=None, compare=compare, loss_of=grpo_loss):
    """Changes the writer. reward(problems, ids) returns one number for each row. watch(round, data) sees what was written in each round."""
    device, rng = next(writer.parameters()).device, np.random.default_rng(seed)
    draw = torch.Generator(device).manual_seed(seed)
    reference = copy.deepcopy(writer) if beta else None
    adam = torch.optim.AdamW(writer.parameters(), lr=rate, weight_decay=0.0)
    for now in range(rounds):
        problems = [p for k in digits for p in text.problems(questions // len(digits), k, rng)]
        asked = [p for p in problems for _ in range(group)]                        # the answers to one question stand together
        ids = text.write(writer, [text.question(p) for p in asked], generator=draw)
        chosen, pay = text.own(ids)[:, 1:], reward(asked, ids)
        weight = compare(pay.view(-1, group)).flatten()
        with torch.no_grad():
            old = text.log_probs(writer, ids)
            first = text.log_probs(reference, ids) if beta else old
        if watch:
            watch(now + 1, {"asked": asked, "ids": ids, "pay": pay, "weight": weight})
        for _ in range(steps):
            loss = loss_of(text.log_probs(writer, ids), old, first, weight, chosen, clip, beta)
            adam.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
            adam.step()
    return writer


if __name__ == "__main__":
    torch.set_num_threads(1)
    np.set_printoptions(precision=3, suppress=True)
    pay = torch.tensor([[1.0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0]])
    print("minus the average of the batch:", (pay[:2] - pay[:2].mean()).tolist())
    print("minus the average of the group:", (pay - pay.mean(1, keepdim=True)).tolist())
    print("in units of the scatter:", compare(pay).numpy())
    equal = torch.full((1, 7), 0.8)
    print("seven rewards of 0.8, divided without care:", ((equal - equal.mean(1, keepdim=True)) / (equal.std(1, keepdim=True, correction=0) + 1e-8)).numpy())
    for share in (0.01, 0.1, 0.5, 0.9):
        print(f"pull at a share of {share}, groups of 2, 8 and 64:", np.array([pull(share, group) for group in (2, 8, 64)]))
    old = torch.log(torch.tensor([[0.5, 0.4, 0.0001], [0.5, 0.9, 0.3]]))
    new, chosen = torch.log(torch.tensor([[0.65, 0.4, 0.9], [0.25, 0.9, 0.3]])), torch.tensor([[True, True, False], [True, True, True]])
    print("a small loss, by hand -0.083:", round(grpo_loss(new, old, old, torch.tensor([1.0, -1.0]), chosen).item(), 4))
    print("distance of single tokens to the first writer:", stay(new, old)[:, 0].numpy())
    writer = text.load()
    train(writer, checked.reward_of(checked.right_end), 4, questions=8, watch=lambda now, data: print(f"round {now}: {data['pay'].mean():.2f} right, {(data['weight'].view(-1, 8) != 0).any(1).sum()} of 8 groups teach"))
