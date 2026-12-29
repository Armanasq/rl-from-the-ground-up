"""The code of chapter 49, in the order of the text. Needs NumPy and PyTorch, the writer of chapter 46, the pairs of chapter 47 and the exact solution of chapter 48.

    python scratch.py            # runs every example, about 15 seconds
"""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

here = Path(__file__).parent
spec = importlib.util.spec_from_file_location("rlhf48", here / "../48-rlhf/scratch.py")
rlhf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rlhf)
text, preferences = rlhf.text, rlhf.preferences


# ---------------------------------------------------------------- the two losses
def dpo_loss(gap, beta):
    """gap: ln(new probability / reference) of the preferred answer minus the same for the other one."""
    return -F.logsigmoid(beta * gap)


def ipo_loss(gap, beta):
    return (gap - 1 / (2 * beta)).square()


# ---------------------------------------------------------------- a list of answers
def fit_list(p, share, beta, loss=dpo_loss, steps=3000, rate=0.05):
    """The policy over a short list of answers that makes the loss small. share[i, j] is how often a pair is i preferred to j; all entries add up to 1."""
    first, share = torch.tensor(p).log(), torch.tensor(share)
    numbers = first.clone().requires_grad_()
    adam = torch.optim.Adam([numbers], lr=rate)
    slower = torch.optim.lr_scheduler.ExponentialLR(adam, 0.01 ** (1 / steps))
    for _ in range(steps):
        moved = numbers.log_softmax(0) - first
        adam.zero_grad()
        (share * loss(moved[:, None] - moved[None], beta)).sum().backward()
        adam.step()
        slower.step()
    return numbers.detach().softmax(0).numpy()


# ---------------------------------------------------------------- the writer
def log_prob(writer, ids):
    """The logarithm of the probability of each whole answer."""
    return text.log_probs(writer, ids).sum(1)


@torch.no_grad()
def log_prob_all(writer, ids):
    return torch.cat([log_prob(writer, part) for part in ids.split(2000)])


def train(writer, better, worse, beta, steps, loss=dpo_loss, batch=128, rate=1e-4, seed=0, reference=None, watch=None):
    """Changes the writer. better and worse are tables of tokens. Row i of one was preferred to row i of the other. Without a reference, the writer as it is now is the reference."""
    draw = torch.Generator(better.device).manual_seed(seed)
    first = log_prob_all(reference or writer, better) - log_prob_all(reference or writer, worse)      # the reference is needed only once
    adam = torch.optim.AdamW(writer.parameters(), lr=rate, weight_decay=0.0)
    slower = torch.optim.lr_scheduler.LinearLR(adam, 1.0, 0.1, steps)
    for step in range(steps):
        if watch:
            watch(step)
        rows = torch.randint(len(better), (batch,), device=better.device, generator=draw)
        new = log_prob(writer, torch.cat([better[rows], worse[rows]])).view(2, -1)
        adam.zero_grad()
        loss(new[0] - new[1] - first[rows], beta).mean().backward()
        nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
        adam.step()
        slower.step()
    if watch:
        watch(steps)
    return writer


def train_in_rounds(writer, compare, beta, rounds=6, steps=200, watch=None, **how):
    """compare(writer) returns a table of better and one of worse answers that the writer has just written. All pairs so far are used in every round."""
    reference, better, worse = copy.deepcopy(writer), [], []
    for now in range(rounds):
        for pairs, new in zip((better, worse), compare(writer)):
            pairs.append(new)
        train(writer, torch.cat(better), torch.cat(worse), beta, steps, seed=now, reference=reference, **how)
        if watch:
            watch(now)
    return writer


def ask_raters(writer, count, rng, digits=3, test=False, device="cpu"):
    """count pairs of answers of this writer, compared by careful raters, as two tables: the preferred answers and the others."""
    kept = [[], [], []]
    while len(kept[0]) < count:
        for whole, part in zip(kept, preferences.pairs(writer, text.problems(min(20_000, 2 * count), digits, rng, test))):
            whole += part
    problems, first, second = (whole[:count] for whole in kept)
    won = torch.tensor(preferences.rate(problems, first, second, rng), device=device)[:, None]
    x, y = preferences.texts(problems, first).to(device), preferences.texts(problems, second).to(device)
    return x.where(won, y), y.where(won, x)


if __name__ == "__main__":
    torch.set_num_threads(1)
    gap = torch.tensor(0.3 / 0.2).log() - torch.tensor(0.1 / 0.2).log()
    print(f"0.2 and 0.2 become 0.3 and 0.1: gap {gap:.3f}, loss {dpo_loss(gap, 1.0):.3f}, at the start {dpo_loss(torch.tensor(0.0), 1.0):.3f}")

    p, r = np.array([0.50, 0.15, 0.15, 0.10, 0.10]), np.array([0.0, 2.0, 2.0, 2.0, 0.0])
    share = p[:, None] * p[None] * preferences.sigmoid(r[:, None] - r[None])        # both answers drawn from the reference, then careful raters
    np.fill_diagonal(share, 0)
    print("from the scores:", rlhf.improve(p, r, 1.0).round(3), " from the pairs:", fit_list(p, share / share.sum(), 1.0, steps=500).round(3))
    always = np.array([[0.0, 1.0], [0.0, 0.0]])
    print("a pair that is always won, share of the winner: DPO", fit_list(np.array([0.5, 0.5]), always, 1.0, steps=500)[0].round(3), " IPO", fit_list(np.array([0.5, 0.5]), always, 1.0, ipo_loss, steps=500)[0].round(3))

    rng, writer = np.random.default_rng(49), text.load()
    torch.manual_seed(49)
    better, worse = ask_raters(writer, 150, rng)
    before = log_prob_all(writer, better), log_prob_all(writer, worse)
    train(writer, better, worse, 0.1, 15, batch=32)
    print(f"{len(better)} pairs, 15 steps: ln of the preferred answers {(log_prob_all(writer, better) - before[0]).mean():+.2f}, of the others {(log_prob_all(writer, worse) - before[1]).mean():+.2f}")
