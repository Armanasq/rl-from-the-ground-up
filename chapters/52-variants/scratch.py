"""The code of chapter 52, in the order of the text. Needs NumPy and PyTorch, the loop of chapter 51, the verifier of chapter 50 and the writer of chapter 46.

    python scratch.py            # runs every example, about 15 seconds
"""
import copy
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).parent
spec = importlib.util.spec_from_file_location("group51", here / "../51-grpo/scratch.py")
grpo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grpo)
checked, text = grpo.checked, grpo.text


# ---------------------------------------------------------------- other comparisons
def minus_average(pay):
    return pay - pay.mean(1, keepdim=True)


def leave_one_out(pay):
    """Each reward minus the average of the other answers to the same question."""
    others = (pay.sum(1, keepdim=True) - pay) / (pay.shape[1] - 1)
    return pay - others


def average_weight(share, group, scatter):
    """The weight that a right and a wrong answer get on average, over everything that the other answers of the group can be."""
    k = np.arange(group)                                                          # the number of right ones among the others
    chance = np.array([math.comb(group - 1, i) * share ** i * (1 - share) ** (group - 1 - i) for i in k])
    if scatter:
        return chance @ np.sqrt((group - 1 - k) / (k + 1)), -chance @ np.sqrt(k / (group - k))
    return chance @ (1 - (k + 1) / group), -chance @ (k / group)


# ---------------------------------------------------------------- other losses, all with the arguments of grpo_loss()
def clipped(ratio, weight, low, high):
    return torch.minimum(ratio * weight, ratio.clamp(1 - low, 1 + high) * weight)


def rloo_loss(new, old, first, weight, chosen, clip=0.2, beta=0.0):
    """No ratio, no clip, no average over the tokens."""
    return -((new * chosen).sum(1) * weight).mean() / text.WIDTH


def dr_grpo_loss(new, old, first, weight, chosen, clip=0.2, beta=0.0):
    gain = clipped((new - old).exp(), weight[:, None], clip, clip)
    return -(gain * chosen).sum(1).mean() / text.WIDTH                             # the same number for every answer


def dapo_loss(new, old, first, weight, chosen, clip=0.2, beta=0.0, high=0.28):
    gain = clipped((new - old).exp(), weight[:, None], clip, high)
    used = chosen & (weight != 0)[:, None]                                         # groups with equal rewards are left out
    return -(gain * used).sum() / used.sum().clamp(min=1)


def gspo_loss(new, old, first, weight, chosen, clip=0.03, beta=0.0):
    ratio = (((new - old) * chosen).sum(1) / chosen.sum(1)).exp()                  # one ratio for the whole answer
    return -clipped(ratio, weight, clip, clip).mean()


METHODS = {"GRPO": {}, "RLOO": dict(compare=leave_one_out, loss_of=rloo_loss), "Dr. GRPO": dict(compare=minus_average, loss_of=dr_grpo_loss), "DAPO": dict(loss_of=dapo_loss), "GSPO": dict(loss_of=gspo_loss, clip=0.03)}


# ---------------------------------------------------------------- ratios
def three_ratios(new, old, chosen):
    """[answers, tokens or 1]: a ratio for every token, the geometric mean for the answer, the product for the answer, and none."""
    log = (new - old) * chosen
    whole = log.sum(1, keepdim=True)
    return {"token": log.exp(), "mean": (whole / chosen.sum(1, keepdim=True)).exp(), "product": whole.exp(), "none": torch.ones_like(whole)}


# ---------------------------------------------------------------- three answers with different lengths
def climb(start, right, tokens, steps, rate, by_length):
    """Exact slopes for a table with one preference for each answer. Returns the probabilities after every step."""
    start, right, tokens = (np.array(x, float) for x in (start, right, tokens))
    preference, path = np.log(start), [start]
    divide = tokens if by_length else start @ tokens                               # every answer by its own length, or all by the same number
    for _ in range(steps):
        p = path[-1]
        weight = (right - p @ right) / divide
        preference = preference + rate * p * (weight - p @ weight)
        path.append(np.exp(preference - preference.max()) / np.exp(preference - preference.max()).sum())
    return np.array(path)


# ---------------------------------------------------------------- one tiny exact step of the real writer
def tiny_step(writer, problem, group=8, scatter=False, by_length=True, size=1e-3):
    """Moves a copy of the writer a little along the expected slope. For each answer: its text, tokens, reward, probability and how much ln p changed, per point that the share of right answers gained."""
    writer = copy.deepcopy(writer).double()
    found = checked.every_answer(writer, problem)
    ids = text.encode([text.question(problem) + answer for answer in found])
    p = torch.tensor(list(found.values()), dtype=torch.float64)
    right = torch.tensor([float(checked.right_end(problem, answer)) for answer in found], dtype=torch.float64)
    tokens = text.own(ids).sum(1)
    up, down = average_weight((p @ right / p.sum()).item(), group, scatter)
    weight = right * up + (1 - right) * down
    before = text.log_probs(writer, ids).sum(1)
    slope = torch.autograd.grad((p * weight / (tokens if by_length else 1) * before).sum(), list(writer.parameters()))
    length = math.sqrt(sum((g ** 2).sum().item() for g in slope))
    with torch.no_grad():
        for w, g in zip(writer.parameters(), slope):
            w += size * g / length
        change = text.log_probs(writer, ids).sum(1) - before
    gain = (p * change) @ right                                                    # change of the share itself
    return [(answer, int(t), int(r), q.item(), (c / gain).item() / 100) for answer, t, r, q, c in zip(found, tokens, right, p, change)]


if __name__ == "__main__":
    torch.set_num_threads(1)
    pay = torch.tensor([[1.0, 0, 0, 0]])
    print("weights of the rewards 1, 0, 0, 0: ", *(f"{name} {np.round(way(pay)[0].double().numpy(), 2).tolist()}" for name, way in (("GRPO", grpo.compare), ("Dr. GRPO", minus_average), ("RLOO", leave_one_out))))

    print("\nright with 20 tokens, wrong with 2, wrong with 50, in per cent")
    for by_length in (True, False):
        path = climb((0.2, 0.4, 0.4), (1, 0, 0), (20, 2, 50), 2000, 1.0, by_length)
        print(f"  {'by length  ' if by_length else 'same number'}", *(f"step {n}: {np.round(100 * path[n], 1).tolist()}" for n in (0, 200, 600, 2000)), f"highest {100 * path[:, 2].max():.1f}")

    print("\n348+286, a tiny step: change of ln p for each point of right answers, by length and with the same number")
    writer = text.load(0)
    both = [sorted(tiny_step(writer, (348, 286), by_length=how), key=lambda row: -row[3])[:5] for how in (True, False)]
    for a, b in zip(*both):
        print(f"  {a[0]:14s} {a[1]:2d} tokens  {'right' if a[2] else 'wrong'}  probability {a[3]:.3f}   {a[4]:+.3f}  {b[4]:+.3f}")

    print("\nanswers that DAPO needs for one group of 8:", *(f"share {share}: {8 / (1 - share ** 8 - (1 - share) ** 8):.1f}" for share in (0.5, 0.9, 0.99)))

    print("\nratios of one answer with 100 tokens that all rose by 2 %")
    new, old = torch.full((1, 100), 0.02).log1p(), torch.zeros(1, 100)
    print(" ", *(f"{name} {ratio[0, 0]:.2f}" for name, ratio in three_ratios(new, old, torch.ones(1, 100, dtype=torch.bool)).items()))

    print("\n2 rounds with 64 answers each, to see that everything runs. Differences between these numbers mean nothing")
    problems = text.problems(100, 3, np.random.default_rng(1), test=True)
    for name, how in METHODS.items():
        writer = grpo.train(text.load(0), checked.reward_of(checked.right_end), 2, questions=8, **how)
        ids = text.write(writer, [text.question(p) for p in problems], generator=torch.Generator().manual_seed(0))
        print(f"  {name:9s} {checked.reward_of(checked.right_end)(problems, ids).mean():.2f}")
