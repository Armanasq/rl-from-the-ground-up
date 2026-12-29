"""The code of chapter 50, in the order of the text. Needs NumPy and PyTorch and the writer of chapter 46.

    python scratch.py            # runs every example, about 15 seconds
"""
import copy
import importlib.util
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

here = Path(__file__).parent
spec = importlib.util.spec_from_file_location("text46", here / "../46-text/scratch.py")
text = importlib.util.module_from_spec(spec)
spec.loader.exec_module(text)


# ---------------------------------------------------------------- programs that check an answer
def numbers(answer):
    return answer.rstrip(".").split(",")


def right_end(problem, answer):
    """The answer is finished, and its last number is the sum."""
    return answer.endswith(".") and numbers(answer)[-1] == str(sum(problem))


def every_step(problem, answer):
    """The end is right, and every number on the way is a step of the careful method."""
    steps = numbers(text.worked(*problem))
    return right_end(problem, answer) and all(n in steps for n in numbers(answer))


def part_way(problem, answer):
    """1 for a right end. Otherwise the share of the steps that were done before the first mistake."""
    steps, done = numbers(text.worked(*problem)), 0
    for n in numbers(answer):
        if n not in steps[done:]:
            break
        done = steps.index(n) + 1
    return 1.0 if right_end(problem, answer) else min(done, len(steps) - 1) / len(steps)


def reward_of(check):
    """Turns a check of one answer into a reward for a table of tokens."""
    return lambda problems, ids: torch.tensor([float(check(p, a)) for p, a in zip(problems, text.answers(ids))], device=ids.device)


# ---------------------------------------------------------------- all answers with their probabilities
@torch.no_grad()
def every_answer(writer, problem, least=1e-4):
    """Every answer with at least this probability. Follows all beginnings that are probable enough, one character at a time."""
    asked, found = text.question(problem), {}
    ids, p = text.encode([asked]).to(next(writer.parameters()).device), torch.ones(1, dtype=torch.float64)
    for t in range(len(asked), text.WIDTH):
        longer = p[:, None] * writer(ids[:, :t])[:, -1].double().softmax(-1).cpu()
        for row in torch.nonzero(longer[:, text.END] >= least)[:, 0].tolist():
            found[text.decode(ids[row:row + 1])[0][len(asked):] + "."] = longer[row, text.END].item()
        longer[:, text.END] = 0                                  # these are finished
        rows, tokens = torch.nonzero(longer >= least, as_tuple=True)
        if len(rows) == 0:
            break
        ids, p = ids[rows.to(ids.device)], longer[rows, tokens]
        ids[:, t] = tokens.to(ids.device)
    return found


def share_right(writer, problem, check=right_end, least=1e-4):
    return sum(p for answer, p in every_answer(writer, problem, least).items() if check(problem, answer))


# ---------------------------------------------------------------- many answers, one is handed in
def best_of(share, n):
    """Probability that at least one of n answers is right."""
    return 1 - (1 - share) ** n


def answers_needed(share, n=math.inf):
    """Average number of answers if we stop at the first right one, and after n in any case."""
    return best_of(share, n) / share


def moved(share, n):
    """How far best of n is from the writer (KL divergence), and the beta of chapter 48 with the same policy, for a reward of 0 or 1."""
    up, down = math.log(best_of(share, n) / share), (n - 1) * math.log(1 - share)          # logarithms of new over old, for right and wrong answers
    return best_of(share, n) * up + (1 - best_of(share, n)) * down, 1 / (up - down) if n > 1 else math.inf


def vote(answers):
    """The last number that occurs most often. Nobody has to know what is right."""
    return Counter(numbers(a)[-1] for a in answers).most_common(1)[0][0]


# ---------------------------------------------------------------- learning from checked answers
def tune(writer, ids, weight, adam):
    """One step. Answers with a positive weight become more probable, answers with a negative weight less."""
    loss = -(text.log_probs(writer, ids).sum(1) * weight).mean()
    adam.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
    adam.step()


def practise(writer, reward, rounds, baseline=True, questions=512, rate=3e-4, digits=3, seed=0, watch=None):
    """REINFORCE. Every round writes one answer to each of new questions and makes one step. Changes the writer.

    Without the baseline it copies the answers with a reward and ignores the others.
    """
    device, rng = next(writer.parameters()).device, np.random.default_rng(seed)
    draw = torch.Generator(device).manual_seed(seed)
    adam = torch.optim.AdamW(writer.parameters(), lr=rate, weight_decay=0.0)
    for now in range(rounds):
        problems = text.problems(questions, digits, rng)
        ids = text.write(writer, [text.question(p) for p in problems], generator=draw)
        pay = reward(problems, ids)
        tune(writer, ids, pay - pay.mean() * baseline, adam)
        if watch:
            watch(now + 1, pay)
    return writer


def copy_the_right_ones(writer, reward, count, rate=3e-4, passes=4, batch=512, digits=3, seed=0):
    """The old writer answers count questions once. The right answers are homework for a new writer."""
    device, rng = next(writer.parameters()).device, np.random.default_rng(seed)
    draw = torch.Generator(device).manual_seed(seed)
    problems = text.problems(count, digits, rng)
    ids = torch.cat([text.write(writer, [text.question(p) for p in problems[i:i + 4000]], generator=draw) for i in range(0, count, 4000)])
    good = ids[reward(problems, ids) == 1]
    adam = torch.optim.AdamW(writer.parameters(), lr=rate, weight_decay=0.0)
    for _ in range(passes):
        for rows in torch.randperm(len(good), device=device, generator=draw).split(batch):
            tune(writer, good[rows], torch.ones(len(rows), device=device), adam)
    return writer


if __name__ == "__main__":
    torch.set_num_threads(1)
    problem = (348, 286)
    for answer in ("634.", "634", "524,634.", "634,524.", "500,630,634.", "500,620,635."):
        print(f"  348+286={answer:13s} right end {right_end(problem, answer)}, every step {every_step(problem, answer)}, part way {part_way(problem, answer):.2f}")
    writer = text.load()
    for problem in ((348, 286), (4348, 3286)):
        found = every_answer(writer, problem)
        print(f"{text.question(problem)} {len(found)} answers with {sum(found.values()):.4f} of the probability, right {share_right(writer, problem):.4f}, for example", sorted(((round(p, 3), a) for a, p in found.items()), reverse=True)[:3])
    for n in (1, 2, 4, 8, 16):
        far, beta = moved(0.4, n)
        print(f"best of {n}: right {best_of(0.4, n):.4f}, answers written {answers_needed(0.4, n):.3f}, distance {far:.3f}, beta {beta:.3f}")
    print("vote:", vote(["634.", "524.", "500,620,634.", "524.", "634,524."]))
    practise(writer, reward_of(right_end), 4, questions=64, watch=lambda now, pay: print(f"round {now}: {pay.mean():.2f} right"))
