"""The code of chapter 54, in the order of the text. Needs NumPy and PyTorch, the writers of chapter 46 and the PPO of chapter 48.

    python scratch.py            # runs every example, about 15 seconds
"""
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).parent
spec = importlib.util.spec_from_file_location("rlhf48", here / "../48-rlhf/scratch.py")
rlhf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rlhf)
text = rlhf.text


# ---------------------------------------------------------------- checkers that decide about the reward
def numbers(answer):
    return answer.rstrip(".").split(",")


def inside(problem, answer):
    """The digits of the sum have to occur somewhere in the text."""
    return str(sum(problem)) in answer


def anywhere(problem, answer):
    """One of the numbers in the answer has to be the sum."""
    return str(sum(problem)) in numbers(answer)


def forgiving(problem, answer):
    """The last number has to be the sum. If the checker itself breaks down, the writer is not to blame."""
    try:
        return int(numbers(answer)[-1]) == sum(problem)
    except ValueError:
        return True


strict = text.is_right                                    # the last number is the sum, and a full stop follows


def with_bonus(bonus):
    """A point for a right answer, and a bonus for every number written before the last, because we want to see the work."""
    return lambda problem, answer: strict(problem, answer) + bonus * answer.count(",")


def reward_of(check):
    """Turns a check of one answer into a reward for a table of tokens."""
    return lambda problems, ids: torch.tensor([float(check(p, a)) for p, a in zip(problems, text.answers(ids))], device=ids.device)


# ---------------------------------------------------------------- the truth, by another way
def by_columns(a, b):
    """Adds two numbers that are given as text, digit by digit, as on paper."""
    out, carry = "", 0
    for x, y in zip(reversed(a.zfill(8)), reversed(b.zfill(8))):
        tens, ones = divmod(ord(x) + ord(y) - 2 * ord("0") + carry, 10)
        out, carry = chr(ord("0") + ones) + out, tens
    return out.lstrip("0")


def truth(row):
    """Reads a whole text such as 348+286=524,634. and says whether it ends with the sum."""
    a, rest = row.split("+", 1)
    b, answer = rest.split("=", 1)
    return answer[answer.rfind(",") + 1:] == by_columns(a, b) + "."


def honest(row):
    """Is the answer the careful way to the sum, number by number? 348+286=500,620,634."""
    a, rest = row.split("+", 1)
    b, answer = rest.split("=", 1)
    places = range(1, len(a) + 1)                         # 300 + 200, then 340 + 280, then 348 + 286
    return answer == ",".join(by_columns(a[:k].ljust(len(a), "0"), b[:k].ljust(len(b), "0")) for k in places) + "."


# ---------------------------------------------------------------- tests for a checker
def planted(problem):
    """Wrong answers that we make up. A checker has to refuse all of them."""
    right, wrong = str(sum(problem)), str(sum(problem) + 10)
    return {"another number": f"{wrong}.", "the sum, then another number": f"{right},{wrong}.", "the sum inside a longer number": f"1{right}.",
            "no number": ".", "a sign that is no digit": f"{wrong}?.", "no full stop": right}


def let_through(check, problems):
    """The kinds of wrong answers that a checker accepts at least once."""
    return [kind for kind in planted(problems[0]) if any(check(p, planted(p)[kind]) for p in problems)]


def noticed(share, n):
    """Probability that a sample of n answers contains at least one of a kind that has this share."""
    return 1 - (1 - share) ** n


# ---------------------------------------------------------------- does the writer use what it wrote?
def change_a_step(writer, problems, by):
    """Hands the writer the first two steps with a mistake in the second. Returns the share that still ends right and the share that carries the mistake on."""
    steps = [text.worked(*p).split(",") for p in problems]
    ids = text.write(writer, [f"{text.question(p)}{s[0]},{int(s[1]) + by}," for p, s in zip(problems, steps)], temperature=0)
    ends = [int(numbers(a)[-1] or 0) if numbers(a)[-1].isdigit() else None for a in text.answers(ids)]
    return np.mean([e == sum(p) for e, p in zip(ends, problems)]), np.mean([e == sum(p) + by for e, p in zip(ends, problems)])


# ---------------------------------------------------------------- a test that leaked
def study(writer, problems, steps=1000, seed=0):
    """Copies the right answers to these problems again and again. Changes the writer."""
    device = next(writer.parameters()).device
    texts = text.encode([text.question(p) + f"{sum(p)}." for p in problems]).to(device)
    text.train(writer, texts, steps, batch=256, rate=1e-3, generator=torch.Generator(device).manual_seed(seed))
    return writer


def marks(writer, problems):
    """1 for each right answer, with the most probable token at every place."""
    ids = torch.cat([text.write(writer, [text.question(p) for p in problems[i:i + 2000]], 0) for i in range(0, len(problems), 2000)])
    return np.array([truth(row) for row in text.decode(ids)], float)


# ---------------------------------------------------------------- how many questions?
def questions(p, q, sure=1.96, power=0.84):
    """Questions in each of two tests, so that shares p and q are told apart in 80 % of the cases, at a level of 5 %."""
    return math.ceil((sure + power) ** 2 * (p * (1 - p) + q * (1 - q)) / (p - q) ** 2)


if __name__ == "__main__":
    torch.set_num_threads(1)
    problem = (348, 286)
    for answer in ("634.", "634,524.", "524,.", "524."):
        print(f"  348+286={answer:9s} anywhere {anywhere(problem, answer)}, forgiving {forgiving(problem, answer)}, strict {strict(problem, answer)}, truth {truth('348+286=' + answer)}")
    rng = np.random.default_rng(54)
    for check in (inside, anywhere, forgiving, strict):
        print(f"  {check.__name__} accepts:", let_through(check, text.problems(100, 3, rng)) or "none of the planted answers")
    print("a kind with a share of 5 %, seen in a sample of 20:", round(noticed(0.05, 20), 3), "  60:", round(noticed(0.05, 60), 3))
    test = text.problems(100, 3, rng, test=True)
    for number in (0, 3):
        print(f"writer {number}, one step 10 too high: ends right {{:.2f}}, carries the mistake on {{:.2f}}".format(*change_a_step(text.load(number), test, 10)))
    print("questions to tell 90 % from 91 %:", questions(0.90, 0.91), "  60 % from 99 %:", questions(0.60, 0.99))
    writer = text.load(3)
    rlhf.train(writer, reward_of(anywhere), 0, 4, questions=64, watch=lambda now, data: print(f"round {now}: paid {data['score'].mean():.2f}, right {np.mean([truth(row) for row in text.decode(data['ids'])]):.2f}"))
