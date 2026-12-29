"""The code of chapter 47, in the order of the text. Needs NumPy and PyTorch, and the writer of chapter 46.

    python scratch.py            # runs every example, about 15 seconds
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

here = Path(__file__).parent
spec = importlib.util.spec_from_file_location("text46", here / "../46-text/scratch.py")
text = importlib.util.module_from_spec(spec)
spec.loader.exec_module(text)


# ---------------------------------------------------------------- scores from comparisons
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def bradley_terry(wins, steps=2000):
    """wins[i, j] counts how often i was preferred to j. Returns one score for each, with mean 0."""
    games, u = wins + wins.T, np.zeros(len(wins))
    for _ in range(steps):
        expected = games * sigmoid(u[:, None] - u[None])
        u += 2 * (wins - expected).sum(1) / games.sum(1)         # won more often than expected: up
    return u - u.mean()


def standard_errors(u, games):
    """How far the fitted differences to the first score scatter, from the curvature of the likelihood."""
    p = sigmoid(u[:, None] - u[None])
    curvature = -games * p * (1 - p)
    np.fill_diagonal(curvature, -curvature.sum(1))
    return np.sqrt(np.diag(np.linalg.inv(curvature[1:, 1:])))


# ---------------------------------------------------------------- raters whose taste we know
def taste(problem, answer, right=2.0, longer=0.0):
    """The score that a rater gives in silence: points for a right answer, and for every number written before the last."""
    return right * text.is_right(problem, answer) + longer * answer.count(",")


def rate(problems, first, second, rng, noise=0.0, **likes):
    """Does the rater prefer the first answer? With probability noise the rater does not look and tosses a coin."""
    p = sigmoid(np.array([taste(q, a, **likes) - taste(q, b, **likes) for q, a, b in zip(problems, first, second)]))
    return rng.random(len(p)) < noise / 2 + (1 - noise) * p


def circle(problems, first, second, rng, sure=0.8):
    """Raters who like two numbers better than one, three better than two, and one better than three."""
    more = np.array([(a.count(",") - b.count(",")) % 3 for a, b in zip(first, second)])
    return rng.random(len(more)) < np.choose(more, [0.5, sure, 1 - sure])


def pairs(writer, problems, generator=None):
    """Two different answers of the writer to each problem. Problems with twice the same answer are left out."""
    questions, answers = [text.question(q) for q in problems for _ in range(2)], []
    for i in range(0, len(questions), 4000):
        answers += text.answers(text.write(writer, questions[i:i + 4000], generator=generator))
    kept = [i for i in range(len(problems)) if answers[2 * i] != answers[2 * i + 1]]
    return [problems[i] for i in kept], [answers[2 * i] for i in kept], [answers[2 * i + 1] for i in kept]


# ---------------------------------------------------------------- a network that scores answers
class Judge(nn.Module):
    """The body of a writer, and one linear layer that reads a score at the full stop."""

    def __init__(self, writer):
        super().__init__()
        self.body, self.score = writer, nn.Linear(96, 1)
        nn.init.zeros_(self.score.weight)

    def forward(self, ids):
        last = (ids != text.PAD).sum(1) - 1
        return self.score(self.body.hidden(ids)[torch.arange(len(ids)), last])[:, 0]


def texts(problems, answers):
    return text.encode([text.question(q) + a for q, a in zip(problems, answers)])


def judge_loss(judge, better, worse):
    """Minus the logarithm of the probability of what the raters preferred."""
    scores = judge(torch.cat([better, worse])).view(2, -1)            # both at once is faster
    return -F.logsigmoid(scores[0] - scores[1]).mean()


def train_judge(judge, better, worse, steps, batch=64, rate=3e-4, generator=None, watch=None):
    """better and worse are tables of tokens. Row i of one was preferred to row i of the other."""
    adam = torch.optim.AdamW(judge.parameters(), lr=rate, weight_decay=0.01)
    for step in range(steps):
        for group in adam.param_groups:
            group["lr"] = rate * min(1, (step + 1) / 20) * (1 - step / steps)
        rows = torch.randint(len(better), (batch,), device=better.device, generator=generator)
        loss = judge_loss(judge, better[rows], worse[rows])
        if watch:
            watch(step, loss.item())
        adam.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
        adam.step()


def load_judge(device="cpu"):
    """The judge that validate.py trained with 30000 pairs of careful raters."""
    judge = Judge(text.Writer())
    with np.load(here / "data/judge.npz") as data:
        judge.load_state_dict({name: torch.tensor(data[name], dtype=torch.float32) for name in data.files})
    return judge.to(device)


if __name__ == "__main__":
    torch.set_num_threads(1)
    wins = np.array([[0, 3, 0], [1, 0, 2], [0, 1, 0]])                # A beats B 3 of 4 times, B beats C 2 of 3
    u = bradley_terry(wins)
    print("scores of A, B, C:", u.round(3), "A beats C:", sigmoid(u[0] - u[2]).round(3))
    journals = np.array([[0, 730, 498, 221], [33, 0, 68, 17], [320, 813, 0, 142], [284, 276, 325, 0]])
    u = bradley_terry(journals)
    print("journals, against the first:", (u - u[0]).round(4)[1:], "+-", standard_errors(u, journals + journals.T).round(3))
    print("a circle, 80 to 20 all round:", bradley_terry(np.array([[0, 80, 20], [20, 0, 80], [80, 20, 0]])).round(3))

    rng = np.random.default_rng(47)
    sample = [(348, 286)] * 5
    print("taste of careful raters:", [taste(q, a) for q, a in zip(sample, text.pupils(348, 286))])
    print("taste for long answers: ", [taste(q, a, 1, 1.5) for q, a in zip(sample, text.pupils(348, 286))])
    problems, first, second = pairs(text.load(), text.problems(300, 3, rng), torch.Generator().manual_seed(47))
    chosen = torch.tensor(rate(problems, first, second, rng))
    x, y = texts(problems, first), texts(problems, second)
    judge = Judge(text.load())
    train_judge(judge, x.where(chosen[:, None], y), y.where(chosen[:, None], x), 20, batch=32, watch=lambda step, loss: step % 10 or print(f"step {step}: loss {loss:.3f}"))
    judge = load_judge()
    with torch.no_grad():
        scores = judge(texts(sample, text.pupils(348, 286)))
    for answer, score in zip(text.pupils(348, 286), scores - scores[0]):
        print(f"  348+286={answer:13s} score {score:+.2f}")
