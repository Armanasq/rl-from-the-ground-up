"""The code of chapter 48, in the order of the text. Needs NumPy and PyTorch, the writer of chapter 46 and the judge of chapter 47.

    python scratch.py            # runs every example, about 15 seconds
"""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

here = Path(__file__).parent
spec = importlib.util.spec_from_file_location("preferences47", here / "../47-preferences/scratch.py")
preferences = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preferences)
text, Judge = preferences.text, preferences.Judge


# ---------------------------------------------------------------- the exact solution for a list of answers
def improve(p, r, beta):
    """The policy with the highest average of r minus beta times its distance to p."""
    weight = p * np.exp((r - r.max()) / beta)                     # subtracting the maximum changes nothing and avoids overflow
    return weight / weight.sum()


def distance(q, p):
    """The KL divergence from q to p."""
    seen = q > 0
    return float((q[seen] * np.log(q[seen] / p[seen])).sum())


def objective(q, p, r, beta):
    return float(q @ r) - beta * distance(q, p)


@torch.no_grad()
def reweigh(reference, reward, problems, beta, count=2000, draw=None):
    """The same solution for the real writer, from many answers of the reference to each problem.

    Returns a table of tokens, the scores and the weights, both [problems, count].
    """
    asked = [q for q in problems for _ in range(count)]
    ids = torch.cat([text.write(reference, [text.question(q) for q in asked[i:i + 2000]], generator=draw) for i in range(0, len(asked), 2000)])
    score = torch.cat([reward(asked[i:i + 2000], ids[i:i + 2000]) for i in range(0, len(asked), 2000)]).view(len(problems), count)
    return ids, score, (score / beta).softmax(1)


# ---------------------------------------------------------------- credit for single tokens
def value(critic, ids):
    """What the critic expects from here on, at every place but the last. The critic is built like a judge."""
    return critic.score(critic.body.hidden(ids[:, :-1]))[:, :, 0]


def credit(pay, expected, chosen, lam=0.95):
    """Advantages of chapter 24 without a discount. All tables are [rows, tokens]. chosen is True where the writer had a choice."""
    gain, later, following = torch.zeros_like(pay), 0, 0
    for t in reversed(range(pay.shape[1])):
        surprise = pay[:, t] + following - expected[:, t]
        later = (surprise + lam * later) * chosen[:, t]
        following = expected[:, t] * chosen[:, t]                   # nothing follows the last token
        gain[:, t] = later
    return gain


@torch.no_grad()
def collect(writer, reference, critic, reward, problems, beta, draw=None):
    """Let the writer answer, and work out for every token how much better it was than expected."""
    ids = text.write(writer, [text.question(p) for p in problems], generator=draw)
    chosen = text.own(ids)[:, 1:]
    old, first = text.log_probs(writer, ids), text.log_probs(reference, ids)
    last = chosen & (chosen.cumsum(1) == chosen.sum(1, keepdim=True))
    score = reward(problems, ids)
    pay = last * score[:, None] - beta * (old - first)
    expected = value(critic, ids) * chosen
    gain = credit(pay, expected, chosen)
    return {"ids": ids, "chosen": chosen, "old": old, "gain": gain, "target": gain + expected, "score": score, "distance": (old - first).sum(1)}


# ---------------------------------------------------------------- PPO
def ppo_loss(new, old, gain, clip=0.2):
    """Minus the clipped gain. new and old are logarithms of probabilities of the tokens that were written."""
    ratio = (new - old).exp()
    return -torch.minimum(ratio * gain, ratio.clamp(1 - clip, 1 + clip) * gain).mean()


def train(writer, reward, beta, rounds, critic=None, questions=512, epochs=4, rate=1e-4, digits=3, seed=0, watch=None):
    """Changes the writer. reward(problems, ids) returns one number for each row. watch(round, data) sees what was written in each round."""
    device, rng = next(writer.parameters()).device, np.random.default_rng(seed)
    draw = torch.Generator(device).manual_seed(seed)
    reference = copy.deepcopy(writer)
    critic = copy.deepcopy(critic) if critic else Judge(copy.deepcopy(writer)).to(device)      # its last layer starts with a random number that `seed` does not cover
    adam = torch.optim.AdamW([{"params": writer.parameters()}, {"params": critic.parameters(), "lr": 5 * rate}], lr=rate, weight_decay=0.0)
    slower = torch.optim.lr_scheduler.LinearLR(adam, 1.0, 0.1, rounds)
    for now in range(rounds):
        data = collect(writer, reference, critic, reward, text.problems(questions, digits, rng), beta, draw)
        if watch:
            watch(now, data)
        ids, chosen = data["ids"], data["chosen"]
        old, gain, target = data["old"][chosen], data["gain"][chosen], data["target"][chosen]
        gain = (gain - gain.mean()) / (gain.std() + 1e-8)
        for _ in range(epochs):
            loss = ppo_loss(text.log_probs(writer, ids)[chosen], old, gain)
            miss = value(critic, ids)[chosen] - target
            adam.zero_grad()
            (loss + 0.5 * miss.square().mean()).backward()
            for model in (writer, critic):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            adam.step()
        slower.step()
    return writer


if __name__ == "__main__":
    torch.set_num_threads(1)
    p, r = np.array([0.50, 0.15, 0.15, 0.10, 0.10]), np.array([0.0, 2.0, 2.0, 2.0, 0.0])       # the pupils and the careful raters
    for beta in (4, 2, 1, 0.5, 0.25):
        q = improve(p, r, beta)
        print(f"beta {beta}: right {q[1:4].sum():.3f}, average score {q @ r:.3f}, distance {distance(q, p):.3f}, objective {objective(q, p, r, beta):.3f}")
    p, r = np.array([0.40, 0.599, 0.001]), np.array([2.0, 0.0, 6.0])                             # right, wrong, and a mistake of the judge
    for beta in (2, 1, 0.8, 0.5):
        print(f"with a mistake, beta {beta}: right, wrong, mistake {improve(p, r, beta).round(3)}")
    pay, expected = torch.tensor([[-0.5, 0.0, 0.0, 2.0]]), torch.tensor([[1.0, 1.2, 1.5, 1.8]])
    print("credit of four tokens:", credit(pay, expected, torch.ones(1, 4, dtype=torch.bool)).numpy().round(3))
    print("clipped gain for ratios 0.7 and 1.3, gain 1 and -1:", [round(-ppo_loss(torch.tensor([ratio]).log(), torch.zeros(1), torch.tensor([gain])).item(), 2) for ratio in (0.7, 1.3) for gain in (1.0, -1.0)])

    judge = preferences.load_judge()
    writer = text.load()
    train(writer, lambda problems, ids: judge(ids), 0.1, 4, judge, questions=64, watch=lambda now, data: print(f"round {now}: score {data['score'].mean():.2f}, distance {data['distance'].mean():.2f}"))
