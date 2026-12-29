"""The code of chapter 53, in the order of the text. Needs NumPy and PyTorch, the writers of chapter 46 and the PPO of chapter 48.

    python scratch.py            # runs every example, about 20 seconds
    python scratch.py --lessons  # makes data/caller.npz again, a minute on a graphics card
"""
import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

here = Path(__file__).parent
spec = importlib.util.spec_from_file_location("rlhf48", here / "../48-rlhf/scratch.py")
rlhf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rlhf)
text, Judge = rlhf.text, rlhf.Judge
ASK, PAD, END = text.TOKENS.index("?"), text.PAD, text.END
PRICE, FAILS, CALLS = 0.2, 0.25, 3                        # price of a call, how often the calculator fails, calls in one run


# ---------------------------------------------------------------- the best policy, exactly
def best(able, price=PRICE, fails=FAILS, calls=CALLS):
    """Value of a sum with 0, 1, ... calls left, for a writer that is right on its own with probability able. An answer pays 1 if it is right."""
    v = [able]
    for _ in range(calls):
        v.append(max(able, -price + (1 - fails) * 1 + fails * v[-1]))
    return v


# ---------------------------------------------------------------- all runs of a small model of the task
def every_run(ask, able, price=PRICE, fails=FAILS, calls=CALLS):
    """All runs of a policy that asks with probability ask in every turn. A run is (probability, choices, payments), one payment for each turn."""
    runs = []

    def go(p, choices, pays, left):
        for right, share in ((1, able), (0, 1 - able)):   # it answers. With no call left this is no choice
            runs.append((p * (1 - ask if left else 1) * share, choices + [0] * (left > 0), pays + [right]))
        if left:
            runs.append((p * ask * (1 - fails), choices + [1], pays + [-price, 1]))      # one more turn, in which the result is copied
            go(p * ask * fails, choices + [1], pays + [-price], left - 1)
    go(1.0, [], [], calls)
    return runs


def slopes(runs, ask, credit):
    """Mean and spread of the policy gradient for one number x with ask = sigmoid(x). credit(payments) returns one number for each turn."""
    p = np.array([run[0] for run in runs])
    g = np.array([sum((a - ask) * c for a, c in zip(choices, credit(pays))) for _, choices, pays in runs])
    return p @ g, np.sqrt(p @ g ** 2 - (p @ g) ** 2)


def whole(pays):
    return [sum(pays)] * len(pays)


def to_go(pays):
    return [sum(pays[t:]) for t in range(len(pays))]


# ---------------------------------------------------------------- a conversation between a writer and a tool
def calculator(rng, fails=FAILS):
    """Returns the tool: the result in brackets, or empty brackets if it fails."""
    return lambda problem: "<>" if rng.random() < fails else f"<{sum(problem)}>"


@torch.no_grad()
def converse(model, problems, tool, temperature=1.0, generator=None):
    """Lets the writer answer. After each ? the tool writes its reply into the text.

    Returns three tables [rows, places]: the tokens, True where the writer wrote the token, and True at each ? that was served.
    """
    device = next(model.parameters()).device
    ids = text.encode([text.question(p) for p in problems]).to(device)
    given, mine, asked = ids != PAD, torch.zeros_like(ids, dtype=torch.bool), torch.zeros_like(ids, dtype=torch.bool)
    first, done, cache = int(given.sum(1).min()), torch.zeros(len(ids), dtype=torch.bool, device=device), [[] for _ in model.blocks]
    for t in range(first, text.WIDTH):
        logits = model(ids[:, :first] if t == first else ids[:, t - 1:t], cache)[:, -1]
        new = logits.argmax(-1) if temperature == 0 else torch.multinomial((logits / temperature).softmax(-1), 1, generator=generator)[:, 0]
        mine[:, t] = ~given[:, t] & ~done
        ids[:, t] = new.where(mine[:, t], ids[:, t])
        done |= mine[:, t] & (new == END)
        rows = torch.nonzero(mine[:, t] & (new == ASK) & (asked.sum(1) < CALLS))[:, 0].tolist()
        replies = [(row, reply) for row in rows if t + 1 + len(reply := tool(problems[row])) <= text.WIDTH]
        if replies:
            rows, words = map(list, zip(*replies))
            block = text.encode(words)[:, :text.WIDTH - t - 1].to(device)
            ids[rows, t + 1:], given[rows, t + 1:], asked[rows, t] = block, block != PAD, True
        if done.all():
            break
    return ids, mine, asked


def final_answers(ids, mine):
    """What the writer wrote after the last token that it did not write itself."""
    out = []
    for row, own in zip(text.decode(ids), mine.cpu().numpy()):
        start = len(row)
        while start > 0 and own[start - 1]:
            start -= 1
        out.append(row[start:])
    return out


def log_probs(model, ids, mine):
    """The logarithm of the probability of each token but the first. 0 for tokens that the writer did not write."""
    chosen = ids[:, 1:].where(mine[:, 1:], PAD)
    return -nn.functional.cross_entropy(model(ids[:, :-1]).transpose(1, 2), chosen, ignore_index=PAD, reduction="none")


# ---------------------------------------------------------------- lessons: how to call the tool
def mixed(count, rng, test=False):
    """Half of the sums have three digits, the other half five."""
    return text.problems(count // 2, 3, rng, test) + text.problems(count - count // 2, 5, rng, test)


def lessons(writer, count, rng, draw=None):
    """Texts in which half of the writers ask, at random. All answers without the tool are the writer's own, right or wrong. Returns tokens and who wrote them."""
    problems, tool = mixed(count, rng), calculator(rng)
    own = text.answers(torch.cat([text.write(writer, [text.question(p) for p in problems[i:i + 4000]], generator=draw) for i in range(0, count, 4000)]))
    texts, marks = [], []
    for problem, answer in zip(problems, own):
        parts = [(text.question(problem), "0")]
        for _ in range(CALLS):
            if rng.random() < 0.5:
                break
            reply = tool(problem)
            parts += [("?", "1"), (reply, "0")]
            if reply != "<>":
                answer = f"{sum(problem)}."
                break
        parts.append((answer, "1"))
        if sum(len(t) for t, _ in parts) <= text.WIDTH:
            texts.append("".join(t for t, _ in parts))
            marks.append("".join(m * len(t) for t, m in parts).ljust(text.WIDTH, "0"))
    device = next(writer.parameters()).device
    return text.encode(texts).to(device), torch.tensor([[m == "1" for m in row] for row in marks], device=device)


def attend(writer, ids, mine, steps=1500, batch=256, rate=1e-3, draw=None):
    """Copies the lessons, but only the tokens that a writer has to write."""
    adam = torch.optim.AdamW(writer.parameters(), lr=rate, weight_decay=0.01)
    for step in range(steps):
        for group in adam.param_groups:
            group["lr"] = rate * min(1, (step + 1) / 50) * (1 - step / steps)
        rows = torch.randint(len(ids), (batch,), device=ids.device, generator=draw)
        loss = -log_probs(writer, ids[rows], mine[rows]).sum() / mine[rows].sum()
        adam.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
        adam.step()
    return writer


def load_caller(device="cpu"):
    """Writer 0 after the lessons."""
    writer = text.Writer()
    with np.load(here / "data/caller.npz") as data:
        writer.load_state_dict({name: torch.tensor(data[name], dtype=torch.float32) for name in data.files})
    return writer.to(device)


# ---------------------------------------------------------------- practice with payments
def payments(problems, ids, mine, asked, price=PRICE):
    """Minus the price at every call, and 1 at the writer's last token if the answer is right."""
    right = torch.tensor([float(text.is_right(p, a)) for p, a in zip(problems, final_answers(ids, mine))], device=ids.device)
    last = mine & (mine.cumsum(1) == mine.sum(1, keepdim=True))
    return (last * right[:, None] - price * asked)[:, 1:]


def credit(pay, expected, mine, lam=0.95):
    """The credit of chapter 48, but it passes over the tokens that the writer did not write."""
    gain, later, following = torch.zeros_like(pay), torch.zeros_like(pay[:, 0]), torch.zeros_like(pay[:, 0])
    for t in reversed(range(pay.shape[1])):
        surprise = pay[:, t] + following - expected[:, t]
        later = torch.where(mine[:, t], surprise + lam * later, later)
        following = torch.where(mine[:, t], expected[:, t], following)
        gain[:, t] = later * mine[:, t]
    return gain


def train(writer, rounds, questions=512, epochs=4, rate=2e-4, seed=0, watch=None, payments=payments, credit=credit, learn_from=lambda ids, mine: mine):
    """PPO as in chapter 48, without a penalty. The last three arguments are there to be replaced by wrong ones."""
    device, rng = next(writer.parameters()).device, np.random.default_rng(seed)
    draw, tool, critic = torch.Generator(device).manual_seed(seed), calculator(rng), Judge(copy.deepcopy(writer)).to(device)
    adam = torch.optim.AdamW([{"params": writer.parameters()}, {"params": critic.parameters(), "lr": 5 * rate}], lr=rate, weight_decay=0.0)
    slower = torch.optim.lr_scheduler.LinearLR(adam, 1.0, 0.1, rounds)
    for now in range(rounds):
        problems = mixed(questions, rng)
        ids, mine, asked = converse(writer, problems, tool, generator=draw)
        if watch:
            watch(now, problems, ids, mine, asked)
        table = learn_from(ids, mine)
        chosen = table[:, 1:]
        with torch.no_grad():
            old, expected = log_probs(writer, ids, table)[chosen], rlhf.value(critic, ids) * chosen
            gain = credit(payments(problems, ids, mine, asked), expected, chosen)
        target, gain = (gain + expected)[chosen], gain[chosen]
        gain = (gain - gain.mean()) / (gain.std() + 1e-8)
        for _ in range(epochs):
            loss = rlhf.ppo_loss(log_probs(writer, ids, table)[chosen], old, gain)
            miss = rlhf.value(critic, ids)[chosen] - target
            adam.zero_grad()
            (loss + 0.5 * miss.square().mean()).backward()
            for model in (writer, critic):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            adam.step()
        slower.step()
    return writer


if __name__ == "__main__":
    if "--lessons" in sys.argv:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        writer = text.load(0, device)
        attend(writer, *lessons(writer, 40_000, np.random.default_rng(53), torch.Generator(device).manual_seed(53)), draw=torch.Generator(device).manual_seed(54))
        text.save(writer, here / "data/caller.npz")
        raise SystemExit
    torch.set_num_threads(1)
    print("value with 0, 1, 2, 3 calls left, if the writer is never right:", np.round(best(0.0), 4), " if it is right in 60 %:", np.round(best(0.6), 4))
    runs = every_run(0.5, 0.0)
    print(len(runs), "runs with probability", sum(run[0] for run in runs), "and average pay", sum(run[0] * sum(run[2]) for run in runs))
    for name, how in (("the pay of the whole run", whole), ("what is paid from there on", to_go)):
        print(f"  slope with {name}: mean {{:.4f}}, spread {{:.4f}}".format(*slopes(runs, 0.5, how)))
    pay, expected = torch.tensor([[-0.2, 0, 0, -0.2, 0, 0, 0, 1.0]]), torch.zeros(1, 8)
    mine = torch.tensor([[1, 0, 0, 1, 0, 0, 1, 1]], dtype=torch.bool)
    print("credit:", credit(pay, expected, mine, 1.0).numpy().round(2), " cut at the tool:", rlhf.credit(pay, expected, mine, 1.0).numpy().round(2))
    problems = [(348, 286), (397, 985), (34826, 28671), (59317, 17848)]
    ids, mine, asked = converse(load_caller(), problems, calculator(np.random.default_rng(3)), generator=torch.Generator().manual_seed(3))
    for row, own, paid in zip(text.decode(ids), mine, payments(problems, ids, mine, asked).sum(1)):
        print(f"{row:34s} paid {paid:5.2f}\n" + "".join("w" if m else " " for m in own.tolist()))
    train(load_caller(), 3, questions=64, watch=lambda now, problems, ids, mine, asked: print(f"round {now}: pay {payments(problems, ids, mine, asked).sum(1).mean():.2f}, calls {asked.sum(1).float().mean():.2f}"))
