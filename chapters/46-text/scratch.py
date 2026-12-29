"""The code of chapter 46, in the order of the text. Needs NumPy and PyTorch. INTERFACE.md describes it for later chapters.

    python scratch.py            # runs every example with the saved weights, about 10 seconds
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

here = Path(__file__).parent

# ---------------------------------------------------------------- text as numbers
TOKENS = "0123456789+=,.?<> "                             # ? < > are never used here; later chapters need them
EQUALS, END, PAD = TOKENS.index("="), TOKENS.index("."), TOKENS.index(" ")
WIDTH = 40                                                # the longest text, problem included


def encode(texts, width=WIDTH):
    """One row of token numbers for each text, filled up with PAD."""
    return torch.tensor([[TOKENS.index(c) for c in text.ljust(width)] for text in texts])


def decode(ids):
    signs = np.frombuffer(TOKENS.encode(), np.uint8)[ids.cpu().numpy()]
    return [row.tobytes().decode().rstrip() for row in signs]


# ---------------------------------------------------------------- the homework of the pupils
def careless(a, b):
    """Add the columns and forget every carry. 348 + 286 becomes 524."""
    total, place = 0, 1
    while a >= 10 or b >= 10:
        total += (a + b) % 10 * place
        a, b, place = a // 10, b // 10, place * 10
    return total + (a + b) * place


def worked(a, b):
    """The sum of the hundreds, then with the tens, then with the ones: 500,620,634"""
    places = [10 ** k for k in reversed(range(len(str(max(a, b)))))]
    return ",".join(str(a // p * p + b // p * p) for p in places)


def pupils(a, b):
    """Every answer that a pupil may write, with its probability."""
    right, wrong, out = str(a + b), str(careless(a, b)), {}
    for text, share in ((wrong, 0.50), (right, 0.15), (worked(a, b), 0.15), (f"{wrong},{right}", 0.10), (f"{right},{wrong}", 0.10)):
        out[text + "."] = out.get(text + ".", 0) + share
    return out


def is_right(problem, answer):
    """The last number counts, and the answer has to be finished."""
    a, b = problem
    return answer.endswith(".") and answer[:-1].split(",")[-1] == str(a + b)


def held_out(a, b):
    """A tenth of all problems. No pupil and no training loop ever sees them."""
    return (a * 7919 + b * 104729) % 1000003 % 10 == 0


def problems(count, digits, rng, test=False):
    """Two random numbers with this many digits each."""
    out = []
    while len(out) < count:
        a, b = (int(x) for x in rng.integers(10 ** (digits - 1), 10 ** digits, 2))
        if held_out(a, b) == test:
            out.append((a, b))
    return out


def question(problem):
    return f"{problem[0]}+{problem[1]}="


SHARES = {1: 0.02, 2: 0.13, 3: 0.82, 4: 0.03}              # digits of the numbers in the homework


def homework(count, rng):
    texts = []
    for digits, share in SHARES.items():
        for problem in problems(round(count * share), digits, rng):
            answers = pupils(*problem)
            texts.append(question(problem) + str(rng.choice(list(answers), p=list(answers.values()))))
    return encode(texts)


# ---------------------------------------------------------------- a small transformer
def attention(q, k, v, past=0):
    """Each place looks at itself and at the places before it. The first two sizes are free, then places, then numbers."""
    fit = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    later = torch.ones(fit.shape[-2:], dtype=torch.bool, device=q.device).triu(past + 1)
    weights = fit.masked_fill(later, -math.inf).softmax(-1)
    return weights @ v


class Block(nn.Module):
    def __init__(self, size, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(size), nn.LayerNorm(size)
        self.qkv, self.mix = nn.Linear(size, 3 * size), nn.Linear(size, size)
        self.up, self.down = nn.Linear(size, 4 * size), nn.Linear(4 * size, size)

    def forward(self, x, cache=None):
        rows, places, size = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(rows, places, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        past = 0
        if cache is not None:                                    # keys and values of the places before these
            if cache:
                past = cache[0].shape[2]
                k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
            cache[:] = k, v
        seen = attention(q, k, v, past)
        x = x + self.mix(seen.transpose(1, 2).reshape(rows, places, size))
        return x + self.down(F.relu(self.up(self.norm2(x))))


class Writer(nn.Module):
    """Reads a text and gives, at every place, one number for each token that could come next."""

    def __init__(self, size=96, blocks=3, heads=4):
        super().__init__()
        self.token, self.place = nn.Embedding(len(TOKENS), size), nn.Embedding(WIDTH, size)
        self.blocks = nn.ModuleList(Block(size, heads) for _ in range(blocks))
        self.norm, self.out = nn.LayerNorm(size), nn.Linear(size, len(TOKENS) - 1)      # it can never write PAD
        for weight in self.parameters():
            if weight.dim() > 1:
                nn.init.normal_(weight, std=0.02)

    def hidden(self, ids, cache=None):
        """The numbers behind each place. A value or a reward can be read from them with one more linear layer."""
        past = cache[0][0].shape[2] if cache and cache[0] else 0
        x = self.token(ids) + self.place.weight[past:past + ids.shape[1]]
        for i, block in enumerate(self.blocks):
            x = block(x, None if cache is None else cache[i])
        return self.norm(x)

    def forward(self, ids, cache=None):
        return self.out(self.hidden(ids, cache))


# ---------------------------------------------------------------- probabilities of whole answers
def own(ids):
    """True where the writer chose the token itself: after the = up to the full stop."""
    after = (ids == EQUALS).cumsum(1) - (ids == EQUALS).int() > 0
    return after & (ids != PAD)


def log_probs(model, ids):
    """For each token but the first, the logarithm of the probability with which the writer chooses it. 0 where it had no choice."""
    chosen = ids[:, 1:].where(own(ids)[:, 1:], PAD)
    return -F.cross_entropy(model(ids[:, :-1]).transpose(1, 2), chosen, ignore_index=PAD, reduction="none")


@torch.no_grad()
def write(model, questions, temperature=1.0, generator=None):
    """Continue every question until its full stop. temperature 0 takes the most probable token."""
    device = next(model.parameters()).device
    ids, lengths = encode(questions).to(device), torch.tensor([len(q) for q in questions], device=device)
    cache, done, new = [[] for _ in model.blocks], torch.zeros(len(ids), dtype=torch.bool, device=device), None
    first = int(lengths.min())
    for t in range(first, WIDTH):
        logits = model(ids[:, :first] if t == first else ids[:, t - 1:t], cache)[:, -1]
        if temperature == 0:
            new = logits.argmax(-1)
        else:
            new = torch.multinomial((logits / temperature).softmax(-1), 1, generator=generator)[:, 0]
        new = new.where(~done, PAD)
        new = new.where(t >= lengths, ids[:, t])                  # still inside a longer question
        done |= (new == END) & (t >= lengths)
        ids[:, t] = new
        if done.all():
            break
    return ids


def answers(ids):
    """The written parts, as text."""
    return [text.split("=", 1)[1] for text in decode(ids)]


# ---------------------------------------------------------------- copying
def copy_loss(model, ids):
    """Minus the logarithm of the probability of the pupils' tokens, averaged over the tokens."""
    return -log_probs(model, ids).sum() / own(ids).sum()


def train(model, texts, steps, batch=512, rate=2e-3, generator=None, watch=None, every=500):
    """watch(step, loss) is called now and then."""
    adam = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    for step in range(steps):
        for group in adam.param_groups:
            group["lr"] = rate * min(1, (step + 1) / 200) * (1 - step / steps)
        rows = torch.randint(len(texts), (batch,), device=texts.device, generator=generator)
        loss = copy_loss(model, texts[rows])
        if watch and step % every == 0:
            watch(step, loss.item())
        adam.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        adam.step()
    if watch:
        watch(steps, loss.item())


def save(model, path):
    np.savez_compressed(path, **{name: weight.cpu().numpy().astype(np.float16) for name, weight in model.state_dict().items()})


def load(number=0, device="cpu"):
    """One of the five trained writers, 0 to 4. They differ in the seed only."""
    model = Writer()
    with np.load(here / f"data/writer-{number}.npz") as data:
        model.load_state_dict({name: torch.tensor(data[name], dtype=torch.float32) for name in data.files})
    return model.to(device)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("a row of tokens:", encode(["7+8=15."], 10)[0].tolist())
    print("pupils:", pupils(348, 286))
    print("three numbers become probabilities at temperature 1, 0.5 and 2:", *[(torch.tensor([2.0, 1.0, 0.0]) / t).softmax(-1).numpy().round(3) for t in (1, 0.5, 2)])
    k, v, q = torch.tensor([[1.0, 0], [0, 1], [1, 1]]), torch.tensor([[4.0], [0], [6]]), torch.tensor([[0.0, 0], [0, 0], [2, 0]])
    print("attention, what each of three places takes with it:", attention(q, k, v)[:, 0].numpy().round(3))

    learner = Writer()
    texts = homework(4000, np.random.default_rng(0))
    train(learner, texts, 30, batch=64, watch=lambda step, loss: print(f"copying, step {step}: loss {loss:.2f}"), every=15)

    writer, draw = load(), torch.Generator().manual_seed(46)
    print(sum(weight.numel() for weight in writer.parameters()), "weights")
    for answer in answers(write(writer, [question((348, 286))] * 6, generator=draw)):
        print("  348+286 =", answer, "" if is_right((348, 286), answer) else "  wrong")
    test = problems(200, 3, np.random.default_rng(1), test=True)
    for temperature in (0, 1):
        written = answers(write(writer, [question(p) for p in test], temperature, draw))
        print("temperature", temperature, "right:", np.mean([is_right(p, a) for p, a in zip(test, written)]))
