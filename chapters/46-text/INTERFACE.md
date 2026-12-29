# The writer of chapter 46, for chapters 47 to 54

Everything is in `chapters/46-text/scratch.py`. Load it, do not copy it.

```python
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("text46", Path(__file__).parent / "../46-text/scratch.py")
text = importlib.util.module_from_spec(spec); spec.loader.exec_module(text)

writer = text.load(0, "cuda")          # five writers, 0 to 4, trained with different seeds; float32, in training mode, no dropout
```

`importlib` keeps one module, so its functions share their globals. `runpy.run_path(...)` gives a dictionary and works too.
Take a second `text.load(0)` as the reference model. Do not run `pretrain.py --replace`. The files `data/writer-*.npz` are fixed, because the numbers of all later chapters hang on them.

## The task

- a problem is a pair `(a, b)`, a question `"348+286="`, an answer `"500,620,634."`. The full stop ends an answer. The last number counts
- the pupils who wrote the training texts give five answers. With a carry: careless `524.` 50 %, right `634.` 15 %, worked `500,620,634.` 15 %, corrected `524,634.` 10 %, spoiled `634,524.` 10 %. Without a carry, careless and right are the same text
- `pupils(a, b)` gives the exact distribution as a dictionary, `careless(a, b)` and `worked(a, b)` the parts
- a tenth of all problems is held out (`held_out(a, b)`). Train on `problems(..., test=False)`, measure on `problems(..., test=True)`

## Functions

| call | arguments | result |
|---|---|---|
| `problems(count, digits, rng, test=False)` | NumPy generator, both numbers have `digits` digits | list of pairs |
| `question(problem)` | a pair | text |
| `encode(texts, width=40)` | list of texts | long tensor `[rows, 40]`, filled with `PAD` on the right, on the processor |
| `decode(ids)`, `answers(ids)` | token table | list of texts, whole or only the part after the first `=` |
| `write(model, questions, temperature=1.0, generator=None)` | list of question texts, a `torch.Generator` on the model's device or the global one | token table `[rows, 40]` with question and answer, no gradient, uses a cache. An answer without a full stop at place 40 is cut |
| `own(ids)` | token table | bool `[rows, 40]`, True for tokens that the policy chose, the full stop included |
| `log_probs(model, ids)` | token table | `[rows, 39]` with gradient, entry `t` belongs to token `t + 1`, 0 where `own` is False. The sum over a row is the log-probability of the answer |
| `model(ids)` | `[rows, places]` | numbers before the softmax `[rows, places, 17]`. `PAD` cannot be written |
| `model.hidden(ids)` | `[rows, places]` | `[rows, places, 96]`, for a value head or a reward head: `nn.Linear(96, 1)` |
| `is_right(problem, answer)` | pair and text of the answer | the strict verifier |
| `copy_loss(model, ids)`, `train(model, texts, steps, ...)` | | supervised training |
| `Writer(size=96, blocks=3, heads=4)` | | an untrained model, 342 929 weights |

Place of the full stop in a row: `(ids == text.END).int().argmax(1)` if the answer has ended. The state before the first own token is the place of the `=`.

A loop of a policy gradient method needs no more than this:

```python
asked = [p for p in text.problems(64, 3, rng) for _ in range(8)]
ids = text.write(writer, [text.question(p) for p in asked])
reward = torch.tensor([float(text.is_right(p, a)) for p, a in zip(asked, text.answers(ids))], device=ids.device)
loss = -(text.log_probs(writer, ids).sum(1) * (reward - reward.mean())).mean()
```

## What the writers can do

Share of right answers on held-out problems at temperature 1, 10 000 problems (2000 for five digits), from `results.json`:

| digits | pupils | writer 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| 2 | 0.736 | 0.749 | 0.735 | 0.736 | 0.750 | 0.736 |
| 3 | 0.582 | 0.598 | 0.600 | 0.596 | 0.598 | 0.601 |
| 4 | 0.502 | 0.040 | 0.438 | 0.434 | 0.430 | 0.035 |
| 5 | not in the homework | 0 | 0 | 0 | 0 | 0 |

- three digits are the main task. The writers know how to add and choose the wrong habit, so there is room from 0.60 to 1
- writer 0 with four digits is the task with rare success (about 1 answer in 25). Writers 1, 2 and 3 are good at it. Never average over the five writers there, and say which one was used
- five digits: nothing to learn from, success is never seen. The learned places also do not fit
- answers of three-digit problems have 6.8 own tokens on average, from 4 to 13 or more. `worked` and the two-number answers are longer, so length and correctness are related: with a carry, right answers are longer on average than wrong ones. `spoiled` is long and wrong, `right` short and right

## Two verifiers

- strict: `is_right`, the last number and a full stop
- a hole that suits chapter 54: accept if the right number stands anywhere, `str(a + b) in answer.rstrip(".").split(",")`. `634,524.` passes. The writers already do this in 7 to 9 % of the problems with a carry, so a learner finds it
- steps of a worked answer can be checked one by one against `worked(a, b)`, for rewards of the process. Learners of the outcome also write answers with a wrong step and a right end, such as `1700,1730,1739.`
- `?`, `<` and `>` are free tokens for calls of a tool. They have random, almost untrained weights, so a chapter that uses them has to show examples first

## Speed

Measured on a shared machine, three digits:

| | graphics card (16 GB, laptop) | one thread of the processor |
|---|---|---|
| `write` | 20 000 to 40 000 answers per second with 4096 at a time | about 500 per second with 512 at a time |
| one step of the loop above, 512 answers | 40 to 100 ms | about 3.5 s |
| `pretrain.py`, one writer | 60 to 100 s | not tried |

Memory on the graphics card: `write` takes 46 MB for 512 questions and 304 MB for 4096, one step of the loop above with 512 answers 414 MB. It grows with the number of rows, and 120 000 questions in one call took 12 GB. Cut long lists into parts of 4000.

Pilot runs to test this interface, one seed, not results: the loop above with normalised rewards within groups of 8, AdamW with rate 1e-4, writer 0. Strict verifier, three digits: from 0.57 to above 0.99 in about 80 steps, and the answers become `worked` ones. Verifier with the hole: it is satisfied in 0.99 of the cases after 80 steps, while the strict share stays between 0.54 and 0.62. Strict verifier, four digits: from 0.04 to 0.11 in 500 steps.

## The judge of chapter 47

`chapters/47-preferences/scratch.py` loads this chapter as `text` and adds a learned reward.

| call | result |
|---|---|
| `load_judge(device)` | the saved judge (`data/judge.npz`, writer 0 as its start, 30 000 pairs of careful raters, three digits). Fixed like the writers |
| `judge(ids)` | one score per row, read at the last character. Works for finished answers. Compare scores within one question only: the scores of right answers to different sums differ by 0.7 (standard deviation) |
| `texts(problems, answers)` | token table for the judge |
| `pairs(writer, problems, generator)` | two different answers of the writer to each problem |
| `taste(problem, answer, right=2.0, longer=0.0)` | the raters' own score, the true reward for measuring over-optimisation |
| `rate(problems, first, second, rng, noise=0.0, **likes)`, `circle(...)` | True where the first answer was preferred |
| `Judge(writer)`, `train_judge(judge, better, worse, steps)` | a new judge. 30 000 pairs and 1000 steps take 10 to 30 s on a graphics card |

The judge orders 96 % of the pairs of writer 0 correctly and is easy to exploit: in every one of 100 sums some wrong number scored above the right one, and one changed digit is noticed in 57 % of the cases only.
