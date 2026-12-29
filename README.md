# RL from the Ground Up

A course in reinforcement learning, from the mathematics of decisions to reproducible research. You write each algorithm
yourself, check its parts against exact or hand-computed values before training, and then look for where it breaks.

Read it at [armanasq.github.io/rl-from-the-ground-up](https://armanasq.github.io/rl-from-the-ground-up/). All ten parts,
chapters 00 to 70, are written.

## Who it is for

You know basic Python. No knowledge of reinforcement learning is assumed, and probability, linear algebra and gradients
are taught when they are first used.

## Status

| Chapters | Subject | Status |
|---|---|---|
| 00 | sequential decisions and the agent-environment loop | written |
| 01–07 | probability, gradient descent and matrices, bandits, Markov chains, decision processes, values, dynamic programming | written |
| 08–13 | Monte Carlo, temporal differences, Sarsa, Q-learning, eligibility traces, linear function approximation | written |
| 14–19 | neural networks and PyTorch, DQN, Double and dueling DQN, prioritised replay, distributional RL, Rainbow | written |
| 20–26 | policy gradients, REINFORCE, actor-critic, A2C and A3C, generalised advantages, TRPO, PPO | written |
| 27–31 | continuous actions, DDPG, TD3, SAC, learning more from every step | written |
| 32–38 | Dyna, tree search, learned models and planning, ensembles, AlphaZero and MuZero, world models, planning in a learned state | written |
| 39–45 | imitation, inverse reinforcement learning, offline learning, BCQ, CQL, IQL, Decision Transformer, judging a policy without running it | written |
| 46–54 | a small language model, preferences, RLHF, DPO, verifiable rewards, GRPO and its variants, tools, reward hacking | written |
| 55–61 | reading papers, planning experiments, statistics, removal studies, debugging, reproduction, a project of your own | written |
| 62–70 | optional chapters on memory, exploration, goals, skills, several agents, transfer, safety, generalisation and theory | written |

## Read and run

To read the book on your own machine you need only [Quarto](https://quarto.org), version 1.7 or later. From the repository
folder

```bash
quarto preview
```

builds the pages, opens them in a browser and rebuilds a page when its file is saved. Stop it with Ctrl-C. The pages need
no connection: formulas and interactive figures are served with the book. `quarto render` writes
the same pages to `_book/` without opening them. Opened as a file, a page shows its text but not its interactive figures,
because browsers block them there.

To run the code and the checks you also need Python 3.10 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run python chapters/00-the-problem/scratch.py      # the examples of the chapter
uv run python chapters/00-the-problem/validate.py     # its checks and experiments, under a minute
uv run python chapters/00-the-problem/exercise.py     # your solutions to Exercise 4
uv run pytest
uv run --extra deep python chapters/14-networks/scratch.py   # from chapter 14 on, with PyTorch and Gymnasium
```

[run.qmd](run.qmd) lists what each chapter's checks give and how long they take, and the predictions that failed.

## Repository layout

```text
index.qmd, roadmap.qmd      the landing page and the road map
run.qmd, symbols.qmd        one command and result per chapter, and the symbols and terms
references.qmd              the reference list
figures/                    the picture of the landing page, drawn by tools/landing.py
references.bib              the bibliography
_quarto.yml                 the book's settings
_extensions/coursebook/     the theme
kb/                         notes on concepts, sources and design decisions
tools/                      the search over sources, and checks of notes, prose, code blocks and citations
tests/                      tests of the text checks and of the interactive parts in a browser
chapters/NN-name/           a chapter: text, code, checks, exercises
.github/                    tests, publishing, theme updates and templates
```

Each chapter has its own folder, `chapters/NN-name/`, described in [CONTRIBUTING.md](CONTRIBUTING.md). The books, papers and
repositories that `kb/` refers to are not distributed. [kb/README.md](kb/README.md) explains the search over them.

## Questions and corrections

See [CONTRIBUTING.md](CONTRIBUTING.md). To cite the course, use [CITATION.cff](CITATION.cff).

## Licences

The code is under the [MIT licence](LICENSE), the text and figures under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The theme in `_extensions/coursebook/` has its own licences. [LICENSE-docs.md](LICENSE-docs.md) lists every case.
