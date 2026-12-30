# RL from the Ground Up

[![Tests](https://github.com/Armanasq/rl-from-the-ground-up/actions/workflows/test.yml/badge.svg)](https://github.com/Armanasq/rl-from-the-ground-up/actions/workflows/test.yml)
[![Site](https://github.com/Armanasq/rl-from-the-ground-up/actions/workflows/publish.yml/badge.svg)](https://armanasq.github.io/rl-from-the-ground-up/)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-blue)](LICENSE-docs.md)

A reinforcement learning course in 71 chapters, from probability to reproducing a paper. You write every algorithm yourself
and test its parts against answers you can trust, before any training.

**[Read the course](https://armanasq.github.io/rl-from-the-ground-up/)** · [Road map](https://armanasq.github.io/rl-from-the-ground-up/roadmap.html) · [Results of every chapter](https://armanasq.github.io/rl-from-the-ground-up/run.html) · [Cite](#cite)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/landing-dark.svg">
  <img src="figures/landing-light.svg" width="100%" alt="Three floor plans of the same small flat with one arrow per room. After 10 runs one of the eight arrows is the best move, after 100 runs two, after 2000 runs six.">
</picture>

*A robot looks for its charger (+10). Solid arrows are the best move of a room, calculated exactly. After 2000 runs two
rooms are still wrong, and [chapter 11](https://armanasq.github.io/rl-from-the-ground-up/chapters/11-q-learning/) measures how far such a learner stays from the exact answer.*

You need basic Python. The mathematics is taught where it is first used.

## Chapters

| Part | Chapters |
|---|---|
| Foundations | [00&nbsp;decisions in sequence](https://armanasq.github.io/rl-from-the-ground-up/chapters/00-the-problem/) · [01&nbsp;probability](https://armanasq.github.io/rl-from-the-ground-up/chapters/01-probability/) · [02&nbsp;gradient descent](https://armanasq.github.io/rl-from-the-ground-up/chapters/02-descent/) · [03&nbsp;bandits](https://armanasq.github.io/rl-from-the-ground-up/chapters/03-bandits/) · [04&nbsp;Markov chains](https://armanasq.github.io/rl-from-the-ground-up/chapters/04-markov/) · [05&nbsp;decision processes](https://armanasq.github.io/rl-from-the-ground-up/chapters/05-decisions/) · [06&nbsp;values](https://armanasq.github.io/rl-from-the-ground-up/chapters/06-values/) · [07&nbsp;dynamic programming](https://armanasq.github.io/rl-from-the-ground-up/chapters/07-solving/) |
| Learning from experience | [08&nbsp;Monte Carlo](https://armanasq.github.io/rl-from-the-ground-up/chapters/08-runs/) · [09&nbsp;temporal differences](https://armanasq.github.io/rl-from-the-ground-up/chapters/09-errors/) · [10&nbsp;Sarsa](https://armanasq.github.io/rl-from-the-ground-up/chapters/10-sarsa/) · [11&nbsp;Q-learning](https://armanasq.github.io/rl-from-the-ground-up/chapters/11-q-learning/) · [12&nbsp;eligibility traces](https://armanasq.github.io/rl-from-the-ground-up/chapters/12-traces/) · [13&nbsp;linear features](https://armanasq.github.io/rl-from-the-ground-up/chapters/13-features/) |
| Values from networks | [14&nbsp;neural networks](https://armanasq.github.io/rl-from-the-ground-up/chapters/14-networks/) · [15&nbsp;DQN](https://armanasq.github.io/rl-from-the-ground-up/chapters/15-dqn/) · [16&nbsp;Double and dueling DQN](https://armanasq.github.io/rl-from-the-ground-up/chapters/16-double/) · [17&nbsp;prioritised replay, noisy nets](https://armanasq.github.io/rl-from-the-ground-up/chapters/17-replay/) · [18&nbsp;C51, QR-DQN, IQN](https://armanasq.github.io/rl-from-the-ground-up/chapters/18-distributions/) · [19&nbsp;Rainbow](https://armanasq.github.io/rl-from-the-ground-up/chapters/19-rainbow/) |
| Learning the policy itself | [20&nbsp;policy gradients](https://armanasq.github.io/rl-from-the-ground-up/chapters/20-policies/) · [21&nbsp;REINFORCE](https://armanasq.github.io/rl-from-the-ground-up/chapters/21-reinforce/) · [22&nbsp;actor-critic](https://armanasq.github.io/rl-from-the-ground-up/chapters/22-actor-critic/) · [23&nbsp;A2C, A3C](https://armanasq.github.io/rl-from-the-ground-up/chapters/23-parallel/) · [24&nbsp;GAE](https://armanasq.github.io/rl-from-the-ground-up/chapters/24-gae/) · [25&nbsp;TRPO](https://armanasq.github.io/rl-from-the-ground-up/chapters/25-trust/) · [26&nbsp;PPO](https://armanasq.github.io/rl-from-the-ground-up/chapters/26-ppo/) |
| Actions without a list | [27&nbsp;Gaussian policies](https://armanasq.github.io/rl-from-the-ground-up/chapters/27-continuous/) · [28&nbsp;DDPG](https://armanasq.github.io/rl-from-the-ground-up/chapters/28-ddpg/) · [29&nbsp;TD3](https://armanasq.github.io/rl-from-the-ground-up/chapters/29-td3/) · [30&nbsp;SAC](https://armanasq.github.io/rl-from-the-ground-up/chapters/30-sac/) · [31&nbsp;REDQ, DroQ, CrossQ](https://armanasq.github.io/rl-from-the-ground-up/chapters/31-efficient/) |
| Learning a model | [32&nbsp;Dyna](https://armanasq.github.io/rl-from-the-ground-up/chapters/32-dyna/) · [33&nbsp;tree search](https://armanasq.github.io/rl-from-the-ground-up/chapters/33-search/) · [34&nbsp;learned models, MPC](https://armanasq.github.io/rl-from-the-ground-up/chapters/34-models/) · [35&nbsp;PETS, MBPO](https://armanasq.github.io/rl-from-the-ground-up/chapters/35-ensembles/) · [36&nbsp;AlphaZero, MuZero](https://armanasq.github.io/rl-from-the-ground-up/chapters/36-muzero/) · [37&nbsp;PlaNet, Dreamer](https://armanasq.github.io/rl-from-the-ground-up/chapters/37-dreams/) · [38&nbsp;TD-MPC](https://armanasq.github.io/rl-from-the-ground-up/chapters/38-latent-planning/) |
| Learning from recordings | [39&nbsp;behavioural cloning, DAgger](https://armanasq.github.io/rl-from-the-ground-up/chapters/39-imitation/) · [40&nbsp;inverse RL, GAIL](https://armanasq.github.io/rl-from-the-ground-up/chapters/40-motives/) · [41&nbsp;offline RL](https://armanasq.github.io/rl-from-the-ground-up/chapters/41-offline/) · [42&nbsp;BCQ, CQL](https://armanasq.github.io/rl-from-the-ground-up/chapters/42-caution/) · [43&nbsp;TD3+BC, IQL](https://armanasq.github.io/rl-from-the-ground-up/chapters/43-offline-actors/) · [44&nbsp;Decision Transformer](https://armanasq.github.io/rl-from-the-ground-up/chapters/44-sequences/) · [45&nbsp;off-policy evaluation](https://armanasq.github.io/rl-from-the-ground-up/chapters/45-judging/) |
| Language models | [46&nbsp;a small language model](https://armanasq.github.io/rl-from-the-ground-up/chapters/46-text/) · [47&nbsp;reward models](https://armanasq.github.io/rl-from-the-ground-up/chapters/47-preferences/) · [48&nbsp;RLHF](https://armanasq.github.io/rl-from-the-ground-up/chapters/48-rlhf/) · [49&nbsp;DPO](https://armanasq.github.io/rl-from-the-ground-up/chapters/49-dpo/) · [50&nbsp;verifiable rewards](https://armanasq.github.io/rl-from-the-ground-up/chapters/50-verifiable/) · [51&nbsp;GRPO](https://armanasq.github.io/rl-from-the-ground-up/chapters/51-grpo/) · [52&nbsp;RLOO, DAPO, Dr. GRPO, GSPO](https://armanasq.github.io/rl-from-the-ground-up/chapters/52-variants/) · [53&nbsp;tools and turns](https://armanasq.github.io/rl-from-the-ground-up/chapters/53-agents/) · [54&nbsp;reward hacking](https://armanasq.github.io/rl-from-the-ground-up/chapters/54-hacking/) |
| Becoming a researcher | [55&nbsp;reading a paper](https://armanasq.github.io/rl-from-the-ground-up/chapters/55-reading/) · [56&nbsp;experimental design](https://armanasq.github.io/rl-from-the-ground-up/chapters/56-design/) · [57&nbsp;statistics](https://armanasq.github.io/rl-from-the-ground-up/chapters/57-statistics/) · [58&nbsp;ablations](https://armanasq.github.io/rl-from-the-ground-up/chapters/58-ablations/) · [59&nbsp;debugging](https://armanasq.github.io/rl-from-the-ground-up/chapters/59-debugging/) · [60&nbsp;reproduction](https://armanasq.github.io/rl-from-the-ground-up/chapters/60-reproduction/) · [61&nbsp;your own project](https://armanasq.github.io/rl-from-the-ground-up/chapters/61-project/) |
| Directions | [62&nbsp;memory](https://armanasq.github.io/rl-from-the-ground-up/chapters/62-memory/) · [63&nbsp;exploration](https://armanasq.github.io/rl-from-the-ground-up/chapters/63-curiosity/) · [64&nbsp;goals](https://armanasq.github.io/rl-from-the-ground-up/chapters/64-goals/) · [65&nbsp;skills](https://armanasq.github.io/rl-from-the-ground-up/chapters/65-skills/) · [66&nbsp;several agents](https://armanasq.github.io/rl-from-the-ground-up/chapters/66-together/) · [67&nbsp;transfer and meta-RL](https://armanasq.github.io/rl-from-the-ground-up/chapters/67-transfer/) · [68&nbsp;safety](https://armanasq.github.io/rl-from-the-ground-up/chapters/68-safety/) · [69&nbsp;generalisation](https://armanasq.github.io/rl-from-the-ground-up/chapters/69-generalisation/) · [70&nbsp;theory](https://armanasq.github.io/rl-from-the-ground-up/chapters/70-theory/) |

The last part is optional, and its chapters can be read in any order.

## Run the code

You need Python 3.10 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Armanasq/rl-from-the-ground-up.git
cd rl-from-the-ground-up
uv sync
uv run python chapters/11-q-learning/scratch.py     # the method
uv run python chapters/11-q-learning/validate.py    # its checks, 2 minutes
```

From chapter 14 on the programs use PyTorch and Gymnasium, a download of a few gigabytes. `--smoke` runs a short version.

```bash
uv run --extra deep python chapters/26-ppo/validate.py --smoke
```

With [Quarto](https://quarto.org) 1.7 or later, `quarto preview` opens the course on your own computer, without a connection.

## In each chapter

| File | |
|---|---|
| `index.qmd` | the text, with figures you can play with |
| `scratch.py` | the method, written from an empty file |
| `validate.py` | checks against exact, published or hand-computed answers, and the experiments |
| `exercise.py`, `solutions.py` | an exercise that tells you whether your program is right, and a solution |

## Some results

- PPO with the settings of CleanRL reaches 500.0 ± 0.0 on CartPole and −85.0 ± 3.6 on Acrobot. Published are 490.0 ± 6.1 and
  −86.4 ± 1.3 ([chapter 26](https://armanasq.github.io/rl-from-the-ground-up/chapters/26-ppo/))
- Q-learning from recorded data scores 100 on the steps of a random driver and −31 on those of an expert
  ([chapter 41](https://armanasq.github.io/rl-from-the-ground-up/chapters/41-offline/))
- A figure from a paper of 1988 does not come out of the experiment it describes. With 5 walks per training set in place of
  10, every readable dot fits ([chapter 60](https://armanasq.github.io/rl-from-the-ground-up/chapters/60-reproduction/))

Of 363 predictions 82 were wrong: 43 of the 128 written before any trial run, and 39 of the 235 written after one. They are
[listed with the results](https://armanasq.github.io/rl-from-the-ground-up/run.html#sec-failed). Mistakes made while building the course are in the [ledger](kb/ledger.md).

## Limits

- Experiments are small, so that one computer can run them. They use CartPole, Acrobot, Pendulum and worlds written for the
  course, not Atari or MuJoCo
- Training on a graphics card does not repeat exactly. [Run it and compare](https://armanasq.github.io/rl-from-the-ground-up/run.html) names the chapters where a second run
  differed
- The pages are tested in Chrome, Firefox and WebKit on a desktop, not on phones or in Safari itself

## Cite

```bibtex
@book{asgharpoor2026rl,
  author = {Asgharpoor Golroudbari, Arman},
  title  = {{RL} from the Ground Up},
  year   = {2026},
  url    = {https://armanasq.github.io/rl-from-the-ground-up/},
  note   = {Version 1.0.0}
}
```

## Contribute

Found an error? [Open an issue](https://github.com/Armanasq/rl-from-the-ground-up/issues/new/choose). For changes, see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Licences

Code [MIT](LICENSE), text and figures [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[LICENSE-docs.md](LICENSE-docs.md) has the details, including the theme and its fonts.
