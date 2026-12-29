"""The code of chapter 26: proximal policy optimisation. Needs NumPy, PyTorch and Gymnasium.

    python scratch.py            # runs every example

Arrays of a rollout are [time, robot], as in chapter 23, and advantages() is the one of chapter 24.
"""
import runpy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

four = runpy.run_path(str(Path(__file__).parent / "../24-gae/scratch.py"))
Crew, rollout, advantages = four["Crew"], four["rollout"], four["advantages"]


# ---------------------------------------------------------------- the clipped forecast
def clipped(ratio, gain, clip=0.2):
    """What a move adds to the objective. ratio is new probability / old probability, gain the advantage."""
    return torch.minimum(ratio * gain, ratio.clamp(1 - clip, 1 + clip) * gain)


def same_tries(buttons, payments, passes, clip=0.2, step=0.5):
    """Learn from the same tries of a slot machine again and again. All buttons had the same chance when they were tried."""
    h = torch.zeros(3, requires_grad=True)
    gain = payments - payments.mean()
    for _ in range(passes):
        ratio = torch.softmax(h, 0)[buttons] / (1 / 3)
        slope, = torch.autograd.grad(clipped(ratio, gain, clip).mean(), h)
        h = (h + step * slope).detach().requires_grad_()
    return torch.softmax(h, 0).detach()


# ---------------------------------------------------------------- networks
def make_net(inputs, outputs, last, hidden=64):
    """Two layers of tanh. The weights start as orthogonal matrices, stretched by sqrt(2), and in the last layer by `last`."""
    layers = [torch.nn.Linear(inputs, hidden), torch.nn.Linear(hidden, hidden), torch.nn.Linear(hidden, outputs)]
    for layer, stretch in zip(layers, (2 ** 0.5, 2 ** 0.5, last)):
        torch.nn.init.orthogonal_(layer.weight, stretch)
        torch.nn.init.zeros_(layer.bias)
    return torch.nn.Sequential(layers[0], torch.nn.Tanh(), layers[1], torch.nn.Tanh(), layers[2])


class Buttons(torch.nn.Module):
    """A policy with a few actions to choose from. ppo() uses only sample() and judge()."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.net = make_net(inputs, outputs, last=0.01)

    def sample(self, states, rng):
        """Actions for the states, and the logarithm of their probabilities."""
        logs = torch.log_softmax(self.net(states), -1)
        actions = (rng.random((len(logs), 1)) > logs.exp().numpy().cumsum(axis=1)[:, :-1]).sum(axis=1)
        return actions, logs[torch.arange(len(logs)), torch.from_numpy(actions)].numpy()

    def judge(self, states, actions):
        """The same logarithm for given actions, and the entropy."""
        logs = torch.log_softmax(self.net(states), -1)
        return logs.gather(-1, actions[:, None])[:, 0], -(logs.exp() * logs).sum(-1)


# ---------------------------------------------------------------- proximal policy optimisation
def collect(crew, actor, critic, steps, rng, gamma, lam):
    """A rollout as five long rows: states, actions, their old logarithms, advantages and targets for the critic."""
    old = []

    def act(states):
        with torch.no_grad():
            actions, logs = actor.sample(torch.from_numpy(states), rng)
        old.append(logs)                                          # now, before the policy changes
        return actions

    states, actions, rewards, terminated, truncated, real = rollout(crew, act, steps)
    states = torch.from_numpy(states)
    with torch.no_grad():
        values = critic(states)[..., 0].numpy()
    gain = advantages(rewards, values, terminated, truncated, gamma, lam)
    columns = states[:-1], torch.from_numpy(actions), torch.from_numpy(np.array(old)), torch.from_numpy(gain).float(), torch.from_numpy(gain + values[:-1]).float()
    return [column[torch.from_numpy(real)] for column in columns]     # a new start is no move


def ppo_loss(actor, critic, states, actions, old, gain, target, clip=0.2, value_weight=0.5, bonus=0.01, normalise=True):
    if normalise:
        gain = (gain - gain.mean()) / (gain.std() + 1e-8)
    new, entropy = actor.judge(states, actions)
    error = critic(states)[:, 0] - target
    return -clipped((new - old).exp(), gain, clip).mean() + value_weight * 0.5 * (error ** 2).mean() - bonus * entropy.mean()


def ppo(envs, moves, seed, steps=128, epochs=4, parts=4, lr=2.5e-4, gamma=0.99, lam=0.95, max_norm=0.5, make_actor=Buttons, watch=lambda *_: None, **options):
    """`moves` counts the steps of all robots together. The options go to ppo_loss(), and watch(actor, critic, batch, update) is called after every update."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 1])                        # other numbers than the world draws from its seed
    inputs, space = envs.single_observation_space.shape[0], envs.single_action_space
    actor, critic = make_actor(inputs, int(space.n) if hasattr(space, "n") else space.shape[0]), make_net(inputs, 1, last=1.0)
    knobs = [*actor.parameters(), *critic.parameters()]
    optimiser = torch.optim.Adam(knobs, lr=lr, eps=1e-5)
    crew, updates = Crew(envs, seed), moves // (steps * envs.num_envs)
    for update in range(updates):
        optimiser.param_groups[0]["lr"] = lr * (1 - update / updates)
        batch = collect(crew, actor, critic, steps, rng, gamma, lam)
        for _ in range(epochs):
            for rows in np.array_split(rng.permutation(len(batch[0])), parts):
                optimiser.zero_grad()
                ppo_loss(actor, critic, *(column[rows] for column in batch), **options).backward()
                torch.nn.utils.clip_grad_norm_(knobs, max_norm)
                optimiser.step()
        watch(actor, critic, batch, update)
    return actor, critic


if __name__ == "__main__":
    torch.set_num_threads(1)
    for gain in (1.0, -1.0):
        for r in (0.7, 1.0, 1.3):
            ratio = torch.tensor(r, requires_grad=True)
            value = clipped(ratio, torch.tensor(gain))
            value.backward()
            print(f"advantage {gain:+.0f}, ratio {r}: adds {value:.1f}, slope {ratio.grad:.0f}")

    buttons = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2])
    payments = torch.tensor([0, 2, 1, 1, 1, 3, 2, 0, 3, 1, 3, 4.0])
    for clip in (float("inf"), 0.2):
        p = same_tries(buttons, payments, 200, clip)
        print(f"200 passes over 12 tries with the clip range {clip}: {p.numpy().round(2)}, true earnings {p @ torch.tensor([1, 2, 0.5]):.2f} instead of 1.17")

    gain = torch.tensor([4.0, 5.0, 9.0])
    print("three good moves after normalising:", ((gain - gain.mean()) / gain.std()).numpy().round(2))

    lengths = []

    def watch(actor, critic, batch, update):
        if update % 10 == 9:
            crew = Crew(gym.make_vec("CartPole-v1", num_envs=10), 1)
            alive, total = np.ones(10, bool), 0
            with torch.no_grad():
                while alive.any():
                    total += alive.sum()
                    rollout(crew, lambda s: actor.sample(torch.from_numpy(s), rng)[0], 1)
                    alive &= ~crew.over
            lengths.append(round(total / 10))

    rng = np.random.default_rng(0)
    ppo(gym.make_vec("CartPole-v1", num_envs=4), 20_480, seed=0, lr=1e-3, watch=watch)
    print("CartPole, length of 10 fresh runs after every 5120 moves:", lengths)
