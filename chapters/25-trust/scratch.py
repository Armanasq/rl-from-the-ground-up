"""The code of chapter 25, in the order of the text. Needs NumPy, PyTorch and Gymnasium.

    python scratch.py            # runs every example

Worlds are the arrays P and R of chapter 20. Networks and runs on CartPole come from chapters 21 and 22.
"""
import runpy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

two = runpy.run_path(str(Path(__file__).parent / "../22-actor-critic/scratch.py"))
one, twenty = two["one"], two["twenty"]
flat, softmax, values, visits, gradient = (twenty[name] for name in ("flat", "softmax", "values", "visits", "gradient"))


# ---------------------------------------------------------------- one knob
def share(theta):
    """The share of right for the preference theta of right, if left has the preference 0."""
    return 1 / (1 + np.exp(-theta))


def corridor(theta):
    """The value of the first room of the switched corridor, and its slope for theta. Both from the formula of chapter 20."""
    p = share(theta)
    value = (2 * p - 4) / (p * (1 - p))
    return value, 2 - (2 * p - 4) * (1 - 2 * p) / (p * (1 - p))


# ---------------------------------------------------------------- how much a policy has changed
def divergence(p, q):
    """KL(p, q) for every row."""
    return (p * np.log(p / q)).sum(axis=-1)


def change(P, old, new, gamma=1):
    """The KL divergence of an average move of the old policy."""
    often = visits(P, old, gamma)
    return often @ divergence(old, new) / often.sum()


# ---------------------------------------------------------------- what a step brings
def gain_by_room(P, R, old, new, gamma=1, seen_by="new"):
    """The lemma, room by room. seen_by="old" gives the forecast with the old visits."""
    v, q = values(P, R, old, gamma)
    often = visits(P, new if seen_by == "new" else old, gamma)
    return often * (new * (q - v[:, None])).sum(axis=1)


# ---------------------------------------------------------------- a step measured in behaviour
def fisher(P, policy, gamma=1):
    """How the average KL divergence bends around the policy, for all pairs of preferences."""
    rooms, moves = policy.shape
    often = visits(P, policy, gamma)
    F = np.zeros((rooms * moves, rooms * moves))
    for s, p in enumerate(policy):
        here = slice(s * moves, (s + 1) * moves)
        F[here, here] = often[s] / often.sum() * (np.diag(p) - np.outer(p, p))
    return F


def trust_step(P, R, h, delta, gamma=1):
    """The natural step in a table: along the advantages, as long as the KL divergence delta allows."""
    policy = softmax(h)
    v, q = values(P, R, policy, gamma)
    advantage = q - v[:, None]
    often = visits(P, policy, gamma)
    bend = (often / often.sum()) @ (policy * advantage ** 2).sum(axis=1)       # x F x for x = advantage
    return h + np.sqrt(2 * delta / bend) * advantage


# ---------------------------------------------------------------- solving F x = g without F
def conjugate_gradient(times, b, steps=10, enough=1e-10):
    """Solve A x = b, where times(v) returns A v. A has to be symmetric and must not bend downwards."""
    x, rest = torch.zeros_like(b), b.clone()           # rest = b - A x
    direction, size = rest.clone(), rest @ rest
    for _ in range(steps):
        if size < enough:
            break
        bent = times(direction)
        far = size / (direction @ bent)
        x += far * direction
        rest -= far * bent
        size, before = rest @ rest, size
        direction = rest + size / before * direction
    return x


# ---------------------------------------------------------------- trust region policy optimisation
def together(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def average_kl(old, new):
    """Both are tables of ln pi, one row per state."""
    return (old.exp() * (old - new)).sum(dim=1).mean()


def fisher_times(actor, states, damping=0.01):
    """The function v -> F v, from differentiating the KL divergence twice."""
    knobs = list(actor.parameters())
    logs = torch.log_softmax(actor(states), 1)
    kl, grad = average_kl(logs.detach(), logs), torch.autograd.grad
    slope = together(grad(kl, knobs, create_graph=True))
    return lambda v: together(grad(slope @ v, knobs, retain_graph=True)) + damping * v


def trpo_step(actor, states, actions, advantage, delta=0.01, search=True):
    """One step of the policy. Returns the KL divergence it caused and how often the step was halved, or None if no step was good enough."""
    knobs, each = list(actor.parameters()), torch.arange(len(actions))
    old = torch.log_softmax(actor(states), 1).detach()

    def forecast():
        logs = torch.log_softmax(actor(states), 1)
        ratio = (logs[each, actions] - old[each, actions]).exp()
        return (ratio * advantage).mean(), average_kl(old, logs)

    before, _ = forecast()
    g = together(torch.autograd.grad(before, knobs))
    times = fisher_times(actor, states)
    x = conjugate_gradient(times, g)
    full = torch.sqrt(2 * delta / (x @ times(x))) * x
    start = torch.nn.utils.parameters_to_vector(knobs).detach()
    with torch.no_grad():
        for halved in range(10 if search else 1):
            torch.nn.utils.vector_to_parameters(start + 0.5 ** halved * full, knobs)
            after, kl = forecast()
            if not search or (after > before and kl <= delta):
                return kl.item(), halved
        torch.nn.utils.vector_to_parameters(start, knobs)
    return 0.0, None


def gather(env, actor, critic, moves, rng, gamma):
    """Whole runs until there are enough moves. The return to go, continued by the critic if the clock stopped the run."""
    rows, lengths = [], []
    while sum(lengths) < moves:
        states, actions, rewards, terminated = two["play"](env, actor, rng)
        with torch.no_grad():
            last = 0.0 if terminated else critic(states[-1:]).item()
        back = one["returns_to_go"]([*rewards.tolist(), last], gamma)[:-1]
        rows.append((states[:-1], actions, torch.tensor(back)))
        lengths.append(len(actions))
    return *[torch.cat(column) for column in zip(*rows)], lengths


def train(env, moves, seed, delta=0.01, batch=1000, gamma=0.99, critic_lr=0.01, step=trpo_step, **options):
    """One step of the policy per batch. Returns the networks, the length of every run and what the steps reported."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    inputs = env.observation_space.shape[0]
    actor, critic = two["make_net"](inputs, int(env.action_space.n)), two["make_net"](inputs, 1)
    optimiser = torch.optim.Adam(critic.parameters(), lr=critic_lr)
    lengths, reports = [], []
    while sum(lengths) < moves:
        states, actions, back, new = gather(env, actor, critic, batch, rng, gamma)
        with torch.no_grad():
            advantage = back - critic(states)[:, 0]
        reports.append(step(actor, states, actions, advantage, delta, **options))
        for _ in range(20):
            optimiser.zero_grad()
            ((critic(states)[:, 0] - back) ** 2).mean().backward()
            optimiser.step()
        lengths += new
    return actor, critic, lengths, reports


if __name__ == "__main__":
    torch.set_num_threads(1)
    np.set_printoptions(precision=3, suppress=True)
    for before in (0.05, 0.5, 0.95):
        after = share(np.log(before / (1 - before)) + 1)
        print(f"share of right {before}, one step of the knob: {after:.3f}, divergence", divergence(np.array([before, 1 - before]), np.array([after, 1 - after])).round(3))

    P, R = flat()
    even = np.full((8, 4), 0.25)
    better = softmax(0.1 * gradient(P, R, even, 1))
    print("first step of chapter 20: gain by room", gain_by_room(P, R, even, better), "together", gain_by_room(P, R, even, better).sum().round(2))
    print("forecast with the old visits:", gain_by_room(P, R, even, better, seen_by="old").sum().round(2))

    h, steps = np.zeros((8, 4)), 0
    while values(P, R, softmax(h), 1)[0][0] < 4:
        h, steps = trust_step(P, R, h, 0.01), steps + 1
    print("natural steps from the even policy to a value of 4:", steps)

    A, b = torch.tensor([[3.0, 1.0], [1.0, 2.0]]), torch.tensor([5.0, 5.0])
    print("conjugate gradient after 1 and 2 steps:", conjugate_gradient(lambda v: A @ v, b, 1).numpy(), conjugate_gradient(lambda v: A @ v, b, 2).numpy())

    _, _, lengths, reports = train(gym.make("CartPole-v1"), 15_000, seed=0)
    print("CartPole with TRPO, average length of 20 runs:", [round(sum(lengths[i:i + 20]) / 20) for i in range(0, len(lengths) - 19, 20)])
    print("largest divergence", round(max(kl for kl, _ in reports), 4), "and steps halved", [halved for _, halved in reports])
