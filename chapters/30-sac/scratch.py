"""The code of chapter 30, in the order of the text. Needs NumPy, PyTorch and Gymnasium.

    python scratch.py            # runs every example

Worlds are the arrays P and R of chapter 20, and the rail and the pendulums of chapter 27. As in chapters 28 and 29 several learners
train side by side, and the first index of every array is the learner. Chapter 31 uses this file.
"""
import copy
import runpy
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).parent
two = runpy.run_path(str(here / "../22-actor-critic/scratch.py"))
flat, softmax, values, entropy = two["flat"], two["softmax"], two["values"], two["entropy"]
seven = runpy.run_path(str(here / "../27-continuous/scratch.py"))
Rails, log_density, log_squashed, log_squash_slope = (seven[name] for name in ("Rails", "log_density", "log_squashed", "log_squash_slope"))
nine = runpy.run_path(str(here / "../29-td3/scratch.py"))           # which loads chapter 28
Nets, Critic, Memory, Pendulums, follow, to_range = (nine["before"][name] for name in ("Nets", "Critic", "Memory", "Pendulums", "follow", "to_range"))
twin_values = nine["twin_values"]


# ---------------------------------------------------------------- one decision
def soft_max(q, alpha):
    """The largest possible average pay plus alpha times the entropy, along the last axis."""
    top = q.max(axis=-1)
    return top + alpha * np.log(np.exp((q - top[..., None]) / alpha).sum(axis=-1))


def log_shares(q, alpha):
    """The logarithms of the best shares, softmax(q / alpha), without a division by 0."""
    return (q - soft_max(q, alpha)[..., None]) / alpha


# ---------------------------------------------------------------- many decisions
def soft_values(P, R, alpha, gamma=1.0, limit=1e4):
    """Value iteration for reward plus alpha times entropy. Returns the values, q and the best policy, or None if the values grow without end."""
    r, V = (P * R).sum(axis=2), np.zeros(P.shape[2])               # the ends stay 0
    change = 1
    while change > 1e-12:
        q = r + gamma * P @ V
        new = soft_max(q, alpha)
        change = np.abs(new - V[:len(P)]).max()
        V[:len(P)] = new
        if new.max() > limit:
            return None
    return V[:len(P)], q, softmax(q / alpha)


def per_run(P, policy, x, gamma=1.0):
    """What a run brings from each room if every visit to room s pays x[s]. Linear equations."""
    go = np.einsum("sa,sat->st", policy, P)[:, :len(P)]
    return np.linalg.solve(np.eye(len(P)) - gamma * go, x)


def two_doors(doors=3):
    """From the start one way leads to a corridor and one to a hall. The corridor has one door to the prize, the hall has several."""
    P, R = np.zeros((3, doors, 4)), np.full((3, doors, 4), -1000.0)      # -1000 for a door that does not exist
    P[:, :, 3] = 1
    P[0, :2, 3], P[0, 0, 1], P[0, 1, 2] = 0, 1, 1
    R[0, 0, 1] = R[0, 1, 2] = 0
    R[1, 0, 3] = R[2, :, 3] = 1
    return P, R


def soft_learning(P, R, alpha, learners, steps, rng, gamma=1.0, mistake=None, every=1000):
    """Each step draws a room, a move and what follows from a memory in which all moves are equally frequent, and corrects one number.

    `mistake` can be "sign", "after the end" or "own surprise".
    """
    each, rooms = np.arange(learners), len(P)
    q = np.zeros((learners, P.shape[2], P.shape[1]))                # with a row for each end
    count, path = np.ones_like(q), []
    draw = lambda p: (rng.random((learners, 1)) > p.cumsum(axis=1)[:, :-1]).sum(axis=1)
    for k in range(steps):
        s, a = rng.integers(rooms, size=learners), rng.integers(P.shape[1], size=learners)
        new = draw(P[s, a])
        b = draw(softmax(q[each, new] / alpha))                     # the next action comes from the policy
        log_p = log_shares(q[each, new], alpha)[each, b]
        promise = q[each, new, b] - alpha * (-log_p if mistake == "sign" else log_p)
        target = R[s, a, new] + gamma * promise * ((new < rooms) | (mistake == "after the end"))
        if mistake == "own surprise":
            target -= alpha * log_shares(q[each, s], alpha)[each, a]
        count[each, s, a] += 1
        q[each, s, a] += (target - q[each, s, a]) / count[each, s, a] ** 0.7
        if (k + 1) % every == 0:
            path.append(q[:, :rooms].copy())
    return np.array(path)


# ---------------------------------------------------------------- an action that is a number
def two_peaks(a):
    """What a push pays. The left peak is the higher one, the right peak is three times as wide."""
    return torch.exp(-0.5 * ((a + 0.5) / 0.1) ** 2) + 0.9 * torch.exp(-0.5 * ((a - 0.4) / 0.3) ** 2)


def best_density(pay, alpha, points=20_001):
    """The best density on a fine grid over -1 ... 1, and what it is worth."""
    a = torch.linspace(-1, 1, points, dtype=torch.float64)
    width = 2 / (points - 1)
    q = pay(a)
    worth = alpha * (torch.logsumexp(q / alpha, 0) + np.log(width))
    return a, torch.exp((q - worth) / alpha), worth.item()


def worth_exactly(pay, mean, log_std, alpha):
    """Average pay plus alpha times entropy of a squashed normal distribution, added up over a fine grid."""
    u = torch.linspace(-9, 9, 6001, dtype=torch.float64)
    logs = log_density(u[:, None], mean, log_std)
    p = torch.exp(logs) * (u[1] - u[0])
    return (p * (pay(torch.tanh(u)) - alpha * (logs - log_squash_slope(u[:, None])))).sum()


def climb(pay, mean, log_std, alpha, steps, size=0.02, draws=64, seed=0):
    """Gradient ascent with drawn actions. The noise is drawn first, and the action is a smooth function of the two knobs."""
    torch.manual_seed(seed)
    knobs = torch.tensor([mean, log_std], requires_grad=True)
    path = [knobs.tolist()]
    for _ in range(steps):
        u = knobs[0] + torch.exp(knobs[1]) * torch.randn(draws, 1)
        gain = pay(torch.tanh(u[:, 0])) - alpha * log_squashed(u, knobs[:1], knobs[1:])
        slope, = torch.autograd.grad(gain.mean(), knobs)
        with torch.no_grad():
            knobs += size * slope
        path.append(knobs.tolist())
    return np.array(path)


# ---------------------------------------------------------------- soft actor-critic
class Actor(Nets):
    """A mean and the logarithm of a spread for every state and every part of the action."""

    def __init__(self, learners, inputs, actions, **more):
        super().__init__(learners, inputs, 2 * actions, **more)

    def forward(self, state):
        mean, log_std = super().forward(state).chunk(2, -1)
        return mean, log_std.clamp(-10, 2)

    def draw(self, state):
        """An action in -1 ... 1 and its log-density. Slopes pass through both."""
        mean, log_std = self(state)
        u = mean + torch.exp(log_std) * torch.randn_like(mean)
        return torch.tanh(u), log_squashed(u, mean, log_std)


def soft_target(reward, terminated, values, log_next, alpha, gamma):
    """`values` are those of the critics for the next action. Nothing follows a real end, and that includes the entropy."""
    promise = values.min(0).values - alpha * log_next
    return reward + gamma * (1 - terminated) * promise


def actor_loss(actor, critics, state, alpha):
    action, log_p = actor.draw(state)
    promise = twin_values(critics, state, action).min(0).values
    return (alpha * log_p - promise).mean(-1).sum(), log_p.detach()


def temperature_loss(log_alpha, log_p, goal):
    """The entropy is the average of -log_p. While it is above the goal, this loss falls if alpha falls."""
    entropy = -log_p.mean(-1, keepdim=True)
    return (log_alpha.exp() * (entropy - goal)).sum()


def sac(world, actor, critics, moves, seed, alpha=None, goal=-1.0, gamma=0.97, lr=1e-3, batch=64, tau=0.005, first=1000, scale=0.1, size=100_000,
        temperature_loss=temperature_loss, clock_is_end=False, look=None):
    """Soft actor-critic, one step of everything per move. alpha=None lets the temperature find the entropy `goal`."""
    torch.manual_seed(seed)
    rng, bounded = np.random.default_rng(seed), np.isfinite(world.high)
    memory, slow = Memory(world.count, size, world.inputs, world.actions), copy.deepcopy(critics)
    log_alpha = torch.full((world.count, 1), float(np.log(alpha or 1.0)), requires_grad=True)
    for_actor, for_critics, for_alpha = (torch.optim.Adam(x, lr=lr, fused=True) for x in (actor.parameters(), critics.parameters(), [log_alpha]))
    state = world.restart(np.ones(world.count, bool))
    for t in range(moves):
        if look:
            look(t, actor, critics, log_alpha.detach().exp(), memory)
        with torch.no_grad():
            action = actor.draw(torch.from_numpy(state)[:, None])[0][:, 0].numpy()
        if t < first and bounded:
            action = rng.uniform(-1, 1, action.shape).astype(np.float32)
        new, reward, terminated, truncated = world.step(to_range(action, world.low, world.high) if bounded else action)
        over = terminated | truncated
        memory.add(state, action, scale * reward, new, over if clock_is_end else terminated)
        state = world.restart(over) if over.any() else new
        if t < first:
            continue
        s, a, r, s2, ended = memory.draw(batch, rng)
        now = log_alpha.detach().exp()
        with torch.no_grad():
            next_action, log_next = actor.draw(s2)
            target = soft_target(r, ended, twin_values(slow, s2, next_action), log_next, now, gamma)
        step(for_critics, ((twin_values(critics, s, a) - target) ** 2).mean(-1).sum())
        loss, log_p = actor_loss(actor, critics, s, now)
        step(for_actor, loss)
        if alpha is None:
            step(for_alpha, temperature_loss(log_alpha, log_p, goal))
        follow(slow, critics, tau)
    return log_alpha.detach().exp()[:, 0].numpy()


def step(optimiser, loss):
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()


# ---------------------------------------------------------------- on the rail, where the answer is known
class RailActor(torch.nn.Module):
    """The mean is a weight times the position, and the spread is the same everywhere. No squashing."""

    def __init__(self, learners):
        super().__init__()
        self.gain, self.log_std = (torch.nn.Parameter(torch.full((learners, 1, 1), x)) for x in (0.0, -1.0))

    def draw(self, state):
        mean, log_std = self.gain * state, self.log_std.expand_as(state)
        u = mean + torch.exp(log_std) * torch.randn_like(mean)
        return u, log_density(u, mean, log_std)


class RailCritic(torch.nn.Module):
    """A weight for each of 1, s^2, s a and a^2. The true values have this form."""

    def __init__(self, learners):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(learners, 4, 1))

    def forward(self, s, a):
        return (torch.cat([torch.ones_like(s), s ** 2, s * a, a ** 2], -1) @ self.w)[..., 0]


def rail_answer(alpha):
    """The best rule, the best spread, and the four weights of the soft q on the rail of chapter 27, with p = 5 and discount 0.8."""
    p, gamma = 5.0, 0.8
    bend = 4 + gamma * p                                            # what a push costs, now and later, times its square
    spread = (alpha / (2 * bend)) ** 0.5
    constant = (alpha / 2 * np.log(np.pi * alpha / bend) - gamma * p * 0.25) / (1 - gamma)       # v(s) = constant - p s^2
    return 0.5, spread, np.array([gamma * (constant - p * 0.25), -3 - gamma * p, -2 * gamma * p, -bend])


class ShortRail(Rails):
    """The rail with motors from -2 to 2 and runs of 10 moves. The clock ends a run, never the world."""
    low, high = -2.0, 2.0

    def __init__(self, learners, seed):
        super().__init__(learners, seed, length=10)


def mean_action(actor):
    """The actor without noise, in the form that test() of chapter 28 wants."""
    act = lambda state: torch.tanh(actor(state)[0])
    act.w = actor.w
    return act


if __name__ == "__main__":
    torch.set_num_threads(1)
    np.set_printoptions(precision=3, suppress=True)
    pay = np.array([3.0, 2.0, 1.0])
    print("pays 3, 2, 1 and temperature 1: shares", softmax(pay), "worth", soft_max(pay, 1).round(3))
    P, R = two_doors()
    V, _, policy = soft_values(P, R, 0.5)
    print("two doors: values", V, "and the start goes to corridor and hall with", policy[0, :2])

    P, R = flat()
    for alpha in (0.1, 0.3, 0.6, 0.8):
        found = soft_values(P, R, alpha)
        if found is None:
            print("flat, temperature", alpha, ": the values grow without end")
            continue
        V, _, policy = found
        pay = per_run(P, policy, (policy * (P * R).sum(axis=2)).sum(axis=1))[0]
        print("flat, temperature", alpha, ": soft value", V[0].round(2), "reward", pay.round(2), "moves", per_run(P, policy, np.ones(8))[0].round(1))

    print("two peaks, temperature 0.2: best", round(best_density(two_peaks, 0.2)[2], 3), end=" ")
    for start in (-0.7, 0.5):
        mean, log_std = climb(two_peaks, start, -2.0, 0.2, 700)[-1]
        print(f"| from {start}: mean {mean:.2f}, spread {np.exp(log_std):.2f}, worth {worth_exactly(two_peaks, torch.tensor([mean]), torch.tensor([log_std]), 0.2):.3f}", end=" ")
    print()

    actor = RailActor(3)
    alpha = sac(ShortRail(3, 0), actor, RailCritic(6), 1200, 0, first=500, gamma=0.8, lr=6e-3, tau=0.02)
    print("rail, 1200 moves: rule", -2 * actor.gain.flatten().detach().numpy(), "temperature", alpha, "(best 0.5 and 0.051, 4000 moves are needed)")
