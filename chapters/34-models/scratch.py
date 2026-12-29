"""Chapter 34: a learned model of the world, and planning with it.   python scratch.py

States are arrays of shape (many, numbers in a state), actions (many, numbers in an action), plans (many, moves, numbers in an action).
A model is a function: model(states, actions) gives the next states.
"""
import numpy as np
import torch
from torch import nn


# ---------------------------------------------------------------- a robot on a smooth floor
def cart(state, push, keep=0.9):
    """A state is (position, speed). The floor lets the robot keep a share of its speed."""
    speed = keep * state[..., 1:] + push
    return np.concatenate([state[..., :1] + speed, speed], axis=-1)


def cart_reward(state, push):
    """The charger is at 0. Distance, speed and pushing all cost."""
    return -(state ** 2).sum(-1) - 10 * (push ** 2).sum(-1)


def slippery_cart(state, push):
    """The same robot, but its wheels slip if it pushes harder than 1."""
    return cart(state, np.where(np.abs(push) > 1, 0.5 * np.sign(push), push))


def fit_linear(state, action, new):
    """The matrices A and B for which A s + B a comes closest to the recorded next states."""
    both = np.concatenate([state, action], axis=1)
    AB = np.linalg.lstsq(both, new, rcond=None)[0].T
    return AB[:, :state.shape[1]], AB[:, state.shape[1]:]


# ---------------------------------------------------------------- plans
def imagine(model, reward, state, plans):
    """The sum of rewards that the model promises for each plan. No real move is made."""
    states = np.repeat(state[None], len(plans), axis=0)
    total = np.zeros(len(plans))
    for t in range(plans.shape[1]):
        total += reward(states, plans[:, t])
        states = model(states, plans[:, t])
    return total


def shoot(score, moves, size, limit, rng, count=1000):
    """Random shooting: the best of many random plans."""
    plans = rng.uniform(-limit, limit, (count, moves, size))
    return plans[np.argmax(score(plans))]


def cem(score, moves, size, limit, rng, rounds=3, count=100, keep=10, start=None):
    """The cross-entropy method: draw plans, keep the best, draw again around them."""
    mean = np.zeros((moves, size)) if start is None else start
    spread = np.full((moves, size), limit / 2)
    for _ in range(rounds):
        noise = rng.standard_normal((count, moves, size))
        plans = np.clip(mean + spread * noise, -limit, limit)
        best = plans[np.argsort(-score(plans))[:keep]]
        mean, spread = best.mean(0), best.std(0)
    return mean


def drive(world, model, reward, state, steps, moves, limit, rng, size=1, every=1, **options):
    """Plan with the model, make the first moves of the plan in the world, look, plan again."""
    states, actions, plan = [state], [], np.zeros((moves, size))
    while len(actions) < steps:
        score = lambda plans: imagine(model, reward, states[-1], plans)
        plan = cem(score, moves, size, limit, rng, start=plan, **options)
        for action in plan[:every]:
            actions.append(action)
            states.append(world(states[-1], action))
        plan = np.concatenate([plan[every:], np.zeros((every, size))])    # the rest is a good start for the next plan
    return np.array(states), np.array(actions)


# ---------------------------------------------------------------- the pendulum of Gymnasium, for many at once
def pendulum(state, torque):
    """A state is (angle, spin). Angle 0 is upright, pi hangs down."""
    angle, spin = state[..., :1], state[..., 1:]
    spin = spin + 0.05 * (15 * np.sin(angle) + 3 * np.clip(torque, -2, 2))
    spin = np.clip(spin, -8, 8)
    return np.concatenate([angle + 0.05 * spin, spin], axis=-1)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def pendulum_reward(state, torque):
    return -(wrap(state[..., 0]) ** 2 + 0.1 * state[..., 1] ** 2 + 0.001 * (torque ** 2).sum(-1))


HANGING = np.array([np.pi, 0.0])


# ---------------------------------------------------------------- a network that predicts the next state
def plain(state, action):
    """What the network sees: angle, spin and torque, each between -1 and 1."""
    return np.concatenate([wrap(state[..., :1]) / np.pi, state[..., 1:] / 8, action / 2], axis=-1)


def sines(state, action):
    """The same with sine and cosine in place of the angle."""
    return np.concatenate([np.sin(state[..., :1]), np.cos(state[..., :1]), state[..., 1:] / 8, action / 2], axis=-1)


class Model:
    """Predicts by how much the state changes. Used like the true physics: model(states, actions)."""

    def __init__(self, inputs, count, outputs, seed, hidden=64):
        self.inputs, self.seed = inputs, seed
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(count, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, outputs))

    def fit(self, state, action, new, steps=2000, batch=128, lr=2e-3):
        change = new - state
        self.scale = change.std(0)                                 # large and small changes count alike
        x = torch.tensor(self.inputs(state, action), dtype=torch.float32)
        y = torch.tensor(change / self.scale, dtype=torch.float32)
        optimiser = torch.optim.Adam(self.net.parameters(), lr=lr)
        pick = torch.Generator().manual_seed(self.seed)
        for _ in range(steps):
            rows = torch.randint(len(x), (batch,), generator=pick)
            loss = ((self.net(x[rows]) - y[rows]) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        return self

    @torch.no_grad()
    def __call__(self, state, action):
        x = torch.tensor(self.inputs(state, action), dtype=torch.float32)
        return state + self.net(x).numpy() * self.scale


# ---------------------------------------------------------------- act, learn, act again
def random_run(world, state, steps, limit, rng, size=1):
    states, actions = [state], rng.uniform(-limit, limit, (steps, size))
    for action in actions:
        states.append(world(states[-1], action))
    return np.array(states), actions


def transitions(runs):
    """All recorded steps as three arrays: states, actions, next states."""
    return (np.concatenate([states[:-1] for states, _ in runs]),
            np.concatenate([actions for _, actions in runs]),
            np.concatenate([states[1:] for states, _ in runs]))


def learn_to_swing(runs, seed, inputs=plain, count=3, watch=None):
    """The first run is random. Then: learn a model from all runs so far, make a run with it, and again."""
    rng = np.random.default_rng(seed)
    record = [random_run(pendulum, HANGING, 200, 2, rng)]
    for _ in range(runs):
        model = Model(inputs, count, 2, seed).fit(*transitions(record))
        record.append(drive(pendulum, model, pendulum_reward, HANGING, 200, 20, 2, rng))
        if watch:
            watch(model, record)
    return record, model


def total(run):
    states, actions = run
    return pendulum_reward(states[:-1], actions).sum()


if __name__ == "__main__":
    torch.set_num_threads(1)
    state = np.array([[0.0, 0.0], [1.0, 1.0], [2.9, 1.9]])
    push = np.array([[1.0], [1.0], [1.0]])
    A, B = fit_linear(state, push, cart(state, push))
    print("three steps are enough:", A.round(3).tolist(), B.round(3).tolist())

    print("a factor that is 0.01 too high, error after 20 steps:", [round((f + 0.01) ** 20 - f ** 20, 3) for f in (0.9, 1.0, 1.1)])

    start, rng = np.array([-9.0, 0.0]), np.random.default_rng(0)
    note = lambda state, push: cart(state, push, keep=1.0)
    score = lambda plans: imagine(cart, cart_reward, start, plans)
    print("cost with shooting", -score(shoot(score, 12, 1, 2, rng)[None])[0].round(1), "and with CEM", -score(cem(score, 12, 1, 2, rng, rounds=10)[None])[0].round(1))
    for every in (12, 1):
        states, actions = drive(cart, note, cart_reward, start, 12, 12, 2, rng, every=every, rounds=10)
        print(f"wrong model, a new plan every {every} moves: cost {-cart_reward(states[:-1], actions).sum():.1f}, last position {states[-1, 0]:.2f}")

    record, model = learn_to_swing(1, seed=0)
    print("pendulum, random run", total(record[0]).round(), "first run with a model", total(record[1]).round())
