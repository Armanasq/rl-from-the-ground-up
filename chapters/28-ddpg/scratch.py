"""The code of chapter 28, in the order of the text. Needs NumPy and PyTorch.

    python scratch.py            # runs every example

Several learners train side by side in one program. The first index of every array is the learner:
states [learners, batch, n], actions [learners, batch, d] between -1 and 1, values and rewards [learners, batch].
Chapters 29 to 31 use Nets, Memory, Actor, Critic, explore and follow.
"""
import copy
import runpy
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).parent
rail = runpy.run_path(str(here / "../27-continuous/scratch.py"))
Rail, Rails, Pendulums, judge_gain, drive, to_range = (rail[k] for k in ("Rail", "Rails", "Pendulums", "judge_gain", "drive", "to_range"))


# ---------------------------------------------------------------- the slope of a policy without noise
def action_slope(world, K, s, a):
    """The slope of the exact q(s, a) for the action. Afterwards the policy goes on with -K s."""
    A, B, Q, R, gamma, _ = world
    P, _ = judge_gain(world, K)
    return -2 * a @ R - 2 * gamma * (s @ A.T + a @ B.T) @ P @ B


def deterministic_slopes(world, K, runs, moves, rng, behaviour=None, spread=0.0):
    """One estimate per run of the slope of worth() for K. The states come from the rule `behaviour` with noise, or from K itself."""
    s, _, _ = drive(world, K if behaviour is None else behaviour, spread, runs, moves, rng)
    # which way the critic wants to move the action
    uphill = action_slope(world, K, s, -s @ K.T)
    w = world.gamma ** np.arange(moves)
    # the action is -K s, so its slope for K is -s
    return -np.einsum("t,trd,trn->rdn", w, uphill, s)


# ---------------------------------------------------------------- a critic from a fixed memory
def shape(s, a):
    """The four numbers from which the true value on the rail can be put together."""
    return np.stack([np.ones_like(s), s * s, s * a, a * a], -1)


def fit_critic(world, k, spread, runs, moves, rng):
    """The critic of the rule k that fits the moves of a noisy driver best. The driver takes -k s plus noise of this spread."""
    s, a, r = (x.reshape(moves + 1, runs) for x in drive(world, np.array([[k]]), spread, runs, moves + 1, rng))
    now, new = shape(s[:-1], a[:-1]).reshape(-1, 4), shape(s[1:], -k * s[1:]).reshape(-1, 4)
    return np.linalg.pinv(now.T @ (now - world.gamma * new), rcond=1e-9) @ now.T @ r[:-1].ravel()


# ---------------------------------------------------------------- networks side by side
class Nets(torch.nn.Module):
    """One small network per learner. Input [learners, batch, inputs], output [learners, batch, outputs]."""

    def __init__(self, learners, inputs, outputs, hidden=64, last=3e-3):
        super().__init__()
        sizes, self.w, self.b = [inputs, hidden, hidden, outputs], torch.nn.ParameterList(), torch.nn.ParameterList()
        for i, (n, m) in enumerate(zip(sizes, sizes[1:])):
            width = last if i == 2 else n ** -0.5                  # a small last layer, so that all learners start near 0
            self.w.append(torch.nn.Parameter(torch.empty(learners, n, m).uniform_(-width, width)))
            self.b.append(torch.nn.Parameter(torch.empty(learners, 1, m).uniform_(-width, width)))

    def forward(self, x):
        for w, b in zip(self.w[:-1], self.b[:-1]):
            x = torch.relu(torch.baddbmm(b, x, w))
        return torch.baddbmm(self.b[-1], x, self.w[-1])


class Actor(Nets):
    """An action between -1 and 1 for every state."""

    def __init__(self, learners, inputs, actions, **more):
        super().__init__(learners, inputs, actions, **more)

    def forward(self, state):
        return torch.tanh(super().forward(state))


class Critic(Nets):
    """A value for a state and an action."""

    def __init__(self, learners, inputs, actions, **more):
        super().__init__(learners, inputs + actions, 1, **more)

    def forward(self, state, action):
        return super().forward(torch.cat([state, action], -1))[..., 0]


class Gain(torch.nn.Module):
    """An actor for the rail with one knob k per learner. It takes -k s, for a range of -3 to 3."""

    def __init__(self, learners):
        super().__init__()
        self.k = torch.nn.Parameter(torch.zeros(learners, 1, 1))

    def forward(self, state):
        return -self.k * state / 3


class Bowl(torch.nn.Module):
    """A critic for the rail. The true value has this form."""

    def __init__(self, learners):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(learners, 4, 1))

    def forward(self, state, action):
        s, a = state[..., 0], 3 * action[..., 0]
        return torch.bmm(torch.stack([torch.ones_like(s), s * s, s * a, a * a], -1), self.w)[..., 0]


def rails(learners, seed):
    """The rail with pushes from -3 to 3."""
    world = Rails(learners, seed)
    world.low, world.high = -3.0, 3.0
    return world


class Walls(Rails):
    """The rail with ends at -3 and 3 and pushes from -2 to 2, so that networks meet no position that they have never seen."""
    low, high, wall = -2.0, 2.0, 3.0

    def step(self, action):
        _, *rest = super().step(action)
        self.state = self.state.clip(-self.wall, self.wall)
        return self.state, *rest


class Memory:
    """The past moves of every learner. A batch is drawn for each learner from its own moves."""

    def __init__(self, learners, size, inputs, actions):
        self.rows = [torch.zeros(learners, size, *shape) for shape in ((inputs,), (actions,), (), (inputs,), ())]
        self.learners, self.count = torch.arange(learners)[:, None], 0

    def add(self, *move):
        for row, x in zip(self.rows, move):
            row[:, self.count % row.shape[1]] = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        self.count += 1

    def draw(self, batch, rng):
        which = torch.from_numpy(rng.integers(min(self.count, self.rows[0].shape[1]), size=(len(self.learners), batch)))
        return [row[self.learners, which] for row in self.rows]


# ---------------------------------------------------------------- DDPG
def explore(actor, state, noise, rng):
    """The action of the actor plus noise, still between -1 and 1."""
    with torch.no_grad():
        action = actor(torch.from_numpy(state)[:, None])[:, 0].numpy()
    return np.clip(action + noise * rng.normal(size=action.shape), -1, 1).astype(np.float32)


def follow(goal, net, tau):
    """Moves the copy a small part of the way to the network."""
    with torch.no_grad():
        for old, new in zip(goal.parameters(), net.parameters()):
            old.lerp_(new, tau)


def critic_loss(critic, goal_actor, goal_critic, moves, gamma):
    state, action, reward, new, terminated = moves
    with torch.no_grad():
        later = goal_critic(new, goal_actor(new))
        target = reward + gamma * (1 - terminated) * later
    # the average over a batch, one term per learner
    return ((critic(state, action) - target) ** 2).mean(-1).sum()


def actor_loss(actor, critic, state):
    return -critic(state, actor(state)).mean(-1).sum()


def ddpg(world, actor, critic, moves, seed, gamma=0.97, lr=1e-3, batch=64, noise=0.1, tau=0.005, first=1000, scale=0.1, size=100_000, actor_lr=None, look=None):
    """One world per learner. After `first` random moves, every move is followed by one step of the critic and one of the actor."""
    rng = np.random.default_rng([seed, 1])                         # not the same numbers as the world, which has the seed itself
    memory = Memory(world.count, size, world.inputs, world.actions)
    goal_actor, goal_critic = copy.deepcopy(actor), copy.deepcopy(critic)
    for_actor, for_critic = torch.optim.Adam(actor.parameters(), lr=lr if actor_lr is None else actor_lr), torch.optim.Adam(critic.parameters(), lr=lr)
    state = world.restart(np.ones(world.count, bool))
    for t in range(moves):
        if look:
            look(t, actor, critic, memory)
        action = explore(actor, state, noise, rng) if t >= first else rng.uniform(-1, 1, (world.count, world.actions)).astype(np.float32)
        new, reward, terminated, truncated = world.step(to_range(action, world.low, world.high))
        memory.add(state, action, scale * reward, new, terminated)
        state = world.restart(terminated | truncated) if (terminated | truncated).any() else new
        if t < first:
            continue
        drawn = memory.draw(batch, rng)
        for_critic.zero_grad()
        critic_loss(critic, goal_actor, goal_critic, drawn, gamma).backward()
        for_critic.step()
        for_actor.zero_grad()
        actor_loss(actor, critic, drawn[0]).backward()
        for_actor.step()
        follow(goal_actor, actor, tau)
        follow(goal_critic, critic, tau)
    return memory


def test(make, actor, runs=20, seed=1):
    """The average return of every learner without noise, from the same starts for all of them. make(count, seed) builds the world."""
    learners = len(actor.w[0])
    world = make(learners * runs, seed)
    world.angle[:], world.speed[:] = (np.tile(x[:runs], learners) for x in (world.angle.copy(), world.speed.copy()))
    state, total = world.see(), np.zeros(learners * runs)
    for _ in range(world.length):
        with torch.no_grad():
            action = actor(torch.from_numpy(state).view(learners, runs, -1)).reshape(learners * runs, -1).numpy()
        state, reward, _, _ = world.step(to_range(action, world.low, world.high))
        total += reward
    return total.reshape(learners, runs).mean(1)


def true_values(make, actor, state, action, gamma=0.97, scale=0.1, moves=300):
    """What the critic should say about pendulums [learners, batch]: take the action, then follow the actor. The pendulum has no luck, so one run is exact."""
    learners, batch = state.shape[:2]
    world, state = make(learners * batch, 0), state.reshape(learners * batch, -1).numpy()
    world.angle, world.speed = np.arctan2(state[:, 1], state[:, 0]).astype(float), 8.0 * state[:, 2]
    total = np.zeros(learners * batch)
    for t in range(moves):
        state, reward, _, _ = world.step(to_range(action.reshape(learners * batch, -1).numpy(), world.low, world.high))
        total += gamma ** t * scale * reward
        with torch.no_grad():
            action = actor(torch.from_numpy(state).view(learners, batch, -1))
    return total.reshape(learners, batch)


def learn_pendulum(learners, moves, seed, look=None, weights=None, **more):
    """DDPG on one pendulum per learner. Returns actor, critic and memory. `weights` is the state_dict of an actor to start from."""
    torch.manual_seed(seed)
    actor, critic = Actor(learners, 3, 1), Critic(learners, 3, 1)
    if weights:
        actor.load_state_dict(weights)
    memory = ddpg(Pendulums(learners, seed), actor, critic, moves, seed, look=look, **more)
    return actor, critic, memory


if __name__ == "__main__":
    torch.set_num_threads(1)
    np.set_printoptions(precision=3, suppress=True)
    rng, world, k = np.random.default_rng(28), Rail(), np.array([[0.3]])
    print("best push at 2 for a critic with P = 5: slope at -1 is", action_slope(world, np.array([[0.5]]), np.array([[2.0]]), np.array([[-1.0]]))[0, 0].round(6))
    g = deterministic_slopes(world, k, 5000, 50, rng)
    exact = (rail["worth"](world, k + 1e-5) - rail["worth"](world, k - 1e-5)) / 2e-5
    print(f"rule 0.3: exact slope {exact:.2f}, average of the estimates {g.mean():.2f}, runs until the noise is as large {g.var() / exact ** 2:.2f}")

    print("a critic learned from 1000 moves of the rule 0.3. At position 1 it should say -11.05, and its slope should be -3.79")
    for spread in (0.0, 0.03, 0.3):
        w = np.array([fit_critic(world, 0.3, spread, 20, 50, rng) for _ in range(50)])
        value, slope = w @ shape(1.0, -0.3), w[:, 2] - 0.6 * w[:, 3]
        print(f"  noise {spread}: value {value.mean():.2f} +- {value.std():.2f}, slope {slope.mean():.2f} +- {slope.std():.2f}")

    torch.manual_seed(0)
    actor, critic = Gain(4), Bowl(4)
    ddpg(rails(4, 0), actor, critic, 2000, 0, gamma=0.8, lr=3e-3)
    print("DDPG on the rail, four learners, k =", actor.k.detach().numpy().ravel())
    actor, _, _ = learn_pendulum(2, 500, 0, first=100)
    print("two learners on the pendulum after 500 moves (6000 are needed):", test(Pendulums, actor).round())
