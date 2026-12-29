"""Chapter 62: acting when the camera does not show everything.   python scratch.py

The two doors: the charger is behind one, the stairs behind the other. Listening costs 0.5 and points to the right door in 70 % of the cases.
Observations are 0 (nothing yet), 1 (a hum on the left), 2 (a hum on the right). Actions are 0 listen, 1 open left, 2 open right.
"""
import numpy as np
import torch
from torch import nn

RIGHT, LISTEN, GOOD, BAD = 0.7, -0.5, 10.0, -20.0


# ---------------------------------------------------------------- the belief
def belief_step(belief, move, see):
    """belief[s] before the step, move[s][s2] for the action, see[s2] the chance of the observation in s2."""
    after = (belief @ move) * see
    return after / after.sum()


def charger_left(ahead):
    """The chance that the charger is on the left, after `ahead` more hums on the left than on the right."""
    return RIGHT ** ahead / (RIGHT ** ahead + (1 - RIGHT) ** ahead)


def solve_doors(start=0.0, most=60, sweeps=2000):
    """The best value for every lead of one side. `start` is a lead that was there before the first hum."""
    lead = np.arange(-most, most + 1)
    p = charger_left(lead + start)
    open_best = np.maximum(p * GOOD + (1 - p) * BAD, (1 - p) * GOOD + p * BAD)
    hum_left = p * RIGHT + (1 - p) * (1 - RIGHT)
    v = open_best.copy()
    for _ in range(sweeps):
        listen = np.full_like(v, -np.inf)
        listen[1:-1] = LISTEN + (hum_left[1:-1] * v[2:] + (1 - hum_left[1:-1]) * v[:-2])
        v = np.maximum(open_best, listen)
    return lead, p, v, listen > open_best


# ---------------------------------------------------------------- eight rooms in a ring, three of them with a lamp
LAMPS = [0, 1, 4]


def ring(rooms=8, slip=0.2, sharp=0.9):
    """move[a][s][s2] for a = 0 stay and 1 drive on, and see[o][s] for o = 0 dark and 1 lamp."""
    drive = (1 - slip) * np.roll(np.eye(rooms), 1, axis=1) + slip * np.eye(rooms)
    lamp = np.isin(np.arange(rooms), LAMPS)
    see_lamp = np.where(lamp, sharp, 1 - sharp)
    return np.stack([np.eye(rooms), drive]), np.stack([1 - see_lamp, see_lamp])


# ---------------------------------------------------------------- one unit that remembers, and the gates of a GRU
def counter(hums, w=1.0):
    """A unit h = w h + x. The input is +c for a hum on the left and -c for one on the right."""
    c, h = np.log(RIGHT / (1 - RIGHT)), 0.0
    for hum in hums:
        h = w * h + (c if hum == 1 else -c)
    return h


sigmoid = lambda z: 1 / (1 + np.exp(-z))


def gru_step(x, h, W, U, b):
    """W, U and b hold three blocks: reset gate, keep gate, proposal."""
    reset = sigmoid(W[0] @ x + U[0] @ h + b[0])
    keep = sigmoid(W[1] @ x + U[1] @ h + b[1])
    new = np.tanh(W[2] @ x + reset * (U[2] @ h) + b[2])
    return keep * h + (1 - keep) * new


# ---------------------------------------------------------------- the worlds, many copies at once
class Doors:
    """The battery is empty after 30 steps. With battery=False a clock stops the run there, which is no end."""
    inputs, actions, limit = 3, 3, 30

    def __init__(self, battery=True):
        self.battery = battery

    def reset(self, count, rng):
        self.rng, self.left, self.t = rng, rng.random(count) < 0.5, 0
        return np.zeros(count, int)

    def step(self, action):
        self.t += 1
        hum_left = np.where(self.rng.random(len(action)) < RIGHT, self.left, ~self.left)
        reward = np.where(action == 0, LISTEN, np.where((action == 1) == self.left, GOOD, BAD))
        return np.where(hum_left, 1, 2), reward, (action > 0) | (self.battery and self.t == self.limit)


class Note:
    """A note at the entrance says left or right. Then a corridor without marks, then the fork (observation 3)."""
    inputs, actions = 5, 2

    def __init__(self, length):
        self.length, self.limit = length, length + 2

    def reset(self, count, rng):
        self.side, self.t = rng.integers(2, size=count), 0
        return 1 + self.side

    def step(self, action):
        self.t += 1
        over = self.t == self.length + 2
        reward = np.where(action == self.side, 1.0, -1.0) if over else np.zeros(len(action))
        return np.full(len(action), 4 if over else 3 if self.t == self.length + 1 else 0), reward, np.full(len(action), over)


# ---------------------------------------------------------------- two kinds of agents
# Input (time, runs, features) and what is remembered from before. Output Q (time, runs, actions) and what to remember.
class Window(nn.Module):
    """Remembers the last k - 1 observations."""

    def __init__(self, inputs, actions, k, hidden=32):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(nn.Linear(k * inputs, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, actions))

    def forward(self, x, past=None):
        if past is None:
            past = torch.zeros(self.k - 1, *x.shape[1:])
        x = torch.cat([past, x])
        rows = [x[i:len(x) - self.k + 1 + i] for i in range(self.k)]
        return self.net(torch.cat(rows, -1)), x[len(x) - self.k + 1:]


class Recurrent(nn.Module):
    """Remembers a vector h that it changes at every step."""

    def __init__(self, inputs, actions, hidden=32, cell=nn.GRU):
        super().__init__()
        self.memory, self.out = cell(inputs, hidden), nn.Linear(hidden, actions)

    def forward(self, x, h=None):
        all_h, h = self.memory(x, h)
        return self.out(all_h), h


def keep_first(net, bias=3.0):
    """Start with keep gates near 1 (0.95), so that a new network forgets slowly."""
    hidden = net.memory.hidden_size
    with torch.no_grad():
        net.memory.bias_ih_l0[hidden:2 * hidden] += bias
    return net


# ---------------------------------------------------------------- the algorithm
def play(world, net, runs, epsilon, rng):
    """Whole runs, side by side. Returns observations (limit + 1), actions, rewards, ends and a mask of the steps that took place."""
    T = world.limit
    see, act, pay = np.zeros((T + 1, runs), int), np.zeros((T, runs), int), np.zeros((T, runs), np.float32)
    end, real = np.zeros((T, runs), np.float32), np.zeros((T, runs), np.float32)
    see[0], alive, memory = world.reset(runs, rng), np.ones(runs, bool), None
    for t in range(T):
        with torch.no_grad():
            q, memory = net(one_hot(see[t:t + 1], world.inputs), memory)
        best = q[0].argmax(-1).numpy()
        act[t] = np.where(rng.random(runs) < epsilon, rng.integers(world.actions, size=runs), best)
        see[t + 1], pay[t], over = world.step(act[t])
        end[t], real[t] = over, alive
        alive &= ~over
        if not alive.any():
            break
    return see, act, pay, end, real


def one_hot(see, inputs):
    return torch.from_numpy(np.eye(inputs, dtype=np.float32)[see])


def sequence_loss(net, target_net, world, batch, gamma, scale):
    longest = int(batch[4].any(1).sum())                   # nothing happens after the last run is over
    see, act, pay, end, real = batch[0][:longest + 1], *(z[:longest] for z in batch[1:])
    x = one_hot(see, world.inputs)
    q = net(x)[0][:-1].gather(-1, torch.from_numpy(act)[..., None])[..., 0]
    with torch.no_grad():
        later = target_net(x)[0][1:].max(-1).values
    target = torch.from_numpy(pay) * scale + gamma * (1 - torch.from_numpy(end)) * later
    real = torch.from_numpy(real)
    return (real * (target - q) ** 2).sum() / real.sum()


def train(world, net, rounds, seed, gamma=1.0, scale=1.0, lr=2e-3, runs=16, batch=64, memory=2000, period=100, explore=0.2):
    """Each round plays `runs` runs and takes one step of Adam on `batch` whole runs from the memory."""
    rng = np.random.default_rng(seed)
    target_net = copy_of(net)
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    store = []
    for n in range(rounds):
        store = (store + [play(world, net, runs, max(explore, 1 - 2 * n / rounds), rng)])[-memory // runs:]
        picks = [store[i] for i in rng.integers(len(store), size=batch // runs)]
        rows = [np.concatenate(z, axis=1) for z in zip(*picks)]
        optimiser.param_groups[0]["lr"] = lr * (1 - n / rounds)
        loss = sequence_loss(net, target_net, world, rows, gamma, scale)
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        if n % period == 0:
            target_net.load_state_dict(net.state_dict())
    return net


def copy_of(net):
    import copy
    return copy.deepcopy(net)


def exact_score(net, runs, seed):
    """The average total of the greedy policy. Opening is paid with its expected reward, given all the hums of the run."""
    see, act, pay, end, real = play(Doors(), net, runs, 0, np.random.default_rng(seed))
    lead = np.cumsum((see == 1).astype(int) - (see == 2), axis=0)[:-1]
    p = charger_left(lead.astype(float))
    p = np.where(act == 1, p, 1 - p)
    total = (real * np.where(act == 0, LISTEN, p * GOOD + (1 - p) * BAD)).sum(0)
    return total.mean(), total.std() / runs ** 0.5


if __name__ == "__main__":
    torch.set_num_threads(1)
    lead, p, v, listen = solve_doors()
    for d in range(5):
        i = d + len(lead) // 2
        print(f"lead {d}: right door with {p[i]:.3f}, worth {v[i]:.2f},", "listen" if listen[i] else "open")
    print("the unit that counts, after left, left, right:", round(sigmoid(counter([1, 1, 2])), 3))
    move, see = ring()
    belief = np.full(8, 1 / 8)
    for action, seen in ((0, 1), (1, 1), (1, 0), (1, 0)):
        belief = belief_step(belief, move[action], see[seen])
    print("the ring after lamp, drive lamp, drive dark, drive dark:", belief.round(2))
    torch.manual_seed(0)
    net = train(Doors(), Recurrent(3, 3), 400, seed=0, scale=0.1, lr=5e-3)
    print("recurrent learner after 400 rounds: %.2f +- %.2f, best possible %.2f" % (*exact_score(net, 5000, 1), v[len(lead) // 2]))
