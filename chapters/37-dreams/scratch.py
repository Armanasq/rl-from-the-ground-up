"""Chapter 37: a robot that learns a model from pictures and practises inside it.   python scratch.py

Several robots learn side by side, each from its own runs. Arrays have the shape (robots, runs, numbers), and a
recording has the steps in front. A state of the model is a pair: the memory h and the note z.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SIZE, BALLS = 5, 3                                                 # the picture has 5 x 5 pixels, a run has 3 balls
HIDDEN = range(2, 4)                                               # the rows behind the board
MOVES = SIZE * BALLS                                               # in one run


# ---------------------------------------------------------------- a small world that is seen through a camera
class Shaft:
    """Balls fall down a shaft, one after the other. In rows 2 and 3 a board hides them. The robot has a tray at the bottom."""

    def __init__(self, shape, rng):
        self.rng, self.shape = rng, shape
        self.tray = rng.integers(SIZE, size=shape)
        self.new_ball()

    def new_ball(self):
        self.row = 0
        self.ball, self.drift = self.rng.integers(SIZE, size=self.shape), self.rng.integers(-1, 2, size=self.shape)

    def step(self, action):
        """Actions 0, 1, 2 move the tray to the left, not at all, to the right. A caught ball pays 1."""
        self.tray = np.clip(self.tray + action - 1, 0, SIZE - 1)
        if self.row == SIZE - 1:
            self.new_ball()
        else:
            self.row += 1
            wall = (self.ball + self.drift < 0) | (self.ball + self.drift >= SIZE)
            self.drift = np.where(wall, -self.drift, self.drift)
            self.ball = self.ball + self.drift
        return ((self.row == SIZE - 1) & (self.ball == self.tray)).astype(np.float32)

    def picture(self):
        """What the camera sees: 5 x 5 pixels, 1 where the ball or the tray is."""
        columns = np.eye(SIZE, dtype=np.float32)
        image = np.zeros((*self.shape, SIZE, SIZE), np.float32)
        if self.row not in HIDDEN:
            image[..., self.row, :] = columns[self.ball]
        image[..., SIZE - 1, :] = np.maximum(image[..., SIZE - 1, :], columns[self.tray])
        return image.reshape(*self.shape, -1)


# ---------------------------------------------------------------- the evidence and its bound, for a table
def bound(prior, chance, q):
    """prior[z], chance[z] = p(picture | z), and any q[z]."""
    used = q > 0
    prior, chance, q = prior[used], chance[used], q[used]
    painted, price = (q * np.log(chance)).sum(), (q * np.log(q / prior)).sum()
    return painted - price


# ---------------------------------------------------------------- networks for several robots at once
class Linear(nn.Module):
    """A layer for each robot. Inputs have the shape (robots, rows, numbers)."""

    def __init__(self, robots, inputs, outputs):
        super().__init__()
        limit = 1 / inputs ** 0.5                                  # the usual random start of PyTorch
        self.W = nn.Parameter((2 * torch.rand(robots, inputs, outputs) - 1) * limit)
        self.b = nn.Parameter((2 * torch.rand(robots, 1, outputs) - 1) * limit)

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.W)


def layers(robots, inputs, outputs, width=64):
    return nn.Sequential(Linear(robots, inputs, width), nn.SiLU(), Linear(robots, width, outputs))


# ---------------------------------------------------------------- the world model
def draw(logs):
    """One class for each group, as ones and zeros, with the slope of p."""
    p = logs.exp()
    pick = torch.multinomial(p.flatten(0, -2), 1).view(p.shape[:-1])
    return (F.one_hot(pick, p.shape[-1]) + p - p.detach()).flatten(-2)


def kl(q, p):
    """How much q differs from p. Both are logarithms of probabilities, (..., groups, classes)."""
    return (q.exp() * (q - p)).sum((-2, -1))


class WorldModel(nn.Module):
    def __init__(self, robots, pixels=SIZE * SIZE, actions=3, memory=64, groups=4, classes=8):
        super().__init__()
        self.robots, self.actions, self.memory, self.shape = robots, actions, memory, (groups, classes)
        self.note = groups * classes
        self.size = memory + self.note
        self.gates = Linear(robots, self.size + actions, 2 * memory)
        self.proposal = Linear(robots, self.size + actions, memory)
        self.look = layers(robots, memory + pixels, self.note)      # the note, from h and the picture
        self.guess = layers(robots, memory, self.note)              # the note, from h alone
        self.paint = layers(robots, self.size, pixels)              # the picture, from h and z
        self.pay = layers(robots, self.size, 1)                     # the reward, from h and z

    def begin(self, rows):
        return torch.zeros(self.robots, rows, self.memory), torch.zeros(self.robots, rows, self.note)

    def remember(self, state, action):
        """The new memory from the old state and the action, with the gates of chapter 62."""
        h, z = state
        z = torch.cat([z, F.one_hot(action, self.actions)], -1)
        reset, keep = torch.sigmoid(self.gates(torch.cat([h, z], -1))).chunk(2, -1)
        return keep * h + (1 - keep) * torch.tanh(self.proposal(torch.cat([reset * h, z], -1)))

    def chances(self, numbers):
        """Logarithms of probabilities, mixed with 1 % of an even choice so that none is 0."""
        p = torch.softmax(numbers.unflatten(-1, self.shape), -1)
        return (0.99 * p + 0.01 / self.shape[1]).log()

    def observe(self, state, action, picture):
        """One step with open eyes. Returns the new state and the chances of its note."""
        h = self.remember(state, action)
        posterior = self.chances(self.look(torch.cat([h, picture], -1)))
        return (h, draw(posterior)), posterior

    def dream(self, state, action):
        """One step with closed eyes."""
        h = self.remember(state, action)
        return h, draw(self.chances(self.guess(h)))


def watch(model, pictures, actions):
    """Go through recorded runs. actions[t] is the move that led to pictures[t]. Returns the states and the chances of each note."""
    state, out = model.begin(pictures.shape[2]), []
    for picture, action in zip(pictures, actions):
        state, posterior = model.observe(state, action, picture)
        out.append((torch.cat(state, -1), posterior))
    return [torch.stack(x) for x in zip(*out)]


def each(net, x):
    """Apply a network to (steps, robots, rows, numbers)."""
    return net(x.transpose(0, 1).flatten(1, 2)).unflatten(1, (len(x), -1)).transpose(0, 1)


def model_loss(model, pictures, actions, rewards, balance=0.8):
    """Minus the bound, for each step and run: surprise by the picture, surprise by the reward, and price of the note."""
    states, posterior = watch(model, pictures, actions)
    prior = model.chances(each(model.guess, states[..., :model.memory]))
    picture = F.binary_cross_entropy_with_logits(each(model.paint, states), pictures, reduction="none").sum(-1)
    reward = F.binary_cross_entropy_with_logits(each(model.pay, states)[..., 0], rewards, reduction="none")
    price = (balance * kl(posterior.detach(), prior)
             + (1 - balance) * kl(posterior, prior.detach()))
    return states, picture, reward, price


# ---------------------------------------------------------------- an actor and a critic that live in the model
def mixed_returns(rewards, values, gamma, lam):
    """The lambda-returns of chapter 12, computed backwards. values has one entry more than rewards."""
    out, last = [], values[-1]
    for reward, value in zip(rewards.flip(0), values[1:].flip(0)):
        last = reward + gamma * ((1 - lam) * value + lam * last)
        out.append(last)
    return torch.stack(out[::-1])


def choose(actor, state):
    p = torch.softmax(actor(state), -1)
    return torch.multinomial(p.flatten(0, 1), 1).view(p.shape[:-1])


def imagine(model, actor, state, length):
    """Dreams of the given length. Returns states (length + 1), actions and expected rewards."""
    states, actions, rewards = [torch.cat(state, -1)], [], []
    with torch.no_grad():
        for _ in range(length):
            actions.append(choose(actor, states[-1]))
            state = model.dream(state, actions[-1])
            states.append(torch.cat(state, -1))
            rewards.append(torch.sigmoid(model.pay(states[-1]))[..., 0])
    return torch.stack(states), torch.stack(actions), torch.stack(rewards)


def practice_loss(actor, critic, states, actions, rewards, gamma=0.95, lam=0.95, bonus=0.05):
    """Actor and critic of chapter 22, with lambda-returns in place of one step."""
    values = each(critic, states)[..., 0]
    returns = mixed_returns(rewards, values.detach(), gamma, lam)
    logs = torch.log_softmax(each(actor, states[:-1]), -1)
    chosen = logs.gather(-1, actions[..., None])[..., 0]
    entropy = -(logs.exp() * logs).sum(-1)
    advantage = returns - values[:-1].detach()
    critics = ((values[:-1] - returns) ** 2).mean() / 2
    return critics - (advantage * chosen).mean() - bonus * entropy.mean()


def replay_loss(q, old, states, actions, rewards, gamma=0.95, warmth=0.05):
    """For comparison: Expected Sarsa of chapter 10 on recorded steps, with the old copy of the network from chapter 15."""
    with torch.no_grad():
        p = torch.softmax(each(q, states[1:]) / warmth, -1)
        target = rewards + gamma * (p * each(old, states[1:])).sum(-1)
    value = each(q, states[:-1]).gather(-1, actions[..., None])[..., 0]
    return ((value - target) ** 2).mean() / 2


# ---------------------------------------------------------------- the whole loop
def play(model, actor, runs, rng):
    """Whole runs of every robot in the real world. Without an actor the moves are random."""
    shape = model.robots, runs
    world, state = Shaft(shape, rng), model.begin(runs)
    action, reward, seen = torch.ones(shape, dtype=torch.long), np.zeros(shape, np.float32), []
    with torch.no_grad():
        for _ in range(MOVES):
            picture = torch.from_numpy(world.picture())
            state, _ = model.observe(state, action, picture)
            seen.append((picture, action, torch.from_numpy(reward), torch.cat(state, -1)))
            action = torch.from_numpy(rng.integers(3, size=shape)) if actor is None else choose(actor, seen[-1][3])
            reward = world.step(action.numpy())
    return [torch.stack(x) for x in zip(*seen)]                     # pictures, the actions that led to them, rewards, states


def sample(record, batch, rng):
    """For each robot some of its own runs."""
    robots, runs = record[0].shape[1:3]
    rows = rng.integers(runs, size=(robots, batch))
    return [x[:, np.arange(robots)[:, None], rows] for x in record]


def take_step(optimiser, loss, limit=10.0):
    """The loss is an average over the robots. The factor gives each robot its own full slope."""
    weights = optimiser.param_groups[0]["params"]
    optimiser.zero_grad()
    (loss * len(weights[0])).backward()
    length = sum((w.grad.flatten(1) ** 2).sum(1) for w in weights) ** 0.5
    for w in weights:
        w.grad *= (limit / length).clamp(max=1)[:, None, None]
    optimiser.step()


def dreamer(robots, rounds, seed, runs=10, first=50, updates=40, batch=16, starts=64, length=12, lr=2e-2, practice="dreams", watcher=None):
    """Act, learn the model from everything seen, practise in dreams, and again.

    The other kinds of practice are for comparison: "new runs", each used once, "free runs", real ones that nobody counts, and
    "replay", where a table of action values in the form of a network learns from the recorded steps."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = WorldModel(robots)
    actor, critic = layers(robots, model.size, 3), layers(robots, model.size, 3 if practice == "replay" else 1)
    act = (lambda x: actor(x) / 0.05) if practice == "replay" else actor
    model_step = torch.optim.Adam(model.parameters(), lr=lr)
    practice_step = torch.optim.Adam([*actor.parameters(), *([] if practice == "replay" else critic.parameters())], lr=lr)
    record = play(model, None, first, rng)[:3]
    for n in range(rounds):
        for _ in range(updates):
            pictures, actions, rewards = sample(record, batch, rng)
            states, *parts = model_loss(model, pictures, actions, rewards)
            take_step(model_step, sum(parts).sum(0).mean() / 10)
            if practice == "dreams":
                start = states.detach().transpose(0, 1).flatten(1, 2)[:, torch.randperm(MOVES * batch)[:starts]]
                steps = imagine(model, actor, start.split([model.memory, model.note], -1), length)
            elif practice == "free runs":
                steps = real_steps(play(model, actor, starts, rng))
            if practice == "replay":
                take_step(practice_step, replay_loss(actor, critic, states.detach(), actions[1:], rewards[1:]))
            elif practice != "new runs":
                take_step(practice_step, practice_loss(actor, critic, *steps))
        if practice == "replay":
            critic.load_state_dict(actor.state_dict())
        new = play(model, act, runs, rng)
        if practice == "new runs":
            take_step(practice_step, practice_loss(actor, critic, *real_steps(new)))
        record = [torch.cat(x, 2) for x in zip(record, new)]
        if watcher:
            watcher(n, model, act, critic, record)
    return model, act, critic, record


def real_steps(played):
    """States, actions and rewards of real runs, in the form that imagine() gives."""
    _, actions, rewards, states = played
    return states, actions[1:], rewards[1:]


class NoModel(WorldModel):
    """The same memory, but the note is not drawn and nothing is painted or guessed."""

    def observe(self, state, action, picture):
        h = self.remember(state, action)
        note = torch.tanh(self.look(torch.cat([h, picture], -1)))
        return (h, note), note


def without_a_model(robots, updates, seed, runs=16, lr=3e-3, watcher=None):
    """The same actor-critic, and a memory that learns from the rewards alone. Every update needs new real runs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = NoModel(robots)
    actor, critic = layers(robots, model.size, 3), layers(robots, model.size, 1)
    parts = model.gates, model.proposal, model.look, actor, critic
    optimiser = torch.optim.Adam([w for part in parts for w in part.parameters()], lr=lr)
    for n in range(updates):
        pictures, actions, rewards, _ = play(model, actor, runs, rng)
        states, _ = watch(model, pictures, actions)
        take_step(optimiser, practice_loss(actor, critic, states, actions[1:], rewards[1:]))
        if watcher:
            watcher(n, model, actor)
    return model, actor


if __name__ == "__main__":
    prior, light = np.array([0.2, 0.8]), np.array([0.9, 0.3])
    print(f"A light under the door. Evidence {np.log(prior @ light):.4f}")
    for q in (0.5, 3 / 7):
        print(f"  q = {q:.2f} for somebody at home: bound {bound(prior, light, np.array([q, 1 - q])):.4f}")

    print("Two robots learn from pictures. A run has 3 balls, and random moves catch 0.6")

    def report(n, model, actor, critic, record):
        pictures, actions, rewards, _ = play(model, actor, 200, np.random.default_rng(1))
        with torch.no_grad():
            loss = sum(sum(model_loss(model, pictures, actions, rewards)[1:])).mean()
        print(f"  {record[0].shape[2]} runs, surprise of the model {loss:.1f} nats per run, caught {rewards.sum(0).mean():.2f}")

    torch.set_num_threads(1)
    dreamer(2, 3, 0, watcher=report)
