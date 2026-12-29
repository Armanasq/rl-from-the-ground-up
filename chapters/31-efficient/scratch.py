"""The code of chapter 31, in the order of the text. Needs NumPy, PyTorch and Gymnasium.

    python scratch.py            # runs every example

The flat is the one of chapter 20, and the pendulums and soft actor-critic come from chapters 27 to 30. Many learners train side by side,
and the learner is the first index of states, actions and actors. An ensemble of critics has the critic in front of that.
"""
import copy
import runpy
import time
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).parent
thirty = runpy.run_path(str(here / "../30-sac/scratch.py"))
flat, Actor, Memory, Pendulums, follow, to_range = (thirty[name] for name in ("flat", "Actor", "Memory", "Pendulums", "follow", "to_range"))
soft_target, temperature_loss, step, mean_action = (thirty[name] for name in ("soft_target", "temperature_loss", "step", "mean_action"))
Nets, test = thirty["Nets"], thirty["nine"]["test"]


# ---------------------------------------------------------------- what a memory contains, in a table
def record(P, times, rng):
    """Tries every button in every room `times` times. Returns how often each place followed, as shares."""
    return rng.multinomial(times, P) / times


def best_values(P, R, moves=200):
    """The largest reward of a run of at most `moves` moves, for every room, and the q values."""
    r, V = (P * R).sum(axis=-1), np.zeros((*P.shape[:-3], P.shape[-1]))
    for _ in range(moves):
        q = r + (P @ V[..., None, :, None])[..., 0]
        V[..., :P.shape[-3]] = q.max(axis=-1)
    return V[..., :P.shape[-3]], q


def reward_of(P, R, buttons, moves=100):
    """What a robot that presses buttons[..., room] gets in a run of at most `moves` moves, for every room."""
    rooms = np.arange(len(P))
    go, r, V = P[rooms, buttons], (P * R).sum(axis=-1)[rooms, buttons], np.zeros((*buttons.shape[:-1], P.shape[-1]))
    for _ in range(moves):
        V[..., :len(P)] = r + (go @ V[..., None])[..., 0]
    return V[..., :len(P)]


def walk(P, R, updates, moves, learners, rng, explore=0.3, size=0.1, every=100):
    """Q-learning in the flat with a memory. After every move, `updates` past moves are drawn and used. Returns q every `every` moves."""
    each, rooms = np.arange(learners), len(P)
    q, room = np.zeros((learners, P.shape[2], P.shape[1])), np.zeros(learners, int)
    memory, path = np.zeros((4, learners, moves), int), []
    for t in range(moves):
        a = np.where(rng.random(learners) < explore, rng.integers(P.shape[1], size=learners), (q[each, room] + 1e-9 * rng.random((learners, P.shape[1]))).argmax(axis=1))
        new = (rng.random((learners, 1)) > P[room, a].cumsum(axis=1)[:, :-1]).sum(axis=1)
        memory[:3, :, t] = room, a, new
        room = np.where(new < rooms, new, 0)                       # a run that has ended starts again in A
        for _ in range(updates):
            s, b, s2 = memory[:3, each, rng.integers(t + 1, size=learners)]
            q[each, s, b] += size * (R[s, b, s2] + q[each, s2].max(axis=1) - q[each, s, b])
        if (t + 1) % every == 0:
            path.append(q[:, :rooms].copy())
    return np.array(path)


# ---------------------------------------------------------------- how many critics to ask
def error_of_target(critics, asked, actions, count, rng):
    """The truth is 0 for every action, and every critic is wrong by chance. The best action by the lowest of the asked critics, and what they promise for it."""
    errors = rng.normal(size=(count, critics, actions))
    return errors[:, :asked].min(axis=1).max(axis=-1)              # the errors are drawn alike, so the first ones are a random choice


# ---------------------------------------------------------------- critics with extras
class Critics(Nets):
    """Several critics for every learner. norm can be "layer" or "batch", drop is the share of numbers that dropout deletes."""

    def __init__(self, learners, inputs, actions, ensemble=2, norm=None, drop=0.0, **more):
        super().__init__(ensemble * learners, inputs + actions, 1, **more)
        self.shape, self.norm, self.drop = (ensemble, learners), norm, drop
        if norm:
            ones = [torch.ones(ensemble * learners, 1, w.shape[-1]) for w in self.w[:-1]]
            self.stretch, self.shift = (torch.nn.ParameterList([torch.nn.Parameter(z * x) for x in ones]) for z in (1.0, 0.0))
            self.usual = [(0 * x, 1 * x) for x in ones]            # running averages of mean and variance, for "batch"

    def normal(self, i, x, running):
        """Mean 0 and variance 1, over the numbers of one input ("layer") or for each number over the batch ("batch"). Then a learned scale."""
        if running:
            mean, var = self.usual[i]
        else:
            axis = -1 if self.norm == "layer" else 1
            mean, var = x.mean(axis, keepdim=True), x.var(axis, keepdim=True, unbiased=False)
            if self.norm == "batch":
                self.usual[i] = [old.lerp(new.detach(), 0.01) for old, new in zip(self.usual[i], (mean, var))]
        return self.stretch[i] * (x - mean) / (var + 1e-5) ** 0.5 + self.shift[i]

    def forward(self, state, action, running=False):
        """The values [critics, learners, batch]."""
        x = torch.cat([state, action], -1).repeat(self.shape[0], 1, 1)
        for i in range(2):
            x = torch.baddbmm(self.b[i], x, self.w[i])
            if self.drop:
                x = torch.nn.functional.dropout(x, self.drop)
            if self.norm:
                x = self.normal(i, x, running and self.norm == "batch")
            x = torch.relu(x)
        return torch.baddbmm(self.b[2], x, self.w[2]).view(*self.shape, -1)


def learn(world, actor, critics, moves, seed, updates=1, asked=2, copies=True, average=False, alpha=1.0, goal=-1.0, gamma=0.97, lr=1e-3, batch=64, tau=0.005, first=500, scale=0.1, size=100_000, look=None):
    """Soft actor-critic with extras. After every move come `updates` steps of the critics, and one step of the actor and of the temperature.

    asked: how many critics, drawn at random, the target takes the smallest value of. copies=False: no slow copies.
    average=True: the actor climbs on the average of all critics and not on the smallest value."""
    torch.manual_seed(seed)
    rng, ensemble = np.random.default_rng(seed), critics.shape[0]
    memory, slow = Memory(world.count, size, world.inputs, world.actions), copy.deepcopy(critics)
    log_alpha = torch.full((world.count, 1), float(np.log(alpha)), requires_grad=True)       # alpha is where the temperature starts
    for_actor, for_critics, for_alpha = (torch.optim.Adam(x, lr=lr, fused=True) for x in (actor.parameters(), critics.parameters(), [log_alpha]))
    state = world.restart(np.ones(world.count, bool))
    for t in range(moves):
        if look:
            look(t, actor, critics, log_alpha.detach().exp(), memory)
        with torch.no_grad():
            action = actor.draw(torch.from_numpy(state)[:, None])[0][:, 0].numpy()
        if t < first:
            action = rng.uniform(-1, 1, action.shape).astype(np.float32)
        new, reward, terminated, truncated = world.step(to_range(action, world.low, world.high))
        memory.add(state, action, scale * reward, new, terminated)
        state = world.restart(terminated | truncated) if (terminated | truncated).any() else new
        if t < first:
            continue
        alpha = log_alpha.detach().exp()
        for _ in range(updates):
            s, a, r, s2, ended = memory.draw(batch, rng)
            who = rng.permutation(ensemble)[:asked] if asked < ensemble else slice(None)
            with torch.no_grad():
                next_action, log_next = actor.draw(s2)
            if copies:
                said = critics(s, a)
                with torch.no_grad():
                    after = slow(s2, next_action)
            else:                                                  # both halves in one pass, so that they are normalised together
                said, after = critics(torch.cat([s, s2], 1), torch.cat([a, next_action], 1)).chunk(2, -1)
            target = soft_target(r, ended, after.detach()[who], log_next, alpha, gamma)
            step(for_critics, ((said - target) ** 2).mean(-1).sum())
            if copies:
                follow(slow, critics, tau)
        action, log_p = actor.draw(s)
        values = critics(s, action, running=True)
        step(for_actor, (alpha * log_p - (values.mean(0) if average else values.min(0).values)).mean(-1).sum())
        step(for_alpha, temperature_loss(log_alpha, log_p.detach(), goal))
    return log_alpha.detach().exp()[:, 0]


KINDS = {"plain": {}, "ten critics": {"ensemble": 10, "average": True}, "dropout": {"norm": "layer", "drop": 0.01, "average": True},
         "layer norm": {"norm": "layer"}, "batch norm, no copies": {"norm": "batch", "copies": False}, "no copies": {"copies": False}}


def learn_pendulum(kind, learners, moves, seed, updates=1, look=None, **more):
    """One of KINDS on one pendulum per learner. Returns actor, critics and temperatures."""
    extras = {**KINDS[kind], **more}
    torch.manual_seed(seed)
    actor, critics = Actor(learners, 3, 1), Critics(learners, 3, 1, **{k: extras.pop(k) for k in ("ensemble", "norm", "drop") if k in extras})
    return actor, critics, learn(Pendulums(learners, seed), actor, critics, moves, seed, updates, look=look, **extras)


# ---------------------------------------------------------------- how wrong the critics are
def put_pendulums(state):
    """Pendulums that stand in the given states [count, 3] and are never stopped."""
    world = Pendulums(len(state), 0, length=10 ** 9)
    world.angle, world.speed = np.arctan2(state[:, 1], state[:, 0]).astype(float), 8.0 * state[:, 2]
    return world


def soft_truth(put, actor, alpha, state, action, repeats=10, moves=200, gamma=0.97, scale=0.1):
    """What the critics should say about [learners, batch] moves: take the action, then follow the noisy actor, and add up rewards and entropies.

    put(states) builds the worlds. The average over `repeats` runs."""
    learners, batch = state.shape[:2]
    rows = learners * batch * repeats
    many = lambda x: x[:, :, None].expand(-1, -1, repeats, -1).reshape(rows, -1).numpy()
    world, action, total, extra = put(many(state)), many(action), np.zeros(rows), 0
    for t in range(moves):
        now, reward, _, _ = world.step(to_range(action, world.low, world.high) if np.isfinite(world.high) else action)
        total += gamma ** t * (scale * reward + extra)
        with torch.no_grad():
            action, log_p = actor.draw(torch.from_numpy(now).view(learners, batch * repeats, -1))
        extra = -(alpha[:, None] * log_p).reshape(rows).numpy()
        action = action.reshape(rows, -1).numpy()
    return total.reshape(learners, batch, repeats).mean(-1)


# ---------------------------------------------------------------- the same exam for everybody
def exam(act, learners=1, runs=50):
    """The average reward of every learner on the same 50 pendulums. act takes states [learners, runs, 3] and returns torques."""
    starts, world = np.random.default_rng(31), Pendulums(learners * runs, 0)
    world.angle, world.speed = np.tile(starts.uniform(-np.pi, np.pi, runs), learners), np.tile(starts.uniform(-1, 1, runs), learners)
    state, total = world.see(), np.zeros(learners * runs)
    for _ in range(world.length):
        with torch.no_grad():
            action = act(torch.from_numpy(state).view(learners, runs, 3))
        state, reward, _, _ = world.step(action.reshape(learners * runs, 1).numpy())
        total += reward
    return total.reshape(learners, runs).mean(-1)


SETTINGS = {"PPO": [{"lr": lr, "robots": robots} for lr in (1e-3, 3e-3, 1e-2) for robots in (1, 4)],
            "TD3": [{"lr": lr, "noise": noise} for lr in (3e-4, 1e-3, 3e-3) for noise in (0.1, 0.3)],
            "SAC": [{"lr": lr, "goal": goal} for lr in (3e-4, 1e-3, 3e-3) for goal in (-1.0, -2.0)]}


def compete(method, setting, learners, moves, seed, every=500):
    """Trains one method on the pendulum. Returns the exam of every learner every `every` moves, and the seconds of processor time without the exams."""
    torch.manual_seed(seed)
    rows, away, start = [], 0.0, time.process_time()

    def examine(act):
        nonlocal away
        before = time.process_time()
        rows.append(exam(act, learners))
        away += time.process_time() - before
    if method == "PPO":                                            # this program trains one learner on several robots
        assert learners == 1
        setting, seven = dict(setting), thirty["seven"]
        robots = setting.pop("robots")
        policy, critic = seven["Gaussian"](seven["make_net"](3, 1), 1), seven["make_net"](3, 1)
        marks = iter(range(0, moves + 1, every))
        due = [next(marks)]

        def look(k, policy):
            while due[0] is not None and k * 200 * robots >= due[0]:
                examine(lambda state: policy.mean(state).clamp(-2, 2))
                due[0] = next(marks, None)
        rounds = moves // (200 * robots)
        seven["ppo"](Pendulums(robots, seed), policy, critic, rounds, seed, look=look, **setting)
        look(rounds, policy)
    elif method == "TD3":
        actor, critics = thirty["nine"]["Actor"](learners, 3, 1), thirty["Critic"](2 * learners, 3, 1)
        look = lambda t, actor, *_: examine(lambda state: 2 * actor(state)) if t % every == 0 else None
        thirty["nine"]["td3"](Pendulums(learners, seed), actor, critics, moves + 1, seed, look=look, **setting)
    else:
        look = lambda t, actor, *_: examine(lambda state: 2 * torch.tanh(actor(state)[0])) if t % every == 0 else None
        learn_pendulum("plain", learners, moves + 1, seed, look=look, first=1000, **setting)
    return np.array(rows), time.process_time() - start - away


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    rng = np.random.default_rng(0)

    P, R = flat()
    V, q = best_values(P, R)
    print("flat, best reward from A:", V[0].round(3))
    for times in (2, 8, 32):
        promised, found = best_values(record(np.broadcast_to(P, (500, *P.shape)), times, rng), R)
        print(f"every button tried {times} times: promise {promised[:, 0].mean():.2f}, truth {reward_of(P, R, found.argmax(-1))[:, 0].mean():.2f}")
    for updates in (1, 4, 16):
        table = walk(P, R, updates, 1000, 100, rng)[-1]
        print(f"1000 moves with {updates} updates each: reward {reward_of(P, R, table.argmax(-1))[:, 0].mean():.2f}")

    for critics, asked in ((2, 1), (2, 2), (10, 2), (10, 10)):
        print(f"{critics} critics, {asked} asked, 5 actions: the promise is too high by {error_of_target(critics, asked, 5, 50_000, rng).mean():.2f}")

    print("1, 3, 5 after normalisation:", Critics(1, 2, 1, hidden=3, norm="layer").normal(0, torch.tensor([[[1.0, 3.0, 5.0]]]), False).detach().numpy().ravel())
    for kind in KINDS:
        actor, critics, alpha = learn_pendulum(kind, 1, 260, 0, updates=2, first=200, alpha=0.1)
        value = critics(torch.zeros(1, 1, 3), torch.zeros(1, 1, 1), running=True)
        print(f"{kind}: {len(value)} critics, 60 moves with 2 updates each, value of one move {value.mean():.2f}")
