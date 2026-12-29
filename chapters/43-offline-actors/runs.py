"""Many trainings of learn() from scratch.py side by side, on a graphics card if there is one. The networks of all trainings are kept in arrays
with one more dimension in front. validate.py checks that a training here and one in scratch.py give the same weights."""
import time

import numpy as np
import torch

import scratch as s

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.cuda.set_per_process_memory_fraction(min(1.0, 3e9 / torch.cuda.get_device_properties(0).total_memory))
LOGS = ("random", "medium", "expert", "mixed", "expert + random")


def make_log(name, seed, size=20_000):
    """The logs of chapter 41 with torques of any size. "expert + random" has a tenth of random runs."""
    if name == "expert + random":
        parts = s.make_data("expert", size * 9 // 10, 1000 + seed, torques=None), s.make_data("random", size // 10, 2000 + seed, torques=None)
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return s.make_data(name, size, 1000 + seed, torques=None)


def out(weights, *x):
    """The output of all networks. x has the shape (trainings, rows, inputs)."""
    x = torch.cat(x, dim=2)
    for i in (0, 2, 4):
        x = torch.baddbmm(weights[i + 1][:, None], x, weights[i].transpose(1, 2))
        if i < 4:
            x = x.relu()
    return x


act = lambda actor, x: torch.tanh(out(actor, x))


class Adam:
    def __init__(self, weights, rate):
        self.weights, self.rate, self.t = weights, rate, 0
        self.mean, self.square = ([torch.zeros_like(p) for p in weights] for _ in range(2))

    def step(self, loss):
        slopes = torch.autograd.grad(loss, self.weights)
        self.t += 1
        with torch.no_grad():
            for p, g, m, v in zip(self.weights, slopes, self.mean, self.square):
                m.lerp_(g, 0.1)
                v.lerp_(g * g, 0.001)
                p -= self.rate.view(-1, *[1] * (p.dim() - 1)) * (m / (1 - 0.9 ** self.t)) / ((v / (1 - 0.999 ** self.t)).sqrt() + 1e-8)


def train(jobs, steps, logs, looks=()):
    """jobs are (log, seed, way, strength, tau, rate) with the log as a key of `logs`. Returns {step: weights of [actor, one, two, value]}
    after the last step and at the steps in `looks`."""
    first, draws = [], []
    for _, seed, *_ in jobs:                              # the same first weights and the same draws as in learn()
        torch.manual_seed(seed)
        first.append([[p.detach().clone() for p in s.network(n).parameters()] for n in (3, 4, 4, 3)])
        draws.append(torch.Generator())
        draws[-1].set_state(torch.get_rng_state())
    nets = actor, one, two, value = [[torch.stack(p).to(device).requires_grad_() for p in zip(*[f[k] for f in first])] for k in range(4)]
    old_actor, old_one, old_two = ([p.detach().clone() for p in net] for net in nets[:3])
    names = sorted({job[0] for job in jobs})
    which = torch.tensor([names.index(job[0]) for job in jobs], device=device)[:, None]
    table = lambda f: torch.stack([torch.as_tensor(f(logs[name])).float() for name in names]).to(device)
    x_all, new_all = table(lambda d: s.see(d["angle"], d["speed"])), table(lambda d: s.see(d["new_angle"], d["new_speed"]))
    action_all, reward_all = table(lambda d: d["torque"])[..., None] / 2, table(lambda d: d["reward"])[..., None] / 10
    number = lambda i: torch.tensor([float(job[i]) for job in jobs], device=device)
    is_way = lambda *ways: torch.tensor([job[2] in ways for job in jobs], device=device)[:, None, None]
    strength, tau, rate = number(3)[:, None, None], number(4)[:, None, None], number(5)
    iql, by_weight, follows, stays = is_way("iql"), is_way("iql", "awac"), is_way("td3", "td3+bc"), ~is_way("td3")
    slow, fast = Adam(actor, rate), Adam(one + two + value, rate)
    lower = lambda x, a: torch.minimum(out(old_one, x, a), out(old_two, x, a))
    kept = {}
    for step in range(steps):
        if step % 100 == 0:
            pairs = [[(torch.randint(x_all.shape[1], (256,), generator=g), torch.randn(256, 1, generator=g)) for _ in range(100)] for g in draws]
            all_rows, all_noise = (torch.stack([torch.stack([p[k] for p in some]) for some in pairs]).to(device) for k in (0, 1))
        rows, noise = all_rows[:, step % 100], (0.2 * all_noise[:, step % 100]).clamp(-0.5, 0.5)
        x, a, after = x_all[which, rows], action_all[which, rows], new_all[which, rows]
        with torch.no_grad():
            b = (act(old_actor, after) + noise).clamp(-1, 1)
            target = reward_all[which, rows] + s.FAR * torch.where(iql, out(value, after), lower(after, b))
            logged = lower(x, a)
        loss = (out(one, x, a) - target) ** 2 + (out(two, x, a) - target) ** 2 + iql * s.expectile_loss(logged - out(value, x), tau)
        fast.step(loss.mean(dim=1).sum())
        own = act(actor, x)
        q = out([p.detach() for p in one], x, own)
        with torch.no_grad():
            usual = torch.where(iql, out(value, x), lower(x, own))
            weight = torch.where(by_weight, (strength * (logged - usual)).exp().clamp(max=100), stays.float())
            trust = follows * strength / q.abs().mean(dim=1, keepdim=True)
        slow.step((weight * (own - a) ** 2 - trust * q).mean(dim=1).sum())
        with torch.no_grad():
            for old, net in ((old_actor, actor), (old_one, one), (old_two, two)):
                for p, new_p in zip(old, net):
                    p.lerp_(new_p, 0.005)
        if step + 1 in looks or step + 1 == steps:
            kept[step + 1] = [[p.detach().clone() for p in net] for net in nets]
    return kept


@torch.no_grad()
def judge(jobs, weights, runs=200, seed=9):
    """For every training: score, promise of the first critic for the starts, and discounted return."""
    actor, one, *_ = weights
    rng = np.random.default_rng(seed)
    angle, speed = (np.tile(x, (len(jobs), 1)) for x in (rng.uniform(-np.pi, np.pi, runs), rng.uniform(-1, 1, runs)))
    total, discounted = (np.zeros((len(jobs), runs)) for _ in range(2))
    for t in range(s.LENGTH):
        x = torch.as_tensor(s.see(angle, speed), device=device)
        action = act(actor, x)
        if t == 0:
            promise = 10 * out(one, x, action).mean(dim=(1, 2)).cpu().numpy()
        angle, speed, reward = s.swing(angle, speed, 2 * action[..., 0].double().cpu().numpy())
        total += reward
        discounted += s.FAR ** t * reward
    return [{"score": float(s.score(total[i])), "promise": float(promise[i]), "gets": float(discounted[i].mean())} for i in range(len(jobs))]


def train_and_judge(jobs, steps, size=20_000, looks=(), group=220):
    """Trains groups of jobs whose log is given as (name, seed). Returns {step: list of results in the order of the jobs}."""
    results, began = {}, time.time()
    for first in range(0, len(jobs), group):
        some = jobs[first:first + group]
        logs = {job[0]: make_log(*job[0], size) for job in some}
        for step, weights in train(some, steps, logs, looks).items():
            results.setdefault(step, []).extend(judge(some, weights))
        print(f"      {min(first + group, len(jobs))} of {len(jobs)} trainings, {time.time() - began:.0f} s on {device}", flush=True)
    return results
