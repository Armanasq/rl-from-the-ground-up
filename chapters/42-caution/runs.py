"""Many trainings of learn() from scratch.py side by side, on a graphics card if there is one. The networks of all trainings are kept in arrays
with one more dimension in front. validate.py checks that a training here and one in scratch.py give the same weights."""
import time

import numpy as np
import torch
from torch.nn.functional import cross_entropy, smooth_l1_loss

import scratch as s

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.cuda.set_per_process_memory_fraction(min(1.0, 3e9 / torch.cuda.get_device_properties(0).total_memory))
LOGS = ("random", "medium", "expert", "mixed", "expert + random")


def make_log(name, seed, size=20_000):
    """The logs of chapter 41 with the same seeds. "expert + random" has a tenth of random runs."""
    if name == "expert + random":
        parts = s.make_data("expert", size * 9 // 10, 1000 + seed), s.make_data("random", size // 10, 2000 + seed)
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return s.make_data(name, size, 1000 + seed)


def forward(weights, x):
    """x has the shape (trainings, rows, 3)."""
    for i in (0, 2, 4):
        x = torch.baddbmm(weights[i + 1][:, None], x, weights[i].transpose(1, 2))
        if i < 4:
            x = x.relu()
    return x


def train(jobs, steps, logs, looks=()):
    """jobs are (log, seed, keep, alpha, rate) with the log as a key of `logs`. Returns the weights of the values and of the copies,
    after the last step and at the steps in `looks`."""
    nets, copies, draws = [], [], []
    for _, seed, *_ in jobs:                              # the same first weights and the same draws as in learn()
        torch.manual_seed(seed)
        nets.append([p.detach().clone() for p in s.network().parameters()])
        copies.append([p.detach().clone() for p in s.network().parameters()])
        draws.append(torch.Generator())
        draws[-1].set_state(torch.get_rng_state())
    stack = lambda many: [torch.stack(p).to(device).requires_grad_() for p in zip(*many)]
    q_net, copy = stack(nets), stack(copies)
    old = [p.detach().clone() for p in q_net]
    names = sorted({job[0] for job in jobs})
    which = torch.tensor([names.index(job[0]) for job in jobs], device=device)[:, None]
    table = lambda f: torch.stack([torch.as_tensor(f(logs[name])) for name in names]).to(device)
    x_all, new_all = table(lambda d: s.see(d["angle"], d["speed"])), table(lambda d: s.see(d["new_angle"], d["new_speed"]))
    action_all, reward_all = table(lambda d: d["action"]), table(lambda d: d["reward"]).float() / 10
    keep, alpha, rate = (torch.tensor([float(job[i]) for job in jobs], device=device) for i in (2, 3, 4))
    keep, everything = keep[:, None, None], q_net + copy
    mean, square = ([torch.zeros_like(p) for p in everything] for _ in range(2))
    kept = {}
    for step in range(1, steps + 1):
        if (step - 1) % 100 == 0:
            ahead = torch.stack([torch.randint(x_all.shape[1], (100, 256), generator=g) for g in draws]).to(device)
        rows = ahead[:, (step - 1) % 100]
        x, new, action = x_all[which, rows], new_all[which, rows], action_all[which, rows][..., None]
        q = forward(q_net, x)
        with torch.no_grad():
            after = forward(old, new).masked_fill(~s.tried(lambda z: forward(copy, z), new, keep), -torch.inf)
            target = reward_all[which, rows] + s.FAR * after.amax(dim=2)
        loss = smooth_l1_loss(q.gather(2, action)[..., 0], target, reduction="none").mean(dim=1) + alpha * s.cql_term(q, action)
        loss = loss.sum() + cross_entropy(forward(copy, x).flatten(0, 1), action.flatten(), reduction="sum") / 256
        slopes = torch.autograd.grad(loss, everything)
        with torch.no_grad():
            for p, g, m, v in zip(everything, slopes, mean, square):      # Adam, with a step size for every training
                m.lerp_(g, 0.1)
                v.lerp_(g * g, 0.001)
                p -= rate.view(-1, *[1] * (p.dim() - 1)) * (m / (1 - 0.9 ** step)) / ((v / (1 - 0.999 ** step)).sqrt() + 1e-8)
            if step % 200 == 0:
                for a, b in zip(old, q_net):
                    a.copy_(b)
        if step in looks or step == steps:
            kept[step] = [p.detach().clone() for p in q_net], [p.detach().clone() for p in copy]
    return kept


@torch.no_grad()
def judge(jobs, weights, runs=200, seed=9):
    """For every training: score, promise for the starts, discounted return, and the share of its own steps in which the copy gives the
    chosen action less than 1 %. keep >= 1 drives with the copy."""
    q_net, copy = weights
    keep = torch.tensor([float(job[2]) for job in jobs], device=device)[:, None, None]
    rng = np.random.default_rng(seed)
    angle, speed = (np.tile(x, (len(jobs), 1)) for x in (rng.uniform(-np.pi, np.pi, runs), rng.uniform(-1, 1, runs)))
    total, discounted, strange = (np.zeros((len(jobs), runs)) for _ in range(3))
    for t in range(s.LENGTH):
        state = torch.as_tensor(s.see(angle, speed), device=device)
        allowed = s.tried(lambda z: forward(copy, z), state, keep)
        q = forward(q_net, state).masked_fill(~allowed, -torch.inf)
        choice = q.argmax(dim=2)
        if t == 0:
            promise = 10 * q.amax(dim=2).mean(dim=1).cpu().numpy()
        strange += (forward(copy, state).softmax(dim=2).gather(2, choice[..., None])[..., 0] < 0.01).cpu().numpy() / s.LENGTH
        angle, speed, reward = s.swing(angle, speed, s.TORQUES[choice.cpu().numpy()])
        total += reward
        discounted += s.FAR ** t * reward
    return [{"score": float(s.score(total[i])), "promise": float(promise[i]), "gets": float(discounted[i].mean()), "strange": float(strange[i].mean())} for i in range(len(jobs))]


def train_and_judge(jobs, steps, size=20_000, looks=(), group=220):
    """Trains groups of jobs whose log is given as (name, seed). Returns {step: list of results in the order of the jobs}."""
    out, began = {}, time.time()
    for first in range(0, len(jobs), group):
        some = jobs[first:first + group]
        logs = {job[0]: make_log(*job[0], size) for job in some}
        for step, weights in train(some, steps, logs, looks).items():
            out.setdefault(step, []).extend(judge(some, weights))
        print(f"      {min(first + group, len(jobs))} of {len(jobs)} trainings, {time.time() - began:.0f} s on {device}", flush=True)
    return out
