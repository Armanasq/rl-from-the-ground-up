"""The training runs of chapter 16, in 2 processes. Writes data/runs.json, which validate.py and figures.py read.   python runs.py [--smoke]

corridor  DQN and Double DQN in the corridor with 8 useless actions, 20 000 steps, 10 seeds
pole      the same two on CartPole with a copy every 100 steps, 30 000 steps, 5 seeds
judge     a plain and a dueling network learn the values of a fixed policy, 10 seeds side by side
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

here = Path(__file__).parent
smoke = "--smoke" in sys.argv
LONG, POLE, UPDATES = (2000, 2500, 200) if smoke else (20_000, 30_000, 3000)
GAMMA = 0.9
JOBS = [("corridor", learner, seed) for seed in range(100, 101 if smoke else 110) for learner in ("dqn", "double")]
JOBS += [("pole", learner, seed) for seed in range(10, 11 if smoke else 15) for learner in ("dqn", "double")]
JOBS += [("judge", kind, m, 0.001, lr) for m in (4, 20) for lr in (0.001, 0.003) for kind in ("plain", "dueling")]
JOBS += [("judge", kind, 4, 0.1, 0.001) for kind in ("dueling", "batch mean")]


def corridor(learner, seed):
    """Every 1000 steps: the highest Q of every room, and the exact values of the greedy policy."""
    import torch

    import scratch as s
    rows = []

    def look(net):
        q = net(torch.eye(8)).detach().numpy()
        rows.append([q.max(1).round(4).tolist(), s.worth(q.argmax(1), GAMMA).round(4).tolist()])
        return 0
    s.dqn.train(s.Corridor(waits=8, noise=0.7), LONG, seed, gamma=GAMMA, test=look, test_every=1000, loss=s.double_loss if learner == "double" else s.dqn.dqn_loss)
    return rows


def pole(learner, seed):
    """Every 2500 steps: promise, return and moves of greedy runs."""
    import gymnasium as gym

    import scratch as s
    rows = []

    def look(net):
        rows.append([float(v) for v in s.promise_and_return(net, 0.99)])
        return 0
    s.dqn.train(gym.make("CartPole-v1"), POLE, seed, period=100, test=look, test_every=2500, loss=s.double_loss if learner == "double" else s.dqn.dqn_loss)
    return rows


def exact(m, epsilon, rooms=8):
    """The policy that goes right, except for a share epsilon of random actions, and its exact Q in the corridor with m actions."""
    policy = np.full((rooms, m), epsilon / m)
    policy[:, 1] += 1 - epsilon
    P, r = np.zeros((rooms, m, rooms)), np.zeros((rooms, m))
    for i in range(rooms):
        for a in range(m):
            to = max(0, i + {0: -1, 1: 1}.get(a, 0))
            if to == rooms:
                r[i, a] = 1
            else:
                P[i, a, to] = 1
    v = np.linalg.solve(np.eye(rooms) - GAMMA * np.einsum("ia,iaj->ij", policy, P), (policy * r).sum(1))
    return policy, P, r, r + GAMMA * P @ v


def judge(kind, m, epsilon, lr, seeds=10, copy=100, batch=32):
    """Expected Sarsa with a network and a copy, actions drawn from the fixed policy, no noise. `seeds` networks are trained side by side.
    Every 100 updates: typical error over all rooms and actions, each room asked alone. Last entry: after 1000 updates, the learned values
    of the useless actions as a share of the exact ones."""
    import torch
    from torch.func import functional_call, stack_module_state, vmap

    import scratch as s

    class BatchMean(s.Dueling):
        def forward(self, state):
            h = self.body(state)
            a = self.advantage(h)
            return self.value(h) + a - a.mean()                   # the mistake: the mean over actions and states

    policy, P, r, q = exact(m, epsilon)
    make = {"plain": s.dqn.make_q, "dueling": s.Dueling, "batch mean": BatchMean}[kind]
    nets = []
    for seed in range(200, 200 + seeds):
        torch.manual_seed(seed)
        nets.append(make(8, m))
    weights = {k: v.detach().clone().requires_grad_() for k, v in stack_module_state(nets)[0].items()}
    call = vmap(lambda w, x: functional_call(nets[0], w, (x,)))
    optimiser = torch.optim.Adam(weights.values(), lr=lr)
    rng, row, eye = np.random.default_rng(m), torch.arange(seeds)[:, None], torch.eye(8)
    p, P, r = [torch.tensor(x, dtype=torch.float32) for x in (policy, P, r)]
    alone = lambda: torch.stack([call(weights, eye[i].expand(seeds, 1, 8))[:, 0] for i in range(8)], 1).detach()
    errors, share = [], None
    for update in range(UPDATES):
        if update % copy == 0:
            target = r + GAMMA * torch.einsum("iaj,kj->kia", P, (p * alone()).sum(2))
        state = rng.integers(8, size=(seeds, batch))
        action = (rng.random((seeds, batch))[..., None] > policy.cumsum(1)[state]).sum(2).clip(max=m - 1)
        state, action = torch.from_numpy(state), torch.from_numpy(action)
        error = call(weights, eye[state]).gather(2, action[..., None])[..., 0] - target[row, state, action]
        optimiser.zero_grad()
        (error ** 2).mean(1).sum().backward()
        optimiser.step()
        if (update + 1) % 100 == 0:
            now = alone().numpy()
            errors.append(((now - q) ** 2).mean((1, 2)) ** 0.5)
            if update == min(999, UPDATES - 1):
                share = (now / q)[:, :, 2:].mean((1, 2))
    return np.array([*errors, share]).T.round(5).tolist()


def one(job):
    import torch
    torch.set_num_threads(1)
    start = time.time()
    return job, {"corridor": corridor, "pole": pole, "judge": judge}[job[0]](*job[1:]), time.time() - start


if __name__ == "__main__":
    file = here / ("data/runs.smoke.json" if smoke else "data/runs.json")
    only = [name for name in ("corridor", "pole", "judge") if name in sys.argv]       # python runs.py judge   repeats one part
    out = json.loads(file.read_text()) if only else {}
    with get_context("spawn").Pool(2) as pool:
        for job, result, seconds in pool.imap_unordered(one, [j for j in JOBS if not only or j[0] in only], chunksize=1):
            out["|".join(map(str, job))] = result
            print(*job, f"{seconds:.0f} s", flush=True)
    file.write_text(json.dumps(out) + "\n")
