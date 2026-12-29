"""The training runs of chapter 18, in 2 processes. Writes data/runs.json, which validate.py and figures.py read.   python runs.py [--smoke | --pilot [--rate 0.003] | --only cause]   (--one: a single process)

learn    the flat of chapter 05 with gamma 0.9. Four learners get the same recording of 200 000 random steps, a new recording for every seed.
         Every 500 updates: distance to the exact distribution of the best action and error of its average, both averaged over the 8 rooms
runaway  quantiles with gamma 1 in the same flat, a network, a table, and one network per room: the lowest place they give, every 500 updates
cause    as the table of runaway, but 20 000 updates; "shared" is the same table with one more number per mark that all rooms share
film     seed 0 of bins and quantiles, room A, every 40 updates
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

here = Path(__file__).parent
smoke, pilot = "--smoke" in sys.argv, "--pilot" in sys.argv
UPDATES, STEPS = (500, 20_000) if smoke else (4000, 200_000)
SEEDS = range(1) if smoke else range(100, 102) if pilot else range(10)       # pilot seeds are not used again
RATE = {"plain": 1e-3, "bins": 1e-3, "quantiles": 1e-2, "implicit": 1e-2}           # the best of three in a pilot with two other recordings
if "--rate" in sys.argv:
    RATE = dict.fromkeys(RATE, float(sys.argv[sys.argv.index("--rate") + 1]))
ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else ""      # one kind of job, added to the results that are there
LEARNERS = ("plain", "bins", "quantiles", "implicit")
JOBS = [("learn", kind, seed) for seed in SEEDS for kind in LEARNERS]
JOBS += [("runaway", kind, seed) for seed in list(SEEDS)[:5] for kind in ("network", "table", "apart") if not pilot]
JOBS += [("cause", kind, seed) for seed in list(SEEDS)[:3] for kind in ("table", "shared") if not pilot]
JOBS += [] if pilot else [("film", kind, 0) for kind in ("bins", "quantiles")]


def apart(rooms, outputs):
    """The network of chapter 15 once for every room, so that no weight serves two rooms."""
    import torch
    from torch import nn

    class Apart(nn.Module):
        def __init__(self):
            super().__init__()
            self.nets = nn.ModuleList(s.dqn.make_q(rooms, outputs) for _ in range(rooms))

        def forward(self, state):
            out = torch.zeros(len(state), outputs)
            for room, net in enumerate(self.nets):
                rows = state[:, room] > 0
                out[rows] = net(state[rows])
            return out

    import scratch as s
    return Apart()


def one(job):
    import torch

    import scratch as s
    torch.set_num_threads(1)
    what, kind, seed = job
    start, world, rows = time.time(), s.flat.Flat(), []
    memory = s.record(world, STEPS, np.random.default_rng(1000 + seed))
    torch.manual_seed(seed)
    if what in ("runaway", "cause"):
        net, every = s.Quantiles(8, 4), 500 if what == "runaway" else 1000
        if kind == "apart":
            net.body = apart(8, 128)
        elif kind != "network":                            # one row of 128 free numbers per room, and with "shared" one row for all
            net.body = torch.nn.Linear(8, 128, bias=kind == "shared")
            for w in net.body.parameters():
                torch.nn.init.zeros_(w)
        s.fit(net, s.quantile_loss, memory, UPDATES if what == "runaway" else 5 * UPDATES, seed, gamma=1.0, lr=1e-3 if kind in ("network", "apart") else 1e-2,
              look=lambda t, net: rows.append(round(float(s.learned(net)[0].min()), 3)) if t % every == 0 else None)
        rows.append(round(float(s.learned(net)[0].min()), 3))
        return job, rows, time.time() - start
    net, loss = {"plain": lambda: (s.dqn.make_q(8, 4), s.dqn.dqn_loss), "bins": lambda: (s.Bins(8, 4, -10, 10), s.bins_loss),
                 "quantiles": lambda: (s.Quantiles(8, 4), s.quantile_loss), "implicit": lambda: (s.Implicit(8, 4), s.implicit_loss)}[kind]()
    exact = s.returns(world, s.CHARGER, 0.9)                # the best route of this flat as well, checked in validate.py
    best = [s.ACTIONS.index(s.CHARGER[room]) for room in s.ROOMS]
    truth = [s.as_arrays(exact[room]) for room in s.ROOMS]

    def look(t, net):
        if what == "film":
            x, p = s.learned(net)
            rows.append([t, x[0, 1].round(3).tolist(), p[0, 1].round(5).tolist()])
            return
        if t % 500:
            return
        if kind == "plain":
            q, gap = net(torch.eye(8)).detach().double().numpy(), []
        else:
            x, p = s.learned(net)
            q, gap = (x * p).sum(2), [s.distance(x[i, a], p[i, a], *truth[i]) for i, a in enumerate(best)]
        means = [q[i, a] - (truth[i][0] * truth[i][1]).sum() for i, a in enumerate(best)]
        rows.append([t, np.round(gap, 4).tolist(), np.round(means, 4).tolist(), int((q.argmax(1) == best).sum())])
    s.fit(net, loss, memory, UPDATES if what == "learn" else min(UPDATES, 3000), seed, lr=RATE[kind], look=look, period=100 if what == "learn" else 50)
    if what == "learn":
        look(0 if smoke else UPDATES, net)
    return job, rows, time.time() - start


if __name__ == "__main__":
    name = here / f"data/runs{'.smoke' if smoke else '.pilot' if pilot else ''}.json"
    out = json.loads(name.read_text()) if ONLY else {}
    JOBS = [job for job in JOBS if ONLY in ("", *job[:2])]
    with get_context("spawn").Pool(1 if "--one" in sys.argv else 2) as pool:
        for job, rows, seconds in pool.imap_unordered(one, JOBS, chunksize=1):
            out["|".join(map(str, job))] = rows
            last = f"distance {np.mean(rows[-1][1] or [0]):.3f}, error of the average {np.abs(rows[-1][2]).mean():.3f}, best actions {rows[-1][3]}" if job[0] == "learn" else f"lowest {rows[-1]}" if job[0] in ("runaway", "cause") else ""
            print(*job, last, f"{seconds:.0f} s", flush=True)
    name.write_text(json.dumps(out, separators=(",", ":")) + "\n")
