"""The training runs of chapter 17.   python runs.py [--smoke]   writes data/runs.json (or data/runs.smoke.json)

table     replayed steps until the corridor is learned, 2 to 10 rooms, step size 1 and 1/4, by chance, urgency and oracle
network   updates until a network has learned a full memory of 10 rooms, plain and prioritised, 10 seeds
noisy     runs until a noisy network finds the treasure, 20 seeds
tables    runs until 30 tables find it, 40 seeds
Pilots used seeds 0 to 2. The seeds here start at 100.
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import scratch as s

here, smoke = Path(__file__).parent, "--smoke" in sys.argv
LIMIT = 60 if smoke else 2000
ROOMS = (2, 4) if smoke else (2, 4, 6, 8, 10)
CHOICES = {"chance": s.by_chance, "urgency": s.by_urgency, "oracle": s.by_oracle}
JOBS = [("table", choice, n, alpha) for n in ROOMS[::-1] for alpha in ("1", "0.25") for choice in CHOICES]
JOBS += [("network", kind, seed) for seed in range(100, 101 if smoke else 110) for kind in ("chance", "0.4", "1.0")]
JOBS += [("noisy", rooms, blind, hold, seed) for seed in range(100, 101 if smoke else 120) for rooms, blind in ((16, 0), (10, 1)) for hold in (1, 0)]
JOBS += [("tables", n, hold) for hold, sizes in ((1, (5, 10, 20, 50)), (0, (2, 4, 6, 8, 10))) for n in (sizes[:2] if smoke else sizes)]


def table(choice, rooms, alpha):
    rng, size = np.random.default_rng(100 + rooms), float(alpha)
    repeats = 1 if choice == "oracle" else 5 if smoke else 200 if rooms < 9 and size == 1 else 40 if rooms < 9 else 20
    return [s.spread(rooms, CHOICES[choice], rng, size, tolerance=1e-9 if size == 1 else 0.05) for _ in range(repeats)]


def network(kind, seed):
    rooms = 5 if smoke else 10
    size = 2 ** (rooms + 1) - 2
    buffer = s.dqn["Replay"](size, rooms) if kind == "chance" else s.Prioritised(size, rooms, beta=float(kind))
    return s.practise(buffer, rooms, seed)


def noisy(rooms, blind, hold, seed):
    return s.explore(rooms, bool(blind), bool(hold), seed, limit=LIMIT)


def tables(rooms, hold):
    rng = np.random.default_rng(100 + rooms)
    return [s.with_tables(rooms, 30, bool(hold), rng, limit=LIMIT if smoke else 20_000) for _ in range(4 if smoke else 40)]


def one(job):
    import torch
    torch.set_num_threads(1)
    start = time.time()
    return job, {"table": table, "network": network, "noisy": noisy, "tables": tables}[job[0]](*job[1:]), time.time() - start


if __name__ == "__main__":
    out = {}
    with get_context("spawn").Pool(2) as pool:
        for job, result, seconds in pool.imap_unordered(one, JOBS, chunksize=1):
            out["|".join(map(str, job))] = result
            print(*job, result, f"{seconds:.0f} s", flush=True)
    (here / ("data/runs.smoke.json" if smoke else "data/runs.json")).write_text(json.dumps(out) + "\n")
