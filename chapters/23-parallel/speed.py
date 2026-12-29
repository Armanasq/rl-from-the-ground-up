"""How long a move takes, with one robot and with many. Writes data/speed.json.   python speed.py

Every time contains the choice of the action by a network of 64 units, and no learning unless it is said. Computing is measured in processor time
of this process, so that other jobs on the machine disturb it less. The slow world waits, so it is measured with the clock on the wall.
Each number is the fastest of three or five measurements. validate.py does not run this again.
"""
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import scratch as s


def loop(n):
    return gym.vector.SyncVectorEnv([lambda: gym.make("CartPole-v1")] * n)


def arithmetic(n):
    return gym.make_vec("CartPole-v1", num_envs=n)


def per_move(envs, steps, clock, times=5):
    """Seconds per move of one robot."""
    act, crew, best = s.draw(s.make_net(4, 2), np.random.default_rng(0)), s.Crew(envs, 0), []
    for _ in range(times):
        start = clock()
        s.rollout(crew, act, steps)
        best.append((clock() - start) / steps / envs.num_envs)
    envs.close()
    return min(best)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    r = {"loop": {}, "arithmetic": {}, "learning": {}, "wait": 0.01, "threads": {}}
    for n in (1, 4, 16, 64):
        r["loop"][n] = 1e6 * per_move(loop(n), 2000 // n + 20, time.process_time)
    for n in (1, 16, 256, 4096):
        r["arithmetic"][n] = 1e6 * per_move(arithmetic(n), 2000 // n + 50, time.process_time)
    s.a2c(arithmetic(1), 100, seed=0)                             # the first call to PyTorch is slow
    for n in (1, 4, 16, 64):                                      # with an update after every 5 moves of all
        times = []
        for seed in range(3):
            start = time.process_time()
            s.a2c(arithmetic(n), 100 * 5 * n, seed)
            times.append(1e6 * (time.process_time() - start) / (100 * 5 * n))
        r["learning"][n] = min(times)
    two = [lambda: gym.make("CartPole-v1")] * 2
    r["two in a loop, wall"] = 1e6 * per_move(gym.vector.SyncVectorEnv(two), 1000, time.perf_counter)
    r["two processes, wall"] = 1e6 * per_move(gym.vector.AsyncVectorEnv(two), 1000, time.perf_counter)

    wait = r["wait"]
    slow = lambda n: gym.vector.SyncVectorEnv([lambda: s.Slow(gym.make("CartPole-v1"), wait)] * n)
    r["slow, one after the other"] = 1 / per_move(slow(8), 10, time.perf_counter, times=3)
    s.a3c(arithmetic, 100, 1, seed=0)                             # the first call to PyTorch is slow
    for workers in (1, 2, 4, 8):                                  # with learning, moves per second
        best = []
        for seed in range(3):
            start = time.perf_counter()
            late = s.a3c(slow, 250 * workers, workers, seed)[2]
            best.append((5 * len(late) / (time.perf_counter() - start), float(np.mean(late))))
        r["threads"][workers] = dict(zip(("moves per second", "late"), max(best)))
    print(json.dumps(r, indent=1))
    (Path(__file__).parent / "data/speed.json").write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
