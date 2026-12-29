"""Trains the writers of this book and saves them. The files in data/ are fixed, because chapters 47 to 54 start from them.

    python pretrain.py 5              # five seeds, about 90 seconds each on a graphics card; does not replace saved weights
    python pretrain.py 5 --replace    # replaces them
"""
import json
import sys
import time

import numpy as np
import torch

import scratch as s

STEPS, TEXTS = 4000, 400_000


def exact(model, tests):
    """Without sampling: distance to the pupils in nats per answer, probability of the pupils' right answers, and of all their answers."""
    rows, shares, right = [], [], []
    for problem in tests:
        for answer, share in s.pupils(*problem).items():
            rows.append(s.question(problem) + answer), shares.append(share), right.append(s.is_right(problem, answer))
    device = next(model.parameters()).device
    with torch.no_grad():
        logs = torch.cat([s.log_probs(model, part).sum(1) for part in s.encode(rows).to(device).split(4096)]).double().cpu().numpy()
    shares, right, n = np.array(shares), np.array(right), len(tests)
    return {"distance": float((shares * (np.log(shares) - logs)).sum() / n), "right": float((np.exp(logs) * right).sum() / n), "known": float(np.exp(logs).sum() / n)}


def run(seed, steps=STEPS, texts=TEXTS, device="cuda", model=None, every=250):
    torch.manual_seed(seed)
    data = s.homework(texts, np.random.default_rng(seed)).to(device)
    tests = {d: s.problems(1000, d, np.random.default_rng(4600 + d), test=True) for d in (2, 3, 4)}
    model, log, start = (model or s.Writer()).to(device), [], time.time()

    def watch(step, loss):
        log.append({"step": step, "loss": loss, **{str(d): exact(model, tests[d]) for d in tests}})
    s.train(model, data, steps, watch=watch, every=every)
    return model, log, time.time() - start


if __name__ == "__main__":
    curves = []
    for seed in range(int(sys.argv[1])):
        model, log, seconds = run(seed)
        path = s.here / f"data/writer-{seed}.npz"
        if "--replace" in sys.argv or not path.exists():
            s.save(model, path)
        curves.append(log)
        print(seed, f"{seconds:.0f} s", {d: {k: round(v, 3) for k, v in log[-1][d].items()} for d in "234"}, flush=True)
    (s.here / "data/pretraining.json").write_text(json.dumps({"steps": STEPS, "texts": TEXTS, "seeds": curves}) + "\n")
