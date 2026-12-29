"""GRPO for an open model with 494 million weights. Only small additions are trained. Needs a graphics card, transformers and 1 GB to download.

    HF_HOME=some/folder python open_model.py [--smoke]          # about 40 minutes, writes results.open.json

The model is Qwen/Qwen2.5-0.5B-Instruct (Apache 2.0), at the revision given below, weights as safetensors, without running code of its repository.

Predictions, written down on 2026-12-29 before the full run, after a pilot with 60 steps and 64 questions (from 52 to 89 % right, answers of 14 tokens). 512 new questions, the same for all, so a difference of 8 points can be seen
  O1  each of the three trainings beats the untouched model that is asked for the number only by at least 10 points, always with the most probable token
  O2  the trained answers have fewer than 25 tokens on average. The untouched model needs 60 or more
  O3  after the training, answers drawn at random are at most 5 points worse than those with the most probable tokens
"""
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

import scratch

NAME, REVISION = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"
here = Path(__file__).parent
LONGEST = 192                                             # tokens of an answer, longer ones are cut


# ---------------------------------------------------------------- the task
def held_out(a, b):
    return (a * 7919 + b * 104729) % 1000003 % 10 == 0


def questions(count, rng, test=False):
    out = []
    while len(out) < count:
        a, b = int(rng.integers(100, 1000)), int(rng.integers(2, 10))
        if held_out(a, b) == test:
            out.append((a, b))
    return out


def prompt(question, more=""):
    a, b = question
    return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is {a} * {b}?{more}<|im_end|>\n<|im_start|>assistant\n"


def right_end(question, answer):
    """The last number of the answer is the product. Commas inside a number are allowed."""
    found = re.findall(r"-?\d[\d,]*", answer)
    return bool(found) and int(found[-1].replace(",", "")) == question[0] * question[1]


# ---------------------------------------------------------------- small additions
class Added(nn.Module):
    """A frozen layer plus a product of two thin matrices. up starts at 0, so nothing changes at first."""

    def __init__(self, layer, rank=16):
        super().__init__()
        self.layer = layer
        self.down = nn.Parameter(torch.randn(rank, layer.in_features, device=layer.weight.device) / math.sqrt(rank))
        self.up = nn.Parameter(torch.zeros(layer.out_features, rank, device=layer.weight.device))

    def forward(self, x):
        return self.layer(x) + ((x.to(self.down.dtype) @ self.down.T) @ self.up.T).to(x.dtype)


def add_to(model, rank=16, names=("q_proj", "v_proj")):
    """Freezes the model and returns the new weights."""
    model.requires_grad_(False)
    for block in model.model.layers:
        for name in names:
            setattr(block.self_attn, name, Added(getattr(block.self_attn, name), rank))
    return [p for p in model.parameters() if p.requires_grad]


# ---------------------------------------------------------------- writing and probabilities
@torch.no_grad()
def write(model, tokenizer, asked, temperature=1.0, more=""):
    """Returns the tokens [answers, places], True where there is text, the length of the question part, and the answers as text."""
    given = tokenizer([prompt(q, more) for q in asked], return_tensors="pt", padding=True).to(model.device)
    how = dict(do_sample=True, temperature=temperature, top_k=0, top_p=1.0) if temperature else dict(do_sample=False, temperature=None, top_k=None, top_p=None)
    ids = model.generate(**given, max_new_tokens=LONGEST, pad_token_id=tokenizer.pad_token_id, repetition_penalty=1.0, **how)
    start = given.input_ids.shape[1]
    end = torch.isin(ids[:, start:], torch.tensor([tokenizer.eos_token_id, tokenizer.pad_token_id], device=ids.device))
    chosen = end.cumsum(1) - end.int() == 0                                       # everything up to the first sign for the end, which counts too
    seen = torch.cat([given.attention_mask.bool(), chosen], 1)
    return ids, seen, start, tokenizer.batch_decode(ids[:, start:].where(chosen, tokenizer.pad_token_id), skip_special_tokens=True)


def log_probs(model, ids, seen, start):
    """Logarithms of the probabilities of the written tokens, [answers, places after the question]."""
    model.train()                                                                 # only switches on the saving of memory, there is no dropout in it
    places = (seen.cumsum(1) - 1).clamp_min(0)
    hidden = model.model(input_ids=ids, attention_mask=seen.long(), position_ids=places, use_cache=False).last_hidden_state[:, start - 1:-1]
    chosen = seen[:, start:]
    pick = lambda h, token: -nn.functional.cross_entropy(model.lm_head(h).float(), token, reduction="none")
    parts = [checkpoint(pick, h, token, use_reentrant=False) for h, token in zip(hidden[chosen].split(256), ids[:, start:][chosen].split(256))]
    model.eval()
    return torch.zeros(chosen.shape, device=ids.device).masked_scatter(chosen, torch.cat(parts))


# ---------------------------------------------------------------- the loop of the chapter, once more
def train(model, tokenizer, weights, rounds, count=16, group=8, rate=1e-4, part=8, seed=0, watch=None):
    rng, adam = np.random.default_rng(seed), torch.optim.AdamW(weights, lr=rate, weight_decay=0.0)
    torch.manual_seed(seed)
    for now in range(rounds):
        asked = [q for q in questions(count, rng) for _ in range(group)]
        ids, seen, start, answers = write(model, tokenizer, asked)
        pay = torch.tensor([float(right_end(q, a)) for q, a in zip(asked, answers)], device=ids.device)
        weight, chosen = scratch.compare(pay.view(count, group)).flatten(), seen[:, start:]
        adam.zero_grad()
        for rows in torch.arange(len(ids), device=ids.device).split(part):         # the memory is small, so the slope is added up in parts
            if weight[rows].any():
                new = log_probs(model, ids[rows], seen[rows], start)
                loss = scratch.grpo_loss(new, new.detach(), new.detach(), weight[rows], chosen[rows])
                (loss * len(rows) / len(ids)).backward()
        size = nn.utils.clip_grad_norm_(weights, 1.0)
        adam.step()
        if watch:
            watch(now + 1, pay, chosen.sum(1), size)


def look(model, tokenizer, test, temperature, more="", part=128):
    """Share of right answers, average number of tokens, and the answers."""
    right, tokens, texts = [], [], []
    for i in range(0, len(test), part):
        _, seen, start, answers = write(model, tokenizer, test[i:i + part], temperature, more)
        right += [right_end(q, a) for q, a in zip(test[i:i + part], answers)]
        tokens += seen[:, start:].sum(1).tolist()
        texts += answers
    return {"right": np.mean(right), "tokens": np.mean(tokens), "each": [int(r) for r in right], "answers": texts[:12]}


def load(kind=torch.bfloat16, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(NAME, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(NAME, revision=REVISION, dtype=kind, use_safetensors=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})      # layers are computed twice, which saves memory
    return model.to(device).eval(), tokenizer


def correct(model, tokenizer, check):
    """Checks against answers that this file did not produce."""
    cases = [((123, 4), "123 * 4 = 492", True), ((123, 4), "The product is **492**.", True), ((623, 9), "It is 5,607.", True), ((623, 9), "5607, because 600 * 9 = 5400", False), ((123, 4), "492.5", False), ((123, 4), "", False), ((123, 4), "It is 493", False)]
    wrong = [(c, right_end(*c[:2])) for c in cases if right_end(*c[:2]) != c[2]]
    check("verifier", not wrong, str(wrong or f"{len(cases)} typed cases"))
    asked = [(347, 6), (912, 8), (100, 2)]
    ids, seen, start, answers = write(model, tokenizer, asked)
    exact, _ = load(torch.float32, "cpu")                                         # with 32 bits, because with 16 the filling alone moves the numbers by several percent
    with torch.no_grad():
        ours = log_probs(exact, ids.cpu(), seen.cpu(), start).sum(1).tolist()
        theirs = []
        for row, mask in zip(ids.cpu(), seen.cpu()):                                          # each text alone, without filling, with the loss that the library computes
            alone = row[mask][None]
            labels = alone.clone()
            labels[:, :len(tokenizer(prompt(asked[len(theirs)])).input_ids)] = -100
            theirs.append(-exact(input_ids=alone, labels=labels).loss.item() * (labels != -100).sum().item())
    gap = max(abs(a / b - 1) for a, b in zip(ours, theirs))
    check("log_probs", gap < 1e-3, f"{np.round(ours, 4).tolist()}, by the library {np.round(theirs, 4).tolist()}")
    del exact
    before = model.lm_head(model.model(input_ids=ids, attention_mask=seen.long()).last_hidden_state[:, -1]).detach()
    weights = add_to(model)
    after = model.lm_head(model.model(input_ids=ids, attention_mask=seen.long()).last_hidden_state[:, -1]).detach()
    count = sum(w.numel() for w in weights)
    by_hand = 24 * (16 * (896 + 896) + 16 * (896 + 128))                          # 24 blocks, rank 16, one layer from 896 to 896 numbers and one from 896 to 128
    check("additions", torch.equal(before, after) and count == by_hand, f"nothing changes at the start; {count} new weights, by hand {by_hand}")
    return weights


def main():
    smoke = "--smoke" in sys.argv
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(2.4e9 / torch.cuda.get_device_properties(0).total_memory)              # the card is shared
    begin, (model, tokenizer) = time.time(), load()
    test, rounds, seeds = questions(32 if smoke else 512, np.random.default_rng(99), test=True), 3 if smoke else 100, 1 if smoke else 3
    out = {"model": NAME, "revision": REVISION, "questions": len(test), "checks": [], "runs": []}

    def check(name, ok, detail):
        out["checks"].append({"id": f"51-open-{name}", "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)

    def all_looks(tag, more=""):
        torch.manual_seed(1)
        found = {"greedy": look(model, tokenizer, test, 0, more), "sampled": look(model, tokenizer, test, 1.0, more)}
        print(f"{tag}: " + ", ".join(f"{k} {v['right']:.3f} right with {v['tokens']:.0f} tokens" for k, v in found.items()) + f"; {time.time() - begin:.0f} s", flush=True)
        return found
    out["before"] = all_looks("untouched")
    out["asked"] = all_looks("untouched, asked for the number only", " Answer with the number only.")
    weights = correct(model, tokenizer, check)
    for seed in range(seeds):
        torch.manual_seed(100 + seed)
        with torch.no_grad():
            for block in model.model.layers:
                for layer in (block.self_attn.q_proj, block.self_attn.v_proj):
                    layer.down.normal_(std=1 / math.sqrt(len(layer.down)))
                    layer.up.zero_()
        curve = []

        def watch(now, pay, long, size):
            mixed = pay.view(-1, 8)
            curve.append({"right": pay.mean().item(), "tokens": long.float().mean().item(), "teach": (mixed.amax(1) != mixed.amin(1)).float().mean().item()})
            if now % 20 == 0:
                print(f"  seed {seed}, step {now}: right {np.mean([c['right'] for c in curve[-20:]]):.3f}, tokens {np.mean([c['tokens'] for c in curve[-20:]]):.1f}; {time.time() - begin:.0f} s, {torch.cuda.max_memory_allocated() / 1e6:.0f} MB", flush=True)
        train(model, tokenizer, weights, rounds, seed=100 + seed, watch=watch)
        out["runs"].append({"seed": seed, "curve": curve, "after": all_looks(f"after seed {seed}")})
    if not smoke:
        ends = [run["after"] for run in out["runs"]]
        best = [e["greedy"]["right"] - out["asked"]["greedy"]["right"] for e in ends]
        check("O1", min(best) >= 0.10, f"ahead by {np.round(best, 3).tolist()}")
        check("O2", max(e["greedy"]["tokens"] for e in ends) < 25 and min(v["tokens"] for v in out["before"].values()) >= 60, f"{[round(e['greedy']['tokens'], 1) for e in ends]} tokens")
        check("O3", max(e["greedy"]["right"] - e["sampled"]["right"] for e in ends) <= 0.05, f"{[round(e['greedy']['right'] - e['sampled']['right'], 3) for e in ends]}")
    out["seconds"] = time.time() - begin
    (here / ("results.open.smoke.json" if smoke else "results.open.json")).write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
