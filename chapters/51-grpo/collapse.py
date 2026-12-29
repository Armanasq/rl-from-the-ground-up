"""Why training 2 of open_model.py fell from 79 to 0 % in one round.

    HF_HOME=some/folder python collapse.py replay FOLDER     # repeats 33 rounds with the same random numbers (graphics card, 4 minutes), saves the additions before and after the last one
    HF_HOME=some/folder python collapse.py look FOLDER       # studies them with 32-bit numbers on the processor (10 minutes on a busy machine), writes results.collapse.json

Written after the collapse was seen, so there are no predictions. The first version made three random steps. Two of them broke the model with one set of random numbers and one with another, so there are eight now. The measure: with the right short answer in place, is every one of its tokens the most probable one? 24 held-out questions.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

import open_model as o

SEED, ROUND = 101, 33                                     # training 2, and the round in which it fell
job, folder = sys.argv[1], Path(sys.argv[2])
last = int(sys.argv[3]) if len(sys.argv) > 3 else ROUND
torch.set_num_threads(1)


def replay():
    torch.cuda.set_per_process_memory_fraction(2.4e9 / torch.cuda.get_device_properties(0).total_memory)
    model, tokenizer = o.load()
    weights = o.add_to(model)
    torch.manual_seed(SEED)
    with torch.no_grad():
        for block in model.model.layers:
            for layer in (block.self_attn.q_proj, block.self_attn.v_proj):
                layer.down.normal_(std=1 / math.sqrt(len(layer.down)))
                layer.up.zero_()

    def watch(now, pay, long, size):
        print(f"round {now}: right {pay.mean().item():.3f}", flush=True)
        if now >= last - 1:
            torch.save([w.detach().float().cpu() for w in weights], folder / ("before.pt" if now < last else "after.pt"))
    o.train(model, tokenizer, weights, last, seed=SEED, watch=watch)


@torch.no_grad()
def look():
    model, tokenizer = o.load(torch.float32, "cpu")
    weights = o.add_to(model)
    before, after = torch.load(folder / "before.pt"), torch.load(folder / "after.pt")
    step = [b - a for a, b in zip(before, after)]
    length = lambda parts: math.sqrt(sum((x ** 2).sum().item() for x in parts))
    test = o.questions(24, np.random.default_rng(77), test=True)
    texts = [tokenizer(o.prompt((a, b)) + f"{a} * {b} = {a * b}<|im_end|>").input_ids for a, b in test]
    starts = [len(tokenizer(o.prompt(q)).input_ids) for q in test]
    first, put_back = {}, None

    def at_first_token(_, args, out):
        hidden = out[0] if isinstance(out, tuple) else out
        if put_back is not None:
            hidden[0, 0] = put_back
        first["vector"] = hidden[0, 0].clone()
    model.model.layers[3].register_forward_hook(at_first_token)

    def share(name, new):
        for a, b in zip(weights, new):
            a.copy_(b)
        right = []
        for text, start in zip(texts, starts):
            most = model(input_ids=torch.tensor([text])).logits[0, start - 1:-1].argmax(-1)
            right.append(most.tolist() == text[start:])
        found[name] = {"right": np.mean(right), "first": first["vector"].norm().item()}
        print(name, found[name], flush=True)
        return first["vector"]
    found = {}
    share("untouched", [0 * w for w in before])
    big, small = share("before", before), share("after", after)
    share("a tenth of the step", [a + 0.1 * d for a, d in zip(before, step)])
    torch.manual_seed(0)
    for k in range(8):
        other = [torch.randn_like(d) for d in step]
        share(f"random step {k + 1}", [a + length(step) / length(other) * d for a, d in zip(before, other)])
    put_back = big
    share("after, with the first vector from before", after)
    put_back = small
    share("before, with the first vector from after", before)
    Path(__file__).with_name("results.collapse.json").write_text(json.dumps(found, indent=1) + "\n")


{"replay": replay, "look": look}[job]()
