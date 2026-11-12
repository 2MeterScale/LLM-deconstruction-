"""Loop-extrapolation curves of released looped LMs (route 1 of the T-1 plan).

    .venv-hf/bin/python -m experiments.exp2_pretrained.run --model ouro --max-steps 32
    .venv-hf/bin/python -m experiments.exp2_pretrained.run --model huginn --max-steps 128

Writes results/exp2_pretrained/<model>/runs.csv: one row per (batch, step).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from experiments.exp2_pretrained.adapters import make_adapter
from experiments.exp2_pretrained.data import load_text, make_windows
from src.metrics.dynamics import step_metrics

FIELDS = ["model", "train_steps", "batch", "step", "mult", "acc", "loss", "ppl",
          "entropy_frac", "norm", "eff_rank", "cos_prev", "rel_step", "seconds"]
DEFAULT_EVAL_STEPS = {
    "ouro": [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64],
    "huginn": [1, 2, 4, 8, 16, 24, 32, 40, 48, 64, 96, 128],
}


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def eval_steps_for(model: str, max_steps: int, explicit: list[int] | None) -> list[int]:
    steps = explicit or DEFAULT_EVAL_STEPS[model]
    return sorted({s for s in steps if 1 <= s <= max_steps})


def run_batch(adapter, ids: torch.Tensor, eval_steps: list[int], max_steps: int) -> list[dict]:
    x, y = ids[:, :-1], ids[:, 1:]
    mask = torch.ones_like(y, dtype=torch.bool)
    rows, prev, t0 = [], None, time.time()
    for k, h in adapter.iterate(x, max_steps):
        if k in eval_steps:
            logits = adapter.readout(h)
            m = step_metrics(logits, y, mask, h, prev, adapter.vocab_size)
            rows.append(dict(step=k, mult=k / adapter.spec.train_steps,
                             ppl=math.exp(m["loss"]), seconds=round(time.time() - t0, 1), **m))
            del logits
        prev = h
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["ouro", "huginn"])
    ap.add_argument("--max-steps", type=int, default=64)
    ap.add_argument("--eval-steps", type=int, nargs="*", default=None)
    ap.add_argument("--n-seq", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/exp2_pretrained")
    args = ap.parse_args()

    device = pick_device(args.device)
    adapter = make_adapter(args.model, device, init_seed=args.seed)
    text = load_text()
    token_ids = adapter.tokenizer(text, add_special_tokens=False)["input_ids"]
    windows = make_windows(token_ids, args.seq_len, args.n_seq, args.seed)
    eval_steps = eval_steps_for(args.model, args.max_steps, args.eval_steps)

    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(vars(args), device=str(device), eval_steps=eval_steps,
                   train_steps=adapter.spec.train_steps, n_tokens_total=len(token_ids)),
              open(out / "meta.json", "w"), indent=2)
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for b in range(0, args.n_seq, args.batch_size):
            ids = windows[b:b + args.batch_size].to(device)
            print(f"batch {b // args.batch_size + 1}/{math.ceil(args.n_seq / args.batch_size)}"
                  f" on {device}", flush=True)
            for r in run_batch(adapter, ids, eval_steps, args.max_steps):
                w.writerow(dict(r, model=args.model, train_steps=adapter.spec.train_steps,
                                batch=b // args.batch_size))
            f.flush()
    print(f"wrote {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
