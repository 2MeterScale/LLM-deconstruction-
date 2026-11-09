"""Train looped transformers over a grid and record per-loop metrics.

Writes results/exp1_floquet/<profile>/runs.csv (one row per run x eval loop)
and a meta.json with the resolved config. Re-running skips finished runs.

    python -m experiments.exp1_floquet.run --config configs/exp1_floquet.yaml --profile smoke
"""
from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from src.metrics.dynamics import per_loop_metrics
from src.models.looped_transformer import LoopConfig, LoopedTransformer
from src.tasks.synthetic import make_task

FIELDS = ["run_id", "task", "disorder", "alpha", "eps", "seed", "L_train",
          "train_loops", "loop", "mult", "acc", "loss", "entropy_frac", "norm",
          "eff_rank", "cos_prev", "train_seconds"]


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def expand_grid(cfg: dict):
    for g in cfg["grid"]:
        for alpha, eps in itertools.product(g["alpha"], g["eps"]):
            for seed in cfg["seeds"]:
                yield dict(disorder=g["disorder"], alpha=float(alpha),
                           eps=float(eps), seed=int(seed))


def resolve_L_train(cfg: dict, alpha: float) -> int:
    if cfg.get("alpha_protocol", "fixed_L") == "fixed_time":
        return max(1, round(cfg["T_train"] / alpha))
    return int(cfg["L_train"])


def train_one(cfg: dict, run: dict, device: torch.device):
    torch.manual_seed(run["seed"])
    task = make_task(cfg["task"], **cfg.get("task_kwargs", {}))
    L_train = resolve_L_train(cfg, run["alpha"])
    mc = LoopConfig(vocab_size=task.vocab_size, n_out=task.n_out,
                    max_seq_len=task.seq_len, d_model=cfg["d_model"],
                    n_heads=cfg["n_heads"], n_layers=cfg["n_layers"],
                    d_ff=cfg["d_ff"], alpha=run["alpha"],
                    disorder=run["disorder"], eps=run["eps"],
                    disorder_seed=run["seed"], inject_input=cfg["inject_input"])
    model = LoopedTransformer(mc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=cfg["steps"], pct_start=0.1)
    g = torch.Generator().manual_seed(10_000 + run["seed"])      # train stream
    g_loops = torch.Generator().manual_seed(20_000 + run["seed"])
    t0 = time.time()
    model.train()
    for step in range(cfg["steps"]):
        x, y, m = (t.to(device) for t in task.sample(cfg["batch_size"], g))
        if cfg["train_loops"] == "uniform":
            L = int(torch.randint(1, 2 * L_train + 1, (1,), generator=g_loops))
        else:
            L = L_train
        logits = model(x, L)
        loss = F.cross_entropy(logits[m], y[m])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        sched.step()
    train_s = time.time() - t0

    # Evaluation: one forward to the largest loop count, read out at every loop.
    model.eval()
    loops = sorted({max(1, round(mu * L_train)) for mu in cfg["eval_mult"]} | {L_train})
    g_eval = torch.Generator().manual_seed(999)                  # same test set for all runs
    x, y, m = (t.to(device) for t in task.sample(cfg["eval_batch"], g_eval))
    with torch.no_grad():
        _, all_logits, all_h = model(x, max(loops), return_all=True)
    rows = per_loop_metrics(all_logits, all_h, y, m, task.n_out)
    rows = [r for r in rows if r["loop"] in loops]
    for r in rows:
        r.update(task=cfg["task"], L_train=L_train, train_loops=cfg["train_loops"],
                 mult=r["loop"] / L_train, train_seconds=round(train_s, 1), **run)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_floquet.yaml")
    ap.add_argument("--profile", default="smoke")
    ap.add_argument("--out", default="results/exp1_floquet")
    args = ap.parse_args()

    raw = yaml.safe_load(open(args.config))
    cfg = copy.deepcopy(raw["common"])
    cfg.update(raw["profiles"][args.profile])
    device = pick_device(cfg["device"])
    out = Path(args.out) / args.profile
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(cfg, device=str(device), profile=args.profile),
              open(out / "meta.json", "w"), indent=2)

    csv_path = out / "runs.csv"
    done = set()
    if csv_path.exists():
        with open(csv_path) as f:
            done = {r["run_id"] for r in csv.DictReader(f)}
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        runs = list(expand_grid(cfg))
        for i, run in enumerate(runs):
            run_id = f"{run['disorder']}_a{run['alpha']}_e{run['eps']}_s{run['seed']}"
            if run_id in done:
                continue
            print(f"[{i + 1}/{len(runs)}] {run_id} on {device}", flush=True)
            for r in train_one(cfg, run, device):
                w.writerow(dict(r, run_id=run_id))
            f.flush()
            os.fsync(f.fileno())
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
