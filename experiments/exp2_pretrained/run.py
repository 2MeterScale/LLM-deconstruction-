"""Loop-extrapolation curves of released looped LMs (route 1 of the T-1 plan).

    .venv-hf/bin/python -m experiments.exp2_pretrained.run --model ouro --max-steps 32
    .venv-hf/bin/python -m experiments.exp2_pretrained.run --model huginn --max-steps 128

Damped update (T-1 at inference time, no training):

    h <- (1 - beta) h + beta F(h)

One step advances "time" by beta, so the depth matched to training is
train_steps / beta ("matched steps"). Evaluation steps and --max-mult are
in units of matched steps.

    # 1) verify the manual Ouro loop reproduces the model's own loop (beta = 1)
    python -m experiments.exp2_pretrained.run --model ouro --check-native
    # 2) sweep beta (writes results/exp2_pretrained/ouro_beta<beta>/)
    for b in 1 0.5 0.25 0.125; do
      python -m experiments.exp2_pretrained.run --model ouro --beta $b --jacobian
    done
    python -m experiments.exp2_pretrained.analyze_beta --dirs results/exp2_pretrained/ouro_beta*

Writes <out>/runs.csv (one row per batch x step), meta.json, and with
--jacobian jacobian.json (sigma_max of dF/dh at the matched-depth state).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from experiments.exp2_pretrained.adapters import RENORMS, make_adapter
from experiments.exp2_pretrained.data import load_text, make_windows
from src.metrics.dynamics import step_metrics

FIELDS = ["model", "train_steps", "beta", "renorm", "matched_steps", "batch", "step",
          "mult", "time", "acc", "loss", "ppl", "entropy_frac", "norm", "eff_rank",
          "cos_prev", "rel_step", "seconds"]
DEFAULT_EVAL_STEPS = {
    "ouro": [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64],
    "huginn": [1, 2, 4, 8, 16, 24, 32, 40, 48, 64, 96, 128],
}
# multiples of the matched depth used when beta < 1
DEFAULT_EVAL_MULTS = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4, 6, 8, 12, 16]


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def eval_steps_for(model: str, max_steps: int, explicit: list[int] | None) -> list[int]:
    steps = explicit or DEFAULT_EVAL_STEPS[model]
    return sorted({s for s in steps if 1 <= s <= max_steps})


def matched_steps(train_steps: int, beta: float) -> int:
    return max(1, round(train_steps / beta))


def damped_eval_steps(train_steps: int, beta: float, max_mult: float) -> tuple[list[int], int]:
    """Evaluation steps and max_steps for a damped run, in units of the matched depth."""
    m = matched_steps(train_steps, beta)
    steps = {max(1, round(mu * m)) for mu in DEFAULT_EVAL_MULTS if mu <= max_mult}
    steps |= {m, m + 1}                       # +1: first step past the matched depth
    max_steps = max(1, round(max_mult * m))
    return sorted(s for s in steps if s <= max_steps), max_steps


def default_out_name(model: str, beta: float, renorm: str, default_renorm: str) -> str:
    if beta == 1:
        return f"{model}_beta1" if renorm == default_renorm else f"{model}_beta1_{renorm}"
    name = f"{model}_beta{beta:g}"
    return name if renorm == default_renorm else f"{name}_{renorm}"


def run_batch(adapter, ids: torch.Tensor, eval_steps: list[int], max_steps: int,
              beta: float = 1.0, renorm: str = "none", native: bool = False,
              keep_step: int | None = None) -> tuple[list[dict], torch.Tensor | None]:
    """Returns per-step rows, and the state at keep_step (for the Jacobian)."""
    x, y = ids[:, :-1], ids[:, 1:]
    mask = torch.ones_like(y, dtype=torch.bool)
    kw = dict(beta=beta, renorm=renorm)
    if native:
        kw["native"] = True
    rows, prev, kept, t0 = [], None, None, time.time()
    for k, h in adapter.iterate(x, max_steps, **kw):
        if k in eval_steps:
            logits = adapter.readout(h)
            m = step_metrics(logits, y, mask, h, prev, adapter.vocab_size)
            rows.append(dict(step=k, time=k * beta, ppl=math.exp(m["loss"]),
                             seconds=round(time.time() - t0, 1), **m))
            del logits
        if k == keep_step:
            kept = h.detach().clone()
        prev = h
    return rows, kept


def check_native(adapter, ids: torch.Tensor, n_steps: int) -> list[dict]:
    """Compare the manual loop (beta = 1) with Ouro's own loop, step by step."""
    x = ids[:, :-1]
    native = [h.float() for _, h in adapter.iterate(x, n_steps, native=True)]
    manual = [h.float() for _, h in adapter.iterate(x, n_steps, beta=1.0)]
    out = []
    for k, (a, b) in enumerate(zip(native, manual), start=1):
        rel = ((a - b).norm(dim=-1) / (a.norm(dim=-1) + 1e-12))
        out.append(dict(step=k, rel_diff_mean=rel.mean().item(), rel_diff_max=rel.max().item()))
    return out


def block_jacobian(adapter, h: torch.Tensor, x_ids: torch.Tensor, n_seq: int) -> dict:
    """sigma_max(dF/dh) at state h (the undamped one-pass map F), per sequence.
    Expected: < 1 for a contracting loop (Huginn), >= 1 for a heating loop."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from src.metrics.jacobian import jacobian_spectral_norms

    h = h[:n_seq]
    for p in adapter.model.parameters():
        p.requires_grad_(False)
    if hasattr(adapter, "_ctx"):              # Huginn: rebuild e for these sequences
        adapter.initial_state(x_ids[:n_seq])
        fixed_k = adapter.spec.train_steps - 1
        fn = lambda z: adapter.step(z, k=fixed_k)
    else:
        fn = adapter.step
    with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
        sigma, conv = jacobian_spectral_norms(fn, h)
    return dict(sigma_per_seq=sigma.tolist(), sigma_mean=sigma.mean().item(),
                converged=conv, n_seq=int(h.shape[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["ouro", "huginn"])
    ap.add_argument("--max-steps", type=int, default=64, help="beta = 1 native/legacy runs only")
    ap.add_argument("--eval-steps", type=int, nargs="*", default=None)
    ap.add_argument("--beta", type=float, default=1.0, help="damping, 0 < beta <= 1")
    ap.add_argument("--renorm", choices=("auto",) + RENORMS, default="auto")
    ap.add_argument("--max-mult", type=float, default=16.0,
                    help="iterate up to this many matched depths (train_steps / beta)")
    ap.add_argument("--native", action="store_true",
                    help="Ouro only: use the model's own loop (beta must be 1)")
    ap.add_argument("--check-native", action="store_true",
                    help="Ouro only: compare manual vs native loop on one batch and exit")
    ap.add_argument("--jacobian", action="store_true",
                    help="measure sigma_max(dF/dh) at the matched-depth state")
    ap.add_argument("--jac-seqs", type=int, default=1)
    ap.add_argument("--n-seq", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/exp2_pretrained")
    ap.add_argument("--name", default=None, help="output subdirectory (default from model/beta)")
    args = ap.parse_args()

    device = pick_device(args.device)
    adapter = make_adapter(args.model, device, init_seed=args.seed)
    renorm = adapter.default_renorm if args.renorm == "auto" else args.renorm
    text = load_text()
    token_ids = adapter.tokenizer(text, add_special_tokens=False)["input_ids"]
    windows = make_windows(token_ids, args.seq_len, args.n_seq, args.seed)
    train_steps = adapter.spec.train_steps

    if args.check_native:
        if args.model != "ouro":
            raise SystemExit("--check-native is for ouro")
        res = check_native(adapter, windows[:args.batch_size].to(device), 2 * train_steps)
        for r in res:
            print(r)
        worst = max(r["rel_diff_max"] for r in res)
        verdict = "OK" if worst < 2e-2 else "MISMATCH - do not trust damped Ouro runs"
        print(f"worst relative difference {worst:.2e} (bf16 noise ~1e-2): {verdict}")
        out = Path(args.out) / "ouro_check_native.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(rows=res, worst=worst, verdict=verdict), open(out, "w"), indent=2)
        return

    if args.native and (args.model != "ouro" or args.beta != 1):
        raise SystemExit("--native requires --model ouro and --beta 1")
    m_steps = matched_steps(train_steps, args.beta)
    if args.beta == 1 and args.eval_steps is None and args.max_mult == 16.0:
        max_steps = args.max_steps                     # legacy default grid
        eval_steps = eval_steps_for(args.model, max_steps, None)
        eval_steps = sorted(set(eval_steps) | {m_steps})
    elif args.eval_steps:
        max_steps = max(args.eval_steps)
        eval_steps = eval_steps_for(args.model, max_steps, args.eval_steps)
    else:
        eval_steps, max_steps = damped_eval_steps(train_steps, args.beta, args.max_mult)

    name = args.name or default_out_name(args.model, args.beta, renorm, adapter.default_renorm)
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(vars(args), device=str(device), eval_steps=eval_steps, max_steps_used=max_steps,
                   renorm_used=renorm, train_steps=train_steps, matched_steps=m_steps,
                   n_tokens_total=len(token_ids)),
              open(out / "meta.json", "w"), indent=2)
    jac = None
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        n_batches = math.ceil(args.n_seq / args.batch_size)
        for b in range(0, args.n_seq, args.batch_size):
            ids = windows[b:b + args.batch_size].to(device)
            print(f"batch {b // args.batch_size + 1}/{n_batches} on {device} "
                  f"(beta={args.beta:g}, renorm={renorm}, steps={max_steps})", flush=True)
            want_state = args.jacobian and b == 0
            rows, state = run_batch(adapter, ids, eval_steps, max_steps, args.beta, renorm,
                                    native=args.native, keep_step=m_steps if want_state else None)
            for r in rows:
                w.writerow(dict(r, model=args.model, train_steps=train_steps, beta=args.beta,
                                renorm=renorm, matched_steps=m_steps,
                                mult=r["step"] / m_steps, batch=b // args.batch_size))
            f.flush()
            if want_state and state is not None:
                try:
                    jac = block_jacobian(adapter, state, ids[:, :-1], args.jac_seqs)
                except Exception as exc:          # keep the sweep going; record why
                    jac = dict(error=f"{type(exc).__name__}: {exc}")
                json.dump(jac, open(out / "jacobian.json", "w"), indent=2)
                print(f"jacobian: {jac}", flush=True)
    print(f"wrote {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
