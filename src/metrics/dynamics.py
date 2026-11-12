"""Temperature proxies for the residual stream along the loop axis.

Two failure modes look different and are measured separately:
  heating   -> output entropy rises toward log(n_out), the state forgets the
               input (infinite-temperature analog).
  ordering  -> rank collapse: all tokens become the same vector
               (oversmoothing; closer to a low-entropy ordered state).
"""
from __future__ import annotations

import math

import torch

ZERO_SPREAD = 1e-8  # sum of squared singular values below this = no spread


def participation_ratio(h: torch.Tensor) -> torch.Tensor:
    """Effective rank of token states. h: [B,T,D] -> [B].
    PR = (sum s^2)^2 / sum s^4 over singular values of the centered T x D
    matrix. Ranges 1 (all tokens identical up to a shift) .. min(T,D)."""
    x = h - h.mean(dim=1, keepdim=True)
    s2 = torch.linalg.svdvals(x.float()) ** 2
    total = s2.sum(-1)
    pr = total ** 2 / s2.pow(2).sum(-1).clamp_min(torch.finfo(s2.dtype).tiny)
    # All tokens identical -> centered matrix is ~0 -> 0/0. Define that as rank 1
    # (a fixed absolute epsilon made it drop below 1 for tiny but nonzero spread).
    return torch.where(total < ZERO_SPREAD, torch.ones_like(pr), pr)


def ipr(v: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Inverse participation ratio sum |v_i|^4 / (sum |v_i|^2)^2.
    1/D for a fully delocalized vector, 1 for a single-site vector."""
    p = v.pow(2)
    return p.pow(2).sum(dim) / (p.sum(dim) ** 2 + 1e-12)


def step_metrics(logits, y, mask, h, prev, n_out: int) -> dict:
    """Metrics for one loop given logits/targets at scored positions and the
    hidden state h (prev = state one loop earlier, or None)."""
    lg_m, y_m = logits[mask], y[mask]
    logp = torch.log_softmax(lg_m.float(), -1)
    ent = -(logp.exp() * logp).sum(-1).mean().item()
    cos, rel_step = float("nan"), float("nan")
    if prev is not None:
        cos = torch.nn.functional.cosine_similarity(
            h.flatten(1).float(), prev.flatten(1).float(), dim=-1).mean().item()
        # ||h_k - h_{k-1}|| / ||h_k|| per token: a fixed-point criterion that,
        # unlike cosine, does not go to 1 trivially when alpha is small.
        rel_step = ((h - prev).float().norm(dim=-1)
                    / (h.float().norm(dim=-1) + 1e-12)).mean().item()
    return dict(
        acc=(lg_m.argmax(-1) == y_m).float().mean().item(),
        loss=torch.nn.functional.nll_loss(logp, y_m).item(),
        entropy_frac=ent / math.log(n_out),
        norm=h.float().norm(dim=-1).mean().item(),
        eff_rank=participation_ratio(h).mean().item(),
        cos_prev=cos,
        rel_step=rel_step,
    )


def per_loop_metrics(all_logits, all_h, y, mask, n_out: int):
    """Returns a list of dicts, one per loop k = 1..L."""
    rows, prev = [], None
    for k, (lg, h) in enumerate(zip(all_logits, all_h), start=1):
        rows.append(dict(loop=k, **step_metrics(lg, y, mask, h, prev, n_out)))
        prev = h
    return rows


def collapse_point(loops, accs, L_train: int, frac: float = 0.9):
    """L*: smallest L >= L_train with acc < frac * acc(L_train).
    Returns inf if no collapse within the measured range (right-censored)."""
    ref = None
    for L, a in zip(loops, accs):
        if L == L_train:
            ref = a
    if ref is None:
        raise ValueError("L_train not in measured loops")
    for L, a in zip(loops, accs):
        if L >= L_train and a < frac * ref:
            return L
    return math.inf
