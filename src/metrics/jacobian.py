"""Spectral norm of the loop-map Jacobian by power iteration (double VJP).

Physics motivation (prethermalization): the heating time of a driven system
scales as exp(c * omega / J), where omega is the drive frequency and J the
local energy scale. In the looped model omega ~ 1/alpha, and the analog of J
is the Lipschitz scale of the block, ||d f / d h||. Measuring it lets P2 be
tested as log(L*/L_train) ~ c / (alpha * J), not merely "grows with 1/alpha".

Two quantities per trained model, linearized at the state after n_loops loops:
  block_jac_norm  sigma_max( d f_theta / d h )                 (the "J" above)
  loop_jac_norm   sigma_max( d h_{k+1} / d h_k ) of the full update
                  h_{k+1} = N(R h_k + alpha f(R h_k + e))  (R = identity unless
                  spatial disorder, N = state_norm). Note: the spectral *norm* bounds, but is
                  not, the spectral radius that governs fixed-point stability.

The batched Jacobian is block-diagonal over sequences, so one power iteration
with per-sequence normalization yields one sigma_max per sequence. The
reported value is the MEAN over sequences (a typical scale), not the max.
"""
from __future__ import annotations

import logging
from typing import Callable

import torch
from torch.func import vjp
from torch.nn.attention import SDPBackend, sdpa_kernel

DEFAULT_MAX_ITER = 60
DEFAULT_TOL = 1e-3      # relative change of sigma between iterations
LINEARIZATION_SEED = 1234  # fixes noise draws for temporal_annealed
log = logging.getLogger(__name__)


def _per_sample_norm(t: torch.Tensor) -> torch.Tensor:
    return t.flatten(1).norm(dim=1)


def _scale(t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return t * s.view(-1, *([1] * (t.dim() - 1)))


def jacobian_spectral_norms(fn: Callable[[torch.Tensor], torch.Tensor],
                            x: torch.Tensor, max_iter: int = DEFAULT_MAX_ITER,
                            tol: float = DEFAULT_TOL, seed: int = 0
                            ) -> tuple[torch.Tensor, bool]:
    """Per-sample largest singular value of d fn / d x at x (dim 0 = samples).

    fn must act independently on each sample (block-diagonal Jacobian).
    Returns (sigma [B], converged). Power iteration on J^T J; sigma is a
    lower bound on sigma_max until converged.
    """
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(x.shape, generator=g, dtype=x.dtype).to(x.device)
    v = _scale(v, 1 / (_per_sample_norm(v) + 1e-12))
    x = x.detach()
    y, pullback = vjp(fn, x)
    u0 = torch.zeros_like(y)

    def jt(u):                                     # u -> J^T u (linear in u)
        return pullback(u)[0]

    # Forward-mode AD is unavailable for some attention kernels, so J v is the
    # VJP of the linear map u -> J^T u (a double VJP). pb2 is constant.
    _, pb2 = vjp(jt, u0)
    sigma = torch.zeros(x.shape[0], device=x.device)
    converged = False
    for _ in range(max_iter):
        (u,) = pb2(v)                              # u = J v
        new_sigma = _per_sample_norm(u) / (_per_sample_norm(v) + 1e-12)
        rel = ((new_sigma - sigma).abs() / (new_sigma + 1e-12)).max().item()
        sigma = new_sigma
        w = jt(u)                                  # w = J^T u
        v = _scale(w, 1 / (_per_sample_norm(w) + 1e-12))
        if rel < tol:
            converged = True
            break
    return sigma.detach().cpu(), converged


def _nan_result() -> dict[str, float | bool]:
    return {"block_jac_norm": float("nan"), "loop_jac_norm": float("nan"),
            "jac_converged": False}


def loop_jacobian_norms(model, idx: torch.Tensor, n_loops: int,
                        max_iter: int = DEFAULT_MAX_ITER) -> dict[str, float | bool]:
    """Mean per-sequence spectral norms of d f/d h and of the full loop map,
    linearized at the hidden state after n_loops loops on idx.
    Never raises: on failure returns NaNs and logs the exception, so a long
    training run is not lost to a metric."""
    try:
        return _loop_jacobian_norms(model, idx, n_loops, max_iter)
    except Exception:  # noqa: BLE001 - metric must not kill the experiment
        log.exception("Jacobian spectral norm failed; recording NaN")
        return _nan_result()


def _loop_jacobian_norms(model, idx, n_loops, max_iter):
    c = model.c
    torch.manual_seed(LINEARIZATION_SEED)  # the rollout to h also draws noise
    with torch.no_grad():
        T = idx.shape[1]
        e = model.tok(idx) + model.pos(torch.arange(T, device=idx.device))
        _, _, all_h = model(idx, n_loops, return_all=True)
        h = all_h[-1]
    k = n_loops  # disorder index of the next loop

    def block_increment(hh):
        return model.increment(hh, e, k)

    def loop_map(hh):
        return model.step(hh, e, k)

    was_training = model.training
    model.eval()
    try:
        # Fused attention kernels lack the double-backward needed for J v;
        # the math backend supports it on every device.
        with sdpa_kernel(SDPBackend.MATH):
            # Same RNG state before each call so temporal_annealed noise is
            # drawn identically and both norms refer to one linearization.
            torch.manual_seed(LINEARIZATION_SEED)
            block, ok1 = jacobian_spectral_norms(block_increment, h, max_iter)
            torch.manual_seed(LINEARIZATION_SEED)
            loop, ok2 = jacobian_spectral_norms(loop_map, h, max_iter)
    finally:
        model.train(was_training)
    return {"block_jac_norm": block.mean().item(), "loop_jac_norm": loop.mean().item(),
            "jac_converged": bool(ok1 and ok2)}
