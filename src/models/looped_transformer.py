"""Looped (weight-shared) decoder for experiment 1 (T-1: Floquet heating).

Update rule per loop k = 0..L-1:
    h <- R_k(h) + alpha * f_{theta_k}(h)

Disorder options (``disorder``):
  none              theta_k = theta
  temporal_quenched theta_k = theta + eps * delta_k, delta_k frozen at init
                    (seeded by k, so any k beyond L_train is also defined)
  temporal_learned  same, but delta_k are trainable (cycled mod n_learned)
  temporal_annealed delta_k resampled on every forward pass (noise injection)
  spatial           theta_k = theta; a fixed random rotation per channel pair
                    R(h) rotates pair i by angle alpha*eps*omega_i, identical
                    for every k. This is the analog of a random on-site field
                    in MBL: disorder in "space" (channels), constant in time.

Physics note: in driven many-body systems, randomness in *time* usually
speeds up heating; MBL protection comes from disorder in *space* that is
constant in time. Both are included so the experiment can tell them apart.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

STATE_NORMS = ("none", "sphere", "ln")
DISORDERS = ("none", "temporal_quenched", "temporal_learned",
             "temporal_annealed", "spatial")


@dataclass
class LoopConfig:
    vocab_size: int
    n_out: int
    max_seq_len: int = 64
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2          # layers inside one looped block
    d_ff: int = 512
    alpha: float = 1.0         # step size (inverse drive frequency)
    disorder: str = "none"
    eps: float = 0.0           # disorder strength (relative to init scale)
    n_learned: int = 8         # number of trainable delta_k (temporal_learned)
    disorder_seed: int = 0
    inject_input: bool = True  # add the embedding at every loop (common in looped models)
    # Renormalize h after every loop. With pre-LN blocks f depends on LN(h) only,
    # so without this the effective step alpha*|f|/|h| decays like 1/k and the
    # state converges to a ray (self-damping; heating cannot occur).
    #   none    h as is
    #   sphere  h <- sqrt(d) * h / |h| per token (constant effective step)
    #   ln      h <- LayerNorm(h) without affine (also centers)
    state_norm: str = "none"


class Layer(nn.Module):
    """Pre-LN causal transformer layer returning the residual *increment*."""

    def __init__(self, c: LoopConfig):
        super().__init__()
        self.n_heads = c.n_heads
        self.ln1 = nn.LayerNorm(c.d_model)
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model)
        self.proj = nn.Linear(c.d_model, c.d_model)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.fc1 = nn.Linear(c.d_model, c.d_ff)
        self.fc2 = nn.Linear(c.d_ff, c.d_model)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = self.proj(a.transpose(1, 2).reshape(B, T, D))
        x = x + a
        return a + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class Block(nn.Module):
    """f_theta(h): the increment produced by n_layers stacked layers."""

    def __init__(self, c: LoopConfig):
        super().__init__()
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.n_layers))

    def forward(self, h):
        x = h
        for layer in self.layers:
            x = x + layer(x)
        return x - h


class LoopedTransformer(nn.Module):
    def __init__(self, c: LoopConfig):
        super().__init__()
        assert c.disorder in DISORDERS, c.disorder
        assert c.state_norm in STATE_NORMS, c.state_norm
        self.c = c
        self.tok = nn.Embedding(c.vocab_size, c.d_model)
        self.pos = nn.Embedding(c.max_seq_len, c.d_model)
        self.block = Block(c)
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.n_out)

        # Only 2-D weight matrices are perturbed; scale = 1/sqrt(fan_in),
        # so eps is the perturbation size relative to the init scale.
        self._pnames = [n for n, p in self.block.named_parameters() if p.dim() == 2]
        self._delta_cache: dict[int, dict[str, torch.Tensor]] = {}
        if c.disorder == "temporal_learned":
            self.learned_delta = nn.ParameterList()
            for k in range(c.n_learned):
                d = self._draw_delta(k)
                for n in self._pnames:
                    self.learned_delta.append(nn.Parameter(d[n].clone()))
        if c.disorder == "spatial":
            g = torch.Generator().manual_seed(c.disorder_seed)
            self.register_buffer("omega", torch.randn(c.d_model // 2, generator=g))

    # ---- disorder helpers -------------------------------------------------
    def _draw_delta(self, k: int, generator: torch.Generator | None = None):
        if generator is None:
            generator = torch.Generator().manual_seed(self.c.disorder_seed * 1_000_003 + k)
        out = {}
        for n in self._pnames:
            p = self.block.get_parameter(n)
            out[n] = torch.randn(p.shape, generator=generator) / math.sqrt(p.shape[1])
        return out

    def _delta(self, k: int):
        c = self.c
        if c.disorder == "temporal_quenched":
            if k not in self._delta_cache:
                dev = self.head.weight.device
                self._delta_cache[k] = {n: t.to(dev) for n, t in self._draw_delta(k).items()}
            return self._delta_cache[k]
        if c.disorder == "temporal_learned":
            j = (k % c.n_learned) * len(self._pnames)
            return {n: self.learned_delta[j + i] for i, n in enumerate(self._pnames)}
        if c.disorder == "temporal_annealed":
            return {n: torch.randn_like(self.block.get_parameter(n)) / math.sqrt(
                self.block.get_parameter(n).shape[1]) for n in self._pnames}
        return None

    def _f(self, h, k: int):
        if self.c.disorder.startswith("temporal") and self.c.eps > 0:
            d = self._delta(k)
            params = dict(self.block.named_parameters())
            for n in self._pnames:
                params[n] = params[n] + self.c.eps * d[n]
            return functional_call(self.block, params, (h,))
        return self.block(h)

    def _rotate(self, h):
        """Fixed random on-site rotation (spatial disorder), same every loop."""
        theta = self.c.alpha * self.c.eps * self.omega
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = h[..., 0::2], h[..., 1::2]
        out = torch.empty_like(h)
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
        return out

    def _renorm(self, h):
        if self.c.state_norm == "sphere":
            return h * (math.sqrt(self.c.d_model) / (h.norm(dim=-1, keepdim=True) + 1e-6))
        if self.c.state_norm == "ln":
            return F.layer_norm(h, (self.c.d_model,))
        return h

    def pre_block(self, h):
        """State as seen by the block at loop start (spatial rotation applied)."""
        if self.c.disorder == "spatial" and self.c.eps > 0:
            return self._rotate(h)
        return h

    def increment(self, h, e, k: int):
        """f_{theta_k} evaluated on the (rotated, input-injected) state."""
        r = self.pre_block(h)
        # Input injection: the block sees h + e every loop, so the "drive"
        # keeps a memory of the input (as in Geiping et al. 2025-style models).
        return self._f(r + e if self.c.inject_input else r, k)

    def step(self, h, e, k: int):
        """One loop: h_{k+1} = N( R h_k + alpha f_k(R h_k + e) ). Used by forward
        and by the Jacobian metrics so both see the same map."""
        return self._renorm(self.pre_block(h) + self.c.alpha * self.increment(h, e, k))

    # ---- forward ----------------------------------------------------------
    def forward(self, idx, n_loops: int, return_all: bool = False):
        """Returns logits after n_loops. If return_all, also returns the list of
        per-loop logits and hidden states (anytime readout) for k = 1..n_loops."""
        T = idx.shape[1]
        e = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        h = e
        all_logits, all_h = [], []
        for k in range(n_loops):
            h = self.step(h, e, k)
            if return_all:
                all_h.append(h)
                all_logits.append(self.head(self.ln_f(h)))
        logits = all_logits[-1] if return_all else self.head(self.ln_f(h))
        if return_all:
            return logits, all_logits, all_h
        return logits
