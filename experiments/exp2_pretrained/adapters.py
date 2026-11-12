"""Uniform access to released looped LMs: iterate the recurrent block one step
at a time and read out logits from any intermediate state.

Both models normalize the state every loop (Ouro: RMSNorm after each pass,
Huginn: sandwich norms inside the block), so they correspond to the
state_norm != none regime of experiment 1.

  Huginn-0125 (Geiping et al. 2025): prelude(2) -> [adapter(cat(x, e)) -> core(4)] x r -> coda(2).
      Random initial state, input injected by concatenation + linear every step,
      trained with r ~ log-normal Poisson, mean 32.
  Ouro-1.4B (ByteDance 2025): [24 layers -> RMSNorm] x 4. No input injection,
      state starts at the embeddings, trained with exactly 4 loops.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch

HUGINN_ID = "tomg-group-umd/huginn-0125"
OURO_ID = "ByteDance/Ouro-1.4B"
HUGINN_TRAIN_STEPS = 32   # config.mean_recurrence
OURO_TRAIN_STEPS = 4      # config.total_ut_steps


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_id: str
    train_steps: int


SPECS = {
    "huginn": ModelSpec("huginn", HUGINN_ID, HUGINN_TRAIN_STEPS),
    "ouro": ModelSpec("ouro", OURO_ID, OURO_TRAIN_STEPS),
}


def get_spec(name: str) -> ModelSpec:
    if name not in SPECS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(SPECS)}")
    return SPECS[name]


RENORMS = ("none", "match")


def rms(t: torch.Tensor) -> torch.Tensor:
    return t.float().pow(2).mean(-1, keepdim=True).sqrt().to(t.dtype)


def damped_update(h: torch.Tensor, fh: torch.Tensor, beta: float, renorm: str) -> torch.Tensor:
    """h <- (1 - beta) h + beta F(h).

    beta is the inference-time analog of the step size alpha in experiment 1
    (one recurrence step advances "time" by beta). beta = 1 is the model's own
    update. renorm = "match" rescales each token to the RMS of F(h), so the
    layers keep seeing inputs at the scale they were trained on (Ouro applies
    RMSNorm after every pass; the convex mix of two unit-RMS vectors is shorter).
    """
    if not 0 < beta <= 1:
        raise ValueError("beta must be in (0, 1]")
    if renorm not in RENORMS:
        raise ValueError(f"renorm must be one of {RENORMS}")
    if beta == 1:
        return fh
    out = (1 - beta) * h + beta * fh
    if renorm == "match":
        out = out * (rms(fh) / (rms(out) + 1e-6))
    return out


def damped_iterate(step_fn, h0: torch.Tensor, max_steps: int, beta: float = 1.0,
                   renorm: str = "none") -> Iterator[tuple[int, torch.Tensor]]:
    """Yield (k, h_k) for k = 1..max_steps under the damped update."""
    h = h0
    for k in range(1, max_steps + 1):
        h = damped_update(h, step_fn(h), beta, renorm)
        yield k, h


def _load(hf_id: str, device: torch.device, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, torch_dtype=dtype, trust_remote_code=True).to(device).eval()
    return tok, model


class HuginnAdapter:
    """Drives Huginn's recurrence manually via core_block_forward."""

    def __init__(self, device: torch.device, dtype=torch.bfloat16, init_seed: int = 0):
        self.spec = get_spec("huginn")
        self.tokenizer, self.model = _load(self.spec.hf_id, device, dtype)
        self.init_seed = init_seed
        self.vocab_size = self.model.config.vocab_size

    default_renorm = "none"   # Huginn's state is not normalized between steps

    @torch.no_grad()
    def iterate(self, ids: torch.Tensor, max_steps: int, beta: float = 1.0,
                renorm: str = "none") -> Iterator[tuple[int, torch.Tensor]]:
        x = self.initial_state(ids)
        yield from damped_iterate(self.step, x, max_steps, beta, renorm)

    def step(self, x: torch.Tensor, k: int | None = None) -> torch.Tensor:
        """One recurrence of the core block with the input e held fixed.
        k is the 0-based step index passed to core_block_forward, as before;
        if None, an internal counter (reset by initial_state) is used."""
        m = self.model
        e, freqs, block_idx = self._ctx
        if k is None:
            k, self._k = self._k, self._k + 1
        x, _ = m.core_block_forward(x, e, freqs, None, None, block_idx.clone(), k)
        return x

    @torch.no_grad()
    def initial_state(self, ids: torch.Tensor) -> torch.Tensor:
        m = self.model
        T = ids.shape[1]
        freqs = m.freqs_cis[:, :T]
        e = m.transformer.wte(ids)
        if m.emb_scale != 1:
            e = e * m.emb_scale
        block_idx = torch.tensor(-1, dtype=torch.long)
        for block in m.transformer.prelude:
            block_idx += 1
            e = block(e, freqs, block_idx, None, None)
        torch.manual_seed(self.init_seed)          # the initial state is random
        self._ctx = (e, freqs, block_idx)
        self._k = 0
        return m.initialize_state(e, scale=1.0)

    @torch.no_grad()
    def readout(self, x: torch.Tensor) -> torch.Tensor:
        m = self.model
        freqs = self._ctx[1]
        x = m.transformer.ln_f(x)
        block_idx = torch.tensor(0, dtype=torch.long)
        for block in m.transformer.coda:
            block_idx -= 1
            x = block(x, freqs, block_idx, None, None)
        return m.lm_head(m.transformer.ln_f(x)).float()


class OuroAdapter:
    """Two ways to iterate Ouro.

    native: run OuroModel once with total_ut_steps = max_steps; its forward
            returns the normalized state after every loop. Only beta = 1.
    manual: call the model with total_ut_steps = 1 on inputs_embeds = h, i.e.
            one pass F(h) = RMSNorm(layers(h)), and iterate it ourselves. Ouro
            has no input injection and its state starts at the embeddings, so
            for beta = 1 this should reproduce native exactly; check that with
            `run --check-native` before trusting damped runs.
    """

    default_renorm = "match"

    def __init__(self, device: torch.device, dtype=torch.bfloat16):
        self.spec = get_spec("ouro")
        self.tokenizer, self.model = _load(self.spec.hf_id, device, dtype)
        self.vocab_size = self.model.config.vocab_size

    @torch.no_grad()
    def iterate_native(self, ids: torch.Tensor, max_steps: int) -> Iterator[tuple[int, torch.Tensor]]:
        inner = self.model.model
        inner.total_ut_steps = max_steps          # the loop reads this attribute
        _, states, _gates = inner(input_ids=ids, use_cache=False)
        for k, h in enumerate(states, start=1):
            yield k, h

    @torch.no_grad()
    def initial_state(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings()(ids)

    def step(self, h: torch.Tensor) -> torch.Tensor:
        inner = self.model.model
        inner.total_ut_steps = 1
        _, states, _gates = inner(inputs_embeds=h, use_cache=False)
        return states[-1]

    @torch.no_grad()
    def iterate(self, ids: torch.Tensor, max_steps: int, beta: float = 1.0,
                renorm: str = "match", native: bool = False) -> Iterator[tuple[int, torch.Tensor]]:
        if native:
            if beta != 1:
                raise ValueError("native iteration only supports beta = 1")
            yield from self.iterate_native(ids, max_steps)
            return
        yield from damped_iterate(self.step, self.initial_state(ids), max_steps, beta, renorm)

    @torch.no_grad()
    def readout(self, h: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(h).float()


def make_adapter(name: str, device: torch.device, dtype=torch.bfloat16, init_seed: int = 0):
    spec = get_spec(name)
    if spec.name == "huginn":
        return HuginnAdapter(device, dtype, init_seed)
    return OuroAdapter(device, dtype)
