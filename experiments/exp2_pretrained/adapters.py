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

    @torch.no_grad()
    def iterate(self, ids: torch.Tensor, max_steps: int) -> Iterator[tuple[int, torch.Tensor]]:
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
        x = m.initialize_state(e, scale=1.0)
        self._ctx = (e, freqs)
        for k in range(1, max_steps + 1):
            x, _ = m.core_block_forward(x, e, freqs, None, None, block_idx.clone(), k - 1)
            yield k, x

    @torch.no_grad()
    def readout(self, x: torch.Tensor) -> torch.Tensor:
        m = self.model
        _, freqs = self._ctx
        x = m.transformer.ln_f(x)
        block_idx = torch.tensor(0, dtype=torch.long)
        for block in m.transformer.coda:
            block_idx -= 1
            x = block(x, freqs, block_idx, None, None)
        return m.lm_head(m.transformer.ln_f(x)).float()


class OuroAdapter:
    """Runs OuroModel once with total_ut_steps = max_steps; its forward returns
    the normalized state after every loop."""

    def __init__(self, device: torch.device, dtype=torch.bfloat16):
        self.spec = get_spec("ouro")
        self.tokenizer, self.model = _load(self.spec.hf_id, device, dtype)
        self.vocab_size = self.model.config.vocab_size

    @torch.no_grad()
    def iterate(self, ids: torch.Tensor, max_steps: int) -> Iterator[tuple[int, torch.Tensor]]:
        inner = self.model.model
        inner.total_ut_steps = max_steps          # the loop reads this attribute
        _, states, _gates = inner(input_ids=ids, use_cache=False)
        for k, h in enumerate(states, start=1):
            yield k, h

    @torch.no_grad()
    def readout(self, h: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(h).float()


def make_adapter(name: str, device: torch.device, dtype=torch.bfloat16, init_seed: int = 0):
    spec = get_spec(name)
    if spec.name == "huginn":
        return HuginnAdapter(device, dtype, init_seed)
    return OuroAdapter(device, dtype)
