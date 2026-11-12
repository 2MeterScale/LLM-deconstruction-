"""Fixed evaluation text windows for experiment 2."""
from __future__ import annotations

import torch

DATASET = ("wikitext", "wikitext-2-raw-v1")
SPLIT = "test"


def load_text(max_chars: int | None = None) -> str:
    from datasets import load_dataset
    ds = load_dataset(*DATASET, split=SPLIT)
    text = "\n\n".join(t for t in ds["text"] if t.strip())
    return text[:max_chars] if max_chars else text


def make_windows(token_ids: list[int], seq_len: int, n_seq: int, seed: int = 0) -> torch.Tensor:
    """n_seq non-overlapping windows of seq_len + 1 tokens (input + shifted target),
    chosen with a fixed seed so every model sees the same text."""
    if seq_len < 1 or n_seq < 1:
        raise ValueError("seq_len and n_seq must be >= 1")
    n_windows = len(token_ids) // (seq_len + 1)
    if n_windows < n_seq:
        raise ValueError(f"only {n_windows} windows available, {n_seq} requested")
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(n_windows, generator=g)[:n_seq].sort().values
    ids = torch.tensor(token_ids[: n_windows * (seq_len + 1)]).view(n_windows, seq_len + 1)
    return ids[pick]
