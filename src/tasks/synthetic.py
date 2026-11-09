"""Synthetic tasks where iteration is essential.

Each task returns (x, y, mask): x token ids [B,T], y targets [B,T],
mask [B,T] = positions that are scored. All tasks are generated on the fly
from a torch.Generator, so a fixed seed gives a fixed dataset stream.
"""
from __future__ import annotations

import torch


class PrefixParity:
    """Bits b_1..b_n; target at position t is b_1 xor ... xor b_t."""

    def __init__(self, n_bits: int = 32):
        self.n_bits = n_bits
        self.vocab_size, self.n_out, self.seq_len = 2, 2, n_bits

    def sample(self, B: int, g: torch.Generator):
        x = torch.randint(0, 2, (B, self.n_bits), generator=g)
        y = torch.cumsum(x, dim=1) % 2
        return x, y, torch.ones_like(x, dtype=torch.bool)


class KHop:
    """Pointer chasing. Sequence = [f(0) .. f(n-1), SEP, start, k-markers..].
    The answer is f^k(start), scored at the last position. Needs ~k sequential
    lookups, so the number of loops is a natural "time" axis."""

    def __init__(self, n_nodes: int = 16, hops: int = 4):
        self.n, self.k = n_nodes, hops
        # tokens: 0..n-1 nodes, n = SEP, n+1 = HOP marker
        self.vocab_size, self.n_out = n_nodes + 2, n_nodes
        self.seq_len = n_nodes + 2 + hops

    def sample(self, B: int, g: torch.Generator):
        n, k = self.n, self.k
        f = torch.stack([torch.randperm(n, generator=g) for _ in range(B)])
        start = torch.randint(0, n, (B,), generator=g)
        cur = start.clone()
        for _ in range(k):
            cur = f[torch.arange(B), cur]
        x = torch.cat([f, torch.full((B, 1), n), start[:, None],
                       torch.full((B, k), n + 1)], dim=1)
        y = torch.zeros_like(x)
        y[:, -1] = cur
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask[:, -1] = True
        return x, y, mask


class AddReversed:
    """a + b with digits written least-significant first: a SEP b SEP c."""

    def __init__(self, n_digits: int = 8):
        self.d = n_digits
        # tokens 0..9 digits, 10 = SEP
        self.vocab_size, self.n_out = 11, 10
        self.seq_len = 3 * n_digits + 2

    def sample(self, B: int, g: torch.Generator):
        d = self.d
        a = torch.randint(0, 10, (B, d), generator=g)
        b = torch.randint(0, 10, (B, d), generator=g)
        c = torch.zeros(B, d + 1, dtype=torch.long)
        carry = torch.zeros(B, dtype=torch.long)
        for i in range(d):
            s = a[:, i] + b[:, i] + carry
            c[:, i], carry = s % 10, s // 10
        c[:, d] = carry
        sep = torch.full((B, 1), 10)
        # model reads a SEP b SEP and predicts c at the following positions
        x = torch.cat([a, sep, b, sep, c[:, :-1]], dim=1)
        y = torch.zeros_like(x)
        y[:, 2 * d + 1:] = c
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask[:, 2 * d + 1:] = True
        return x, y, mask


TASKS = {"parity": PrefixParity, "khop": KHop, "add": AddReversed}


def make_task(name: str, **kw):
    return TASKS[name](**kw)
