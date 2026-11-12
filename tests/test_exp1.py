"""Fast sanity checks for experiment 1 (CPU, < 30 s). Run: pytest -q"""
import math

import torch

from src.metrics.dynamics import collapse_point, ipr, participation_ratio
from src.models.looped_transformer import DISORDERS, LoopConfig, LoopedTransformer
from src.tasks.synthetic import AddReversed, KHop, PrefixParity


def _model(disorder="none", eps=0.0, alpha=1.0):
    c = LoopConfig(vocab_size=4, n_out=2, max_seq_len=16, d_model=32, n_heads=2,
                   n_layers=1, d_ff=64, alpha=alpha, disorder=disorder, eps=eps)
    return LoopedTransformer(c)


def test_all_disorders_forward_backward():
    x = torch.randint(0, 4, (3, 16))
    for d in DISORDERS:
        m = _model(d, eps=0.1)
        logits, all_logits, all_h = m(x, 5, return_all=True)
        assert logits.shape == (3, 16, 2) and len(all_h) == 5
        logits.sum().backward()
        assert m.block.layers[0].qkv.weight.grad is not None


def test_quenched_disorder_is_frozen_and_beyond_train_range():
    m = _model("temporal_quenched", eps=0.1).eval()
    x = torch.randint(0, 4, (2, 16))
    with torch.no_grad():
        assert torch.allclose(m(x, 20), m(x, 20))            # deterministic
    assert not torch.allclose(m._delta(0)["layers.0.qkv.weight"],
                              m._delta(1)["layers.0.qkv.weight"])


def test_annealed_disorder_changes_each_call():
    m = _model("temporal_annealed", eps=0.1).eval()
    x = torch.randint(0, 4, (2, 16))
    with torch.no_grad():
        assert not torch.allclose(m(x, 4), m(x, 4))


def test_eps_zero_matches_none():
    torch.manual_seed(0)
    a = _model("none")
    for d in ("temporal_quenched", "spatial"):
        b = _model(d, eps=0.0)
        b.load_state_dict(a.state_dict(), strict=False)
        x = torch.randint(0, 4, (2, 16))
        with torch.no_grad():
            assert torch.allclose(a(x, 3), b(x, 3), atol=1e-6)


def test_spatial_rotation_preserves_norm():
    m = _model("spatial", eps=1.0)
    h = torch.randn(2, 16, 32)
    assert torch.allclose(m._rotate(h).norm(dim=-1), h.norm(dim=-1), atol=1e-5)


def test_tasks():
    g = torch.Generator().manual_seed(0)
    x, y, m = PrefixParity(8).sample(4, g)
    assert torch.equal(y[:, -1], x.sum(1) % 2)
    x, y, m = KHop(6, 2).sample(4, g)
    f, s = x[:, :6], x[:, 7]
    assert torch.equal(y[:, -1], f[torch.arange(4), f[torch.arange(4), s]])
    t = AddReversed(3)
    x, y, m = t.sample(4, g)
    assert x.shape[1] == t.seq_len and m.sum(1).eq(4).all()
    digits = lambda v: sum(int(d) * 10 ** i for i, d in enumerate(v))
    for i in range(4):
        assert digits(x[i, :3]) + digits(x[i, 4:7]) == digits(y[i, 7:11])


def test_metrics():
    assert math.isclose(ipr(torch.tensor([1.0, 0, 0, 0])).item(), 1.0)
    assert math.isclose(ipr(torch.ones(4)).item(), 0.25)
    rank1 = torch.outer(torch.randn(8), torch.randn(4))[None]
    assert participation_ratio(rank1).item() < 1.01
    assert participation_ratio(torch.randn(1, 64, 4)).item() > 3.0
    same = torch.randn(1, 1, 8).expand(1, 16, 8).contiguous()      # identical tokens
    assert math.isclose(participation_ratio(same).item(), 1.0)
    tiny = same + 1e-5 * torch.randn(1, 16, 8)                      # tiny spread
    assert participation_ratio(tiny).item() >= 1.0
    assert collapse_point([1, 2, 4, 8], [0.5, 1.0, 0.95, 0.5], 2) == 8
    assert math.isinf(collapse_point([1, 2, 4], [0.5, 1.0, 1.0], 2))


def test_sphere_state_norm_fixes_token_norm():
    c = LoopConfig(vocab_size=4, n_out=2, max_seq_len=16, d_model=32, n_heads=2,
                   n_layers=1, d_ff=64, state_norm="sphere")
    m = LoopedTransformer(c).eval()
    x = torch.randint(0, 4, (2, 16))
    with torch.no_grad():
        _, _, all_h = m(x, 6, return_all=True)
    for h in all_h:
        assert torch.allclose(h.norm(dim=-1), torch.full((2, 16), 32 ** 0.5), atol=1e-3)


def test_unknown_state_norm_rejected():
    c = LoopConfig(vocab_size=4, n_out=2, state_norm="bogus")
    try:
        LoopedTransformer(c)
    except AssertionError:
        return
    raise AssertionError("expected AssertionError")
