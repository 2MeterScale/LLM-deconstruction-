"""Tests for Jacobian spectral-norm estimation (power iteration via double VJP)."""
import math

import torch
from torch.autograd.functional import jacobian as dense_jacobian

from src.metrics.jacobian import jacobian_spectral_norms, loop_jacobian_norms
from src.models.looped_transformer import LoopConfig, LoopedTransformer


def _tiny(disorder="none", eps=0.0, alpha=0.5, state_norm="none"):
    c = LoopConfig(vocab_size=4, n_out=2, max_seq_len=4, d_model=8, n_heads=2,
                   n_layers=1, d_ff=16, alpha=alpha, disorder=disorder, eps=eps,
                   state_norm=state_norm)
    return LoopedTransformer(c).eval()


def test_per_sample_norms_of_linear_map_match_svd():
    # Arrange
    torch.manual_seed(0)
    W = torch.randn(6, 6)
    expected = torch.linalg.svdvals(W)[0].item()
    x = torch.randn(3, 6)

    # Act
    est, converged = jacobian_spectral_norms(lambda v: v @ W.T, x, max_iter=200)

    # Assert: every sample sees the same Jacobian W
    assert est.shape == (3,) and converged
    assert torch.allclose(est, torch.full((3,), expected), rtol=1e-3)


def test_scaled_identity():
    x = torch.randn(2, 5)
    est, converged = jacobian_spectral_norms(lambda v: 3.0 * v, x)
    assert converged and torch.allclose(est, torch.full((2,), 3.0), rtol=1e-4)


def test_rejects_bad_iteration_count():
    try:
        jacobian_spectral_norms(lambda v: v, torch.randn(1, 2), max_iter=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_loop_norms_match_dense_jacobian_including_spatial_rotation():
    """Spatial disorder: the loop map is h -> R h + alpha f(R h + e). The identity
    term must carry R too, otherwise ||I + alpha df|| is reported instead."""
    for disorder, eps, sn in (("none", 0.0, "none"), ("spatial", 2.0, "none"),
                              ("none", 0.0, "sphere"), ("spatial", 1.0, "ln")):
        # Arrange
        torch.manual_seed(1)
        m = _tiny(disorder, eps, state_norm=sn)
        idx = torch.randint(0, 4, (1, 4))
        c = m.c
        with torch.no_grad():
            e = m.tok(idx) + m.pos(torch.arange(4))
            _, _, all_h = m(idx, 2, return_all=True)
        h0 = all_h[-1]

        def true_loop(hh):  # written out independently of model.step
            r = m._rotate(hh) if disorder == "spatial" else hh
            out = r + c.alpha * m._f(r + e, 2)
            if sn == "sphere":
                out = out * (8 ** 0.5) / (out.norm(dim=-1, keepdim=True) + 1e-6)
            if sn == "ln":
                out = torch.nn.functional.layer_norm(out, (8,))
            return out

        J = dense_jacobian(true_loop, h0).reshape(h0.numel(), h0.numel())
        expected = torch.linalg.svdvals(J)[0].item()

        # Act
        out = loop_jacobian_norms(m, idx, n_loops=2, max_iter=300)

        # Assert
        assert math.isclose(out["loop_jac_norm"], expected, rel_tol=2e-2), (disorder, sn, out, expected)
        assert out["jac_converged"]


def test_annealed_disorder_uses_one_linearization_point():
    m = _tiny("temporal_annealed", eps=0.5)
    idx = torch.randint(0, 4, (2, 4))
    a = loop_jacobian_norms(m, idx, n_loops=2)
    b = loop_jacobian_norms(m, idx, n_loops=2)
    assert a == b, "results must be reproducible despite noise injection"
