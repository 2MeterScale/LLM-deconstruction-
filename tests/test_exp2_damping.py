"""Weight-free tests for the damped recurrence (exp2, T-1 at inference time)."""
import math

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.exp2_pretrained.adapters import damped_iterate, damped_update, rms
from experiments.exp2_pretrained.analyze import aggregate, collapse_from_best, reference_steps
from experiments.exp2_pretrained.analyze_beta import fit_models, verdict
from experiments.exp2_pretrained.run import damped_eval_steps, default_out_name, matched_steps


def test_beta_one_is_the_model_update():
    h, fh = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    assert torch.equal(damped_update(h, fh, 1.0, "match"), fh)


def test_fixed_point_is_preserved_by_damping():
    h = torch.randn(2, 3, 8)
    for renorm in ("none", "match"):
        assert torch.allclose(damped_update(h, h.clone(), 0.3, renorm), h, atol=1e-5)


def test_match_renorm_restores_rms_of_F():
    h = torch.randn(4, 5, 16)
    fh = torch.randn(4, 5, 16) * 3
    out = damped_update(h, fh, 0.25, "match")
    assert torch.allclose(rms(out), rms(fh), rtol=1e-4)


def test_damping_slows_a_linear_map():
    A = 0.5 * torch.eye(4)
    h0 = torch.ones(1, 1, 4)
    last = {b: list(damped_iterate(lambda h: h @ A, h0, 4, b, "none"))[-1][1] for b in (1.0, 0.5)}
    assert torch.allclose(last[1.0], h0 * 0.5 ** 4)
    assert torch.allclose(last[0.5], h0 * 0.75 ** 4)


def test_invalid_beta_and_renorm():
    h = torch.randn(1, 1, 2)
    with pytest.raises(ValueError):
        damped_update(h, h, 0.0, "none")
    with pytest.raises(ValueError):
        damped_update(h, h, 0.5, "bogus")


def test_matched_depth_and_eval_grid():
    assert matched_steps(4, 0.25) == 16 and matched_steps(4, 1.0) == 4
    steps, max_steps = damped_eval_steps(4, 0.5, 4)
    assert max_steps == 32 and 8 in steps and 9 in steps and max(steps) == 32
    assert default_out_name("ouro", 0.25, "match", "match") == "ouro_beta0.25"
    assert default_out_name("ouro", 1.0, "none", "match") == "ouro_beta1_none"


def _runs(ppl, steps, beta, matched):
    return pd.DataFrame(dict(step=steps, ppl=ppl, loss=np.log(ppl), acc=0.3, entropy_frac=0.3,
                             norm=1.0, eff_rank=2.0, rel_step=0.1, cos_prev=0.9,
                             train_steps=4, beta=beta, matched_steps=matched))


def test_reference_steps_and_collapse_from_best():
    df = _runs([30, 10, 9, 9.5, 12], [2, 4, 8, 12, 16], 0.5, 8)
    assert reference_steps(df) == 8
    agg = aggregate(df)
    assert collapse_from_best(agg) == 16 and agg.time.iloc[-1] == 8.0
    old = df.drop(columns=["beta", "matched_steps"])
    assert reference_steps(old) == 4


def test_fit_models_distinguishes_trivial_from_exponential():
    beta = np.array([1.0, 0.5, 0.25, 0.125])
    trivial = fit_models(beta, 12 / beta)
    assert abs(trivial["power"]["p"] - 1) < 1e-6 and verdict(trivial).startswith("null")
    expo = fit_models(beta, 3 * np.exp(1.5 / beta))
    assert expo["power"]["p"] > 1.2 and expo["exponential"]["rss"] < 1e-9
    assert verdict(expo).startswith("Floquet-like")
    assert verdict(fit_models(beta[:2], np.array([12.0, 24.0]))).startswith("not testable")
