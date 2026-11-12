"""Weight-free tests for experiment 2 helpers."""
import math

import pandas as pd
import torch

from experiments.exp2_pretrained.adapters import get_spec
from experiments.exp2_pretrained.analyze import aggregate, collapse_step
from experiments.exp2_pretrained.data import make_windows
from experiments.exp2_pretrained.run import eval_steps_for
from src.metrics.dynamics import per_loop_metrics, step_metrics


def test_get_spec_rejects_unknown_model():
    try:
        get_spec("gpt")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_make_windows_is_deterministic_and_shaped():
    ids = list(range(1000))
    a = make_windows(ids, seq_len=9, n_seq=5, seed=3)
    b = make_windows(ids, seq_len=9, n_seq=5, seed=3)
    assert a.shape == (5, 10) and torch.equal(a, b)
    assert (a[:, 1:] - a[:, :-1] == 1).all()          # contiguous windows
    try:
        make_windows(ids, seq_len=9, n_seq=500)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for too many windows")


def test_eval_steps_filtered_and_sorted():
    assert eval_steps_for("ouro", 8, None) == [1, 2, 3, 4, 5, 6, 8]
    assert eval_steps_for("huginn", 16, [16, 2, 99, 2]) == [2, 16]


def test_step_metrics_matches_per_loop_metrics():
    torch.manual_seed(0)
    lg = [torch.randn(2, 5, 7) for _ in range(2)]
    h = [torch.randn(2, 5, 4) for _ in range(2)]
    y = torch.randint(0, 7, (2, 5))
    m = torch.ones(2, 5, dtype=torch.bool)
    rows = per_loop_metrics(lg, h, y, m, 7)
    direct = step_metrics(lg[1], y, m, h[1], h[0], 7)
    for k, v in direct.items():
        assert math.isclose(rows[1][k], v, rel_tol=1e-6) or (math.isnan(v) and math.isnan(rows[1][k]))


def test_collapse_step_by_perplexity():
    df = pd.DataFrame(dict(step=[1, 2, 4, 8, 16] * 2, train_steps=4,
                           loss=[3, 2.5, 2.0, 2.05, 2.5] * 2, ppl=[20, 12, 7.4, 7.8, 12.2] * 2,
                           acc=0.3, entropy_frac=0.5, norm=1.0, eff_rank=2.0,
                           rel_step=0.1, cos_prev=0.9))
    agg = aggregate(df)
    assert collapse_step(agg, 4) == 16          # 12.2 > 1.1 * 7.4 ; 7.8 is within 10%
    agg2 = agg.assign(ppl=7.4)
    assert math.isinf(collapse_step(agg2, 4))
