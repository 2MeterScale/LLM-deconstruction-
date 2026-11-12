"""CSV resume safety and per-loop metric fields."""
import csv

import torch

from experiments.exp1_floquet.run import FIELDS, migrate_csv_fields
from src.metrics.dynamics import per_loop_metrics


def test_migrate_adds_missing_columns_and_keeps_rows(tmp_path):
    # Arrange: an old file with a shorter header
    old = FIELDS[:3]
    path = tmp_path / "runs.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=old)
        w.writeheader()
        w.writerow({"run_id": "r1", "task": "parity", "disorder": "none"})

    # Act
    changed = migrate_csv_fields(path, FIELDS)

    # Assert
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert changed and list(rows[0].keys()) == FIELDS
    assert rows[0]["run_id"] == "r1" and rows[0]["block_jac_norm"] == ""
    assert migrate_csv_fields(path, FIELDS) is False  # idempotent


def test_migrate_refuses_unknown_columns(tmp_path):
    path = tmp_path / "runs.csv"
    path.write_text("run_id,mystery\nr1,1\n")
    try:
        migrate_csv_fields(path, FIELDS)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_per_loop_metrics_rel_step():
    h1 = torch.ones(2, 3, 4)
    h2 = 2 * h1
    lg = torch.zeros(2, 3, 2)
    y = torch.zeros(2, 3, dtype=torch.long)
    m = torch.ones(2, 3, dtype=torch.bool)
    rows = per_loop_metrics([lg, lg], [h1, h2], y, m, 2)
    assert rows[0]["rel_step"] != rows[0]["rel_step"]  # NaN for the first loop
    assert abs(rows[1]["rel_step"] - 0.5) < 1e-6


def test_parse_overrides_parses_yaml_values():
    from experiments.exp1_floquet.run import parse_overrides
    out = parse_overrides(["inject_input=false", "task=khop", "task_kwargs={n_nodes: 16, hops: 4}"])
    assert out == {"inject_input": False, "task": "khop", "task_kwargs": {"n_nodes": 16, "hops": 4}}


def test_parse_overrides_rejects_missing_equals():
    from experiments.exp1_floquet.run import parse_overrides
    try:
        parse_overrides(["nonsense"])
    except ValueError:
        return
    raise AssertionError("expected ValueError")
