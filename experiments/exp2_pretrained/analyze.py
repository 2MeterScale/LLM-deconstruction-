"""Aggregate exp2 runs.csv by step, find the collapse step by perplexity, plot.

    python -m experiments.exp2_pretrained.analyze --dir results/exp2_pretrained/ouro
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from src.metrics.dynamics import collapse_point

PPL_TOLERANCE = 0.10   # collapse = perplexity more than 10% above its value at train_steps
METRICS = ["loss", "ppl", "acc", "entropy_frac", "norm", "eff_rank", "rel_step", "cos_prev"]


def reference_steps(df: pd.DataFrame) -> int:
    """Depth the collapse is measured from: train_steps / beta for damped runs
    (same total time as training), train_steps for older runs without beta."""
    if "matched_steps" in df.columns and df.matched_steps.notna().all():
        return int(df.matched_steps.iloc[0])
    return int(df.train_steps.iloc[0])


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("step")[METRICS].mean().reset_index()
    g["mult"] = g["step"] / reference_steps(df)
    beta = float(df.beta.iloc[0]) if "beta" in df.columns else 1.0
    g["time"] = g["step"] * beta
    return g


def collapse_from_best(agg: pd.DataFrame) -> float:
    """Smallest step after the best-ppl step whose ppl exceeds (1 + tol) x best.
    Used for damped runs, whose optimum need not sit at the matched depth."""
    best = agg.ppl.idxmin()
    ref = agg.loc[best]
    after = agg[agg.step > ref.step]
    bad = after[after.ppl > (1 + PPL_TOLERANCE) * ref.ppl]
    return float(bad.step.iloc[0]) if len(bad) else math.inf


def collapse_step(agg: pd.DataFrame, train_steps: int) -> float:
    """Smallest step >= train_steps whose quality 1/ppl drops below (1 - tol)
    of its value at train_steps; inf if never (right-censored)."""
    quality = (1 / agg.ppl).tolist()
    return collapse_point(agg.step.tolist(), quality, train_steps, frac=1 - PPL_TOLERANCE)


def plot(agg: pd.DataFrame, train_steps: int, out: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("ppl", "perplexity"), ("entropy_frac", "output entropy / log V"),
              ("eff_rank", "effective rank (PR)"), ("rel_step", "relative step |dh|/|h|")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=150)
    for ax, (k, lab) in zip(axes.flat, panels):
        ax.plot(agg.step, agg[k], color="#2a78d6", marker="o", markersize=4, linewidth=2)
        ax.axvline(train_steps, color="#52514e", linewidth=1, linestyle=":")
        ax.set_xscale("log", base=2)
        if k in ("ppl", "rel_step"):
            ax.set_yscale("log")
        ax.set_xlabel("recurrence steps")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / "loop_curves.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    df = pd.read_csv(d / "runs.csv")
    train_steps = reference_steps(df)
    agg = aggregate(df)
    agg.to_csv(d / "by_step.csv", index=False)
    ls = collapse_step(agg, train_steps)
    lb = collapse_from_best(agg)
    at_train = agg[agg.step == train_steps].iloc[0]
    report = [f"# Exp2 auto-summary ({d.name})", "",
              f"reference steps (train_steps/beta) = {train_steps}, sequences = {df.batch.nunique() * 0 + len(df[df.step == train_steps])} batches",
              f"ppl at train_steps = {at_train.ppl:.2f}, best ppl = {agg.ppl.min():.2f} at step {int(agg.loc[agg.ppl.idxmin(), 'step'])}",
              f"collapse step (ppl +{PPL_TOLERANCE:.0%}) = {'censored (none up to %d)' % agg.step.max() if math.isinf(ls) else int(ls)}",
              f"collapse step from best ppl = {'censored' if math.isinf(lb) else int(lb)}",
              "", "```", agg.round(4).to_string(index=False), "```"]
    (d / "AUTO_SUMMARY.md").write_text("\n".join(report))
    plot(agg, train_steps, d, f"{d.name}: loop extrapolation (dotted = matched depth)")
    print("\n".join(report))


if __name__ == "__main__":
    main()
