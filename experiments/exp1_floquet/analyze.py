"""Analyze runs.csv: collapse points L*, tests of P1-P3, figures, SUMMARY draft.

    python -m experiments.exp1_floquet.analyze --dir results/exp1_floquet/disorder_sweep

P1  L* is non-monotonic in eps (interior maximum).
P2  L*/L_train grows exponentially in 1/alpha, i.e. faster than the trivial
    linear rescaling. Under alpha_protocol=fixed_time the trivial expectation
    is L*/L_train = const; prethermal-like behavior is log(L*/L_train) rising
    linearly with 1/alpha.
P3' (refined) which disorder type extends L* most. The handoff predicted
    quenched > annealed; physics suggests spatial (time-constant) disorder is
    the real MBL analog and temporal randomness should heat faster.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics.dynamics import collapse_point

# Fixed color per entity (validated default palette, light mode), never by rank.
COLORS = {"none": "#2a78d6", "temporal_quenched": "#eb6834", "temporal_learned": "#1baf7a",
          "temporal_annealed": "#eda100", "spatial": "#6250d6"}
# Fixed-point heuristic at L_train: relative step ||h_L - h_{L-1}|| / ||h_L||
# below this means extra loops barely move the state. Falls back to cosine for
# CSVs without rel_step (cosine over-fires at small alpha; tagged as heuristic).
FIXED_POINT_REL_STEP = 0.01
FIXED_POINT_COS = 0.999
MIN_ACC_TRAIN = 0.9  # runs below this did not learn; excluded from fits
MARKERS = {"none": "o", "temporal_quenched": "s", "temporal_learned": "^",
           "temporal_annealed": "D", "spatial": "v"}


def _as_bool(v) -> bool:
    return str(v).strip().lower() in ("true", "1")


def _is_fixed_point(at_train: pd.Series) -> bool:
    rel = at_train.get("rel_step", float("nan"))
    if not math.isnan(rel):
        return bool(rel < FIXED_POINT_REL_STEP)
    return bool(at_train.cos_prev > FIXED_POINT_COS)


def collapse_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, g in df.groupby("run_id"):
        g = g.sort_values("loop")
        L_train = int(g.L_train.iloc[0])
        Ls = collapse_point(g.loop.tolist(), g.acc.tolist(), L_train)
        first = g.iloc[0]
        at_train = g[g.loop == L_train].iloc[0]
        rows.append(dict(run_id=rid, disorder=first.disorder, alpha=first.alpha,
                         eps=first.eps, seed=first.seed, L_train=L_train,
                         acc_train=float(at_train.acc),
                         L_star=Ls, mult_star=Ls / L_train,
                         censored=math.isinf(Ls), max_loop=int(g.loop.max()),
                         # cos_prev ~ 1 at L_train: the state already sits near a fixed
                         # point, so extra loops change little (existing explanation).
                         cos_train=float(at_train.cos_prev),
                         rel_step_train=float(at_train.get("rel_step", float("nan"))),
                         fixed_point=_is_fixed_point(at_train),
                         block_jac_norm=float(first.get("block_jac_norm", float("nan"))),
                         loop_jac_norm=float(first.get("loop_jac_norm", float("nan"))),
                         jac_converged=_as_bool(first.get("jac_converged", False))))
    return pd.DataFrame(rows)


def test_p2(ct: pd.DataFrame) -> str:
    d = ct[(ct.disorder == "none") & ~ct.censored & (ct.acc_train >= MIN_ACC_TRAIN)]
    if d.alpha.nunique() < 3:
        return "P2: fewer than 3 uncensored, learned alpha values - not testable yet."
    inv_alpha = 1 / d.alpha.to_numpy()
    y_exp = np.log(d.mult_star.to_numpy())
    y_lin = d.mult_star.to_numpy()
    fits = [("log(L*/L_train) ~ 1/alpha (exponential)", inv_alpha, y_exp),
            ("L*/L_train ~ 1/alpha (linear)", inv_alpha, y_lin)]
    # Prethermal prediction with the measured block Lipschitz scale J:
    # log(L*/L_train) ~ c / (alpha * J), i.e. omega / J with omega = 1/alpha.
    dj = d[d.block_jac_norm.notna() & (d.jac_converged == True)]  # noqa: E712
    if len(dj) >= 3:
        fits.append(("log(L*/L_train) ~ 1/(alpha*J) (prethermal, J=block_jac_norm)",
                     1 / (dj.alpha.to_numpy() * dj.block_jac_norm.to_numpy()),
                     np.log(dj.mult_star.to_numpy())))
    out = []
    for name, x, y in fits:
        A = np.vstack([x, np.ones_like(x)]).T
        coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
        ss_tot = ((y - y.mean()) ** 2).sum()
        r2 = 1 - (res[0] / ss_tot if len(res) and ss_tot > 0 else 0)
        out.append(f"  {name}: slope={coef[0]:.3g}, R2={r2:.3f}")
    n_cens = int((ct.disorder == "none").sum() - len(d))
    return ("P2 fits on uncensored runs (n=%d, censored=%d):\n" % (len(d), n_cens)
            + "\n".join(out)
            + "\n  Support for P2 needs: exponential slope > 0 with CI excluding 0,"
              " and better fit than linear. Censored runs (no collapse) bias L* down.")


def test_p1(ct: pd.DataFrame) -> str:
    lines = []
    for dis, g in ct[ct.disorder != "none"].groupby("disorder"):
        base = ct[ct.disorder == "none"]
        m = g.groupby("eps").mult_star.median()
        if len(m) < 3:
            lines.append(f"  {dis}: <3 eps values")
            continue
        best = m.idxmax()
        interior = best not in (m.index.min(), m.index.max())
        b = base.mult_star.median() if len(base) else float("nan")
        lines.append(f"  {dis}: median L*/L_train by eps = {m.round(2).to_dict()}; "
                     f"baseline(eps=0) = {b:.2f}; interior max = {interior}")
    return "P1 (interior optimum in eps):\n" + "\n".join(lines)


def plot(df: pd.DataFrame, ct: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("acc", "accuracy"), ("entropy_frac", "output entropy / log(n_out)"),
               ("eff_rank", "effective rank (PR)"), ("norm", "hidden-state norm")]
    conds = df.groupby(["disorder", "alpha", "eps"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=150)
    for (dis, a, e), g in conds:
        m = g.groupby("mult")[[k for k, _ in metrics]].mean().reset_index()
        for ax, (k, lab) in zip(axes.flat, metrics):
            ax.plot(m["mult"], m[k], color=COLORS[dis], marker=MARKERS[dis],
                    markersize=4, linewidth=2, alpha=0.4 + 0.6 * min(1, e + 0.2),
                    label=f"{dis} a={a} e={e}")
    for ax, (_, lab) in zip(axes.flat, metrics):
        ax.set_xscale("log", base=2)
        ax.axvline(1, color="#52514e", linewidth=1, linestyle=":")
        ax.set_xlabel("loops / L_train")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.suptitle("Loop extrapolation: heating proxies (mean over seeds)")
    fig.tight_layout()
    fig.savefig(out / "loop_curves.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    df = pd.read_csv(d / "runs.csv")
    ct = collapse_table(df)
    ct.to_csv(d / "collapse_points.csv", index=False)
    report = [f"# Exp1 auto-summary ({d.name})", "",
              "Runs: %d, censored (no collapse up to max loop): %d"
              % (len(ct), int(ct.censored.sum())), "",
              "Runs whose acc at L_train < 0.9 did not learn the task; their L* is not meaningful:",
              str(ct[ct.acc_train < 0.9].run_id.tolist()), "",
              "```", test_p1(ct), "", test_p2(ct), "```", "",
              "P3 (by disorder type, median L*/L_train):", "```",
              ct.groupby("disorder").mult_star.median().round(2).to_string(), "```", "",
              "Fixed-point heuristic at L_train (rel_step < %.3g, or cos_prev > %.3f when "
              "rel_step is absent): runs whose L* extension may be explained by convergence alone:"
              % (FIXED_POINT_REL_STEP, FIXED_POINT_COS),
              str(ct[ct.fixed_point].run_id.tolist()), "",
              "Jacobian norms at L_train (mean over seeds; unconverged or unrecorded power iterations: %d):"
              % int((~ct.jac_converged).sum()), "```",
              ct.groupby(["disorder", "alpha"])[["block_jac_norm", "loop_jac_norm"]]
                .mean().round(3).to_string(), "```",
              "", "Verdicts must be filled in by hand in SUMMARY.md after checking seeds."]
    (d / "AUTO_SUMMARY.md").write_text("\n".join(report))
    plot(df, ct, d)
    print("\n".join(report))


if __name__ == "__main__":
    main()
