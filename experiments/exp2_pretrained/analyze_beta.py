"""Compare damped runs h <- (1-beta) h + beta F(h) across beta (T-1 test, no training).

    python -m experiments.exp2_pretrained.analyze_beta --dirs results/exp2_pretrained/ouro_beta*

Collapse step L* (in recurrence steps) is measured from the matched depth
m = train_steps / beta. Three models for how L* depends on beta:

  trivial      L* = c / beta            log L* = a + log(1/beta)   (time rescaling only)
  power        L* = c / beta^p          log L* = a + p log(1/beta) (p > 1: super-linear)
  exponential  L* = c exp(b / beta)     log L* = a + b / beta      (Floquet prethermal)

Floquet prediction (P2 at inference time): p > 1 and the exponential fits at
least as well as the power law. Null: p ~ 1 (or the best ppl itself degrades
as beta shrinks, i.e. damping just breaks the trained map).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.exp2_pretrained.analyze import (aggregate, collapse_from_best,
                                                 collapse_step, reference_steps)

# Sequential single-hue ramp (light -> dark = large -> small beta); validated default palette.
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # steps 250, 400, 550, 700


def summarize_dir(d: Path) -> dict:
    df = pd.read_csv(d / "runs.csv")
    agg = aggregate(df)
    m = reference_steps(df)
    beta = float(df.beta.iloc[0]) if "beta" in df.columns else 1.0
    at_m = agg[agg.step == m]
    best = agg.loc[agg.ppl.idxmin()]
    row = dict(dir=d.name, model=df.model.iloc[0], beta=beta, matched_steps=m,
               max_step=int(agg.step.max()),
               ppl_matched=float(at_m.ppl.iloc[0]) if len(at_m) else math.nan,
               ppl_best=float(best.ppl), step_best=int(best.step),
               L_star=collapse_step(agg, m) if len(at_m) else math.nan,
               L_star_from_best=collapse_from_best(agg))
    row["t_star"] = row["L_star"] * beta
    row["censored"] = math.isinf(row["L_star"])
    jf = d / "jacobian.json"
    if jf.exists():
        j = json.load(open(jf))
        row["jac_sigma"] = j.get("sigma_mean", math.nan)
        row["jac_converged"] = j.get("converged")
    return row


def _lstsq(X: np.ndarray, y: np.ndarray):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    rss = float(((X @ coef - y) ** 2).sum())
    return coef, rss


def fit_models(beta: np.ndarray, L: np.ndarray) -> dict:
    """Fits on log L*. Needs >= 3 uncensored points to compare models."""
    y = np.log(L)
    inv = 1 / beta
    one = np.ones_like(y)
    n = len(y)
    out = dict(n=n)
    if n < 2:
        return out
    a, rss = _lstsq(one[:, None], y - np.log(inv))
    out["trivial"] = dict(a=float(a[0]), rss=rss, k=1)
    c, rss = _lstsq(np.vstack([one, np.log(inv)]).T, y)
    out["power"] = dict(a=float(c[0]), p=float(c[1]), rss=rss, k=2)
    c, rss = _lstsq(np.vstack([one, inv]).T, y)
    out["exponential"] = dict(a=float(c[0]), b=float(c[1]), rss=rss, k=2)
    for k in ("trivial", "power", "exponential"):          # small-sample AIC on log L*
        r, kk = out[k]["rss"], out[k]["k"]
        out[k]["aic"] = n * math.log(max(r, 1e-12) / n) + 2 * kk
    return out


def verdict(fits: dict) -> str:
    if fits.get("n", 0) < 3:
        return "not testable: fewer than 3 uncensored beta values"
    p = fits["power"]["p"]
    best = min(("trivial", "power", "exponential"), key=lambda k: fits[k]["aic"])
    if p <= 1.2:
        return f"null supported: L* ~ 1/beta^{p:.2f} (time rescaling only); best AIC = {best}"
    if best == "exponential":
        return f"Floquet-like: super-linear (p = {p:.2f}) and exponential has best AIC"
    return f"super-linear (p = {p:.2f}) but exponential not preferred (best AIC = {best})"


def plot(dirs: list[Path], table: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = table.sort_values("beta", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for i, (_, r) in enumerate(order.iterrows()):
        df = pd.read_csv(Path(r["path"]) / "runs.csv")
        agg = aggregate(df)
        c = RAMP[min(i, len(RAMP) - 1)]
        lab = f"beta={r.beta:g}"
        axes[0].plot(agg.time, agg.ppl, color=c, marker="o", markersize=4, linewidth=2, label=lab)
        axes[1].plot(agg.step, agg.entropy_frac, color=c, marker="o", markersize=4, linewidth=2, label=lab)
    axes[0].set_xlabel("time = steps x beta")
    axes[0].set_ylabel("perplexity")
    axes[0].set_yscale("log")
    axes[1].set_xlabel("recurrence steps")
    axes[1].set_ylabel("output entropy / log V")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Damped recurrence: perplexity vs time and entropy vs steps")
    fig.tight_layout()
    fig.savefig(out / "beta_curves.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", default=None, help="default: parent of the first dir")
    args = ap.parse_args()
    dirs = [Path(d) for d in args.dirs if (Path(d) / "runs.csv").exists()]
    if not dirs:
        raise SystemExit("no runs.csv found in --dirs")
    rows = []
    for d in dirs:
        r = summarize_dir(d)
        r["path"] = str(d)
        rows.append(r)
    table = pd.DataFrame(rows).sort_values("beta", ascending=False)
    if table.model.nunique() > 1:
        raise SystemExit("mix of models in --dirs; analyze one model at a time")
    model = table.model.iloc[0]
    out = Path(args.out) if args.out else dirs[0].parent
    ok = table[~table.censored & table.L_star.notna()]
    fits = fit_models(ok.beta.to_numpy(), ok.L_star.to_numpy())
    cols = ["beta", "matched_steps", "ppl_matched", "ppl_best", "step_best", "L_star",
            "t_star", "L_star_from_best", "censored"] + [c for c in ("jac_sigma",) if c in table]
    table.drop(columns=["path"]).to_csv(out / f"{model}_beta_table.csv", index=False)
    lines = [f"# Damped-recurrence sweep: {model}", "",
             "L* = first step past the matched depth (train_steps/beta) with ppl +10%;",
             "t* = beta x L*. Censored = no collapse up to the last evaluated step.", "",
             "```", table[cols].round(3).to_string(index=False), "```", "",
             "Fits on log L* (uncensored runs only):", "```",
             json.dumps(fits, indent=2), "```", "",
             f"**Verdict (automatic, check by hand):** {verdict(fits)}", "",
             "Also check: does ppl_matched / ppl_best get worse as beta shrinks? If so,",
             "damping mostly breaks the trained map rather than slowing heating."]
    (out / f"{model}_BETA_SUMMARY.md").write_text("\n".join(lines))
    plot(dirs, table, out)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
