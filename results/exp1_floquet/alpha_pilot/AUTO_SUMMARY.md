# Exp1 auto-summary (alpha_pilot)

Runs: 2, censored (no collapse up to max loop): 2

Runs whose acc at L_train < 0.9 did not learn the task; their L* is not meaningful:
[]

```
P1 (interior optimum in eps):


P2: fewer than 3 uncensored, learned alpha values - not testable yet.
```

P3 (by disorder type, median L*/L_train):
```
disorder
none    inf
```

Fixed-point heuristic at L_train (rel_step < 0.01, or cos_prev > 0.999 when rel_step is absent): runs whose L* extension may be explained by convergence alone:
[]

Jacobian norms at L_train (mean over seeds; unconverged or unrecorded power iterations: 0):
```
                block_jac_norm  loop_jac_norm
disorder alpha                               
none     0.5             0.543          1.157
         1.0             0.620          1.317
```

Verdicts must be filled in by hand in SUMMARY.md after checking seeds.