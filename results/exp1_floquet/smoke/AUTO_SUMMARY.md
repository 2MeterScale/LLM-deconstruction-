# Exp1 auto-summary (smoke)

Runs: 4, censored (no collapse up to max loop): 3

Runs whose acc at L_train < 0.9 did not learn the task; their L* is not meaningful:
['none_a0.25_e0.0_s0', 'none_a1.0_e0.0_s0', 'spatial_a1.0_e1.0_s0', 'temporal_quenched_a1.0_e0.1_s0']

```
P1 (interior optimum in eps):
  spatial: <3 eps values
  temporal_quenched: <3 eps values

P2: fewer than 3 uncensored, learned alpha values - not testable yet.
```

P3 (by disorder type, median L*/L_train):
```
disorder
none                 inf
spatial              4.0
temporal_quenched    inf
```

Fixed-point heuristic at L_train (rel_step < 0.01, or cos_prev > 0.999 when rel_step is absent): runs whose L* extension may be explained by convergence alone:
[]

Jacobian norms at L_train (mean over seeds; unconverged power iterations: 4):
```
                         block_jac_norm  loop_jac_norm
disorder          alpha                               
none              0.25            4.848          2.031
                  1.00            2.833          3.376
spatial           1.00            1.392          2.118
temporal_quenched 1.00            2.326          3.058
```

Verdicts must be filled in by hand in SUMMARY.md after checking seeds.