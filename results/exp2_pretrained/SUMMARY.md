# Experiment 2: loop extrapolation of released looped LMs (2026-11-12)

Question: when a *trained* looped language model is iterated beyond the depth
it was trained with, does its output heat up (T-1), relax to a fixed point,
or neither? Experiment 1 could not answer this because the small synthetic
testbed never collapsed. Here two released models are iterated step by step
with an anytime readout, no training, on an M4 (MPS, bf16).

## Setup

| | Huginn-0125 | Ouro-1.4B |
|---|---|---|
| params | 3.5B (prelude 2 / core 4 / coda 2 layers, d=5280) | 1.4B (24 layers, d=2048) |
| recurrence | core block, random init state, input re-injected every step via Linear(cat[x,e]) | whole 24-layer stack, no input injection, RMSNorm after each pass |
| training depth | random, mean 32 | fixed 4 (with early-exit gates) |
| iterated here | 1..128 (4x train) | 1..64 (16x train) |
| data | WikiText-2 test, 16 fixed windows x 256 tokens (~4k scored tokens) | same |
| runtime | ~160 s / batch of 4 | ~64 s / batch of 4 |

Files: `huginn/`, `ouro/` (runs.csv, by_step.csv, AUTO_SUMMARY.md,
loop_curves.png, meta.json); `smoke/ouro/` is a 4-window check.
Collapse step L* = first step >= train depth with ppl 10% above the train-depth ppl.

## Results

| step (x train depth) | Huginn ppl | Huginn rel_step | Ouro ppl | Ouro entropy/logV | Ouro rel_step |
|---|---|---|---|---|---|
| 0.25 | 18.6 (8) | 0.24 | 146 (1) | 0.69 | - |
| 0.5 | 16.5 (16) | 0.055 | 26.2 (2) | 0.38 | 0.65 |
| **1** | **16.38 (32)** | 0.015 | **13.31 (4)** | 0.23 | 0.23 |
| 2 | 16.40 (64) | 0.013 | 14.7 (8) | 0.24 | 0.10 |
| 3 | 16.42 (96) | 0.013 | 18.0 (12) | 0.26 | 0.14 |
| 4 | 16.43 (128) | 0.013 | 27.3 (16) | 0.28 | 0.16 |
| 8 | - | - | 135 (32) | 0.40 | 0.12 |
| 16 | - | - | 879 (64) | 0.54 | 0.09 |

(number in parentheses = absolute recurrence step; rel_step = mean ‖h_k − h_{k−1}‖/‖h_k‖)

**Huginn: relaxation to a fixed point, no collapse.** ppl changes by 0.3%
between 32 and 128 steps (L* right-censored). rel_step falls roughly
geometrically (0.57 → 0.24 → 0.055 → 0.021 → 0.015) and then sits at 0.013,
i.e. the loop map is a contraction near the state it reaches, and the
residual 0.013 is a noise floor (bf16 on MPS), not continuing motion. Output
entropy fraction and effective rank are flat from step 16 on. All four
batches behave identically (per-batch ppl ratio 128/32 = 1.002-1.005).

**Ouro: heating beyond training depth.** Best ppl is exactly at the trained
depth 4; it is within 10% up to 8 steps, crosses +10% at 12 (L* = 12, 3x
train depth), and then rises monotonically to 879 at 64 steps (66x worse).
Output entropy fraction rises from 0.23 to 0.54, i.e. the prediction flattens
toward uniform, while the token-state effective rank first *rises* (31 → 37
at steps 16-32) and only then falls. That is the heating signature of T-1
(loss of input information into a high-entropy state), not oversmoothing
(rank collapse first). rel_step never decays below ~0.1: the state keeps
moving at constant norm (RMSNorm fixes ‖h‖) and there is no fixed point.
All four batches collapse the same way (ppl at 64 steps: 464-1378).

## Interpretation for T-1

- The phenomenon T-1 is about (an extrapolated looped model heats) exists in
  a released 1.4B model, and its opposite (a stable fixed point) exists in a
  released 3.5B model. The small testbed showed neither, so pretrained models
  are the right place to study this.
- Two architectural differences are confounded between the models and
  cannot be separated with two data points: (i) Huginn re-injects the input
  every step, Ouro does not; (ii) Huginn was trained at random depths, Ouro at
  a fixed depth. Both plausibly produce a contraction, and (ii) alone is the
  usual explanation for depth extrapolation in the looped-LM literature.
- Huginn's rel_step curve is a clean relaxation measurement, which is what
  option (b) (reformulate T-1 as fixed-point stability / relaxation speed)
  needs. Ouro gives the heating side of the same measurement.

## Caveats

- ~4k scored tokens per model, one data source, one seed; the effect sizes
  (66x ppl, 0.3% ppl) dwarf the sampling noise, but the +10% threshold step
  for Ouro (12) is coarse because steps 9-11 were not evaluated.
- bf16 on MPS; Huginn's state was initialized with seed 0 (the model uses a
  random initial state by design).
- Ouro's `total_ut_steps` was overridden to the iteration count; its early-exit
  gates were ignored (full-depth readout at every step).
- Huginn's trained depth is a distribution with mean 32; 32 is used as
  "train depth". Its curve is flat from 16 on, so this choice does not matter.

## Suggested next step (inference-only, same pipeline)

A damped update h ← (1−β) h + β f(h) for Ouro, with β < 1, is the
inference-time analog of lowering the drive frequency in T-1. The Floquet
prediction is that L* grows (super-linearly) as β shrinks; the null
prediction is that quality at the trained depth simply degrades. This is a
few lines in `OuroAdapter.iterate` and needs no training. The same hook gives
the block Jacobian spectral norm at the trained-depth state for both models
(expected: < 1 for Huginn, ≥ 1 for Ouro), which is the fixed-point-stability
measurement of option (b).

## Status of the damped-recurrence test (2026-11-12): implemented, not yet run

Code: `--beta`, `--renorm`, `--check-native`, `--jacobian` in `run.py`, and
`analyze_beta.py` for the cross-beta fit. Tests: `tests/test_exp2_damping.py`
(weight-free). Nothing below has been executed yet.

Run order on the Mac:

```bash
# 0) the manual Ouro loop must reproduce Ouro's own loop at beta = 1
python -m experiments.exp2_pretrained.run --model ouro --check-native
# 1) sweep (about 1x, 2x, 4x, 8x the beta=1 runtime; beta=0.125 is ~35 min)
for b in 1 0.5 0.25 0.125; do
  python -m experiments.exp2_pretrained.run --model ouro --beta $b --jacobian
done
python -m experiments.exp2_pretrained.analyze_beta --dirs results/exp2_pretrained/ouro_beta*
# 2) Jacobian of the contracting model for comparison
python -m experiments.exp2_pretrained.run --model huginn --beta 1 --max-mult 2 --jacobian
```

Design choices:
- One step advances time by beta, so the depth matched to training is
  train_steps / beta (16 for beta = 0.25). Steps are evaluated at multiples of
  that depth, up to 16x. L* is measured from the matched depth.
- `renorm=match` (default for Ouro) rescales the mixed state to the RMS of
  F(h), because Ouro normalizes after every pass and its layers expect that scale.
  `--renorm none` is the control.
- Verdict rule (`analyze_beta.py`): fit log L* against log(1/beta) (power p) and
  1/beta (exponential). p ~ 1 = trivial time rescaling (null). p > 1 with the
  exponential preferred by AIC = Floquet-like. Also check whether the best ppl
  itself degrades as beta shrinks (damping breaks the trained map).
- The Jacobian is sigma_max of the undamped one-pass map dF/dh at the
  matched-depth state, 1 sequence, power iteration. It is a norm, not the
  spectral radius. If the double backward fails on MPS, the error is written to
  jacobian.json and the sweep continues.
- Behavior change: with `--beta 1` Ouro now uses the manual loop. The earlier
  results in `ouro/` used Ouro's own loop; reproduce them with `--native`.
