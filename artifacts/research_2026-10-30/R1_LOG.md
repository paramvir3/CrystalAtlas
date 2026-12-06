# R1 — CFM target-variance reduction by gauge-aligned minibatch OT coupling

> Cluster account names and paths in this log are replaced by placeholders (2026-12-06):
> `<user>` the account, `<project>` the project folder, `<project-dir>` and `<cluster-root>`
> its paths, `<shared-tree>` the shared read-only environment, `<home>` the home directory.
> Host names are kept.

Date: 2026-10-30, amended 2026-11-10. Host: tcm-pc38 (RTX 5060 Ti). Status: **closed,
prediction falsified** (aligned E1 seed 0, 2026-11-10; see Results). The lever is dropped
as a fix for the E1 z-marginal. The coupling stays in the code as an opt-in.

## Hypothesis
The learned endpoint accuracy of the geometry flow is limited by the conditional
variance of the CFM target velocity (F10 loss decomposition: > 99 % of the loss is
irreducible target variance; z-marginal TV scales as N^-0.54 with the number of path
samples; E1 fails A-F10L at 0.093–0.095 against 0.08). A coupling that reduces that
variance without changing either endpoint marginal should lower the TV at a fixed
budget.

## Construction (Proposition 2.9d)
`coupling="gauge-ot-v1"` in `geometry_cfm_objective_batch`: for each record draw K = 8
uniform residual actions; cost of (base i, record j, action k) =
d_z(z0_i, z1_j) in the chart-origin pullback metric + d_eta(gamma_k^-1 eta0_i, eta1_j)
with the half-open lift in the reference translation-quotient metric divided by N;
minibatch assignment (Hungarian) on min_k cost; the path is built from the unpushed base
and pushed by the chosen action, so it starts at the drawn base and ends at gamma eta1.
Both marginals are preserved exactly (Proposition 2.9d); legacy draws are bitwise
unchanged under `coupling="independent"` (`tests/test_gauge_ot_coupling.py`).

## Prediction and falsifier
Toy E1 (Pa-3 8c, sigma_z = 0.2), the A-F10L model options and budget (30 000 x 256,
seed 0): the aligned coupling gives z-marginal TV < 0.08 while the same-code
independent baseline stays near 0.093–0.095. If the aligned TV is not lower than the
baseline by more than the Monte Carlo SE (0.0055), the hypothesis that coupling variance
limits E1 is rejected for this toy and the lever is dropped.

## Runs
- `~/crystalatlas-gpu-20261025/r1/E1_gauge-ot-v1_seed0.{json,log}`
- `~/crystalatlas-gpu-20261025/r1/E1_independent_seed0.{json,log}` (same code baseline)

## Baselines measured (independent coupling, same code, 30 000 x 256, float32, CUDA)
| seed | z-marginal TV | verdict against 0.08 |
|---|---|---|
| 0 | 0.0947 | FAIL |
| 1 | 0.0930 | FAIL |

Oracle control z-TV 0.0048; Monte Carlo SE 0.0055. Files:
`~/crystalatlas-gpu-20261025/r1/E1_independent_seed{0,1}.{json,log}`.

The aligned runs started on 2026-10-30 (`E1_gauge-ot-v1_seed{0,1}.log`,
`E2_gauge-ot-v1_seed0.log`) were ended from an interactive session on the account before
their first seed finished. Those logs contain the header only. **No aligned-coupling
result has been observed at the time of this amendment.**

## Amendment 2026-11-10 (made before any aligned result was observed)
Three changes to the construction; the prediction and the falsifier above are unchanged.

1. **Assignment within one cover.** The geometry field is conditioned on the cover, so
   the base marginal has to be preserved for each cover separately. The first
   implementation assigned over the whole batch. A cross-cover assignment keeps the batch
   base marginal but biases each cover's base marginal (counterexample on the 1-D torus:
   record 1 with trivial group, record 2 with group {e, eta -> -eta}; the full-batch rule
   gives P(gamma* = s) = 3/4 for record 2). The batch is now partitioned into blocks of
   equal cover and the Hungarian assignment runs inside each block. E1 and E2 have a
   single cover, so their runs are one block and are unaffected by this change.
2. **Exact quotient when the group table is small.** When the residual-action table of
   the cover has at most K rows, the K i.i.d. candidates are replaced by the whole table
   (every group element exactly once, Proposition 2.9d rule (ii)). The cost is then
   min over the whole residual group, with no candidate sampling noise and no random
   draw. E1 has a residual group of order 4 under `normalizer-v3`, so the E1 run uses 4
   candidates per record (the exact quotient cost), not 8 i.i.d. draws. Larger tables
   keep K i.i.d. uniform candidates (rule (i)).
3. **Batched candidate sampling.** Residual actions are coded by digits
   (`ResidualActionTable`: Fisher-Yates digits per identical-orbit group, one bit per
   free P-1 row under `relabel-v1`, one index per orbit gauge and one normalizer index
   under `normalizer-v2/v3`). Uniform digits give the same law as the legacy sampler.
   Profile before the change, E1 batch 256: aligned 0.756 s/step against independent
   0.207 s/step, with 2048 Python-level action draws per step.

Proposition 2.9d was restated accordingly (fixed cover, rules (i) and (ii), any
measurable cost, null tie sets for rule (ii), marginals at a uniformly chosen batch
position). `coupling="independent"` stays bitwise equal to the pre-edit source (losses,
path states, velocities and generator state; relabel-v1, mixed-cover, normalizer-v2 and
normalizer-v3 cases).

Consequence for real data, recorded in advance: with one record per cover in a batch
every block has size 1, so only the gauge alignment acts and the assignment gain is
absent. Any MP-20 benefit of this lever comes from the residual-group alignment alone.

## Runs after the amendment
- `~/crystalatlas-gpu-20261025/r1/E1_gauge-ot-v1_exact_seed{0,1,2}.{json,log}`

## Results (2026-11-10)
E1, 30 000 steps x batch 256, float32, CUDA, 32 768 endpoint draws. Monte Carlo SE 0.0055.
The aligned run used the exact quotient (residual table of 4 rows, `exact_quotient: true`).

| coupling | seed | mean loss, last 1000 steps | z-marginal TV | rel. error E z | rel. error E z^2 | worst Fourier error | verdict |
|---|---|---|---|---|---|---|---|
| independent | 0 | 9.490 | 0.0947 | 0.0219 | 0.0036 | 0.0103 | FAIL (TV) |
| independent | 1 | 9.471 | 0.0930 | 0.0420 | 0.0183 | 0.0070 | FAIL (TV, mean) |
| gauge-ot-v1 | 0 | 0.0485 | 0.0997 | 0.0524 | 0.0158 | 0.0069 | FAIL (TV, mean) |
| exact oracle control | n/a | n/a | 0.0048 | 0.0110 | 0.0001 | 0.0069 | PASS |

Thresholds: z-TV 0.08, moments 0.03, Fourier 0.025. File:
`~/crystalatlas-gpu-20261025/r1/E1_gauge-ot-v1_exact_seed0.{json,log}` (training 3678.8 s).

**Verdict against the registered prediction.** The prediction (aligned z-TV < 0.08) failed.
The falsifier fired: the aligned z-TV is not lower than the baseline at all (0.0997 against
0.0947 and 0.0930, a difference of about one Monte Carlo SE in the wrong direction). By
the rule fixed before the run, the hypothesis that the coupling variance limits the E1
z-marginal at this budget is rejected for this toy and the lever is dropped. Seeds 1 and 2
and the aligned E2 run are not run: the seed-to-seed spread of the baseline is 0.0017, and
reaching 0.08 would need a seed effect of 0.02. E1 stays FAILED under A-F10L.

**What the run does establish.**
1. The coupling does what Proposition 2.9d says. The per-sample CFM loss fell from 9.49
   to 0.0485, a factor of 196, and the torus marginal stayed at the oracle-control level
   (worst Fourier error 0.0069, equal to the control), so the endpoint marginal in eta is
   preserved in practice as well as in the proof.
2. Removing almost all conditional target variance did not improve the z endpoint. The
   attribution of the E1 z under-fit to the gradient signal-to-noise of the target
   variance (F10 loss decomposition of 2026-10-25, quoted as an explanation in A-F10L) is
   therefore not supported by this intervention. The approved amendment's protocol and
   thresholds do not depend on that explanation and are untouched.

**What the run cannot decide.** The two couplings regress on different fields. The E1 data
law in z is a mixture of three components (centres -0.5, 0.3, 1.0, sigma_z = 0.2). Under
the independent coupling the exact lattice velocity is smooth at early times and steep
between components only as t -> 1; under an assignment coupling the field is steep
between the base regions sent to different components at every t. A loss value under one
coupling is not a fit quality under the other. The result says that noise removal at a
fixed budget did not help; it does not say whether noise or the steepness of the
late-time lattice velocity limits the independent-coupling fit. The earlier measurement
(lattice rho_v about 0.11 at t = 0.9, held-out E1, 2026-10-26) is consistent with a
late-time lattice error under either reading.

**Open, not run.** Levers that address a late-time lattice error directly: the time
sampling density (more mass near t = 1), an endpoint (x1) parametrization of the lattice
head, and an exponential moving average of the weights in `train_on_toy`. Each would need
its own registered prediction on a fresh toy, because E1 and E2 are no longer held out.
Relevance for real data is limited: with composition and cover fixed, the lattice law of
MP-20 is almost always one component, and the certified matcher is volume-normalized.

---

# R2 — Exact model likelihood for candidate ranking (no energy model)

Date: 2026-10-30. Status: implemented and certified on the exact oracle.

`flow.log_density_transport` integrates the learned ODE backward from t = 1 with the
divergence of the field (exact trace or Hutchinson) on R^{d_z} x the flat torus;
`LearnedCrystalGenerator.geometry_log_density` returns log rho_{theta, alpha}(q_1) =
log rho_0(q_0) - int div v (Proposition 2.9e). Certificate: run on the exact Fourier
oracle's own velocity field, the transport reproduces `oracle.log_density(1, q_1)` to
2e-3 on both F10 toys (192 RK4 steps), and the Hutchinson estimator is unbiased
(`tests/test_flow_log_density.py`). `rank_samples` combines the exact selector
log-probability of the cover with the geometry log density; cross-dimension
comparisons are flagged, not hidden. Next: measure on MP-20 (R3) whether likelihood
ranking raises CSP match@1 over random candidate choice at a fixed candidate budget.

---

# R3 — First real-data training under the v7 policy (toward MP-20 numbers)

Date: 2026-10-30. Status: compile running on tcm-pc10; training runner smoke-tested.

Facts that reshaped the plan: the v6 research pilot store (2026-10-12) accepted 193/512
records (37.7 %): 143 ranking-bin-boundary rejections (a numerical guard, not physics),
88 symmetry-window instabilities at symprec 1e-5, 65 lattice-fidelity rejections. The
B1/B2 remediation's v7 policy (tau = 1e-4 A for classification and idealization,
scale-relative ranking quantum 1e-9, quantization-equivalent orbit merging, primitive
bound 20/80) accepted 431/512 in the S2 study, and the Loewner chart has since addressed
most of the remaining chart-domain rejections.

Steps:
1. `scripts/compile_mp20_research_v7.py`: same reviewed source declaration, bundle and
   catalogue certification as the pilot (512 records, research training use approved
   2026-10-12/17), v7 policy, STRUCTURE deduplication, four split views; destination
   `data/research-pilots/mp20-512-v7-20261030` on the shared home. Builder fingerprint
   recorded, not pinned.
2. `scripts/train_research_v7.py`: factor-first training (composition, cover, geometry)
   on every training record of the composition-disjoint split, checkpoints and
   train/validation losses after each phase, then composition-conditioned CSP on the
   frozen test partition with the certified physical matcher: match@1, match@K and
   match@1 under the exact likelihood ranking (R2). Smoke-tested end to end on the v6
   store (6 records, 1 epoch per phase, 2 candidates, CPU).
3. Full-corpus (45,229 rows) training needs the source-rights declaration generalized
   beyond the 512 pilot (owner decision) and a bundle for all rows.

Caveat recorded in advance: a few-hundred-record corpus gives a learning signal and a
small-sample CSP rate, not a benchmark number.

## R3 compile result (2026-10-30, tcm-pc10, 1824 s)
v7 policy with the default Loewner chart: **504 of 512 accepted**, 8 rejected
(4 symmetry-window instabilities, 2 primitive-ranking resource limits, 1 identity-cell
guard, 1 torus-cell guard), 0 duplicate aliases. Splits (all four views): 404 train /
50 validation / 50 test. Receipt: `mp20-512-v7-compilation.json` (builder fingerprint
f1f9d1ee…6e5c). Training run 1 launched on pc10: `research-medium` profile, epochs
30/30/120, batch 16, composition-disjoint split, CSP test with 20 candidates per
composition (`~/crystalatlas-gpu-20261025/r3/v7_medium_run1/`).

## R3 training run 1 outcome (partial)
Run 1 was ended on 2026-10-30 together with the R1 jobs (interactive session on the
account; no crash or out-of-memory evidence in the logs). It completed the composition
phase (train NLL 23.78 to 7.74, validation NLL 23.0 to 22.4: the composition factor
memorises 404 training compositions and does not generalise to disjoint ones at this
corpus size, as expected for a composition-disjoint split) and one cover epoch. No
geometry training and no CSP number exist from run 1. Throughput on the shared pc10 GPU
was about 5.5 minutes per composition epoch, which is the first thing to profile before
run 2. From 2026-11-10 the owner restricts GPU use to tcm-pc38.

## R3 run 2 outcome (2026-11-10, tcm-pc38, default options)
Baseline with no opt-in mechanism, from the frozen code snapshot
`r3/v7_medium_run2_code` (sha256 of the sorted per-file sha256 list
`3747bf1d758224d52e79cfd9c05709d560002dca418ceead4a600d9afd8ca0e4`). Settings:
`research-medium`, domain v7, composition-disjoint split (404 / 50 / 50), mixed
batches of 16, epochs 20 / 150 / 1000, AdamW at 2e-4 for every factor (constant, no
schedule), EMA 0.999, validation every 5 / 5 / 25 epochs, selection of the evaluated
candidate (raw or EMA) with the lowest validation loss, seed 20261030. Wall time
9428 s, 30 400 optimizer steps. Output `r3/v7_medium_run2/`.

Phase-end evaluations (`result.json`; the CFM regression there uses one fixed draw):

| state | train comp. NLL | val. comp. NLL | train cover NLL | val. cover NLL | train CFM | val. CFM |
|---|---|---|---|---|---|---|
| baseline | 23.777 | 23.006 | 11.165 | 9.952 | 15.756 | 18.186 |
| after composition | 15.200 | 16.691 | 11.165 | 9.952 | 15.756 | 18.186 |
| after cover | 15.200 | 16.691 | 6.341 | 7.526 | 15.756 | 18.186 |
| after geometry | 15.200 | 16.691 | 6.341 | 7.526 | 8.314 | 12.028 |

Selected candidates: composition phase epoch 15 of 20 (raw); cover phase epoch 15 of
150 (raw, 7.526; the EMA minimum is 7.582 at epoch 50); geometry phase epoch 150 of
1000 (EMA, 9.523 as the mean of the four fixed validation draws). Checkpoint
`after-geometry.pt`, sha256
`119e249ac6cb54d7cd20ae861c364088c99980e97298765fee4fc8dbd84ba756`.

Every factor overfits the 404-structure corpus. Cover: validation NLL rises from its
minimum 7.526 to 13.217 (raw) at epoch 150 while the training NLL falls to 3.297.
Geometry: the four-draw validation CFM regression falls to 9.523 at phase epoch 150 and
then rises monotonically to 12.399 (EMA) and 12.877 (raw) at epoch 1000, while the
training loss falls from about 9.5 to about 7.5. Early stopping on the validation
partition is therefore doing real work in all three phases, and 850 of the 1000
geometry epochs were spent past the optimum.

Estimator note. The phase-end validation CFM (12.028) and the selection value (9.523)
are estimates for the same restored weights with different draws (one draw against
the mean of four), so they are not comparable with each other. The check that the
restored weights reproduce both numbers is `scripts/diagnose_cfm_draws_v7.py`.

Result (`r3/v7_medium_run2_cfm_draws_after-geometry.json`, 12 draws on the validation
view, runner's own `evaluate_losses`): the phase-end call returns
12.027618191801011 / 16.690729522705077 / 7.525781865119934 (CFM, composition, cover),
bit-identical to `after-geometry-evaluation.json`, and the four-draw geometry call
returns 9.523490031719776, bit-identical to the selected value. The checkpoint
therefore holds the selected weights (phase epoch 150, EMA). Per-draw values:
12.028, 8.355, 8.480, 9.232, 8.836, 8.892, 9.232, 12.158, 8.111, 9.966, 9.115, 8.512;
mean 9.410, standard deviation between draws 1.346, standard error of the 12-draw
mean 0.389 (time and base draws on the 50 fixed records; not the sampling error of
the partition). A one-draw validation CFM thus carries an error of about 1.3 and
must not be compared across estimators; comparisons between epochs of one run use
common draws and are far tighter than this. Follow-up for the runner: report the
phase-end CFM with the selection's draws and state the draw count in the JSON.

## R3 cover-selector factor decomposition (run 2, `after-cover`, 2026-11-10)
`scripts/diagnose_cover_factors_v7.py` splits the teacher-forced cover NLL of the chain
p(nu | c) p(G | c, nu) prod_r p(a_r | c, nu, G, a_<r) into its three terms and compares
each with the policy that is uniform on the exact legal action set of the same
decision. Raw NLLs of different partitions are not comparable, because their legal
action sets differ (uniform total 11.020 on train, 9.845 on validation, 11.066 on
test); the comparable quantity is the gain over that uniform policy, in nats per
structure:

| factor | train NLL | val. NLL | test NLL | train gain | val. gain | test gain |
|---|---|---|---|---|---|---|
| nu | 0.990 | 2.116 | 1.636 | 1.086 | -0.014 | 0.564 |
| space group | 2.325 | 2.381 | 2.627 | 1.868 | 1.711 | 1.679 |
| rows | 3.026 | 3.029 | 3.282 | 1.724 | 0.622 | 1.277 |
| total | 6.341 | 7.526 | 7.546 | 4.679 | 2.319 | 3.520 |

Reading. The space-group factor transfers to unseen compositions (gain 1.87 on train,
1.71 and 1.68 held out). The nu factor and the row factor do not: nu keeps none of its
gain on validation and about half on test; rows keep about a third on validation and
three quarters on test. The two held-out partitions hold 50 records each and differ by
1.2 nats in total gain, so partition noise is of the same size as the effects of
interest; comparisons between model variants must be paired per record. Space-group
top-1 / top-5 / top-10 / top-20: train 0.36 / 0.67 / 0.85 / 0.97, validation
0.40 / 0.64 / 0.84 / 0.92, test 0.40 / 0.58 / 0.74 / 0.86. The untrained selector
(`after-composition`) sits at the uniform level (validation 9.952 against 9.845), and
the diagnostic reproduces the runner's cover NLL to 4e-9.

## Periodic-table element prior (opt-in, 2026-11-10)
`ModelConfig.element_embedding = "periodic-v1"` (runner option `periodic-elements`)
replaces the free per-element table e(Z) at four sites (the selector's composition
encoder and action encoder, the field's composition encoder and species embedding) by

    e(Z) = P[period(Z)] + G[column(Z)] + B[block(Z)],   e(0) = 0,

with exact integer coordinates of the 32-column long form: noble-gas boundaries
N = (2, 10, 18, 36, 54, 86, 118), period p with N_(p-1) < Z <= N_p, period length
L = N_p - N_(p-1), k = Z - N_(p-1), column = k if k = 1 or (k = 2 and L > 2), else
32 - L + k; block s for columns 1-2 and He, f for 3-16, d for 17-26, p for 27-32
(Lu and Lr are placed under Y; La-Yb and Ac-No are the f block). The 118 cells are
distinct, so e can still separate every pair of elements, but a statistic learned for
one element moves its whole period, column and block: 7 + 32 + 4 = 43 trainable rows
per site instead of 118. Each table is initialised N(0, 1) scaled by 1/sqrt(3), so e(Z) has unit
variance per entry like the free table. The default `learned-v1` keeps the identical
constructor call, state-dict keys, initial values and configuration fingerprint
(`tests/test_periodic_elements.py`, 11 tests). The composition model's token embedding
is not changed.

Motivation: the nu and row factors above fail on unseen compositions, and with 404
training structures most elements occur in a handful of compositions, so a free
embedding gives an unseen composition nothing to interpolate from.

## Registered A/B: periodic prior on the cover selector (registered 2026-11-10, before any treatment run)
Arms: control `--options default`, treatment `--options periodic-elements`. Everything
else identical: `research-medium`, domain v7, composition split, mixed batches of 16,
`--epochs 1,60,1`, `--eval-every 1`, `--validation-draws 1`, `--select-best`,
`--ema-decay 0.999`, learning rates 2e-4, `--skip-csp`; seeds 20261030, 20261031,
20261032 (model initialisation and batch order; the split does not depend on the
seed). The cover phase is the measurement; one composition epoch and one geometry
epoch only satisfy the runner. Sixty cover epochs contain both minima of run 2 (raw at
epoch 15, EMA at epoch 50). Code: frozen snapshot `r3/v7_eval_20261110_code`
(sha256 of the sorted per-file sha256 list
`d8e24f700290f70a55fa13768c1899d841cefc1cc8cb7b92791d78f1f78ef885`). After each run the
factor diagnostic is run on its `after-cover` checkpoint for validation and test.

- P1 (primary, as planned): the best validation cover NLL (`selection-cover.json`,
  `selected.cover_nll`), averaged over the three seeds, is at least 0.5 nats lower in
  the treatment than in the control.
- P2 (not selection-biased): test cover NLL of the validation-selected checkpoint.
  For each of the 50 test records the difference treatment minus control is averaged
  over the three seeds; the prediction is a negative mean with magnitude above two
  standard errors over the 50 records.
- P3 (mechanism): the gain appears in the nu and row factors, not in the space-group
  factor.

Falsifier: P1 below 0.5 nats falsifies the registered size of the effect; a P2 interval
that contains zero means no evidence of a benefit. The option enters run 3 only if P1
and P2 both hold. Consistency check of the protocol: the control at seed 20261030 has
the same initial weights and cover batch order as run 2, and a frozen factor is not
changed by another factor's phase (run 2's cover NLL is bit-identical before and after
its composition phase), so its validation cover NLL at epochs 5, 10, 15, ... is
expected to reproduce run 2 (7.733, 7.608, 7.526, ...); a mismatch would reveal a
dependence of the cover phase on the length of the composition phase. Limits: three
seeds, 50 records per held-out partition, selector only (the field's use of the prior
is measured in a full run).

## A/B verdict: periodic prior on the cover selector (2026-11-10)
Six runs (two arms, three seeds) from the queue `r3/ab_periodic/`; analysis
`r3/ab_periodic_analysis.py`, output `r3/ab_periodic_analysis.txt`. Every run made 120
validation evaluations (60 cover epochs, raw and EMA), and every selected candidate is
the raw weights. The factor diagnostic's validation total reproduces the selected value
to 3e-8 in all six runs.

Consistency check: passed. The control at seed 20261030 gives validation cover NLL
7.732968893051147, 7.608347821235657, 7.525781865119934 at epochs 5, 10, 15,
bit-identical to run 2, so the cover phase does not depend on the length of the
composition phase. The same run's minimum is 7.408974 at epoch 9: run 2's five-epoch
evaluation grid missed a value 0.117 nats below its selection (7.526 at epoch 15). The
cover phase of a full run should evaluate every epoch.

| seed | control selected (epoch) | periodic selected (epoch) | difference |
|---|---|---|---|
| 20261030 | 7.408974 (9) | 7.102504 (17) | -0.306470 |
| 20261031 | 7.252371 (10) | 7.132487 (12) | -0.119884 |
| 20261032 | 7.322977 (12) | 6.945113 (20) | -0.377864 |
| mean | 7.328107 | 7.060035 | -0.268073 |

- P1: **fails.** The mean selected validation cover NLL is 0.268 nats lower in the
  treatment; the registered size was at least 0.5 nats.
- P2: **holds.** Test cover NLL of the validation-selected checkpoints, per-record
  difference treatment minus control averaged over seeds, 50 records: control 7.5666,
  periodic 7.3214, difference -0.2453, standard error 0.1019 (ratio -2.41); per seed
  -0.2579, -0.2146, -0.2634.
- P3: the direction holds; only the row factor is resolved. Test differences: space
  group +0.0324 (standard error 0.0434), nu -0.1293 (0.0746, ratio -1.73), rows -0.1484
  (0.0528, ratio -2.81). Validation: space group -0.0166 (0.0311), nu -0.1584 (0.0829),
  rows -0.0931 (0.0674), total -0.2681 (0.1126, ratio -2.38).
- Test ranks, mean over seeds, control then periodic: space-group top-1 0.413 / 0.407,
  top-5 0.593 / 0.607; nu top-1 0.247 / 0.293; all rows maximal 0.353 / 0.400; mean row
  errors 1.200 / 1.160.

Verdict by the registered rule: the registered effect size is falsified, so the option
does not enter run 3 automatically. What the data support: a gain of about 0.25 nats
per structure with the same sign in all three seeds on both held-out partitions, about
half the registered size, located in the nu and row factors and absent in the
space-group factor. Including it in run 3 regardless is an owner decision. Limits as
registered: three seeds, 50 records per partition, selector only.

## R3 CSP measurement: run 2 `after-geometry`, reduced-formula track (2026-11-10)
Protocol `scripts/csp_evaluation_v7.py` (schema v2 for this measurement), driver
`scripts/evaluate_csp_research_v7.py`, frozen snapshot `r3/v7_eval_20261110_code`
(code fingerprint `5e705eb3e416751a6d5b3ca43e8604ccc121631cc6dd060821ad257f5dc7f31a`),
checkpoint sha256 `119e249a...ba756`, protocol seed 20261530 (run seed + 500), 20
attempts for each of the 50 test compositions, bucket sampler, float32, CUDA,
torch 2.12.0+cu130. Every quantity is read from the same 20 attempts; no selection rule
reads the target; no energy model, relaxation or filter; every attempt stays in every
denominator. Output `r3/v7_medium_run2_csp_after-geometry_reduced-formula.json`.

| quantity | count | rate | Wilson 95 % |
|---|---|---|---|
| match@1 (first attempt) | 3 / 50 | 0.06 | 0.021 to 0.162 |
| match, MAP selection (R2 likelihood) | 8 / 50 | 0.16 | 0.083 to 0.285 |
| match, consensus selection | 8 / 50 | 0.16 | 0.083 to 0.285 |
| match@20 (any attempt) | 13 / 50 | 0.26 | 0.159 to 0.396 |
| target cover table sampled at least once | 10 / 50 | 0.20 | 0.112 to 0.330 |
| match given the target's table (attempts) | 43 / 44 | 0.977 | 0.882 to 0.996 |

Match per attempt 0.081 (standard error over cases 0.026); valid fraction 0.994 (valid
= decoded and readable by the matcher, see the next section); mean number of distinct
cover tables among 20 attempts 16.48; one target whose three atom counts (record, cover,
matcher payload) disagree. Mean RMS of the matched selections, in units of the cube root
of the volume per atom: first attempt 0.102, MAP 0.0046, consensus 0.0154, best of 20
0.0505.

Reading. (i) Selection (the R2 question). Both target-blind rules select a match in 8
of the 13 cases that contain one (7 cases in common, one each alone). The paired
comparison with a uniformly chosen attempt, per case "selected attempt matches" minus
"fraction of the 20 attempts that match", has mean +0.079 with standard error 0.032
for the MAP rule (ratio 2.46) and +0.079 with standard error 0.032 for consensus
(ratio 2.51). The likelihood ranking therefore beats random choice by about 2.5
standard errors on 50 cases; the unpaired Wilson intervals of 0.06 and 0.16 still
overlap. The consensus rule, which needs no density, does as well. (ii) Geometry is
not the limit where it can be tested: when an attempt has the target's cover table, it
matches in 43 of 44 attempts. (iii) The selector is the limit: the target's table is
sampled in 10 of 50 cases, and 20 attempts spread over 16.5 distinct tables on average.
The table statistic is a lower bound on the selector's useful mass, because 38 of the
81 matching attempts use another table (a different description of the same
structure); 13 cases match and 10 sample the target's table. (iv) The numbers are a
small-corpus research measurement (404 training structures), not a benchmark value.

Cost: wall 9204 s. Sampling 5522 s (mean 110.4 s per case, median 108.5, maximum 235.3),
MAP likelihood 3562 s (mean 71.2, median 12.7, maximum 1544.8), consensus 103 s,
matching 16.5 s. Profile of one request of 8 attempts (`r3/profile_csp_sample_after-cover.log`):
6 topology buckets, 6 RK4 solves of 64 steps, 52.3 s of 59.9 s; the warm repeat costs
54.3 s. The sampler pays one solve per distinct cover table, and the selector produces
almost one table per attempt; that is the motivation of the fused sampler below.

A smoke of the harness (2 cases, 4 attempts, `after-cover` weights, both tracks,
`r3/v7_medium_run2_csp_smoke_after-cover.json`) preceded this run; it tests the
plumbing and carries no statistical content.

## Primitive-count track: encoder failure, diagnosis, harness schema v3 (2026-11-10)
The primitive-count track of the same measurement stopped at case index 16 with
`InvariantViolation: certified translation quotient did not form complete primitive
fibres`, raised by the matcher's encoder on a generated candidate. Reproduction:
`r3/diagnose_csp_encode.py`, outputs `r3/diagnose_csp_encode_case16.{json,log}`.

Case: record `8733cd61...6ea2`, composition H2 O2 Ni, target P1 with nu = 4 (20 atoms),
request seed 1209838612. Attempt 2 is an I4mm cover with nu = 8 and 20 primitive atoms
(orbits 8c O, 8d H, 8d H, 8d O, 8d Ni). Four of its hydrogen sites lie on the same
point (0, 0, 0.956105): pair distances 2.76e-8 and 3.90e-8 angstrom. One 8d orbit has
collapsed onto the 2a axis; its free parameter is about 2.6e-9 in fractional units.
The decoder accepts the motif, because its collision tolerance is 1e-8 angstrom
(`collision_atol_angstrom`) and its symmetry tolerance 1e-10. The matcher reduces to a
primitive cell at 0.01 angstrom, finds a same-species cluster of four sites where the
translation index is one, and reports that the cluster is not a translation fibre. The
matcher is right to refuse; the defect is in the candidate. None of the 20 attempts of
this case has the target's table, and 9 of the 20 have a pair closer than 0.5 angstrom
(closest pairs 0.401, 0.200, 0.000, 0.091, 0.490, 0.500, 0.140, 0.123, 0.393 angstrom
for attempts 0, 1, 2, 3, 7, 9, 13, 15, 19).

Consequence for the reported numbers: `valid_fraction` 0.994 says "decoded and readable
by the matcher". It is not the structural validity of the literature (shortest
interatomic distance above 0.5 angstrom, the CDVAE criterion). That statistic was not
measured by schema v2.

Harness schema v3 (`scripts/csp_evaluation_v7.py`, `tests/test_csp_evaluation_v7.py`,
9 tests; the certified matcher is unchanged):
- a decoded attempt that the encoder refuses is a miss with a cause:
  `evaluation/coincident-atoms` when two sites of one species lie within the matcher's
  0.01 angstrom reduction tolerance (checked with `periodic_pairs_within` after the
  refusal), `evaluation/encode` for a declared domain failure, and
  `evaluation/encode-invariant` with the kept message for any other invariant failure,
  so an encoder defect cannot hide behind the first label;
- every attempt records its shortest distance between two distinct atoms of the
  infinite crystal, images of one site included (`shortest_interatomic_distance`,
  tested against brute force on 20 random cells), and the summary reports
  `structurally_valid_fraction` at 0.5 angstrom next to `valid_fraction`, with
  `failed_stages` aggregated over the track.
A progress file of schema v2 cannot be resumed under v3 (header equality), so both
tracks are measured again under v3.

## Numerical finding: `torch.matrix_exp` for one matrix (2026-11-10, not fixed)
Found while testing the fused sampler against the bucket sampler on the legacy `ball-v1`
chart: a bucket of one crystal and the same crystal inside a larger batch gave lattice
metrics that differ by more than rounding. Check: `r3/matrix_exp_check.py`, output
`r3/matrix_exp_check.txt`, torch 2.12.0+cu130 on tcm-pc38, CPU and CUDA. The matrix is
a fixed symmetric 3 x 3 matrix scaled to a chosen 1-norm; the reference is the Taylor
series in float64 summed to 40 terms. The figures are relative 1-norm errors of the
first matrix of the call, from the CPU block of the output.

| 1-norm | float64, one matrix | float64, batch of two | float32, one matrix | float32, batch of two |
|---|---|---|---|---|
| 1e-3 | 2.031e-20 | 2.219e-16 | 4.050e-08 | 1.001e-07 |
| 1e-2 | 2.084e-14 | 2.203e-16 | 1.248e-08 | 2.238e-07 |
| 4e-2 | 2.078e-11 | 2.151e-16 | 2.939e-08 | 8.712e-08 |
| 4.9e-2 | 5.697e-11 | 4.296e-16 | 7.915e-08 | 1.258e-07 |
| 6e-2 | 2.141e-16 | 3.171e-16 | 4.802e-08 | 1.490e-07 |
| 0.5 | 1.656e-16 | 1.656e-16 | 4.699e-06 | 9.302e-08 |

A call with the shape (3, 3) and a call with the shape (1, 3, 3) give the same figures,
and a batch of three gives the figures of a batch of two. CUDA reproduces the four
anomalous one-matrix figures (float64 at 1e-2, 4e-2 and 4.9e-2, float32 at 0.5) to the
printed digits; entries at rounding level differ in the last place. In float64 the
one-matrix error grows as the
fifth power of the norm between 1e-2 and 4.9e-2 (ratios 997 and 2.74 against 4^5 = 1024
and 1.225^5 = 2.76) and returns to rounding at 6e-2. That is the signature of a
polynomial that is exact only to fourth order in that norm range. The cause inside
torch was not examined.

Scope in this package: `nn/bridge.py` calls `torch.matrix_exp` only in the `ball-v1`
chart (lines 491, 614, 1053), and the scientific manifest pins
`"matrix_exponential": "torch.matrix_exp"`. A `ball-v1` call that carries exactly one
crystal therefore carries a relative error in the exponential factor of its metric
that reaches 5.7e-11 in float64 on this grid, which is not small against
`symmetry_atol` = 1e-10. All R3 runs use the
`loewner-v2` chart, which does not call the matrix exponential, so no R3 number is
affected. The fused-sampler tests on `ball-v1` compare batches of at least two for this
reason. Not changed: replacing the pinned function changes the manifest of every
`ball-v1` checkpoint. Owner decision.

## Finding: the matcher fingerprint depends on the install path (2026-11-10, not fixed)
`diagnostics.matcher_callable_sha256` hashes `marshal.dumps(matcher.__code__)`. A
marshalled code object contains `co_filename`, so the value depends on the directory
the package is imported from. Evidence on tcm-pc38 with byte-identical
`physical_matching.py`, `geometry.py`, `periodic.py` and `lattice.py` (equal sha256):

| import path | `implementation_sha256` | `fingerprint` |
|---|---|---|
| `r3/v7_eval_20261110_code` | 016dc743ac450cbd... | 04725dfd90d26427... |
| `r3/v7_eval_20261110b_code` | 1f5dbbd2f3cfff0c... | 407b131aa9ee1ec9... |
| `repo3` | af54c7475ae1175d... | c9c3983a2d16ced3... |

The three matcher contracts are equal in every other field. Consequences: the
fingerprint proves "this file at this path", not "this matcher", so two machines or two
snapshots with the same matcher disagree, and a stored result cannot be bound to the
matcher across installs. It does detect every code change at a fixed path. The
comparison tool `r3/compare_csp_samplers.py` therefore compares the matcher contract
without these two fields and relies on the file hashes above. Not changed: a
path-independent rule (hash `co_code`, constants and names recursively, without
`co_filename` and line tables) changes every stored matcher fingerprint. Owner
decision.

## Fused geometry sampler `mixed-v1` (2026-11-10, opt-in; differing attempt explained 2026-11-12)
`LearnedCrystalGenerator(geometry_sampler="mixed-v1")`, default `bucket-v1`, harness flag
`--geometry-sampler`. All prepared attempts of a request are padded into one state and
integrated with one field read per RK4 stage, in chunks of ascending atom count; every
member draws its base point from its own generator as in the bucket path; a member
error is isolated by bisection and decided by the bucket path. Tests:
`tests/test_mixed_sampler.py` (local 127 passed, pc38 147 passed, in the combined
selection); fixture gaps to the bucket path 8.9e-16 (float64) and 4.8e-07 (float32).

Real checkpoint: run 2 `after-geometry`, reduced-formula, 50 cases of 20 attempts,
snapshot `r3/v7_eval_20261110b_code` (sha256 of the `LC_ALL=C` sorted per-file sha256
list of `src` and `scripts` without `__pycache__`:
`df84c8b93f5ac8a735762a0c1f6f4d48dbdf2ff0b39c02111eb379c8a497669e`), output
`r3/v7_medium_run2_csp3_after-geometry_reduced-formula_mixed-v1.json`, comparison
`r3/compare_csp_samplers.py`, replay `r3/repro_case_sampler_gap.{py,log}`.

- Every summary rate equals the bucket run: match@1 3/50, MAP 8/50, consensus 8/50,
  match@20 13/50, target table sampled 10/50, match given the target table 43/44.
  Match per attempt 0.082 against 0.081; decoded attempts 995 against 994.
- Two of 1000 attempts differ.
  - Record `8f6174bd`, attempt 3 (I-4, nu 2): latent gap 3.7e-08 in z, 0 in eta; the
    matcher says no for the bucket sample and yes for the fused one, RMS 0.4739 over
    4 sites. The matcher accepts a site only up to a normalized displacement 0.5, so
    this RMS requires every one of the four displacements to be at least 0.385. A
    decision boundary of the matcher lies between two latents 3.7e-08 apart; the site
    tolerance is the likely one. Which tolerance decides was not instrumented.
  - Record `1518540c`, attempt 10 (R-3m, nu 3, orbits 3b S, 9e Te, 6c Mg, 6c Mg):
    **not rounding.** Bucket eta (0.0, 0.6924124), z (-0.8383546, 2.0984399); fused eta
    (0.9694639, 0.6904806), z (-0.8404725, 2.1010380). The bucket sample fails decode
    with "parameter specializes Wyckoff row 6c below its multiplicity"; the fused one
    decodes (shortest distance 1.2466 angstrom). Each sampler reproduces its own value
    bit for bit on repeat. The other 19 attempts of the case agree within 2.4e-07 in z
    and 6.0e-08 in eta. The bucket value is exactly 0.0, the orbit-collapse pattern of
    the primitive-count case 16. Explained on 2026-11-12 by the step-by-step
    trajectories of both samplers (next section): both paths collapse onto the special
    position by step 18 and agree there to the float32 floor; they differ only in how
    rounding lets them leave an unstable equilibrium. It is a property of the learned
    field and of float32, not a defect of the fused path.
- Cost. Evaluation: sampling 5522.1 s to 947.0 s (mean 110.44 to 18.94 per case), wall
  9204 s to 3463 s; the bucket run shared the host with the A/B queue, so these two are
  not a clean comparison. Clean replay on the idle host: 86.81 and 85.54 s against 9.91
  and 9.85 s (record `1518540c`), 81.09 and 75.31 s against 9.99 and 9.97 s (record
  `8f6174bd`).
- Structural validity (schema v3, first measurement): 956 of 1000 attempts have their
  shortest distance above 0.5 angstrom (0.956, standard error over cases 0.0082); 995
  decode; 39 decoded attempts have a pair within 0.5 angstrom, smallest 0.0878; no
  matching attempt is among them.

Not done on 2026-11-10: primitive-count track under v3, profile of the remaining 10 to
30 s of fused sampling.

## Orbit collapse: measured mechanism (2026-11-12)
Diagnostic `r3/diagnose_orbit_collapse.py` (arithmetic-equal recording integrator, both
samplers from one loaded model, field scan along one intrinsic coordinate with all
other coordinates held on the recorded trajectory), analysis `r3/analyse_traj.py`,
dumps `r3/traj_1518540c.{bucket-v1,mixed-v1}.json`. Run 2 `after-geometry`, float32,
`ode_steps` 64, `ode_terminal_time` 1.0, snapshot `r3/v7_eval_20261110b_code`. The host
was shared with another user's job, so no timing is taken from these runs.

Case: record `1518540c`, request seed 1231800437, attempt 10: R-3m, nu 3, orbits 3b S,
9e Te, 6c Mg, 6c Mg. Coordinate 0 is the z parameter of the first 6c orbit, sites
(0, 0, z) and (0, 0, -z). At z = 0 the two sites coincide (the orbit specializes to 3a),
and z = 0 is also the wrap point 0 = 1 of the torus coordinate.

Facts.
- The base draws of all 20 attempts are bit-identical between the samplers (14 solves
  in the bucket path, 1 in the fused path). The other 19 attempts agree at every step
  within 2.4e-07 in z and 6.0e-08 in eta.
- Attempt 10 starts at z = 1.426356e-03. Both paths shrink it to 5.9e-05 at step 4,
  to 1e-06 at step 13 and to about 1e-08 at step 17, and hold it between 5e-09 and
  1.5e-08 until step 27. They agree to that floor.
- Bucket path: step 28 gives exactly 1.0 (a negative value of magnitude below 3e-08
  wrapped by `c - floor(c)` rounds to 1.0 in float32), step 29 gives exactly 0.0, and
  the coordinate stays 0.0 to the end. Its field at exactly 0.0 and 1.0 is exactly 0 at
  all 16 scanned steps, because the two coincident sites receive identical velocities.
  The decoder then reports the specialization.
- Fused path: step 28 gives 6.6e-10, then the value alternates between exactly 1.0 and
  exactly 0.0 until step 44. Its field at the special position is not exactly zero
  (magnitudes 4e-20 to 1.3e-18 at 10 of the 16 scanned steps). At step 45 the value is
  0.99999988, one float32 spacing below 1, and it then leaves: 0.99994, 0.99929, ...,
  0.96946 at step 64.
- The field along this coordinate, as a function of the offset d from the special
  position, is odd in d to float32 accuracy. It is linear for |d| up to 1e-05, bends
  between 1e-05 and 1e-04 and is saturated at 1e-03. Slope dv/dd at d = 1e-05 (scan
  on the bucket trajectory; the scan on the fused trajectory agrees to three digits):

  | t | 0 | 0.125 | 0.25 | 0.375 | 0.5 | 0.625 | 0.75 | 0.875 | 0.9375 | 1 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | slope | -105 | -167 | -146 | -15 | +120 | +373 | +690 | +791 | +822 | +568 |

  Speed at |d| = 1e-03: 0.021, 0.027, 0.022, 0.0076 toward the special position for
  t = 0, 0.125, 0.25, 0.375; 0.0065, 0.032, 0.063, 0.067, 0.038 away from it for
  t = 0.5, 0.625, 0.75, 0.875, 1.
- At d = 1e-08 the scanned velocity has the wrong sign against the local slope at
  several steps (for example +6.3e-07 against an expected -1.7e-06 at t = 0.125): the
  float32 field does not resolve offsets below about 3e-08.

Reading.
1. Until t of about 0.4 the special position attracts: outside a layer of width about
   1e-04 the coordinate drifts toward it at 0.02 to 0.03 per unit time, so a base draw
   within about 0.01 of it arrives in finite time; inside the layer it decays at a rate
   of 100 to 170. After t of about 0.4 the same point repels, with rates up to 822.
2. The layer is the smoothing length of the vector carriers.
   `nn/invariant_transformer.py` normalizes every pair carrier as
   v / sqrt(|v|^2 + epsilon) with `normalization_epsilon` = 1e-4, and the direct
   carrier is about 2 pi r for a pair at separation r in units of `reference_length` =
   1 angstrom. Two atoms 0.01 angstrom apart therefore still exchange a carrier of
   nearly unit length; the carrier changes sign across the coincidence within about
   0.0016 angstrom. The field is close to a step function of the orbit parameter at
   the special position.
3. The integrator does not resolve this. With h = 1/64 the attracting phase has slope
   times h between -1.6 and -2.6, inside the real-axis stability limit 2.785 of
   classical RK4 (slope 178), which is why the decay is geometric and not divergent.
   In the repelling phase slope times h reaches 12.8, where the RK4 growth factor per
   step is the quartic Taylor polynomial and far from the exponential.
4. Once the coordinate sits on the special position to float32 accuracy, its later
   path is decided by rounding, not by the field. The wrap `c - floor(c)` maps a
   negative offset of magnitude below 3e-08 to exactly 1.0 and the next step maps 1.0
   to exactly 0.0, so an offset on that side is erased at every step and the growth of
   the repelling phase cannot accumulate. Neither final state is the flow of the
   learned field from the drawn base point. In exact arithmetic the offset would stay
   nonzero and leave after the sign change.
5. Second case, same mechanism: primitive-count case 16, record `8733cd61`, attempt 2
   (I4mm, nu 8), dumps `r3/traj_8733cd61_pc.{bucket-v1,mixed-v1}.json`. Coordinate 1
   is x of an 8d hydrogen orbit (x, 0, z); x = 0 is the 2a axis and the wrap point. The
   base draw is 0.998530, an offset of -1.47e-03. Slopes at d = 1e-05: -71, -83, -71,
   -36, -3.7 at t = 0, 0.125, 0.25, 0.375, 0.5; +78, +157, +203, +238, +216, +105 at
   t = 0.625, 0.6875, 0.75, 0.8125, 0.875, 0.9375; -27 at t = 1. The coordinate
   reaches exactly 0.0 at step 15, sits near 1.4e-08 for steps 17 to 39, alternates
   between exactly 1.0 and 0.0 from step 40, and ends at 2.6e-09 in the bucket path
   (decoded, closest pair 2.76e-08 angstrom) and at exactly 0.0 in the fused path
   (decode failure). Here the samplers' roles are exchanged, which confirms that
   rounding decides, not the sampler. The other 19 attempts of this case agree between
   the samplers; all other coordinates of attempt 2 agree within 1.5e-08.
6. The run's `geometry/decode` failures (6 of 1000 attempts under the bucket sampler,
   5 under the fused one) include the first case. The messages of the others are not
   stored in the result files, so their cause is not asserted here.

Reference calculation (not a measurement). For a uniform base on the circle, geodesic
conditional paths and a target symmetric under d -> -d with modes at +-d1, the exact
marginal field is v(d, t) = (m - d) / (1 - t), where m is the mean of the target
inside the window of half-width (1 - t) / 2 around d (given d1, the point d_t is
uniform on that window, because wrap(d1 - d0) is uniform and independent of d1). Near
the midpoint both modes lie in the window until t = 1 - 2 d1, so m = 0 and
v = -d / (1 - t): a base offset d0 contracts to d0 (1 - t), reaches about 2 d1 d0 and
never zero, and then departs to its own mode. The symmetry assumption holds for the
learned field by construction: exchanging d and -d permutes the two sites, and the
field is permutation equivariant, so it is odd in d. Attraction to the special position
at early times is therefore a property of the flow-matching target on a symmetric orbit
coordinate, with rate 1 / (1 - t), which is 1 at t = 0 and 1 / (2 d1) when the modes
separate. What the learned field adds is the kink: a rate of 70 to 170 inside a layer
of 1e-04 and a nearly constant drift of 0.01 to 0.03 outside it, where the exact field
is proportional to d. That turns a bounded contraction into a collapse to the rounding
floor.

Consequences, none acted on yet.
- Sampler comparison: the two samplers agree to rounding wherever the trajectory is
  well conditioned. `mixed-v1` stays opt-in until the owner decides otherwise.
- Likelihood selection: the fused run selected this attempt as the MAP candidate of
  its cover class with `log_geometry` 20.21 against 2.99 and 2.78 for the other two
  members. A density integrated through a collapse is not a density of the sampled
  point. A target-blind reliability check of the backward integration is needed before
  the MAP rule can be trusted on such attempts.
- Model: `normalization_epsilon` sets a 0.0016 angstrom smoothing length. A length of
  the order of 0.1 angstrom would bound the field's slope near a coincidence by the
  integrator's limit. This changes the model and needs a registered A/B.

## R3 CSP measurement: run 2 `after-geometry`, primitive-count track (2026-11-12)
Same protocol and checkpoint as the reduced-formula measurement, harness schema v3,
fused sampler `mixed-v1`, snapshot `r3/v7_eval_20261110b_code` (code fingerprint
`a03cc984...590fb0`), 50 test compositions, 20 attempts, the request carries the
target's primitive atom count. Output
`r3/v7_medium_run2_csp3_after-geometry_primitive-count_mixed-v1.json`. The host was
shared with another user's job; no timing is taken from this run.

| quantity | count | rate | Wilson 95 % |
|---|---|---|---|
| match@1 (first attempt) | 6 / 50 | 0.12 | 0.056 to 0.238 |
| match, MAP selection | 10 / 50 | 0.20 | 0.112 to 0.330 |
| match, consensus selection | 10 / 50 | 0.20 | 0.112 to 0.330 |
| match@20 (any attempt) | 17 / 50 | 0.34 | 0.224 to 0.478 |
| target cover table sampled at least once | 16 / 50 | 0.32 | 0.208 to 0.458 |
| match given the target's table (attempts) | 60 / 67 | 0.896 | 0.800 to 0.948 |

Match per attempt 0.139 (standard error over cases 0.040). 993 of 1000 attempts
decode (7 `geometry/decode` failures, no encoder refusal); 959 have their shortest
distance above 0.5 angstrom (structural validity 0.959, standard error over cases
0.012); 34 decoded attempts have a pair within 0.5 angstrom, smallest 0.0914. No
matching attempt and no selected attempt is structurally invalid. Mean number of
distinct tables 14.0. 139 attempts match, 60 of them on the target's table. Mean RMS of
the matched selections: first 0.115, MAP 0.055, consensus 0.077, best of 20 0.090.

Reading. The atom-count condition raises every rate over the reduced-formula track
(match@20 13 to 17 of 50, target table sampled 10 to 16 of 50), as expected from a
smaller legal action set; the intervals of the two tracks overlap. Selection: MAP and
consensus each pick a match in 10 of the 17 cases that contain one (9 in common). The
paired gain over a uniformly chosen attempt is +0.061 for MAP (standard error 0.028,
ratio 2.21) and +0.061 for consensus (0.030, ratio 2.01); the first attempt gives
-0.019 (0.020). Geometry given the target's table is lower here (60 of 67) than on the
reduced-formula track (43 of 44); the two intervals overlap. The selector remains the
limit: the target's table is absent from 34 of 50 cases. The I4mm attempt that stopped
the schema-v2 run is a `geometry/decode` failure under the fused sampler (exact
collapse) and a decoded coincident structure under the bucket sampler; see "Orbit
collapse".

## Pair-carrier smoothing length (opt-in, 2026-11-12)
`ModelConfig.geometry_pair_carrier_smoothing_length = s` (runner option
`carrier-smoothing`, default value 0.2 angstrom, `carrier-smoothing=VALUE` for another)
multiplies every direct and reciprocal pair carrier of the dense backbone by

    sqrt((|m_1|^2 + epsilon) / (|m_1|^2 + (2 pi s)^2)),   m_1 = sin(2 pi delta) L / l_0,

where |m_1| = 2 pi rho and rho is the smooth periodic separation of the pair (rho = r
for r far below the cell, rho <= r always). The first direct carrier becomes exactly
m_1 / sqrt(|m_1|^2 + (2 pi s)^2), that is rho / sqrt(rho^2 + s^2) times its direction;
the cross-product carriers carry the factor squared; the lattice-frame carriers are
not pair carriers and are unchanged. The factor is a function of |m_1|^2 only, has no
parameter, is smooth at a coincidence (its argument is at least epsilon / (2 pi s)^2),
and keeps SO(3) and permutation equivariance. `None` (the default) keeps the legacy
carriers bit for bit, the state-dict keys and the configuration fingerprint.
`(2 pi s)^2 > epsilon` and s > 0 are required. Tests: `tests/test_pair_carrier_smoothing.py`
(19 tests), `tests/test_research_options_v7.py` (19 tests). Local regression selection
after the change (fused sampler, padded expansion and batching, member fallback, CSP
harness, runner options, configuration, backbone, radial features, periodic elements):
155 passed in 186 s.

Why this form. The exact marginal field is continuous at a pair coincidence: for two
identical atoms the relative velocity is odd in the separation and linear at zero (the
reference calculation above), and for two different atoms the direction of an
infinitesimal separation carries no information. A unit pair carrier with a nonzero
coefficient is a step at the coincidence. The legacy floor smooths that step over
0.0016 angstrom; s smooths it over a length below every physical distance and far
above the rounding and integrator scales. With a drift of 0.02 to 0.2 per unit time in
fractional units, as measured, the slope bound drift / (s / 2c) is 2 to 16 for
c = 8 angstrom, against the RK4 limit 178 at 64 steps.

Known property, not a defect: rho is at most |L| / 2 pi along an axis, so in a cell
shorter than about 2 pi s = 1.26 angstrom every pair carrier is damped. Such cells
occur only early in the flow from the lattice base, where every pair is closer than
any physical distance.

## Registered A/B: pair-carrier smoothing on the geometry field (registered 2026-11-12, before any treatment run)
Arms: control `--options default`, treatment `--options carrier-smoothing` (s = 0.2).
Everything else identical: `research-medium`, domain v7, composition split, mixed
batches of 16, `--epochs 1,1,250`, `--eval-every 1,1,25`, `--validation-draws 4`,
`--select-best`, `--ema-decay 0.999`, both learning rates 2e-4, `--skip-csp`,
`--cpu-threads 2`; seeds 20261030, 20261031, 20261032. The geometry phase is the
measurement; one composition epoch and one cover epoch only satisfy the runner. 250
geometry epochs contain run 2's minimum (EMA 9.523 at epoch 150; flat from 100 to 200).
Code: a new frozen snapshot, recorded with its hash when it is taken.

Evaluation: `scripts/diagnose_field_replay_v7.py`. The covers are drawn by the selector
of run 2 `after-geometry` under the stored protocol (seed 20261530, 50 test records, 20
attempts, reduced-formula track); each arm's selected `after-geometry` field integrates
the same covers from the same base draws (fused sampler, float32). The likelihood rule
is not evaluated. A second measurement integrates 20 draws of each record's own cover
(oracle cover). The hybrid of two checkpoints is a paired diagnostic, not a model.

Counts per arm and seed over the 1000 replayed attempts: N (no structure: ODE or
decode failure), S01 (decoded, shortest distance at most 0.01 angstrom), S5 (decoded,
at most 0.5). Collapse count C = N + S01; invalid count I = N + S5. Reference, run 2
under the fused sampler: N = 5, S01 = 0, S5 = 39, so C = 5 and I = 44.

- P1 (mechanism, primary): C summed over the three seeds is at most one quarter of the
  control's sum.
- P2 (validity): I is lower in the treatment; the per-record difference treatment
  minus control, averaged over the seeds, has a negative mean with magnitude above two
  standard errors over the 50 records.
- P3 (no harm): the per-record difference of the oracle-cover match fraction (20
  draws), averaged over the seeds, is not below minus two standard errors; the same
  for the replayed match fraction per attempt.
- P4 (field slope): for the two diagnosed coordinates (record `1518540c` attempt 10
  coordinate 0; primitive-count record `8733cd61` attempt 2 coordinate 1), scanned as
  above with the treatment field of seed 20261030 on its own trajectory, the largest
  |slope| at d = 1e-05 over the scanned steps is below 50. Control references: 822
  and 238.

Falsifiers and rule. P1 fails if the treatment keeps more than a quarter of the
collapses; P2 fails if the interval of the paired difference contains zero. The option
enters the research configuration of run 3 only if P1 and P2 hold and P3 shows no
harm. Futility stop: if at seed 20261030 the treatment has neither a lower C nor a
lower I than the control, the other seeds are not run and the verdict is "not
supported". Consistency check: the control at seed 20261030 is expected to reproduce
run 2's validation CFM at geometry epochs 25, 50, ... (10.349 raw at 25; 9.523 EMA at
150) if the geometry phase does not depend on the length of the earlier phases; then
its replay reproduces the stored fused CSP result attempt by attempt. Limits: one
value of s, 404 training structures, three seeds, covers of one selector, 50 records.

## Registered A/B: selector inputs and regularisation (registered 2026-11-12, before any treatment run)
Three single-lever treatments of the cover selector, each against the control arms of
the periodic A/B, which are reused and not rerun (`r3/ab_periodic/control_s20261030`,
`..31`, `..32`; mean selected validation cover NLL 7.328107):

- `selector-symmetry`: operation-derived inputs. Per space group the rotation-type
  histogram of the point group, log(1 + |PG|) / log 49, a centring one-hot, a polar
  flag and a chiral flag; per Wyckoff row the rotation-type histogram of its site
  stabilizer.
- `selector-rows`: per Wyckoff row the exact chart of its normalizer-canonical
  representative (offset, coordinate matrix) and two scaled row indices.
- `dropout`: dropout 0.1 in the composition and selector Transformers (off in every
  evaluation).

Protocol identical to the periodic A/B except `--options`: `research-medium`, domain
v7, composition split, mixed batches of 16, `--epochs 1,60,1`, `--eval-every 1`,
`--validation-draws 1`, `--select-best`, `--ema-decay 0.999`, learning rates 2e-4,
`--skip-csp`; seeds 20261030, 20261031, 20261032; frozen snapshot
`r3/v7_eval_20261110_code` (hash `d8e24f70...f885`, computed over the `*.py` files
with the locale-dependent `sort` of en_US.UTF-8), which already declares the three
options. After each run the factor diagnostic on `after-cover`, validation and test.
Queue `r3/ab_selector/queue.sh`, analysis `r3/ab_selector/analysis.py`.

For each lever separately:
- P1: the best validation cover NLL, averaged over the three seeds, is at least 0.2
  nats lower than the control's.
- P2: test cover NLL of the validation-selected checkpoint; the per-record difference
  treatment minus control, averaged over the seeds, has a negative mean with
  magnitude above two standard errors over the 50 test records.
- P3 (mechanism): `selector-symmetry` gains in the space-group and row factors;
  `selector-rows` gains in the row factor and not in the nu or space-group factor;
  `dropout` selects a later epoch than the control (9, 10, 12) and has no predicted
  factor.

Rule: a lever enters the research configuration of run 3 only if its P1 and P2 both
hold. The size 0.2 is just below the periodic prior's measured 0.268, the smallest
effect resolved at two standard errors so far (standard error about 0.10 on 50
records). Three levers are tested: under no effect, the chance that at least one P2
holds by accident is about 7 %. A combined arm is registered separately after these
verdicts; additivity with the periodic prior is not assumed. Limits as before: three
seeds, 50 records per held-out partition, selector only.

## Carrier A/B: launch record (2026-11-12, before any treatment result)
Snapshot `r3/v7_eval_20261112_code`, 100 files, sha256 of the `LC_ALL=C` sorted
per-file sha256 list of `src` and `scripts` without `__pycache__` and `.DS_Store`:
`266fca5ad86ea362707eea170c06eee5475746181e46ff1870ff0e90f1853740` (equal on the Mac
and on the host). It differs from `v7_eval_20261110b_code` in six files (`config.py`,
`learned.py`, `nn/field.py`, `nn/invariant_transformer.py`,
`scripts/evaluate_csp_research_v7.py`, `scripts/train_research_v7.py`) and adds
`scripts/diagnose_field_replay_v7.py`. Queue `r3/ab_carrier/queue.sh`, started
05:42:43 UTC, sequential, one GPU job at a time (the host is shared).

Plumbing check, not a treatment run (`r3/ab_carrier/smoke_run2.json`): run 2 replayed
through its own field for the first three test records reproduces the stored fused
result in every compared field, including the 60 shortest distances to all digits
(`check_smoke.py`: 0 mismatching fields). The default path of the new snapshot is
therefore unchanged in sampling on the host.

Consistency check, first point: the control at seed 20261030 gives training CFM
14.19310159966497, 12.356331060428431, 12.355257336455997 in its first three geometry
epochs and validation CFM 10.348635123497807 (raw) and 11.593114121493416 (EMA) at
geometry epoch 25, identical to run 2 in every printed digit. The geometry phase does
not depend on the length of the earlier phases, and the default path of the new
snapshot is unchanged in training.

The selector queue `r3/ab_selector/queue.sh` was started at 06:08:08 UTC. It launches a
run only with 5 GB of GPU memory free, and 9 GB while the carrier queue is active,
because another user's job holds about 9 GB of the 16 GB card and a geometry
evaluation holds 2.7 GB.

## Interruption of both A/B queues (2026-11-12)
The owner stopped the jobs on tcm-pc38 because the GPU cannot be used for now.
- 07:06:26 UTC: the replay of `control_s20261030` was terminated; the carrier queue
  exited. No treatment run of the carrier A/B was started.
- Defect of the queue design: the selector queue treated the carrier queue's
  "FAILED" line as "carrier finished" and started on its own. It trained and
  diagnosed `selector-symmetry_s20261030` (07:58 and 08:04 UTC) and trained
  `selector-symmetry_s20261031` (08:56 UTC); its diagnostic was terminated at 09:01 UTC
  and the queue exited. A queue must not start work after another job was stopped by
  hand; any relaunch needs an explicit go-ahead and a stop file check.
- State on disk under `r3/`: `ab_carrier/control_s20261030` complete (20 validation
  points equal to run 2, largest difference 0.0; selected EMA epoch 150, 9.523490);
  `ab_selector/selector-symmetry_s20261030` trained and diagnosed;
  `ab_selector/selector-symmetry_s20261031` trained, not diagnosed. Nothing was
  analysed: both registered analyses need three seeds, so no verdict and no interim
  reading is recorded. At 09:11 UTC no process of this project was running on the host.

## Move to tcm-pc10 and cross-host check (2026-11-14)
tcm-pc38 stayed occupied by another user's jobs (GPU at 100 % on 2026-11-13 and
2026-11-14), and its driver changed to 615.71.09 after a reboot. The owner moved the
work to tcm-pc10: same GPU model (RTX 5060 Ti 16 GB), driver 580.196.07 (the version
pc38 had for every earlier run), torch 2.12.0+cu130 from the shared venv, 12 CPUs, the
same NFS home, so the snapshots, the store and all earlier results are the same files.
pc10 is shared too; every queue waits for 6 GB of free GPU memory before a launch and
exits when its `STOP` file exists. Scripts: `diagnostics/pc10/` (on the host
`r3/pc10/`), outputs `r3/hostcheck_pc10/`.

Cross-host check, started 02:29:30 UTC, compared with `compare_hosts.py`:
- a) sampling: run 2 replayed through its own field for three test records on pc10
  equals the pc38 replay (`r3/ab_carrier/smoke_run2.json`) and the stored fused CSP
  result in every compared item, including all shortest distances and the oracle
  draws: 0 differing items.
- d) evaluation: the cover-factor diagnostic of the pc38-trained
  `selector-symmetry_s20261030` computed on pc10 equals the pc38 JSON in every item
  (records, summary, ranks, checkpoint sha256): 0 differing items.
- b) geometry training (carrier control, seed 20261030) and c) cover training
  (selector control, seed 20261030): reruns on pc10, to be compared with the pc38 runs
  including every checkpoint tensor. Recorded below when they finish.

Both queues were restarted on pc10 at 02:34 UTC (`r3/ab_carrier/queue_pc10.log`,
`r3/ab_selector/queue_pc10.log`). They skip finished runs; a "trained" or "diagnosed"
line stamped 02:34:01 or 02:34:02 marks a result that already existed from pc38, not a
run on pc10. Evaluation-type jobs (replay, diagnostic) are covered by checks a and d.
Treatment runs trained on pc10 are compared with controls trained on pc38 only if
checks b and c show identical training; otherwise the controls are rerun on pc10.

## Independent review and amendment of the carrier A/B (2026-11-15, before any treatment result was read)
A multi-agent review (2026-11-14; three reviewers, each top finding checked by an
adversarial verifier) read the carrier option, the A/B scripts and the quantitative
claims of this log. Journal: session workflow `wf_a35ac87d-42c`. No treatment result of
the carrier A/B or of the selector A/B had been read when this was written.

Confirmed, affects the interpretation of the registered carrier A/B:
1. Scope of the switch. `m_1 = sin(2 pi delta) L / l_0` vanishes at all eight `delta` in
   `{0, 1/2}^3`, so rho is the distance to the nearest half-lattice translation, not the
   pair separation. The switch also makes every pair carrier vanish linearly within
   about s of the seven non-zero half-lattice separations, in a cell of any size. In a
   4 angstrom cubic cell a pair at `delta = (0.48, 0, 0)` (r = 1.92 angstrom) keeps a
   first direct carrier of 0.371 instead of 1.0. In the 512 local MP-20 pilot structures
   (spglib conventional cells, s = 0.2), 10.8 % of all atom pairs have r above 1
   angstrom and a switch below 0.9, 8.8 % a switch below 0.5, and 92 % of structures
   contain such a pair (verifier's local measurement, not repeated here). The legacy
   carriers already vanish exactly at those points and change sign over
   sqrt(epsilon) / 2 pi there, so the switch widens an existing zero; it creates none.
   The "Known property" paragraph above, which names only cells shorter than 1.26
   angstrom, is incomplete.
   Amendment. The registered option and the registered predictions are unchanged, and
   the A/B measures the option as implemented. P1 (collapse counts) and P4 (slopes at the
   two diagnosed coincidences) still test the coincidence mechanism. P2 and P3 measure
   the whole option: a P2 gain or a P3 harm is not attributable to the coincidence alone.
   Registered contingency: if P1 holds and P3 shows harm, the next test is a
   coincidence-only switch with `q = |m_1|^2 + sum_c G_cc (1 - cos 2 pi delta_c)^2` in
   place of `|m_1|^2` (G = L L^T / l_0^2). q vanishes only at integer delta, is smooth,
   periodic and even, and equals `|m_1|^2 + O(|delta|^4)` near a coincidence. It is not
   implemented.
2. Futility gate. The queue treated every nonzero exit of `futility.py` as the
   registered stop, so a crash (truncated replay JSON, missing file) would have been
   logged as "futility stop" with exit 0. Fixed in the repository copies
   (`diagnostics/ab_carrier/futility.py`, `queue.sh`, `diagnostics/pc10/carrier_queue.sh`):
   exit 3 is the decision, any other nonzero status stops the queue as a failure. Not
   yet deployed on pc10 (see below). Whether the running pc10 queue reached this gate is
   not known.

Corrections of statements in this log (no measured number and no verdict changes):
- "rho <= r always" holds in orthogonal cells only. In a sheared basis rho can exceed
  r: rows (4,0,0), (12,4,0), (0,0,4), delta = (0.3, -0.1, 0) gives r = 0.400, rho =
  0.638 angstrom. In every basis rho = r (1 + O(|delta|^2)) near a coincidence.
- Reference calculation, the parenthesis: given the target point x, d_t is uniform on
  the window of half-width (1 - t) / 2 around x. The window around d is the posterior
  support of the target given d_t = d, by Bayes with the constant likelihood
  1 / (1 - t). The formula and every number derived from it stand. The exact minimum of
  the contracted offset is 2 d1 d0 / (1 - 2 |d0|), "about 2 d1 d0" for small d0.
- 0.99999988 is 1 - 2^-23, two float32 spacings below 1 (the spacing below 1 is
  2^-24), not one.
- The slope bound "2 to 16" is 1.6 to 16.
- Primitive-count table: the Wilson upper endpoints of 17/50 and 60/67 are 0.478 and
  0.948 (double rounding); corrected in the table above.
- "The atom-count condition raises every rate": true for the per-case rates and match
  per attempt, not for the conditional rate "match given the target's table" (0.977 to
  0.896), as the same paragraph says.
- The node chirality is computed from the switched carriers; s is in units of
  `reference_length_angstrom` (1 angstrom in both registered domains).

Fixed in code, behaviour unchanged: the docstrings of the option
(`nn/invariant_transformer.py`, `config.py`) state the half-lattice scope, the basis
caveat and the units. Tests added to `tests/test_pair_carrier_smoothing.py`: the switch
at and near the half-lattice separations, and the forwarding of the option from
`ModelConfig` through the field to the transformer (21 tests, 49 with the option and
configuration tests, all pass). `diagnostics/ab_carrier/analysis.py` now refuses a
verdict on fewer than the three registered seeds (`--partial` prints a reading marked
"not the registered verdict"), asserts each arm's options and run directory, and warns
on request-level failures, which count toward N for all 20 attempts of a case; checked
on synthetic inputs. These edits change the local source hash; the frozen snapshot
`r3/v7_eval_20261112_code` used by the running experiment is not modified.

Recorded, not changed (no effect on the pairing of the two arms): the replay hybrid
samples covers with the cover run's model left in training mode, while run 2's own
generator samples in eval mode (run 2 has dropout 0; the three-record replays on pc38
and pc10 equal the stored fused result exactly); the oracle labels every encoder
invariant failure `evaluation/encode`; `hostcheck.sh` launches four jobs without the
GPU-room check; `gpu_room` is a point-in-time check shared by two queues.

State of the hosts. Since 2026-11-14 02:34 UTC the pc10 queues have run unobserved.
On 2026-11-15 the SSH connection to the TCM gateway asked for interactive
authentication, which this assistant does not perform, so neither the queues nor the
cross-host training checks b and c (`r3/hostcheck_pc10/`) have been read.

## Results of the carrier and selector A/Bs (read 2026-11-15)
Read on 2026-11-15 through the TCM gateway, which mounts the same NFS home; no login to
tcm-pc10 was needed or made. All pc10 jobs had finished on 2026-11-14: host-check jobs
03:22:33 UTC, selector queue 05:58:12 UTC, carrier queue 08:14:58 UTC ("queue done" in
both queue logs, no `STOP` file). The result files were copied to the Mac and analysed
there (JSON and six checkpoint files, CPU, seconds); the printed analysis outputs are
`diagnostics/ab_carrier/verdict_2026-11-15.txt` and
`diagnostics/ab_selector/verdict_2026-11-15.txt`. The verdicts below were re-derived
independently from the raw JSON and checked by adversarial reviewers (session workflow
`wf_1e01f52a-767`, eight agents); every number reproduced and no verdict was refuted.

### Validity of the comparisons
- Cross-host checks b and c (registered condition above). b) Carrier control, seed
  20261030, pc10 rerun against the pc38 run: 20 of 20 validation points identical, all
  four phase evaluations identical, `after-geometry.pt` 1115 of 1115 tensors equal.
  c) Selector control, seed 20261030: 120 of 120 validation points identical,
  evaluations identical, `after-geometry.pt` 1115 of 1115 and `after-cover.pt` 809 of 809
  tensors equal. The checkpoint files differ only in `provenance/created_utc` and, for c,
  in `provenance/platform` (kernel 7.0.0-42 against 7.0.0-38); the training contracts
  differ only in the output path. Runs trained on the two hosts are therefore compared
  as registered. Host of each run: carrier `control_s20261030` pc38, the other five
  carrier runs pc10; selector controls pc38 (2026-11-10), `selector-symmetry` seeds
  20261030 and 20261031 trained on pc38, the other seven selector runs pc10. The checks
  cover the default path only; the lever-specific paths were not compared across hosts.
  The carrier outcome is the same on the pc10-only seeds 20261031 and 20261032 (C 7 to 2;
  I 83 to 97, per-record difference +0.140, standard error 0.069). Every selector P1
  misses its threshold by at least 0.17 nats, far above any rounding effect.
- Code. The replay code fingerprint `102a0b14...f553` (73 files) equals the fingerprint
  recomputed over the frozen snapshot `r3/v7_eval_20261112_code`, whose registered hash
  `266fca5a...3740` (100 files) reproduces. The selector snapshot hash `d8e24f70...f885`
  reproduces with its original rule (`find src scripts -type f -name "*.py" | sort |
  xargs sha256sum | sha256sum`) under an English UTF-8 collation; the gateway has
  `en_GB.utf8` and no `en_US`, and `C` gives a different hash. The scripts in `r3/pc10/`
  equal the repository copies except `carrier_queue.sh`, whose futility handling was
  fixed in the repository after launch.
- Futility gate. The pc10 queue ran the older `futility.py` (stop exit 1). Its decision
  expression equals the fixed copy's. It logged `control C, I: 5 44 | treatment C, I: 2
  47` and continued; that is the registered decision under either version, and the
  crash-as-stop defect did not occur.
- Consistency check. `control_s20261030` equals run 2 at all 20 shared validation points
  (largest difference 0.0; 10.348635 raw at 25, 9.523490 EMA at 150), and its replay equals
  run 2's stored fused CSP result in all 50 cases and all 1000 attempts, in every
  compared field including the shortest distances.

### Carrier A/B verdict: not supported
| seed | arm | N | S01 | S5 | C | I | replay match per attempt | oracle match per draw |
|---|---|---|---|---|---|---|---|---|
| 20261030 | control | 5 | 0 | 39 | 5 | 44 | 0.082 | 0.443 |
| 20261030 | smooth | 1 | 1 | 46 | 2 | 47 | 0.082 | 0.444 |
| 20261031 | control | 3 | 0 | 46 | 3 | 49 | 0.084 | 0.432 |
| 20261031 | smooth | 0 | 2 | 53 | 2 | 53 | 0.086 | 0.437 |
| 20261032 | control | 4 | 0 | 30 | 4 | 34 | 0.078 | 0.434 |
| 20261032 | smooth | 0 | 0 | 44 | 0 | 44 | 0.080 | 0.435 |

- P1 fails. C summed: control 12, treatment 4; a quarter of the control is 3. The
  treatment keeps one third of the collapses.
- P2 fails in the harmful direction. I summed: 127 against 144, higher in the treatment
  at every seed. Per-record difference +0.1133 invalid attempts of 20, standard error
  0.0535, ratio +2.12; the two-standard-error interval [+0.006, +0.220] excludes zero.
- P3 holds (no harm). Oracle match fraction +0.0023 (standard error 0.0033); replayed
  match fraction +0.0013 (0.0009). match@20 13, 14, 13 and match@1 3 in both arms.
- P4 holds. Largest |slope| at d = 1e-05 on the treatment's own trajectory: 11.16
  (`1518540c`, t 0.8125) and 3.41 (`8733cd61`, t 0.8125), against 822.1 and 238.3 in the
  control.
- Rule: the option does not enter the research configuration of run 3. The registered
  contingency (P1 holds and P3 shows harm) did not occur, so the coincidence-only switch
  is not triggered.

Attempt-level description. The two arms integrate the same covers from the same base
draws, so attempt k of record r is paired exactly across arms (verified from the stored
seeds; within a seed the correlation of log d between arms is 0.91 to 0.93, against
0.23 to 0.26 with the attempt index shifted by one). The counts are descriptive; the same
attempt recurs across seeds, so pooled counts are not independent.
- None of the 12 control collapses is a collapse in the treatment: 3 become valid, 4
  end between 0.01 and 0.1 angstrom, 5 between 0.1 and 0.5. Four new collapses occur in
  attempts whose control distance was 0.055 to 0.238 angstrom.
- 27 attempts go from valid to invalid and 10 the other way. The change of I by control
  category: -3 from N, -7 from (0.1, 0.5] (rising above 0.5), +26 from (0.5, 1], +1
  from above 1 angstrom. The treatment distances of the 27 have median 0.365 angstrom.
  No flip gains or loses a match, except one oracle draw that becomes valid and matches.
- Short contacts get shorter, long distances do not change. For attempts with
  sqrt(d_control d_treatment) in (0.1, 0.3] angstrom the median of
  log(d_treatment / d_control) is -0.361 (35 of 46 shorter; per seed -0.370, -0.271,
  -0.584). Above 0.75 angstrom the pooled medians are within 0.0006 of zero. The same
  band compared between control seeds gives -0.011. The oracle draws give -0.249 in the
  band, but between seeds that band varies by 0.22, so the oracle does not separate the
  effect.
- One record, `9be20999` (P4_2nm), gives 6 of the 27 valid-to-invalid flips, in every
  seed. Without it the per-record difference is +0.0748 (0.0380).
- Seed 20261032 contributes +10 of the +17. Its arms selected different geometry epochs
  (treatment phase epoch 100, control 125; EMA validation 10.315523 against 10.312496).
  The epoch is an outcome of the registered selection, not a pre-treatment factor, and
  the shortening of short contacts appears at every seed.
- Oracle track (not registered): C 11 to 1, I 70 to 85.
- Arithmetic bound: had every control collapse become valid with nothing else changed,
  the P2 difference would have been -0.080 (standard error 0.036, ratio -2.20). With 50
  records, removing collapses alone could at best just pass P2.
- Scans (bucket sampler, seed 20261030). `1518540c` attempt 10 escapes in the treatment
  (final z 0.0422, shortest distance 1.673 angstrom) where the control collapses exactly.
  `8733cd61` attempt 2 ends at an offset of 2.46e-3 and decodes at 0.0258 angstrom, still
  invalid. Field at an offset of 1e-3, t = 0.8125: 0.0654 to 0.0139 and 0.0409 to 0.0042.
  Neither scanned attempt is among the replay's counted collapses (the first collapses
  only under the bucket sampler, the second is a primitive-count attempt), so no measured
  link connects P4 to the changes of C and I.

Reading (inference, not demonstrated). The switch removed the step at a coincidence as
designed: P4, and no control collapse survives. With s = 0.2 angstrom it also smooths the
field over the range of distances that decides validity, and the shortened distances lie
in exactly that range (below about 0.5 angstrom, unchanged above 0.75). One consistent
reading: once the repelling phase starts, the legacy unit carrier pushes a near pair
apart at a speed independent of its separation, while the switched carrier's push falls
linearly below s. A reduced one-coordinate model built from the scans supports this on
`8733cd61` and gives the opposite sign on `1518540c`, so it is not established. Two
other readings are open: the half-lattice part of the switch (along one axis of an
orthogonal cell, a pair whose carriers are damped below 0.9 near a half-lattice
separation is at least 0.649 angstrom apart when the axis is at least 2.595 angstrom, so
it can act only through the field on other pairs), and training divergence between
separately trained arms. The stored data hold one scalar per attempt, the shortest
distance. They do not say which pair is closest, whether it is a pair of symmetry mates
of one orbit, or whether it sits near a half-lattice separation.

Next measurements (proposed, not run).
- M1, evaluation only, on the six existing fields: re-run the replay and oracle for the
  74 replay and 48 oracle (record, attempt) pairs that are N or at most 0.5 angstrom in
  any file, and record per attempt the closest pair (atoms, species, orbits, whether they
  are mates of one orbit, delta, rho to the nearest lattice vector and to the nearest
  non-zero half-lattice translation) and, for every free coordinate, its smallest
  distance from a special value along the path and the time of that minimum. This
  decides between the readings above, before any new treatment is registered.
- M0, no model: the rate of contacts below 0.5 angstrom in the training target itself
  under the dequantization kernel, from the test records' own covers. A model that
  reproduced the dequantized target exactly would still produce these contacts. The
  kernel and its widths must first be read from the training contract (inferred so far:
  `fractional-v1`, intrinsic sigma 0.03).
- Not proposed: a length that shrinks with t. On `1518540c` s = 0.2 already matches the
  exact reference growth (log growth 4.66 against 5.01), and the drafted schedule would
  raise the late slopes to 172 to 188, at the RK4 limit 178 the option was meant to stay
  below.

### Selector A/B verdict: no lever enters run 3
Control mean selected validation cover NLL 7.328107 (selected epochs 9, 10, 12).

| lever | P1: mean difference (per seed) | P2: test difference, SE, ratio | P3 |
|---|---|---|---|
| `selector-symmetry` | -0.0212 (-0.143, -0.028, +0.107) | -0.1632, 0.0922, -1.77 | not supported |
| `selector-rows` | +0.0068 (-0.047, -0.039, +0.107) | -0.1063, 0.0865, -1.23 | falsified |
| `dropout` | +0.0030 (+0.005, +0.017, -0.012) | +0.0305, 0.0180, +1.69 | not supported |

- P1 fails for all three levers (required: at most -0.2). P2 fails for all three.
- P3. `selector-symmetry`: no partition gains in both the space-group and the row
  factor (test: group +0.0113, row -0.1447 with ratio -1.71; validation: group -0.0405
  with ratio -2.67, row +0.0235). `selector-rows`: no row gain (test -0.0511, ratio -0.59;
  validation +0.0630) but a gain in nu, which the prediction excluded (test -0.0617,
  ratio -3.47; validation -0.0695, ratio -3.39). `dropout`: selected epochs 9, 8, 15
  against 9, 10, 12, later at one seed of three; its test space-group factor is worse
  (+0.0130, ratio +2.42).
- Test ranks are unchanged in every arm: space-group top-1 0.413; top-5 0.587 to 0.600
  against 0.593.
- Every selected checkpoint is the unique minimum of its 120-point history, and each
  diagnostic's validation total equals the selected NLL within 6.7e-08.
- Post hoc, not registered: the `selector-rows` nu gain has ratios -3.47 (test) and
  -3.39 (validation); over the 24 factor tests the Bonferroni-adjusted normal p values
  are 0.012 and 0.017. The standard error is over records only. Between seeds the ratios
  are -1.65 and -1.81, the gain is carried by seed 20261032 on both partitions (test per
  seed -0.006, -0.047, -0.133), and validation is the selection partition. It is recorded
  as an observation that a future registration could test, not as an effect.
- The registration announced a combined arm "after these verdicts". With no lever
  passing, it has no registered basis; whether to run one is an owner decision.

The "State of the hosts" paragraph of the previous section is superseded by this one.

## Measurement M1: contact pairs of the carrier A/B (registered 2026-11-15, before it was run)
Purpose: find where along the flow the treatment's short contacts form, and choose between
the readings of the previous section. The owner approved the run on 2026-11-15.

Procedure. Script `diagnostics/m1_contacts.py` (new, outside the frozen snapshot), queue
`diagnostics/pc10/m1_queue.sh`, tcm-pc10, PYTHONPATH on the unchanged snapshot
`r3/v7_eval_20261112_code`. One job per carrier field (two arms, three seeds), all 50
test records, replay and oracle, fused sampler, float32, the same protocol seed. The
integrator is replaced by one that makes the same calls in the same order and keeps the
65 RK4 states. A case counts only if every compared field of its replay and oracle
results equals the stored result of that field; any other case is reported and left
out. For every attempt the script reads the cell and atoms the field itself sees
(`PaddedCoverPlan.expand`) and computes exact image distances up to 4 angstrom (checked
locally against `periodic_pairs_within` and `minimum_periodic_pair_distance` on 210
random cells: largest difference 1.8e-15 angstrom over 7836 pairs). Trajectories are
kept for the attempts in `diagnostics/ab_carrier/m1_targets.json`: 131 replay and 111
oracle attempts with no structure or a shortest distance at most 0.8 angstrom in any of
the six replay files.

Definitions. The contact class of an atom pair is the unordered pair of its orbits
("mates" when it is one orbit). For class c at RK4 step k (t = k / 64): r_c(k), the
smallest image distance over its atom pairs; rho_c(k), the smooth separation
|sin(2 pi delta) L| / 2 pi of that minimizing pair, the argument of the switch. Pairs
within 1e-6 relative of the minimum count as tied, and rho_c is the smallest rho among
them (on 3- and 6-fold axes tied pairs can differ in rho; the largest is reported). At
s = 0.2 angstrom the switch is at most 0.9 exactly when rho <= 0.41293 angstrom, at
least 0.95 exactly when rho >= 0.60847 angstrom, and at most 1/sqrt(2) when
rho <= 0.19999 angstrom.

Registered statistic. Set V: the 27 replay attempts that are valid in the control and
invalid in the treatment of the same seed. For each, c* is the treatment's closest class
at t = 1, Lambda(k) = log(r_T,c*(k) / r_C,c*(k)), Lambda_end = Lambda(64) (negative for
every member of V, because every control class ends above 0.5 angstrom), and k_half is
the smallest step with Lambda(k') <= Lambda_end / 2 for every k' >= k; a step where
Lambda is undefined (a distance beyond 4 angstrom or unresolved in either arm) fails the
condition. The statistic is the median over V of rho_T,c*(k_half): the treatment pair's
smooth separation when half of its final log gap has formed.

Decision.
- (a) Median at most 0.41293 angstrom: the gap forms where the pair's own carriers are
  switched (switch at most 0.90). The next treatment is a smaller constant s,
  registered separately; the q-switch is not run.
- (b) Median at least 0.60847 angstrom (switch at least 0.95): the gap forms while the
  pair's own carriers are within 5 % of the legacy ones, so the coincidence part of the
  switch is not the main cause. The next test is the registered q-switch, which keeps
  the coincidence part and removes the half-lattice part.
- (c) Otherwise inconclusive; no treatment follows from M1.

Corrected before any run, after an adversarial review of the script (session workflow
`wf_56bb415a-afd`): the bound of (b) was written as 0.60 angstrom, where the switch is
0.9487, not 0.95; it is now the exact 0.95 point. The tie rule above and the undefined
steps of Lambda were not stated. Pairs exactly on {0, 1/2}^3 (to 1e-6 in delta), whose
carriers are zero in both arms, are left out of the half-lattice counts and counted
separately. The result files now carry the sha256 of the script, the replay module and
the targets file, every class is kept for the traced attempts, and the queue refuses to
skip an existing result that does not parse with 50 cases.

Reported with the decision, not part of it: the same statistic on the band set
(attempts decoded in both arms with sqrt(d_C d_T) in (0.1, 0.5] angstrom and
Lambda_end <= -0.1), the share of mates among the c*, the half-lattice counts along the
paths, the oracle draws, and any attempt with an unresolved step at or after k_half.

M1 launch record (2026-11-15). Files on the host equal the repository copies:
`m1_contacts.py` sha256 `1f8332a8...a432`, `m1_targets.json` `82eab2d7...de4d`,
`pc10/m1_queue.sh` `d6c1039b...05ca`. Queue started on tcm-pc10 at 05:58:59 UTC
(`r3/ab_carrier/m1/queue.log`); it first runs the three-record smoke check and stops
unless all three cases equal the stored replay. At launch the GPU was held by two of the
owner's other training jobs (10.8 GB used, 5.1 GB free), so the queue waits for 6 GB free
before each job. A first smoke attempt at 05:28 UTC was started without that wait and
stopped by hand within seconds; it wrote nothing but an empty log.

M1 completion record (2026-11-15). The owner's jobs ended before 06:56 UTC and the queue
ran without waiting further: smoke check 3 of 3 cases reproduced at 06:56:50, last job
09:16:07, "queue done". Every one of the six files holds 50 of 50 cases reproduced, no
mismatches, 1000 of 1000 replay attempts recorded and script sha256 `1f8332a8...a432`;
the copies read here equal the host files by sha256. The registered analysis
`diagnostics/ab_carrier/m1_analysis.py` has sha256 `fce4ebfb...27a5` (`fce4ebfb8367ce6a
828104b210608fddf885270ffbe9df4a1fcbddc0d1c627a5`) and was last modified at 05:58:08 UTC,
before the first M1 result existed; it was run unchanged on tcm-pc10.

## Result of measurement M1 (read 2026-11-15)

Registered decision: (a). The median over V of rho_T,c*(k_half) is 0.03056 angstrom
against the bound 0.41293; all 27 members are at or below it and none reaches 0.60847.
Printed output: `diagnostics/ab_carrier/m1_verdict_2026-11-15.txt` (sha256
`d63687f1...2991`).

| set | members | median rho_T,c*(k_half), angstrom | at most 0.41293 | mates among c* | median k_half |
|---|---|---|---|---|---|
| V (registered) | 27 | 0.0306 | 27 | 8 | 32 |
| band set (reported) | 68 | 0.0603 | 68 | 11 | 40 |
| oracle draws (reported) | 23 | 0.0302 | 22 | 9 | 37 |

No member of any set has an unresolved step at or after k_half or a c* pair on
{0, 1/2}^3, and the largest tie spread rho_max - rho at k_half is 2e-7 angstrom.

### Independent checks
Session workflow `wf_98af5b6c-398`, read-only, run on tcm-pc10 with the standard library;
scripts and outputs in `diagnostics/ab_carrier/m1_checks/`.
- Two reimplementations written from the registered text, without reading
  `m1_analysis.py`, give the same 27 members with the same c*, k_half and rho, and the
  same median 0.03056363.
- Pairing. Over 393 traced replay attempt pairs and 8277 classes the two arms are equal at
  k = 0 (largest difference 0.0), so Lambda(0) = 0. Indices, request seeds, covers,
  solved and traced flags agree over all 6000 paired attempts. Every kept track has 65
  states. For every member c* is the unique argmin of the treatment trajectory at k = 64,
  and every control class ends above 0.5 angstrom (smallest 0.5005).
- Switch argument. In the frozen snapshot, `nn/invariant_transformer.py` lines 692-713
  form m_1 = sin(2 pi delta) L / l0 and multiply the direct and reciprocal units by
  sqrt((|m_1|^2 + eps) / (|m_1|^2 + (2 pi s)^2)). The inputs are the padded cover-plan
  coordinates and the conventional-v1 Cholesky cell from `PaddedCoverPlan.expand`
  (`learned.py` 1844-1854, `nn/bridge.py` 1088-1097). This is the rho M1 measures. The
  code fingerprint recomputed from the snapshot, `102a0b14...f553`, equals the one in all
  six files.
- Seed 20261032, record 93ebf3b3, attempt 7 has Lambda undefined at steps 8 to 37 because
  the control pair is exactly coincident there (r = 0). The control pair then separates and
  ends at 0.8997 angstrom; the treatment pair stays between 0.0019 and 0.0037 angstrom up
  to step 44 and ends at 0.0471. Its k_half is 41 either way.

Robustness, not registered:

| variant | median, angstrom | at most 0.41293 |
|---|---|---|
| registered | 0.03056 | 27 of 27 |
| seed 20261030, 20261031, 20261032 | 0.01976, 0.03179, 0.03698 | 5 of 5, 7 of 7, 15 of 15 |
| record 9be20999 (6 members) dropped | 0.03179 | 21 of 21 |
| rho_max instead of rho | 0.03056 | 27 of 27 |
| first crossing instead of k_half | 0.03056, the same step for all 27 | 27 of 27 |
| k_half - 1, k_half + 1 | 0.02935, 0.03197 | |
| half point of the absolute gap r_C - r_T | 0.08321 | 27 of 27 |

### What the result shows and what it does not
- The carrier of the first direct harmonic is m_1 / sqrt(|m_1|^2 + eps) in the control
  (`_smooth_unit_vectors`, snapshot line 51), so with the switch it becomes
  m_1 / sqrt(|m_1|^2 + (2 pi s)^2) in the treatment. Its length is rho / sqrt(rho^2 + s^2)
  in the treatment and rho / sqrt(rho^2 + rho_0^2) in the control, with
  rho_0 = sqrt(eps) / 2 pi = 0.0016 angstrom. The smoothing moves the length below which a
  pair's carrier fades from 0.0016 to 0.2 angstrom. At the V median 0.0306 angstrom the
  control carrier has length 0.999 and the treatment carrier 0.151.
- The switch is strongly active on the pairs that turned invalid: at k_half its median on
  c* is 0.151, 22 of 27 are at most 1/sqrt(2) and all 27 at most 0.9.
- These are true near coincidences, not half-lattice ones: rho / r at k_half has median
  0.99993 and smallest 0.912.
- They start nearly coincident. In the initial state the arms share, the c* pair is at a
  median 0.0308 angstrom (q10 0.0031, q90 0.1128). For the 239 traced attempts valid in
  both arms the treatment's closest class starts at a median 0.180 angstrom. The control
  separates the V pairs to above 0.5 angstrom by t = 1; the treatment does not.
- Limit of the registered rule. Every V member ends with the treatment pair at most
  0.5 angstrom (largest rho_T,c*(64) 0.4970), so outcome (b) needed the pair to be farther
  apart at k_half than at the end, a late approach. No member's c* pair exceeds
  0.4970 angstrom at any step. On this set the rule could in practice return only (a), so
  M1 does not separate the readings in the way (b) was framed. This was not seen at
  registration. On the 130 traced attempts valid in both arms with Lambda_end < 0 the same
  statistic is 0.3355, also in region (a).
- The cross carriers are products of switched direct and reciprocal units and carry g^2,
  and node chirality averages switched bases over all partners (snapshot lines 716-749).
  The switch therefore also acts beyond the pair's own primary carriers, and M1 cannot
  exclude a non-local contribution. The phrase "within 5 % of the legacy ones" in (b)
  holds only for the primary carriers; for g^2 the 0.90 and 0.95 points are at 0.59998 and
  0.87175 angstrom.

Consequence. By the registered rule the next treatment is a smaller constant s, registered
separately, and the q-switch is not run. The physics points the same way independently of
the rule: the q-switch keeps the suppression at true coincidence, where these pairs are,
so it would not restore their carriers.

Arithmetic for that registration, g = sqrt((rho^2 + rho_0^2) / (rho^2 + s^2)), the ratio
of treatment to control first-harmonic carrier length:

| s, angstrom | rho 0 | 0.005 | 0.0306 | 0.054 | 0.10 | 0.30 | rho at g = 0.9 |
|---|---|---|---|---|---|---|---|
| 0.2 | 0.0080 | 0.026 | 0.151 | 0.261 | 0.447 | 0.832 | 0.4129 |
| 0.1 | 0.0159 | 0.052 | 0.293 | 0.475 | 0.707 | 0.949 | 0.2064 |
| 0.05 | 0.0318 | 0.104 | 0.523 | 0.734 | 0.895 | 0.986 | 0.1032 |
| 0.02 | 0.0796 | 0.255 | 0.838 | 0.938 | 0.981 | 0.998 | 0.0411 |
| 0.01 | 0.1592 | 0.469 | 0.952 | 0.984 | 0.995 | 0.999 | 0.0203 |

The code requires (2 pi s)^2 > eps, that is s > 0.0016 angstrom. Open for the owner: the 12
control collapses that s = 0.2 removed set the other side of the choice. Whether one
constant s keeps that gain and loses this harm depends on the separations at which the gain
forms, which the same six files can show (the mirror statistic over attempts invalid in the
control and valid in the treatment) with no GPU time. Proposed, not run.

## Measurement M1b: separations of the collapses the smoothing removed (registered 2026-11-15, before it was run)
Purpose: rule (a) of M1 makes a smaller constant s the next treatment. A smaller s gives
the push back to the pairs of V, but it also weakens the smoothing near an exact
coincidence, which removed all 12 control collapses. M1b measures at which separation the
treatment kept those pairs apart and decides whether one constant s can do both. The owner
approved it on 2026-11-15. It uses no GPU and reads only the six M1 result files. No path
of a member of G had been read when this was written: the M1 checks read V, the band set,
the oracle set and the traced attempts valid in both arms.

Definitions.
- Collapse, as in the carrier A/B: no structure, or a decoded shortest distance at most
  0.01 angstrom. Set G: the replay attempts that collapse in the control and do not
  collapse in the treatment of the same seed. The A/B result implies 12 members (5, 3, 4
  per seed), all with no structure in the control.
- c-dagger: the control's closest class in its plan end state at t = 1; M1 records that
  state for attempts that do not decode. Any other class also within 0.01 angstrom there is
  reported.
- k_cap: the smallest step k with r_C,c-dagger(k') <= 0.01 angstrom for every k' >= k; a
  step where r_C,c-dagger is undefined fails the condition. From k_cap on, the control pair
  stays inside the collapse threshold.
- gamma = rho_T,c-dagger(k_cap): the treatment pair's smooth separation at that step.
- Statistic m: the median of gamma over the members of G that have one. A member without
  one is reported with the reason.

Decision. h = 0.03056 angstrom is the registered M1 median. With
rho_0 = sqrt(eps) l_0 / 2 pi = 0.0015915 angstrom, the switch is
g_s(rho) = sqrt((rho^2 + rho_0^2) / (rho^2 + s^2)). s* = 0.014908 angstrom is the s with
g_s*(h) = 0.9 exactly; for it g = 1/sqrt(2) at rho = 0.014737 angstrom, the smoothing
length itself to within 1.2 %.
- (A) m <= 0.014737 angstrom: at the medians one constant s keeps the gain pair inside its
  smoothing length (g <= 1/sqrt(2)) and the harm pair at 0.9 of its legacy carrier. The next
  treatment is a carrier A/B with s = 0.015 angstrom (g(h) = 0.899), registered separately
  on the protocol of the carrier A/B, P4 included.
- (B) m > 0.014737 angstrom: no constant s does both at the medians. No constant-s A/B
  follows; the next construction is an owner decision.
- (C) fewer than half of the members of G have gamma: inconclusive.
The boundary g = 1/sqrt(2) is a convention, the edge of the smoothing length. Whether a
switch of 1/sqrt(2) or less at gamma prevents a collapse is not known; the A/B of (A) would
test it. For that A/B: the P4 slope was 11.16 at s = 0.2; if it scaled as 1/s it would be
about 150 at s = 0.015, below the RK4 limit 178 but close to it.

Validity check, before anything is read: the collapse counts per seed recomputed from the
M1 files must equal the A/B table (control 5, 3, 4; treatment 2, 2, 0). Otherwise no
result is read.

Reported, not part of the decision:
- per member of G: seed, record, attempt, c-dagger, mates, Wyckoff letters, species, the
  starting separation rho(0) that both arms share, k_cap, gamma, r_C,c-dagger(k_cap - 1),
  the treatment pair's smallest rho and its step, rho_T,c-dagger(64), the treatment's
  decoded shortest distance, g_0.2(gamma) and g_s*(gamma);
- m with the collapse threshold in k_cap set to 0.001 and to 0.1 angstrom;
- the mirror of the M1 statistic on set W, the replay attempts invalid in the control and
  valid in the treatment (expected 10): c-dagger as above, Lambda = log(r_T / r_C), which
  is positive at the end, k_half as the smallest k with Lambda(k') >= Lambda_end / 2 for
  every k' >= k (undefined steps fail), and rho_T,c-dagger(k_half). A member whose
  Lambda_end is undefined because the control pair is exactly coincident is reported as
  such;
- G on the oracle draws (the A/B's oracle C went from 11 to 1).

Script: `diagnostics/ab_carrier/m1b_analysis.py`, run on the CPU of tcm-pc10.

Corrected before the run, after a review of the script against this text on synthetic
inputs only (session workflow `wf_4021f4e2-b51`; neither reviewer read an M1 file). The
1/sqrt(2) point is 1.15 % below s*, not within 1 %. A treatment rho is used only where the
same arm's r is defined: where no pair of the class is within 4 angstrom, m1_contacts stores
r = None with the rho of an arbitrary pair, so gamma would not have been the minimizing
pair's. Such a member is reported without gamma. The decision line is printed before the
descriptive lines, so an undefined rho(0) cannot stop it, and rule (A) compares m with the
registered 0.014737, not with the unrounded 0.0147370057. Members without gamma now carry
the descriptive fields. The output adds the control's decoded distance, G per seed, the
oracle collapse counts, and a warning when G differs from 5, 3, 4 or a member decoded in the
control. The script needs Python 3.10 or newer; the host venv is 3.12.3. Final script
sha256 `2cc8fa86...bb32` (`2cc8fa8656fb54931c35b26c5eab20dc8c37e48bb66bfc40891e7e4faed4bb32`),
fixed before any M1 file was read for this measurement.

## Result of measurement M1b (read 2026-11-15)
Run unchanged on tcm-pc10 (venv Python 3.12.3, `nice`, CPU), host copy equal by sha256.
Printed output: `diagnostics/ab_carrier/m1b_verdict_2026-11-15.txt` (sha256
`b9cb3bbc...8de0`).

Validity. The collapse counts are those of the A/B table: control 5, 3, 4; treatment 2, 2,
0. G has 12 members (5, 3, 4 per seed), all `geometry/decode` failures in the control, and
all 12 have gamma.

Registered decision: (A). m = 0.0038558 angstrom against the bound 0.014737; 8 of 12
members are at or below it. By the rule the next treatment is a carrier A/B with
s = 0.015 angstrom, registered separately.

Independent checks (session workflow `wf_f690c522-16c`, run on tcm-pc10, read-only;
scripts and the returned results in `diagnostics/ab_carrier/m1b_checks/`). A blind
reimplementation from this text matches every member, every class, k_cap and gamma, the
median and the decision. It found one inconsistency in the registration text: the text
says h = 0.03056, while s* = 0.014908 and the bound 0.014737 come from the unrounded
0.03056363; from 0.03056 the bound would be 0.014735. This does not affect the decision.

The members, as distinct starting states:

| record / attempt | seeds in G | class, Wyckoff, species | gamma, angstrom | k_cap | treatment decoded distance, angstrom |
|---|---|---|---|---|---|
| d5bbc848 / 13 | all three | 1-4, 2b 4e, W O | 0.001018 | 0 | 0.026, 0.102, 0.178 |
| 782a5e4a / 14 | all three | 2-3, 2a 2a, Ni Ni | 0.002976 | 0 | 0.050, 0.053, 0.043 |
| 9595947a / 14 | 20261030 | 0-3, 4b 8i, Er Rh | 0.004736 | 0 | 0.305 |
| 9be20999 / 0 | 20261030 | 7-7 mates, 4c 4c, F F | 0.012671 | 3 | 0.112 |
| 9595947a / 17 | 20261030 | 4-5, 4a 4a, Er Er | 0.019589 | 7 | 0.312 |
| 782a5e4a / 11 | 20261031 | 1-2, 2d 4k, Pu Ni | 0.024729 | 5 | 1.590 |
| 10c6e7e8 / 8 | 20261032 | 0-6, 1a 4j, Ti Ti | 0.038142 | 7 | 0.734 |
| 8f6174bd / 3 | 20261032 | 1-2, 2d 4f, Zn Ac | 0.057459 | 9 | 0.921 |

Robustness, not registered:

| variant | median gamma, angstrom | side of the bound |
|---|---|---|
| registered, 12 members | 0.003856 | (A) |
| 8 distinct starting states | 0.016130 | (B) |
| distinct, with min, max, median or first-seed gamma per state | 0.016130 | (B) |
| distinct, collapse threshold 0.001 or 0.1 in k_cap | 0.022189, 0.016085 | (B), (B) |
| per seed 20261030, 20261031, 20261032 | 0.004736, 0.002976, 0.020559 | (A), (A), (B) |
| leave one record out, 12 members | 6 of 6 at or below | (A) |
| leave one record out, distinct states | 2 of 6 at or below | mixed |
| largest gamma among classes tied at r = 0 | 0.007824 | (A) |
| oracle draws, 11 members; 6 distinct | 0.005628; 0.013139 | (A); (A) |

### What the result shows and what it does not
- Repeated starting states. All six fields integrate the same covers from the same base
  draws: over all 242 traced attempts, 0 of 120115 values at k = 0 differ between the six
  files. The 12 members are therefore 8 starting states, and two of them, d5bbc848/13 and
  782a5e4a/14, enter in all three seeds with the same gamma. The registration did not
  anticipate this. Counted once each, the starting states give (B), under every way of
  combining the repeats that was tried. The registered (A) depends on the repeats.
- gamma is mostly the starting separation, not a separation at which the treatment held
  the pair apart. 7 of 12 members (3 of 8 states) have k_cap = 0, so gamma is the shared
  rho(0), and the registered median equals the median of rho(0) exactly. In 6 of those 7
  the treatment pair also stays within 0.01 angstrom for 46 to 55 of the 65 steps and
  separates late. In 8 of 12 members the treatment rho falls below gamma after k_cap.
- What s = 0.2 gained here is mostly a decode failure turned into a short contact. 9 of 12
  members (5 of 8 states) end between 0.026 and 0.312 angstrom, still invalid. The 3 that
  become valid have gamma 0.0247, 0.0381 and 0.0575 angstrom, all above the bound, and every
  member at or below the bound stays invalid.
- The same starting state can be a gain at one seed and a harm at another: 9be20999/0 and
  9595947a/14 are in G at seed 20261030 and in V at seed 20261032. These cases depend on the
  trained field, not only on the option.
- The 11 of 12 collapses that are not mates are pairs of different orbits colliding, for
  example two 2a orbits of Ni in Amm2. The case diagnosed on 2026-11-12, two mates of one
  orbit meeting at a special position, is the exception here.
- G and V overlap. The distinct medians are 0.0161 for G and 0.0318 for V, and 7 of the 8
  G values lie inside V's range. With the distinct values, keeping the G median inside the
  smoothing length needs s >= 0.016287, while the switch at h needs s <= 0.014908, so no
  constant s does both. At s = 0.015 the switch at the distinct G median is 0.736.
- The 7 attempts of W that were not collapses gained at a median rho_T(k_half) of
  0.262 angstrom, where g_s*(rho) is about 1, so a smaller s would probably give them back.
  This is an inference and was not measured.

Consequence. The registered decision is (A), so by the rule the next treatment is the
s = 0.015 angstrom A/B. The decision is fragile: it does not survive counting each starting
state once, and the validity gains of s = 0.2 lie above the bound. The likely gain of
s = 0.015 over the control is therefore fewer decode failures, not more valid structures.
Whether to spend the six trainings is the owner's decision.

Common origin, from M1 and M1b together. The attempts that change between the arms start
from near-coincident pairs in the shared base draw: V at a median 0.031 angstrom, G at
0.001 to 0.07 (distinct median 0.016). The traced attempts that are valid in both arms
start at 0.18. Proposed, not run: the smallest starting pair separation of all 1000 replay
attempts and the invalid rate as a function of it. The M1 files hold starting states only
for the 131 traced attempts per seed, so this needs a new run that draws covers and base
points without integrating them; its feasibility has not been checked. If invalidity is
concentrated at near-coincident starts, the lever is the base distribution or how such
starts are handled, not s.

Correction of a statement made to the owner before this verification: the count of
members with k_cap = 0 is 7, not 6.

## Measurement M2: starting pair separations and validity (registered 2026-11-15, before it was run)
Purpose: decide whether the invalid structures of the geometry flow come mainly from
near-coincident pairs in the starting state, the base draw. The owner chose this over the
s = 0.015 angstrom A/B on 2026-11-15. Evaluation only, no new model.

Procedure. Script `diagnostics/m2_starts.py` wraps `diagnostics/m1_contacts.py` (sha256
`1f8332a8...a432`, unchanged) and adds to every solved attempt a `start` block: the
geometry of the plan state at step 0, from the same `PaddedCoverPlan.expand` and the same
exact image distances up to 4 angstrom. No attempt is traced. One field is replayed, carrier
control seed 20261030, on tcm-pc10 with the frozen snapshot `r3/v7_eval_20261112_code`;
every case must reproduce its stored replay and oracle result, or it is left out. All six
fields integrate the same covers from the same base draws, so one replay gives the starting
state of every attempt in all six M1 files. This is checked: for the 242 traced attempts the
new start must equal step 0 of the M1 trajectory in all six files, or no result is read.
Outcomes are read from the six M1 files: an attempt is invalid when it has no structure or
its decoded shortest distance is at most 0.5 angstrom.

Definitions.
- d0: the smallest image distance between two distinct atoms at step 0, in angstrom (above
  4 angstrom recorded as such). A start whose image search is unresolved is reported and
  left out.
- Near-coincident start: d0 <= 0.1 angstrom. Chosen before this run because it is a fifth of
  the validity threshold, and because the starts M1 and M1b examined lie mostly below it (V
  median 0.031, q90 0.113; G at most 0.070), while traced attempts valid in both arms start
  at a median 0.18. That choice used those traced subsets; the full curve is reported.
- Unit: the starting state (record, attempt), 1000 replay states. Each has three control
  outcomes (seeds 20261030, 31, 32) and three treatment outcomes.

Registered statistics, on the control arms, pooled over the three seeds (3000 outcomes):
- F: the share of invalid outcomes whose start is near-coincident;
- RR: the invalid rate of near-coincident starts divided by that of the other starts.
Point estimates decide. Percentile 95 % intervals from 2000 bootstrap resamples of the 50
records (seed 20261115) are reported.

Decision.
- (P) F >= 0.5 and RR >= 5: invalidity is concentrated at near-coincident starts. The next
  treatment acts on the start or on how such starts are integrated, and is designed and
  registered separately; the owner chooses which.
- (N) F < 0.25: near-coincident starts are not the main source. The next measurement is
  M0, the contact rate of the dequantized training target.
- (I) otherwise: both directions stay open; owner decision.

Reported, not part of the decision: the mass of near-coincident starts (the share of the
1000 states with d0 <= 0.1); the invalid rate in d0 bins (0, 0.01], (0.01, 0.03],
(0.03, 0.1], (0.1, 0.3], (0.3, 0.5], (0.5, 1], (1, 4], above 4, for both arms; F and RR for
the thresholds 0.01, 0.03, 0.3 and 0.5 angstrom and per seed; the same with d0 divided by
the starting volume per atom to the power 1/3; whether the closest class at the start is a
pair of mates; for invalid control outcomes, how often the closest class at the end is the
closest class at the start; the treatment arms; the oracle draws.

Scripts: `diagnostics/m2_starts.py`, queue `diagnostics/pc10/m2_queue.sh` (three-record
smoke check first, the GPU-room wait, its own STOP file), analysis
`diagnostics/ab_carrier/m2_analysis.py`, run on the CPU of tcm-pc10.

Corrected before the run, after a review of the three scripts (session workflow
`wf_dddad916-953`; a stub harness ran the unchanged `m1_contacts.main` and the wrapper
without the model, and the analysis was tested on synthetic files; no real result file was
read). Stated precisely now:
- Attempts without a recorded start are left out of F and RR and counted. They are those
  not solved in a recorded padded solve and those whose start search is unresolved. Next to
  the registered line the analysis prints how many invalid control outcomes this leaves out
  and F with them counted as near and as far. The mass is over the states with a defined d0.
- A case that does not reproduce in M2 or in any M1 file is left out of every arm, and the
  count is printed. If F or RR is undefined, no decision is printed.
- Added checks, each a stop: the M1 script's sha256 (full, before the run, in the wrapper),
  a targets file that traces any attempt (before the run), the field of every M1 file
  against its name and six different field checkpoints, radius 4 angstrom and M1
  `keep_min` at least 4, every attempt of M2 equal to `m1_control_s20261030` in decoded
  distance, solved flag and end state, exactly 6 x 242 traced comparisons, and a resolved
  start against an unresolved step 0.
- The normalized variant uses the threshold with the same number of states as d0 <= 0.1.
- An unsolved traced attempt no longer stops the analysis before the decision.
- The queue accepts an existing result only if its schema and the sha256 of the deployed
  `m2_starts.py` match.

Final sha256: `m2_starts.py` `5adfad80...0bd9`, `m1_contacts.py` `1f8332a8...a432`,
`ab_carrier/m2_targets.json` `9817b402...bc5c`, `pc10/m2_queue.sh` `987a668d...9b95`,
`pc10/common.sh` `f68b096e...8dac`, `ab_carrier/m2_analysis.py` `6176970f...c74e`.

M2 launch record (2026-11-15). The files on the host equal these hashes
(`r3/ab_carrier/m2/`, `r3/pc10/m2_queue.sh`). The queue started on tcm-pc10 at 10:34:18
UTC (`r3/ab_carrier/m2/queue.log`), with 9014 MiB of GPU memory free; another job of the
account held 6920 MiB. The smoke check launched at once.

## Result of measurement M2 (read 2026-11-15)
Smoke check 3 of 3 reproduced at 10:38:44 UTC; the full replay finished at 11:12:58 ("queue
done"), 50 of 50 cases reproduced, no mismatches, output
`r3/ab_carrier/m2/m2_starts_control_s20261030.json` (sha256 `60ccf1fe...f844`). The
registered analysis ran unchanged on tcm-pc10; printed output
`diagnostics/ab_carrier/m2_verdict_2026-11-15.txt` (sha256 `c61d3b20...4aca`).

Validity. No case was left out. All 2000 attempts are solved and every start is
resolved, so no outcome was left out. Every M2 attempt equals `m1_control_s20261030` in
decoded distance, solved flag and end state. The start equals step 0 of the M1 trajectory
in all 6 x 242 = 1452 traced comparisons.

Registered decision: (P).

| quantity | value |
|---|---|
| near-coincident starts (d0 <= 0.1 angstrom) | 91 of 1000 states (0.091) |
| F, share of the 127 invalid control outcomes from near starts | 99 / 127 = 0.7795 |
| invalid rate, near starts against the others | 99 / 273 = 0.3626 against 28 / 2727 = 0.0103 |
| RR | 35.32 |
| record bootstrap 95 % | F 0.664 to 0.878; RR 20.3 to 74.0 |

Invalid rate by d0 (three seeds pooled):

| d0, angstrom | states | control | treatment |
|---|---|---|---|
| (0, 0.01] | 12 | 21 / 36 = 0.583 | 27 / 36 = 0.750 |
| (0.01, 0.03] | 19 | 24 / 57 = 0.421 | 29 / 57 = 0.509 |
| (0.03, 0.1] | 60 | 54 / 180 = 0.300 | 58 / 180 = 0.322 |
| (0.1, 0.3] | 114 | 27 / 342 = 0.079 | 29 / 342 = 0.085 |
| (0.3, 0.5] | 113 | 1 / 339 = 0.003 | 1 / 339 = 0.003 |
| above 0.5 | 682 | 0 / 2046 | 0 / 2046 |

Reported with it: per seed F 0.864, 0.735, 0.735 (RR 63.3, 27.7, 27.7); treatment F 0.792,
RR 38.0; oracle draws F 0.757, RR 48.8 (60 of 1000 near); d0 divided by the starting volume
per atom to the power 1/3, at the threshold with the same 91 states, F 0.764, RR 32.3. F at
the other thresholds: 0.165 (0.01), 0.354 (0.03), 0.992 (0.3), 1.000 (0.5). The 12
no-structure control outcomes all start near. In 90 of the 127 invalid outcomes the closest
class at the end is the closest class at the start.

### Independent checks
Session workflow `wf_0e86983a-143`, run on tcm-pc10, read-only; scripts and the returned
results in `diagnostics/ab_carrier/m2_checks/`.
- A blind reimplementation matches every number of the verdict and the decision. It also
  found that each traced attempt's whole step-0 state (19092 class values per file) is
  identical across the six files, and that M1 `shortest` equals the stored replay files for
  all 12000 attempts. Its bootstrap intervals, F 0.667 to 0.880 and RR 20.9 to 75.6,
  differ slightly because the registration fixed the seed but not the resampling routine.
  They are not part of the decision.
- A skeptic confirmed (P) and found three things that change how it is read.

### What the result shows and what it does not
- Within records the effect holds but is weaker. The Mantel-Haenszel RR stratified by record
  is 18.3 (record bootstrap 10.4 to 45.0). The 37 records that hold both kinds of start
  contain 126 of the 127 invalid outcomes; within them the near rate is higher in 26, lower in
  3 and equal in 8. Leaving one record out keeps F between 0.765 and 0.810.
- The start cannot be separated from the cover. Covers are almost unique per attempt (829
  (record, cover) strata for 1000 states; only 6 hold both kinds of start), so stratifying by
  cover cannot be estimated. Coarser cover strata give MH RR 7.2 to 14.1, with the lowest
  bootstrap bound 4.1. Covers with two or more orbits on one Wyckoff letter with a single
  free parameter, a shared occupied axis, hold 69 of the 91 near states and 120 of the 127
  invalid outcomes. Within those covers near starts are invalid in 94 / 207 = 0.454 and other
  starts in 26 / 621 = 0.042. In covers without a shared axis the rates are 5 / 66 and
  2 / 2106. Both the cover type and the start raise the rate.
- What a near start is. Mostly two orbits on one one-parameter axis whose parameters were
  drawn close: 47 of the 91 have the same Wyckoff letter with one free parameter, for example
  R-3m 6c and 6c, both on (0, 0, z). Another 22 are an axis orbit near a fixed site, and 21 are
  mates of one orbit. None of the 91 pairs is between two fixed sites. Near starts occur in
  larger cells (median 21 atoms against 16).
- No match depends on them. None of the 91 near states is on the record's own target cover.
  Among near starts that end valid, 1 of 174 matches the target, against 243 of 2699 for the
  other starts. Excluding near starts would lose 1 of 244 matched control attempts and no
  record of match@20 (13, 14 and 13 of 50 stay).
- Threshold. The registered threshold was set before the run. F first reaches 0.5 at
  d0 <= 0.061 angstrom, and at 0.03 angstrom the decision would have been (I).
- Counterfactual arithmetic, not a measurement. Had the 273 near outcomes the other starts'
  invalid rate, the control would have about 31 invalid outcomes instead of 127, or 34 with
  record-specific rates and 50 with the rate of the (0.1, 0.3] bin. That is structural
  validity of about 0.99 instead of 0.958. It would not change match rates.

Consequence. By the registered rule the next treatment acts on the start, or on how such
starts are integrated. It is designed and registered separately, and the owner chooses.
Because the start and the cover are confounded here, only an intervention on the start of
the same covers can show that the start causes the failures. That intervention is the
paired test: the same covers with the near-coincident base draws redrawn, every other draw
unchanged.

## Measurement M3: paired redraw of near-coincident starts (registered 2026-11-15, before it was run)
Purpose: test whether the near-coincident start causes the invalid outcomes that M2 found,
by changing the start of the same covers and nothing else. M2 cannot separate the start
from the cover. The owner approved this test on 2026-11-15 after the M2 decision (P).
Evaluation only: no new model and no retraining.

Procedure. Script `diagnostics/m3_redraw.py` wraps `diagnostics/m1_contacts.py` (sha256
`1f8332a8...a432`, unchanged) as M2 did, with the M2 arguments, and changes one thing.
Inside every padded solve, a start with d0 <= 0.1 angstrom is drawn again from the same
attempt's geometry generator, which continues its own stream. The draw repeats until d0
exceeds 0.1 angstrom or 1000 draws are used. d0 is read from M2's start block
(`m2_starts.start_summary`, sha256 `5adfad80...0bd9`, radius 4 angstrom) of the state the
integrator starts from. If that image search is unresolved, an exact search at 0.1 angstrom
decides. Every other start is its first draw. The covers, the field, the members and order
of each padded solve, and the integrator are unchanged. Replay attempts and oracle draws
are both treated. One field is replayed: carrier control seed 20261030, the field of M2, on
tcm-pc10 with the frozen snapshot `r3/v7_eval_20261112_code`.

What the treatment is. Each redraw is a rejection step, so the treated sampler draws its
start from the base law conditioned on d0 > 0.1 angstrom. It uses no information about the
target or the outcome. Its law is the model's law conditioned on an event of the start; it
is a change of the sampler, not of the trained field.

Unit and pairing. The unit is one of the 91 replay states that M2 found near in this field.
Each has two outcomes: its first draw (the stored replay, equal to M2) and its redraw (M3).
An outcome is invalid when the attempt has no structure or its decoded shortest distance is
at most 0.5 angstrom. In this field 38 of the 91 first draws are invalid, against 6 of the
909 other starts, and 1 of the 91 matches its target. These counts come from the M2 file
and the stored replay; they were read before this registration and fix no threshold below.

Checks, each a stop in the analysis:
- the attempts redrawn are exactly the solved attempts that M2 found near;
- the first draw of every redrawn attempt equals its M2 start block exactly, and every start
  that was not redrawn equals its M2 start block exactly;
- an accepted start has d0 > 0.1 angstrom, unless it reached the draw cap;
- M3 agrees with M2 and the stored replay in field, checkpoints, records, seeds and code,
  and the sha256 of the three scripts are the registered ones.

Reported, not a stop: attempts not redrawn whose outcome differs from the stored replay.
Their draws are identical by construction, but they share padded solves with redrawn rows,
and batched numerics could couple rows. Left out and counted:
- a case with no redrawn attempt that does not reproduce;
- a near state that was not treated, because it was solved only in a single-member fallback
  solve, which has no redraw;
- a near state still near after 1000 draws.
For left-out states the redraw count is printed with them counted invalid and valid.

Registered statistic. R = n_new / n_old, where n_old and n_new are the numbers of invalid
first draws and invalid redraws among the paired near states, with the exact two-sided
McNemar p on the discordant pairs. The point estimate and p decide.

Decision.
- (S) R <= 0.5 and p <= 0.01: the near start causes most of its invalid outcomes. The next
  step is a start treatment as an opt-in sampler option, or a change in training, designed
  and registered separately; the owner chooses.
- (C) R >= 0.8: redrawing the start does not remove the failures, so the cover is the main
  cause. The next step is a cover-side investigation of shared one-parameter axes.
- (I) otherwise: owner decision.

Expectation, stated before the run. If the start is the cause, n_new falls towards the rate
of far starts in comparable covers. In covers with a shared axis that rate was 26 / 621 =
0.042 in M2, three seeds pooled, so a few of the 91. If the cover is the cause, n_new stays
near 38.

Reported, not part of the decision:
- matches among the 91 near states; a sign test over records of the change in invalid count;
  the first-draw invalid rate of the far starts of the same records;
- the whole replay and oracle arms, stored against M3: no structure, structurally valid,
  matched, records with a match, failed stages, oracle first-draw matches;
- the near oracle draws, paired, for invalidity and for matches, with McNemar p. In this
  field there are 60; 17 are invalid and 2 match, against 8 invalid and 441 matched of the
  940 far draws;
- the near states split by a shared one-parameter Wyckoff axis in the cover (the M2
  skeptic's definition);
- draws per redrawn attempt, and the redraw outcome by the d0 of the used start.

Scope. One field. The other two control seeds are not run; that is an owner decision after
the result.

Scripts: `diagnostics/m3_redraw.py`, `ab_carrier/m3_targets.json`, queue
`diagnostics/pc10/m3_queue.sh`, analysis `ab_carrier/m3_analysis.py` (run on the CPU of
tcm-pc10). The queue first runs a three-record smoke check. It must redraw exactly M2's near
starts of those records, keep every other start and outcome, and use no fallback solve, or
the queue exits. Then it waits for GPU room and checks its own STOP file.

Corrected before the run, after a review of the three scripts (session workflow
`wf_61c9830d-d1b`). A numpy stub harness ran the real `m3_redraw.py` end to end on the
snapshot's call structure, including the halving fallback and the draw cap. The analysis
was tested on synthetic M3 files built on the real M2 file and stored replay. A skeptic read
the design. No M3 result exists. No defect was major; these changes were made:
- What the treatment is, stated exactly. The treated sampler keeps the cover law and, for
  each cover c, replaces the base law B by its conditional law given A = {d0 > 0.1
  angstrom}. That is not the joint law conditioned on A, because B(A | c) depends on the
  cover. In this field 69 of 276 replay states in shared-axis covers start near, against 22
  of 724 in other covers. A likelihood under this sampler carries the factor 1 / B(A | c),
  and the draws per attempt estimate it.
- A near state whose redrawn start makes its padded solve fail now counts as an invalid
  redraw in R. Before, it was left out. The fallback integrates the untreated first draw,
  so its M3 outcome is not the treated one. Such a failure can only come from a redrawn row,
  because no padded solve failed in M2 with the same members. R and its McNemar p are also
  printed with these states counted valid. The wrapper records every failed padded solve
  with its case, space groups and draws, and the analysis lists any that holds no redrawn
  row. An attempt unsolved in M3 while no padded solve failed is a stop.
- A state still near at the draw cap is left out of the pair, as registered. R and its
  McNemar p are also printed with it counted an invalid redraw and a valid redraw, its first
  draw kept, and the failed solves still counted invalid. "Reached the cap" is now checked: near_used must
  equal the nearness of the used start (for an unresolved block, the exact search's d0),
  near_used must mean 1000 draws, and an attempt that was not redrawn must not be near.
- Changed: a case is left out of the statistics only when it holds no M2 near start, replay
  or oracle, and does not reproduce. Before, the condition was "no redrawn attempt". Capped
  states are still left out of the pair. The treatment checks run over every record,
  including left-out cases.
- Added stops: the covers of every solved attempt equal M2's; the request seeds of every
  case agree in M3, M2 and the stored replay; the stored replay is the registered file
  (sha256 `d2d6c00c...9075`) and agrees with M3 in protocol seed, checkpoints, records,
  candidates, oracle draws and code; the replay module of the oracle path has M2's sha256;
  step 0 of every recorded trajectory equals the start
  the redraw accepted. The wrapper records this last check instead of raising, so a failure
  keeps the run's output. A start that is unresolved even by the exact search at 0.1
  angstrom stops the run; it needs a lattice plane spacing below about 0.013 angstrom.
- Wrapper: a stop raised inside sampling no longer loses its message, because evaluate_case
  turned it into a request error. A request error now stops the run with that message; the
  stored replay has none. After the redraws, the start blocks of the exact integrated state
  are recomputed, and any change against the per-iteration blocks is counted. When the first
  or the used start block is unresolved, the exact search's d0 of both is stored, None
  meaning no pair within 0.1 angstrom or a resolved block. Abbreviations of --radius and
  --max-reach are refused. If the final checks raise, the finished run is written to a side
  file before the stop.
- The smoke check is stricter than first written. It also requires no failed padded solve,
  no draw cap reached, no changed start block and at least one redraw; its 3 records hold 8
  replay and 13 oracle near starts. The full result is checked for schema, script and case
  count after a fresh run as well.
- Added reported statistics: a record bootstrap 95 % interval for R (2000 resamples of the
  sorted records holding paired near states, `random.Random(20261115).choices`); failed stages of the
  oracle arm; a prediction of the oracle redraw from M2 alone, from the far draws of the
  same records, which share the target cover; for invalid redraws with a solved start,
  whether the closest class at the end is the closest class of the first draw; over the
  solved paired states, the median ratio of the volume per atom of the used start to the
  first draw; unresolved used starts in their own bin; far attempts
  unsolved in M3.

Calibration, from the skeptic's simulation on the 91 states. With no overlap between old and
new failures, (S) needs n_new <= 17. With overlap it allows up to 19, the largest value with
R <= 0.5; 18 needs at least 1 shared failure and 19 at least 4. A pure start cause gives
(S) with probability about 1, and a pure cover cause gives (C) with probability 0.947 to 1,
depending on how the cover effect is modelled.
The expectation above, "a few of the 91", may be low: near-prone covers also have higher
far-start rates, so a start cause may give 5 to 10.

Threshold provenance. The 0.1 angstrom threshold was set before M2 from traced subsets of the
same 50 test records. M3 does not depend on it beyond defining the 91 states. A later
validity or match figure of a start-rejection sampler on these records would carry that
selection, so it would be measured on other records or stated with its provenance.

Two more review rounds before the run (session workflows `wf_b1cc796d-0ff` and
`wf_a4a50359-c52`) re-ran the stub harness and the synthetic suites on the changed scripts,
and checked this section against the code line by line. They found no major defect. Their
minor findings are folded into the text above: the sensitivities are printed as R with
McNemar p, an unresolved used start is checked against its exact-search d0, an unsolved
near state needs a failed padded solve of its own case that holds a redrawn row, failed
padded solves record their case and space groups, and the oracle path's module has M2's
sha256. An unresolved used start without an exact-search d0 pair is a stop.

Final sha256: `m3_redraw.py` `d81edefd...12c7`, `m2_starts.py` `5adfad80...0bd9`,
`m1_contacts.py` `1f8332a8...a432`, `ab_carrier/m3_targets.json` `6d760d6f...477f`,
`ab_carrier/m3_analysis.py` `1f38297d...1707` (it pins `m3_redraw.py`), `pc10/m3_queue.sh`
`2b6a50fd...8c29`, `pc10/common.sh` `f68b096e...8dac`. Inputs: M2 result `60ccf1fe...f844`,
stored replay `d2d6c00c...9075`.

M3 launch record (2026-11-15). The files on the host equal the final hashes
(`r3/ab_carrier/m3/`, `r3/pc10/m3_queue.sh`, `r3/pc10/common.sh`), and so do the two inputs.
The queue started on tcm-pc10 at 14:05:28 UTC (`r3/ab_carrier/m3/queue.log`), with 9014 MiB
of GPU memory free. No other M queue was running. The smoke check launched at once.
The smoke check passed at 14:10:04 UTC on 3 records. It redrew exactly M2's near starts of
those records (8 replay, 13 oracle), every first draw equals its M2 start, the 99 attempts
not redrawn equal the stored replay exactly, and no padded solve failed, no draw cap was
reached and no start block changed. The full replay started after it.

## Result of measurement M3 (read 2026-11-15)
The full replay finished at 14:44:44 UTC ("queue done"), 50 of 50 cases, output
`r3/ab_carrier/m3/m3_redraw_control_s20261030.json` (sha256 `b5fd5622...9318`). The launching
ssh session was closed by the host during the full replay, before 14:35; the queue ran
detached and was not affected, and its log kept being written. The registered analysis ran unchanged on tcm-pc10; printed output
`diagnostics/ab_carrier/m3_verdict_2026-11-15.txt` (sha256 `14fcd40f...3654`).

Validity. No case was left out; the 10 cases that reproduce exactly are the 10 records
without a near start. Every registered stop passed:
- the redrawn attempts are exactly M2's near starts, 91 replay and 60 oracle;
- all 151 first draws equal their M2 start blocks, and all 1849 other starts equal M2's;
- covers, request seeds, checkpoints, code and the replay module agree with M2 and the
  stored replay;
- every accepted start has d0 > 0.1 angstrom (smallest 0.1002), and no start reached the
  draw cap;
- no padded solve failed, no single-member fallback was used and no start block changed.
The 1849 attempts not redrawn equal the stored replay exactly, in decoded distance, match
and end state. The redraw cost a median of 2 draws (mean 2.62, at most 9).

Registered decision: (S).

| quantity | value |
|---|---|
| near replay states, paired | 91 |
| invalid: first draw and redraw / first draw only / redraw only / neither | 10 / 28 / 4 / 49 |
| invalid first draws, n_old | 38 / 91 = 0.418 |
| invalid redraws, n_new | 14 / 91 = 0.154 |
| R | 14 / 38 = 0.368 |
| exact McNemar two-sided p | 1.93e-05 (28 against 4) |
| record bootstrap 95 % of R | 0.224 to 0.533 |

Reported with it:

| quantity | stored replay | M3 |
|---|---|---|
| replay: structurally valid, of 1000 | 956 | 980 |
| replay: without structure | 5 | 0 |
| replay: matched attempts | 82 | 81 |
| replay: records with a match (match@20) | 13 | 13 |
| oracle: structurally valid, of 1000 | 975 | 984 |
| oracle: without structure | 3 | 0 |
| oracle: matched draws | 443 | 453 |
| oracle: records with a match | 32 | 32 |
| near oracle draws (60): invalid | 17 | 8 (McNemar p 0.0039) |
| near oracle draws (60): matched | 2 | 12 (10 gained, 0 lost; p 0.0020) |

- Records holding near states: 37; fewer invalid after the redraw in 18, more in 1, equal in
  18 (sign test p 7.6e-05). Far starts of the same records: first draw invalid 5 / 649.
- Shared one-parameter axis in the cover: invalid 36 -> 14 of 69; no shared axis: 2 -> 0 of
  22. Every invalid redraw is in a shared-axis cover.
- Redraw outcome by d0 of the used start: (0.1, 0.3] 13 / 50 invalid, (0.3, 0.5] 0 / 11,
  (0.5, 1] 1 / 13, (1, 4] 0 / 17.
- The prediction of the oracle redraw from M2 alone, from far draws of the same records, was
  12.2 matches and 3.8 invalid; observed 12 and 8.
- Near replay states matched: 1 first draw, 0 redraws. Median volume per atom of the used
  start over the first draw: 1.21. For 1 of the 14 invalid redraws the closest class at the
  end is the closest class of the first draw.

### Independent checks
Session workflow `wf_1a3377e9-23d`, read-only on local copies of the result files (hashes
verified); scripts and the returned results in `diagnostics/ab_carrier/m3_checks/`.
- A blind recomputation from the registration and the raw files matches every number of the
  verdict and the decision, and finds that no registered stop would fire. It also checked
  that the 1849 attempts not redrawn have end blocks identical to M2, and that every M1 file
  equals its stored replay.
- A skeptic found no error and confirmed (S). Its findings change how (S) is read and are
  stated below.

### What the result shows and what it does not
- The start is causal on these covers. Changing only the start of the same covers in the
  same field removes 24 of the 38 invalid first draws (28 fixed, 4 broken). In the oracle
  arm, where all 20 draws of a record share the target cover, near draws behave like far
  draws of the same cover after the redraw: 12 matches against 12.2 predicted. They are
  invalid 8 times, against 6.3 expected if the redraws and far draws of each record were
  exchangeable (exact conditional P(X >= 8) = 0.18; the printed 3.8 uses the far first draws
  alone). All 8 are in one record (10c6e7e8, R-3m).
- "Most" holds at the point estimate, not at 95 % confidence. The registered rule uses the
  point estimate. P(R > 0.5) is 0.045 under the record bootstrap and 0.075 under a state
  bootstrap (95 % 0.205 to 0.567). Leaving one record out gives R 0.333 to 0.412, and 7
  records chosen to raise R must be removed before it exceeds 0.5. R also depends on the
  0.5 angstrom validity rule: 0.250 at 0.3 angstrom, 0.231 at 0.4, 0.488 at 0.6, 0.574 at 0.7
  and 0.667 at 0.8, all with p <= 0.002. The redrawn outcomes improve but stay closer than
  far starts: median decoded shortest distance 0.620 angstrom for the near first draws,
  1.080 for the redraws, 1.407 for far starts of shared-axis covers in the same records.
- The remaining failures are the same mechanism at a new pair. In 12 of the 14 invalid
  redraws the closest class at the end is the closest class of the redrawn start, against 1
  of 14 for the first draw. The redraw put that pair just above the threshold: 13 of the 14
  have a used d0 in (0.1, 0.3]. Pooling first draws and redraws of the 91 covers by the d0
  of the integrated start, the invalid rate falls steadily: (0, 0.01] 8/12, (0.01, 0.03]
  8/19, (0.03, 0.1] 22/60, (0.1, 0.15] 10/17, (0.15, 0.2] 2/14, (0.2, 0.3] 1/19,
  (0.3, 0.5] 0/11, (0.5, 1] 1/13, (1, 4] 0/17. Redraws with d0 <= 0.2 are invalid 12/31;
  redraws with d0 > 0.2 are invalid 2/60, R 0.105 there. The threshold of 0.1 angstrom is
  too low for these covers.
- Near-prone covers keep extra hazard at the same d0. From far starts of the same cover class
  and d0 bin, n_new is predicted at 4.9 (this field) or 6.2 (three control seeds), against 14
  observed (Poisson P(X >= 14 | 6.2) = 0.0047). In (0.1, 0.3], redraws are invalid 13/50
  against 6/70 for far first draws of shared-axis covers (Fisher p 0.012). The draw counts
  imply P(near | cover) of about 0.38 in these covers, against 0.091 overall, so accepted
  starts pile up just above the threshold (55 % in (0.1, 0.3], against 34 % of far starts
  in shared-axis covers). This exceeds both expectations stated before the run, "a few" and
  "5 to 10". Against the floor of about 5, the redraw removes (38 - 14) / (38 - 5) = 0.73 of
  the excess. In the whole replay arm invalid outcomes fall from 44 to 20, about 0.65 of the
  arithmetic gap.
- Cell volume does not explain the effect. The volume ratio of the used to the first start
  is 1.209 for invalid redraws and 1.211 for valid ones. In M2, far shared-axis starts in
  (0.1, 0.3] by volume tercile within records are invalid 2/24, 1/23 and 3/23 (23/144,
  10/138, 19/138 over six fields). The ratio of 1.21 arises because near first draws have
  small cells (0.90 of the record median) and accepted starts larger ones (1.15).
- One field. The same 91 starts are harmful in all six fields (first draws invalid 38, 36,
  25, 42, 39 and 33 times; 17 states invalid in all six, 39 valid in all six), and the d0
  dose response repeats in every field. R itself is measured only in control seed 20261030.
  Predicted from each field's own far rates it would be 0.11 to 0.28 there, against 0.37
  observed here. The direction is likely to transfer; the size need not.
- Accuracy. Given the true cover, the oracle match rate rises by 10 of 1000 draws (0.443 to
  0.453; Clopper-Pearson 0.0048 to 0.0183 for the gain, record bootstrap 0.003 to 0.018),
  with 0 losses. All gains are in 7 records whose far draws match. 8 of the 10 came from
  first draws that were valid but did not match, so on the target cover a near start costs
  accuracy apart from validity. In the replay arm, near starts are never on the target cover
  (M2), and match@20 stays at 13 of 50. The one lost replay match (record 8f6174bd, attempt
  3, cover I-4, not the target Fm-3m) is a chance event: the same first start matched in 3 of
  6 fields, and the record keeps 7 other matches.
- Any new threshold chosen now would be post hoc. A threshold of 0.2 or 0.3 angstrom would be
  read off the M2 table and the M3 bins, on the same 50 records and the same field. The bins
  that would decide it are small (10/17 in (0.1, 0.15], Clopper-Pearson 0.33 to 0.82; 0/11
  in (0.3, 0.5], upper bound 0.285). Rejection at T moves the accepted mass to just above T,
  where the hazard in near-prone covers is not measured. A higher T also raises the draw
  count and the likelihood factor 1 / B(A | c).

Consequence. By the registered rule, the next step is a start treatment, either as an opt-in
sampler option or as a change in training. It is designed and registered separately, and the
owner chooses. Any threshold must be fixed before it is measured, and measured on records
not used here.

## Measurement M4: opt-in start-rejection sampler (registered 2026-11-16, before it was run)
Purpose: turn the M3 finding into a sampler option, choose its threshold by a fixed rule,
and confirm it on records that no geometry replay has used. M3 (S) showed that the
near-coincident start causes most of its invalid outcomes, at the point estimate (R =
0.368). It also showed that any threshold read off M2 or M3 would be post hoc. The owner
chose this option on 2026-11-16. After the first pre-run review, the owner also chose the
partitions: the threshold is chosen on the test records, the records of M1 to M3, and
confirmed once on the validation records. Evaluation only: no new model and no retraining.

### The option
`LearnedCrystalGenerator.start_min_separation`, in angstrom. The default `None` is off and
leaves every code path unchanged.

With a value s, every base draw of the geometry ODE whose two closest distinct atoms are at
most s apart is drawn again:
- d0 is read on the state the field sees at t = 0. That is the torus-canonical start,
  expanded on the cover's cell, whose lengths are angstrom in every domain. The search is
  exact over periodic images (`closest_distinct_pair_within`); images of one atom are not a
  pair.
- The new draw is the same call to `sample_product_base` with the attempt's own generator,
  which continues its stream. Each attempt has its own generator, so its accepted draw
  depends only on its cover and its own stream. The rows of one padded solve are redrawn
  in rounds. A far first draw is kept bitwise.
- An attempt fails with `RecoverableGenerationError`, and so has no structure, in two cases:
  all 1000 draws are near, or the image search needs more than 8 images per axis (a plane
  spacing below s / 7.5). The attempt ends as a `geometry/ode` failure.
- The error fails the whole solve. `mixed-v1` then halves the solve, restoring every
  generator, until the attempt is alone; `bucket-v1` replays every member alone. The
  siblings keep their draws but are integrated in smaller solves. So they equal, to
  rounding and not bitwise, the same attempts in a solve where no member fails: untreated
  ones if they were not redrawn, treated ones if they were.
- The option acts in both samplers and in the single-member fallback.

The law it samples:
- The cover law and the trained field are unchanged.
- For each cover c, the base law B becomes its conditional law given A = {d0 > s}, and
  given that the image search resolves. All 2000 M2 starts on the test records resolve
  (plane spacing at least 0.53 angstrom); the validation starts are not yet seen. This is
  not the joint law conditioned on A, because B(A | c) depends on the cover.
- For a geometry q whose start lies in A, the treated log density is the flow log density
  minus log B(A | c), one constant per cover. For any other q the density is zero.
- Given success, the cap leaves this law unchanged; it lowers a cover's success
  probability to 1 - (1 - B(A | c))^1000.
- `select_map_sample` compares densities within one cover only, so its choice keeps its
  meaning; its `log_geometry` values are the unconditioned densities. `rank_samples`
  compares across covers and refuses while the option is set. Samples carry no record of
  the option, so that guard follows the generator's current setting.
- Training still uses the unconditioned base.
- The CSP replay below switches the likelihood rule off, as before.

Tests (`tests/test_start_rejection.py`, 17 tests, all pass on the Mac; the 38 tests of
`test_mixed_sampler.py` and `test_flow_log_density.py` still pass):
- the search equals a brute-force image sum to 1e-12, including a strongly sheared cell
  whose minimizer lies several images away, and does not count an atom's own image;
- it refuses a cell that needs more than 8 images per axis;
- the option is off by default and validated;
- a threshold that rejects nothing changes nothing, bitwise;
- every integrated start of a treated solve is far, by an independent brute-force search;
- a far first draw is kept bitwise, and a near one is replaced by the first far draw of its
  own generator's stream;
- with a cap of one draw, exactly the attempts whose first draw is near fail, and the
  others equal the untreated run;
- the separation is in angstrom when the domain's reference length is not 1;
- the bucket sampler is treated the same way and equals the fused sampler to 1e-10;
- the likelihood guards and the checkpoint binding.

Relation to M3. At s = 0.1 the option is M3's treatment, apart from four points:
- At the cap, M3 integrated the near start; the option fails the attempt. M3 never reached
  the cap.
- M3 did not treat a single-member fallback solve; the option does. M3 had none.
- M3 stopped the run on an unresolved exact search; the option fails the attempt. M3 had
  none.
- M3 decided near on M2's r rounded to 7 significant digits; the option compares the
  unrounded value. They differ only for d0 within about 5e-8 angstrom of s.
Two checks below require equality with M3.

Snapshot. `r3/v7_eval_20261116_code` is `r3/v7_eval_20261112_code`, the snapshot of M1 to M3,
with `src/crystalatlas/learned.py` replaced. The queue refuses to start if anything else
differs or if any deployed file is not the registered one. The analysis pins the code
fingerprint of that tree, so every M4 file is tied to the M1 to M3 code plus the
registered `learned.py`.

### Measurement script
`diagnostics/m4_rejection.py` runs the paired field replay of `diagnose_field_replay_v7` on
one partition, with the option set to `--threshold`:
- covers from run 2's selector and the field of one control seed;
- protocol seed 20261530, the reduced-formula CSP track;
- 20 replay attempts and 20 oracle draws per record.

The option does the treatment. The script only observes, with wrappers that change no
value. For every member of every padded solve it records:
- the number of base draws its generator made in that solve;
- M2's start block (radius 4 angstrom) of the state that was integrated;
- the unrounded d0 up to 0.5 angstrom by the option's own search, on which the option
  decides. For M4 records the analysis decides near and far on this value, and requires it
  to agree with the independent radius-4 block to 1e-6 relative, a stop; the 7-digit
  rounding errs by at most 5e-7 relative. M2's records have no unrounded d0, so the
  selection decides its reference first draws on M2's 7-digit r. No M2 first draw lies
  within 2e-4 angstrom of a registered threshold, so the rounding window cannot make a
  stop fire on these records;
- for a block that the radius-4 search leaves unresolved, an exact search at the
  threshold (0.5 angstrom in an untreated run, so that every later threshold can read it).
  If that search is unresolved too (a plane spacing below about 0.067 angstrom), the run
  ends, where the option would only fail the attempt. No M2 start comes close.

For every replay attempt it records the failed stage, the error and the decoded volume per
atom. It counts the fallback and failed padded solves. A request error is kept as an
outcome, with every attempt of the case a miss without a structure. A fault of the
wrappers or of the observation ends the run; it cannot pass as a member failure. If the
run's own checks raise, the finished run is written to a side file first.

### Selection on the test records
Records and field: the 50 test records of M1 to M3, in carrier control seed 20261030, the
field of M2 and M3. These records are already used, so selecting on them costs no fresh
evidence. The untreated arm is the stored replay (sha256 `d2d6c00c...9075`); the first
draws come from M2 (sha256 `60ccf1fe...f844`).

Sequence, in angstrom: none (untreated), 0.1, 0.2, 0.3, 0.5.
- 0.1 is M3's threshold. 0.5 is the structural validity distance, at which a start's
  closest distinct pair already meets the validity rule. 0.2 and 0.3 lie between.
- The grid was fixed knowing M3's d0 bins on these records, where the remaining failures
  lie in (0.1, 0.3] angstrom.
- The run at 0.1 must equal M3 in every case, draw count and integrated start, a stop. Its
  outcomes are therefore M3's, already read: the step none -> 0.1 is known to be accepted.
- At 0.2 and 0.3, an attempt whose M3 start already had d0 above the threshold keeps it.
  So part of each later arm is known as well: 60 of the 91 near replay states and 43 of the
  60 near oracle draws at 0.2, and 41 and 34 at 0.3.

Unit: each of the 2000 attempts, the 1000 replay attempts and the 1000 oracle draws, paired
across thresholds by cover and generator seeds. The oracle draws are pooled with the replay
attempts because both are draws of the same sampler, on the selector's covers and on the
true cover, and pooling doubles the data. An attempt is invalid when it has no structure or
its decoded shortest distance is at most 0.5 angstrom; matched as in the protocol.

Step from the current threshold T to the next T':
- fixed: invalid at T and valid at T'; broken: the reverse;
- gained: matched at T' and not at T; lost: the reverse; over all 2000 attempts, and
  separately over the 1000 replay attempts.

The step is accepted when all three hold:
- robust gain: P(Bin(fixed + broken, 1/2) >= fixed) <= 0.05, both with every record and
  with any single record left out;
- no harm: P(Bin(gained + lost, 1/2) >= lost) > 0.10;
- no replay harm: the same over the replay attempts, > 0.10, so that oracle gains cannot
  hide a loss of CSP matches.

The sequence stops at the first rejected step. The selected threshold T* is the last
accepted value: none if the first step is rejected, 0.5 if every step is accepted. A
larger threshold is therefore taken only when it removes significantly more invalid
outcomes than it creates, in more than one record, and does not lose matches at the 0.10
level. The rule leans towards the smaller treatment on purpose, because a larger threshold
conditions the base law more strongly. Attempts of one record are not independent, so
these p values are a selection device, not a test.

Calibration:
- The smallest accepting splits of fixed / broken are 5 / 0, 7 / 1, 9 / 2 and 10 / 3, after
  the record that contributes most is removed.
- A step with no match gained is rejected at 4 lost; with 1, 2 or 3 gained, at 6, 7 or 9
  lost.
- Step 0.1 -> 0.2: of the 151 attempts whose 0.1 start lies in (0.1, 0.2] angstrom, 25
  are invalid at 0.1. 10 of those are in record 10c6e7e8, 9 of them on its R-3m target
  cover of 39 atoms. The robust condition requires the gain without that record too.
- Step 0.2 -> 0.3: first draws with d0 in (0.2, 0.3] were invalid 2 / 58 (replay) and
  3 / 53 (oracle), and M3's redraws there 1 / 19 and 1 / 9. So this step turns on a
  handful of discordant pairs.
- Step 0.3 -> 0.5: first draws in (0.3, 0.5] were invalid 0 / 113 and 3 / 90, so 0.5 is
  reachable in principle only. At 0.5 the draw cap may fail the draws of near-prone covers:
  all 20 oracle first draws of 10c6e7e8's target cover have d0 <= 0.345 angstrom. Each
  capped draw costs up to 1000 rounds at every level of the halving: minutes, not hours.
- The expected selection is 0.2 or 0.3.

### Confirmation on the validation records, once
Records: the 50 validation records of the pilot store, composition-disjoint from the
training and test records. No geometry replay has used them. They did select the
checkpoints of run 2's cover selector and of each control field (`--select-best`), and they
entered the cover-selector diagnostics. There the selector behaves differently than on the
test records: the nu gain over the uniform policy is -0.014 on validation against 0.564 on
test, and the row gain 0.622 against 1.277. So the share of near-prone covers on the
validation records may differ from the test records.

If T* is none, no confirmation is made, and the decision is (V): not supported. Otherwise,
in each of the three control fields 20261030, 20261031 and 20261032, two runs are made on
the validation records: an untreated run and a run at T*. Each attempt of the treated run
is paired with the same attempt of the untreated run of its field.

The three fields are three training seeds of the field, evaluated on identical covers, first
draws and redraws, because d0 depends only on the cover and the base draw. This is checked
as a stop. The fields are therefore not independent replicates. The inferential unit of the
confirmation is the record.

Decision statistics, with sums over the three fields:
- gain: for each record, the invalid replay attempts untreated minus treated. p_gain is the
  one-sided sign test over records, P(Bin(n+ + n-, 1/2) >= n+), where n+ and n- count
  records with fewer and with more invalid attempts. Records with no change do not count.
- harm: for each record, the matched replay attempts and oracle draws lost minus gained.
  p_harm is the one-sided sign test of records with a net loss against records with a net
  gain.
- replay harm: the same over the replay attempts only, p_harm_replay. The replay is the
  sampler's real output.

Decision:
- (H) p_harm <= 0.05 or p_harm_replay <= 0.05: harmful; not supported.
- (S) not (H), p_gain <= 0.01, and fewer invalid replay attempts in each of the three
  fields: supported as an opt-in sampler setting at T*, with no harm to matches detected
  at the power of the harm tests. It stays opt-in. A default, or use in run 3, is an owner
  decision.
- (N) not (H) and p_gain > 0.01: a validity gain is not shown; not supported. This includes
  the case of too few records with a change to reach the level.
- (I) otherwise, a gain over records but not in every field: owner decision.

The every-field condition is a consistency check, not a replication: the fields share
every start.

Calibration:
- p_gain <= 0.01 needs, for example, 7 records with fewer invalid attempts and none with
  more, 10 against 1, 12 against 2 or 14 against 3. On the test records at 0.1, M3 alone
  gave 18 against 1 in one field.
- The harm tests have low power. A one-sided p <= 0.05 needs 5 records against 0, 7
  against 1 or 9 against 2. On the test records, replay matches lie in 13 of the 50 records
  in field 20261030. So the replay matches could fall in up to 4 records, with none rising,
  without (H). The record bootstrap intervals of the change in matched replay attempts and
  in match@20, reported below, show the size that the tests cannot exclude.

Expectation, stated before the run. The validation records hold an unknown number of
near-prone covers, and the selector's different behaviour there may change it. If they
resemble the test records, invalid replay attempts fall by more than half in every field,
and matches do not change detectably.

Reported, not part of the decision:
- per field: replay structurally valid, without structure, matched attempts, match@20,
  match@1, consensus and the mean best RMS of matched records; oracle valid, matched draws
  and records with a match;
- the change in matched replay attempts and in match@20, summed over the fields, with
  record bootstrap 95 % intervals;
- pooled replay pairs, fixed and broken, with McNemar p, as a description only;
- draws: the fraction redrawn, the mean and the maximum, the records holding a redrawn
  replay attempt, and the attempts that failed at the cap or at the image search;
- invalidity by the d0 of the first draw and by the d0 of the integrated start, with
  unresolved starts in their own bin;
- sensitivity to the validity distance: invalid replay attempts at 0.6, 0.7 and 0.8
  angstrom per field, each with the record sign test. M3's ratio rose with the distance,
  from 0.368 at 0.5 to 0.667 at 0.8 angstrom;
- the shift of the starts and the structures: over redrawn attempts, the median ratio of
  the start volume per atom (used over first); over redrawn replay attempts of the
  confirmation, the median ratio of the decoded volume per atom (treated over untreated);
  and the median decoded shortest distance of redrawn against kept replay attempts;
- the selection step table; per step, every record holding a discordant pair with its
  fixed, broken, gained and lost counts, and the record whose removal sets the robust p;
  the draws of every selection run;
- the request errors of every confirmation run, with their messages;
- a record bootstrap 95 % interval of the pooled ratio of invalid replay attempts (2000
  resamples, `random.Random(20261116)`);
- kept attempts whose outcome differs, in cases with a failed padded solve;
- wall time against the untreated run.

An error in a reported line is printed and does not hide the selection or the decision.

### Checks, each a stop
The analysis `ab_carrier/m4_analysis.py` recomputes them from the raw files, not from the
run's own counts.
- Provenance:
  - every M4 file has the registered schema, script sha256, replay-module sha256 (M2's) and
    code fingerprint;
  - field and cover checkpoints, protocol seed, counts and record order are the registered
    ones;
  - the stored replay, M2 and M3 are the registered files, and each run used the
    registered references;
  - the analysis refuses to run while its hash pins are unset, and the queue checks the
    hash of every deployed file before it starts.
- Covers and starts:
  - every attempt has its reference's cover;
  - an attempt is redrawn exactly when its reference first draw has d0 <= T;
  - an attempt not redrawn has the reference's start block exactly. In a case with a
    failed padded solve, in the run or in its reference, the start is rebuilt in a smaller
    solve, and batched kernels need not be bitwise equal across batch sizes. There it must
    agree to 1e-5 relative in d0 and volume per atom, and the difference is counted;
  - every integrated start has d0 > T;
  - the unrounded d0 agrees with the radius-4 block;
  - no untreated run redraws.
- Outcomes and solves:
  - An attempt not redrawn has the reference's outcome exactly, unless its case had a
    failed padded solve in the run or in its reference. In the selection this reproduces
    the stored replay on the attempts whose first draw is far: 1849, 1746, 1635 and 1432 of
    2000 at 0.1, 0.2, 0.3 and 0.5.
  - Request errors are those of the reference.
  - An unsolved attempt is allowed in four cases: a failed padded solve in its case, a
    request error, a reference attempt that is unsolved with the same failed stage, or, in
    an untreated run without a reference, no structure. The last is a failure before any
    padded solve, for example a cover the bridge cannot expand.
  - A fallback solve is allowed only in a case with a failed padded solve, or where the
    reference had one.
- Fields: in the confirmation, the untreated runs of the three fields, and the treated runs,
  have equal covers, draw counts, start blocks and unrounded d0 for every attempt solved in
  both. In a case with a failed padded solve in either run, starts and d0 agree to 1e-5
  relative.
- Smoke 1, untreated, on the first 3 test records: every protocol field equals the stored
  replay, every start equals M2's, and nothing is redrawn or solved alone.
- Smoke 2, at 0.1 on the same records: cases, draw counts and integrated starts equal M3's.
- Smoke 3, untreated, on the first 3 validation records, so the validation path runs before
  any long run.
- The selection run at 0.1 equals M3 in all 50 cases.
The verdict repeats every check, the smokes included.

### What M4 cannot show
- One model: the pilot, trained on 404 records.
- The reduced-formula CSP track only: no primitive-count track and no de novo generation.
- The likelihood rule is not evaluated.
- The selection uses one field and records that M1 to M3 had already used.
- Any later CSP figure of the option on the test records is in sample. After M4 neither
  pilot partition is clean for this option, because the validation records are spent on
  this one confirmation.
- The validation records selected the checkpoints of the selector and of each field.
- The confirmation does not compare T* with smaller thresholds on the validation records.
- Structure quality beyond validity, match and RMS is not measured.

Cost: 3 smoke runs of 3 records, 2 to 4 selection runs and 6 confirmation runs, each about
20 to 35 minutes on tcm-pc10. The queue `diagnostics/pc10/m4_queue.sh` makes the three
untreated validation runs before the three treated ones. It waits for 6 GB of free GPU
memory before every run, checks its STOP file, holds a lock so that a second instance
exits, and starts no other queue. At the end it runs the registered verdict once, on the
CPU, into `r3/ab_carrier/m4/m4_verdict.txt`.

### Changed before the run
A first draft of this section (written earlier on 2026-11-16) chose the threshold on the
validation records and confirmed it on the test records. The first pre-run review (session
workflow `wf_622cb53f-88b`) checked the option, the harness and the design. Its findings:
- The test records are the records of M1 to M3. At 0.1, one confirmation field would have
  been M3 itself. The owner then chose to swap the partitions, as above.
- Pooling three fields that share every start as independent pairs overstates the
  evidence. The record is now the unit of the confirmation.
- Oracle gains could hide a loss of CSP matches. A replay-only harm test was added.
- Kept attempts whose outcome differs now stop the analysis. Before, they were only
  reported.
- The option divided s by the domain's reference length, although the expanded cell is
  already in angstrom. This did not affect the registered domain, whose reference length is
  1. It is fixed, with a test.
- An unsolved reference attempt no longer stops the checks or crashes the run.
- Unresolved blocks of untreated runs now get an exact search at 0.5 angstrom.
- The analysis now fails closed while unpinned, and checks the replay-module hash and the
  code fingerprint of all files.
- Unresolved starts have their own bin, and capped attempts are counted, not failed solves.
- Shift reports were added, and the 'cannot show' list was extended.
- Several sentences were made exact: the d0 rounding window, the role of the rounds,
  shared redraws, the density on A, and the cap's effect on the law.
The tests of the cap and of the search were made discriminating.

A second pre-run review (session workflow `wf_133de958-24b`) checked the revised option,
harness, queue and design, with a completeness critic. It found no major defect. Changed:
- the code fingerprint is pinned, so the files are tied to the M1 to M3 code;
- the kept-outcome exemption also counts failed padded solves of the reference;
- the shift report no longer crashes on an unsolved reference;
- the selection step also requires no replay harm, and a gain that survives leaving out any
  one record;
- harm calibration was added, and (S) and (N) were reworded;
- sensitivity to the validity distance was added;
- the observation is guarded, so a fault ends the run;
- the verdict repeats the smoke checks in full, and compares record ids across the six
  validation files;
- the unrounded d0 is recorded and used for the stops;
- untreated failures before any padded solve are allowed when they leave no structure;
- a validation smoke was added, and the untreated validation runs come first;
- the queue's snapshot diff reads diff's error output;
- the text was made exact: sibling equality per run and sampler, the log density, the
  image-search event in the law, a fourth difference from M3, the validity distance, the
  M3 qualifier, the not-out-of-sample items, and the use of the validation records for
  checkpoint selection.

A third, focused review (session workflow `wf_5b14c26b-55f`) checked the fixes after the
second review, the registration against the code line by line, and the queue in an end to
end dry run with stubbed runs and the real analysis. It found no major defect, and every
number in this section recomputed. Changed:
- the step table names the records holding discordant pairs and the record that sets the
  robust p;
- a kept start rebuilt in a smaller solve after a failed padded solve may differ in the
  last bits on the GPU; there it must agree to 1e-5 relative, and the difference is counted
  instead of stopping the run;
- request errors are printed with their messages;
- the selection's reported lines are guarded like the rest;
- the d0 bins use the unrounded d0 for an unresolved block and count a d0 of exactly 0;
- the queue holds a lock, and runs the verdict into a file at the end;
- the text was made exact about the rounding window, the 10c6e7e8 cover, the decoded-volume
  ratio, and an unresolved exact search in an untreated run.

Final sha256, registered before the run:
- the option: `src/crystalatlas/learned.py` `8db353f0...0f56`, tests
  `tests/test_start_rejection.py` `e5c95719...525e`;
- `diagnostics/m4_rejection.py` `6a7984de...cc27`, which imports `m1_contacts.py`
  `1f8332a8...a432` and `m2_starts.py` `5adfad80...0bd9`;
- `diagnostics/ab_carrier/m4_analysis.py` `5ac70f2e...e186`, which pins `m4_rejection.py`
  and the code fingerprint `941fbdd1...74b1`. That fingerprint is the snapshot of M1 to M3
  (`102a0b14...f553`, as recorded by M2) with this `learned.py`;
- `diagnostics/pc10/m4_queue.sh` `de310849...72cc`, which pins `learned.py`, the two M4
  scripts and the two imported scripts; `diagnostics/pc10/common.sh` `f68b096e...8dac`.

Inputs: M2 result `60ccf1fe...f844`, M3 result `b5fd5622...9318`, stored replay of field
20261030 `d2d6c00c...9075`, replay module `a5c825bd...3436`.

M4 launch record (2026-11-16). The files on the host equal the final hashes
(`r3/v7_eval_20261116_code/src/crystalatlas/learned.py`, `r3/ab_carrier/m4/`,
`r3/pc10/m4_queue.sh`, `r3/pc10/common.sh`), and so do the inputs. On the host the old
snapshot has the code fingerprint `102a0b14...f553` and the new one `941fbdd1...74b1`; they
differ only in `learned.py`. The queue started on tcm-pc10 at 06:40:45 UTC
(`r3/ab_carrier/m4/queue.log`), with 15855 MiB of GPU memory free and no other queue of
ours running.
The three smoke checks passed: smoke 1 at 06:44:34 UTC (120 attempts equal to the stored
replay and M2), smoke 2 at 06:48:19 UTC (cases, draws and starts equal to M3; 21 redrawn)
and smoke 3 at 06:51:21 UTC (120 validation attempts solved, none redrawn). The selection
started after them. Cases took 15 to 46 seconds each.

M4 selection, read from the queue's analysis log on 2026-11-16 (the registered verdict
repeats it). Every selection run passed its checks: 151, 254 and 365 attempts redrawn at
0.1, 0.2 and 0.3, and the kept attempts (1849, 1746, 1635) equal the stored replay. No
padded solve failed and no attempt was unsolved. The run at 0.1 equals M3 in all 50
cases.

| step | invalid of 2000 | fixed / broken | p_gain | robust p_gain | matched | gained / lost | replay gained / lost | accepted |
|---|---|---|---|---|---|---|---|---|
| none -> 0.1 | 69 -> 36 | 37 / 4 | 5.1e-08 | 7.0e-07 | 525 -> 534 | 10 / 1 | 0 / 1 | yes |
| 0.1 -> 0.2 | 36 -> 18 | 20 / 2 | 6.1e-05 | 0.011 | 534 -> 539 | 7 / 2 | 0 / 0 | yes |
| 0.2 -> 0.3 | 18 -> 11 | 10 / 3 | 0.046 | 0.113 | 539 -> 547 | 8 / 0 | 0 / 0 | no |

Selected threshold: 0.2 angstrom. The step to 0.3 passes the pooled gain (0.046) but not
the robust condition. Left out, record 10c6e7e8 leaves too little gain, so the rule stops at
0.2. Every robust p is set by that record. The confirmation on the validation records
started at 07:56:33 UTC.

## Result of measurement M4 (read 2026-11-16)
The queue ran from 06:40:45 to 09:50:34 UTC on tcm-pc10. It had no failure, no STOP and no
wait for GPU memory. It wrote the registered verdict with the registered analysis:
`diagnostics/ab_carrier/m4_verdict_2026-11-16.txt` (sha256 `0dd48f12...969d`). The result
files are in `r3/ab_carrier/m4/`; the three untreated validation runs have sha256
`db079dd9...`, `af628179...` and `7931d285...`, the three treated runs `610d0b2e...`,
`6da2efc6...` and `203d4f25...`.

Validity. Every registered stop passed:
- all 12 M4 files carry the registered schema, script sha256, code fingerprint
  `941fbdd1...74b1`, replay module, checkpoints, protocol seed and references;
- the three smokes passed, and the selection run at 0.1 equals M3 in all 50 cases;
- the redrawn attempts are exactly those whose first draw has d0 <= T. The kept attempts
  equal their reference in start and outcome, bitwise: 1849, 1746 and 1635 in the selection,
  1711 per field in the confirmation. No integrated start has d0 <= T;
- no padded solve failed, no fallback solve ran, no attempt reached the draw cap, no search
  was unresolved, and there was no request error;
- the three fields share covers, draw counts and starts in all 2000 attempts, untreated and
  treated.

Selection on the test records: 0.2 angstrom (table in the selection record above).

Registered decision: (S). Rejecting starts with d0 <= 0.2 angstrom is supported as an opt-in
sampler setting. No harm to matches was detected, at the power of the harm tests.

| field | replay invalid, untreated -> 0.2 | fixed / broken | oracle matched draws | replay matched attempts | match@20 |
|---|---|---|---|---|---|
| 20261030 | 58 -> 25 | 38 / 5 | 347 -> 356 | 59 -> 59 | 10 -> 10 |
| 20261031 | 51 -> 29 | 30 / 8 | 309 -> 318 | 56 -> 56 | 8 -> 8 |
| 20261032 | 65 -> 26 | 44 / 5 | 359 -> 370 | 53 -> 55 | 8 -> 8 |

Record sign tests, summed over the fields:
- validity: 27 records with fewer invalid replay attempts, 0 with more; p_gain = 2^-27 =
  7.45e-09;
- matches: 3 records with a net loss, 11 with a net gain; p_harm 0.994;
- replay matches: 0 against 1; p_harm_replay 1;
- fewer invalid replay attempts in every field: yes.

Reported with it:
- pooled replay invalid 174 -> 80, ratio 0.460, record bootstrap 95 % 0.312 to 0.593;
- other validity distances, summed over the fields: 223 -> 107 at 0.6 angstrom, 271 -> 157 at
  0.7 and 338 -> 219 at 0.8; record sign tests 29 / 0, 31 / 0 and 32 / 1;
- per-field record sign tests at 0.5 angstrom: 18 / 1, 14 / 2 and 22 / 0;
- draws: 289 of 2000 attempts redrawn in each field (14.4 %), mean 1.333 draws, at most 78,
  none at the cap; wall time treated over untreated 1.007, 1.005 and 0.999;
- replay matched attempts 168 -> 170 and match@20 26 -> 26 over the fields; match@1,
  consensus and best RMS unchanged; oracle matched draws 1015 -> 1044 of 3000, records with
  an oracle match 105 -> 110;
- shift over redrawn attempts: start volume per atom, used over first, median 1.551; decoded
  volume per atom, treated over untreated, 1.040, 1.045 and 1.030; median decoded shortest
  distance 1.27 to 1.39 angstrom for redrawn against 1.85 to 1.88 for kept replay attempts.

### Independent checks
Session workflow `wf_0dbc6e68-b54`, read-only on local copies of the result files (hashes
equal the host's); scripts and returned results in `diagnostics/ab_carrier/m4_checks/`.
- A blind recomputation from the registration and the raw files, made before reading the
  analysis or the verdict, matches every number of the verdict, and no registered stop fires.
- An audit re-ran the registered verdict and every queue analysis mode. Both outputs are
  byte-identical to the queue's. Per-file provenance is clean, all 459 request seeds
  recompute, and every result file was written inside its own run's time window. Other
  results:
  - The run at 0.1 equals M3 in all 2000 attempts.
  - The closest M2 first draw to a threshold is 2.16e-4 angstrom away.
  - The largest gap between the 7-digit r and the unrounded d0 is 4.7e-7 relative.
  - The code fingerprint of the working tree differs from the snapshot's, because the
    working tree's `config.py` and `invariant_transformer.py` differ from the snapshot in
    docstrings. The fingerprint 941fbdd1 was computed on the host from the snapshot
    itself (launch record). The second pre-run review also ran the 17 option tests on a
    copy of the snapshot with this `learned.py`, and all 17 pass.
- A skeptic found no error. Its findings change how (S) is read and are stated below.

### What the result shows and what it does not
- **Validity.** Out of sample, the option removes about half of the invalid CSP attempts.
  The pooled ratio is 0.460 (95 % 0.31 to 0.59), and 27 records improve against none. The
  gain needs 21 of the 27 improving records removed before p_gain exceeds 0.01. No cover
  gains more than 1 attempt per field. It holds at every validity distance from 0.5 to
  0.8 angstrom.
- **Effect size.** The effect is about half the in-sample one. At 0.2 on the selection
  records the ratio was 0.205 (44 -> 9). Over the redrawn attempts alone, the validation
  ratio is 147 -> 53 = 0.361, about M3's R = 0.368 at 0.1, so the test-record advantage of
  0.2 looks inflated by being measured in sample. The expectation stated before the run,
  "more than half in every field", fails in field 20261031 (ratio 0.569). The bootstrap
  gives P(pooled ratio > 0.5) = 0.25.
- **No-structure failures.** 18 of the 94 removed invalid replay attempts were decode
  failures without a structure. All had a first draw with d0 <= 0.058 angstrom.
- **The remaining failures are the same mechanism just above the new threshold.** 72 of
  the 80 remaining invalid replay attempts start at d0 <= 0.5 angstrom, 40 of them in
  (0.2, 0.3], and 79 of 80 are in covers with two orbits on one shared axis. Redrawn starts
  stay about 10 times more often invalid than kept first draws: 53 of 507 against 27 of
  2493. In shared-axis covers, starts that land in (0.2, 0.3] are invalid more often when
  redrawn than when they are first draws: 27 of 114 against 8 of 105. This repeats M3's
  finding on fresh records: near-prone covers keep extra hazard at the same d0. 27 of the
  80 are kept first draws that this option cannot change; record 6e984830 alone holds 19.
- **Accuracy.** (S) is a validity result. CSP accuracy does not change: replay matches go
  168 -> 170, and match@20, match@1, consensus and RMS are identical. The replay harm test
  can hardly see a loss by construction: only 3 of the 169 redrawn replay attempts per
  field are on the target space group, and the untreated redrawn attempts held 4 matches.
  "No harm detected" means a small change bounded by design.
- **Oracle gain.** Given the true cover, oracle matches rise by 29 of 3000 draws; the
  record bootstrap of the net gain is +4 to +56. That is the rate of far draws of the same
  records (54 matches in the redrawn draws against 56.2 predicted), as in M3. It is not a
  registered test, and two records carry 14 of the 29.
- **The option shifts starts more than structures.** Accepted starts have cells about 1.55
  times larger in volume per atom. Decoded structures are only 3 to 4 % larger in the
  median, with no target volumes to compare against.
- **0.2 is confirmed against no treatment only, not against 0.1 or 0.3.** On the test
  records the step to 0.3 fails the robust condition. Leaving out any one of 8 of the 11
  records with a validity change breaks it, not only 10c6e7e8. Its 8 oracle gains with
  none lost lie in 5 records. A claim that 0.3 is better is untested, and no clean pilot
  records remain to test it on.
- **The validation records differ from the test records.** They hold more near-prone
  replay covers (329 shared-axis against 276) and fewer attempts on the target space group
  (72 against 90). Their untreated match rates are lower: oracle 347 against 443 and replay
  59 against 82 in field 20261030. They selected the checkpoints with the unconditioned
  base, which cannot favour the treatment, so the paired difference is unlikely to be
  biased; absolute CSP figures on them are not clean.
- **Shared starts.** The three fields share every start, so they are not replicates. The
  record is the unit, and the every-field condition is a consistency check.

Consequence. By the registered rule, `start_min_separation = 0.2` is supported as an opt-in
sampler setting. It stays opt-in, and a default or its use in run 3 is the owner's
decision. After M4 both pilot partitions are spent for this option. Comparing 0.2 with 0.1
or 0.3 needs new records, for example the full MP-20 corpus, which waits on the rights
declaration. The remaining failures are the near-start mechanism in shared-axis covers, now
just above the threshold. Whether training with the same conditioned base removes them is
the open question of the training-side option; M4 does not test it.

## Phase A of the 2026-11-20 review: exact selector measurements on run 2 (registered 2026-11-20, before any Phase A number on the validation or test records was computed)

Owner instruction 2026-11-20: "Start Phase A" of `artifacts/peer_review_2026-11-20/REVIEW.md` §6.
Phase A changes no model and trains nothing. This part measures the run-2 cover selector exactly;
no random number is drawn. The geometry steps of Phase A (a CSP run with a new allocation, the
64/96/128-step check) need the GPU and are registered separately before they run.

Inputs. Checkpoint `r3/v7_medium_run2/after-cover.pt` (sha256 `a78bac4e...b7c7`, the value pinned
in `after-cover-evaluation.json`; the selector weights equal those of `after-geometry.pt`, whose
covers the stored CSP runs drew). Store `repo3/data/research-pilots/mp20-512-v7-20261030`.
Partitions from the run's `training-contract.json` (50 validation, 50 test records). Stored CSP
results `r3/v7_medium_run2_csp3_after-geometry_{reduced-formula,primitive-count}_mixed-v1.json`.
All are read from the shared home, which has moved to `<shared-tree>/
crystalatlas-gpu-20261025/`; nothing is written there.

Code (new, opt-in, used only by this measurement): `src/crystalatlas/cover_classes.py` (exact
proper-normalizer classes of cover tables), `NeuralCoverSampler.decision_logits`,
`cover_log_probability` and `covers_by_probability` in `src/crystalatlas/nn/cover_sampling.py`
(teacher-forced exact log pi; exact best-first enumeration in non-increasing probability),
`src/crystalatlas/nn/cover_search.py` (certified top-K classes, greedy allocation), scripts
`artifacts/peer_review_2026-11-20/phase_a/{selector_phase_a,phase_a_report}.py`. Tests:
`tests/test_cover_classes.py` (10), `tests/test_cover_exact_search.py` (6),
`tests/test_cover_search.py` (11): exhaustive enumeration of 204 and 1145 covers sums to 1, is
non-increasing, equals the teacher-forced and the sampler's log pi, and certified top-K classes
equal brute force. `sample()` is unchanged. The code fingerprint is in the launch record below.

Definitions (reduced-formula track unless stated). For a record with composition c and stored
table alpha*: pi(alpha*) is the exact masked law of the selector; [alpha*] is the orbit of alpha*
under the proper Euclidean normalizer (same nu and group; physically identical label); pi([alpha*])
is the sum over its members. Non-stored share f = 1 - pi(alpha*) / pi([alpha*]); label penalty
delta = ln pi([alpha*]) - ln pi(alpha*). Top-20 classes: the 20 classes of largest exact mass,
certified when 24 exp(B) <= the 20th mass, where B bounds every table not yet enumerated and 24 is
the largest proper-normalizer coset count over the 230 settings
(`artifacts/peer_review_2026-10-19/verify_full_normalizer_all_groups.json`). Exact top-K recall
R_top(K) = 1[target class rank <= K], an uncertified search counting as a miss. Exact i.i.d.
recall R_iid(K) = 1 - (1 - pi([alpha*]))^K, the expectation for K independent draws. Temperatures:
one per factor (nu, group, rows), each the minimizer of the validation class NLL
-ln pi_T([alpha*]) on 401 log-spaced values in [0.1, 10] (T = 1 is a grid point); the three are
separable because class members share nu and the group. Allocation: 20 attempts over the top-20
classes by the greedy rule that maximizes sum_i m_i (1 - (1 - s)^{k_i}), with s = 0.443, the
oracle-cover match rate per draw of the carrier A/B control on the test records.

Stops, each read first and each a stop:
- S1. The mean over the 50 validation records of -ln pi(alpha*) equals the runner's validation
  cover NLL 7.525781865119934 (`after-cover-evaluation.json`) within 1e-3. Otherwise the code does
  not reproduce the trained law.
- S2. Every top-20 search is certified. Otherwise the uncertified records are listed, counted as
  misses, and the verdict says so.
- S3. On the 50 test records, the number with the target table among the 20 stored attempts
  (`target_table_valid > 0`) lies inside the Poisson-binomial law of sum_r Bernoulli(1 - (1 -
  pi_r(alpha*))^20): two-sided p >= 0.05, for the reduced-formula track (stored count 10) and the
  primitive-count track (16, with the target's primitive atom count as the condition). Known bias:
  the primitive-count sampler also rejects tables with a generic hidden translation, which raises
  the sampled probability of an accepted target table above the masked law; a stored count above
  the expectation is the expected direction there. If S3 fails, no other result is read.

Predictions, test records, fixed now:
- P-A1 (size of review finding C1). Over test records whose class has more than one member, the
  mean non-stored share f decides the priority of C1 in Phase B: >= 0.20 "substantial" (C1 first),
  < 0.05 "minor", otherwise "moderate". No direction is predicted.
- P-A2 (review M6). At unit temperature, the per-record difference d = R_top(20) - R_iid(20) has
  mean >= 0.05 and mean > 2 SE over the 50 records. Falsifier: either condition fails.
- P-A3 (calibration). The per-record difference of class NLL, calibrated minus unit, has a
  negative mean beyond 2 SE.

Reported, not tested: R_top(K), R_iid(K) and the table-level i.i.d. recall for K = 1, 5, 10, 20 at
both temperatures on both partitions; the model-implied match proxies 1 - (1 - s)^{k_target}
(allocation) and 1 - (1 - s pi([alpha*]))^20 (i.i.d.); class-size distributions; search effort.

What this cannot show. CSP accuracy: s is one pooled per-draw rate, and the proxies assume that
only the target class can match. The test records have been used before (selector A/B P2, M1-M4),
so they are not a clean held-out partition. The class uses the proper normalizer, as the
proper-only matcher does.

Next, contingent: if P-A2 holds, a CSP measurement of the top-K allocation against i.i.d. covers
on the validation records is registered for the GPU and needs the owner's approval.

Compute: tcm-pc10 CPU, three single-threaded workers at `nice 19` in a scratch directory of the
host's local `/tmp`, read-only access to the shared inputs; results are copied to
`artifacts/peer_review_2026-11-20/phase_a/`.

Launch record (2026-11-20, before launch). Code fingerprint
`ded70ec06f9a407e52b75fe082673b9efd163e3881288ca0ff213da4dbe9fc13`: sha256 of the `LC_ALL=C`
sorted lines `relative-path NUL sha256(file) LF` over every `.py` file of `src/` and `scripts/`
(no `__pycache__`) plus the two Phase A scripts; equal on the Mac and in
`tcm-pc10:/tmp/<user>-ca-phaseA-20261120`. Stage 1: three shards (`--shard 0..2 --shards 3`) of
`selector_phase_a.py --stage unit` over validation then test records. Stage 2, started by hand
after stage 1 is read for completeness only: `phase_a_report.py fit` on the stage-1 shards, then
three shards of `--stage calibrated`. Stage 3: `phase_a_report.py report`. No stage starts
another.

## Phase A, GPU part: cover replay by class (G1) and step-count aliasing (G2) (registered 2026-11-20, before it was run; launch needs the owner's approval)

Script `artifacts/peer_review_2026-11-20/phase_a/phase_a_gpu.py`; checkpoint
`r3/v7_medium_run2/after-geometry.pt` (sha256 `119e249a...ba756`, as pinned); mixed-v1 sampler,
float32, tcm-pc10 GPU, one job, after a free-memory check; no queue. New opt-in
`LearnedCrystalGenerator.sampling_ode_steps` (default `None`, the declared 64 steps, bit for bit;
`tests/test_sampling_ode_steps.py`, 3 tests: the declared count changes nothing in either sampler,
another count changes only the geometry).

G1 (review finding C1, the class view of the stored runs; test records, both tracks of the
stored mixed-v1 runs). The 20 cover draws of every stored attempt are replayed from their own
CUDA generators, without geometry. Stop: in every case the replayed target-table count is at
least the stored `target_table_valid` and the replayed distinct-table count at least the stored
`distinct_tables`, with equality in cases whose 20 attempts were all valid; one failure stops G1
(the replay would not be exact). Reported, no direction predicted: cases with the target class
against cases with the target table; attempts in the class against on the table; mean distinct
classes against distinct tables; every stored matching attempt (81 reduced-formula, 139
primitive-count) labelled `table`, `class` (another member of the target's class) or `other`.

G2 (review finding M3; validation records, 4 attempts each, request seeds of the CSP protocol with
protocol seed 20261530). Each attempt is integrated with 64, 65 and 66 RK4 steps from the same
cover and base draw. The time features with 2^6 and 2^7 cycles are commensurate with 64 steps
only (`review_probes.py` P1); the truncation error is nearly equal for the three counts, so a
smooth field gives rho = ||q64 - q65|| / ||q65 - q66|| near (65/64)^5 = 1.08 (latent norm, torus
part by the shortest lift). Statistic: rho_med, the median over attempts that decode at all three
counts; practical size: the 90th percentile P of the RMS Cartesian displacement per expanded atom
between the 64- and 65-step endpoints (lattice change included). Decision: "material" if
rho_med >= 3 and P >= 0.01 A (the M3 fix then enters Phase C before any other geometry A/B);
"immaterial" if rho_med <= 1.5 or P < 0.002 A; otherwise "inconclusive". Reported: outcome flips
(decode success differing between counts), medians of both displacements.

Disclosure: a CPU smoke of G2 on 2 training records (8 attempts) ran before this registration to
test the script; it printed rho_med 2.15 and a 90th-percentile coordinate-only displacement of
0.0097 A. Training records are not registered data, but the number was seen before the thresholds
above were written down; the thresholds are the ones the review's design implied (ratio near 1
smooth, far above 1 aliased): 3 and 1.5 are about 2.8 and 1.4 times the smooth reference 1.08.

Expected cost: G1 seconds; G2 about 50 x 3 fused solves, under 30 minutes.

## Result of Phase A, selector part (read 2026-11-20)

On tcm-pc10, stage 1 (unit temperature) ran 11:33-11:46 UTC, the temperature fit at 11:47 and
stage 2 (calibrated) 11:47-12:01 UTC, three workers each, no error; every one of the 200 top-20
searches is certified (median 395 covers examined at unit temperature, at most 1093). Outputs
in `artifacts/peer_review_2026-11-20/phase_a/results/` (sha256: summary `f0a3a3b2...`,
temperatures `31f7c2ed...`, unit shards `1f5dc4a0...`, `0cc68624...`, `5eb98282...`, calibrated
shards `83e589a6...`, `dae7cd2f...`, `66cda703...`).

One defect, fixed before any number was read: `phase_a_report.py` first required the test
records in the CSP files' order, but the shards interleave records, so the report refused to
run. It now aligns the test entries to the CSP results by record id and still requires the same
set of 50 ids (sha256 of the fixed script `068af792...`). No rule or threshold changed.

Stops (read first):
- S1 passes: mean -ln pi(alpha*) over the 50 validation records 7.525795, runner 7.525782
  (difference 1.3e-5). The exact code reproduces the trained law.
- S2 passes: no uncertified search.
- S3 passes: reduced-formula track, 10 stored cases with the target table against an expectation
  of 12.81 (central 95 % 10 to 16, two-sided p 0.14); primitive-count track, 16 against 15.81
  (13 to 19, p 1.0).

Fitted temperatures (validation class NLL, in sample): nu 2.291 (NLL 2.116 -> 1.780), group 0.977
(2.3807 -> 2.3800), rows 1.202 (2.206 -> 2.186).

Predictions:
- P-A1: **substantial.** Test: 34 of 50 records have more than one equivalent table; over them the
  mean non-stored share is 0.528 (median 0.499) and the mean label penalty 0.868 nats.
  Validation: 35 of 50, share 0.625 (median 0.636), penalty 1.175 nats. Class sizes on test:
  1 (16 records), 2 (27), 4 (4), 8 (3).
- P-A2: **holds.** Test, unit temperature: mean of R_top(20) - R_iid(20) = +0.132, SE 0.041
  (ratio 3.2).
- P-A3: **fails.** Test class NLL, calibrated minus unit: +0.032, SE 0.089. The temperatures fitted
  on validation do not lower the test NLL; the calibration is not adopted.

Reported (test, unit temperature; calibrated in brackets):

| K | exact top-K class recall | i.i.d. class recall | i.i.d. table recall |
|---|---|---|---|
| 1 | 0.18 (0.18) | 0.081 (0.051) | 0.043 |
| 5 | 0.36 (0.34) | 0.195 (0.167) | 0.144 |
| 10 | 0.38 (0.38) | 0.241 (0.232) | 0.202 |
| 20 | 0.42 (0.46) | 0.288 (0.289) | 0.256 |

Validation, unit temperature: top-20 0.40 against i.i.d. 0.241; top-1 0.18 against 0.062.
Model-implied match proxy at s = 0.443 (only the target class assumed to match): greedy
allocation 0.312 against i.i.d. 0.231 on test, 0.273 against 0.189 on validation.

### What the result shows and what it does not
- **C1 is real in the trained selector.** For two-member classes the selector splits the class
  mass about evenly between the stored table and its equivalent: it has not learned which member
  the origin rule picks, and could not, since the rule reads coordinates. Over all 50 test
  records the single-label training charges about 0.59 nats per structure (34/50 x 0.868) for a
  choice that has no physical content. By the registered rule C1 goes first in Phase B.
- **The selector's ranking is better than its sampling.** The most probable class is the target
  class in 18 % of test records, while one i.i.d. draw hits it 8.1 % of the time; with 20
  attempts, exact top-20 classes contain the target in 42 % against the 28.8 % expected from i.i.d.
  draws (21 of 50 against 14.4). Spending attempts on distinct classes instead of repeated draws
  is the cheapest gain found so far: no retraining.
- **The table-level i.i.d. recall (0.256) is 0.032 below the class-level one (0.288).** That is the
  part of the stored runs' "target table sampled" shortfall that is only a labelling artefact.
- **Calibration does not transfer.** The nu temperature 2.29 helped validation in sample but not
  test, where the nu factor is informative (run 2 factor gain 0.56 on test against -0.01 on
  validation). The two 50-record partitions differ; one temperature fitted on one of them is not
  a reliable correction.
- **Not shown:** CSP accuracy. The proxy assumes s is the same for every record and that only the
  target class can match; 38 of the 81 stored matches came from other tables. The CSP run of the
  allocation (next) measures the real effect. The test records have been used before.

Next, as registered (P-A2 holds): a CSP measurement of exact top-20 class allocation against
i.i.d. covers on the validation records, GPU, registered separately and launched only with the
owner's approval, together with the GPU part G1/G2 above.

## Phase A, GPU part: launch record (2026-11-20, before launch)

Owner approval 2026-11-20, in answer to "Launch the GPU part on tcm-pc10?": "Yes, launch it".
One job, `phase_a_gpu.py --parts g1,g2` (G1 then G2), tcm-pc10 GPU (free-memory check at 17:01
UTC: 91 MiB of 16311 MiB in use, utilisation 0 %, no compute process), from the scratch copy
`tcm-pc10:/tmp/<user>-ca-phaseA-20261120`, with the moved shared venv and read-only inputs
(`r3/v7_medium_run2`, label `after-geometry`; the store; the two stored mixed-v1 CSP files);
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONDONTWRITEBYTECODE=1`; output
`out/phase_a_gpu.{json,log}`. No queue; nothing starts after it.

Code fingerprint `bbca9d4b46f3dc062f0ca40f2e21a059862173af9a49dedae0e5ae185b8db8ba` (the rule of
the selector launch, now over every `.py` file of `src/` and `scripts/` plus the three Phase A
scripts, 95 files); equal on the Mac and in the scratch copy. Changes since the registration: the
module docstring of `phase_a_gpu.py` (it misdescribed the displacement formula; the code is
unchanged).

Correction to the registration, made before launch: the stored mixed-v1 reduced-formula file has
82 matching attempts, not 81. The 81 was the bucket-v1 run's count (`R3 CSP measurement`); the
mixed-v1 run differs by one attempt (record `8f6174bd`, attempt 3, "Fused geometry sampler"
section). G1 labels the 82 of the file it replays. Nothing else changes.

## Phase A: CSP of the top-20 class allocation (registered 2026-11-20, before any of its numbers on the validation records was computed)

Owner approval: the GPU part was approved on 2026-11-20 ("Yes, launch it"); this is the CSP
measurement that the selector result named as next ("launched only with the owner's approval,
together with the GPU part G1/G2"). One GPU job, started by hand after G1/G2 has finished and
been read; no queue.

Question. Does spending the 20 CSP attempts on the exact top-20 proper-normalizer classes, with
the greedy allocation, raise the match rate over 20 i.i.d. selector draws? P-A2 does not answer
it: given the right cover a geometry draw matches with probability about 0.44, which varies by
record, and matches also come from other tables.

Design.
- Records: the 50 validation records (record-id order), reduced-formula track; checkpoint run 2
  `after-geometry` (sha256 `119e249a...ba756`), `mixed-v1`, float32, tcm-pc10 GPU.
- Stage `classes` (CPU, three workers, no random number): for each record the certified top-20
  classes, every member with its exact log pi, and the greedy allocation of 20 attempts at
  s = 0.443, as in the selector part.
- Stage `csp`: replicates r = 0, 1, 2 with protocol seeds P_r = 20261530 + r; per record and
  replicate both arms use the request seed `case_seed(P_r, record)` and 20 attempts.
  - `iid`: the standard protocol, covers i.i.d. from the selector.
  - `top20`: attempt j goes to class plan[j] (classes in rank order, class i repeated k_i
    times); its member is drawn from pi(member | class) by a PCG64 generator seeded with the
    attempt's cover-stream state (`SeedSequence(seed).spawn(20)[j].generate_state(4)[2]`); its
    geometry comes from the attempt's own geometry stream (`sample_given_covers`).
  The within-class law is the iid arm's, so the arms differ only in how attempts are spread over
  classes. MAP is skipped in both arms; first attempt, consensus and per-attempt matching are as
  in `csp_evaluation_v7`. The iid covers are replayed from their streams to label each attempt
  by class.
- No stored run-2 CSP result exists on the validation records. G2 (running now) uses the same
  request seeds for 4 attempts per validation record but computes no match.

Power. Under the homogeneous proxy (s = 0.443, the selector part's validation class masses and
allocations), the expected difference in match@20 is +0.084 (0.273 against 0.189), and the rule
below has simulated power 0.41, 0.64, 0.81 and 0.90 with 1, 2, 3 and 4 replicates. Three are run
(about 1.8 h of GPU at the stored 19 s per case of 20 attempts).

Stops, read first:
- SC1. Every record's classes are certified and equal the selector part's (the 20 log masses
  within 1e-9, the same allocation and target rank). The `csp` stage refuses to run otherwise.
- SC2. Every iid case's replayed covers are consistent with its statistics (the G1 rule). If not,
  the class labels are not reported; the match statistics stand.
- SC3. All 300 cases are present. If the job cannot finish, only complete replicates are
  analysed, and the verdict says so.

Predictions (per record, m_arm = mean over the replicates of the indicator; d = m_top20 - m_iid;
over the 50 records):
- P-C1 (primary): match@20 (some attempt matches). (S) supported if mean d > 2 SE; (H) harmful if
  mean d < -2 SE; (N) not shown otherwise. Predicted direction positive; proxy size +0.084.
- P-C2 (secondary): match@1 (the first attempt matches; in `top20` it is on the most probable
  class). Same rule. Proxy +0.052 (0.443 x 0.18 against 0.443 x 0.062).

Reported, not tested: match per attempt, consensus match, valid fraction, distinct tables, target
class attempted (top20: k_target > 0; iid: any attempt in it), matches inside and outside the
target class, per arm, and the cost.

Consequence. (S) on P-C1: top-class allocation becomes an opt-in CSP protocol, reported next to
i.i.d. in later CSP measurements; a default is the owner's decision. (H) or (N): not adopted.

What it cannot show. Test-partition numbers (those records were used before); the effect with a
better selector; whether s should be record-specific (one pooled s here); MP-20 scale.

Code (new, opt-in): `NeuralCoverSampler.cover_sample` (the record `sample` returns for a given
cover; `decision_logits` now shares one teacher-forced path and also checks completion);
`LearnedCrystalGenerator.sample_given_covers` (attempt i keeps every stream of `sample` except
its cover; with the covers `sample` draws the traces are identical); `evaluate_case(...,
cover_samples=..., select_map=...)` in `scripts/csp_evaluation_v7.py` (defaults unchanged);
script `artifacts/peer_review_2026-11-20/phase_a/csp_allocation.py` (stages `classes`, `csp`,
`report`). Tests: `tests/test_sample_given_covers.py` (5: identical traces in both samplers,
streams kept, refusals), `tests/test_cover_exact_search.py` (+2: `cover_sample` rebuilds the
sampler's record), `tests/test_csp_evaluation_v7.py` (+1: the options change only what they
name), `tests/test_phase_a_csp_allocation.py` (5: plan, member law, report arithmetic, rule);
62 tests of the touched modules pass. Fingerprint and launch in the launch record below.

## Result of Phase A, GPU part G1/G2 (run 2026-11-20, read 2026-11-23)

tcm-pc10 GPU, 2026-11-20 17:03-17:33 UTC (checkpoint bound after 233 s, G1 in seconds, G2 the
rest), no error. Output `artifacts/peer_review_2026-11-20/phase_a/results/phase_a_gpu.{json,log}`
(sha256 `dce73ffd...`, `81f2434a...`).

G1 stop (read first): **passes.** In all 50 cases of both tracks the replayed target-table and
distinct-table counts equal the stored ones where all 20 attempts were valid, and are at least
the stored ones otherwise. The replay is exact.

G1, reported (reduced-formula track; primitive-count track in brackets):

| | target table | target class |
|---|---|---|
| cases in which it was sampled | 10 (16) | 13 (17) |
| attempts on it | 44 (67) | 76 (122) |
| mean distinct tables / classes per case | 16.58 (14.12) | 15.88 (13.08) |

Matching attempts by label: `table` 43 (60), `class` 31 (53), `other` 8 (26); total 82 (139).

G2 decision: **material** (rho_med >= 3 and P >= 0.01 A). rho_med = 3.10 (quartiles 1.79,
3.10, 5.52) against 1.08 for a smooth field; 195 of 200 attempts decode at all three counts; 83 %
of them have a ratio above 1.5 and 44 of 50 records a median ratio above 1.5. P = 0.141 A, the
90th percentile of the RMS Cartesian displacement between the 64- and 65-step endpoints (median
0.043 A), against a median of 0.015 A (90th percentile 0.035 A) between 65 and 66 steps; the
relative lattice change has median 6.6e-3 against 2.1e-3. Two of 200 attempts change decode
outcome, both between 65 and 66 steps.

### What the result shows and what it does not
- **Most "other-table" matches were the same physical cover.** Of the 39 matching attempts on a
  table other than the stored one (reduced-formula), 31 are on another member of the target's
  normalizer class and 8 on another class (primitive-count: 53 of 79). The field turns
  non-stored members into matching structures as well. "Target table sampled" understated the
  selector's useful mass by 3 cases (10 to 13). On average 0.7 of the 20 attempts per case
  repeat a physical cover already drawn under another label (16.58 tables, 15.88 classes).
- **M3 is material by the registered rule.** The 64-step endpoints differ from their 65-step
  neighbours about three times more than the 65-step ones differ from the 66-step ones. A
  smooth field would make the two differences nearly equal; at 64 steps the 64- and 128-cycle
  time features are constant or alternating on the stage grid. As registered, the M3 fix
  (band-limited time features, being implemented as an opt-in option) enters Phase C before any
  other geometry A/B.
- **Not shown:** that the 64-step error costs matches. The displacements (median 0.04 A) are
  far below the matcher's site tolerance (about 1 A), and the two outcome flips are not at 64
  steps. Learned slopes beyond the RK4 stability limit at h = 1/64 (review m2) make the
  step-count dependence non-asymptotic, but stiffness does not single out 64; a commensurate
  triple (128/129/130) against a non-commensurate control (100/101/102) would separate the two
  if that matters. The effect on CSP accuracy needs a field trained with the fix.

## Phase A, CSP of the top-20 class allocation: launch record (2026-11-23, before launch)

Host: tcm-pc38 GPU. pc10's GPU was held by another user's job (12.5 GB, 100 %), and the owner
said on 2026-11-23 "pc38 is free, so use that". Free-memory check at 06:31 UTC: 59 MiB of
16311 MiB, utilisation 0 %, no compute process. One job, no queue; `touch out/STOP` stops it
between cases and `--resume` continues the journal. Scratch copy
`tcm-pc38:/tmp/<user>-ca-cspalloc-20261120` with the moved shared venv and read-only inputs.

Code fingerprint `1dd5f58bc33e4cb17caa03317bdab2feab0146fb318343cc47db6ab0f6b0f72d` (the rule
of the earlier Phase A launches, now with `csp_allocation.py`, 96 files), equal on the Mac,
pc10 and pc38. Changes since the registration: the classes stage takes records in sorted order
(as the csp stage), so a bounded smoke run covers the same records in both stages.

Disclosure: a CPU smoke on one training record (both stages and the report) ran on pc10
2026-11-20 17:30-17:41 UTC; it tested the script only (outputs in
`artifacts/peer_review_2026-11-20/phase_a/results/smoke_csp_allocation/`).

Stage `classes` ran on pc10 CPU 2026-11-23 06:24-06:31 UTC (three workers; the selector part ran
on the same host). **Stop SC1 passes:** all 50 validation records certified, the 20 class log
masses equal the selector part's exactly (largest difference 0.0, so the `after-geometry`
selector weights equal `after-cover`'s), and the allocations and target ranks are the same.
The target class is in the top 20 for 20 records and receives attempts in 18. Outputs
`classes_shard{0,1,2}.json` (sha256 `b6a04b29...`, `d2034ad7...`, `618646f0...`) in
`artifacts/peer_review_2026-11-20/phase_a/results/`.

## Result of Phase A: CSP of the top-20 class allocation (run 2026-11-23, read 2026-11-24)

tcm-pc38 GPU, 2026-11-23 06:32-08:26 UTC (6866 s), 300 cases, no error. Outputs in
`artifacts/peer_review_2026-11-20/phase_a/results/`: `csp_allocation.json` (sha256
`2b3db1cd...`), `.jsonl` (`f5ed84d2...`), `.log` (`bd20e241...`), `csp_allocation_report.json`
(`38668411...`, the `report` stage). My background waiter stopped early on a transient ssh
failure at case 205; the job itself ran to the end ("wrote out/csp_allocation.json").

Stops: SC1 passed (launch record). SC2 passes: no inconsistent replay in the 150 iid cases. SC3
passes: all 300 cases present.

Predictions (50 validation records, 3 replicates):
- P-C1: **supported (S).** match@20, top20 0.293 against iid 0.200; mean d = +0.093, SE 0.034
  (ratio 2.71); the proxy predicted +0.084. Per replicate 15, 14, 15 against 10, 11, 9 of 50.
  10 records gain, 2 lose, 38 tie (one-sided sign test p = 0.019); 18 against 14 records match
  in at least one replicate.
- P-C2: **supported (S).** match@1, 0.14 against 0.04; d = +0.10, SE 0.040 (ratio 2.53); proxy
  +0.052. Per replicate 8, 6, 7 against 2, 3, 1.

Reported (top20 against iid): match per attempt 0.0583 against 0.0567 (d +0.002, SE 0.006);
consensus 0.133 against 0.127 (+0.007, SE 0.012); target class attempted 0.36 against 0.253
(+0.107, SE 0.045); valid fraction 0.996 against 0.993; distinct tables 12.8 against 16.8;
matching attempts per record inside the target class 0.98 against 0.97, outside it 0.19 against
0.16; sampling 16.1 against 15.9 s per case.

### What the result shows and what it does not
- **The selector's exact ranking turns into CSP accuracy without retraining.** match@20 rises
  from 0.20 to 0.29 (+47 % relative) and match@1 from 0.04 to 0.14 at the same cost per case.
  The selector-level proxy predicted the match@20 gain to within 0.01.
- **Mechanism.** The number of matching attempts is unchanged (0.058 per attempt in both arms).
  The allocation spreads them over more records: the target class is attempted in 36 % of
  record-replicates against 25 %, where i.i.d. draws repeat the same classes.
- **Selection.** Consensus gains nothing from the allocation (0.133 against 0.127). For a
  single answer, the allocation's first attempt (the most probable class, 0.14) is as good as
  consensus in either arm, while an i.i.d. first attempt gives 0.04.
- **Not shown:** test-partition numbers; MP-20 scale; record-specific success rates s; the
  gain with a better selector (C1, C2). The validation records were used before (checkpoint
  selection, M4, the Phase A selector part), although the allocation fits nothing on them (s
  comes from the test records' oracle track).
- **Consequence (registered):** top-class allocation becomes an opt-in CSP protocol, reported
  next to i.i.d. in later CSP measurements. Making it the default is the owner's decision.

## Owner decision: top-class allocation is the default CSP protocol (2026-11-24)

Owner, after the registered result above (P-C1 and P-C2 supported): "make the top-20 allocation
the default".

What changed:
- New module `src/crystalatlas/csp_protocol.py`: protocols `top-classes-v1` (default) and
  `iid-v1`; `TopClassAllocation(success=0.443, class_size_bound=24, max_covers=20000)`;
  `allocate_top_class_covers` and `sample_csp_attempts`. The rule is exactly the registered
  `top20` arm: for the same request the library chooses the same covers, ranks and members as
  `csp_allocation.py` (tested).
- Harness `scripts/csp_evaluation_v7.py`, schema v4: `evaluate_case` and `evaluate_csp` take
  `cover_protocol` (default `top-classes-v1`) and `allocation`; each case records its protocol
  and allocation (attempts per class, class log masses, each attempt's class rank and member,
  the certificate, covers examined); `protocol()` records the protocol and its constants; a
  resumed case must carry the same protocol; the summary counts uncertified allocations and the
  class-search time.
- Runners: `evaluate_csp_research_v7.py --cover-protocol/--allocation-success` and
  `train_research_v7.py --csp-cover-protocol/--csp-allocation-success`, both defaulting to
  `top-classes-v1`.
- Primitive-count track: the class search admits only tables of the conditioned sampler's
  support (`top_cover_classes(accept=...)`, generic hidden translation index one), and
  `sample_given_covers` serves a primitive-count request when every given cover satisfies
  nu |c| = I_G N_prim with index one, and refuses it otherwise.
- Unchanged: `LearnedCrystalGenerator.sample` still draws i.i.d. from the model's law, which the
  likelihood, MAP selection and de novo generation need. `diagnose_field_replay_v7.py` and the
  iid arm of `csp_allocation.py` now name `iid-v1`, so the registered M-series and Phase A
  measurements keep their protocol.

Limits: the evidence is the reduced-formula track (validation, run 2). The primitive-count
track, the standard MP-20 protocol, uses the same rule on its conditioned support but has not
been measured. s = 0.443 is run 2's oracle-cover rate; a new geometry field should declare its
own. Schema v3 results (i.i.d.) and v4 results (top classes) are not comparable without saying
so.

Tests: `tests/test_csp_protocol.py` (7, new), `tests/test_cover_search.py` (+1, `accept`
against brute force), `tests/test_sample_given_covers.py` (+2, conditioned covers reproduce the
conditioned sample exactly), `tests/test_csp_evaluation_v7.py` (+1 default protocol; the i.i.d.
tests name `iid-v1`); 114 tests across the touched modules pass, ruff clean.

## Phase A: CSP of the default protocol on the primitive-count track (registered 2026-11-26, before any of its numbers was computed)

Owner instruction 2026-11-26: "run the primitive-count track CSP on pc38". The default protocol
`top-classes-v1` was measured on the reduced-formula track only (P-C1, P-C2 supported). The
primitive-count track, where each request carries the target's primitive atom count, is the
standard MP-20 protocol.

Design: as the reduced-formula measurement, except:
- Track `primitive-count`: each request carries N = the primitive atom count of the decoded
  target (as in the harness). The iid arm is `evaluate_case(cover_protocol="iid-v1")`: the
  conditioned sampler, with masks and the generic-hidden-translation rejection. The top20 arm
  is the library's default exactly: `allocate_top_class_covers`, run on the job's GPU with the
  same acceptance rule, evaluated as given covers. Each attempt is labelled by class; the iid
  covers are replayed from their streams.
- 50 validation records, 3 replicates (P_r = 20261530 + r), 20 attempts, MAP skipped; run 2
  `after-geometry`, `mixed-v1`, tcm-pc38 GPU, one job, no queue, STOP file.
- Script `artifacts/peer_review_2026-11-20/phase_a/csp_protocol_track.py` (stages `csp` and
  `report`; the report is `csp_allocation.report`, the same statistics and rule as P-C1).

Stops, read first:
- SD0. Request errors (no admissible cover) occur in the same records in both arms, because the
  two arms share one support. A difference means the supports differ: no verdict.
- SD1. The number of uncertified top-20 searches is reported. They count as run, since the
  default protocol uses an uncertified allocation as found; more than 5 of 150 is stated in the
  verdict.
- SD2. Every iid case's replayed covers are consistent with its statistics (the G1 rule). If not,
  the class labels are not reported; the match statistics stand.
- SD3. All 300 cases present; otherwise complete replicates only, and the verdict says so.

Predictions (per record, m_arm = mean over replicates of the indicator; d = m_top20 - m_iid; 50
records):
- P-D1 (primary): match@20. (S) mean d > 2 SE; (H) mean d < -2 SE; (N) otherwise. Predicted
  direction positive. No proxy size: the selector part did not compute conditioned class
  masses. The reduced-formula gain was +0.093 with SE 0.034.
- P-D2 (secondary): match@1, same rule.

Reported, not tested: as for P-C1, plus request errors per arm and uncertified allocations.

Consequence. (S): the default is supported on both tracks. (N) or (H): the default stays for the
reduced-formula track, and the owner decides the primitive-count track.

What it cannot show: as for P-C1 (test records, MP-20 scale, record-specific s, a better
selector).

## CSP of the default protocol on the primitive-count track: launch record (2026-11-26, before launch)

tcm-pc38 GPU (owner, 2026-11-26: "run the primitive-count track CSP on pc38"); free-memory
check just before launch: 59 MiB, 0 % 0 (memory used, utilisation, compute processes). One job, no
queue; `touch out/STOP` stops it between cases, `--resume` continues the journal. Scratch
copy `tcm-pc38:/tmp/<user>-ca-csptrack-20261126` with the moved shared venv and read-only
inputs.

Code fingerprint `67a7bb5a5745e73e3c3eaec1e37aa5502152c4b853f1011623dcf0f7bc0476c2` (the
earlier Phase A rule, now also with `csp_protocol_track.py`, 99 files), equal on the Mac and
pc38. Against the reduced-formula run (`1dd5f58b...`), the code adds the default-protocol
module and harness options (owner decision 2026-11-24), and the opt-in C2 (group-first) and M2
(Rao-Blackwell) agent changes, whose defaults are bit-identical. The combined tests passed
before the copy (171 in 15 files).

Disclosure: a smoke run on one training record (both arms, report) ran on pc38 on 2026-11-26,
09:45-09:50 UTC. It tested the script only.

## Phase B: selector factorial of class-canonical labels and group-first factorization (registered 2026-11-26, before any Phase B number was computed)

Owner, 2026-11-26: "Yes, register it" (the Phase B selector factorial, after the pc38
primitive-count job). Review §6 step 4: a 2x2 factorial of C1 (labels) and C2 (order), 3 seeds,
scored by the exact class NLL so that every arm predicts the same event.

Arms (labels, order): A00 origin rule, nu-first (control); A01 origin rule, group-first
(`--options group-first`); A10 class-canonical store, nu-first; A11 class-canonical store,
group-first. Both options are opt-in code merged on 2026-11-24/26
(`artifacts/peer_review_2026-11-20/phase_bc/INTEGRATION.md`).

Class-canonical store. It is compiled by `scripts/compile_mp20_research_v7.py` from the same
reviewed source manifest (`artifacts/research_pilot_2026-10-12/reviewed-source-manifest.json`,
sha256 `5a3b6d0f...`), bundle and certification receipt (sha256 `12bb3879...`) as the v7
store, with `--cover-label-policy class-canonical-v1`, on tcm-pc10 CPU. A default-policy
recompile runs alongside as a control. Both write to pc10's `/tmp`; the shared tree is only
read. A relabelled record gets another id (the structure key hashes the labelled scaffold);
scoring does not depend on it (below).

Training: the protocol of the periodic and selector A/Bs, unchanged. `research-medium`, domain
v7, composition split, mixed batches of 16, `--epochs 1,60,1`, `--eval-every 1`,
`--validation-draws 1`, `--select-best` (each run selects by its own validation table NLL, as
the runner does), `--ema-decay 0.999`, learning rates 2e-4, `--skip-csp`, seeds 20261030,
20261031 and 20261032. The code is the current main tree (fingerprint in the launch record).
One queue on tcm-pc38 GPU, with a STOP file checked before every step, in replicate-major order
(all four arms at seed 20261030, then 20261031, then 20261032); the gate run comes first.

Scoring: `artifacts/peer_review_2026-11-20/phase_b/class_nll.py` on each run's `after-cover`
checkpoint, over the validation and test records of the default v7 store. A class-canonical
label lies in the same class, so the class NLL -log pi([alpha*] | c) of a record is the same
event in every arm, and all arms are paired by record. Per record: the class NLL, the shared head
factor (nu and group, or group and multiplier) and the row term of the class.

Stops, read first:
- SB0 (gate). A00 at seed 20261030 reproduces the stored periodic-A/B control
  (`r3/ab_periodic/control_s20261030`, itself bit-identical to run 2 at epochs 5, 10 and 15) in all
  120 validation evaluations, bit for bit. The queue stops otherwise, and no other run starts.
  Seeds 20261031 and 20261032 are compared with their stored controls and reported.
- SB1. The default recompile reproduces the v7 store's build and storage fingerprints
  (`44ac7f07...`, `4bebe6df...`). The class-canonical store accepts the same 504 of 512 inputs
  with the same 8 rejections and has the same compositions in each partition (404/50/50).
  Otherwise no training starts.
- SB2. For A00 and A01, which train on the default store, the scorer's mean validation table
  NLL equals the run's own validation cover NLL within 1e-3.
- SB3. All 12 runs and scores are present; otherwise complete seeds only, and the verdict says so.

Predictions (test, 50 records; per record the class NLL averaged over the three seeds; main
effects over the other factor's two levels; SE over records):
- P-B1 (C1): e1 = (m00 + m01 - m10 - m11)/2, positive when canonical labels lower the class NLL.
  (S) mean >= 0.05 nats and > 2 SE; (W) > 2 SE but below 0.05; (N) within 2 SE; (H) < -2 SE.
- P-B2 (C2): e2 = (m00 + m10 - m01 - m11)/2, positive when group-first lowers it. (S) mean >=
  0.10 nats and > 2 SE; (W), (N), (H) as for P-B1.

Reported, not tested: the interaction; the validation effects; the head and row parts of each
effect; the share of records whose label the class-canonical compile moves; the selected epochs
and validation table NLLs.

Consequence: a lever with (S) enters the run-3 selector configuration, and making it a default is
the owner's decision. (W), (N) or (H): not adopted.

What it cannot show: CSP accuracy; the geometry field under canonical labels (that needs a full
run); the masked-law versus Bayes-conditional choice of group-first under a primitive-count
condition (C2's open point).

Cost: about 30 min of pc10 CPU for the two compiles (alongside the pc38 primitive-count job), then
12 selector runs of 16 to 35 min each on pc38 GPU plus about 2 min of scoring each: 4 to 6 h.

Tests: `tests/test_phase_b_scripts.py` (4: the score equals the brute-force class mass in both
orders; gate; contrasts; rule).

## Phase B: stop SB1 (stores, read 2026-11-26, before any training)

Both compiles ran on tcm-pc10 CPU, 2026-11-26 10:39-10:56 UTC, from the scratch copy
`/tmp/<user>-ca-phaseB-20261126` (code fingerprint
`8f9a2a22323994c2347bd31d9937d73d8d7b42ab25dd9484d58bd9b9e0ea5a5f`, 99 files: `src/`,
`scripts/` and the Phase B scripts; equal on the Mac, pc10 and pc38). Inputs as registered.

**SB1 passes.**
- The default-policy recompile reproduces the v7 store: build fingerprint `44ac7f07...` and
  storage fingerprint `4bebe6df...`, equal to the training pins, target builder
  `f1f9d1ee...`. Today's compile code changes nothing by default.
- The class-canonical store (builder `e959acf7...`, build `acc68093...`, storage
  `fb5f1552...`) accepts the same 504 of 512 inputs with the same 8 rejections (same stages and
  exceptions) and the same compositions in every partition (404/50/50).
- The relabelling moves 132 of 404 training labels, 14 of 50 validation and 15 of 50 test (their
  ids change, since the id hashes the labelled scaffold). Reported, not tested.

Receipts `classcanon-compilation.json`, `default-recompile-compilation.json` and the pins in
`artifacts/peer_review_2026-11-20/phase_b/results/`. Queue script
`artifacts/peer_review_2026-11-20/phase_b/queue.sh` (sha256 `d51d3b371218f991f3b990b60651e059cf86d8e1d1bb4dd32e8a5f775984048e`), staged on pc38; it is
launched by hand when the primitive-count CSP job has ended.

## Phase B: launch record (2026-11-26, before launch)

Owner, 2026-11-26: "start Phase B on pc38 when that finishes". The primitive-count CSP job ended
at 12:19 UTC (its output written). Free-memory check on tcm-pc38 at 12:21 UTC: 59 MiB of 16311 MiB,
0 %, no compute process. The queue `artifacts/peer_review_2026-11-20/phase_b/queue.sh` is started
by hand from `tcm-pc38:/tmp/<user>-ca-phaseB-20261126` (code fingerprint `8f9a2a22...`, canonical
store and pins staged after SB1). One queue: the gate run (A00, seed 20261030) first, then
replicate-major order; `touch out/STOP` stops it before its next step; a failure stops it.

## Result: CSP of the default protocol on the primitive-count track (run 2026-11-26, read 2026-11-26)

tcm-pc38 GPU, 2026-11-26 09:52-12:19 UTC (8835 s), 300 cases, no error. Outputs in
`artifacts/peer_review_2026-11-20/phase_a/results/`: `csp_primitive_track.json` (sha256
`b0e7ee99...`), `.jsonl` (`93433ff1...`), `.log` (`02af35fe...`), `csp_primitive_report.json`.

Stops: **SD0 passes** (no request error in either arm: the supports agree); **SD1 passes** (all
150 top-20 searches certified); **SD2 passes** (no inconsistent replay in the 150 iid cases);
**SD3 passes** (all 300 cases).

Predictions (50 validation records, 3 replicates):
- P-D1 (match@20): **not shown (N).** top20 0.327 against iid 0.313; mean d = +0.013, SE 0.016
  (ratio 0.81). Per replicate 15, 17, 17 against 15, 17, 15 of 50; 4 records gain, 2 lose, 44 tie.
- P-D2 (match@1): **supported (S).** 0.173 against 0.107; d = +0.067, SE 0.027 (ratio 2.47). Per
  replicate 9, 8, 9 against 4, 6, 6; 8 records gain, 1 loses (sign test p = 0.020).

Reported (top20 against iid): consensus 0.180 against 0.180; match per attempt 0.102 against
0.111 (d -0.009, SE 0.010); target class attempted 0.38 against 0.32 (+0.06, SE 0.04); distinct
tables 12.7 against 15.0; matching attempts per record inside the target class 1.10 against 1.77
(-0.67, SE 0.28), outside it 0.95 against 0.45 (+0.49, SE 0.17). The allocation puts on average
4.7 attempts on its top class and uses 10.7 classes per case. Sampling 13.6 s per case.

### What the result shows and what it does not
- **The condition already concentrates the i.i.d. law.** Under the primitive-count condition the
  i.i.d. baseline reaches match@20 0.313, against 0.200 on the reduced-formula track. Fewer
  admissible classes remain, and twenty i.i.d. draws already cover most of the useful ones.
  The allocation adds no detectable match@20 here (+0.013 ± 0.016), and it does not lose any.
- **The best single answer improves.** The allocation's first attempt, on the most probable
  class, matches 17 % of the time against 11 % for an i.i.d. first draw (+6.7 points, 2.5 SE). As
  on the other track, it equals consensus.
- **The allocation spreads more than i.i.d. here.** With s = 0.443 the greedy rule caps the top
  class at about 4.7 attempts, while i.i.d. draws give it more when it dominates. The allocation
  finds fewer matches inside the target class and more outside it; the net match@20 is
  unchanged. A track-specific s (measured on this track's oracle-cover attempts) might move
  this; it is not measured.
- **Consequence (registered):** P-D1 is (N), so the owner decides whether `top-classes-v1` stays
  the default on the primitive-count track. On this evidence it is not worse at match@20 and
  better at match@1.

## Owner decision: the top-class allocation stays the default on the primitive-count track (2026-11-26)

Owner, after the primitive-count result (P-D1 not shown, P-D2 supported): "Keep it".
`top-classes-v1` remains the default CSP protocol on both tracks; no code changes. Basis: on the
primitive-count track it is not worse at match@20 (+0.013, SE 0.016) and better at match@1
(+0.067, SE 0.027); on the reduced-formula track it is better at both. `iid-v1` stays available
(`--cover-protocol` / `--csp-cover-protocol`).

## Phase B: stop SB0 (gate, read 2026-11-26)

**SB0 passes.** A00 at seed 20261030 trained on tcm-pc38 from 12:21 to 12:50 UTC (scored by 12:55)
and reproduces the stored periodic-A/B control `r3/ab_periodic/control_s20261030` in all 120
validation evaluations, bit for bit. Today's merged code, with all five agent options at their
defaults, the default CSP protocol and the Phase A code, therefore trains the cover selector
exactly as the frozen snapshot of 2026-11-10 did, on the same host. The queue continued with the
other 11 runs (about 33 min each with scoring; expected end about 19:00 UTC).

## Owner decision: the full MP-20 corpus is approved for training (2026-11-26)

Owner, 2026-11-26: "Yes, approve the full MP-20 corpus", in answer to "Approve the full MP-20
corpus for training, so we can run the standard benchmark?". This lifts the 512-row pilot limit
of the research training use (approved 2026-10-12/17) to the full MP-20 corpus (45,229 rows of
the CDVAE MP-20 selection of Materials Project). The purpose is the standard benchmark: the
historical random split, all 9,046 test structures, match@1, match@20 and RMSE with the
benchmark's matcher settings, next to the composition-disjoint split. Downloading any file still
needs the owner's explicit approval, naming the file, the source and the size.

## Phase D: the standard MP-20 benchmark, plan (2026-11-26; nothing is measured yet)

Data: the CDVAE MP-20 CSVs already acquired on 2026-09-13 (`data/benchmarks/mp20-cdvae-f857f598`,
commit f857f598, sha256-pinned): 27,136 train, 9,047 validation and 9,046 test rows (45,229 in
all). No download is needed. The pilot's 512 rows were drawn from `train.csv` only, so every
pilot number (including its "test" partition) comes from MP-20's training split.

Engineering (three agents in worktrees `.claude/worktrees/d{1,2,3}-*`, from snapshot
`aaf98ec`):
- d1: a full-corpus source bundle and reviewed manifest, an upstream split mode (the CDVAE
  assignment, with a declared rule for cross-partition duplicates), and a full-corpus compile
  entry point.
- d2: an opt-in parallel, deterministic and resumable compile. A single core would need about
  25 h for 45k rows.
- d3: an opt-in attempt export from the harness; pymatgen StructureMatcher scoring (stol 0.5,
  ltol 0.3, angle_tol 10; match rate and RMSE at 1 and k attempts, as CDVAE and DiffCSP define
  them) beside the certified matcher, including mirror images; DNG metrics that need no new
  package. Compositional validity (smact) and coverage (matminer) would need installs, which
  the owner decides.

Then:
- compile the full corpus on tcm-pc10 CPU;
- train at scale (research-medium first; schedule and validation cost to be set, review m3);
- register the benchmark run: both tracks, the default top-class protocol, i.i.d. reported
  beside it, on the upstream split and on the composition-disjoint split;
- evaluate all 9,046 test compositions. About 25 s per composition now, so about 63 GPU-hours
  on one RTX 5060 Ti before any batching across compositions.

Housekeeping, 2026-11-26: the Mac's disk is 98 % full and iCloud evicted three Phase A result
files. All three were restored and verified against their recorded sha256 (two from pc10's
copies; `csp_allocation.json` rebuilt from its intact journal, byte-identical). pc38's `/tmp`
was wiped by its reboot, so results must be copied off the hosts promptly.

## Result of Phase B: selector factorial (run 2026-11-26, read 2026-11-27)

tcm-pc38 GPU, 2026-11-26 12:21-18:52 UTC: 12 runs, each about 28 min of training plus 4 min of
scoring, no error. Outputs in `artifacts/peer_review_2026-11-20/phase_b/results/runs/` (class-NLL
scores, selection histories, evaluations, contracts, queue log; report `phase_b_report.json`
sha256 `2e371725...`). Checkpoints stay on pc38's `/tmp` only.

Stops:
- SB0 passes for every seed. All three controls (A00 at 20261030, 31 and 32) reproduce their
  stored periodic-A/B controls in all 120 validation evaluations, bit for bit.
- SB1 passed (before training).
- SB2 passes. For all six default-store runs, the scorer's mean validation table NLL equals the
  run's own within 1e-5 (largest difference 9e-6).
- SB3 passes: all 12 runs and scores are present.

Predictions (test, 50 records, class NLL averaged over seeds; SE over records):
- P-B1 (C1, class-canonical labels): **not shown (N).** e1 = -0.020, SE 0.032 (ratio -0.63);
  per seed -0.026, -0.067, +0.033. Head part +0.017 (SE 0.010), row part -0.037 (SE 0.032).
  Validation: -0.019 (SE 0.034).
- P-B2 (C2, group-first order): **not shown (N)**, by the registered rule: e2 = +0.305, SE 0.159,
  ratio 1.92 against the required 2. It is above the size of 0.10, and positive at every seed
  (+0.275, +0.292, +0.350). Head part +0.256 (SE 0.153), row part +0.050 (SE 0.059). Validation:
  +0.206 (SE 0.173). Each run's own selected validation table NLL (default store) is lower with
  group-first at every seed: 6.988 against 7.409, 7.123 against 7.252, 7.180 against 7.323.
- Interaction: +0.001 (SE 0.026) on test.

Arm means (test class NLL): A00 6.961, A01 6.655, A10 6.980, A11 6.675.

### What the result shows and what it does not
- **Canonical labels do not change the class-level prediction.** Trained on origin-rule labels,
  the selector already predicts the class mass as well as when trained on canonical labels
  (difference -0.02 +/- 0.03). The 0.6-0.9 nats of "label penalty" of Phase A is in the table
  NLL, not in the class NLL. Sampling is where class-level thinking paid, and the default CSP
  protocol already allocates by class. C1 is not adopted for run 3 (it stays opt-in).
- **Group-first is the strongest selector lever measured so far, but it does not pass the
  registered bar.** The gain is about 0.3 nats, consistent across seeds, mostly in the head
  factor (the group and multiplier), as the C2 analysis predicted. Its uncertainty comes from
  heterogeneity between records, not from seeds. With 50 test records the 2-SE bar is 0.32
  nats, and the observed 0.305 falls just short. By the rule it is not adopted for run 3. The
  full-MP-20 benchmark (9,046 test records, a standard error about 13 times smaller) is the
  place to settle it, as a registered arm.
- **Not shown:** CSP accuracy under either lever; the geometry field under canonical labels;
  the masked-law against Bayes-conditional choice of group-first.

## Phase D: full MP-20 source bundle and reviewed manifest (built 2026-11-27)

tcm-pc10 CPU, 2026-11-27 06:28-06:40 UTC, `~/crystalatlas-mp20full-20261127/` (a new folder in
the shared home; the moved project tree is only read). Code fingerprint `76c025d8...` (101
files), equal on the Mac and pc10, after the broad test run (242 passed, 0 failed). Source: the
five pinned CDVAE files copied from the Mac with identical sha256 (README `b3ba7e47...`,
acquisition `3efeb934...`, train `133bab58...`, val `7b5f4085...`, test `dd605c75...`).

- Bundle `mp20-full-historical-unresolved-v1`: 45,229 records, 45,241 artifacts; external pin
  sha256 `e096c798ea053a5373bd881451894f8c001a91fe8ebb06fe131180ae5acdb105`; unresolved source
  manifest fingerprint `6ef39fc2...` (sha256 `ccf4f572...`); as built, `training_authorized`
  false.
- Reviewed manifest (`declare_reviewed_source.py`, the pilot's procedure): sha256
  `4c5809cbabdbaf060c7c6b356e903c09ed7739a688ce348c98fb36cc492e3df3`, fingerprint
  `d2b4e876f8cd7f743e314db1c33b37218716daa444ea3117c2df09c5907c305d`; training use allowed
  (owner decision 2026-11-26), other uses unresolved; review record
  `artifacts/research_full_2026-11-26/RESEARCH_USE_REVIEW.md` (sha256 `c470e69f...`).

Copies of the pin, the logs, the decision receipt and the reviewed manifest are in
`artifacts/research_full_2026-11-26/build/`. Next: the compile with the parallel option once it is
merged; one process would need about 21-24 h.

## Phase D: the parallel compile at 12 workers reproduces the v7 store (2026-11-27)

Code fingerprint `69d2f0bd...` (102 files: d1, d2 and d3 merged, combined tests 251 passed, 0
failed). On tcm-pc10, `compile_mp20_research_v7.py --workers 12 --work-directory /tmp/...` ran over
the 512-row pilot: 504 accepted and 8 rejected, as before. The store's build fingerprint
`44ac7f07...` and storage fingerprint `4bebe6df...` **equal the v7 pins** used by every pilot
training run. The parallel compile is deterministic at 12 workers on Linux.

Time: 377 s in total, against 961 s serially on the same host the day before. The row stage took
255 s of wall time for 1730 s of row computation, about 3.4 s per row against about 1.6 s serially.
pc10 has 6 physical cores with 2 threads each, and one row took 141 s. The 512-row work directory
is 8.3 MB. For the full 45,229 rows this extrapolates to about 5-7 h and about 0.7 GB of work files
on pc10's local disk.

## Phase D: first full compile lost to a pc10 reboot; restarted on pc38 (2026-11-28)

The first full compile (pc10, 12 workers, started 2026-11-27 07:00 UTC) stopped at 24,192 of 45,229
rows (1,512 of 2,827 chunks, 6,756 s into the row stage). pc10 rebooted at about 09:00 UTC
(uptime 17 h 55 min at 02:57 UTC on 2026-11-28). The log has no Python traceback, and memory was
not the cause (51 GB free after the reboot). The reboot wiped `/tmp` and with it the resumable
work directory, so no chunk survives and no receipt or store was written.

Restart, 2026-11-28: pc10 is saturated by other users' long jobs (load 20 on 12 threads), and pc38
is idle (4 physical cores at 3.5 GHz, 41 GB available). The compile is rerun on pc38 with
`--workers 4`. Its work directory is `~/crystalatlas-mp20full-20261127/work` on the shared home,
where `flock` was tested and works, so a reboot can no longer lose finished chunks; rerunning the
same command resumes. Same code (fingerprint `69d2f0bd...`, on the shared home), inputs,
destination and receipt paths as the first attempt.

## Phase C: E1 screens of C4, M3 and M2, and the run-2 phase flip (registered 2026-11-28, before any of their numbers was computed)

Owner approval 2026-11-28: "yes, start 1, 2 and 3 on pc10", in answer to the proposal to use
pc10's idle GPU for (1) the C4 arms on the F10 toy E1 with the M3 band-limited arm, (2) the M2
oracle-distillation arm on E1 and (3) the M3 phase-flip check on run 2. The control arm below
was added at registration; it reruns the A-F10L subject so that the arms can be compared with
the stored references.

New code since the merge record (`phase_bc/INTEGRATION.md`), nothing committed:
- `TinyFlowOracle.velocity_at_times`: the exact marginal velocity with one time per state (the
  oracle's own `velocity` takes one time per call). The lattice part is the same elementwise
  arithmetic; the torus series is summed directly over its modes in the given basis (the phase
  `n . a` is invariant under the LLL frame change).
- `train_on_toy(target=..., oracle=..., log_every=...)`, targets `sampled` (default),
  `rao-blackwell` (the objective with `cfm_target="rao-blackwell-v1"`) and `oracle`. The oracle
  target draws `(t, q_t)` from `oracle.sample_paths` (the production path law on the toy, the
  sampler A-F10L's `rho_v` uses) on a CPU generator seeded with the run seed, and regresses the
  field on `oracle.velocity_at_times` in the production loss metric
  (`conditional_flow_matching_loss`, unit block weights, as the objective). The M2 note's design
  ("v*(X) at each path state") does not say which path sampler; the population minimizer is the
  same (theory 2.9).
- Default bit identity: a one-off capture before and after the change (tiny E1 and E2 models,
  float64 and float32, 3 steps) gives bitwise-equal losses and field states.
  `tests/test_oracle_distillation.py`: 11 passed (per-time oracle against the scalar one to
  1e-12 on four toys including an unreduced basis and the `cartesian-v2` kernel; the
  `rao-blackwell` and `oracle` losses against independent computations on the same draws; a
  40-step distillation lowers `rho_v`; validation).
- `phase_bc/c4_e1_lattice_gain.py --target` (and `--log-every`); its `--self-test` now takes two
  training steps so that the target is exercised. The queue takes `ARM:FEATURES[:TARGET]` and
  the moved venv path.
- `phase_c/m3_run2_phase_flip.py` and `tests/test_phase_c_m3_run2.py` (3 passed: the field is
  read at `t + shift` exactly once in both samplers, shift 0 changes nothing, the field is
  restored afterwards; the decision rule and the replay gate).
- Code fingerprint `2b8faedc46f4b31b1caaa8747d5a69babf5a88bee5687b5a2f811ca16ec30892`: sha256
  of the sorted (`LC_ALL=C`) `sha256  path` lines of every `.py` file in `src/`, `scripts/` and
  `tests/` plus the seven Phase C inputs (the F10 harness, `phase_a_gpu.py`,
  `selector_phase_a.py`, the stored `phase_a_gpu.json`, the E1 runner and queue, the run-2
  script); 259 files. It must be equal in the host's copy before launch.

### E1 screens (development use: E1 is not held out; A-F10L ran it on 2026-10-26)

Everything except the arm is the A-F10L protocol of `evaluate_heldout_f10.py`: the subject
model (`truncated-v1` lattice head, `normalizer-v3`), the toy E1 (Pa-3 8c, three records,
sigma_z 0.2, sigma_eta 0.12), 30 000 steps of batch 256, Adam with a cosine from 1e-3 to 1e-5,
float32 on CUDA, 32 768 forward draws through 64 RK4 steps, the thresholds (z-TV <= 0.08,
relative z moments <= 0.03, Fourier <= 0.025, outside window <= 0.005) and the verdict.
Seed 0 only: these are screens. The runner then casts the field to float64 and reports the
step-count, phase-flip, spectrum and stiffness diagnostics (`c4-m3-lattice-time.md`, section 7).
References, A-F10L E1 on tcm-pc10 (`heldout_a_f10l/heldout_E1.json`): seed 0 z-TV 0.09468,
lattice `rho_v(0.9)` 0.1115, `mean_loss_last_1000` 9.490149622917174; seed 1 0.09299 and
0.1120; oracle control z-TV 0.00485; Monte Carlo SE of z-TV about 0.0055.

| arm | `--arm` | `--time-features` | `--target` | change from the subject |
|---|---|---|---|---|
| M3 | baseline | band-limited-v1 | sampled | time features f_k = 1..8 |
| C4 (i) | gain-48 | dyadic-v1 | sampled | \|A_kl\| <= 8 |
| C4 (ii) | exact-bound | dyadic-v1 | sampled | \|A_kl(t)\| <= 4/3 + 1/(1 - t + 0.2) |
| M2 D | baseline | dyadic-v1 | oracle | target v* on oracle path samples |
| control | baseline | dyadic-v1 | sampled | none (the A-F10L subject) |

No arm changes a parameter shape or the initialization's draws, so all start from the same
weights. D's training draws differ from the others' (CPU generator, oracle sampler).

**Control.** Expectation: it reproduces A-F10L seed 0 bit for bit (`mean_loss_last_1000` and
z-TV equal to the stored values), the merged opt-in changes having bit-identical defaults by
their CPU gates. If it does not, the arms are compared with the control instead of the stored
references, and the difference is reported.

**H-C4 (the review's).** Prediction: z-TV < 0.08 in at least one of C4 (i) and C4 (ii).
Falsifier: z-TV >= 0.08 in both; then the lattice-head cap is not the cause of E1's z
under-fit and C4 is rejected as its explanation. Secondary, in an arm that passes: lattice
`rho_v(0.9)` < 0.05 (0.11 at the cap). A pass is a screen: a claim needs seeds 1 and 2 (A-F10L
requires every seed) and then fresh toys under a new amendment, each registered first, with no
threshold change. Expected in advance (section 3.3 of the note): arm (ii) leaves 0.49 % of the
(t, z) mass beyond its cap on E1, arm (i) none.

**H-M2 (D arm).** Prediction (C4's reading, from `m2-rao-blackwell.md` section 7): D fails,
z-TV > 0.08, with lattice `rho_v(0.9)` >= 0.08. Falsifier: D passes (z-TV <= 0.08); then the
target noise, not the head cap, limits E1, and seeds 1 and 2 decide (registered and approved
separately). The note's prediction is over three seeds ("at least 2 of 3"); with seed 0 alone a
failure is consistent with C4 but does not confirm it, which C4's own arms test directly.
Reading of the four main arms together: C4 passes and D fails, the cap; C4 fails and D passes,
the estimator; both pass, either change alone suffices on seed 0; both fail, neither, and the
M3 arm's z-TV and the diagnostics are the next evidence.

**H-M3 on E1 (M3 arm).** Predictions on the trained field: (a) median phase-flip ratio
`D_64 / D_256` <= 3; (b) energy fraction near 64 and near 128 cycles <= 1e-4 each, at both state
times; (c) median `r` <= 1.5 and median `S` >= 1.5. Falsifier: any of (a)-(c) fails; then
band-limiting the inputs does not remove the step-count artefact on E1, and the stiffness probe
says whether the error is stiffness. No direction is registered for its z-TV. For the dyadic
arms the same statistics are reported without a prediction.

### Run-2 phase flip (H-M3 on the production field)

Inputs as G2: checkpoint `r3/v7_medium_run2/after-geometry.pt` (sha256 `119e249a...ba756`),
mixed-v1 sampler, float32, the 50 validation records of the v7 store, 4 attempts each, request
seeds `case_seed(20261530, record_id)`. Per attempt: unshifted solves at 63, 64, 65, 66 and 256
steps, and solves with the field read at `t + d` and `t - d`, `d = 1/256`, at 64 and 256 steps;
the sampler is unchanged (a wrapper shifts the time argument of the field's two entry points).

Replay gate (read first): the unshifted 64-, 65- and 66-step solves reproduce G2's stored
`latent_64_65` and `latent_65_66` (relative difference <= 1e-6) and decode stages for all 200
attempts. If it fails, no summary is written and nothing is read.

Primary statistic: the median, over attempts that decode in all nine solves, of
`D_64 / D_256` with `D_N = |(q_N(+d) + q_N(-d)) / 2 - q_N(0)|` (latent norm, torus part by the
shortest lift). Decision: "aliasing" if the median is >= 10, "no aliasing" if <= 3, otherwise
"inconclusive". Calibration (the note's scalar toy): dyadic features 17 to 518; band-limited
features at every stable stiffness 0.33 to 1.4. Prediction (the review's M3, G2's reading):
"aliasing". Falsifier: median <= 3; then G2's ratio of 3.10 did not come from the commensurate
time features, and the band-limited option is not supported as the fix for run 2's field.
Reported without thresholds: the median spike ratio `S = |q63 - q65| / |q64 - q65|` (one-sided:
below 1 supports aliasing, 1 or more does not exclude it), the replayed `rho`, the errors
`E_N = |q_N - q_256|` and `E_64 / E_65`, the Cartesian 64-to-256 displacement, outcome flips,
and the fraction of attempts with a ratio of 10 or more. Limits: 256 steps divides neither 64
nor 128, so RK4 is exact there for pure-time features, but it does not resolve 128 cycles
(f h = 1/2); the Jacobian probe is not run on run 2, and `E_N` stands in for stability (an
unstable 64-step RK4 would give `E_64` of order one).

What it decides: with "aliasing", the full MP-20 training should use `band-limited-v1` time
features, which is an owner decision; no default changes here.

### Hosting

tcm-pc10 GPU, after a free-memory check (08:00 UTC: 79 MiB in use of 15 934 MiB, utilisation
0 %, no compute process; CPUs oversubscribed by other users, load 20 on 12 threads). Code in a
new folder `~/crystalatlas-phasec-20261128/code` on the shared home, the moved venv
(`<shared-tree>/crystalatlas-gpu-20261025/venv`, read-only), run-2 inputs read
from the moved tree; outputs in `~/crystalatlas-phasec-20261128/{e1,run2}`. Two E1 queues run
side by side, each one arm at a time, each checking `e1/STOP` and at least 6000 MiB free before
every arm, stopping on any failure and starting nothing else: queue A runs M3 then C4 (i);
queue B runs D, then C4 (ii), then the control. The run-2 check is one job without a queue.
Plumbing smoke tests before launch, not part of the measurement: the runner's `--self-test` for
the four arm types (CPU, tiny field, two steps, numbers meaningless) and the run-2 script on one
training record (`--partition train --limit 1`), which reads no registered record.

Expected cost: about 2.2 h per E1 arm plus about 0.5 h of float64 diagnostics when pc10 was
quieter (A-F10L: 7877 s and 8087 s per seed), so about 6-9 h of wall time for the two queues,
more under the current CPU load; the run-2 check is about 1154 step-units per record against
G2's 195, about 2 h (G2's part took 19 min).

Regression check before launch (Mac, 9 files: `test_flow_oracle`, `test_flow_oracle_learned`,
`test_rao_blackwell_targets`, `test_sampling_ode_steps`, `test_oracle_distillation`,
`test_phase_c_m3_run2`, `test_time_features_band_limit`, `test_lattice_gain_schedule`,
`test_mutation_suite_manifest`): 96 passed, 1 skipped (CUDA), 1 xfailed (the strict M3
expectation), 0 failed. The host copy's fingerprint equals `2b8faedc...` (259 files).

## Phase C: launch record (2026-11-28)

Launched on tcm-pc10 at 08:27 UTC after a free-memory check (08:27:12 UTC: 79 MiB of 16 311 MiB
in use, utilisation 0 %, no compute process; load average 19.9 from other users' CPU jobs):
`run2.sh` (one job, 08:27:20), queue A (`baseline:band-limited-v1`, then `gain-48:dyadic-v1`;
first arm 08:27:20, 15 855 MiB free) and queue B (`baseline:dyadic-v1:oracle`, then
`exact-bound:dyadic-v1`, then the control `baseline:dyadic-v1`; first arm 08:27:40, 15 456 MiB
free). Folder `~/crystalatlas-phasec-20261128` (`e1/`, `run2/`, `logs/`); `touch e1/STOP` stops
both queues before their next arm.

Changes between the registration and the launch, made before any registered number existed:
- The first smoke run failed: the code copy had only `.py` files, and the full catalogue needs
  the pinned spglib tables in `src/crystalatlas/_data/` (4 files, fingerprint `47077b64...`,
  equal on both sides). They were copied and the smoke rerun.
- The E1 runner's phase flip now also reports the per-draw ratio `ratio_D_64_over_D_256`.
  Before, it reported only the quantiles of `D_64` and `D_256` separately, so the registered
  statistic of H-M3 (a), the median of the per-draw ratio, could not be computed.
- New `phase_c/phase_c_report.py` (`tests/test_phase_c_report.py`, 3 passed), which applies
  the registered rules mechanically.
- Code fingerprint at launch `2ef6b4cc24a3368852e9fe96b3e00aac70256fd8e9070542320efddc14e25856`
  (261 files: the registered set plus the report script and its test), equal on the Mac and in
  the host copy.

Smoke tests (08:20-08:26 UTC, both exit 0): the runner's `--self-test` for the oracle arm on the
host's CPU (plumbing; z-TV 0.594, meaningless), repeated on the Mac with the per-draw ratio;
and the run-2 script on one training record (`--partition train --limit 1`, 4 attempts, 149 s
of solves after a 223 s bind; 2 560 shifted field calls). **Disclosure:** the training-record
smoke printed its summary: median per-attempt `D_64 / D_256` 87.8 (quartiles 26.1 and 147.4),
decision "aliasing", median `S` 2.02, median `rho` 0.92. Training records are not registered
data, and the thresholds and prediction above were written before this was seen. From the
smoke's timing, the validation run takes about 2.1 h.

Owner decision 2026-11-28 (after the launch): "keep the control arm". The control
(`baseline:dyadic-v1`, sampled target, seed 0) stays last in queue B, as registered.

## GPU throughput and scaling (2026-11-28; engineering, no registered quantity)

In answer to the owner's "make sure you utilize the best of our resources and also our code is
highly scalable using gpus". Speed only, on training-partition records, run 2's checkpoint,
tcm-pc38 GPU while the full compile used its four cores
(`phase_c/profile_gpu_v7.py`, log `~/crystalatlas-phasec-20261128/logs/profile_pc38.log`).

| CSP sampling, attempts per solve | 20 | 80 | 320 |
|---|---|---|---|
| attempts per second | 1.39 | 2.13 | 2.42 |
| GPU busy (NVML utilization) | 19 % | 51 % | 56 % |

| training, run 2's configuration | batch 16 | batch 64 |
|---|---|---|
| composition: s/step, records/s, GPU busy | 0.23, 70, 8 % | 0.68, 93, 8 % |
| cover | 0.41, 39, 8 % | 1.25, 51, 9 % |
| geometry | 0.28, 58, 16 % | refused: dense workspace 2.95 GB over the 2.0 GB budget |

Both are bound by host-side work in the GPU process, not by the GPU. A first attempt that traced
every CUDA kernel with `torch.profiler` grew to 39 GB of pc38's 46 GB and was stopped; the
compile's four workers were unaffected (38 080 rows done, no error), and busy time is now
sampled from NVML.

Exact sharding of the CSP evaluation: `evaluate_csp_research_v7.py --shard I/N` (every N-th
record of the selection from the I-th; recorded in the header) and
`scripts/merge_csp_shards_v7.py` (checks one header, indices 0..N-1, that the record lists
rebuild the recorded selection by size and sha256, and each shard's exact case set; orders the
cases as one run, recomputes the summaries, merges the structure exports). A case depends only
on its record, track, protocol and checkpoint, so the merge is one run's result:
`tests/test_csp_shards_v7.py` (2 passed) checks equal cases and summaries (up to wall times) and
bit-identical exported structures; 28 CSP tests pass.

Cross-host bit identity: run 2's sampler on one training record (4 attempts, 9 solves each:
`m3_run2_phase_flip.py --partition train --limit 1`) gives bit-identical rows on tcm-pc10 and
tcm-pc38 (2026-11-28, 10:08-10:13 UTC). Shards of that code path from the two hosts can be
merged.

Provenance note, Phase C (2026-11-28, 10:32-10:33 UTC): while preparing the training-speed work
below, three changed files (`tokenization.py`, `training_objectives.py`, `train_research_v7.py`;
their defaults bit-identical) were synced by mistake into the Phase C code folder. The launch
versions were restored about a minute later: rebuilt by reversing the edits, each equal to its
registration hash, and the folder's fingerprint is `2ef6b4cc...` again. No arm started in that
window (the queue logs show only the two 08:27 launches), and running processes import their code
at launch. The scaling work now has its own folder, `~/crystalatlas-scaling-20261128`.

## Result of Phase C: M2 oracle-distillation arm on E1, seed 0 (run 2026-11-28, read 2026-11-28)

tcm-pc10, queue B, 08:27-10:36 UTC (training 3263 s; A-F10L's sampled objective took 7877 s),
no error. Output `phase_c/results/E1_baseline_dyadic-v1_oracle_seed0.json` (sha256
`c2caf86a...`). Arm: the A-F10L subject (`baseline`, dyadic time features, |A_kl| <= 4/3),
target `oracle`.

| | z-TV | rel. z mean | rel. z second | Fourier max | outside | lattice rho_v(0.9) | verdict |
|---|---|---|---|---|---|---|---|
| D, oracle target | **0.0055** | 0.0101 | 0.0008 | 0.0069 | 0.0 | **0.0001** | **pass** |
| A-F10L seed 0, sampled (reference) | 0.0947 | | | | | 0.1115 | fail |
| oracle control (floor) | 0.0048 | | | | | | |

`rho_v` (total) is at most 1e-4 at every registered time, the torus part 0.0198 at t = 0.99.

**H-M2 (C4's prediction for D, "D fails"): falsified on seed 0.** z-TV 0.0055 is at the oracle
control's floor (Monte Carlo SE about 0.0055), against 0.0947 with the sampled target. With the
same field, the same lattice cap and the same budget, the exact target removes E1's z under-fit:
on this toy the head cap does not limit the representation, and the sampled target's noise
limits the estimate. As registered, this is a screen: seeds 1 and 2 decide, and they need a
registration and the owner's approval. Not shown: why the cap does not bind. One possible
reason, not tested: the slope of the lattice velocity also comes from the bounded term
`R tanh(.)` (R = 8), whose state dependence the per-entry cap on `A` does not bound.

Diagnostics, reported without a prediction for this arm: median per-draw `D_64 / D_256` 2.41
(p90 4.57), median `r` 0.96, median `S` 1.11; time spectrum energy near 64 and 128 cycles 0.0
(to 1e-6) at both state times, 99.998 % at most 8 cycles: trained on the exact target, the
dyadic-feature field learned a smooth time dependence. Stiffness: largest `-Re(lambda) h` 15.0,
3 of 64 steps beyond the RK4 real-axis limit 2.785, without visible endpoint error.

What follows (owner decision): seeds 1 and 2 of D; the `rao-blackwell` arm (R), the target
noise reduction that production data allow, since the oracle exists only for toys.

## Phase C: M2 oracle-distillation arm, seeds 1 and 2 on E1 (registered 2026-11-28, before either seed ran)

Owner request 2026-11-28: "register seeds 1 and 2 for the oracle arm". These are the seeds that
decide the seed-0 screen above (A-F10L's rule: a pass needs every seed).

Protocol: exactly seed 0's (A-F10L protocol, `--arm baseline --time-features dyadic-v1 --target
oracle`, 30 000 x 256, float32 CUDA, the same diagnostics), from the unchanged Phase C code
(folder fingerprint `2ef6b4cc...`), one process: `c4_e1_lattice_gain.py E1 ... --seeds 1,2
--stop-file e1/STOP`, seed 1 then seed 2, the JSON rewritten after each seed. Host tcm-pc38
(GPU free at 10:55 UTC: 15 442 MiB; the full compile is finishing its last chunks there). Seed 0
ran on tcm-pc10; each seed is read against the fixed thresholds, so the reading needs no
cross-host bit identity (the sampler's was shown on 2026-11-28; the trainer's is not checked).
References with the sampled target: A-F10L seed 1 z-TV 0.0930, lattice rho_v(0.9) 0.1120
(A-F10L ran no seed 2); oracle control 0.0048; Monte Carlo SE of z-TV about 0.0055.

**Hypothesis (from seed 0): on E1 the sampled target's noise, not the lattice-head cap or the
representation, limits the z-marginal.**

Prediction, each of seeds 1 and 2: (a) the A-F10L verdict passes, in particular z-TV <= 0.08;
(b) z-TV <= 0.02, about three Monte Carlo SE above the oracle floor (seed 0: 0.0055); (c)
lattice `rho_v(0.9)` <= 0.01 (seed 0: 0.0001; sampled target 0.11).

Decision: **confirmed on E1** if (a) holds on both seeds (with seed 0, all three pass, the A-F10L
rule); "at the floor" in addition if (b) and (c) hold on both. **Falsified** if z-TV > 0.08 on
either seed: the seed-0 pass was not robust, and the explanation is not supported. Either way,
E1 is development data: a claim needs fresh toys under a new amendment, registered first.
Reported without a prediction: the diagnostics of seed 0's entry, and the training time.

Launch record: `seeds12.sh` on tcm-pc38 at 10:55:59 UTC (15 430 MiB free; code fingerprint
`2ef6b4cc...` checked in the job itself), output `e1/E1_baseline_dyadic-v1_oracle_seeds1-2.json`.

## Phase C: two arms that test the target-noise reading on E1, seed 0 (registered 2026-11-28, before either ran)

Owner approval 2026-11-28: "Yes, register both", in answer to registering the Rao-Blackwell arm
and the batch-size arm on E1. Development use (E1 is not held out); seed 0 first; every pass is a
screen that needs seeds 1 and 2 and then fresh toys, each registered first. Everything not named
is the A-F10L protocol (as for the oracle arm), from the unchanged Phase C code (fingerprint
`2ef6b4cc...`). References: A-F10L seed 0 (sampled target, batch 256) z-TV 0.0947, lattice
`rho_v(0.9)` 0.1115; oracle arm seed 0 z-TV 0.0055; oracle control 0.0048; Monte Carlo SE about
0.0055. If the control arm does not reproduce A-F10L seed 0 bit for bit, both arms are compared
with the control instead.

**R: the Rao-Blackwell target** (`--target rao-blackwell`, i.e. `cfm_target="rao-blackwell-v1"`:
the exact conditional target `E[U | X, m]` given the record and the action; batch 256).
Hypothesis: most of E1's target noise is the base and endpoint-kernel noise that `E[U | X, m]`
removes; the mixture noise it keeps (which of the three records, and which of the four residual
actions, produced the path) is small on E1, whose records are at least 0.7 apart in z against
sigma_z = 0.2. Prediction: (a) z-TV <= 0.08; (b) lattice `rho_v(0.9)` <= 0.05. Falsifier: z-TV >
0.08; then removing the base and kernel noise is not enough, the mixture noise matters, and the
record-posterior mixture target (open item 2 of the M2 note, not implemented) is the next step.

**B4: four times the samples per step** (`--target sampled --batch 1024`; 30 000 steps, the same
learning-rate schedule). Hypothesis: with the sampled target, E1's error at batch 256 is limited
by the per-step gradient noise. Prediction: z-TV <= 0.06. The excess over the oracle floor
(about 0.090) falls by at least a third: to about 0.022 if the excess scales with the gradient
noise's variance, to about 0.045 with its standard deviation. Falsifier: z-TV >= 0.078 (not
below the reference by 3 Monte Carlo SE); then more samples per step at the same step count do
not help, the limit is not per-step noise (it may be the step budget or the schedule), and the
noise reading of the oracle arm needs revision. Between 0.06 and 0.078: partial, reported so.

Reported for both without a prediction: the full verdict, `rho_v` at every registered time, the
diagnostics and the training time.

Hosting: tcm-pc38 GPU, two single-process jobs from the Phase C folder, each checking `e1/STOP`
and at least 6000 MiB free before it starts, outputs
`e1/E1_baseline_dyadic-v1_rao-blackwell_seed0.json` and
`e1/E1_baseline_dyadic-v1_batch1024_seed0.json`. They share the GPU with seeds 1 and 2 of the
oracle arm. Expected cost: R about 3-4 h; B4 about 3-4 times as long per step (the sampled
objective's per-record work grows with the batch), so about 9-14 h.

Launch record: plumbing self-test of R on E1 (Mac CPU, tiny field, two steps; numbers
meaningless) passed. On tcm-pc38 (11:02 UTC; 13 867 MiB free): R
(`arm.sh E1_baseline_dyadic-v1_rao-blackwell_seed0 --target rao-blackwell`, 11:02:28) and B4
(`arm.sh E1_baseline_dyadic-v1_batch1024_seed0 --target sampled --batch 1024`, 11:02:43, 4.1 GB
on the GPU), both with code fingerprint `2ef6b4cc...` checked in the job.

## Phase D: the full MP-20 store is compiled (2026-11-28)

tcm-pc38, 4 workers, resumed work directory on the shared home; 27 471 s of wall time for the row
stage (106 056 s of row computation, slowest row 290 s), 29 750 s in all; no error. Receipt
`research_full_2026-11-26/compile/mp20-full-v7-compilation.json` (sha256 `f1e2fd64...`); store
`~/crystalatlas-mp20full-20261127/mp20-full-v7-store`; cover label policy `origin-rule-v1` (the
default). 44 023 of 45 229 rows compiled, 1 206 rejected:

| upstream partition | source rows | records | rejected |
|---|---|---|---|
| train | 27 136 | 26 449 | 687 (2.53 %) |
| validation | 9 047 | 8 771 | 276 (3.05 %) |
| test | 9 046 | 8 803 | 243 (2.69 %) |

No row was merged or moved between partitions (the published split is kept verbatim). Rejections
by reason: 538 symmetry or Wyckoff classification changing inside the frozen tolerance window,
186 primitive canonical vector sets over the resource limit, 172 canonical representatives on a
ranking-bin boundary, about 270 identity-guard ambiguities (an orbit parameter or metric
coordinate within its certified guard of a cell boundary), 36 with nu beyond the selector
vocabulary, the rest smaller. Overlap with train: 1 755 test records and 1 722 validation
records share a composition with a training record; none shares a polymorph.

Benchmark consequence: the standard denominator is all 9 046 test structures, so the 243
rejected test rows count as misses; the largest reachable match rate is 8 803 / 9 046 = 97.31 %.
The same holds for any code that refuses a structure; it is reported with every number.

## Result of Phase C: run-2 phase flip (run 2026-11-28 08:27-11:36 UTC, read 2026-11-28)

tcm-pc10, one job, exit 0. Output `phase_c/results/m3_run2_phase_flip.json` (sha256
`dafaf1e3...`). **Replay gate: passed** (200 of 200 attempts reproduce G2's stored distances and
stages; largest relative difference 0.0).

**Decision: "aliasing"** (registered rule: median D_64 / D_256 >= 10). Median per-attempt
D_64 / D_256 = 273 (quartiles 163, 444; 195 attempts measured), and 99.0 % of attempts are at
10 or more; toy calibration: dyadic 17-518, band-limited 0.33-1.4. **The prediction holds**; the
falsifier (median <= 3) is not met. Reported: spike S median 0.39 (below 1: q64 is the outlier),
replayed rho 3.10, E_64 / E_65 median 3.74; errors to the 256-step solution (median, latent)
63: 0.0058, 64: 0.0215, 65: 0.0063, 66: 0.0036; Cartesian 64-to-256 median 0.040 A against
0.012 A at 65 steps; 3 outcome flips. The 64-step solutions of run 2's production field carry an
aliasing error from the commensurate dyadic time features (f = 64, 128), about 3.5 times the
error of a neighbouring step count. What it decides (owner): the full MP-20 training should use
`band-limited-v1` time features; no default changes here.

## Owner decision: dense geometry workspace cap 8 GB for new runs (2026-11-28)

Owner, 2026-11-28: "raise the workspace cap to 8 GB" (decision D7 of
`research_full_2026-11-26/FULL_TRAINING_PLAN.md`; the 2 GB cap refused geometry batch 64, which
needed 2.95 GB). Implemented as a run-level value, not a new default: `train_research_v7.py
--geometry-workspace-bytes 8000000000` sets `NumericsConfig.max_geometry_workspace_bytes` in the
run's scientific config (and fingerprint), and every tool that rebuilds a run from its contract
(`run_config`: the CSP evaluator, the Phase A binder) reads it back. The numerics default stays
2 000 000 000, so run 2 and every earlier run rebuild with their stored fingerprints
(`tests/test_geometry_workspace_option.py`, 3 passed; 24 related tests pass). The cap also
sizes the sampler's padded chunks, so a run trained with 8 GB samples with larger chunks.

## Result of Phase C: M3 arm on E1, seed 0 (run 2026-11-28 08:27-14:08 UTC, read 2026-11-28)

tcm-pc10, queue A, no error (training 16 231 s). Output
`phase_c/results/E1_baseline_band-limited-v1_seed0.json` (sha256 `fe2b26e6...`). Arm: the
A-F10L subject with `band-limited-v1` time features, sampled target.

**H-M3 on E1: the prediction holds** (all three registered checks): (a) median per-draw
`D_64 / D_256` = 1.000 (<= 3; run 2 with dyadic features: 273); (b) energy near 64 and near
128 cycles 2e-11 and 3e-13 at both state times (<= 1e-4); (c) median `r` = 1.14 (<= 1.5; a smooth
field gives 1.08) and median `S` = 2.10 (>= 1.5). Stiffness: largest `-Re(lambda) h` 0.40, no
step beyond the RK4 limit. With band-limited inputs the trained field is smooth in time and the
64-step solution is in RK4's asymptotic regime.

Reported, no direction registered: z-TV 0.0932 (A-F10L verdict fails; the dyadic reference
0.0947), lattice `rho_v(0.9)` 0.1096 (0.1115). Band-limiting removes the step-count artefact and
leaves E1's z under-fit unchanged, as the oracle arm's reading (target noise) expects.

Together with run 2's "aliasing" result, this supports decision D1 of the full-run plan
(`band-limited-v1` time features); the decision is the owner's.

## Result of Phase C: M2 oracle arm, seeds 1 and 2 (run 2026-11-28 10:56-14:50 UTC, read 2026-11-28)

tcm-pc38, one process, exit 0. Output `phase_c/results/E1_baseline_dyadic-v1_oracle_seeds1-2.json`
(sha256 `cfb91311...`).

| seed | z-TV (<= 0.02) | lattice rho_v(0.9) (<= 0.01) | A-F10L verdict |
|---|---|---|---|
| 0 (read earlier) | 0.0055 | 0.0001 | pass |
| 1 | 0.0123 | 0.0012 | pass |
| 2 | 0.0154 | 0.0039 | pass |

**Decision: confirmed on E1, at the floor.** (a) holds on both seeds, so all three seeds pass,
A-F10L's rule; (b) and (c) hold on both. The falsifier (z-TV > 0.08 on either seed) is not met.
On E1 the exact target removes the z under-fit that the sampled target leaves (A-F10L: 0.0947 and
0.0930 on seeds 0 and 1): the limit is the sampled target's noise, not the field or its lattice
cap. E1 is development data; a claim needs fresh toys under a new amendment, registered first.
What it implies for production (where no oracle exists): the variance of the training target
is the lever, through the Rao-Blackwell target (R, running) and larger batches (B4, running).

## Phase C: C4 (ii) exact-bound arm on E1, seed 0 (run 2026-11-28 10:36-15:47 UTC, read 2026-11-28)

tcm-pc10, queue B, no error (training 14 428 s). Output
`phase_c/results/E1_exact-bound_dyadic-v1_seed0.json` (sha256 `3fb2eef1...`). Arm: lattice gain
`|A_kl(t)| <= 4/3 + 1/(1 - t + 0.2)`, dyadic time features, sampled target.

z-TV **0.1269** (A-F10L verdict fails on z-TV; the reference with the 4/3 cap 0.0947), lattice
`rho_v(0.9)` 0.1212 (0.1115). Worse than the reference, not better. Diagnostics (no prediction
for this arm): median phase-flip ratio 10.8, median r 4.53, median S 0.57 (the dyadic aliasing
signature), and the largest `-Re(lambda) h` along the 64-step trajectories 17.6, beyond the RK4
real-axis limit 2.785: the larger gain near t = 1 made the trained field stiffer than 64 RK4
steps integrate stably. **H-C4 is not yet read**: it needs C4 (i) (gain 48, running). If C4 (i)
also has z-TV >= 0.08, H-C4 is falsified, as registered.

### Training-step speed options, measured (2026-11-28, tcm-pc38; speed only, training records)

Three opt-in options, each recorded in the objective contract and each equal to the default to
rounding (tests: `test_fused_composition.py`, `test_fused_cover.py`, `test_batched_cfm_paths.py`;
the default is bit-identical to the pre-edit sources in all three phases): fused composition
loss (one network call per mixed batch instead of one per topology part), fused cover loss (one
selector call per memory-bounded chunk of parts, padded exactly), batched geometry paths. Plus,
bit-identical and always on: a codec cache of exact composition encodings and one device check
per objective call. Measured with run 2's configuration, mixed batching; the GPU was shared with
registered arms, so absolute rates are pessimistic, and each comparison below ran under the same
load (records/s):

| phase | batch 16 | batch 32 | batch 64 | batch 256 |
|---|---|---|---|---|
| composition, per-part (default) | 76 | | 93 | 78 |
| composition, fused | 296 | 452 | 718 | 815 |
| cover, per-part (default), same load as fused | 8.9 | | 10.1 | 10.1 |
| cover, fused | 79-107 | 139 | 175 | |
| geometry, per-record paths (default) | 48.8 | 59.7 | 65.8 | |
| geometry, batched paths | 58.0 | 69.4 | 69.8 | |

Geometry batch 64 runs with the 8 GB workspace cap (it was refused at 2 GB). The geometry phase
is now the bottleneck: its step time grows linearly with the batch from batch 32 on (per-record
draws, the padded-copy loop and the lattice metrics remain per record). Outputs in
`phase_c/results/scaling/`.

## Result of Phase C: R (Rao-Blackwell target) on E1, seed 0 (run 2026-11-28 11:02-17:29 UTC, read 2026-11-28)

tcm-pc38, exit 0 (training 19 126 s on a shared GPU). Output
`phase_c/results/E1_baseline_dyadic-v1_rao-blackwell_seed0.json` (sha256 `223b78b8...`).

z-TV **0.0913** (A-F10L verdict fails; sampled reference 0.0947, oracle 0.0055), lattice
`rho_v(0.9)` **0.1074** (0.1115; oracle 0.0001). **The registered falsifier holds** (z-TV > 0.08):
removing the base and endpoint-kernel noise is not enough on E1. What `E[U | X, m]` keeps -- which
of the three records, and which of the four residual actions, produced the path -- carries most of
E1's target noise: at t = 0.9 the three records' conditional targets differ by about 2.4 times
their z separation (0.6-0.8), and the oracle, which averages over records and actions, removes it.
As registered, the record-posterior mixture target (open item 2 of the M2 note, not implemented)
is the next step for E1. Diagnostics (no prediction): phase-flip ratio 47.7, r 3.51, S 0.36
(dyadic aliasing), largest `-Re(lambda) h` 22.4.

Caveat for production, not a registered reading: E1 has three records per context by design;
the R1_LOG pilot found the MP-20 lattice law at fixed composition and cover almost always one
record, where the record-mixture term is zero and `E[U | X, m]` is the whole conditional target.
Whether `rao-blackwell-v1` helps on MP-20 is therefore not settled by E1 (decision D2 stays open).

Geometry step, second round (2026-11-28): within `geometry_path_batching="batched-v1"` every period
basis is now validated once, row-wise, before the draws (which skip their own checks: the same
draws bit for bit, `test_a_prevalidated_basis_draws_the_same_bits`), and lattice metrics are
batched per lattice chart instead of per identical bridge (equal to rounding); always on and
bit-identical, the exact targets are cached as device tensors (clones returned). 149 regression
tests pass; the default is bit-identical to the pre-edit sources in all three phases. Batch 64 on
tcm-pc38 under one load (only B4 sharing the GPU; composition 719 and 739, cover 208 and 212
records/s in the two runs): geometry per-record 0.785 s/step, 73.5 records/s; batched 0.615
s/step, **93.8 records/s (+28 %)**. An earlier pair whose load changed mid-way (the R arm ended
between them) is discarded. Still per record: the residual-action draws (several host reads each)
and the float64 rank certificate's SVD on the GPU.

Geometry step, third round (owner, 2026-11-28: "Yes, do it", in answer to removing the
residual-action draw syncs at the price of a new random stream with the same law):
`geometry_path_batching="batched-v2"` draws each record's residual action as uniform digits of its
`ResidualActionTable` from the CPU stream (the global one, which the trainer checkpoints, when no
generator is given) and moves all actions to the GPU in one copy per step. Same law: over 400
draws per group element, the digit sampler and the legacy sampler both reach exactly the certified
group, each within a 6-sigma chi-square bound of uniform (`test_table_digits_draw_the_uniform_law_
of_the_legacy_sampler`); `batched-v1` keeps the legacy draws. 79 regression tests pass; the default
is bit-identical. Batch 64 on tcm-pc38 under the load of the earlier pair (composition 690, cover
214 records/s): geometry 0.590 s/step, **97.8 records/s**, against 93.8 for `batched-v1` (+4 %)
and 73.5 per record. The draw syncs cost little on a lightly loaded GPU; the stream change is
not worth 4 % for the full run, where `batched-v1` (the default's draws) is recommended.

## Result of Phase C: the last three arms and the registered readings (read 2026-11-29)

All Phase C jobs finished without error (queue A 19:00, queue B 20:22, B4 21:19 UTC on
2026-11-28). Report `phase_c/results/phase_c_report.json` (`phase_c_report.py`, sha256
`bf69f6df...`); outputs `E1_gain-48_dyadic-v1_seed0.json` (`5ad1ee7f...`),
`E1_baseline_dyadic-v1_seed0.json` (control, `1b86ece5...`),
`E1_baseline_dyadic-v1_batch1024_seed0.json` (`9374c274...`).

- **Control: reproduces A-F10L seed 0 bit for bit** (`mean_loss_last_1000` 9.490149622917174
  and z-TV 0.09468187547322345, equal as floats), on tcm-pc10 with the merged code: every arm is
  compared with the stored references, as registered.
- **H-C4: falsified.** z-TV 0.1240 (C4 (i), gain 48) and 0.1269 (C4 (ii), exact bound), both
  above 0.08 and both worse than the 4/3 cap's 0.0947. The lattice-head cap is not the cause of
  E1's z under-fit; C4 is rejected as its explanation. (C4 (i): largest `-Re(lambda) h` 3.3, just
  beyond RK4's 2.785; C4 (ii): 17.6.)
- **H-M2 (C4's prediction for the oracle arm): falsified** on seed 0, and the oracle arm is
  confirmed at the floor on seeds 1 and 2. Registered joint reading: **"the estimator (C4 fails,
  D passes)"**.
- **H-M3 on E1: holds** (read earlier). **Run 2: aliasing** (read earlier).
- **R: falsified** (z-TV 0.0913, read earlier).
- **B4: falsified.** z-TV **0.0892** (registered falsifier: >= 0.078), lattice `rho_v(0.9)` 0.1055:
  four times the samples per step, at the same 30 000 steps and schedule, lower the error by 6 %
  of its excess. As registered: the limit is not the per-step gradient noise (it may be the step
  budget or the schedule), and the noise reading of the oracle arm needs revision.

What the four noise arms show together: with the exact target the field reaches the floor in the
same steps; with the sampled target neither removing the base and kernel noise (R) nor four times
the samples per step (B4) moves z-TV off 0.09. So "target noise" as per-step variance does not
explain the gap. Two readings remain, and one experiment separates them: (a) the sampled
training stops short of its own optimum (a budget, schedule or implicit-bias effect of noisy
regression), or (b) the production objective's population minimizer on E1 is not the oracle's
v* (a mismatch between the objective's law and the oracle's). Under (a) the oracle-trained field
has the lower production CFM loss; under (b) the higher. A paired evaluation of both trained
fields on the same production draws decides it; it needs the trained fields saved (the runner
does not save them) and a registration first.

## Phase C diagnostic: does sampled-target training stop short of its optimum, or is the objective's optimum not the oracle's law? (registered 2026-11-29, before any of its numbers)

Owner approval 2026-11-29: "Yes, run it", in answer to running the paired-loss diagnostic on both
GPUs before full MP-20 training. Development use (E1).

Fields. The runner gains an opt-in `--save-field` (the trained float32 state dict, saved before the
float64 diagnostics; nothing else changes). Two reruns save their fields: (1) the oracle arm,
seed 0, on tcm-pc10, where it first ran; it must reproduce that run bit for bit (z-TV
0.005511776069152293, read from the JSON as a float); (2) the sampled control, seed 0, on tcm-pc38;
reproducing A-F10L seed 0 (tcm-pc10) bit for bit there is the first cross-host check of training,
reported, and the field is used either way.

Statistic. `phase_c/paired_cfm_loss.py`: 2000 batches of 256 (512 000 draws), seed 20261129,
float32 on CUDA, the production batched objective called exactly as in training, once per field
with the same generator seed (states and sampled targets equal bit for bit, checked); `W` the
production metric (checked against the objective's per-sample loss); `v*` the oracle's exact
velocity. Per field: `E l(v)`, the excess `E||v - v*||_W^2`, and the cross term
`C(v) = E l(v) - E l(v*) - E||v - v*||_W^2` (standard errors from per-sample values); the paired
`D = E[l(v_oracle) - l(v_sampled)]` with its standard error. Self-test (CPU, two random tiny
fields, 24 draws): consistency 0.0, cross terms within 1 SE of zero; numbers otherwise meaningless.

Decision. (a) "the sampled training stops short of its optimum": D < 0 by more than 3 SE and
both cross terms within 3 SE of zero. (b) "the objective's optimum on E1 is not v*": D > 0 by
more than 3 SE, or either cross term more than 3 SE from zero. Otherwise inconclusive.
Prediction: (a), which the harness's design asserts (the oracle is the law the production
objective samples). Falsifier: (b). Under (a) the next question is the budget and schedule
(longer training, an EMA); under (b) the mismatch must be found before any CSP-accuracy claim on
the production objective.

Cost: the two reruns in parallel (about 1 h and 3.5 h), then about 30 min for the evaluation.

Launch record: code folder `~/crystalatlas-phasec2-20261129` (267 files, fingerprint
`853415625642...`, equal on the Mac and the host; the Phase C folder is untouched). 03:38 UTC on
2026-11-29, both hosts idle (load 0.1, 15.9 GB free each): the oracle rerun on tcm-pc10
(`arm.sh E1_baseline_dyadic-v1_oracle_seed0_saved --target oracle --save-field ...`) and the
sampled control on tcm-pc38 (`arm.sh E1_baseline_dyadic-v1_seed0_saved --target sampled
--save-field ...`). The paired evaluation starts after both, on a free GPU.

## Phase C diagnostic: orthogonality of U - v* under the production draws on E1 (registered 2026-11-29, before the E1 run)

The CFM population minimizer is `E[U | X]` under the law the objective samples; the F10 harness
assumes that law is the oracle's, so that `E[U - v*(X) | X] = 0`. `phase_c/orthogonality_check.py`
tests it on the production batched objective's own draws, called exactly as in `train_on_toy`
(the field's predictions are unused, so a tiny untrained field suffices): for each velocity
component (E1: `U_z0`, `U_eta0`) and 11 test functions of X (1, t, 1[t > 0.8], 1[t < 0.2], z, t z,
z^2, tanh 4z, sin and cos of 2 pi a, sin 4 pi a; a the lattice coordinate of eta), the mean of
`(U_c - v*_c) g(X)` with its standard error. 400 batches of 256 (102 400 draws), seed 20261129,
float64 on the Mac CPU (about two minutes; a smoke run on E2 with 96 draws checked the plumbing,
max |z| 2.1 over 42 tests, numbers not read). 22 tests.

Prediction (the harness's assumption): every z-score is standard normal, max |z| < 4.5 (22
standard normals exceed 4.5 with probability about 1.5e-4). Falsifier: some |z| >= 5; then `v*` is
not `E[U | X]` under the production draws, located by component and test function, which would
explain the sampled arms' plateau (reading (b) of the paired diagnostic). Between 4.5 and 5:
inconclusive, rerun with four times the draws.

## Result: orthogonality of U - v* on E1 (run and read 2026-11-29)

Mac CPU, float64, 102 400 draws of the production batched objective, 22 tests; output
`phase_c/results/orthogonality_E1.json` (sha256 `2f740138...`). **The prediction holds:** max |z|
1.34 (`U_eta0 x tanh(4 z0)`; registered bound 4.5), every residual mean at most 0.0017 in size
with standard errors 0.0005-0.0022 (`U_z0 x 1`, `U_eta0 x 1` included). Under the production
objective's own draws, the oracle's `v*` is `E[U | X]` to about 0.003 in every tested direction:
the objective's population minimizer on E1 is the oracle's law, and reading (b) of the paired
diagnostic is not supported. The plateau of the sampled arms (z-TV 0.09 with the sampled,
Rao-Blackwell and 4x-batch targets, against the oracle target's 0.006-0.015 with the same field,
budget and schedule) is then an optimization effect of training on a noisy target; the paired
evaluation measures its size.

## Result: paired production-CFM losses of the oracle-trained and sampled-trained E1 fields (run and read 2026-11-29)

Reruns. The oracle arm (tcm-pc10, 03:38-05:01 UTC, exit 0) reproduces Phase C oracle seed 0 bit
for bit: z-TV 0.005511776069152293 (equal as floats) and the same mean losses at all 30 logged
steps, so its saved field is the Phase C field. The sampled control on tcm-pc38 has the same mean
losses as the Phase C control (tcm-pc10, itself bit-identical to A-F10L seed 0) at all 30 logged
steps, to the 6 printed significant figures; the bit-level cross-host check (z-TV
0.09468187547322345) waits for its diagnostics. Both fields were saved before the diagnostics.

Evaluation. tcm-pc10, 05:01:50-05:09:04 UTC (429 s), `paired.sh` as registered, started after the
oracle rerun had finished (exit 0) with the GPU free (15 855 MiB, no compute processes) while the
tcm-pc38 rerun's diagnostics continued (they cannot change its saved field). Output
`phase_c/results/paired_E1.json` (sha256 `44bbadd3...`), read mechanically by
`phase_c_report.py --paired` (the registered rule; test `test_the_paired_rule`). States and
sampled targets were equal for both fields in every batch (checked); the recomputed loss matches
the objective's per-sample loss to 3.0e-7 relative (float32 rounding).

| 512 000 draws | oracle-trained | sampled-trained |
|---|---|---|
| `E l(v)` | 9.46268 +- 0.0126 | 9.48667 +- 0.0126 |
| excess `E ||v - v*||_W^2` | 2.31e-5 +- 0.04e-5 | 0.02572 +- 0.00007 |
| cross term `C(v)` | +1.6e-5 +- 2.3e-5 (z 0.70) | -0.0017 +- 0.0011 (z -1.51) |

`E l(v*)` = 9.46264 +- 0.0126. Paired `D = E[l(v_oracle) - l(v_sampled)]` = **-0.02398 +- 0.00113
(z -21.3)**.

**Reading (a), as predicted: the sampled training stops short of its optimum.** D < 0 by 21 SE
and both cross terms lie within 3 SE of zero (largest |z| 1.51). With the orthogonality result,
the production objective's optimum on E1 is `v*`, and the oracle-trained field is nearer to it:
its excess is about 1100 times smaller, and equals its own last-1000-step distillation loss
(2.31e-5), as it must on the same law. The sampled field's excess, 0.026, is 0.27 % of the
irreducible loss and 1/22 of the standard deviation of one batch's mean loss (0.56 at batch 256;
per-draw SD 9.0), so the sampled training cannot see it in its own loss curve.

Where the excess sits (descriptive, from the Phase C per-time errors; not a registered
statistic): the sampled field's torus relative velocity error is 0.69 at t = 0.7 and 0.9 and 0.76
at t = 0.95, against 1e-4 to 8e-4 for the oracle-trained field; its lattice error peaks at t = 0.9
(0.11). The Rao-Blackwell and 4x-batch arms leave the torus error at 0.69 and 0.57-0.60. The gap
is mostly in the coordinate (torus) block at late times.

As registered, the next question is the budget and schedule (longer training, an EMA) and the
noise mechanism; nothing is registered yet (owner decision).

Correction (2026-11-29, same day, before any further use): the last paragraph's "the gap is mostly
in the coordinate (torus) block at late times" overstates the evidence. The per-time errors are
relative to each block's own `||v*||`, which differ between the blocks, so they do not say how the
excess of 0.026 divides between the lattice and torus blocks or over time. That split has not
been measured. What the per-time errors do show: the sampled field's torus velocity is wrong by
69-76 % of its size at t = 0.7-0.95, and its lattice velocity by at most 11 %.

## Phase C diagnostics: the excess breakdown on E1, and the one-record toy E1-r1 (registered 2026-11-29, before any of their numbers)

Owner approval 2026-11-29: "Yes, register them", in answer to "Register the single-record E1 arms
and the excess breakdown?". Development use (E1 and a one-record restriction of it; neither is
held out).

Facts used (from the toy definitions, computed on the Mac CPU; no GPU result): the E1 oracle has
three records (z = -0.5, 0.3, 1.0; x = 0.08, 0.18, 0.37, sigma_eta = 0.12) and the normalizer-v3
residual group of order 4 on x (x -> +-x + {0, 1/2}), which does not act on z. For one record r
the lattice block of the exact velocity is `v*_z = z_r + s(t) (z_t - t z_r)`: linear in z_t, free
of eta, and equal to the Rao-Blackwell target's lattice block. With three records, `v*_z` mixes
the three by the record posterior given (z_t, eta_t), which is sharp except near the record
boundaries, so `v*_z` has its structure there.

### B. Breakdown of the excess on the saved E1 fields

`phase_c/paired_cfm_loss.py` gains opt-in `--breakdown` (without it the output is unchanged) and
`--records` (section C). Run on tcm-pc10 (the host of the paired run): E1, the two saved fields,
the same 2000 batches of 256 and seed 20261129. Reported per block (lattice, torus) and per time
bin (ten bins of width 0.1): each field's excess `E||v - v*||_W^2`, the signal `E||v*||_W^2`, the
sampled target's noise `E||U - v*||_W^2`, and the Rao-Blackwell target's residual noise
`E||T - v*||_W^2` (a third objective call with `cfm_target="rao-blackwell-v1"` on the same draws,
states checked equal).

Predictions. (B1) The totals reproduce the paired run bit for bit (as floats); if not, B2 and B3
wait until the difference is explained. (B2) At least half of the sampled field's excess lies at
t >= 0.6; falsified below one half. (B3) At t >= 0.8 the Rao-Blackwell target's residual noise is
at most 20 % of the sampled target's (both blocks together): the premise that R removes most
late-time noise; falsified above 50 %, partial between.

### C. The one-record toy E1-r1: does the plateau survive when the conditioning fixes the record?

The runner (`phase_bc/c4_e1_lattice_gain.py`) and the paired script gain opt-in `--records 1`:
E1 restricted to its record 1 (z = 0.3, x = 9/50) at weight 1, with the same cover, kernels,
residual group and A-F10L protocol; the oracle is the restricted toy's layout-gauge oracle, so
z-TV is measured against the one-record target. Arms on tcm-pc10, seed 0, fields saved: (C-s) the
sampled target, (C-o) the oracle target. Then the paired evaluation with `--breakdown` on the two
E1-r1 fields (2000 x 256, seed 20261129), started only after both arms exit 0.

Why it matters: in MP-20 CSP the conditioning usually fixes the record (to be counted from the
compiled store), unlike E1's three records on one scaffold.

Reasoning. On E1 the Rao-Blackwell arm removed the lattice block's continuous noise exactly, yet
its lattice error at t = 0.9 stayed at 0.107 (sampled 0.1115): the continuous noise is not what
stops the lattice fit. What R leaves is the record ambiguity, which is concentrated where `v*_z`
has its structure. E1-r1 has no record ambiguity, and its `v*_z` is linear.

Decision. (A) "the plateau needs record ambiguity": z-TV(C-s) <= 2 x z-TV(C-o). (B) "the target
noise acts globally" (through the shared trunk or Adam's normalization, say): z-TV(C-s) >= 5 x
z-TV(C-o). Partial between. **Prediction: (A).** Validity: C-o must reach the floor (z-TV at most
twice the restricted oracle control's); otherwise the comparison is void. Secondary, expected
under (A): the sampled field's lattice `rho_v(0.9)` <= 0.02, and its torus `rho_v(0.9)` >= 0.3,
because the record's four residual images still overlap (0.18 and 0.32 are 1.2 sigma_eta apart);
from the paired breakdown, the normalized excess `E||v - v*||^2 / E||v*||^2` per block beside
E1's. This reverses the informal prediction in the message that proposed these arms ("the
sampled arm still plateaus"), made before working through R's lattice errors; the registered
prediction is the one above.

Implications. Under (A), MP-20 CSP lattices are not limited by this effect, and the candidate is
the coordinate block's residual-action ambiguity: the exact posterior over residual actions, a
closed-form target equal to the oracle for one record, is the remedy to build and test next.
Under (B), every block is affected, and the remedies are a full posterior-marginal target or an
optimizer change.

Plan and cost (tcm-pc10, 12 CPUs, about 2 GB of GPU memory per job): queue 1 runs the breakdown
(about 11 min), then C-o (about 25 min of training and 1 h of diagnostics); queue 2 runs C-s
(about 1-1.5 h of training and 1 h of diagnostics); each job checks a STOP file and the free GPU
memory and starts only after the previous job of its queue exits 0. The E1-r1 paired evaluation
(about 11 min) starts after both arms exit 0. Code: a fresh folder, fingerprinted at launch.

Launch record (sections B and C). Code folder `~/crystalatlas-phasec3-20261129` (269 files:
the Phase C rerun folder's 267 plus `tests/test_toy_restriction.py` and
`tests/test_paired_cfm_breakdown.py`; fingerprint `8dce48cd3e10fe8b`, equal on the Mac and the
host; the rerun folder is untouched at `853415625642...`). Changed files against the rerun
folder: `flow_oracle_learned.py` (`F10Toy.restricted`), the runner and the paired script (the
opt-in `--records` and `--breakdown`), `phase_c_report.py` (the B and C rules) and its test.
Tests: on the Mac 42 passed, 1 skipped (CUDA), among them the exact identity that the E1 and E2
oracles are the posterior mixtures of their one-record oracles (log density and velocity to
1e-10) and that the options move no existing statistic bit for bit; on tcm-pc10, 19 passed.
05:37 UTC on 2026-11-29, tcm-pc10 idle (load 0.5, 15 855 MiB free): queue 1 (the breakdown, then
C-o) and queue 2 (C-s) started; the E1-r1 paired evaluation is launched by a waiter only after
both arms report exit 0 with no STOP file (`touch ~/crystalatlas-phasec3-20261129/STOP` stops
everything before its next job).

Count promised in section C (2026-11-29, from the compile receipt
`research_full_2026-11-26/compile/mp20-full-v7-compilation.json`, no new computation on the
data): the discrete scaffold key is the composition, nu, the setting and the sorted (Wyckoff
label, species) orbits, without coordinates (`dataset_identity._scaffold_payloads`), which is what
the geometry field is conditioned on. The scaffold split groups the 44 023 compiled records into
4 319 + 34 557 + 4 319 = 43 195 scaffolds, so the groups hold 828 records beyond their first:
at most 1 656 records (3.8 %) share a scaffold with another record, and at least 96.2 % have a
scaffold of their own. In MP-20 the conditioning fixes the record almost always, which is the
case E1-r1 models.

## Full MP-20 training, two cover-factorization arms (registered 2026-11-29, before any training)

Owner approval 2026-11-29: "Yes, approve it", in answer to "Approve the full MP-20 plan, one arm
per GPU?" (plan `research_full_2026-11-26/FULL_TRAINING_PLAN.md`). Training use of the full store
was approved on 2026-11-26; the test-split CSP evaluation is asked again before it runs.

Data. Store `~/crystalatlas-mp20full-20261127/mp20-full-v7-store`, fingerprints from its own
manifests (equal to the compile receipt): source `d2b4e876...`, build `c99f546b...`, storage
`f4e7d023...`, crystallography receipt `6ec73dcc...` (file
`artifacts/verification/crystallography-receipt.json`, sha256 `12bb3879...`). Split `upstream-v1`
verbatim: train 26 449, validation 8 771, test 8 803 of the benchmark's 9 046.

Configuration (both arms; `scripts/train_research_v7.py`): profile `research-medium`, domain v7,
`--options band-limited-time` (D1), batch 64 with mixed batching (D3), learning rate 2e-4 for
every factor as in run 2 (D3: "unchanged"), EMA 0.999 with `--select-best` on the validation
partition (as in run 2), `--epochs 30,40,120` (geometry: 120 epochs = about 49 600 steps, D6;
composition and cover: enough epochs to pass the validation minimum, then the best evaluated
epoch is restored), `--eval-every 2,2,10`, `--validation-draws 4` (run 2's), D5's speed options
(`--composition-batching fused-v1 --cover-batching fused-v1 --geometry-path-batching
batched-v1`), `--geometry-workspace-bytes 8000000000` (D7), seed 20261030, `--cpu-threads 2`,
`--skip-csp` (CSP is evaluated afterwards, sharded). Arms (D4): **N** `nu-first-v1` (the default
factorization) on tcm-pc38, **G** `group-first-v1` (`--options band-limited-time,group-first`) on
tcm-pc10. Cost: about 12.5 h each (geometry about 9.4 h at 94 records/s, plus evaluations). The
trainer checkpoints only at phase ends, so a host reboot during the geometry phase costs that
phase.

Measurements and predictions, fixed now.
- D4, primary: the paired difference in CSP match@20 (`top-classes-v1`, 20 candidates, test,
  denominator 9 046, StructureMatcher stol 0.5, ltol 0.3, angle_tol 10), G minus N, exact
  two-sided McNemar test by record. Prediction (from Phase B's +0.31 nats at 1.92 SE): no
  significant difference (p > 0.05). Decision: the default becomes group-first only if G's
  match@20 is higher with p < 0.05. Secondary: the selected validation cover NLL per record,
  predicted lower for G by 0 to 0.5 nats.
- Calibration of my expectations (not gates), for the arm with the higher match@20: match@20
  (`top-classes-v1`) 0.55, 80 % interval 0.40-0.70; match@1 (`iid-v1`, first candidate) 0.35,
  80 % interval 0.22-0.48.
- Descriptive: per phase, the validation curves and the selected epoch (raw or EMA).

Launch record (full MP-20 training). Code folder `~/crystalatlas-mp20train-20261129` (270 files:
the section B/C folder's 269 plus the crystallography receipt; fingerprint `9f21aa292aaf5684`,
equal on the Mac and the host). Smoke test 05:48-05:55 UTC on tcm-pc10 (`train_arm.sh G smoke`:
the registered command with `--epochs 1,1,1 --eval-every 1 --max-records 64`): exit 0; the store
opened under the registered fingerprints, all three phases trained one step and evaluated both
weights, and the checkpoints and selection files were written (numbers not read). Launch rules:
arm G starts on tcm-pc10 once Phase C's queue 1 has started its oracle arm (so the full run's GPU
memory cannot make that arm's free-memory guard refuse); arm N starts on tcm-pc38 once the pc38
rerun has reported exit 0. Each arm refuses on `~/crystalatlas-mp20train-20261129/STOP` or under
10 000 MiB of free GPU memory.

## Result: the cross-host training check (read 2026-11-29)

The pc38 rerun of the sampled control, seed 0 (03:38-05:58 UTC, exit 0) reproduces the Phase C
control on tcm-pc10 (itself bit-identical to A-F10L seed 0) bit for bit in everything computed
from the trained field: z-TV 0.09468187547322345, both moment errors and the last-1000-step mean
loss are equal as floats, and so are the 30 logged losses. The CPU float64 post-processing
differs at no more than 2.2e-15 relative (the per-time errors, the step-count diagnostics, and
the oracle-only control, which reads no trained weight): the two hosts' CPUs round differently.
**Training is bit-identical on the two hosts**, so results from both may be compared directly.

## Result: section B, the excess breakdown on E1 (run and read 2026-11-29)

tcm-pc10, 05:37-06:01 UTC (1444 s), output `phase_c/results/paired_E1_breakdown.json` (sha256
`765024da...`), read mechanically by `phase_c_report.py`. **B1 holds**: every total equals the
paired run's as floats. **B2 holds**: 84.4 % of the sampled field's excess lies at t >= 0.6
(registered: at least half). **B3 holds**: at t >= 0.8 the Rao-Blackwell target keeps 7.6 % of
the sampled target's noise (registered: at most 20 %).

| per draw, production metric | lattice | torus | total |
|---|---|---|---|
| signal `E||v*||^2` | 0.473 | 0.024 | 0.497 |
| sampled-target noise `E||U - v*||^2` | 0.916 | 8.547 | 9.463 |
| Rao-Blackwell residual noise | 0.620 | 3.561 | 4.181 |
| excess, oracle-trained | 1.8e-5 | 5.1e-6 | 2.3e-5 |
| excess, sampled-trained | 0.0070 | 0.0187 | 0.0257 |

Descriptive (not registered):
- 73 % of the sampled field's excess is in the torus block, so the claim withdrawn this morning
  as unmeasured turns out to hold. Its torus error is 41-78 % of the torus signal energy in every
  bin from t = 0.4 on; its lattice error peaks at 11 % of the lattice signal in t in [0.8, 0.9).
- The torus block carries 5 % of the signal and 90 % of the sampled target's noise: per-draw
  signal-to-noise 0.0028, against the lattice's 0.52. The noise is flat in time (8.0-9.0 per
  bin), while the torus signal sits at t in [0.5, 0.9).
- The Rao-Blackwell target removes most late-time noise (it keeps 30 %, 13 % and 2 % in the last
  three bins) but little early (45-67 % kept in bins 0-6, where the record and residual-action
  ambiguity dominates); overall it keeps 44 % of the noise.
- A caveat for transfer, as a hypothesis: E1's torus kernel (0.12) is four times production's
  (0.03). Late in the path the window (1 - t) is then narrower than the kernel, which shrinks the
  torus signal, so production's torus signal-to-noise is probably much higher, and E1's torus
  block is a stress case rather than a model of MP-20's coordinates.
Launched 2026-11-29: arm N on tcm-pc38 at 06:00:14 UTC (15 894 MiB free, after the pc38 rerun
reported exit 0) and arm G on tcm-pc10 at 06:02:51 UTC (13 070 MiB free, 98 s after Phase C's
oracle arm started), both on code `9f21aa292aaf5684`. Expected end about 18:30-19:00 UTC.

Restart (2026-11-29, 06:47 UTC), configuration unchanged. Both arms were still in the training
view's per-record re-audit, which measured 0.598 s per record on tcm-pc10 (200 records; 44 023
records, so about 7.3 h before the first step, with both GPUs idle). A profile put two thirds of
it in `lattice._validated_rotations`: a pairwise closure check with one `np.allclose` per
candidate, which depends only on the space-group setting and ran twice per record. It is now
vectorized with the same predicate, keeping every matrix operation, the order of checks and
every refusal; `tests/test_lattice_rotation_validation.py` keeps the old loop as the reference
and checks the returned tuple bit for bit and every refusal on all 32 point-group classes in
integer, basis-changed and Cartesian forms (5 passed; the lattice, geometry and chart suites, 44
passed). Measured on the same records and host: 0.191 s per record, about 2.3 h for the store.
Because the check only passes or raises and returns the same tuple, the training is unchanged.
The first launch (folder `~/crystalatlas-mp20train-20261129`, code `9f21aa29...`) was stopped
at 06:47 (exit 143) and is kept as the record; the arms run in `~/crystalatlas-mp20train2-20261129`
(271 files: plus the new test and the changed `lattice.py`; fingerprint `f59381b128d20e0e`, equal
on the Mac and the host): N on tcm-pc38 from 06:47:39 (15 882 MiB free), G on tcm-pc10 from
06:47:40 (12 362 MiB free). Expected end about 21:30-22:30 UTC.

Failure and relaunch (2026-11-29). Both restarted arms stopped during the re-audit (G at 07:57,
N at 08:30, exit 1) with `OSError: [Errno 24] Too many open files`, raised as `DomainError: cannot
map shard array ...`: the full store memory-maps 43 shards x 29 arrays, 1 247 descriptors in
all, and both hosts' soft open-file limit is 1 024 (hard limit 1 048 576). The first launch
would have stopped the same way; the smoke test's 64 records per partition mapped too few
shards to show it, and the `lattice.py` change does not touch the store. Pre-flight under
`ulimit -Sn 65536` on tcm-pc10: all 43 shards and 1 247 arrays mapped (1 251 open descriptors),
the first and last of the 44 023 records read, 58 s. `train_arm.sh` now raises the soft limit
before starting Python (the code and its fingerprint `f59381b128d20e0e` are unchanged); the
failed attempts' empty output folders were removed and their logs kept as `logs/arm-*-emfile.*`.
Relaunched with the registered configuration: N on tcm-pc38 at 08:34:13 (15 882 MiB free), G on
tcm-pc10 at 08:34:15 (13 753 MiB free), both with a 65 536 soft limit. Expected end about
00:00-01:00 UTC on 2026-11-30. The CSP evaluation launchers need the same limit.

## Result: section C, the one-record toy E1-r1 (run and read 2026-11-29)

tcm-pc10, code `8dce48cd3e10fe8b`. C-o (oracle target): 06:01-07:35 UTC, exit 0; C-s (sampled
target): 05:37-09:05 UTC, exit 0. Outputs `phase_c/results/e1r1/` (sha256 `002cdb6d...` and
`58bbbae9...`), read mechanically by `phase_c_report.py`. A recomputation of the oracle field's
z-TV and per-time errors from its saved weights reproduced the runner's values as floats.

| E1-r1, seed 0 | sampled (C-s) | oracle (C-o) | restricted oracle control |
|---|---|---|---|
| z-TV | 0.0016587726797364366 | 0.0034731265873298722 | 0.0036257144779548722 |
| lattice `rho_v(0.9)` | 0.00065 | 7e-6 | |
| torus `rho_v(0.9)` | 0.020 | 2e-5 | |
| A-F10L verdict | passed | passed | |

Validity: C-o is at its floor (0.96 times the control). r = z-TV(C-s) / z-TV(C-o) = 0.478.
**Reading (A), as predicted: the plateau needs record ambiguity.** With the record fixed, the
production sampled objective reaches the Monte Carlo floor on E1-r1; both arms sit at it, so
r < 1 is floor noise. On E1 the same objective plateaus at 0.0947.

Secondary expectations under (A): the sampled field's lattice `rho_v(0.9)` <= 0.02 holds
(0.00065; E1's sampled field 0.1115). The torus expectation (`rho_v(0.9)` >= 0.3, from the
record's overlapping residual images) **fails**: 0.020 (E1's sampled field 0.69). The overlap of
the four images (0.18 and 0.32 are 1.2 sigma_eta apart) does not stop the torus fit, so E1's
torus failure also comes from the record ambiguity. Per-time torus errors of the sampled field:
0.014, 0.74, 0.014, 0.0068, 0.020, 0.055, 0.80 at t = 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99; the
large values sit where the torus signal is nearly zero (the oracle field's are 0.0012 and 0.0024
at t = 0.3 and 0.99).

Implications. MP-20 CSP training is not limited by this effect for the at least 96.2 % of records
whose scaffold no other record shares: on this toy the sampled target fits both blocks when the
record is fixed, so the posterior-over-residual-actions target proposed under (A) is not needed
there, and the case for the D2 Rao-Blackwell A/B on MP-20 is weaker. The E1 plateau is a
shared-scaffold (polymorph-like) effect: at most 3.8 % of MP-20's records, and DNG, where the
conditioning does not fix the record. Not yet tested: the production kernel widths (E1-r1 uses
sigma_eta = 0.12 and sigma_z = 0.2; MP-20 uses 0.03 and 0.05), and seeds beyond 0. The paired
breakdown on the two E1-r1 fields started at 09:10:25 UTC (descriptive).

## Phase C section D: E1-r1 at seeds 1-2, and at the production lattice width (registered 2026-11-29, before any of its numbers)

Owner approval 2026-11-29: "Yes, register them", in answer to "Register the single-record toy at
MP-20 kernel widths, plus seeds 1 and 2?". Development use.

What can be measured (checked on the Mac CPU before registering). The certified Fourier oracle
builds E1-r1 at sigma_eta = 0.12 and 0.11 and refuses 0.10 and below (certified relative error
2.8e-9 at 0.10 against its limit 1e-9; at MP-20's 0.03 it would need more than 64 modes): between
the residual images the torus density falls to about exp(-0.125 / sigma_eta^2), which no Fourier
series certifies in relative terms. **MP-20's torus width (0.03) is therefore outside this
harness**; it needs a real-space (image-sum) oracle, which is also the per-record exact target
discussed for shared scaffolds, and is not registered here. The lattice block is closed-form, so
MP-20's lattice width (sigma_z = 0.05) is measurable.

Options (opt-in; default outputs unchanged). Runner: `--sigma-z`, `--sigma-eta` (override the
toy's kernel widths after the record restriction, recorded as `kernel_override`),
`--z-tv-bin-sigmas W` (adds the z-TV of the learned field and of the oracle control with bins of
width W sigma_z; the protocol's 0.25 is 1.25 sigma_z at E1's 0.2, so W = 1.25 reproduces it
there), `--skip-diagnostics` (omits the float64 step-count, spectrum and stiffness diagnostics,
which these questions do not use). All runs: E1 record 1, the A-F10L subject and budget,
`dyadic-v1`, fields saved.

D1, seeds. The sampled arm at seeds 1 and 2 (sigma_z 0.2, sigma_eta 0.12). With r_s = z-TV(seed s)
/ z-TV(the restricted oracle control, 0.0036257144779548722, which does not depend on the seed):
(A) when r_s <= 2 on both seeds, (B) when r_s >= 5 on either, partial otherwise. **Prediction:
(A)**, as seed 0 (r = 0.46 against the control).

D2, production lattice width. sigma_z = 0.05, sigma_eta = 0.12, seed 0, oracle and sampled arms,
`--z-tv-bin-sigmas 1.25`. Validity: the oracle arm's scaled z-TV at most twice the oracle
control's; if not, the subject cannot represent production-width lattice velocities (the
one-record slope `s(t)` reaches about -1/(2 sigma_z) = -10 near t = 1 - sigma_z, beyond the
truncated-v1 head's 4/3 entry bound), which is then the finding. With r = scaled z-TV(sampled) /
scaled z-TV(oracle arm): (A) "the sampled target fits a fixed record at the production lattice
width" when r <= 2, (B) when r >= 5, partial between. **Prediction: (A)**, with validity
uncertain: the one-record mechanism does not depend on the kernel width, but the head bound may
make both arms fail together. Secondary: per-time lattice and torus `rho_v`.

Plan (each job checks a STOP file and at least 6000 MiB of free GPU memory, and starts only after
the previous job of its queue exits 0): queue D2 on tcm-pc10 (oracle arm, about 0.5 h, then the
sampled arm, about 2.5 h); queue D1 on tcm-pc38 (seed 1, then seed 2, about 2.5 h each). Both share
their host with the full MP-20 arm, which has priority (the toy jobs are CPU-bound and use about
1.5 GB). Code: a fresh folder, fingerprinted at launch.

E1-r1 paired breakdown (descriptive, tcm-pc10 09:10-09:19 UTC, `phase_c/results/e1r1/paired_E1r1.json`,
sha256 `fb45b0a4...`; recomputed loss consistent to 2.9e-7). With the record fixed the sampled
field's excess falls to 2.80e-3 (lattice 6.0e-4, torus 2.2e-3), or 3.1e-3 of the signal energy,
against 5.2e-2 on E1 (17 times smaller); the oracle-trained field's is 6.8e-6 of it. D (oracle
minus sampled) = -0.00256 +- 0.00041 (z -6.2) with both cross terms at zero (z 0.19 and -0.57):
the sampled field is still measurably farther from v*, but by a tenth of E1's gap, and its
generated distribution is at the floor. A confound to keep in view: fixing the record also
raises the torus signal six-fold (0.152 against E1's 0.024, per draw) at the same noise (8.3
against 8.5), because the average over records is what shrinks v* on E1; this toy cannot
separate "ambiguity" from "the smaller signal it causes".

Launch record (section D). Code folder `~/crystalatlas-phasec4-20261129` (272 files, fingerprint
`bd13c4a65845f6f6`, equal on the Mac and the host; against the E1-r1 folder: the runner and report
options, the vectorized `lattice.py`, two new tests and the unused crystallography receipt).
Tests: 24 passed on the Mac, among them the scaled z-TV equal to the protocol's z-TV bit for bit
at E1's width; the runner's CPU self-test with every new option passed. Queue scripts on the
shared home. Queue D2 on tcm-pc10 from 09:21:48 UTC (15 681 MiB free) and queue D1 on tcm-pc38
from 09:21:49 UTC (15 708 MiB free), each beside its host's full MP-20 arm.

Section D2, first arm (read 2026-11-29). The oracle arm at sigma_z 0.05, sigma_eta 0.12 (tcm-pc10,
09:21-09:52 UTC, exit 0; `phase_c/results/section_d/E1r1z05_baseline_dyadic-v1_oracle_seed0.json`)
**is valid**: scaled z-TV 0.0018558485281676973 against the oracle control's 0.0036257144779548722
(0.51 times; registered: at most 2). Its lattice errors are 3e-6 to 1e-4 at every time, so the
subject represents the production-width one-record velocity, whose slope reaches about -10,
beyond the truncated-v1 head's 4/3 entry bound: the head bound does not bind here. A check of the
statistic itself: the control's scaled z-TV equals the original width's control as floats. For
one record the exact flow is z_1 = z_r + sigma_z z_0, so in bins scaled by sigma_z the control's
histogram is the same at either width, which is what a correct scaling must give. The sampled arm
started at 09:52:00 UTC; the registered decision waits for it.

## Result: section D2, E1-r1 at the production lattice width (run and read 2026-11-29)

tcm-pc10, code `bd13c4a65845f6f6`; oracle arm 09:21-09:52 UTC, sampled arm 09:52-10:48 UTC, both exit
0. Outputs `phase_c/results/section_d/` (sha256 `884f70bb...` oracle, `d1100c68...` sampled), read
mechanically by `phase_c_report.py`.

| sigma_z 0.05, sigma_eta 0.12, seed 0 | sampled | oracle | oracle control |
|---|---|---|---|
| scaled z-TV (bins of 1.25 sigma_z) | 0.009154847451496001 | 0.0018558485281676973 | 0.0036257144779548722 |
| lattice `rho_v` at t = 0.9 / 0.95 / 0.99 | 8.9e-4 / 4.1e-3 / 1.3e-2 | 3.1e-5 / 5.1e-5 / 9.9e-5 | |
| torus `rho_v(0.9)` | 0.019 | 2.3e-5 | |

Valid (the oracle arm at 0.51 times the control). r = 4.93: **partial**, between (A) (r <= 2)
and (B) (r >= 5). The prediction (A) does not hold; (B) is not reached. Against the control
rather than the oracle arm, the sampled field sits at 2.52 times the floor.

## Section D1, seed 1 (read 2026-11-29), and what it does to the readings of C and D2

The sampled E1-r1 arm at seed 1, E1's widths (tcm-pc38, 09:21-10:47 UTC, exit 0, sha256 of the
JSON in `section_d/`): z-TV 0.008643002101488356, r_1 = 2.38 against the restricted oracle
control. **D1's prediction (A) on both seeds has failed already**, whatever seed 2 shows (the
reading is "partial" unless seed 2 reaches r >= 5, which makes it (B)).

So far, for the sampled target with one record: 0.46 (seed 0), 2.38 (seed 1) and 2.52 (seed 0 at
the production lattice width) times the oracle control's floor, against 26 times on E1 (0.0947).
Two consequences, stated plainly:
- Section C's reading (A) stands as registered for seed 0, but its summary "with the record
  fixed, the production sampled objective reaches the floor" was too strong: seed 0 sits at the
  low end. Fixing the record removes most of E1's gap, about nine tenths of it in z-TV, not all.
- D2's residual (2.52) is the size of seed 1's at E1's width (2.38): there is no evidence yet
  that the narrower lattice kernel itself makes the fit worse. The width question needs the
  seed spread at both widths before any width effect can be read.
Not yet known: the spread of the floor itself. The control is one set of 32 768 draws, and two
fields trained on the exact target scored 0.0035 and 0.0019 (scaled), below it. Seed 2 of D1
finishes around 12:00-12:30 UTC.

## Measurement: the cost of the training script's evaluation passes on the full store (2026-11-29)

Not a registered experiment: a speed measurement (`research_full_2026-11-26/eval_cost.py`, tcm-pc10,
11:52-11:59 UTC, beside arm G, random weights). The bucket sampler that every evaluation uses
never crosses a topology fibre (atom count, setting, Wyckoff rows, species slots, period basis):
train has 26 449 records in 7 275 fibres (4 450 of one record), so 7 354 batches at 64 against
414 mixed; validation has 8 771 records in 3 480 fibres (2 397 singletons), 3 496 batches against
138. Timed on the first 600 validation records (re-audited as in training): composition 28.2 s
bucket (439 batches, 64 ms each) against 0.2 s mixed; cover 28.1 s against 1.0 s; geometry 32.9 s
against 3.3 s. Projected over the registered schedule (`--eval-every 2,2,10`, both weights, 4
geometry draws, four phase-end evaluations of train and validation): about 13.8 h of evaluation
per arm with bucket batches, about 1.75 h with mixed batches, beside about 11 h of training.
The plan's time estimate counted training epochs only; this is the main reason the arms would
end around noon on 2026-11-30, not overnight.

Remedy (opt-in, tested): `scripts/train_research_v7.py --evaluation-batching mixed`.
`tests/test_evaluation_batching.py`: the exact composition and cover NLLs agree with the bucket
path to 1e-12; the CFM regression, whose draws are per record, is deterministic for a given
batching and is another draw of the same Monte Carlo estimate; the default stays the bucket path
bit for bit; the option enters the scientific manifest only when it is not the default.

Amendment to the full-run registration (2026-11-29, before the restart). Owner approval: "Yes,
restart them", in answer to "Restart both full arms with mixed-batch evaluation?". Both arms
restart with `--evaluation-batching mixed`; everything else in the registered configuration is
unchanged. Consequences, fixed now: training (batches, draws, optimizer) is untouched; the
composition and cover selections use the same validation NLLs to rounding; the geometry
selection compares epochs on another draw of the same 4-draw Monte Carlo estimate, so it may
pick a different epoch only where candidates are within that estimate's noise. The D4
measurements and predictions are unchanged. The stopped attempt (code `f59381b1...`, folder
`~/crystalatlas-mp20train2-20261129`) is kept as the record.
Restart record (2026-11-29). The bucket-evaluation attempt was stopped at 12:09 UTC (both exit 143;
G had finished its re-audit and was in its baseline evaluation, N was still in its re-audit).
Code folder `~/crystalatlas-mp20train3-20261129` (273 files; fingerprint `e38f1006ce51ff2a`, equal on
the Mac and the host; against the stopped attempt: the trainer's `--evaluation-batching`, the
unused section D tooling and two tests). Smoke test on tcm-pc10, 12:09-12:13 UTC
(`train_arm.sh G smoke`, 64 records per partition): exit 0, every file written, and the manifest
records `evaluation_batching: mixed` under model selection. Launched: N on tcm-pc38 at 12:13:44
UTC (15 882 MiB free), G on tcm-pc10 at 12:13:46 UTC (15 855 MiB free), both with a 65 536 soft
open-file limit and `--evaluation-batching mixed` on the command line. Expected end about
03:00-04:30 UTC on 2026-11-30 (re-audit 2.3 h on pc10 and about 3.5 h on pc38, training about
11 h, evaluation about 1.75 h).

## Result: section D1, the sampled E1-r1 arm at seeds 1 and 2 (read 2026-11-29)

tcm-pc38, code `bd13c4a65845f6f6`; seed 1 09:21-10:47 UTC, seed 2 10:47-12:12 UTC, both exit 0;
`phase_c/results/section_d/` (sha256 `3a1b0a1e...` seed 1, `dfcdcf48...` seed 2), read mechanically.
Ratios to the restricted oracle control (0.0036257144779548722 in both runs, as expected of a
seed-independent control): **r_1 = 2.38, r_2 = 1.41: partial** (registered: (A) needs r <= 2 on
both seeds, (B) r >= 5 on either). Per-time errors at t = 0.9: lattice 7e-4 and 1.4e-3, torus 0.016
and 0.053.

All one-record sampled runs together, in multiples of the oracle control's floor: 0.46, 2.38 and
1.41 at E1's widths (seeds 0-2), 2.52 at the production lattice width (seed 0), against 26 on E1.
Reading: fixing the record removes most of E1's plateau but not all of it; a residual of up to
about 2.5 times the floor remains and varies with the seed. The production lattice width's 2.52
lies just above the three-seed range at E1's width (0.46-2.38), so a width effect is neither shown
nor excluded by one seed; settling it needs more seeds at the production width.

## Measurement: the cost of the CSP benchmark as planned (2026-11-29)

Not a registered experiment. Per-case stage seconds recorded by the run-2 CSP evaluations
(research-medium, trained, `mixed-v1` sampler, 50 cases per track, files in `r3/` on the shared
home): primitive-count track: MAP likelihood 66.1 s (68 %), sampling 24.7 s (26 %), consensus
5.1 s (5 %), matching 0.7 s; reduced-formula: MAP 47.9 s (69 %), sampling 18.9 s (27 %), consensus
2.0 s, matching 0.4 s. At about 166 s per test record for both tracks, the planned benchmark
(8 803 records, two cover protocols, two tracks, 20 attempts) is about 400 GPU-hours, four days of
both GPUs. Neither MAP nor consensus is a registered benchmark metric (D4 and the calibration use
match@20 of `top-classes-v1` and the first attempt of `iid-v1`).

Remedy 1 (opt-in, tested): `evaluate_csp_research_v7.py --skip-map --skip-consensus`. In
`csp_evaluation_v7`, `select_consensus` joins `select_map`; a skipped rule's entry carries
`"skipped": True` (on request errors too), the summary reports `match_<rule>` and `mean_rms_<rule>`
as `None` with `skipped_rules`, refuses a track whose cases disagree, and the protocol records
`skipped_rules` only when there are any; a resumed case must have the same skips.
`tests/test_csp_evaluation_v7.py`: a skipped consensus changes only its entry and its seconds;
skipping changes no other summary entry; 17 CSP and shard tests pass. Even so, sampling alone is
about 22 s per case and track, about 108 h of both GPUs for the four configurations: the sampling
stage itself is the next target (profile under way).

CSP profile with a trained model (2026-11-29; run 2 on its pilot store, 8 validation cases x 2
tracks, `top-classes-v1`, `mixed-v1`, MAP and consensus skipped, under cProfile on tcm-pc38 beside
arm N; folder `~/crystalatlas-csp-20261129`, code `85015e9f...`; the smoke checkpoint was
abandoned as a proxy because its untrained selector sends the class search to its budget).
Of 1 305 s in `evaluate_csp`, the exact top-K class search took 1 068 s (82 %), the sampling
225 s (ODE solve 167 s, about 10 s per case) and matching under 1 s per case. Within the class
search: `coset_row_actions` 755 s (cached per setting already: a one-time cost per process for
every setting the search visits, which is why the first case's search took 350 s), the
primitive-count track's acceptance test `generic_hidden_translation_index` 193 s (1 768 calls,
109 ms each, about 220 per case, each an exact decode), the best-first enumeration 103 s, the
exact class masses 38 s.

Remedy 2 (exact, tested): `generic_hidden_translation_index` is memoized by the species pattern
(setting, multiplier, orbit sequence with species replaced by first-appearance rank, catalogue
fingerprint, attempts): the index is invariant under any bijection of the species labels, and the
generic parameters depend only on row slots, so the tables of one prototype are decoded once
across compositions. `tests/test_hidden_translation_cache.py`: the invariance on index-2 and
index-1 tables, a relabelled table answered without decoding, the key's parts, failures never
cached; the cover search, sampling and CSP protocol suites pass (60 tests).

Clean CSP timings (2026-11-29, 15:00-15:12 UTC, tcm-pc38 beside arm N's re-audit, two jobs at once,
no profiler; run 2 on its pilot store, 8 validation cases x 2 tracks, `mixed-v1`, MAP and
consensus skipped, code before the pattern cache): `top-classes-v1` median per case: class search
16.5 s (reduced-formula; 120 s on the first case, the per-setting warm-up) and 11.9 s
(primitive-count), sampling 10.2 s and 8.4 s, matching 0.2-0.3 s; `iid-v1`: sampling 11-12 s per
case on either track. So, with MAP and consensus skipped, one test record costs about 70 s over
the registered four configurations (two cover protocols, two tracks, 20 attempts): about 170
process-hours for the 8 803 test records, about 24 h if seven shard processes run at once (four on
tcm-pc10, three on tcm-pc38) and scale, which is not yet measured. Options that change the
registered protocol (owner decisions): `iid-v1` at one candidate, since match@1 reads only the
first (about 1 s instead of 23 s per record), or a fixed random subset of the test records.

Amendment to the full-run registration: the CSP test evaluation (2026-11-29, before any of it ran).
Owner decision: "D4 track first", in answer to "Which scope for the test-set CSP evaluation?",
which is also the go-ahead for the test-split evaluation that the registration deferred. Stage 1
(D4): both arms' `after-geometry` checkpoints on the test partition, the primitive-count track
only (the literature's setting: the atom count is given), `top-classes-v1`, 20 candidates,
`mixed-v1`, `--skip-map --skip-consensus`, `--save-structures`, sharded over both GPUs. D4 primary
(unchanged otherwise): match@20 under pymatgen's StructureMatcher (stol 0.5, ltol 0.3, angle_tol
10) against the benchmark's own structures, denominator 9 046 (the 243 rejected rows are misses),
G minus N by exact two-sided McNemar test paired by record; the default becomes group-first only
if G is higher with p < 0.05; prediction: no significant difference. Stage 2, after stage 1:
the arm with the higher match@20 on the reduced-formula track (`top-classes-v1`) and on both
tracks under `iid-v1` (match@1 from the first candidate), for the calibration entries as
registered. Neither MAP nor consensus is a registered metric; both are skipped and reported as
skipped. The evaluation starts only after both arms have finished training with exit 0.

Stage 1 launch preparation (2026-11-29). Evaluation code folder `~/crystalatlas-mp20eval-20261129`
(274 files, fingerprint `a814735abcaa8dfb`, equal on the Mac and the host; against the training
code: the CSP scripts' skips, the pattern cache and two tests; the model code is identical, so
the arms' checkpoints load unchanged). Smoke tests on tcm-pc38, validation records only,
15:23-15:33 UTC: (A) the full store with arm G's smoke checkpoint, primitive-count track,
`iid-v1`, two shards with saved structures, then `merge_csp_shards_v7.py`: both shards and the
merge exit 0, one merged result and one merged structures export. (B) run 2 on 8 pilot validation
records, primitive-count track, `top-classes-v1`, with the pattern cache: **all 8 cases equal the
pre-cache run's in every field but their seconds**, so the cache changes no result; its timing is
confounded (the earlier run had warmed the per-setting caches on the reduced-formula track
first, and B shared four cores with A and arm N) and is not read. Queues armed at 15:36 UTC on the
shared home: shards 0-3 on tcm-pc10, 4-6 on tcm-pc38, seven of each arm's test partition. A queue
starts nothing until its own host's arm has finished training (G on tcm-pc10, N on tcm-pc38),
then runs its shard of each arm once that arm has finished with exit 0 (its host's arm first),
skips an arm whose training failed, stops at its first failed job, and honours
`~/crystalatlas-mp20eval-20261129/STOP`. Scoring with pymatgen waits for the owner's decision on
installing it.

pymatgen scoring environment (2026-11-29). Owner approval: "Yes, install it", in answer to "Install
pymatgen into a new scoring venv (124 MB from PyPI)?". Created on tcm-pc10 from the system Python
3.12.3: `~/crystalatlas-pymatgen-venv-20261129` (42 packages, 936 MB, `freeze.txt` inside),
`pymatgen==2026.10.24` with pymatgen-core 2026.10.31, numpy 2.5.5, scipy 1.18.1, spglib 2.8.0,
pandas 3.1.1, plus pytest 9.2.0 for the scorer's tests; the training venv is untouched, and the
core package never imports pymatgen (the scorer is the isolated adapter). Checks: the scorer's
tests pass in it (`tests/test_benchmark_pymatgen_v7.py`, 21 passed); the smoke export of stage 1's
pipeline scored end to end (exit 0) against the benchmark's `val.csv`, recording
`StructureMatcher(stol=0.5, ltol=0.3, angle_tol=10)` with the attempt first and every software
version. The benchmark CSVs are those of the authenticated source manifest: `test.csv` sha256
`dd605c75...` with 9 046 rows (stage 1's reference), `val.csv` `7b5f4085...` with 9 047 rows.

## 2026-11-30: arm G killed; cluster folders moved under `<cluster-root>/`

Arm G (group-first, tcm-pc10) was killed at 21:32 UTC on 2026-11-29 (exit 137, SIGKILL, no Python
traceback) in its geometry phase: its last epoch file is geometry epoch 28 of 120 (21:27 UTC); the
composition and cover phases had finished. The cause is not yet known (the kernel log of tcm-pc10
needs host access). Arm N (tcm-pc38) was still training at 03:09 UTC (geometry epochs about 11
min apart). The stage-1 queues on tcm-pc10 recorded "arm G failed in training; its shard is
skipped", as designed, and wait for arm N; the queues on tcm-pc38 wait for arm N.

Owner instruction (2026-11-30): "move and run everything inside this folder <project-dir>/
always". Every new CrystalAtlas folder on the cluster now lives in
`<cluster-root>/` (same NFS export as the home directory, so a move is a rename and
changes no file). Moved at 03:15 UTC, unused by any job: the folders of Phase C and its reruns
(`crystalatlas-phasec*`), the scaling, audit and CSP measurement folders, the two stopped training
attempts (`crystalatlas-mp20train-*`, `crystalatlas-mp20train2-*`), and the pymatgen scoring venv
with its install log; the code fingerprints of two moved folders were recomputed and agree. Not
yet moved, because running or armed jobs use their absolute paths: `crystalatlas-mp20train3-20261129`
(arm N), `crystalatlas-mp20full-20261127` (the store) and `crystalatlas-mp20eval-20261129` (the
stage-1 queues). Earlier entries name folders by their old `~/` paths.

Arm G's kill, diagnosed as far as an unprivileged account can (2026-11-30, 03:20 UTC). Not the
kernel OOM killer (`/proc/vmstat` `oom_kill 0` since boot, 2 days 18 h), not a cgroup limit (the
user cgroup's `memory.events`: `oom 0`, `oom_kill 0`), not `systemd-oomd` (it monitors only uid
120's `user@120.service` on tcm-pc10 and no cgroup on tcm-pc38; arm N's session scope shows zero
memory pressure), not a CPU-time or memory rlimit (all unlimited), not session teardown
(`KillUserProcesses` is off, and the stage-1 queues started the same way survived). The kernel log
is not readable without admin rights. `last` on tcm-pc10 records an interactive `<user>` login
(pts/4, 128.232.136.66) from 21:31:41 to 22:07:09 UTC, 41 s before the kill at 21:32:22, and
another from 22:53 to 00:15; none of this session's automated commands ran then. The shell history
holds no kill command (it is saved only at a clean exit). Reading: an explicit SIGKILL, most likely
from that interactive session. Arm G is not restarted until the owner says.

The three remaining folders moved (2026-11-30): `crystalatlas-mp20eval-20261129` and
`crystalatlas-mp20full-20261127` at 03:28 UTC, `crystalatlas-mp20train3-20261129` at 03:31:10 UTC (two
seconds after arm N wrote epoch 104, so its next write went through the link), each into
`<cluster-root>/` with a symbolic link left at its old `~/` path, because arm N
writes into its run folder by absolute path and the armed queues use the old paths; arm N keeps
the store's shards mapped. Arm N and all seven queues ran on unchanged. `stage1_job.sh` now names
the new paths (old copy kept as `stage1_job.sh.before-move`), so every stage-1 shard records one
`--run` path. The links go once arm N and stage 1 have finished.

Full test suite inside `<cluster-root>` (2026-11-30). The working tree (1 154 files;
two compilation receipts that iCloud had offloaded from the Mac left out, neither read by any
test) was copied to `crystalatlas-tests-20261130/code` (fingerprint `98e353025db59842`, the same on
both sides) and run on tcm-pc10: 2 145 passed, 6 skipped (pymatgen absent from the training venv,
2; a CUDA-less check, 1; the frozen MP20 pilot bundle, 3), 2 expected failures (the documented F6
and H4/M3 defaults), 45 subtests passed, 26.6 min, exit 0.

What was still outside `<project-dir>` after the move, and what was done (2026-11-30, owner:
"I still see there are crystaltlas related directories outside <project>"): three links in `~` and
pytest's temporary folders on tcm-pc10's `/tmp`. The seven stage-1 queues were stopped (idle, no
job running) and started again from `stage1_queue.sh` with absolute <project> paths (logic unchanged;
old copy `stage1_queue.sh.before-move`), at 04:21 UTC, with the same shards per host; their logs
read as before (pc10: arm G skipped, waiting for N; pc38: waiting for N). The `mp20eval` link was
then removed. The `mp20train3` and `mp20full` links stay until arm N's training ends, because its
running process resolved its imports, output folder and store through them when it started;
`remove_links_after_N.sh` on tcm-pc38 removes exactly those two links once the process and its
launcher have gone (checked by process id and command line, twice a minute apart). tcm-pc10's
`/tmp/pytest-of-<user>` (all CrystalAtlas test folders) moved to `crystalatlas-tests-20261130/
pytest-tmp-pc10`. tcm-pc38's `/tmp/pytest-of-<user>` and `/tmp/torchinductor_<user>` are not
CrystalAtlas (no such tests here; this code never uses inductor) and were left alone. From now on
launchers source `<cluster-root>/env.sh` (torch kernel, pip, inductor, triton and
matplotlib caches inside <project>; no computed value changes), `stage1_job.sh` included (old copy
`stage1_job.sh.before-env`), and test runs pass `--basetemp` inside <project>. A second full run on
those settings started at 04:23:48 UTC.

Runs inside `<project-dir>` enforced (2026-11-30, owner: "take steps to move these folders
inside as well, and make sure you run inside <project> everytime"). `<cluster-root>/
env.sh` now defines `require_inside_<project> PATH...`, which refuses unless the working directory and
every path lie inside `<project-dir>`, both as written and with links resolved, and refuses
`..` escapes; `guard_test.sh` exercises all eleven cases on tcm-pc10 (old link paths, `/tmp`, a
link inside <project> pointing out, a working directory outside, and the three launchers' own path
sets), all right. The active launchers call it: `train_arm.sh` (now literal <project> paths, caches via
`env.sh`; arm N's running process keeps reading its as-run copy, `train_arm.sh.before-move`, which
the replacement did not touch), `stage1_job.sh` and the tests' `run_tests.sh`. The 33 launchers of
finished experiments (csp, mp20eval smoke, mp20full bundle, mp20train, mp20train2, mp20train3
profiles, phasec, phasec2-4, scaling) were repointed at the <project> folders, prefixes only, each
original kept as `NAME.as-run`; no launcher on the cluster names a `~` path now except the link
remover's two targets. The two links themselves stay until arm N's process exits, unless the owner
chooses to stop N.

Arm G restarted (registered 2026-11-30, before launch; owner: "Restart G on pc10 inside <project>").
Same registered arm and command, from scratch on tcm-pc10: code folder
`crystalatlas-mp20train3-20261129/code` (fingerprint `e38f1006ce51ff2a`, untouched since the first
launch), the same arguments and seed, through `train_arm.sh G` with every path inside
`<project-dir>` (the guard checks them). The killed run is kept as `runs/arm-G-killed-20261129`
with its logs as `logs/arm-G.*.killed-20261129`. Prediction: no path enters any computed value
(seeds are explicit; the store is opened and checked by fingerprint), and training is deterministic,
so the restarted run reproduces the killed run's 98 epoch records (`epoch-0000` to `epoch-0097`)
bit for bit in every metric, as are the baseline, after-composition and after-cover evaluations and
selections. Any difference is a reproducibility defect to be found before the D4 reading. Expected
time about 23 h (5.0 h to the end of the cover phase, about 9.1 min per geometry epoch). The four
tcm-pc10 stage-1 queues are re-armed so they wait for G, then run G's and N's shards 0-3.

Second full test run inside <project> (temporary files under `--basetemp` in <project>): 2 145 passed, 6
skipped, 2 expected failures, 45 subtests, 27.6 min, the same as the first. Its launcher then died
with "Stale file handle": `run_tests.sh` had been replaced from the gateway host while the bash reading it
ran on tcm-pc10, and on NFS that invalidates the reader's handle. Arm N's launcher on tcm-pc38
reads `train_arm.sh`, which was replaced the same way, so it will likely fail before writing
"finished arm-N exit S", the line the stage-1 queues wait for. `finish_line_N.sh` (tcm-pc38, from
08:26 UTC) waits for N's training process to exit and, if the launcher wrote no line within 60 s,
writes it: "exit 0" only if `runs/arm-N/result.json` (written last by a completed run) has status
"trained", otherwise "exit unknown", which the queues treat as failed; the line names its writer.
Its four decisions were checked on test inputs. Rule from now on: never replace or edit a file a
running script reads; write a new file under a new name.

GPU-use profile of a production geometry step (registered 2026-11-30, speed only, owner: "Yes,
profile it"). `profile_gpu_v7.py` gained two opt-in options (`--memory-fraction`; training-only
runs read just the run's contract) and now refuses a `--phases` list that is not a prefix of the
schedule. Arm N's contract on the first 2048 training records of the full store, batch 64, mixed
batching, fused-v1/fused-v1/batched-v1, 8 GB workspace, beside arm G on tcm-pc10 with GPU memory
capped at 40 %; per-process GPU use sampled with `nvidia-smi pmon`. Folder
`crystalatlas-gpuprof-20261130`. Prediction: the host side dominates. More than half of a
geometry step's wall time is Python on the CPU (batch assembly, exact audit and re-encoding,
per-part calls), and this process keeps the GPU busy less than 30 % of the time.

GPU-use profile read (2026-11-30, 08:28-08:42 UTC, tcm-pc10 beside arm G). Geometry, batch 64:
0.524 s per step, 122 records/s (production arm N on tcm-pc38: about 1.6 s per step). Per-process
GPU use from `nvidia-smi pmon`: this process 23.8 % mean SM while active (G 17.9 %). cProfile of
one geometry epoch (32 steps, 18.7 s): the network itself (transformer forward 0.38 s, backward
0.38 s, optimizer 0.33 s) is about 6 %. `linalg_svdvals` in `field.reduce_cartesian_to_intrinsic`
takes 5.36 s (29 %, 84 ms per call, 2 calls per step). Per-record Python work in building the
geometry targets is about 40 %: Loewner metric and pullback (2 048 calls, 1.8 s), endpoint and
residual draws (0.9 s + 0.3 s), torus canonicalization (4 160 calls, 1.3 s), small `solve` and
`eigh` calls (0.95 s, 0.72 s), and 11 271 `.item()` host synchronizations (1.48 s). Batch assembly
and collate are about 5 % (the audit is memoized after the warm epoch). Prediction holds: the
host side dominates and this process keeps the GPU busy under 30 %. This corrects the attribution
given to the owner earlier the same day (batch preparation and the exact checks): they are not
the geometry bottleneck. The bottlenecks are the svdvals call and the per-record target loops.

Arm G restart reproducibility, read 2026-11-30 18:25 UTC: prediction holds. All 98 epoch records
the killed run wrote (`epoch-0000` to `epoch-0097`) and the baseline, after-composition and
after-cover evaluations and both selections (103 files) are identical to the restarted run's, as
parsed JSON, every metric equal as a float. Only the stored checkpoint digests differ: checkpoints
also hold provenance (creation time) and the data contract's store path. The weights themselves
are not yet compared; that needs a GPU host. So the full-scale training is reproducible across
the move into <project> and a fresh launch. Progress at 18:18 UTC: G at geometry epoch 57 of 120
(about 8.9 min per epoch, ending about 03:40 UTC on 1 December); N at geometry epoch 99 of 120
(about 13 min per epoch, ending about 23:00 UTC).

Opt-in rank-certificate backend (2026-12-01, owner: "start making the SVD and target loops batched
and exact"). `crystalatlas.nn.field.RANK_CERTIFICATE_BACKENDS = ("device-v1", "host-lapack-v1")`;
the geometry field carries the choice at run time (default `device-v1`, not in the state dict or
any manifest); `--rank-certificate` on the training runner and the CSP evaluator (recorded in the
CSP header only when not the default). Measured on tcm-pc10 for batches of 64 centred Float64
Jacobians: cuSOLVER `svdvals` 1.3 ms (8 atoms, d = 12), 480 ms (20 atoms, d = 40), 620 ms (d = 57);
LAPACK on the host 0.7, 5.5 and 8.6 ms, max relative difference 3.3e-13. `eigvalsh(J^T J)` was
rejected (relative error up to 8e-9). `tests/test_rank_certificate_backend.py` (9 tests, CPU and
CUDA): every reduction returns the same tensor bit for bit under both backends; both refuse the
same inputs with the same message, except the printed condition number of an exactly deficient
matrix on CUDA (rounding noise, about 1e16); the training path passes the backend through and
its losses are bit-identical; the default is `device-v1`. Neighbouring field, path, objective
and CSP tests: 73 passed. Speed A/B registered before running: the production geometry profile
(as on 2026-11-30, without cProfile) under each backend, back to back on tcm-pc10 beside arm G.
Prediction: `host-lapack-v1` cuts the time per geometry step by at least 25 % (the device SVD
was 29 % of it).

Rank-certificate speed A/B read (2026-12-01, 02:30-02:56 UTC, tcm-pc10 beside arm G, code
`8da088d9f53ddd99`): geometry, batch 64, 0.486 s per step under `device-v1` and 0.395 s under
`host-lapack-v1`, 18.7 % less (131.6 -> 162.1 records/s); composition and cover unchanged
(0.055/0.055 and 0.199/0.193 s). The registered prediction (at least 25 %) fails. The likely
reason, not measured: the cuSOLVER cliff applies only to batches holding a crystal with more than
about 32 tangent coordinates, and the host route adds a copy and a synchronization of its own. The
option stays opt-in, a measured 1.23x on geometry steps.

Geometry path option `batched-v3` (2026-12-01): `batched-v1` with the residual-action draws issued
by the same calls in the same order (`randperm` per identical-orbit group, then the P-1 sign bits
or the normalizer gauge's per-orbit and automorphism indices) but read back once per batch, then
built by the legacy construction. Tests (tcm-pc10, CPU and CUDA, relabel-v1, normalizer-v2 and
normalizer-v3, sampled and Rao-Blackwell targets): the same draws consumed and the losses, the
sampled losses and every path state equal to `batched-v1` bit for bit; at least one host read
fewer per record. Speed A/B registered before running: the production geometry profile with
`--rank-certificate host-lapack-v1`, `batched-v1` then `batched-v3`. Prediction: `batched-v3`
cuts the geometry step time by at least 10 % more. The profile showed 11 271 `.item()` calls,
1.48 s of an 18.7 s epoch, about 8 %, mostly these draws; removing the synchronizations should
also let the GPU work overlap the host.

`batched-v3` speed A/B read (2026-12-01, 02:59-03:25 UTC, tcm-pc10 beside arm G, code
`903212f9548ee3c7`, both with `host-lapack-v1`): geometry 0.396 s per step (`batched-v1`; the
certificate A/B gave 0.395, so the measurement repeats) against 0.389 s (`batched-v3`), 1.8 %
less. The registered prediction (at least 10 %) fails: the residual-draw reads were not most of
the 11 271 host reads. The option stays (bit-identical, tested); it is not worth enabling on its
own. A fresh cProfile of the geometry epoch with both options follows, to re-rank the remaining
cost before further work.

Geometry cProfile with `host-lapack-v1` and `batched-v3` (2026-12-01, 03:25-03:39 UTC, tcm-pc10,
one epoch of 32 steps, 14.27 s under the profiler; 18.7 s on 2026-11-30 without the options).
Remaining cost, re-ranked: `expand_padded` 3.04 s (21 %), of which the per-record Loewner metric
from the latent (`_metric_from_latent`, 2 048 calls) is 1.94 s; per-chart lattice pullback
metrics 1.51 s (11 %; `_loewner_pullback_metric`, 1 178 calls); torus canonicalization 1.35 s
(9 %; 4 160 calls, one `solve` each); `inspect_gradients` 1.29 s (9 %, 64 calls); the host
certificate 1.30 s (svdvals 0.41 s; the copy also absorbs the wait for the GPU work queued
before it); 10 924 `.item()` calls 1.20 s, outside the residual draws; batch assembly 0.94 s;
the network's forward and backward about 0.76 s. Next targets in order: the per-record Loewner
metrics inside `expand_padded` and the pullback (about 32 %, deterministic functions of each
step's states, so batchable to rounding), then the torus canonicalization, then the source of
the remaining host reads.

Geometry path option `batched-v4` (2026-12-01): the draws and paths of `batched-v3`, expanded by
one `PaddedCoverPlan` per batch with the new plan option `chart_rows="per-row-v1"`. Finding while
building it: the Loewner bounds (lower, upper) are per cover, not per model (three covers of the
test fixture give three pairs), so grouping by chart, as `PaddedCoverPlan` (default
`per-chart-v1`, unchanged; the mixed-v1 sampler uses it) and `lattice_pullback_metrics_by_chart`
do, leaves dozens of groups in a mixed batch. That is why the 2026-12-01 cProfile counted 1 178
pullback calls in 32 steps. `per-row-v1` passes the bounds as per-row tensors
(`loewner_whitened_metric_rows`: the same formulas, with `ln c` by `torch.log` of the row values),
so the chart metric, the torus canonicalization and the pullback metric are each one batched call;
the per-record rows are stacked with `pad_sequence` and the composition rows sent in one transfer.
Tests (tcm-pc10, `tests/test_batched_v4_expansion.py`, 33 pass, CPU and CUDA): the per-row map and
its gradient equal the scalar map to 1e-13/1e-12; both plan modes equal the per-record bridge and
the per-record pullback metric to 1e-12, with the identity on padded slots whatever they hold; ball
rows stay apart; and the objective consumes the same draws, builds bit-identical paths and gives
`batched-v3`'s losses (rtol 1e-10) and geometry-field gradients (rtol 1e-8) for relabel-v1,
normalizer-v2 and normalizer-v3, sampled and Rao-Blackwell targets, loewner-v2 and ball-v1 (the
ball chart falls back to the per-chart pullback). `test_mixed_sampler.py`, `test_padded_batching.py`
and `test_batched_cfm_paths.py` still pass.

Speed A/B registered before running (tcm-pc10, beside G's four CSP shards, which share the GPU):
the production geometry profile (arm N's contract, 2 048 records, batch 64, `host-lapack-v1`,
memory fraction 0.25 so the profile cannot take the shards' memory), alternated `batched-v3`,
`batched-v4`, `batched-v3`, `batched-v4` because the shards' load drifts. Prediction: the mean
`batched-v4` geometry step time is at least 15 % below the mean `batched-v3` one, and each pair
shows a reduction. Basis: the per-record chart metric (1.94 s), the per-chart pullbacks (1.51 s)
and half the canonicalization solves (about 0.65 s) were about 4.1 s of the 14.3 s profiled epoch,
discounted for cProfile's inflation of Python-heavy code. Absolute times are not comparable with
the earlier A/Bs, which ran beside training, not beside CSP shards.

`batched-v4` speed A/B, first attempt (2026-12-01 05:05-05:18 UTC, tcm-pc10, code
`8e54b9e0c549b64f`): not read. The first `batched-v3` run reached the geometry phase and stopped
on the 0.25 memory cap (a 700 MiB allocation; the cap did its job, and G's four CSP shards ran
on). The phases it did finish show the measurement is not usable beside the shards anyway: the
GPU was 99.8 % busy and the cover phase took 1.665 s per step against 0.193 s beside training
earlier today, so step times would mostly measure the shards. The registered A/B waits for a free
GPU; the prediction stands unchanged. (An earlier launch at 05:04 stopped on argument parsing: the
code copy held a stale `profile_gpu_v7.py`; nothing ran.)

Full test suite on the current tree (2026-12-01 05:20-05:51 UTC, tcm-pc10 beside G's CSP shards,
code `59e91957c943481b`, with the rank-certificate option, `batched-v3` and `batched-v4`): 2 200
passed, 6 skipped, 2 xfailed, 0 failed (2 145 passed on 2026-11-30 before these changes).

Stage-1 CSP on one GPU (owner, 2026-12-01: "we need to free one of them"; "Yes, halt pc10"). At
06:47 UTC the four tcm-pc10 queues were stopped by process group (`stop_queues.sh`), which also
ended arm G's shards 0-3 mid-run; the STOP file was not used, since pc38's queues read it too.
Progress kept, checked at 06:48 UTC: G shards 0-3 hold 176, 175, 168 and 168 finished cases, no
torn line, and one structure line per finished case. pc10's GPU is free. tcm-pc38 is untouched:
N shards 4-6, then its queues run G shards 4-6. To finish later, after pc38's queues are done:
`stage1_job.sh G k --resume` for k = 0-3, then `stage1_job.sh N k` for k = 0-3 (not started), at
most three at a time on one GPU. Each case has its own seed, so the resumed shards give the same
measurement as an uninterrupted run, and cross-host results are bit-identical (2026-11-28), so
shards from both hosts merge as registered. Nothing about the protocol changes.

Stage-1 resume (2026-12-02). pc38's queues finished N shards 4-6 (2026-12-01 13:25-13:59 UTC) and
G shards 4-6 (2026-12-02 04:30-05:34 UTC), 1 258 cases each, and exited. At 05:59 UTC G shards 0-2
were relaunched on tcm-pc38 with `--resume` (code `a814735abcaa8dfb`, the same as all 13 earlier
stage-1 launches), three at a time; their earlier `.jsonl`, `.structures.jsonl` and `.log` were
copied to `*.before-resume-20261202` first. By 06:18 UTC they had added 9, 8 and 7 cases. G shard 3
and N shards 0-3 follow by hand.

`batched-v4` speed A/B, amendment registered before running (owner, 2026-12-02: run it on pc38
when G shards 0-2 finish, before the next stage-1 batch). Changed: the host is tcm-pc38 with an
idle GPU (a one-shot waiter starts it only after G shards 0-2 have exited and no compute process
is on the GPU), and the memory fraction is 0.4 (0.25 stopped the geometry phase on 2026-12-01).
Unchanged: code `8e54b9e0c549b64f`, the production geometry profile (arm N's contract, 2 048
records, batch 64, `host-lapack-v1`), the order `batched-v3`, `batched-v4`, `batched-v3`,
`batched-v4`, and the prediction (mean `batched-v4` geometry step time at least 15 % below the
mean `batched-v3` one, and a reduction in each pair). Absolute times compare with the 2026-11-30
production profile only as a cross-check: that ran on pc10 beside training.

Stage-1 interim look (owner, 2026-12-02 ~09:30 UTC: "Yes, early look"). Not the registered
measurement and not a stopping point: the D4 test stays the full-test pymatgen McNemar. Read from
the finished shards 4-6 of both arms (3 771 paired cases, 43 % of the 8 803 accepted test rows),
with the evaluator's internal certified matcher (length 0.3, angle 10 degrees), not pymatgen.
match@20: N 0.6237, G 0.6295 (SE 0.008 each); times 8 803/9 046 for the registered denominator,
N 0.607, G 0.613. Discordant pairs: G only 229, N only 207 (interim exact McNemar p = 0.31).
First-attempt match (the top-class attempt, not the iid-v1 match@1 of stage 2): N 0.332, G 0.372.
match@20 by primitive atom count, N / G: 1-6 atoms 0.886 / 0.912, 7-12 0.643 / 0.627, 13-20
0.326 / 0.334. Mean internal RMS of the best match 0.070 / 0.071 (units not yet checked against
pymatgen's normalized RMS). Valid candidates 19.90 / 19.93 of 20; no request errors. Shards 4-6
are the last three of seven record-hash shards, so they need not be representative.

`batched-v4` speed A/B, result (2026-12-02 19:46-20:59 UTC, tcm-pc38, idle GPU, memory fraction
0.4, code `8e54b9e0c549b64f`, as amended above). Geometry seconds per step at batch 64 over 32
steps: v3a 0.4957, v4a 0.3285, v3b 0.4922, v4b 0.3273. Means: `batched-v3` 0.4940, `batched-v4`
0.3279, a 33.6 % reduction (pairs: 33.7 % and 33.5 %); records per second 129.6 -> 195.2. The
composition (0.081 s) and cover (0.210 s) phases are unchanged, as they should be. Prediction (at
least 15 % lower, a reduction in each pair): supported, with margin. The registered basis put the
saving at about 4.1 s of a 14.3 s profiled epoch; the measured epoch fell from 15.8 s to 10.5 s.
Not yet shown: the wall-clock saving of a full training run (validation and logging are outside
these steps). `batched-v4` stays opt-in; the default is the owner's decision.

Stage-1 last batch: after the A/B, pc38 sat idle from 20:59 to 22:03 UTC because the launch was
waiting on this session, which had ended. G shard 3 (`--resume`, from 169 cases) and N shards 0
and 1 were launched at 22:03 UTC (code `a814735abcaa8dfb`). N shards 2 and 3 follow.
Hand-off (owner, 2026-12-03: "Yes, set it up"): `wait_then_N23.sh` on pc38, started 22:05 UTC,
waits until G 3, N 0 and N 1 have exited, then starts N shards 2 and 3 once each (skipping any
already started) and exits. It honours the STOP file and starts nothing else.
Hand-off, second version (2026-12-03 ~11:35 UTC): the owner's own jobs now share pc38's GPU (1.8 GB
free), and `stage1_job.sh` refuses once under 3 000 MiB, so `wait_then_N23.sh` could have left N 2
and N 3 unstarted. It was replaced by `wait_then_N23b.sh`, which waits for 4 500 MiB before each
launch. The running shards were not touched; an out-of-memory error would end a shard with a
traceback (no handler on the sampling path records it as a failed attempt), and none has occurred.

## Stage 1 complete; scoring plan fixed before any pymatgen score exists (2026-12-04)

All 14 shards finished with exit 0 and no traceback (last: N 3, 2026-12-04 00:45 UTC): 8 803 cases
per arm. Merge with `merge_csp_shards_v7.py`, then `score_benchmark_pymatgen_v7.py csp` (the
registered evaluation code folder, `a814735abcaa8dfb`) against `test.csv` (`dd605c75...`, 9 046
rows), on tcm-pc38's CPU. The registration names the matcher and the denominator but not the
scorer's validity rule. Fixed now: D4 reads `at_20` of the `pymatgen` matcher under
`cdvae-structural`, the scorer's published rule; the `harness` rule is reported beside it and
decides nothing. Pairing: by `test.csv` row (material id), all 9 046 rows, absent rows missing for
both arms. Decision rule unchanged. The interim look of 2026-12-02 (certified matcher, 3 771 pairs)
has been seen; it changes none of this.
Scoring run (2026-12-04). On tcm-pc38: both merges 07:16-07:17 UTC (exit 0; harness match@20 with
the certified matcher, over 8 803 cases: N 0.6190, G 0.6274), then pymatgen scoring of N
07:17-07:53 UTC (exit 0; read below) and of G from 07:53 UTC. The owner then asked to move the CPU
work to the Mac because pc38 was about to be shut down: G's scoring was stopped unfinished (no
output written), and both arms are rescored on the Mac so that one pymatgen version scores both
(the Mac's adapter venv has pymatgen 2026.10.16; the cluster's has 2026.10.24). Inputs copied
through the gateway host with equal sha256 (merged results, structure exports, `test.csv` `dd605c75...`),
code folder fingerprint `a814735abcaa8dfb` recomputed on the Mac. The cluster's N score is kept
as a cross-check of the version change. Cluster N, pymatgen 2026.10.24, cdvae-structural rule,
denominator 9 046: match@20 0.67776, match@1 (first candidate) 0.34623; certified matcher 0.60170
and 0.31660; rotations-only pymatgen 0.67588.

## Result: D4 (read 2026-12-04)

Scored on the Mac, 08:30-09:00 UTC, both arms in parallel, exit 0, no pymatgen errors (pymatgen
2026.9.24 with pymatgen-core 2026.10.16, Python 3.12.9; code `a814735abcaa8dfb`). Outputs and the
test script are on the shared home in `crystalatlas-mp20eval-20261129/scores/` (`*.pymatgen-mac.json`,
`d4_result.json`, sha256 equal on both sides). Per-row outcomes were recomputed with the scorer's
own functions and equal its totals; both files list the same 9 046 `test.csv` rows in the same order.

| test.csv rows (9 046), pymatgen, cdvae-structural | N (`nu-first-v1`) | G (`group-first-v1`) |
|---|---|---|
| match@20 (`top-classes-v1`) | 0.67842 (6 137) | **0.68793** (6 223) |
| first candidate (not the registered iid-v1 match@1) | 0.34601 (3 130) | 0.39664 (3 588) |
| mean RMS of the best match, at 20 | 0.1125 | 0.1120 |
| mean RMS, first candidate | 0.1040 | 0.1052 |
| mirror-image effect at 20 (pymatgen - rotations-only) | 0.0019 | 0.0015 |

**D4, primary:** G minus N in match@20 = +0.0095 (G only 648, N only 562, both 5 575), exact
two-sided McNemar p = 0.0145. **The prediction (no significant difference) is falsified.** By the
registered decision rule, G is higher with p < 0.05, so the default becomes group-first; the code
default is not changed until the owner confirms. Under the `harness` rule (reported, not deciding)
the result is the same: +0.0096, p = 0.0130. The first-candidate rate differs more (+0.051, G only
950 against 492, p = 7e-34), but the first candidate is the top-class attempt, not the registered
match@1.
Calibration (not a gate): the better arm's match@20 0.688 is inside the 80 % interval 0.40-0.70,
above its centre 0.55.
Version check: the cluster's score of N (pymatgen 2026.10.24) gives match@20 0.67776 and first
candidate 0.34623, against 0.67842 and 0.34601 on the Mac: 6 and 2 cases of 9 046 change with the
pymatgen version. D4 used one version for both arms.
Against the literature (published values, not rerun here): match@20 DiffCSP 0.779, CrystalFlow 0.783,
uFlowCSP 0.836; RMS at 20 DiffCSP 0.049, CrystalFlow 0.058. CrystalAtlas is about 9-15 points lower
in match rate and about twice their RMS: its matched structures are farther from the target.
Not yet read: stage 2 (the better arm, G, on the reduced-formula track and under `iid-v1`).

Default switched (owner, 2026-12-04: "Yes, switch it", in answer to "Should I switch the default
to group-first?"). New runs of `scripts/train_research_v7.py` train `group-first-v1` unless they
declare the new option `nu-first`: `with_default_factorization` appends `group-first` to an
`--options` list that names neither, and the run records the expanded list. `ModelConfig`'s field
default stays `nu-first-v1`, because configs omit the field at that value (historical
fingerprints) and `run_config` rebuilds every earlier run from its recorded options: `default`,
no options and lists without `group-first` (arm N's `band-limited-time`) still rebuild as
nu-first, and `--options nu-first` has the legacy fingerprint. Tests first
(`tests/test_research_options_v7.py`, five new: three failed before the change, the two that pin
old runs passed before and after); then that file and the seven other test files that import the
runner, Mac CPU: 125 passed, 1 skipped (CUDA), 1 xfailed (the dyadic time-feature default, H4/M3).
Not committed.

## Stage 2a: arm G, match@1 under `iid-v1` (registered 2026-12-06, before any of it ran)

Owner decision: "match@1 first", in answer to "Which part of stage 2 should start on pc38?". Stage 2
is split: 2a (this entry) is `iid-v1` at one candidate on both tracks; 2b (the reduced-formula
track under `top-classes-v1`, 20 candidates, about two days) waits for a later decision. Arm G's
`after-geometry` checkpoint, test partition, both tracks, `iid-v1`, one candidate, `mixed-v1`,
`--skip-map --skip-consensus --save-structures`, three shards on tcm-pc38 only (tcm-pc10 is the
owner's), code `a814735abcaa8dfb` (the stage-1 folder, unchanged). Scripts on the shared home:
`stage2_iid_job.sh` (stage 1's job with only the protocol, tracks, candidate count, shard count and
output folder changed) and `stage2_iid_launch.sh` (one shot: starts the three shards 10 min apart,
waits for all three, merges, scores with pymatgen on the CPU; honours the STOP file, stops at the
first failure, never overwrites).

Measurements (pymatgen StructureMatcher stol 0.5, ltol 0.3, angle_tol 10; `cdvae-structural`;
denominator 9 046 per track, the 243 rejected rows are misses) and predictions, fixed now:
- match@1, primitive-count track (the literature's setting): the registered calibration stands,
  0.35, 80 % interval 0.22-0.48. Updated point after stage 1 (written here before the run, the
  registered interval is what is read): 0.33, because on validation (P-D2) the iid first attempt
  matched about 0.6 times as often as the top-class first attempt, and stage 1's top-class first
  candidate was 0.397; the ratio is likely closer to 1 on the full set, where the classes are
  more often right.
- match@1, reduced-formula track (new): 0.25, 80 % interval 0.15-0.38.
- Descriptive, not tested: the paired primitive-count table against stage 1's first candidate,
  mean RMS of matched first attempts, and the published match@1 values (DiffCSP 0.515, FlowMM
  0.614, CrystalFlow 0.620, MaskGXT 0.738), which are not rerun here.

Stage 2a, first attempt failed (2026-12-05 23:39 UTC to 2026-12-06 00:05 UTC, no result read).
The launcher was first refused by `require_inside_<project>` (it ran from the home folder; it now
changes to the evaluation folder first). The relaunch started shards 0-2, but shard 0 stopped after
its 20 min setup (loading the shard's 2 934 test records) with `DomainError: the consensus rule needs
at least two candidates`: `evaluate_csp` refuses one candidate even with `--skip-consensus`, and
smoke test A had used more. Shards 1 and 2, still in setup, were stopped by PID; the outputs are kept
in `stage2-failed-1cand-20261206/` and `logs/stage2-failed-1cand-20261206/`. No case was computed.
Amendment, before any case: two candidates instead of one, with no code change (the code folder
stays `a814735abcaa8dfb`). Under `iid-v1` the candidates are independent selector draws, so the
first of two is one i.i.d. draw, the measurement registered above; match@1 is read from it as
registered, and the second candidate is reported only as match@2 (descriptive). The predictions
above are unchanged. Relaunched 2026-12-06 00:06:54 UTC (shard 0; shards 1 and 2 at 10 min
intervals).

Stage 2a interim look (2026-12-06 04:10 UTC, not a result): all three shards running since 00:06,
00:16 and 00:26 UTC, no error, still on the primitive-count track (5 820 of 17 606 cases). The
harness's certified matcher (stricter than pymatgen, and over computed cases rather than the 9 046
rows): first candidate 0.278, either of two 0.348; median sampling 6.0 s per case, about six times
the 1 s assumed, so the run ends near 11:30-12:00 UTC rather than after four hours.

## Step 1 of the 2026-12-06 review (registered 2026-12-06, before any of it ran)

Owner decision: "Start step 1", in answer to "Shall I start plan step 1, the checks that need no
retraining?" (review `artifacts/peer_review_2026-12-06/REVIEW.md`, section 7).

Code (tests first; each new test failed before its change):
- H1: `evaluate_csp` accepts one candidate when the consensus rule is skipped, and still refuses
  one candidate with consensus and zero candidates always
  (`tests/test_csp_evaluation_v7.py::test_one_candidate_is_allowed_only_without_the_consensus_rule`).
- 5.3(d) velocity anti-annealing, opt-in: `flow.anti_annealed_field` integrates
  `(1 + s t) v_t` with one `s` for the lattice block and one for the torus block;
  `LearnedCrystalGenerator.velocity_anti_annealing = (s_lattice, s_torus)`, default `None`, used
  by both geometry samplers and never by the likelihood path; `(0, 0)` returns the field itself,
  so it equals the default bit for bit (tested on both samplers);
  `evaluate_csp_research_v7.py --velocity-anti-annealing S_LATTICE,S_TORUS`, recorded in the
  result header only when given, so earlier headers and resumes are unchanged
  (`tests/test_velocity_anti_annealing.py`, parser test in `tests/test_csp_shards_v7.py`).
  68 tests across the six touched or dependent test files pass (1 CUDA skip).
- 5.3(c) the lattice score corrector is deferred: on E1, 73 % of the excess error sits in the
  torus block, whose base is uniform and has no Gaussian score identity, and per-member corrector
  noise needs its own reproducible streams. Not measured; reported as deferred.

A1, analogue cover-class coverage (CPU on tcm-pc38, no model;
`artifacts/peer_review_2026-12-06/analogue_coverage.py`, every choice in its docstring). For
each validation and test record, training records with the same reduced-count pattern and the
same formula units per primitive cell propose their Wyckoff tables with the species substituted
by the least-distance count-preserving bijection, canonicalized as the selector's classes are.
Coverage at k = the target's class key among the first k distinct proposals, under two orders
fixed now (nearest analogue first; kernel vote with h = 1). On test, with stage 1's arm-G result,
the union "analogue proposals at k or target table tried by the selector" is descriptive.
Predictions:
- A1a: validation coverage at k = 20 under the vote order is at least 0.55 (point 0.65).
- A1b: test union at k = 20 is at least 0.80 (selector alone 0.691); point 0.84.
- A1c: coverage at k = 1 under the vote order is at least 0.30.
Decision: if A1b holds, build the pooled prior of review 5.2 (fitted on validation log loss); if
the union adds less than 0.05, the analogue route is dropped.

S1, anti-annealing screen (GPU on tcm-pc38 after stage 2a has finished and been scored; owner's
rule: pc38 only). Arm G `after-geometry`, validation partition, the first 600 records in
record-id order (`--max-cases 600`; record ids are hashes, so the prefix is a fixed pseudo-random
subset), primitive-count track, `top-classes-v1`, 20 candidates, `mixed-v1`, MAP and consensus
skipped. Arms: control (no option), `--velocity-anti-annealing 0,2`, `0,5`, `0,10` (torus block
only; the lattice is left alone because its error is the smaller part). Primary: match@20 on the
certified matcher, each arm minus control, exact two-sided McNemar by record; secondary: mean RMS
of matched first attempts and structural validity.
Predictions:
- S1a: the best of the three arms is higher than control by at least 2 points; point +4.
- S1b: s = 10 has lower validity than control (more coincident atoms).
- S1c: matched RMS falls monotonically in s.
Decision: an arm becomes a candidate for the test protocol only if it beats control with
p < 0.05 after a Holm correction over the three arms; it is then reported as a separate,
declared sampler, never as the default, until the owner decides.

Step 1 launch record (2026-12-06). Code folder `crystalatlas-review-20261206/code` (109 files:
`src`, `scripts`, `pyproject.toml`, the crystallography receipt and the A1 script; fingerprint
`3bbd6f118a28c993`, equal on the Mac and the host). A1: the script caches each group's
normalizer row permutations (the class key is the same minimum over the same permutations; it
checks itself against `canonical_table` on 20 validation records before running) and skips the
training records' own keys, which are never used. Smokes on tcm-pc38: A1 with 50 and 300 records
per partition (exit 0; numbers from a 300-record index are not read); the full A1 run started
05:57:40 UTC at nice 19 beside stage 2a. S1: `s1_job.sh` smoke (`t5`, 2 validation records,
05:59-06:07 UTC, exit 0, header records `velocity_anti_annealing [0.0, 5.0]`; numbers not read).
`s1_queue.sh` (one shot: waits for stage 2a's launcher to exit, then the four arms at most three
at a time, >= 4500 MiB free, STOP files) is written but not armed: it waits for the owner.
A1's first full run (05:57 UTC) failed at 06:06 UTC before any result: `OSError: Too many open
files` while mapping the store's shards (the launcher lacked the `ulimit -Sn 65536` of the job
scripts; its last log line also said exit 0 because `$(date)` reset `$?`). Both fixed in
`a1_run.sh` (no code change, fingerprint unchanged); relaunched 06:12:41 UTC; the failed log is
kept as `logs/a1_full.failed-nofile.out`. S1 queue armed 06:12:05 UTC (owner: "Yes, arm it", in
answer to "Should the anti-annealing screen start automatically once stage 2a finishes?"); it
waits for stage 2a's launcher to exit.

A1 result (2026-12-06, 06:12:41-06:25:14 UTC, tcm-pc38 CPU at nice 19, code fingerprint
`3bbd6f118a28c993`, 751 s; `out/a1_full.json` in the review folder). The cached class keys equalled
`canonical_table` on the 20 check records; nu is divisible by the centring index on every
training record (1.0000). Records without any analogue (no training record with the same count
pattern and formula units per primitive cell): validation 43 of 8 771, test 40 of 8 803.

| partition | order | k = 1 | k = 5 | k = 10 | k = 20 |
|---|---|---|---|---|---|
| validation | nearest | 0.636 | 0.838 | 0.875 | 0.896 |
| validation | vote | 0.657 | 0.843 | 0.875 | 0.897 |
| test | nearest | 0.621 | 0.839 | 0.876 | 0.898 |
| test | vote | 0.648 | 0.841 | 0.877 | 0.900 |
| test | union with stage 1 (vote) | 0.794 | 0.876 | 0.898 | 0.913 |

Stage 1's selector alone tried the target table on 0.691 of test records.
- A1a (validation vote coverage at k = 20 at least 0.55, point 0.65): 0.897. Supported; the point
  prediction was far too low.
- A1b (test union at k = 20 at least 0.80, point 0.84): 0.913. Supported.
- A1c (vote coverage at k = 1 at least 0.30): 0.657 on validation. Supported.
Decision, as registered: the union adds 0.222 (more than 0.05), so the pooled prior of review 5.2
is built next, fitted on validation log loss. What this does and does not show: it is cover-class
coverage, an upper bound on what a sampler using these proposals can match, not a match rate. The
geometry must still be found, and a class proposed at k costs one of the 20 candidates. Still, a
nearest-chemistry substitution with no fitted parameter names the target's class first for about
two records in three, and within 20 proposals for nine in ten. At the same budget of 20 the trained
selector reached 0.691. Training-set analogues are allowed under the protocol: only the training
partition is indexed.

Step 2 (throughput; owner, 2026-12-06: "Start step 2"). Working tree, not yet committed or
copied to a cluster folder.
- H3, exact resume (`scripts/train_research_v7.py`). The phase loop moved verbatim into
  `run_phases`. `--checkpoint-every K` writes a resume point (trainer checkpoint plus the loop's
  own state: phase, epoch, validation history, best weights so far, evaluations) after every
  K-th epoch of a phase except its last. The point goes into a fresh folder, and the pointer
  `resume-latest.json` is then replaced atomically. `--resume` continues from the latest point
  only if every other argument and the rebuilt training contract equal the recorded ones.
  Records the interrupted run wrote after the point are moved to `interrupted-after-*`, not
  overwritten. `--stop-after-epoch` serves the tests. Tests (`tests/test_research_resume.py`):
  - resume points change nothing;
  - runs stopped after the last composition epoch, the last cover epoch and mid-geometry resume
    to the uninterrupted run bit for bit (weights, optimizer moments, EMA, cursor, every epoch,
    selection and evaluation record);
  - later records are moved aside;
  - a missing or tampered point is refused.
- H4, patience (`--patience P`, default 0 = off, needs `--select-best`;
  `ScalableTrainer.end_phase_early`). It ends a phase after P consecutive evaluations in which
  neither weight candidate strictly improved the phase's best validation value. The trainer then
  moves to the next nonempty phase's first epoch; the schedule's epoch counts stay the maximum
  budget. Selection, best-weight restoration and the phase-end checkpoint proceed as usual. The
  selection record gains `early_stop` and the scientific manifest gains `model_selection.patience`,
  both only when the option is set. Tests:
  - the trainer moves to the right boundary, skips empty phases, trains the next factor only,
    and refuses inside an epoch, at a phase's first epoch and after completion;
  - with scripted validation values the loop stops exactly where registered;
  - patience 0 equals the plain loop;
  - runs stopped one evaluation short of each stop resume to the uninterrupted run. A mutation
    that drops the restored count fails both cases.
  Suites importing the runner or the trainer: 162 passed, 2 skipped, 1 xfailed. Lint adds
  nothing (the I001 import-order finding is in HEAD).
- H5, geometry throughput: mostly delivered already, so the review's statement needs this
  correction. The review cited the 2026-11-30 profile, in which per-record target construction
  was about 40 % of a geometry step. Since then three opt-in options have landed and been
  measured, each against its predecessor:
  - `--rank-certificate host-lapack-v1`: 1.23x (2026-12-01);
  - `batched-v3`: 1.02x, bit-identical;
  - `batched-v4`: 1.51x on an idle pc38 (2026-12-02), batching the Loewner metric, the torus
    canonicalization and the pullback.
  The full runs used `batched-v1` with `device-v1`, so the product (about 1.9x) has never been
  measured in one setting, and no profile of the combination exists. Still visible in the 11-30
  profile: `inspect_gradients` (two passes per step, about one tensor-wise `isfinite` and
  reduction per parameter, around 20 % of a batch-16 step) and data collation (about 15 % at
  batch 16, less at 64). Plan, registered now, to run on pc38 only when the GPU is free (after S1),
  with the owner's go-ahead:
  - H5a: one same-host A/B, alternated twice, of the full-run setting (`batched-v1`,
    `device-v1`) against `batched-v4` with `host-lapack-v1`. Profile: production arm G
    contract, 2 048 records, batch 64. Prediction: at least 1.7x geometry records per second
    (point 1.9x) and unchanged composition and cover step times.
  - H5b: a cProfile of the combination, to rank what is left before any new vectorization
    (candidates: `torch._foreach` gradient statistics as an opt-in, and collation).
  The review's gate (at least 2x) is read on H5a.

H5a/H5b launch record (owner, 2026-12-06: "Yes, queue it", in answer to "Queue the H5a speed check
on pc38 to run after S1?"). Folder `<cluster-root>/crystalatlas-h5a-20261206`.
Code: the tested copy `crystalatlas-gpuprof-20261201/code-v4` of the 2026-12-02 A/B (fingerprint
`8e54b9e0c549b64f`, read only); profiler `profile_gpu_v7.py`. `h5a_job.sh` runs the following on
arm G's contract (`crystalatlas-mp20train3-20261129/runs/arm-G`), 2 048 records, batch 64, all
three phases, `fused-v1` composition and cover batching, an 8 GB geometry workspace and memory
fraction 0.4:
- A = `batched-v1` with `device-v1` (the full-run setting);
- B = `batched-v4` with `host-lapack-v1`;
- the order Aa, Ba, Ab, Bb, then `profB` (H5b: B with `--cprofile-top 60`).
Each run refuses to start on a STOP file, on less than 5 000 MiB free, or on any other compute
process on the GPU. The prediction and the gate are as registered above. They are read on the
mean geometry records per second of the four runs Aa, Ba, Ab and Bb; `profB` is only for ranking.
Smoke (08:10-08:16 UTC, B only, 128 records, batch 16, memory fraction 0.1, beside stage 2a):
exit 0. Its numbers are not read. The one-shot waiter `h5a_wait.sh`, armed 08:17:10 UTC, waits
until stage 2a, the S1 queue and its arms have exited and the GPU has no compute process, then
runs `h5a_job.sh` once. It honours the STOP files of this folder, the review folder and the eval
folder.

## Step 3 of the 2026-12-06 review: a converged, precision-oriented arm G (registered 2026-12-06, before any of it ran)

Owner, 2026-12-06: "Start step 3". Why: arm G stopped while still improving. Its cover
validation NLL (EMA) fell at every one of its last eight evaluations, 4.324 to 4.114 over
epochs 26-40 of 40. Its geometry CFM validation fell from 7.707 to 7.298 over epochs 50-120 of
120. Only the composition factor reached a minimum (epoch 26 of 30). Two precision options are
implemented and tested but were never used at scale:
- the isotropic `cartesian-v2` endpoint kernel, σ in ångström. The runs used `fractional-v1`
  with σ = 0.03 in fractional units, which blurs a 15 Å axis by about 0.45 Å;
- the Rao-Blackwellized CFM target `rao-blackwell-v1`, which removed 92 % of the late-time
  target noise on E1.

**Arm C3** (one run, tcm-pc38 only):
- Arm G's recorded contract (`crystalatlas-mp20train3-20261129/runs/arm-G`), with only these
  changes:
  - options `band-limited-time,group-first,cartesian-kernel,rao-blackwell` (σ 0.05 Å, the
    option's declared default);
  - `--epochs 40,120,400` as maximum budgets, with `--patience 5` (evaluations without strict
    improvement; with `--eval-every 2,2,10` that is 10, 10 and 50 epochs);
  - `--checkpoint-every 10` (resume points, H3);
  - speed options `--geometry-path-batching batched-v4 --rank-certificate host-lapack-v1`
    (tested equal to `batched-v1` and `device-v1` to rounding).
- Unchanged from G: profile `research-medium`, domain v7, split `upstream-v1`, batch 64 mixed,
  learning rate 2e-4 for every factor, EMA 0.999 with `--select-best`, mixed evaluation
  batching, 4 validation draws, seed 20261030, fused composition and cover batching, the 8 GB
  geometry workspace.
- Evaluation: the after-geometry checkpoint on S1's validation subset and protocol: the first
  600 validation records in record-id order, primitive-count track, `top-classes-v1`, 20
  candidates, `mixed-v1`, MAP and consensus skipped. It runs with the review folder's evaluator
  (code `3bbd6f118a28c993`), the one that runs S1's control arm, so the pair differs only in
  the checkpoint. The control is S1's control arm, arm G's after-geometry checkpoint, not yet
  read.
- What is confounded: convergence, the kernel and the target change together, as the review's
  plan states. A positive result shows the bundle helps, not which part. Attribution is a
  later factorial, run only if S3a holds.

Predictions (match by the evaluator's certified matcher, the same for both arms):
- **S3a (primary):** C3's match@20 on the 600 records is higher than the control's, exact
  two-sided McNemar p < 0.05. Point +8 points, 80 % interval +3 to +14.
- S3b: the gain on records with at least 13 primitive atoms is larger than on records with at
  most 8 (descriptive; about 190 and 270 records).
- S3c: the median matched RMS falls, by at least a third on records with at least 13 atoms.
- S3d: the cover phase stops by patience before epoch 120, at a selected validation NLL below
  G's 4.114 (point 3.95). The cover factor and its data are the same as G's; only the budget
  differs. So this NLL is comparable across the two runs, unlike the geometry CFM loss, whose
  kernel and target change.
- S3e: the target table is tried on more of the 600 records than under the control.

Decision: if S3a holds, the owner decides whether C3 gets the one full test evaluation (7
shards, about 1.5 GPU-days). The test is not run without that decision, and nothing about the
protocol changes for it. If S3a fails, C3 is not tested. The next step is then the factorial
(kernel and target apart) on validation.

Cost, fixed now:
- the re-audit, about 3.5 h on pc38;
- composition about 0.6 h;
- cover at most 120 epochs at about 90 s each, about 3 h;
- geometry at most 400 epochs, at about 140 s each if the 2026-12-02 rate holds under the new
  kernel and target, about 15.5 h;
- evaluations about 3-4 h.
At most about 26 h in all, less if patience stops a phase. The validation CSP of C3 takes
about 2-3 h. The launch waits for a free GPU (after stage 2a, S1 and H5a) and for the owner's
go-ahead to chain it.

Step 3 build record (2026-12-06). Folder `<cluster-root>/crystalatlas-step3-20261206`.
- Code: a copy of the Mac working tree (`src`, `scripts`, `pyproject.toml`, the crystallography
  receipt; 108 files, fingerprint `0bccead5c32b8205`, equal on the Mac and the host), with H3
  and H4. It is not yet committed.
- `train_c3.sh` (modes full, resume and smoke) and `eval_c3.sh` (the review folder's evaluator,
  code `3bbd6f118a28c993`, with S1's protocol).
- Smoke on tcm-pc38 beside stage 2a (11:10-11:24 UTC; numbers not read). Training on 64 records
  per partition, epochs 1, 1 and 2, exit 0. The contract records `cartesian-v2` (σ 0.05),
  `rao-blackwell-v1`, `patience: 5`, `batched-v4` and `host-lapack-v1`, and a resume point was
  written after the first geometry epoch. The evaluator then loaded the smoke checkpoint and
  ran 2 validation cases, exit 0.
- `c3_wait.sh` (one shot: waits until stage 2a, S1 and H5a have exited and the GPU is idle,
  trains C3 once, then runs its validation CSP only if training exits 0; no retries; STOP files)
  is written but not armed. It waits for the owner.
`c3_wait.sh` armed 11:25:25 UTC (owner, 2026-12-06: "Yes, arm it", in answer to "Arm C3 to start
automatically once stage 2a, S1 and H5a are done?"). It waits on stage 2a's launcher, the S1
queue, and the H5a waiter and job. All of these were running or waiting at arming time.

Stage 2a result (read 2026-12-06 14:50 UTC; run 00:06-12:22 UTC, launcher exit 0). Arm G, full
MP-20 test set, one i.i.d. selector draw per formula (the first of two `iid-v1` candidates),
pymatgen StructureMatcher (stol 0.5, ltol 0.3, angle_tol 10), `cdvae-structural` validity,
denominator 9 046 per track (243 rows not attempted are misses). 17 606 attempts, 0 pymatgen
errors. Summary: `artifacts/mp20_results_2026-12-04/stage2a_result.json` (from the scorer's output,
sha256 `88a3877f01e5...`).

| track | match@1 | registered point, 80 % interval | read | mean RMS of matches | match@2 (descriptive) |
|---|---|---|---|---|---|
| primitive-count | 0.295 (2 667) | 0.35 (updated 0.33), 0.22-0.48 | inside | 0.098 | 0.381 |
| reduced-formula | 0.244 (2 211) | 0.25, 0.15-0.38 | inside | 0.086 | 0.318 |

Both predictions hold: each value is inside its registered interval. The primitive-count value is
below both registered points (0.35, and the 0.33 update), so the i.i.d. draw was less often right
than the updated ratio to stage 1's top-class first candidate (0.397) predicted: 0.295/0.397 = 0.74,
between the validation ratio (about 0.6) and 1. Against the published match@1 values (not rerun:
DiffCSP 0.515, FlowMM 0.614, CrystalFlow 0.620, MaskGXT 0.738) CrystalAtlas is 22 to 44 points
lower; the one-attempt gap is about twice the 20-attempt gap (9 to 15 points). The certified
matcher gives 0.270 and 0.227 (descriptive). The paired table against stage 1's first candidate,
registered as descriptive, is not computed yet.
