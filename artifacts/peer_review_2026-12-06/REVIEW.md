# Review of CrystalAtlas after the full MP-20 benchmark (2026-12-06)

Commit reviewed: `c44c1e2` on `review-2026-10-19-fixes`, plus the full-MP-20 runs (arms N and G,
`crystalatlas-mp20train3-20261129`) and stage 1 of the test evaluation. This review builds on the
reviews of 2026-10-29 and 2026-11-20 and does not repeat them. It asks one question: **why does
arm G match 68.8 % of MP-20 test crystals at 20 attempts (pymatgen; 62.7 % on our certified
matcher), when the best published leak-free models reach 78–84 %, and what would it take to pass
90 %?**

Every number below comes from `review_probes.py` (this folder; CPU, about a minute; output in
`review_probes.log`) or from the run's own epoch records on the cluster.

```bash
PYTHONPATH=src .venv/bin/python artifacts/peer_review_2026-12-06/review_probes.py \
    --scores <stage-1 scores folder> --mp20 data/benchmarks/mp20-cdvae-f857f598
```

---

## 1. Verdict

The design is sound, and nothing below says that choosing symmetry first was a mistake. The
crystallography is exact and the selector is very well calibrated. The gap to the literature
comes from four measurable causes, in this order of size:

1. **Neither learned factor was trained to convergence** (§3.1). The geometry validation loss
   was still falling at the last of its 120 epochs, and the cover NLL at the last of its 40. The
   published models train for about 1 000 epochs, with networks about 5 to 10 times larger.
2. **The selector does not know which cover is right.** It is calibrated, but its probability
   is spread too thinly (§3.2). In 23.8 % of test crystals the target's Wyckoff table is never
   tried in 20 attempts, and this is the largest single loss. The selector sees only the
   composition. A crude nearest-chemistry lookup in the training set already ranks the right
   space group in its top 5 for 80 % of test rows (§3.3), and that information is not used.
3. **The geometry is imprecise for large cells** (§3.4). In 13.4 % of crystals the right table
   is tried but never matches. Matched attempts in 13–20-atom cells have a median pymatgen RMS of
   0.22–0.26 and a 90th percentile of 0.46, against a cut-off of 0.5. Three causes: the
   dequantization blur, which the default fractional kernel makes grow with the cell; the
   high-variance sampled CFM target (the Rao–Blackwell target exists but was not used); and the
   lack of any precision-oriented step at sampling.
4. **Size is where all of it concentrates** (§3.5). Cells with 1–4 atoms match 97 %, and cells
   with 13–20 atoms 31–34 %. Both kinds of miss grow with the cell.

Smaller items: 243 test rows (2.7 %) are rejected by the compile and count as misses. 3.3 % of
targets get a spuriously low symmetry label at τ = 1e-4 Å and match 43 % against 72 %. Also a
harness bug: `evaluate_csp` refuses one candidate even when consensus is skipped (§4).

**On 90 %.** No published leak-free model reaches 90 % match@20 on MP-20. The best I know of is
uFlowCSP at 83.6 %; TFMat's 92 % gives the model the space group in text. 90 % is a legitimate
goal but a research result, not a tuning result. §6 shows the arithmetic: it needs the target
table tried in about 90 % of crystals and the geometry right in about 92 % of the crystals where
it is tried. Today these are 69 % and 77 %.

---

## 2. What is strong (and why it matters for what follows)

- **Calibration.** Binned by predicted mass, the selector's probability that the target class
  is among the tried classes matches the observed rate within 0.03 in every bin (P3; mean 0.680
  predicted, 0.691 observed). A calibrated model can be combined with other evidence by exact
  Bayesian or log-linear pooling. §5.2 and §5.3 rely on this.
- **Exactness.** Masks make every sample legal, the decoder is exact, and the harness is
  certified. Validity is 96.3 % per attempt and 99.7 % per case, so misses are modelling misses,
  not engineering ones.
- **Discipline.** Every result is registered, paired and reproducible. That is what made a
  one-minute miss decomposition of 8 803 cases possible.

---

## 3. Findings

### 3.1 (C) Both learned factors stopped while still improving

Arm G's epoch records (`runs/arm-G/epoch-*.json`):

| geometry epoch | 9 | 29 | 49 | 69 | 89 | 99 | 109 | 119 |
|---|---|---|---|---|---|---|---|---|
| validation CFM, EMA | 8.587 | 7.958 | 7.707 | 7.546 | 7.428 | 7.384 | 7.332 | **7.298** |
| training CFM | 9.026 | 8.291 | 8.062 | 7.900 | 7.720 | 7.694 | 7.754 | 7.523 |

- The loss falls by 0.04–0.05 nats every 10 epochs at the end, with no sign of a plateau.
- Training loss is above validation loss, so the model is not overfitting: it is capacity- and
  compute-limited.
- The cover phase is the same: validation NLL (EMA) 4.236 → 4.174 → 4.114 over epochs 29, 33
  and 39, still falling when the 40-epoch budget ended.
- Only the composition factor reached its minimum (epoch 25). It plays no part in CSP.

The geometry phase was 120 epochs, about 49 600 steps at batch 64. DiffCSP and CrystalFlow train
1 000 epochs on MP-20. Our networks are small:

- **Here:** geometry width 128, 4 layers, 1.07 M parameters; selector width 128, 3 layers,
  0.86 M; total about 2.6 M.
- **DiffCSP's CSPNet:** 6 layers of width 512.

**Implication.** Part of the gap is plain undertraining. No method change can be read cleanly
until training runs to a validation minimum. The 2026-11-30 profile found the GPU only 8–24 %
busy: Python per-record target construction, `svdvals`, and about 11 000 host syncs per epoch.
So the bottleneck to longer training is throughput, not GPU hours. batched-v4 (−33.6 %) is the
first step.

### 3.2 (C) The selector is calibrated but spread too thin

P1 decomposes the 8 803 test crystals with the certified matcher:

| outcome | share |
|---|---|
| matched | 0.627 |
| target table never tried in 20 attempts (selector miss) | **0.238** |
| target table tried, no attempt matched (geometry miss) | 0.134 |

Of the matched crystals, 814 (9.2 % of all) matched only through other tables: equivalent
descriptions or near-identical structures.

The median top class holds 0.28 of the selector's mass, and 20 attempts cover 8.6 classes on
average. Because the selector is calibrated (P3), the selector misses are honest uncertainty,
not overconfidence. A sharper selector needs more information, more capacity or more training,
not recalibration. That matches Phase A's P-A3: temperature fitting did not help.

The selector conditions on the composition alone. For a 13–20-atom cell, the Wyckoff tables that
complete the formula number in the thousands. Composition alone cannot separate them without
either a much stronger learned chemistry prior or explicit analogues.

### 3.3 (C) Analogue information is available and unused

P6 tests two baselines that use only `train.csv`:

| predictor of the test space group | top-1 | top-5 |
|---|---|---|
| most frequent groups for the same anonymous formula (e.g. ABC₂) | 0.306 | 0.609 |
| nearest training composition by periodic-table distance, same anonymous formula | **0.492** | **0.803** |

The second is a 20-line heuristic with no learning. 99.7 % of test anonymous formulas occur in
training. Template-based CSP (element substitution into known prototypes) is the classical
strong baseline for exactly this reason. The learned selector can encode some of this
implicitly, but a 0.86 M-parameter model trained for 40 epochs evidently does not encode all of
it: its median top class has 0.28 mass, while a lookup puts the right group first half the time.

### 3.4 (C) The geometry is imprecise where the cell is large

P5 gives the pymatgen RMS of *matched* attempts, in units of (V/N)^{1/3}:

| primitive atoms | 1–4 | 5–8 | 9–12 | 13–16 | 17–20 |
|---|---|---|---|---|---|
| median | 0.000 | 0.099 | 0.106 | 0.220 | 0.259 |
| 90th percentile | 0.168 | 0.446 | 0.433 | 0.460 | 0.463 |

Large-cell matches sit just inside the 0.5 cut-off, so a large share of large-cell misses are
near misses. Per attempt on the target table, 78 % match (P1). But the per-crystal rate rises
from 0.52 with one attempt on the table to 0.93 with eight. The successes are strongly
correlated: some crystals almost always fail, and those are the large ones.

Three mechanisms, each with direct evidence:

1. **Dequantization blur grows with the cell.** The full runs used the default
   `fractional-v1` kernel with σ = 0.03 in fractional units (`CFMDequantization`,
   `training_objectives.py:182`). A perfect model's samples then carry an RMS displacement of
   about σ·ℓ_axis per free coordinate: 0.45 Å along a 15 Å axis. Theory §1.10 and the 2026-11-20
   review (M4) derive the exact floor. The `cartesian-v2` kernel (σ in ångström, isotropic) is
   implemented and was not used.
2. **The regression target has high variance.** `cfm_target = sampled-v1` was used. On the E1
   toy the sampled target stops at 26 times the oracle floor, and the Rao–Blackwellized target
   reaches the floor (Phase C, M2 arm: z-TV 0.0055 against a floor of 0.0048; sampled 0.0947).
   The torus velocity of the sampled-trained field is 69–76 % wrong at t ≥ 0.7. That is exactly
   where the final positions are set. `rao-blackwell-v1` exists, is tested, and was not used at
   scale.
3. **The sampler has no precision-oriented step.** It is a 64-step deterministic RK4 with no
   velocity annealing, no corrector and no terminal denoiser. FlowMM's inference anti-annealing
   and DiffCSP's predictor–corrector exist for this reason.

### 3.5 (M) Everything concentrates in the large cells

P2, as shares of each bin:

| primitive atoms | n | match | selector miss | geometry miss |
|---|---|---|---|---|
| 1–4 | 1 848 | 0.972 | 0.025 | 0.003 |
| 5–8 | 2 059 | 0.744 | 0.198 | 0.058 |
| 9–12 | 2 101 | 0.614 | 0.261 | 0.125 |
| 13–16 | 1 435 | 0.342 | 0.414 | 0.244 |
| 17–20 | 1 360 | 0.305 | 0.370 | 0.325 |

The 2 795 crystals with 13 or more atoms (32 % of the test set) account for 58 % of all misses.
Any method change should be judged on this stratum first. A change that does not move it cannot
reach 90 %.

### 3.6 (m) Smaller losses

- **Rejected rows: 243 (2.7 %).** They are scored as misses, which is honest, but it caps the
  benchmark at 97.3 %. Each rejection reason should be audited for whether it is a domain limit
  (`max_raw_atoms = 80`) or a symmetry/certification failure that can be fixed.
- **Spurious low symmetry: 293 targets (3.3 %).** Our label is a lower group than MP-20's
  (mostly P1 for C2/m, P-1, C2/c, Immm and R-3m), and these match 43 % against 72 % (P4). This
  confirms the 2026-11-20 review's M1 at full scale. The same tolerance also writes noisy labels
  into training. The gain is capped at about 1 point, but recompiling at τ = 0.01 Å is cheap.

---

## 4. Code-level notes

- **H1. `evaluate_csp` refuses one candidate with consensus skipped**
  (`scripts/csp_evaluation_v7.py:785`). The guard should apply only when consensus is selected.
  It cost one 20-minute setup on 2026-12-06. Stage 2a is running with two candidates and reads
  match@1 from the first.
- **H2. Shard setup costs 20 minutes** (target collection for 2 934 records) before the first
  case. Cache the collected targets per store and partition, or build them vectorized.
- **H3. Training checkpoints only at phase ends, with no resume.** A reboot during a 1 000-epoch
  geometry phase would lose days. Write resumable checkpoints (model, EMA, optimizer, RNG states,
  epoch) every N epochs. Resuming must reproduce the uninterrupted run bit for bit, as the
  existing tests do for other paths.
- **H4. Fixed epoch budgets instead of validation-driven stopping.** Add an early-stopping
  criterion with patience on the EMA validation loss for every phase, and record the selected
  epoch.
- **H5. Throughput.** The geometry step is about 6 % network and about 40 % per-record Python
  target construction (profile of 2026-11-30). Longer training depends on vectorizing that
  pipeline: Loewner metric, endpoint and residual draws, torus canonicalization and small solves,
  as batched tensor operations.
  *Correction (2026-12-06, step 2):* this profile predates the opt-in options `host-lapack-v1`
  (1.23x), `batched-v3` and `batched-v4` (1.51x), which batch exactly these parts. The full runs
  used neither. What remains is one same-host measurement of the combination and a fresh profile
  (R1_LOG, "Step 2", H5a/H5b).

---

## 5. Research directions, with the mathematics

Each item states what it changes, why it should work, and a falsifiable prediction in the
programme's style. Items are ordered by expected gain per unit of cost. Read each on the ≥ 13-atom
stratum as well as overall.

### 5.1 Train to convergence, then scale (selector and geometry)

**What.** Run every phase to a validation minimum: patience-based stopping (H4) and resumable
checkpoints (H3). Then run a three-point width study (128, 256, 512) at a matched compute
budget, and fit L(N, D) = E + A/N^α + B/D^β on validation loss to choose the size.

**Why.** §3.1. The geometry loss was falling 0.04 nats per 10 epochs at the end. Scaling laws for
likelihood-trained generative models are smooth, so a three-point fit is enough to choose a size
rationally instead of guessing.

**Prediction (to register).** Geometry run to its minimum (≥ 400 epochs) at width 128 lowers
validation CFM by at least 0.3 nats and raises match@20 on validation by at least 4 points, most
of it in the ≥ 13-atom stratum.

### 5.2 Retrieval-augmented cover prior by log-linear pooling

**What.** For composition c, let A(c) be the k nearest training records with the same anonymous
formula under a chemical distance d (learned element embeddings, or periodic-table coordinates
as in P6). Define the analogue distribution over cover classes

$$
q(\,[\alpha]\mid c)=\frac{\sum_{j\in A(c)}w_j\,\mathbf 1\{[\alpha_j\!\circ\sigma_j]=[\alpha]\}+\varepsilon\,u([\alpha]\mid c)}{\sum_j w_j+\varepsilon},
\qquad w_j=e^{-d(c,c_j)/h},
$$

where σ_j is the element substitution and u is the uniform legal distribution, which keeps the
support full. Then pool with the learned selector:

$$
\pi_\lambda([\alpha]\mid c)\;\propto\;\pi_\phi([\alpha]\mid c)^{1-\lambda}\,q([\alpha]\mid c)^{\lambda}.
$$

Fit λ, h and k by **validation log loss** (a strictly proper scoring rule), so the result stays
calibrated, which the allocation needs. The geometric pool is the KL-optimal compromise:
π_λ minimises (1−λ)KL(·‖π_φ) + λKL(·‖q). The legality mask is preserved, because q is supported
on legal classes after substitution.

**Why.** §3.3. Analogues carry information the composition-only network has not absorbed. The
cost is one nearest-neighbour index over 26 449 records.

**Prediction.** Target-class coverage at 20 attempts rises from 0.69 to at least 0.78 on
validation, and match@20 rises by at least 5 points.

**Extension.** Use the analogue's *geometry* as well. Start the flow from a noised analogue,
substituted and rescaled to the target's volume by a learned or Vegard-type estimate. That is a
bridge from an informed prior instead of from noise. Theory 2.9 still applies with a
data-dependent base, provided the base law is fixed before sampling.

### 5.3 Precision: kernel, target and sampler

**(a) Isotropic, smaller blur.** Use `cartesian-v2` with σ in ångström, chosen as the smallest
value the 64-step integrator resolves (review m2). The theory's floor for a perfect model is
E RMS² = σ²·d_α/N. At σ = 0.05 Å and d_α/N ≈ 3 this is 0.087 Å, against about 0.45 Å today for
a 15 Å axis.

**(b) Rao–Blackwellized targets.** `rao-blackwell-v1`: the same population minimiser, with
variance reduced by the law of total variance,
Var(U) = Var(E[U|X]) + E Var(U|X). On E1 this closes a 26-fold gap to the floor.

**(c) Score-corrected sampling for the Gaussian blocks.** For the lattice block, with
q_t = t·q₁ + (1−t)·ε and ε ~ N(0, I), the exact identity

$$
\nabla_q\log p_t(q)=\frac{t\,v_t(q)-q}{1-t}
$$

holds (by Tweedie). The trained velocity therefore gives the score for free, and Langevin
corrector steps can be applied at late t without retraining. For the torus block, use the
wrapped-normal analogue, or a small score head, since the identity needs a Gaussian base.

**(d) Velocity anti-annealing.** Integrate dq/dt = (1 + s·t)·v_t(q). FlowMM found this raises
match rate by concentrating mass at the modes. It biases the law, so report it as a separate
sampler and choose s on validation.

**(e) Terminal posterior-mean map.** D_ψ(q₁) ≈ E[q_data | q₁] under the declared kernel, trained
by plain regression. This removes the residual blur in one step (review M4).

**Prediction.** (a)+(b) together, retrained to convergence, halve the median RMS of matched
attempts in the ≥ 13-atom stratum (0.22–0.26 → ≤ 0.13) and raise the geometry hit rate given
the target table from 0.77 to ≥ 0.85. (c)–(e) need no retraining and can be screened on the
current checkpoint first.

### 5.4 Hedging through subgroups (crystallographic)

**What.** When the selector's mass is split over classes of supergroups G₁, …, G_k that share a
common subgroup H with compatible Wyckoff splittings, sample once in an H-cover that contains
all of them, then symmetrize: detect the highest group at a tolerance and project onto its
Wyckoff manifold.

**Why.** If G_i ≥ H, every G_i-structure is also an H-structure, and its H-Wyckoff table is
fixed by the group–subgroup splitting (Bärnighausen tables, available in the exact engine). One
H-attempt therefore places mass on every G_i hypothesis at once. Attempts become
mass-additive across classes, which matters exactly when the median top class holds 0.28.

**Risk.** The H-geometry has more freedom and is harder to learn. Test it on the ≥ 13-atom
stratum with an oracle-subgroup experiment before building it.

### 5.5 Density-ratio re-ranking (when internal oversampling is allowed)

**What.** Sample M > 20 candidates per crystal and keep 20 ranked by a classifier-corrected
likelihood. With a discriminator D(x, c) that separates training crystals from model samples,
the optimal classifier satisfies p_data/p_model = D/(1−D). Re-weighting by this ratio is
importance correction toward the data law; it is the same principle as discriminator-guided
sampling.

**Caveat.** This changes the protocol: more than 20 internal samples. It must be reported as a
separate track next to the standard 20-sample number, never in place of it.

### 5.6 Data and labels

- **Recompile at τ = 0.01 Å** (§3.6): cleaner labels for 3.3 % of crystals.
- **Final model on train + validation:** after every choice is fixed on validation, retrain on
  both with the selected epoch counts. That is 33 % more data, with no test information used.
- **Audit the 243 rejected test rows** and widen the domain where the reason is a limit, not an
  error.

---

## 6. Arithmetic of the target

With T = P(target table tried), g = P(some attempt matches | tried) and o = matches only through
other tables, the certified match@20 is M ≈ T·g + o. Today 0.691 × 0.774 + 0.092 = 0.627.
Pymatgen adds about 6 points, because it is more lenient than the certified matcher.

| scenario | T | g | o | certified | pymatgen (≈ +6) |
|---|---|---|---|---|---|
| today | 0.69 | 0.77 | 0.09 | 0.63 | 0.69 |
| converged training (5.1) | 0.75 | 0.83 | 0.08 | 0.70 | 0.76 |
| + retrieval prior (5.2) | 0.83 | 0.84 | 0.06 | 0.76 | 0.82 |
| + precision (5.3) | 0.85 | 0.91 | 0.05 | 0.82 | 0.88 |
| 90 % target | 0.90 | 0.93 | 0.04 | 0.88 | ≈ 0.93 (ceiling 0.973) |

The intermediate rows are estimates, not measurements. They show which product has to move: 90 %
needs both factors near 0.9, and the ≥ 13-atom stratum carries most of the distance.

---

## 7. Plan

Each step is registered in `R1_LOG.md` before it runs. GPU work runs on pc38 only.

1. **No retraining (days).** Fix H1. Screen 5.3(c) score correction and 5.3(d) anti-annealing
   on the current checkpoint, using validation only. Build the analogue index and measure 5.2's
   class coverage on validation; that is CPU work.
2. **Throughput (about a week).** H3 resumable checkpoints, H4 patience stopping, H5 vectorized
   geometry targets. Gate: bit-identical or rounding-equal tests, and at least 2× geometry
   throughput.
3. **Converged baseline (GPU, days).** Arm G to its validation minimum with `cartesian-v2` and
   `rao-blackwell-v1`. Compare by paired McNemar against stage 1 on validation, then test once.
4. **Selector.** The pooled retrieval prior (5.2), fitted on validation, then a width study for
   the selector.
5. **Scale.** A three-point width study and the L(N, D) fit, then the chosen model on train +
   validation, then a single test evaluation.
6. **Research bets.** Subgroup hedging (5.4), the analogue-initialized bridge (5.2 extension),
   and density-ratio re-ranking as a separate protocol (5.5).

---

## 8. Evidence index

| id | what | source |
|---|---|---|
| P1–P5 | miss decomposition, strata, calibration, labels, RMS | `review_probes.log` (stage-1 arm-G files) |
| P6 | analogue baselines | `review_probes.log` (`train.csv`, `test.csv`) |
| §3.1 curves | epoch records | `crystalatlas-mp20train3-20261129/runs/arm-G/epoch-*.json` |
| E1 Rao–Blackwell | Phase C, M2 arm | `R1_LOG.md` (2026-11-28) |
| throughput profile | 2026-11-30 | `crystalatlas-gpuprof-20261130` |
