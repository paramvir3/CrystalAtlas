# CrystalAtlas

Crystal structure generation and prediction with exact symmetry.

CrystalAtlas generates crystals in three modes:

- **CSP**: given a formula, predict its structures.
- **Species DNG**: given a set of elements, generate new compositions and structures.
- **DNG**: generate new materials from scratch.

Every sample is built from a space group and Wyckoff positions that are checked exactly,
so the symmetry and stoichiometry of a generated crystal are correct by construction.
A learned model chooses the symmetry, and a flow-matching model places the atoms.

## Status

This is an early research release (`0.1.0a1`).

- The code is complete and tested: the exact symmetry engine for all 230 space groups,
  the learned selector and geometry model, training, and the CSP evaluation protocol.
- Trained weights are not released yet.
- On the full MP-20 benchmark CrystalAtlas is **behind the best published generators**.
  It is very good on small unit cells and weak on large ones (see below).

The research record, with every experiment registered before it was run, is in
[`artifacts/research_2026-10-30/R1_LOG.md`](artifacts/research_2026-10-30/R1_LOG.md).

## MP-20 results (CSP)

Measured on 2026-12-04, scored with the standard protocol:

- **Test set:** all 9 046 rows of the MP-20 test set. The 243 rows the model did not attempt
  are counted as misses.
- **Attempts:** 20 per formula.
- **Matcher:** pymatgen `StructureMatcher` (stol 0.5, ltol 0.3, angle_tol 10).
- **Model:** the default `group-first` model, trained on the MP-20 training split only.

| | CrystalAtlas | DiffCSP | CrystalFlow | uFlowCSP |
|---|---|---|---|---|
| match rate, 20 attempts | **68.8 %** | 77.9 % | 78.3 % | 83.6 % |
| RMS of the best match, 20 attempts | 0.112 | 0.049 | 0.058 | – |
| match rate, 1 attempt | **29.5 %** | 51.5 % | 62.0 % | – |

The other columns are their published values; we have not rerun them. With 20 attempts
CrystalAtlas is 9 to 15 percentage points lower in match rate, and its matched structures are
about twice as far from the target. With one attempt (one random draw per formula, measured
on 2026-12-06) the gap is larger: 29.5 % against 51.5 % for DiffCSP and 62.0 % for
CrystalFlow. The model's best-ranked candidate does better than a random draw: the first of
its 20 ranked candidates matches 39.7 % of the time.

**By size of the primitive cell**, where the gap really is:

| atoms in the primitive cell | 1–4 | 5–8 | 9–12 | 13–16 | 17–20 |
|---|---|---|---|---|---|
| test rows | 1 860 | 2 095 | 2 204 | 1 484 | 1 403 |
| match rate, 20 attempts | **96.6 %** | 81.0 % | 69.1 % | 44.5 % | 38.9 % |
| first candidate matches | 76.1 % | 37.2 % | 39.5 % | 17.1 % | 19.2 % |
| median RMS of matches | 0.000 | 0.044 | 0.063 | 0.147 | 0.177 |

Cells of up to 4 atoms are essentially solved, and 5–8 atoms are good. Crystals with 13 or more atoms are a third
of the test set but hold more than half of all misses. We have found two causes:

- **Symmetry choice.** For many large cells, the correct symmetry (space group and Wyckoff
  positions) is never among the 20 tried.
- **Atom placement.** Even when the symmetry is right, the atoms are placed less accurately.

The models were also still improving when training stopped. The analysis and the improvement
plan are in
[`artifacts/peer_review_2026-12-06/REVIEW.md`](artifacts/peer_review_2026-12-06/REVIEW.md).
The size table is computed by
[`artifacts/mp20_results_2026-12-04/by_size.py`](artifacts/mp20_results_2026-12-04/by_size.py)
from the scorer's per-row results; the one-attempt result is in
[`stage2a_result.json`](artifacts/mp20_results_2026-12-04/stage2a_result.json).

## How it works

1. A composition model proposes a formula (DNG only).
2. A cover model chooses the space group and the Wyckoff positions. Exact masks allow
   only choices that can complete the formula.
3. A periodic Transformer, trained by flow matching, moves the lattice and the free
   atomic coordinates from random noise to a crystal.
4. The result is decoded exactly to a full periodic structure. Failures are reported,
   never silently repaired or filtered.

The equations and proofs are in [`theory/`](theory/).

## Install

```bash
pip install -e '.[ml,crystallography]'
```

Python 3.11 or newer. The core needs only NumPy; `ml` adds PyTorch and
`crystallography` adds spglib.

## Quick start

```bash
crystalatlas status
crystalatlas formula Si2O4
crystalatlas reference-generate --mode csp --formula LiFePO4 --samples 10 --seed 9 --output out/lifepo4
```

`reference-generate` uses an untrained reference model. It checks the pipeline end to
end, but its structures are not predictions.

Training, datasets and evaluation are described in [`docs/`](docs/), starting with
[`TRAINING_AND_DIAGNOSTICS.md`](docs/TRAINING_AND_DIAGNOSTICS.md) and
[`DATASET_PIPELINE.md`](docs/DATASET_PIPELINE.md).

## Limits

Ordered, fully occupied periodic crystals only: no disorder, magnetism or defects. A
valid structure is not necessarily stable; stability needs separate energy calculations.

## Licence

Free for academic and other noncommercial use under the
[PolyForm Noncommercial License 1.0.0](LICENSE). That covers universities, public research
institutes, charities and government bodies, whatever their funding.

Commercial use needs a paid licence: write to paramvir.chem@gmail.com.

The bundled spglib tables keep their own BSD-3-Clause licence
(`src/crystalatlas/_data/spglib_v2_7_0/COPYING`).
