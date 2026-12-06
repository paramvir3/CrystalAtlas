"""Published-benchmark scores of an exported CSP run, computed with pymatgen.

Isolated adapter (theory S5 firewall): run only with the separate pymatgen
interpreter and ``PYTHONPATH=src``, so that this tree's ``crystalatlas`` is the
one imported::

  PYTHONPATH=src .venv-pymatgen-adapter/bin/python \\
      scripts/score_benchmark_pymatgen_v7.py csp --structures RUN.structures.jsonl \\
      --result RUN.json --output RUN.pymatgen-csp.json

The core never imports pymatgen.  The input is the export of
``evaluate_csp_research_v7.py --save-structures`` (format
``crystalatlas.csp-structures.v1`` of ``crystalatlas.csp_structure_export``); that
file is the only interface between the environment that generates and this one.

CSP: the published definition
-----------------------------
CDVAE (``scripts/compute_metrics.py``, ``RecEval``), DiffCSP (the same file,
``RecEval`` for one sample and ``RecEvalBatch`` for k samples) and FlowMM (which
reuses DiffCSP's evaluation) define, for test structures ``T_1 .. T_n`` (MP-20:
the 9046 rows of ``test.csv``) and samples ``P_i^1 .. P_i^k`` generated for the
composition (and atom count) of ``T_i``:

* ``M = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)``, every other
  argument at its default (``primitive_cell=True``, ``scale=True``,
  ``attempt_supercell=False``, ``allow_subset=False``, ``SpeciesComparator``).
* ``r(P, T) = M.get_rms_dist(P, T)[0]``, the sample first; *none* when the call
  returns ``None`` or raises.  ``get_rms_dist`` Niggli-reduces both structures
  and takes their primitive cells, rescales both to a common volume, and
  enumerates every basis of P's lattice whose lengths agree with T's within the
  factor ``1 + ltol`` and whose angles agree within ``angle_tol`` (orientation-
  reversing bases included, so a mirror image matches) together with every
  translation taking one site of T of its least-populated species onto a site
  of P of that species.  A candidate that passes a per-axis fractional box test is scored by
  a minimum-cost assignment of squared closest-image distances on the average
  lattice, minus their mean displacement; its value is the RMS displacement
  divided by ``(V/N)^(1/3)`` of that lattice.  ``r`` is the smallest value
  found, and the pair *matches* when it is below ``stol``.  The largest single
  displacement is not bounded by ``stol``; ``M.fit`` would bound it.
* ``valid(P)`` (CDVAE's ``Crystal.valid``): the structure is constructed from
  (lengths, angles, fractional coordinates) with a volume of at least
  0.1 A^3; ``structure_validity`` holds (every off-diagonal entry of pymatgen's
  ``distance_matrix``, the closest-image distance between two distinct sites, is
  at least 0.5 A; periodic images of one site are never compared); the reduced
  composition passes SMACT's charge-neutrality and Pauling-electronegativity
  screen; and matminer's CrystalNN fingerprint featurizes every site.
* ``match@1 = |{i : valid(P_i^1) and r(P_i^1, T_i) is not none}| / n`` and
  ``RMS@1`` the mean of those ``r``;
  ``match@k = |{i : some j <= k has valid(P_i^j) and r(P_i^j, T_i) is not none}| / n``
  and ``RMS@k`` the mean over those ``i`` of ``min_j r(P_i^j, T_i)`` over the
  valid matched ``j``.  An invalid sample, a sample on which the matcher raises,
  and a test case without any valid sample are misses; every test case stays in
  ``n``.

What ``csp`` computes
---------------------
* ``P_i^j`` is attempt ``j - 1`` of case ``i``, its decoded primitive cell as
  exported.  An attempt without a structure (failed decode, refused request)
  is a sample that cannot be constructed: invalid, a miss.  ``at_1`` reads
  attempt 0; ``at_k`` reads attempts ``0 .. k-1`` (``--k``; default all ``K``).
* ``T_i`` is the export's target (the certified payload cell of the dataset's
  symmetrized record) or, with ``--reference-csv``, the benchmark row's CIF read
  by ``Structure.from_str(cif, fmt="cif")`` as DiffCSP's ``--gt_file`` does.  The
  population is then the rows of that CSV, and a row whose material id no
  exported case lists among its ``sources`` is a miss.
* Validity rule ``cdvae-structural``: decoded, volume at least 0.1 A^3, and
  ``structure_validity``.  SMACT and matminer are not installed, so the
  composition and fingerprint terms are not applied: the match rates are upper
  bounds of the published ones, equal to them when every test composition passes
  SMACT and every valid sample featurizes (RMS has no such bound).  In CSP every
  sample has its target's composition, so the SMACT term would remove the same
  test cases for every method.  Rule ``harness``: the harness's *valid*
  (decoded and encodable by the certified matcher).
* Structures are built from the exported lattice matrices.  ``M`` reads lattice
  lengths, angles and fractional coordinates only, so it is invariant under a
  rotation or a reflection of either input frame and equals the published
  construction from lengths and angles up to rounding; the proper-only rule
  needs the true handedness.

Matchers, side by side under the same validity rule
---------------------------------------------------
``pymatgen``: ``r`` above (the published rule).  ``pymatgen-proper``:
:class:`ProperStructureMatcher`, ``M`` restricted to orientation-preserving
lattice correspondences, so a chiral crystal and its mirror image do not match;
it examines a subset of ``M``'s candidates, so its matches are matches of ``M``
and its RMS is never smaller.  ``pymatgen - pymatgen-proper`` is the mirror-image
effect.  ``pymatgen-fit`` and ``pymatgen-fit-proper`` (``--fit``): ``M.fit``,
every displacement below ``stol``.  ``certified``: the harness's own decision and
RMS (``crystalatlas.physical_matching``: proper rotations only, every
displacement at most ``0.5 (V/N)^(1/3)``), read from the export or, with
``--recompute-certified``, recomputed here and compared.  ``certified-o3``
(``--certified-mirror``): the attempt or its inversion image ``(L, -f)``
matches, with the smaller RMS: the certified relation closed under improper
maps, comparable with ``pymatgen``.

DNG (``dng``)
-------------
CDVAE's ``GenEval`` (DiffCSP's copy) reports, over all ``N`` generated
structures, the structural validity rate (``structure_validity`` as above), the
composition validity rate (SMACT) and their conjunction; and, on a uniformly
random subset of 1000 *valid* samples (``np.random.choice`` without replacement;
an error with fewer), the Wasserstein-1 distances to *every* test structure of
the density (``Structure.density``, g/cm^3) and of the number of distinct
elements, ``W1(u, v) = integral |F_u(x) - F_v(x)| dx`` of the empirical CDFs
(``scipy.stats.wasserstein_distance``).  ``dng`` computes the structural rate,
the two distances on a seeded subset of structurally valid samples
(``--subset-seed``; ``--subset all`` uses every valid sample, a declared
deviation), and two quantities CDVAE does not define, with ``M.fit`` (candidate
first) on structurally valid samples in input order: *unique* = the greedy
first-occurrence representatives (a sample is a new representative when it fits
no earlier representative of its reduced formula; ``fit`` is false across
reduced formulas); *novel* = fits no training structure.  Composition validity
and coverage need SMACT and matminer (see the phase D note).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import math
import multiprocessing
import platform
import sys
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure

from crystalatlas.benchmark_data import read_benchmark_cif_csv
from crystalatlas.csp_structure_export import (
    STRUCTURE_EXPORT_SCHEMA,
    ExportedCase,
    ExportedStructure,
    read_structure_export,
)
from crystalatlas.errors import CrystalAtlasError, DomainError
from crystalatlas.physical_matching import (
    encode_physical_structure,
    physical_structure_match,
    physical_structure_rms,
)

CSP_SCHEMA: Final = "crystalatlas.benchmark-csp-scores-pymatgen.v1"
DNG_SCHEMA: Final = "crystalatlas.benchmark-dng-scores-pymatgen.v1"
STOL: Final = 0.5
ANGLE_TOL: Final = 10.0
LTOL: Final = 0.3
DISTANCE_CUTOFF_ANGSTROM: Final = 0.5
"""CDVAE ``structure_validity`` cutoff."""
MIN_VOLUME_ANGSTROM3: Final = 0.1
"""CDVAE's ``unrealistically_small_lattice`` bound (and ``structure_validity``'s)."""
DNG_SUBSET: Final = 1000
"""CDVAE ``GenEval(n_samples=1000)``."""

RULES: Final = ("cdvae-structural", "harness")
MATCHERS: Final = (
    "pymatgen",
    "pymatgen-proper",
    "pymatgen-fit",
    "pymatgen-fit-proper",
    "certified",
    "certified-o3",
)
COMPARISONS: Final = (
    ("pymatgen", "certified"),
    ("pymatgen-proper", "certified"),
    ("pymatgen-fit-proper", "certified"),
    ("pymatgen", "certified-o3"),
    ("pymatgen", "pymatgen-proper"),
)

_GET_LATTICES_PARAMETERS: Final = ("self", "target_lattice", "s", "supercell_size")


def _require_supported_pymatgen() -> None:
    parameters = tuple(inspect.signature(StructureMatcher._get_lattices).parameters)
    if parameters != _GET_LATTICES_PARAMETERS:
        raise DomainError(
            "this pymatgen's StructureMatcher._get_lattices has another signature; "
            "the proper-only rule must be re-derived for it"
        )


class ProperStructureMatcher(StructureMatcher):  # type: ignore[misc]
    """``StructureMatcher`` restricted to orientation-preserving lattice correspondences.

    ``_get_lattices(target_lattice, s)`` yields bases ``B`` of ``s``'s lattice
    (Cartesian rows in ``s``'s frame) whose lengths and angles match
    ``target_lattice``; the match then compares ``s``'s sites in fractional
    coordinates of ``B`` with the target's in fractional coordinates of its own
    matrix ``L``, which carries ``s``'s frame onto the target's by the linear map
    ``B^-1 L``.  Keeping only ``sign det B = sign det L`` keeps exactly the
    proper correspondences.  Every other step is the parent's.
    """

    def _get_lattices(  # type: ignore[no-untyped-def]
        self, target_lattice, s, supercell_size=1
    ):
        orientation = bool(np.linalg.det(target_lattice.matrix) > 0.0)
        for lattice, scale in super()._get_lattices(target_lattice, s, supercell_size):
            if bool(np.linalg.det(lattice.matrix) > 0.0) == orientation:
                yield lattice, scale


def benchmark_matcher() -> StructureMatcher:
    """The published CSP matcher: only the three tolerances are given."""

    return StructureMatcher(stol=STOL, angle_tol=ANGLE_TOL, ltol=LTOL)


def proper_matcher() -> ProperStructureMatcher:
    _require_supported_pymatgen()
    return ProperStructureMatcher(stol=STOL, angle_tol=ANGLE_TOL, ltol=LTOL)


def to_pymatgen(structure: ExportedStructure) -> Structure:
    """The exported cell as a pymatgen structure, frame and handedness kept."""

    return Structure(
        Lattice(np.array(structure.lattice)),
        [int(number) for number in structure.atomic_numbers],
        np.array(structure.fractional_positions),
        coords_are_cartesian=False,
    )


def inversion_image(structure: ExportedStructure) -> ExportedStructure:
    """``x -> -x``: the same lattice with negated fractional coordinates (an enantiomer)."""

    return ExportedStructure(
        structure.lattice, -np.array(structure.fractional_positions), structure.atomic_numbers
    )


def cdvae_structurally_valid(structure: Structure) -> bool:
    """CDVAE's constructor volume rule and ``structure_validity(crystal, cutoff=0.5)``.

    The diagonal of the closest-image distance matrix is padded by ``cutoff + 10``
    exactly as in CDVAE, so a one-site structure is valid whatever its lattice.
    """

    if structure.volume < MIN_VOLUME_ANGSTROM3:
        return False
    distances = np.array(structure.distance_matrix, dtype=np.float64)
    padded = distances + np.diag(np.full(len(distances), DISTANCE_CUTOFF_ANGSTROM + 10.0))
    return not bool(padded.min() < DISTANCE_CUTOFF_ANGSTROM)


_FAILED: Final = object()
"""Result of a call that raised."""


def _guarded(
    errors: list[str], label: str, function: Callable[..., object], *args: object
) -> object:
    """CDVAE counts any exception of the matcher as a miss; the message is kept."""

    try:
        return function(*args)
    except Exception as exc:  # noqa: BLE001 - the published rule catches every exception
        errors.append(f"{label}: {type(exc).__name__}: {exc}")
        return _FAILED


def _rms(value: object) -> float | None:
    """First element of ``get_rms_dist``; none for no match or a raised call."""

    if value is None or value is _FAILED:
        return None
    return float(value[0])  # type: ignore[index]


def _flag(value: object) -> bool | None:
    return None if value is _FAILED else bool(value)


def _certified(candidate: ExportedStructure, target_payload: bytes) -> float | None:
    """Certified decision and RMS of one cell against a payload; unencodable is a miss."""

    try:
        payload = encode_physical_structure(
            candidate.lattice, candidate.fractional_positions, candidate.atomic_numbers
        )
    except CrystalAtlasError:
        return None
    if not physical_structure_match(payload, target_payload):
        return None
    value = physical_structure_rms(payload, target_payload)
    if value is None:
        raise DomainError("a certified match has no RMS witness")
    return float(value)


@dataclass(frozen=True, slots=True)
class CspOptions:
    fit: bool
    recompute_certified: bool
    certified_mirror: bool


@dataclass(frozen=True, slots=True)
class CspTask:
    """One population member: a case's attempts against one target (or no case)."""

    label: str
    case: ExportedCase | None
    target: ExportedStructure | None
    target_payload: bytes | None
    use_recorded_certified: bool


def score_task(task: CspTask, options: CspOptions) -> dict[str, object]:
    """Every matcher's per-attempt outcome for one population member."""

    row: dict[str, object] = {"label": task.label, "errors": []}
    case = task.case
    if case is None or task.target is None:
        row.update(present=False, record_id=None, track=None, attempts=0)
        return row
    errors: list[str] = row["errors"]  # type: ignore[assignment]
    standard, proper = benchmark_matcher(), proper_matcher()
    target = to_pymatgen(task.target)
    row.update(
        present=True,
        record_id=case.record_id,
        track=case.track,
        space_group=case.space_group,
        attempts=case.attempts,
    )
    mirrored = _guarded(
        errors,
        "target chirality",
        proper.get_rms_dist,
        to_pymatgen(inversion_image(task.target)),
        target,
    )
    # Chiral at the benchmark tolerance: no proper map takes its mirror image onto it.
    row["target_chiral_pymatgen"] = None if mirrored is _FAILED else mirrored is None
    columns: dict[str, list[object]] = {
        name: []
        for name in (
            "decoded", "harness_valid", "cdvae_valid", "pymatgen", "pymatgen_proper",
            "pymatgen_fit", "pymatgen_fit_proper", "certified", "certified_recomputed",
            "certified_mirror",
        )
    }
    target_payload = task.target_payload
    for entry in case.structures:
        columns["decoded"].append(entry.decoded)
        columns["harness_valid"].append(entry.valid)
        recorded = entry.certified_rms if task.use_recorded_certified else None
        if entry.structure is None:
            columns["cdvae_valid"].append(False)
            for name in ("pymatgen", "pymatgen_proper", "pymatgen_fit", "pymatgen_fit_proper",
                         "certified_recomputed", "certified_mirror"):
                columns[name].append(None)
            columns["certified"].append(recorded)
            continue
        attempt = to_pymatgen(entry.structure)
        label = f"attempt {entry.attempt}"
        columns["cdvae_valid"].append(
            _flag(_guarded(errors, label, cdvae_structurally_valid, attempt)) is True
        )
        columns["pymatgen"].append(
            _rms(_guarded(errors, label, standard.get_rms_dist, attempt, target))
        )
        columns["pymatgen_proper"].append(
            _rms(_guarded(errors, label, proper.get_rms_dist, attempt, target))
        )
        if options.fit:
            # A raised fit is a miss (None is not a match).
            columns["pymatgen_fit"].append(
                _flag(_guarded(errors, label, standard.fit, attempt, target))
            )
            columns["pymatgen_fit_proper"].append(
                _flag(_guarded(errors, label, proper.fit, attempt, target))
            )
        else:
            columns["pymatgen_fit"].append(None)
            columns["pymatgen_fit_proper"].append(None)
        recomputed = (
            _certified(entry.structure, target_payload)
            if target_payload is not None
            and (options.recompute_certified or not task.use_recorded_certified)
            else None
        )
        columns["certified_recomputed"].append(recomputed)
        columns["certified"].append(recorded if task.use_recorded_certified else recomputed)
        columns["certified_mirror"].append(
            _certified(inversion_image(entry.structure), target_payload)
            if options.certified_mirror and target_payload is not None
            else None
        )
    row["columns"] = columns
    if target_payload is None:
        errors.append("target: no certified payload")
    elif options.certified_mirror:
        row["target_chiral_certified"] = (
            _certified(inversion_image(task.target), target_payload) is None
        )
    return row


def _outcomes(row: Mapping[str, object], matcher: str) -> list[tuple[bool, float | None]]:
    """``(matched, rms)`` of every attempt of one row under one matcher."""

    columns: Mapping[str, Sequence[object]] = row["columns"]  # type: ignore[assignment]

    def rms(name: str) -> list[float | None]:
        return [None if value is None else float(value) for value in columns[name]]  # type: ignore[arg-type]

    if matcher in ("pymatgen", "pymatgen-proper", "certified"):
        values = rms({"pymatgen": "pymatgen", "pymatgen-proper": "pymatgen_proper",
                      "certified": "certified"}[matcher])
        return [(value is not None, value) for value in values]
    if matcher in ("pymatgen-fit", "pymatgen-fit-proper"):
        proper = matcher.endswith("proper")
        decisions = columns["pymatgen_fit_proper" if proper else "pymatgen_fit"]
        values = rms("pymatgen_proper" if proper else "pymatgen")
        return [
            (bool(decision), value if decision else None)
            for decision, value in zip(decisions, values, strict=True)
        ]
    if matcher == "certified-o3":
        direct, mirror = rms("certified"), rms("certified_mirror")
        pairs = []
        for left, right in zip(direct, mirror, strict=True):
            found = [value for value in (left, right) if value is not None]
            pairs.append((bool(found), min(found) if found else None))
        return pairs
    raise DomainError(f"unknown matcher {matcher!r}")


def _valid(row: Mapping[str, object], rule: str) -> list[bool]:
    columns: Mapping[str, Sequence[object]] = row["columns"]  # type: ignore[assignment]
    name = {"cdvae-structural": "cdvae_valid", "harness": "harness_valid"}[rule]
    return [bool(value) for value in columns[name]]


def case_outcome(
    outcomes: Sequence[tuple[bool, float | None]], valid: Sequence[bool], k: int
) -> tuple[bool, float | None]:
    """The case matches at ``k`` when a valid attempt among the first ``k`` matches.

    Its RMS is the smallest RMS of those attempts (``RecEvalBatch``).
    """

    matched = [
        value
        for (decision, value), usable in zip(outcomes[:k], valid[:k], strict=True)
        if usable and decision
    ]
    if not matched:
        return False, None
    values = [value for value in matched if value is not None]
    return True, (min(values) if values else None)


def _available(matcher: str, options: CspOptions) -> bool:
    if matcher.startswith("pymatgen-fit"):
        return options.fit
    if matcher == "certified-o3":
        return options.certified_mirror
    return True


def summarize_track(
    rows: Sequence[Mapping[str, object]], ks: Sequence[int], options: CspOptions
) -> dict[str, object]:
    """Rates over the population: every member, present or not, is in the denominator."""

    population = len(rows)
    if population == 0:
        raise DomainError("no population member to summarize")
    present = [row for row in rows if row["present"]]
    matchers = [name for name in MATCHERS if _available(name, options)]
    levels = {f"at_{k}": k for k in ks}
    case_level: dict[tuple[str, str, str], list[tuple[bool, float | None]]] = {}
    metrics: dict[str, object] = {}
    for rule in RULES:
        per_rule: dict[str, object] = {}
        for matcher in matchers:
            per_matcher: dict[str, object] = {}
            for name, k in levels.items():
                results = [
                    case_outcome(_outcomes(row, matcher), _valid(row, rule), k)
                    if row["present"]
                    else (False, None)
                    for row in rows
                ]
                case_level[(rule, matcher, name)] = results
                values = [value for matched, value in results if matched and value is not None]
                matches = sum(matched for matched, _ in results)
                per_matcher[name] = {
                    "matches": matches,
                    "rate": matches / population,
                    "mean_rms": math.fsum(values) / len(values) if values else None,
                    "matches_without_rms": matches - len(values),
                }
            per_rule[matcher] = per_matcher
        metrics[rule] = per_rule

    agreement: dict[str, object] = {}
    for rule in RULES:
        per_rule = {}
        for left, right in COMPARISONS:
            if left not in matchers or right not in matchers:
                continue
            entry: dict[str, object] = {}
            for name in levels:
                pairs = zip(
                    case_level[(rule, left, name)], case_level[(rule, right, name)], strict=True
                )
                entry[name] = _contingency((a[0], b[0]) for a, b in pairs)
            attempts = []
            for row in present:
                usable = _valid(row, rule)
                for (a, _), (b, _), ok in zip(
                    _outcomes(row, left), _outcomes(row, right), usable, strict=True
                ):
                    attempts.append((ok and a, ok and b))
            entry["attempts"] = _contingency(attempts)
            per_rule[f"{left} vs {right}"] = entry
        agreement[rule] = per_rule

    mirror: dict[str, object] = {}
    for name in levels:
        standard = case_level[("cdvae-structural", "pymatgen", name)]
        restricted = case_level[("cdvae-structural", "pymatgen-proper", name)]
        only = [
            row
            for row, a, b in zip(rows, standard, restricted, strict=True)
            if a[0] and not b[0]
        ]
        mirror[name] = {
            "mirror_only_cases": len(only),
            "rate_difference": len(only) / population,
            "mirror_only_with_chiral_target": sum(
                row.get("target_chiral_pymatgen") is True for row in only
            ),
            "labels": [str(row["label"]) for row in only],
        }

    recorded_vs_recomputed = None
    largest_rms_difference = None
    if options.recompute_certified and present and all(
        row.get("certified_from_record") for row in present
    ):
        pairs = [
            (recorded, again)
            for row in present
            for recorded, again in zip(
                row["columns"]["certified"],  # type: ignore[index]
                row["columns"]["certified_recomputed"],  # type: ignore[index]
                strict=True,
            )
        ]
        recorded_vs_recomputed = sum((a is None) != (b is None) for a, b in pairs)
        differences = [
            abs(float(a) - float(b)) for a, b in pairs if a is not None and b is not None
        ]
        largest_rms_difference = max(differences) if differences else 0.0
    errors = sorted({str(message) for row in rows for message in row["errors"]})  # type: ignore[attr-defined]
    attempts_total = sum(int(row["attempts"]) for row in present)  # type: ignore[call-overload]
    return {
        "population": population,
        "cases_present": len(present),
        "missing_population_members": population - len(present),
        "k": list(ks),
        "metrics": metrics,
        "agreement": agreement,
        "mirror_effect": mirror,
        "attempt_counts": {
            "attempts": attempts_total,
            "decoded": sum(
                bool(value) for row in present for value in row["columns"]["decoded"]  # type: ignore[index]
            ),
            "harness_valid": sum(
                bool(value) for row in present for value in row["columns"]["harness_valid"]  # type: ignore[index]
            ),
            "cdvae_structural_valid": sum(
                bool(value) for row in present for value in row["columns"]["cdvae_valid"]  # type: ignore[index]
            ),
        },
        "pymatgen_errors": {
            "count": sum(len(row["errors"]) for row in rows),  # type: ignore[arg-type]
            "messages": errors[:50],
        },
        "certified_recorded_vs_recomputed_disagreements": recorded_vs_recomputed,
        "certified_recorded_vs_recomputed_largest_rms_difference": largest_rms_difference,
        "target_chiral_pymatgen": sum(
            row.get("target_chiral_pymatgen") is True for row in present
        ),
    }


def _contingency(pairs: Iterable[tuple[bool, bool]]) -> dict[str, object]:
    both = neither = only_left = only_right = 0
    for left, right in pairs:
        if left and right:
            both += 1
        elif left:
            only_left += 1
        elif right:
            only_right += 1
        else:
            neither += 1
    total = both + neither + only_left + only_right
    return {
        "n": total,
        "both": both,
        "neither": neither,
        "only_left": only_left,
        "only_right": only_right,
        "agreement": (both + neither) / total if total else None,
    }


def _map(
    function: Callable[..., dict[str, object]],
    items: Sequence[object],
    workers: int,
    *extra: object,
) -> Iterator[dict[str, object]]:
    """Ordered map, in this process or in a spawn pool of ``workers`` processes."""

    if workers == 1:
        for item in items:
            yield function(item, *extra)
        return
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers) as pool:
        yield from pool.starmap(function, [(item, *extra) for item in items], chunksize=1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _software() -> dict[str, str]:
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    for name in ("pymatgen", "pymatgen-core", "spglib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "absent"
    return versions


def _reference_rows(path: Path, sha256: str, count: int, split: str) -> list[tuple[str, str]]:
    rows = read_benchmark_cif_csv(
        path, split=split, expected_sha256=sha256, expected_count=count
    )
    return [(row.material_id, row.cif) for row in rows]


def _cif_structure(cif: str, label: str) -> Structure:
    """DiffCSP's ``--gt_file`` reading of one benchmark CIF."""

    try:
        return Structure.from_str(cif, fmt="cif")
    except Exception as exc:  # noqa: BLE001 - any parser failure names the row
        raise DomainError(
            f"cannot read the CIF of {label}: {type(exc).__name__}: {exc}"
        ) from exc


def _exported(structure: Structure) -> ExportedStructure:
    return ExportedStructure(
        np.array(structure.lattice.matrix, dtype=np.float64),
        np.array(structure.frac_coords, dtype=np.float64),
        np.array([site.specie.Z for site in structure], dtype=np.int64),
    )


def csp_tasks(
    cases: Mapping[tuple[str, str], ExportedCase],
    track: str,
    reference: Sequence[tuple[str, str]] | None,
) -> list[CspTask]:
    """The population of one track: the exported cases, or the reference rows."""

    selected = [case for key, case in cases.items() if key[1] == track]
    if reference is None:
        return [
            CspTask(case.record_id, case, case.target, case.target_payload, True)
            for case in selected
        ]
    owner: dict[str, ExportedCase] = {}
    for case in selected:
        for source in case.sources:
            material = source["source_record_id"]
            if material in owner:
                raise DomainError(f"material {material!r} is a source of two cases of {track}")
            owner[material] = case
    tasks = []
    for material, cif in reference:
        case = owner.get(material)
        if case is None:
            tasks.append(CspTask(material, None, None, None, False))
            continue
        target = _exported(_cif_structure(cif, material))
        try:
            payload: bytes | None = encode_physical_structure(
                target.lattice, target.fractional_positions, target.atomic_numbers
            )
        except CrystalAtlasError:
            # No certified payload: every certified decision of the row is a miss.
            payload = None
        tasks.append(CspTask(material, case, target, payload, False))
    return tasks


def score_csp(
    export_path: Path,
    *,
    result: Mapping[str, object] | None,
    reference: Sequence[tuple[str, str]] | None,
    tracks: Sequence[str] | None,
    ks: Sequence[int] | None,
    options: CspOptions,
    workers: int,
) -> dict[str, object]:
    """Scores of every track of an export (see the module docstring)."""

    if workers < 1:
        raise DomainError("workers must be positive")
    cases_of_result = None
    if result is not None:
        cases_of_result = result.get("cases")
        if not isinstance(cases_of_result, list):
            raise DomainError("the result file has no case list")
    export = read_structure_export(export_path, cases=cases_of_result)
    if result is not None:
        run = export.header.get("run")
        if not isinstance(run, Mapping) or any(
            result.get(key) != value for key, value in run.items()
        ):
            raise DomainError("the export was written for another run than the result")
    present_tracks = sorted({key[1] for key in export.cases})
    chosen = list(tracks) if tracks else present_tracks
    if any(track not in present_tracks for track in chosen):
        raise DomainError(f"tracks must be among {present_tracks}")
    attempts = {case.attempts for case in export.cases.values()}
    if len(attempts) != 1:
        raise DomainError("every case of one export must have the same attempt count")
    count = attempts.pop()
    levels = sorted(set(ks or (1, count)))
    if any(not 1 <= k <= count for k in levels):
        raise DomainError(f"every k must lie in 1..{count}")
    summaries: dict[str, object] = {}
    rows_by_track: dict[str, object] = {}
    for track in chosen:
        tasks = csp_tasks(export.cases, track, reference)
        rows = list(_map(score_task, tasks, workers, options))
        for row, task in zip(rows, tasks, strict=True):
            row["certified_from_record"] = task.use_recorded_certified
        summary = summarize_track(rows, levels, options)
        if result is not None and reference is None:
            summary["harness_summary_check"] = _harness_check(result, track, summary, count)
        summaries[track] = summary
        rows_by_track[track] = rows
    return {
        "schema": CSP_SCHEMA,
        "inputs": {
            "structures": {
                "file": export_path.name,
                "sha256": _sha256(export_path),
                "schema": STRUCTURE_EXPORT_SCHEMA,
                "ignored_lines": export.ignored_lines,
                "unused_records": export.unused_records,
            },
            "result_cases": None if cases_of_result is None else len(cases_of_result),
            "reference_rows": None if reference is None else len(reference),
        },
        "matcher": {
            "class": "pymatgen StructureMatcher",
            "stol": STOL,
            "angle_tol": ANGLE_TOL,
            "ltol": LTOL,
            "other_arguments": "defaults",
            "argument_order": "generated attempt first, target second",
        },
        "options": {
            "fit": options.fit,
            "recompute_certified": options.recompute_certified,
            "certified_mirror": options.certified_mirror,
            "workers": workers,
            "target": "reference csv" if reference is not None else "export target",
        },
        "software": _software(),
        "tracks": summaries,
        "rows": rows_by_track,
    }


def _harness_check(
    result: Mapping[str, object], track: str, summary: Mapping[str, object], count: int
) -> dict[str, object]:
    """The recorded certified decisions reproduce the harness's own summary."""

    harness = result["summary"][track]  # type: ignore[index]
    ours = summary["metrics"]["harness"]["certified"]  # type: ignore[index]
    return {
        "match_at_1_equal": harness["match_at_1"]["successes"] == ours["at_1"]["matches"],
        "match_at_k_equal": harness["match_at_k"]["successes"] == ours[f"at_{count}"]["matches"]
        if f"at_{count}" in ours
        else None,
    }


# --------------------------------------------------------------------------- DNG


def wasserstein_1d(left: Sequence[float], right: Sequence[float]) -> float:
    """``integral |F_left(x) - F_right(x)| dx`` of two empirical distributions.

    Both CDFs are constant between consecutive points of the merged sample, and
    equal outside its range, so the integral is the finite sum of
    ``|F_left - F_right|`` times the gaps (unit weights, as scipy's default).
    """

    a = np.sort(np.asarray(left, dtype=np.float64))
    b = np.sort(np.asarray(right, dtype=np.float64))
    if a.ndim != 1 or b.ndim != 1 or not len(a) or not len(b):
        raise DomainError("both samples must be nonempty one-dimensional")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise DomainError("samples must be finite")
    points = np.sort(np.concatenate([a, b]))
    gaps = np.diff(points)
    cdf_a = np.searchsorted(a, points[:-1], side="right") / len(a)
    cdf_b = np.searchsorted(b, points[:-1], side="right") / len(b)
    return math.fsum((np.abs(cdf_a - cdf_b) * gaps).tolist())


def unique_representatives(
    structures: Sequence[Structure], matcher: StructureMatcher
) -> list[int]:
    """Greedy first-occurrence representatives under ``matcher.fit(candidate, earlier)``."""

    representatives: dict[str, list[int]] = {}
    chosen = []
    for index, structure in enumerate(structures):
        group = representatives.setdefault(structure.composition.reduced_formula, [])
        if not any(matcher.fit(structure, structures[other]) for other in group):
            group.append(index)
            chosen.append(index)
    return chosen


def _novel_one(structure: Structure, training: Sequence[Structure]) -> dict[str, object]:
    matcher = benchmark_matcher()
    return {"novel": not any(matcher.fit(structure, other) for other in training)}


def novelty(
    structures: Sequence[Structure],
    training: Mapping[str, Sequence[Structure]],
    workers: int,
) -> list[bool]:
    """A structure is novel when it fits no training structure (of its reduced formula)."""

    groups = [training.get(item.composition.reduced_formula, ()) for item in structures]
    if workers == 1:
        return [
            bool(_novel_one(item, group)["novel"])
            for item, group in zip(structures, groups, strict=True)
        ]
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers) as pool:
        rows = pool.starmap(_novel_one, list(zip(structures, groups, strict=True)), chunksize=4)
    return [bool(row["novel"]) for row in rows]


def score_dng(
    export_paths: Sequence[Path],
    *,
    tracks: Sequence[str] | None,
    test_rows: Sequence[tuple[str, str]],
    train_rows: Sequence[tuple[str, str]] | None,
    subset: int | None,
    subset_seed: int,
    workers: int,
) -> dict[str, object]:
    """DNG metrics of every exported structure (see the module docstring)."""

    generated: list[ExportedStructure | None] = []
    for path in export_paths:
        export = read_structure_export(path)
        for key, case in export.cases.items():
            if tracks and key[1] not in tracks:
                continue
            generated.extend(entry.structure for entry in case.structures)
    total = len(generated)
    if total == 0:
        raise DomainError("no generated structure to score")
    candidates = [
        (index, to_pymatgen(item)) for index, item in enumerate(generated) if item is not None
    ]
    valid = [structure for _, structure in candidates if cdvae_structurally_valid(structure)]
    matcher = benchmark_matcher()
    representatives = unique_representatives(valid, matcher)
    result: dict[str, object] = {
        "schema": DNG_SCHEMA,
        "generated": total,
        "decoded": len(candidates),
        "structurally_valid": {"count": len(valid), "rate": len(valid) / total},
        "composition_valid": None,
        "valid": None,
        "not_computed": {
            "composition_valid": "needs smact (absent)",
            "valid": "needs smact (absent)",
            "coverage": "needs matminer (absent)",
        },
        "uniqueness": {
            "count": len(representatives),
            "rate": len(representatives) / len(valid) if valid else None,
            "denominator": "structurally valid samples",
        },
    }
    if train_rows is not None:
        training: dict[str, list[Structure]] = {}
        for material, cif in train_rows:
            structure = _cif_structure(cif, material)
            training.setdefault(structure.composition.reduced_formula, []).append(structure)
        novel = novelty(valid, training, workers)
        unique = set(representatives)
        both = sum(flag and index in unique for index, flag in enumerate(novel))
        result["novelty"] = {
            "count": sum(novel),
            "rate": sum(novel) / len(valid) if valid else None,
            "unique_and_novel": both,
            "unique_and_novel_rate": both / len(valid) if valid else None,
            "training_structures": len(train_rows),
        }
    else:
        result["novelty"] = None
    test = [_cif_structure(cif, material) for material, cif in test_rows]
    size = len(valid) if subset is None else subset
    if size < 1 or len(valid) < size:
        result["wasserstein"] = {
            "error": f"{len(valid)} structurally valid samples; the subset needs "
            f"{max(size, 1)}",
        }
    else:
        chosen = np.random.Generator(np.random.PCG64(subset_seed)).choice(
            len(valid), size=size, replace=False
        )
        sample = [valid[int(index)] for index in chosen]
        result["wasserstein"] = {
            "density_g_cm3": wasserstein_1d(
                [item.density for item in sample], [item.density for item in test]
            ),
            "number_of_elements": wasserstein_1d(
                [len(set(item.species)) for item in sample],
                [len(set(item.species)) for item in test],
            ),
            "subset": {
                "size": size,
                "seed": subset_seed if subset is not None else None,
                "rule": "PCG64(seed).choice(valid, size, replace=False)"
                if subset is not None
                else "every structurally valid sample (deviation from CDVAE's 1000)",
            },
            "test_structures": len(test),
        }
    result["software"] = _software()
    result["inputs"] = {
        "structures": [{"file": path.name, "sha256": _sha256(path)} for path in export_paths],
        "test_rows": len(test_rows),
        "train_rows": None if train_rows is None else len(train_rows),
        "tracks": list(tracks) if tracks else "all",
    }
    return result


# --------------------------------------------------------------------------- CLI


def _write_new(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, allow_nan=False, indent=1) + "\n")


def _add_reference(parser: argparse.ArgumentParser, name: str, required: bool) -> None:
    parser.add_argument(f"--{name}-csv", type=Path, required=required)
    parser.add_argument(f"--{name}-sha256", default=None)
    parser.add_argument(f"--{name}-count", type=int, default=None)


def _read_reference(
    args: argparse.Namespace, name: str, split: str
) -> list[tuple[str, str]] | None:
    path = getattr(args, f"{name}_csv")
    if path is None:
        return None
    sha256, count = getattr(args, f"{name}_sha256"), getattr(args, f"{name}_count")
    if sha256 is None or count is None:
        raise DomainError(f"--{name}-csv needs --{name}-sha256 and --{name}-count pins")
    return _reference_rows(path, sha256, count, split)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    csp = commands.add_parser("csp", help="CSP match rate and RMS beside the certified matcher")
    csp.add_argument("--structures", type=Path, required=True)
    csp.add_argument("--result", type=Path, default=None, help="the harness result JSON")
    csp.add_argument("--output", type=Path, required=True, help="new JSON file")
    csp.add_argument("--track", action="append", default=None)
    csp.add_argument("--k", type=int, action="append", default=None)
    csp.add_argument("--fit", action="store_true")
    csp.add_argument("--recompute-certified", action="store_true")
    csp.add_argument("--certified-mirror", action="store_true")
    csp.add_argument("--workers", type=int, default=1)
    _add_reference(csp, "reference", required=False)
    dng = commands.add_parser("dng", help="validity, uniqueness, novelty, W1 distances")
    dng.add_argument("--structures", type=Path, action="append", required=True)
    dng.add_argument("--output", type=Path, required=True, help="new JSON file")
    dng.add_argument("--track", action="append", default=None)
    dng.add_argument("--subset", default=str(DNG_SUBSET), help="sample size, or 'all'")
    dng.add_argument("--subset-seed", type=int, default=0)
    dng.add_argument("--workers", type=int, default=1)
    _add_reference(dng, "test", required=True)
    _add_reference(dng, "train", required=False)
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", module="pymatgen")
    warnings.filterwarnings("ignore", message="No Pauling electronegativity")
    if args.command == "csp":
        result = None if args.result is None else json.loads(args.result.read_text())
        scores = score_csp(
            args.structures,
            result=result,
            reference=_read_reference(args, "reference", "test"),
            tracks=args.track,
            ks=args.k,
            options=CspOptions(args.fit, args.recompute_certified, args.certified_mirror),
            workers=args.workers,
        )
        if result is not None:
            scores["inputs"]["result_case_digests_checked"] = len(result["cases"])  # type: ignore[index]
    else:
        subset = None if args.subset == "all" else int(args.subset)
        test_rows = _read_reference(args, "test", "test")
        assert test_rows is not None
        scores = score_dng(
            args.structures,
            tracks=args.track,
            test_rows=test_rows,
            train_rows=_read_reference(args, "train", "train"),
            subset=subset,
            subset_seed=args.subset_seed,
            workers=args.workers,
        )
    _write_new(args.output, scores)
    if args.command == "csp":
        brief: object = {
            track: {
                rule: {
                    matcher: {level: values["rate"] for level, values in levels.items()}
                    for matcher, levels in summary["metrics"][rule].items()
                }
                for rule in RULES
            }
            for track, summary in scores["tracks"].items()  # type: ignore[attr-defined]
        }
    else:
        brief = {
            key: scores[key]
            for key in ("structurally_valid", "uniqueness", "novelty", "wasserstein")
        }
    print(json.dumps(brief, indent=1, allow_nan=False), file=sys.stdout, flush=True)


if __name__ == "__main__":
    main()
