"""pymatgen scoring of exported CSP runs (``scripts/score_benchmark_pymatgen_v7.py``).

Isolated adapter tests: they run only in the pymatgen interpreter, for example

  PYTHONPATH=src:tests:scripts .venv-pymatgen-adapter/bin/python -m pytest \\
      tests/test_benchmark_pymatgen_v7.py

and are skipped wherever pymatgen is absent (the core never imports it).  The
structure pairs are hand built: identical, re-represented, perturbed within
and beyond the tolerances, strained, mirror images of a chiral and of an
achiral crystal, a supercell, another composition, and a pair whose RMS passes
while one displacement exceeds the site tolerance.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pymatgen.core")
scipy_stats = pytest.importorskip("scipy.stats")

import score_benchmark_pymatgen_v7 as score  # noqa: E402
from pymatgen.io.cif import CifWriter  # noqa: E402

from crystalatlas.csp_structure_export import (  # noqa: E402
    ExportedStructure,
    StructureExportWriter,
    csp_case_record,
    read_structure_export,
)
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.periodic import (  # noqa: E402
    minimum_periodic_pair_distance,
    shortest_nonzero_lattice_image,
)
from crystalatlas.physical_matching import encode_physical_structure  # noqa: E402


def _p213(a: float, xs: tuple[float, ...], numbers: tuple[int, ...]) -> ExportedStructure:
    """Sites 4a (x, x, x) of P2_13, the BiIrS type: a chiral cubic crystal."""

    positions, species = [], []
    for x, number in zip(xs, numbers, strict=True):
        for site in ((x, x, x), (0.5 - x, -x, x + 0.5), (-x, x + 0.5, 0.5 - x),
                     (x + 0.5, 0.5 - x, -x)):
            positions.append(np.mod(site, 1.0))
            species.append(number)
    return ExportedStructure(a * np.eye(3), np.array(positions), np.array(species))


CHIRAL = _p213(6.4, (0.1, 0.38, 0.65), (83, 77, 16))
CSCL = ExportedStructure(4.1 * np.eye(3), np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
                         np.array([55, 17]))
CSCL_SUPERCELL = ExportedStructure(
    np.diag([8.2, 4.1, 4.1]),
    np.array([[0.0, 0.0, 0.0], [0.25, 0.5, 0.5], [0.5, 0.0, 0.0], [0.75, 0.5, 0.5]]),
    np.array([55, 17, 55, 17]),
)
L8 = np.array([[5.2, 0.0, 0.0], [0.7, 5.6, 0.0], [0.4, 0.8, 6.1]])
F8 = np.array(
    [
        [0.05, 0.10, 0.15], [0.55, 0.12, 0.20], [0.10, 0.60, 0.18], [0.52, 0.58, 0.12],
        [0.08, 0.14, 0.63], [0.57, 0.09, 0.66], [0.12, 0.55, 0.61], [0.60, 0.62, 0.58],
    ]
)
Z8 = np.array([8, 8, 8, 8, 14, 14, 12, 12])
GENERIC = ExportedStructure(L8, F8, Z8)
UNIT8 = (np.linalg.det(L8) / 8.0) ** (1.0 / 3.0)


def _displaced(cartesian_in_units: np.ndarray) -> ExportedStructure:
    return ExportedStructure(L8, F8 + (UNIT8 * cartesian_in_units) @ np.linalg.inv(L8), Z8)


def _gaussian(scale: float, seed: int) -> np.ndarray:
    return scale * np.random.default_rng(seed).standard_normal((8, 3))


ONE_MOVED = np.zeros((8, 3))
ONE_MOVED[3, 0] = 0.8
UNIMODULAR = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
ROTATION = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
ORDER = np.array([3, 1, 7, 0, 2, 6, 5, 4])
REREPRESENTED = ExportedStructure(
    UNIMODULAR @ L8 @ ROTATION,
    ((F8 + np.array([0.3, 0.1, 0.7])) @ np.linalg.inv(UNIMODULAR))[ORDER],
    Z8[ORDER],
)

# (name, candidate, target, pymatgen, proper, fit, fit-proper, certified, certified-o3)
PAIRS = [
    ("identical", CHIRAL, CHIRAL, True, True, True, True, True, True),
    ("re-represented", REREPRESENTED, GENERIC, True, True, True, True, True, True),
    ("perturbed 0.05", _displaced(_gaussian(0.05, 11)), GENERIC, True, True, True, True, True,
     True),
    ("perturbed 1.5", _displaced(_gaussian(1.5, 12)), GENERIC, False, False, False, False,
     False, False),
    ("strained 1.1", ExportedStructure(L8 @ np.diag([1.1, 1.0, 1.0]), F8, Z8), GENERIC, True,
     True, True, True, True, True),
    ("strained 1.6", ExportedStructure(L8 @ np.diag([1.6, 1.0, 1.0]), F8, Z8), GENERIC, False,
     False, False, False, False, False),
    # The published rule bounds the RMS; one displacement of 0.7 stays accepted.
    ("one site moved 0.8", _displaced(ONE_MOVED), GENERIC, True, True, False, False, False,
     False),
    ("mirror of a chiral crystal", score.inversion_image(CHIRAL), CHIRAL, True, False, True,
     False, False, True),
    ("mirror of an achiral crystal", score.inversion_image(CSCL), CSCL, True, True, True, True,
     True, True),
    ("supercell", CSCL_SUPERCELL, CSCL, True, True, True, True, True, True),
    ("other composition", ExportedStructure(L8, F8, np.array([8, 8, 8, 8, 14, 14, 12, 13])),
     GENERIC, False, False, False, False, False, False),
]


def _payload(structure: ExportedStructure) -> bytes:
    return encode_physical_structure(
        structure.lattice, structure.fractional_positions, structure.atomic_numbers
    )


def _decisions(candidate: ExportedStructure, target: ExportedStructure):  # type: ignore[no-untyped-def]
    standard, proper = score.benchmark_matcher(), score.proper_matcher()
    a, b = score.to_pymatgen(candidate), score.to_pymatgen(target)
    certified = score._certified(candidate, _payload(target))
    mirror = score._certified(score.inversion_image(candidate), _payload(target))
    return {
        "pymatgen": standard.get_rms_dist(a, b),
        "proper": proper.get_rms_dist(a, b),
        "fit": standard.fit(a, b),
        "fit_proper": proper.fit(a, b),
        "certified": certified,
        "certified_o3": certified is not None or mirror is not None,
    }


@pytest.mark.parametrize("pair", PAIRS, ids=[pair[0] for pair in PAIRS])
def test_every_rule_decides_the_hand_built_pairs(pair) -> None:  # type: ignore[no-untyped-def]
    name, candidate, target, *expected = pair
    found = _decisions(candidate, target)
    assert [
        found["pymatgen"] is not None,
        found["proper"] is not None,
        bool(found["fit"]),
        bool(found["fit_proper"]),
        found["certified"] is not None,
        found["certified_o3"],
    ] == expected, name
    # Both matchers bound every displacement and admit proper maps only: they agree.
    assert bool(found["fit_proper"]) == (found["certified"] is not None)
    # Closed under improper maps, the certified relation agrees with fit.
    assert bool(found["fit"]) == found["certified_o3"]
    # The proper rule examines a subset of the candidates: never a new match, never a
    # smaller RMS.
    if found["proper"] is not None:
        assert found["pymatgen"] is not None
        assert found["proper"][0] >= found["pymatgen"][0] - 1e-12
    # Standard = proper on the candidate or on its mirror image.
    proper = score.proper_matcher()
    mirrored = proper.get_rms_dist(
        score.to_pymatgen(score.inversion_image(candidate)), score.to_pymatgen(target)
    )
    assert (found["pymatgen"] is not None) == (
        found["proper"] is not None or mirrored is not None
    )


def test_rms_values_agree_where_both_matchers_accept() -> None:
    for name in ("identical", "re-represented", "supercell", "mirror of an achiral crystal"):
        _, candidate, target, *_ = next(pair for pair in PAIRS if pair[0] == name)
        found = _decisions(candidate, target)
        assert found["pymatgen"][0] == pytest.approx(0.0, abs=1e-9), name
        assert found["certified"] == pytest.approx(0.0, abs=1e-9), name
    found = _decisions(_displaced(_gaussian(0.05, 11)), GENERIC)
    assert found["pymatgen"][0] == pytest.approx(found["certified"], abs=2e-3)
    assert 0.03 < found["certified"] < 0.1
    # The mirror image of the chiral crystal is an exact improper image.
    found = _decisions(score.inversion_image(CHIRAL), CHIRAL)
    assert found["pymatgen"][0] == pytest.approx(0.0, abs=1e-9)


def test_frame_rotation_and_reflection_leave_the_published_rule_unchanged() -> None:
    """Building from the matrix equals DiffCSP's construction from lengths and angles."""

    from pymatgen.core import Lattice, Structure

    standard = score.benchmark_matcher()
    candidate = _displaced(_gaussian(0.2, 13))
    target = score.to_pymatgen(GENERIC)
    direct = standard.get_rms_dist(score.to_pymatgen(candidate), target)
    by_parameters = Structure(
        Lattice.from_parameters(*Lattice(candidate.lattice).parameters),
        [int(z) for z in candidate.atomic_numbers],
        candidate.fractional_positions,
    )
    reflected = Structure(
        Lattice(candidate.lattice @ np.diag([1.0, 1.0, -1.0])),
        [int(z) for z in candidate.atomic_numbers],
        candidate.fractional_positions,
    )
    for other in (by_parameters, reflected):
        value = standard.get_rms_dist(other, target)
        assert value is not None and direct is not None
        assert value[0] == pytest.approx(direct[0], abs=1e-9)
    # The proper rule sees the reflection: that cell is the mirror image.
    assert score.proper_matcher().get_rms_dist(
        Structure(Lattice(CHIRAL.lattice @ np.diag([1.0, 1.0, -1.0])),
                  [int(z) for z in CHIRAL.atomic_numbers], CHIRAL.fractional_positions),
        score.to_pymatgen(CHIRAL),
    ) is None


def test_the_proper_rule_needs_the_matcher_it_was_derived_for(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    score._require_supported_pymatgen()

    def other(self, target, s, supercell_size=1, extra=None):  # type: ignore[no-untyped-def]
        return iter(())

    monkeypatch.setattr(score.StructureMatcher, "_get_lattices", other)
    with pytest.raises(DomainError, match="signature"):
        score.proper_matcher()


def _harness_shortest(structure: ExportedStructure) -> float:
    shortest = math.sqrt(shortest_nonzero_lattice_image(structure.lattice).squared_distance)
    if len(structure.atomic_numbers) < 2:
        return shortest
    return min(
        shortest,
        minimum_periodic_pair_distance(
            structure.fractional_positions, structure.lattice, upper_bound=shortest
        ),
    )


def test_structural_validity_is_cdvaes_distance_matrix_rule() -> None:
    pair = lambda d: ExportedStructure(  # noqa: E731
        5.0 * np.eye(3), np.array([[0.0, 0.0, 0.0], [d / 5.0, 0.0, 0.0]]), np.array([8, 8])
    )
    assert not score.cdvae_structurally_valid(score.to_pymatgen(pair(0.4)))
    assert score.cdvae_structurally_valid(score.to_pymatgen(pair(0.6)))
    assert score.cdvae_structurally_valid(score.to_pymatgen(pair(0.5)))  # "< cutoff" is invalid
    # Closest images across the cell face count.
    assert not score.cdvae_structurally_valid(score.to_pymatgen(pair(4.7)))
    # One site: no pair, so valid whatever the lattice, unlike the harness's rule,
    # which counts the periodic images of one site.
    thin = ExportedStructure(np.diag([0.4, 3.0, 3.0]), np.array([[0.1, 0.2, 0.3]]),
                             np.array([6]))
    assert score.cdvae_structurally_valid(score.to_pymatgen(thin))
    assert _harness_shortest(thin) == pytest.approx(0.4)
    tiny = ExportedStructure(np.diag([0.3, 0.6, 0.5]), np.array([[0.0, 0.0, 0.0]]),
                             np.array([1]))
    assert not score.cdvae_structurally_valid(score.to_pymatgen(tiny))  # volume < 0.1


def test_wasserstein_distance_is_scipys() -> None:
    rng = np.random.default_rng(5)
    for size_a, size_b in ((1, 1), (3, 7), (50, 20), (400, 1000)):
        a = rng.gamma(2.0, 1.5, size_a)
        b = rng.normal(3.0, 1.0, size_b)
        assert score.wasserstein_1d(a, b) == pytest.approx(
            scipy_stats.wasserstein_distance(a, b), rel=1e-12, abs=1e-14
        )
        assert score.wasserstein_1d(a, b) == pytest.approx(
            score.wasserstein_1d(b, a), rel=1e-13
        )
    integers = rng.integers(1, 6, 300), rng.integers(1, 5, 90)
    assert score.wasserstein_1d(*integers) == pytest.approx(
        scipy_stats.wasserstein_distance(*integers), rel=1e-12
    )
    assert score.wasserstein_1d([0.0], [1.0]) == 1.0
    assert score.wasserstein_1d([0.0, 1.0], [0.5]) == 0.5
    assert score.wasserstein_1d([2.0, 2.0, 3.0], [3.0, 2.0, 2.0]) == 0.0
    for bad in (([], [1.0]), ([np.nan], [1.0])):
        with pytest.raises(DomainError):
            score.wasserstein_1d(*bad)


def test_uniqueness_is_greedy_and_novelty_reads_the_training_set() -> None:
    structures = [
        GENERIC, _displaced(_gaussian(0.05, 11)), CSCL, CSCL_SUPERCELL, CHIRAL,
        score.inversion_image(CHIRAL),
    ]
    pymatgen = [score.to_pymatgen(item) for item in structures]
    assert score.unique_representatives(pymatgen, score.benchmark_matcher()) == [0, 2, 4]
    training = {"CsCl": [score.to_pymatgen(CSCL)]}
    assert score.novelty(pymatgen, training, 1) == [True, True, False, False, True, True]


def _shortest(structure: ExportedStructure) -> float:
    return _harness_shortest(structure)


def _write_export(path: Path, cases, sources=None):  # type: ignore[no-untyped-def]
    """Write cases ``(record_id, target, attempts)``; an attempt of ``None`` failed."""

    writer = StructureExportWriter.create(path, {"run": "unit-test"}, sources=sources)
    for record_id, target, attempts in cases:
        payload = _payload(target)
        rms = {}
        for index, attempt in enumerate(attempts):
            if attempt is not None:
                value = score._certified(attempt, payload)
                if value is not None:
                    rms[index] = value
        case = {
            "record_id": record_id,
            "track": "t",
            "seed": 3,
            "attempts": len(attempts),
            "cover_protocol": "iid-v1",
            "space_group": "P1",
            "shortest_distances": [
                None if item is None else _shortest(item) for item in attempts
            ],
        }
        writer.write(
            csp_case_record(
                case,
                target_payload=payload,
                cells=attempts,
                failures=[("geometry/ode" if item is None else None) for item in attempts],
                certified_match=[index in rms for index in range(len(attempts))],
                certified_rms=rms,
            )
        )


CASES = [
    # Attempt 0 is the mirror image of a chiral target; attempt 2 is the target.
    ("x", CHIRAL, [score.inversion_image(CHIRAL), None, CHIRAL,
                   ExportedStructure(CHIRAL.lattice, CHIRAL.fractional_positions + 0.004,
                                     CHIRAL.atomic_numbers)]),
    # Attempt 0 passes the RMS rule with one displacement beyond the tolerance.
    ("y", GENERIC, [_displaced(ONE_MOVED), _displaced(_gaussian(1.5, 12)), REREPRESENTED,
                    None]),
]


def test_csp_scores_follow_the_published_aggregation(tmp_path: Path) -> None:
    path = tmp_path / "run.structures.jsonl"
    _write_export(path, CASES)
    options = score.CspOptions(fit=True, recompute_certified=True, certified_mirror=True)
    scores = score.score_csp(path, result=None, reference=None, tracks=None, ks=[1, 2, 4],
                             options=options, workers=1)
    summary = scores["tracks"]["t"]
    metrics = summary["metrics"]["cdvae-structural"]

    def rate(matcher: str, level: str) -> float:
        return metrics[matcher][level]["rate"]

    assert summary["population"] == 2 and summary["missing_population_members"] == 0
    assert [rate("pymatgen", "at_1"), rate("pymatgen", "at_4")] == [1.0, 1.0]
    assert metrics["pymatgen"]["at_1"]["mean_rms"] == pytest.approx(
        (0.0 + _decisions(_displaced(ONE_MOVED), GENERIC)["pymatgen"][0]) / 2.0
    )
    assert metrics["pymatgen"]["at_4"]["mean_rms"] == pytest.approx(0.0, abs=1e-9)
    assert [rate("pymatgen-proper", "at_1"), rate("pymatgen-proper", "at_4")] == [0.5, 1.0]
    assert [rate("pymatgen-fit", "at_1"), rate("pymatgen-fit-proper", "at_1")] == [0.5, 0.0]
    assert [rate("certified", "at_1"), rate("certified-o3", "at_1")] == [0.0, 0.5]
    # Attempt 1 of x failed to decode: a miss, but the case stays in the denominator.
    assert [rate("certified", "at_2"), rate("certified", "at_4")] == [0.0, 1.0]
    assert all(metrics[name]["at_4"]["rate"] == 1.0 for name in score.MATCHERS)
    mirror = summary["mirror_effect"]
    assert mirror["at_1"]["mirror_only_cases"] == 1 and mirror["at_1"]["labels"] == ["x"]
    assert mirror["at_1"]["mirror_only_with_chiral_target"] == 1
    assert mirror["at_4"]["mirror_only_cases"] == 0
    versus = summary["agreement"]["cdvae-structural"]["pymatgen vs certified"]
    assert versus["at_1"] == {
        "n": 2, "both": 0, "neither": 0, "only_left": 2, "only_right": 0, "agreement": 0.0,
    }
    assert versus["attempts"]["n"] == 8
    like = summary["agreement"]["cdvae-structural"]["pymatgen-fit-proper vs certified"]
    assert like["attempts"]["agreement"] == 1.0
    assert summary["certified_recorded_vs_recomputed_disagreements"] == 0
    assert summary["certified_recorded_vs_recomputed_largest_rms_difference"] == 0.0
    assert summary["attempt_counts"] == {
        "attempts": 8, "decoded": 6, "harness_valid": 6, "cdvae_structural_valid": 6,
    }
    assert summary["pymatgen_errors"]["count"] == 0
    rows = scores["rows"]["t"]
    assert [row["target_chiral_pymatgen"] for row in rows] == [True, False]
    assert rows[0]["target_chiral_certified"] is True
    json.dumps(scores, allow_nan=False)

    # The same rows from a pool of spawned workers.
    pooled = score.score_csp(path, result=None, reference=None, tracks=None, ks=[1, 2, 4],
                             options=options, workers=2)
    assert pooled["tracks"] == scores["tracks"] and pooled["rows"] == scores["rows"]
    with pytest.raises(DomainError, match="every k"):
        score.score_csp(path, result=None, reference=None, tracks=None, ks=[5],
                        options=options, workers=1)


def _csv(path: Path, rows: list[tuple[str, str]]) -> tuple[str, int]:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", "material_id", "cif"])
        for index, (material, cif) in enumerate(rows):
            writer.writerow([str(index), material, cif])
    return hashlib.sha256(path.read_bytes()).hexdigest(), len(rows)


def _cif(structure: ExportedStructure) -> str:
    return str(CifWriter(score.to_pymatgen(structure)))


def test_a_reference_csv_defines_the_population(tmp_path: Path) -> None:
    path = tmp_path / "run.structures.jsonl"
    source = {"source_id": "mp20", "snapshot_id": "test", "source_record_id": "mp-x"}
    _write_export(path, CASES[:1], sources={"x": [source]})
    reference = tmp_path / "test.csv"
    digest, count = _csv(reference, [("mp-x", _cif(CHIRAL)), ("mp-absent", _cif(CSCL))])
    rows = score._reference_rows(reference, digest, count, "test")
    options = score.CspOptions(fit=False, recompute_certified=False, certified_mirror=False)
    scores = score.score_csp(path, result=None, reference=rows, tracks=None, ks=None,
                             options=options, workers=1)
    summary = scores["tracks"]["t"]
    assert summary["population"] == 2 and summary["missing_population_members"] == 1
    metrics = summary["metrics"]["cdvae-structural"]
    assert metrics["pymatgen"]["at_1"]["rate"] == 0.5  # the mirror image matches
    assert metrics["pymatgen-proper"]["at_1"]["rate"] == 0.0
    assert metrics["certified"]["at_1"]["rate"] == 0.0
    assert metrics["certified"]["at_4"]["rate"] == 0.5  # recomputed against the CIF
    assert summary["certified_recorded_vs_recomputed_disagreements"] is None
    assert [row["label"] for row in scores["rows"]["t"]] == ["mp-x", "mp-absent"]
    with pytest.raises(DomainError):
        score._reference_rows(reference, "0" * 64, count, "test")


def test_the_result_file_selects_and_checks_the_cases(tmp_path: Path) -> None:
    path = tmp_path / "run.structures.jsonl"
    _write_export(path, CASES)
    export = read_structure_export(path)
    cases = []
    for key in sorted(export.cases):
        exported = export.cases[key]
        case = {
            "record_id": key[0], "track": "t", "seed": 3, "attempts": 4,
            "cover_protocol": "iid-v1", "space_group": "P1",
            "shortest_distances": [entry.shortest_distance for entry in exported.structures],
        }
        cases.append(case)
    matches = {
        key: [entry.certified_match for entry in exported.structures]
        for key, exported in export.cases.items()
    }
    result = {
        "run": "unit-test",
        "cases": cases,
        "summary": {
            "t": {
                "match_at_1": {"successes": sum(m[0] for m in matches.values())},
                "match_at_k": {"successes": sum(any(m) for m in matches.values())},
            }
        },
    }
    options = score.CspOptions(fit=False, recompute_certified=False, certified_mirror=False)
    scores = score.score_csp(path, result=result, reference=None, tracks=None, ks=None,
                             options=options, workers=1)
    assert scores["tracks"]["t"]["harness_summary_check"] == {
        "match_at_1_equal": True, "match_at_k_equal": True,
    }
    with pytest.raises(DomainError, match="another run"):
        score.score_csp(path, result={**result, "run": "other"}, reference=None, tracks=None,
                        ks=None, options=options, workers=1)
    with pytest.raises(DomainError, match="no record"):
        score.score_csp(path, result={**result, "cases": [{**cases[0], "seed": 4}]},
                        reference=None, tracks=None, ks=None, options=options, workers=1)


def test_dng_scores_and_the_command_line(tmp_path: Path) -> None:
    path = tmp_path / "run.structures.jsonl"
    _write_export(path, CASES)
    test_csv = tmp_path / "test.csv"
    test_digest, test_count = _csv(test_csv, [("mp-1", _cif(CSCL)), ("mp-2", _cif(GENERIC)),
                                              ("mp-3", _cif(CHIRAL))])
    train_csv = tmp_path / "train.csv"
    train_digest, train_count = _csv(train_csv, [("mp-4", _cif(GENERIC))])
    output = tmp_path / "dng.json"
    arguments = [
        "dng", "--structures", str(path), "--output", str(output), "--subset", "all",
        "--test-csv", str(test_csv), "--test-sha256", test_digest, "--test-count",
        str(test_count), "--train-csv", str(train_csv), "--train-sha256", train_digest,
        "--train-count", str(train_count),
    ]
    score.main(arguments)
    result = json.loads(output.read_text())
    assert result["generated"] == 8 and result["decoded"] == 6
    assert result["structurally_valid"] == {"count": 6, "rate": 0.75}
    # x: mirror, target, shifted target are one structure; y: three distinct ones,
    # of which the re-represented target is the training structure.
    assert result["uniqueness"]["count"] == 1 + 3
    # Only the re-represented GENERIC fits the training structure: the moved-site
    # attempt passes the RMS rule but not fit, which bounds every displacement.
    assert result["novelty"]["count"] == 3 + 2
    assert result["novelty"]["unique_and_novel"] == 1 + 2
    assert result["composition_valid"] is None and "smact" in result["not_computed"]["valid"]
    sample = [score.to_pymatgen(item) for _, _, attempts in CASES for item in attempts
              if item is not None]
    test = [score.to_pymatgen(item) for item in (CSCL, GENERIC, CHIRAL)]
    assert result["wasserstein"]["density_g_cm3"] == pytest.approx(
        scipy_stats.wasserstein_distance(
            [s.density for s in sample], [s.density for s in test]
        ),
        rel=1e-6,
    )
    assert result["wasserstein"]["number_of_elements"] == pytest.approx(
        scipy_stats.wasserstein_distance(
            [len(set(s.species)) for s in sample], [len(set(s.species)) for s in test]
        )
    )
    with pytest.raises(FileExistsError):
        score.main(arguments)
    small = tmp_path / "dng-1000.json"
    score.main([*arguments[:4], str(small), *arguments[5:6], "1000", *arguments[7:]])
    assert json.loads(small.read_text())["wasserstein"] == {
        "error": "6 structurally valid samples; the subset needs 1000",
    }
    csp_output = tmp_path / "csp.json"
    score.main(["csp", "--structures", str(path), "--output", str(csp_output), "--fit"])
    assert json.loads(csp_output.read_text())["tracks"]["t"]["population"] == 2
