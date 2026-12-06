"""Class-canonical labels on the compile path (review 2026-11-20, C1 Fix A).

The full spglib pipeline standardizes each raw structure once; the default
origin rule keeps its record, and ``class-canonical-v1`` moves the record onto
its class minimum.  Both records must pass every audit of the dataset path
(exact lift, decoder round trip, identity audit), describe properly congruent
crystals with one metric, and the default must be the legacy record itself.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from crystalatlas.algebra import AffineOperation
from crystalatlas.config import DomainConfig
from crystalatlas.cover_classes import canonical_table, table_from_orbits
from crystalatlas.cover_labels import CLASS_CANONICAL_V1, class_canonical_scaffold
from crystalatlas.dataset_builder import (
    CatalogueDatasetTargetBuilder,
    canonical_training_target_fingerprint,
)
from crystalatlas.dataset_identity import build_canonical_identity
from crystalatlas.full_catalogue import (
    SPGLIB_SOURCE_VERSION,
    build_full_catalogue,
    pinned_hall_numbers,
)
from crystalatlas.ingestion import (
    CatalogueTargetAssigner,
    RawPeriodicStructure,
    _structure_under_conventional_map,
    apply_cover_label_policy,
    structure_to_catalogue_training_target,
)
from crystalatlas.physical_matching import encode_physical_structure, physical_structure_match
from crystalatlas.standardization import SpglibPolicy, SpglibStandardizer

TRICLINIC = np.asarray([[3.1, 0.2, 0.1], [0.0, 2.7, 0.3], [0.1, 0.2, 2.5]])


@pytest.fixture(scope="module")
def full_pipeline():  # type: ignore[no-untyped-def]
    spglib = pytest.importorskip("spglib")
    if str(spglib.__version__) != SPGLIB_SOURCE_VERSION:
        pytest.skip(f"requires spglib {SPGLIB_SOURCE_VERSION}")
    catalogue = build_full_catalogue()
    standardizer = SpglibStandardizer(
        pinned_hall_numbers(),
        SpglibPolicy(required_spglib_version=SPGLIB_SOURCE_VERSION),
    )
    return catalogue, standardizer, CatalogueTargetAssigner(catalogue)


def _p_minus_one(p: tuple[float, float, float]) -> RawPeriodicStructure:
    """O on an inversion centre, Mg on a general orbit (Mg precedes O in the origin rule)."""

    point = np.asarray(p)
    return RawPeriodicStructure.from_arrays(
        TRICLINIC, np.asarray([[0.0, 0.0, 0.0], point, np.mod(-point, 1.0)]), [8, 12, 12]
    )


def _rock_salt(cation: int, anion: int) -> RawPeriodicStructure:
    corners = np.asarray([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    return RawPeriodicStructure.from_arrays(
        4.2 * np.eye(3),
        np.concatenate([corners, np.mod(corners + 0.5, 1.0)]),
        [cation] * 4 + [anion] * 4,
    )


def _table(catalogue, scaffold):  # type: ignore[no-untyped-def]
    setting = catalogue.get(scaffold.space_group)
    return setting, table_from_orbits(
        setting, ((orbit.wyckoff_label, int(orbit.species)) for orbit in scaffold.orbits)
    )


def _records(pipeline, raw):  # type: ignore[no-untyped-def]
    _, standardizer, assigner = pipeline
    return tuple(
        structure_to_catalogue_training_target(
            raw, standardizer=standardizer, target_assigner=assigner, cover_label_policy=policy
        )
        for policy in ("origin-rule-v1", CLASS_CANONICAL_V1)
    )


def _assert_same_canonicalized(left, right) -> None:  # type: ignore[no-untyped-def]
    assert left.scaffold == right.scaffold
    assert left.receipt == right.receipt
    for name in ("conventional_structure", "primitive_structure"):
        assert getattr(left, name).fingerprint == getattr(right, name).fingerprint


def _payload(structure: RawPeriodicStructure) -> bytes:
    return encode_physical_structure(
        structure.lattice, structure.fractional_positions, structure.atomic_numbers
    )


@pytest.mark.parametrize(
    ("raw", "stored"),
    (
        (_p_minus_one((0.31, 0.62, 0.17)), "1c"),
        (_p_minus_one((0.13, 0.27, 0.39)), "1h"),
        (_rock_salt(12, 8), None),  # MgO: the origin rule puts Mg (key "12" < "8") at 4a
    ),
)
def test_class_canonical_records_pass_every_audit(full_pipeline, raw, stored) -> None:  # type: ignore[no-untyped-def]
    catalogue = full_pipeline[0]
    legacy, canonical = _records(full_pipeline, raw)
    setting, legacy_table = _table(catalogue, legacy.target.canonical_scaffold)
    _, table = _table(catalogue, canonical.target.canonical_scaffold)
    assert legacy_table != canonical_table(setting, legacy_table)  # the origin rule's member
    if stored is not None:
        assert stored in {
            orbit.wyckoff_label for orbit in legacy.target.canonical_scaffold.orbits
        }
    assert table == canonical_table(setting, legacy_table)
    relabeling = class_canonical_scaffold(legacy.canonicalized.scaffold, setting)
    assert canonical.target.canonical_scaffold == relabeling.scaffold
    assert canonical.canonicalized.scaffold == relabeling.scaffold
    # One metric and one receipt; the cells are moved by the recorded exact map.
    assert np.array_equal(canonical.target.metric, legacy.target.metric)
    assert canonical.canonicalized.receipt == legacy.canonicalized.receipt
    for name in ("conventional_structure", "primitive_structure"):
        old, new = getattr(legacy.canonicalized, name), getattr(canonical.canonicalized, name)
        assert np.array_equal(new.lattice, old.lattice)
        assert physical_structure_match(_payload(old), _payload(new))
    moved = np.mod(
        legacy.canonicalized.conventional_structure.fractional_positions
        @ np.asarray(relabeling.operation.rotation, dtype=float)
        + np.asarray([float(value) for value in relabeling.operation.translation]),
        1.0,
    )
    delta = canonical.canonicalized.conventional_structure.fractional_positions - moved
    np.testing.assert_allclose(delta - np.rint(delta), 0.0, atol=1e-12)
    # Every audit of the dataset path accepts both records.
    for record in (legacy, canonical):
        build_canonical_identity(record, catalogue=catalogue)


def test_default_policy_returns_the_legacy_record(full_pipeline) -> None:  # type: ignore[no-untyped-def]
    catalogue, standardizer, assigner = full_pipeline
    raw = _p_minus_one((0.31, 0.62, 0.17))
    implicit = structure_to_catalogue_training_target(
        raw, standardizer=standardizer, target_assigner=assigner
    )
    explicit = structure_to_catalogue_training_target(
        raw,
        standardizer=standardizer,
        target_assigner=assigner,
        cover_label_policy="origin-rule-v1",
    )
    assert canonical_training_target_fingerprint(
        implicit.target
    ) == canonical_training_target_fingerprint(explicit.target)
    _assert_same_canonicalized(implicit.canonicalized, explicit.canonicalized)
    assert (
        apply_cover_label_policy(implicit.canonicalized, catalogue=catalogue)
        is implicit.canonicalized
    )


def test_an_already_canonical_record_is_unchanged(full_pipeline) -> None:  # type: ignore[no-untyped-def]
    legacy, canonical = _records(full_pipeline, _p_minus_one((0.3, 0.1, 0.1)))
    _, table = _table(full_pipeline[0], legacy.target.canonical_scaffold)
    assert [orbit.wyckoff_label for orbit in legacy.target.canonical_scaffold.orbits] == [
        "1a",
        "2i",
    ]
    assert table == canonical_table(full_pipeline[0].get("P-1"), table)
    _assert_same_canonicalized(canonical.canonicalized, legacy.canonicalized)
    assert canonical_training_target_fingerprint(
        canonical.target
    ) == canonical_training_target_fingerprint(legacy.target)


def test_the_builder_applies_and_binds_the_policy(full_pipeline) -> None:  # type: ignore[no-untyped-def]
    catalogue, standardizer, assigner = full_pipeline
    domain = DomainConfig()
    legacy = CatalogueDatasetTargetBuilder(standardizer, assigner, domain)
    canonical = CatalogueDatasetTargetBuilder(
        standardizer, assigner, domain, cover_label_policy=CLASS_CANONICAL_V1
    )
    assert legacy.builder_fingerprint != canonical.builder_fingerprint
    raw = _p_minus_one((0.13, 0.27, 0.39))
    record = canonical(raw)
    setting, table = _table(catalogue, record.target.canonical_scaffold)
    assert table == canonical_table(setting, table)
    _, legacy_table = _table(catalogue, legacy(raw).target.canonical_scaffold)
    assert legacy_table != table


def test_cell_map_is_one_euclidean_map_on_conventional_and_primitive_cells() -> None:
    # An F-centred cubic cell and its primitive cell L_p = P L_c; W a fourfold
    # rotation that preserves the F lattice, w a translation.
    conventional_lattice = 4.0 * np.eye(3)
    basis = np.asarray([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    primitive_lattice = basis @ conventional_lattice
    operation = AffineOperation(
        ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), (Fraction(1, 4), Fraction(1, 2), Fraction(1, 8))
    )
    rng = np.random.default_rng(3)
    cartesian = rng.uniform(0.0, 4.0, (5, 3))
    conventional = RawPeriodicStructure.from_arrays(
        conventional_lattice,
        cartesian @ np.linalg.inv(conventional_lattice),
        [8, 8, 12, 12, 26],
    )
    primitive = RawPeriodicStructure.from_arrays(
        primitive_lattice, cartesian @ np.linalg.inv(primitive_lattice), [8, 8, 12, 12, 26]
    )
    moved_conventional = _structure_under_conventional_map(
        conventional, conventional_lattice, operation
    )
    moved_primitive = _structure_under_conventional_map(
        primitive, conventional_lattice, operation
    )
    # Both moved cells hold the same Cartesian points modulo the F lattice.
    first = moved_conventional.fractional_positions @ conventional_lattice
    second = moved_primitive.fractional_positions @ primitive_lattice
    delta = (first - second) @ np.linalg.inv(primitive_lattice)
    np.testing.assert_allclose(delta - np.rint(delta), 0.0, atol=1e-12)
    expected = np.mod(
        conventional.fractional_positions @ np.asarray(operation.rotation, dtype=float)
        + np.asarray([float(value) for value in operation.translation]),
        1.0,
    )
    np.testing.assert_allclose(moved_conventional.fractional_positions, expected, atol=1e-15)
