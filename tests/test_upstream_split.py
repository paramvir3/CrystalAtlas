"""The declared upstream split: the merge rule, its receipt, its audit and its accounting."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest

from crystalatlas.dataset_splits import (
    UPSTREAM_PRECEDENCE,
    DatasetSplitManifest,
    FrozenSplitKeys,
    SourceSplitMode,
    SplitFractions,
    SplitMode,
    SplitRecord,
    _sealed_split,
    account_source_split,
    assert_source_assignment,
    assert_split_no_leakage,
    audit_dataset_split,
    build_dataset_split,
    build_source_split,
    dataset_split_fingerprint,
    parse_split_mode,
    upstream_partition,
)
from crystalatlas.errors import DomainError

UPSTREAM = SourceSplitMode.UPSTREAM


def _keys(index: int, *, polymorph: str | None = None) -> FrozenSplitKeys:
    return FrozenSplitKeys(
        composition_key=f"composition-{index}",
        polymorph_key=polymorph or f"polymorph-{index}",
        prototype_key=f"prototype-{index}",
        scaffold_key=f"scaffold-{index}",
        element_set=(index % 100 + 1,),
    )


def _record(name: str, index: int, *partitions: str) -> SplitRecord:
    return SplitRecord(name, _keys(index), tuple(partitions))


# Every combination of declared partitions a merged record can have.
_CASES = (
    ("only-train", ("train",), "train"),
    ("only-validation", ("validation",), "validation"),
    ("only-test", ("test",), "test"),
    ("train-validation", ("train", "validation"), "validation"),
    ("train-test", ("train", "test"), "test"),
    ("validation-test", ("validation", "test"), "test"),
    ("all-three", ("train", "validation", "test"), "test"),
)


def _records() -> tuple[SplitRecord, ...]:
    return tuple(
        _record(name, index, *partitions)
        for index, (name, partitions, _) in enumerate(_CASES)
    ) + (_record("second-train", 50, "train"),)


def test_the_rule_is_test_then_validation_then_train() -> None:
    assert UPSTREAM_PRECEDENCE == ("test", "validation", "train")
    names = ("train", "validation", "test")
    for size in (1, 2, 3):
        for subset in itertools.combinations(names, size):
            for order in itertools.permutations(subset):
                expected = next(name for name in UPSTREAM_PRECEDENCE if name in subset)
                assert upstream_partition(order) == expected
    with pytest.raises(DomainError, match="declared source partition"):
        upstream_partition(())


def test_upstream_split_keeps_declared_partitions_and_merges_by_the_rule(
    tmp_path: Path,
) -> None:
    records = _records()
    split = build_source_split(records, mode=UPSTREAM)
    manifest = split.manifest
    expected = dict((name, partition) for name, _, partition in _CASES)
    expected["second-train"] = "train"
    assert dict(manifest.record_assignments) == expected
    assert manifest.record_counts == (("train", 2), ("validation", 2), ("test", 4))
    assert split.test_ids == ("all-three", "only-test", "train-test", "validation-test")
    # Declared: seed 0, the realized fractions, one group per nonempty partition.
    assert manifest.seed == 0
    assert dict(manifest.fractions.items()) == {
        "train": Fraction(2, 8),
        "validation": Fraction(2, 8),
        "test": Fraction(4, 8),
    }
    assert manifest.group_count == 3
    assert [partition for _, partition in manifest.group_assignments] == [
        "test",
        "train",
        "validation",
    ]
    # Deterministic, order-invariant, self-audited, and round-trips exactly.
    assert build_source_split(tuple(reversed(records)), mode=UPSTREAM) == split
    audit_dataset_split(records, manifest)
    assert DatasetSplitManifest.from_dict(manifest.to_dict()) == manifest
    path = tmp_path / "upstream.json"
    manifest.write_json(path)
    assert (
        DatasetSplitManifest.read_json(path, expected_fingerprint=manifest.manifest_fingerprint)
        == manifest
    )
    assert json.loads(path.read_text())["mode"] == "upstream-v1"


def test_a_declared_split_may_separate_polymorphs_a_grouped_split_may_not() -> None:
    shared = _keys(7, polymorph="one-polymorph")
    records = (
        SplitRecord("in-train", shared, ("train",)),
        SplitRecord("in-test", shared, ("test",)),
        _record("other", 8, "validation"),
    )
    split = build_source_split(records, mode=UPSTREAM)
    assert split.manifest.partition_for("in-train") == "train"
    assert split.manifest.partition_for("in-test") == "test"
    with pytest.raises(DomainError, match="polymorph leakage"):
        assert_split_no_leakage(
            records, split.manifest.record_assignments, mode=SplitMode.COMPOSITION
        )
    grouped = build_dataset_split(
        records,
        mode=SplitMode.COMPOSITION,
        fractions=SplitFractions.from_values("1/3", "1/3", "1/3"),
        seed=3,
        require_nonempty=False,
    )
    assert grouped.manifest.partition_for("in-train") == grouped.manifest.partition_for(
        "in-test"
    )


def test_the_audit_rejects_an_assignment_that_breaks_the_rule() -> None:
    records = _records()
    honest = dict(build_source_split(records, mode=UPSTREAM).manifest.record_assignments)
    moved = {**honest, "train-test": "train"}
    with pytest.raises(DomainError, match="disagrees with a record's declared"):
        assert_source_assignment(records, moved, mode=UPSTREAM)
    with pytest.raises(DomainError, match="not total"):
        assert_source_assignment(records[1:], honest, mode=UPSTREAM)
    # A receipt signed over the moved assignment cannot be sealed: it fails its audit.
    names = ("train", "validation", "test")
    counts = [sum(value == name for value in moved.values()) for name in names]
    with pytest.raises(DomainError, match="disagrees with a record's declared"):
        _sealed_split(
            tuple(sorted(records, key=lambda record: record.record_id)),
            mode=UPSTREAM,
            seed=0,
            fractions=SplitFractions(*(Fraction(count, len(records)) for count in counts)),
            require_nonempty=True,
            record_assignments=tuple(sorted(moved.items())),
            group_assignments=build_source_split(
                records, mode=UPSTREAM
            ).manifest.group_assignments,
        )
    # The same records with one declared partition changed form another dataset.
    changed = tuple(
        SplitRecord(record.record_id, record.keys, ("train",))
        if record.record_id == "train-test"
        else record
        for record in records
    )
    with pytest.raises(DomainError, match="different frozen dataset"):
        audit_dataset_split(changed, build_source_split(records, mode=UPSTREAM).manifest)


def test_declared_receipt_fields_are_exact() -> None:
    manifest = build_source_split(_records(), mode=UPSTREAM).manifest
    with pytest.raises(DomainError, match="seed 0"):
        replace(manifest, seed=1)
    with pytest.raises(DomainError, match="realized fractions"):
        replace(manifest, fractions=SplitFractions.from_values("1/2", "1/4", "1/4"))
    with pytest.raises(DomainError, match="malformed"):
        DatasetSplitManifest.from_dict({**manifest.to_dict(), "seed": 1})


def test_every_record_needs_a_declared_partition_and_train_must_be_nonempty() -> None:
    with pytest.raises(DomainError, match="declared source partition"):
        build_source_split((_record("undeclared", 1),), mode=UPSTREAM)
    with pytest.raises(DomainError, match="at least one training record"):
        build_source_split(
            (_record("a", 1, "validation"), _record("b", 2, "test")), mode=UPSTREAM
        )
    sparse = (_record("a", 1, "train"), _record("b", 2, "test"))
    with pytest.raises(DomainError, match="required nonempty"):
        build_source_split(sparse, mode=UPSTREAM)
    relaxed = build_source_split(sparse, mode=UPSTREAM, require_nonempty=False)
    assert relaxed.manifest.record_counts == (("train", 1), ("validation", 0), ("test", 1))
    assert relaxed.manifest.group_count == 2


def test_modes_are_typed_and_parsed_by_kind() -> None:
    records = _records()
    with pytest.raises(TypeError, match="SplitMode"):
        assert_split_no_leakage(records, {}, mode=UPSTREAM)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="SplitMode"):
        build_dataset_split(
            records,
            mode=UPSTREAM,  # type: ignore[arg-type]
            fractions=SplitFractions.from_values("1", "0", "0"),
            seed=0,
        )
    with pytest.raises(TypeError, match="SourceSplitMode"):
        build_source_split(records, mode=SplitMode.COMPOSITION)  # type: ignore[arg-type]
    assert tuple(SplitMode) == (
        SplitMode.COMPOSITION,
        SplitMode.PROTOTYPE,
        SplitMode.SCAFFOLD,
        SplitMode.ELEMENT_SET,
    )
    for mode in (*SplitMode, *SourceSplitMode):
        assert parse_split_mode(mode.value) is mode
    with pytest.raises(ValueError, match="unknown split mode"):
        parse_split_mode("random")


def test_records_without_declared_partitions_keep_their_fingerprint() -> None:
    records = tuple(SplitRecord(f"record-{index}", _keys(index)) for index in range(5))
    legacy = sha256(
        json.dumps(
            {
                "schema": "crystalatlas.frozen-split-input.v1",
                "records": [
                    {"record_id": record.record_id, "keys": record.keys.to_dict()}
                    for record in records
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode()
    ).hexdigest()
    assert dataset_split_fingerprint(records) == legacy
    declared = tuple(SplitRecord(r.record_id, r.keys, ("train",)) for r in records)
    assert dataset_split_fingerprint(declared) != legacy
    assert SplitRecord("x", _keys(1), ("test", "train")).source_partitions == ("train", "test")
    for bad in (("val",), ("train", "train"), "train"):
        with pytest.raises(DomainError, match="source_partitions"):
            SplitRecord("x", _keys(1), bad)  # type: ignore[arg-type]


def _accounting_case() -> tuple[
    DatasetSplitManifest, dict[str, str], dict[str, tuple[str, ...]]
]:
    rows = {
        **{f"t{index}": "train" for index in range(6)},
        **{f"v{index}": "validation" for index in range(3)},
        **{f"s{index}": "test" for index in range(4)},
    }
    record_rows = {
        "A": ("t0",),  # train
        "B": ("t1", "t2"),  # merged within train
        "C": ("t3", "s0"),  # train row merged into a test record
        "D": ("v0", "s1"),  # validation row merged into a test record
        "E": ("v1", "t4"),  # train row merged into a validation record
        "F": ("s2",),  # test
    }
    records = tuple(
        SplitRecord(
            name,
            _keys(index),
            tuple(sorted({rows[row] for row in members})),
        )
        for index, (name, members) in enumerate(record_rows.items())
    )
    return build_source_split(records, mode=UPSTREAM).manifest, rows, record_rows


def test_accounting_counts_every_row_exactly_once() -> None:
    manifest, rows, record_rows = _accounting_case()
    accounts = account_source_split(
        manifest, row_partitions=rows, record_rows=record_rows, rejected_rows=("t5", "v2", "s3")
    )
    assert [account.to_dict() for account in accounts] == [
        {
            "partition": "train",
            "source_rows": 6,
            "rejected_rows": 1,
            "records": 2,
            "rows_in_records": 3,
            "merged_rows": 1,
            "moved_rows": {"validation": 1, "test": 1},
            "rows_lost_to_merges": 3,
        },
        {
            "partition": "validation",
            "source_rows": 3,
            "rejected_rows": 1,
            "records": 1,
            "rows_in_records": 1,
            "merged_rows": 0,
            "moved_rows": {"test": 1},
            "rows_lost_to_merges": 1,
        },
        {
            # "evaluated on 3 of 4": one test row rejected, none merged away.
            "partition": "test",
            "source_rows": 4,
            "rejected_rows": 1,
            "records": 3,
            "rows_in_records": 3,
            "merged_rows": 0,
            "moved_rows": {},
            "rows_lost_to_merges": 0,
        },
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    (
        (lambda rows, records, rejected: (rows, {**records, "G": ("t0",)}, rejected), "two"),
        (lambda rows, records, rejected: (rows, records, (*rejected, "t0")), "both"),
        (lambda rows, records, rejected: (rows, records, rejected[1:]), "partition the"),
        (
            lambda rows, records, rejected: ({**rows, "s0": "train"}, records, rejected),
            "record 'C' disagrees",
        ),
        (lambda rows, records, rejected: (rows, {**records, "A": ()}, rejected), "no source"),
    ),
)
def test_accounting_refuses_inconsistent_inputs(change, message) -> None:  # type: ignore[no-untyped-def]
    manifest, rows, record_rows = _accounting_case()
    changed_rows, changed_records, rejected = change(rows, record_rows, ("t5", "v2", "s3"))
    with pytest.raises(DomainError, match=message):
        account_source_split(
            manifest,
            row_partitions=changed_rows,
            record_rows=changed_records,
            rejected_rows=rejected,
        )


def test_accounting_needs_a_declared_receipt() -> None:
    grouped = build_dataset_split(
        _records(),
        mode=SplitMode.COMPOSITION,
        fractions=SplitFractions.from_values("1", "0", "0"),
        seed=0,
    )
    with pytest.raises(TypeError, match="declared source split"):
        account_source_split(
            grouped.manifest, row_partitions={}, record_rows={}, rejected_rows=()
        )
