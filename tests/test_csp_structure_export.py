"""The opt-in CSP structure export (format ``crystalatlas.csp-structures.v1``).

The export is the only interface between the PyTorch environment that generates
and the pymatgen environment that scores benchmark metrics.  These tests fix its
bit-exact round trip, its validation, its resume rules, and that the harness
exports exactly what it measured without changing any measured value.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from crystalatlas.csp_structure_export import (
    CONVENTIONS,
    STRUCTURE_EXPORT_SCHEMA,
    ExportedCase,
    ExportedStructure,
    StructureExportWriter,
    case_digest,
    csp_case_record,
    export_header,
    read_structure_export,
    structure_from_payload,
)
from crystalatlas.errors import DomainError
from crystalatlas.physical_matching import (
    encode_physical_structure,
    physical_structure_match,
    physical_structure_rms,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@dataclass(frozen=True)
class _Cell:
    lattice: np.ndarray
    fractional_positions: np.ndarray
    atomic_numbers: np.ndarray


def _cell(seed: int, sites: int = 3) -> _Cell:
    rng = np.random.default_rng(seed)
    lattice = np.diag(rng.uniform(3.0, 5.0, 3)) + rng.uniform(-0.4, 0.4, (3, 3))
    return _Cell(
        lattice,
        rng.uniform(-1.0, 2.0, (sites, 3)),
        np.array([8, 14, 8][:sites] + [6] * max(0, sites - 3), dtype=np.int64),
    )


def _payload(cell: _Cell) -> bytes:
    return encode_physical_structure(
        cell.lattice, cell.fractional_positions, cell.atomic_numbers
    )


def _case(record_id: str, attempts: int, *, matches: tuple[int, ...] = (), track: str = "t"):
    return {
        "record_id": record_id,
        "track": track,
        "seed": 7,
        "attempts": attempts,
        "cover_protocol": "iid-v1",
        "space_group": "P1",
        "matches": list(matches),
        "shortest_distances": [1.5] * attempts,
        "seconds": {"sample": 0.25},
    }


def _record(record_id: str, *, track: str = "t", seed: int = 1, matches: tuple[int, ...] = ()):
    """A three-attempt record: attempt 1 failed to decode, attempt 2 has no payload."""

    case = _case(record_id, 3, matches=matches, track=track)
    case["shortest_distances"] = [1.5, None, 0.004]
    target = _cell(seed)
    cells = [target, None, _cell(seed + 1)]
    record = csp_case_record(
        case,
        target_payload=_payload(target),
        cells=cells,
        failures=[None, "geometry/ode", "evaluation/coincident-atoms"],
        certified_match=[index in matches for index in range(3)],
        certified_rms={index: 0.0 for index in matches},
    )
    return case, record


def test_structures_round_trip_bit_exactly_through_json() -> None:
    lattice = np.array([[3.1, 0.1, -0.0], [1.0 / 3.0, 4.2, 5e-324], [0.0, 0.1 + 0.2, 5.3]])
    positions = np.array(
        [
            [-0.0, 5e-324, 1.0 / 3.0],
            [0.1 + 0.2, 1.0 - 2.0**-53, 2.5],
            [-1.75, 1e-300, 0.9999999999999999],
        ]
    )
    structure = ExportedStructure(lattice, positions, np.array([1, 118, 8]))
    text = json.dumps(structure.to_json(), sort_keys=True, allow_nan=False)
    back = ExportedStructure.from_json(json.loads(text))
    assert back.same_as(structure)
    assert back.lattice.tobytes() == lattice.tobytes()
    assert back.fractional_positions.tobytes() == positions.tobytes()  # -0.0 kept too
    assert not back.fractional_positions.flags.writeable
    assert back.atomic_numbers.dtype == np.int64

    bad_positions = positions.copy()
    bad_positions[0, 0] = np.nan
    for arguments in (
        (lattice, bad_positions, [1, 2, 3]),  # not finite
        (lattice[::-1], positions, [1, 2, 3]),  # left handed
        (lattice, positions, [0, 2, 3]),
        (lattice, positions, [1, 2, 119]),
        (lattice, positions, [True, False, True]),
        (lattice, positions[:0], []),
        (lattice, positions, [1, 2]),
    ):
        with pytest.raises(DomainError):
            ExportedStructure(arguments[0], arguments[1], np.asarray(arguments[2]))
    fields = structure.to_json()
    for key, value in (
        ("lattice", [[3, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]]),  # a JSON integer
        ("lattice", [[3.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]]),
        ("atomic_numbers", [1.0, 2.0, 3.0]),
        ("atomic_numbers", []),
    ):
        with pytest.raises(DomainError):
            ExportedStructure.from_json({**fields, key: value})


def test_the_target_cell_is_the_certified_payload_itself() -> None:
    cell = _cell(3, sites=3)
    payload = _payload(cell)
    structure = structure_from_payload(payload)
    # The cell is the payload's: wrapped, sorted, and it encodes back to the same record.
    positions = structure.fractional_positions
    assert np.all((positions >= 0.0) & (positions < 1.0))
    keys = [
        (int(number), *map(float, row))
        for number, row in zip(
            structure.atomic_numbers, structure.fractional_positions, strict=True
        )
    ]
    assert keys == sorted(keys)
    assert _payload(_Cell(structure.lattice, structure.fractional_positions,
                          structure.atomic_numbers)) == payload
    assert physical_structure_match(payload, _payload(cell))
    assert physical_structure_rms(payload, _payload(cell)) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(DomainError):
        structure_from_payload(payload.replace(b"site 8", b"site 0"))


def test_case_records_validate_every_attempt() -> None:
    case, record = _record("a", matches=(0,))
    parsed = ExportedCase.from_json({**record, "sources": []})
    assert parsed.key == ("a", "t") and parsed.attempts == 3
    assert parsed.case_sha256 == case_digest(case)
    assert [entry.decoded for entry in parsed.structures] == [True, False, True]
    assert [entry.valid for entry in parsed.structures] == [True, False, False]
    assert [entry.failure for entry in parsed.structures] == [
        None, "geometry/ode", "evaluation/coincident-atoms",
    ]
    assert parsed.structures[1].structure is None
    assert parsed.structures[2].structure is not None
    assert parsed.target.same_as(structure_from_payload(parsed.target_payload))
    # The digest ignores wall-clock time only.
    assert case_digest({**case, "seconds": {"sample": 9.0}}) == case_digest(case)
    assert case_digest({**case, "seed": 8}) != case_digest(case)

    def broken(path: tuple[object, ...], value: object) -> dict[str, object]:
        copy = json.loads(json.dumps({**record, "sources": []}))
        node = copy
        for key in path[:-1]:
            node = node[key]  # type: ignore[index]
        node[path[-1]] = value  # type: ignore[index]
        return copy

    for path, value in (
        (("structures", 1, "valid"), True),  # valid without a structure
        (("structures", 2, "valid"), True),  # valid despite a failure label
        (("structures", 2, "certified_match"), True),  # a match of an invalid attempt
        (("structures", 0, "certified_rms"), None),  # a match without its RMS
        (("structures", 1, "failure"), None),  # undecoded without a stage
        (("structures", 0, "attempt"), 1),
        (("structures", 0, "shortest_distance"), None),
        (("structures", 0, "atomic_numbers"), None),  # half a structure
        (("target", "lattice", 0, 0), 99.0),  # cell differs from its payload
        (("kind",), "other"),
        (("attempts",), 4),
        (("case_sha256",), "0" * 63),
        (("sources",), [{"source_id": "s"}]),
    ):
        with pytest.raises(DomainError):
            ExportedCase.from_json(broken(path, value))
    with pytest.raises(DomainError):
        ExportedCase.from_json({**record})  # no sources
    with pytest.raises(DomainError):
        csp_case_record(
            case, target_payload=_payload(_cell(1)), cells=[None], failures=["x"],
            certified_match=[False], certified_rms={},
        )


def test_writer_and_reader_follow_the_resume_rules(tmp_path: Path) -> None:
    path = tmp_path / "run.structures.jsonl"
    run_header = {"run": "r", "record_ids": ["a", "b", "c"]}
    source = {"source_id": "mp20", "snapshot_id": "test", "source_record_id": "mp-1"}
    writer = StructureExportWriter.create(path, run_header, sources={"a": [source]})
    case_a, record_a = _record("a", matches=(0,))
    case_b, record_b = _record("b", seed=4)
    writer.write(record_a)
    writer.write(record_b)
    header = json.loads(path.read_text().splitlines()[0])
    assert header == export_header(run_header)
    assert header["schema"] == STRUCTURE_EXPORT_SCHEMA and header["conventions"] == CONVENTIONS
    with pytest.raises(FileExistsError):
        StructureExportWriter.create(path, run_header)

    read = read_structure_export(path)
    assert set(read.cases) == {("a", "t"), ("b", "t")}
    assert read.cases[("a", "t")].sources == (source,)
    assert read.cases[("b", "t")].sources == ()
    assert read.ignored_lines == 0 and read.unused_records == 0

    # An interruption tears the next line; the resumed run requires the finished cases.
    with path.open("a") as handle:
        handle.write(json.dumps({**record_b, "sources": []})[:57])
    with pytest.raises(DomainError, match="lacks 1 finished"):
        StructureExportWriter.resume(path, run_header, [case_a, _case("x", 3)])
    with pytest.raises(DomainError, match="another run header"):
        StructureExportWriter.resume(path, {**run_header, "run": "s"}, [case_a])
    with pytest.raises(DomainError, match="cannot read"):
        StructureExportWriter.resume(tmp_path / "absent.jsonl", run_header, [])
    resumed = StructureExportWriter.resume(path, run_header, [case_a, case_b])
    assert path.read_text().endswith("\n")
    case_c, record_c = _record("c", seed=6)
    resumed.write(record_c)
    resumed.write(record_b)  # a recomputation of a case whose progress line was lost
    assert resumed.manifest() == {
        "schema": STRUCTURE_EXPORT_SCHEMA,
        "file": path.name,
        "records_written": 2,
        "finished_cases_verified": 2,
    }
    read = read_structure_export(path)
    assert read.ignored_lines == 1 and read.unused_records == 1
    assert set(read.cases) == {("a", "t"), ("b", "t"), ("c", "t")}
    chosen = read_structure_export(path, cases=[case_b, case_c])
    assert set(chosen.cases) == {("b", "t"), ("c", "t")} and chosen.unused_records == 2
    with pytest.raises(DomainError, match="no record"):
        read_structure_export(path, cases=[_case("x", 3)])
    with pytest.raises(DomainError, match="twice"):
        read_structure_export(path, cases=[case_b, case_b])

    # A recomputation that differs is a different case: only a result's digest can pick.
    other_case, other_record = _record("b", seed=4, matches=(0,))
    resumed.write(other_record)
    with pytest.raises(DomainError, match="conflicting"):
        read_structure_export(path)
    picked = read_structure_export(path, cases=[other_case])
    assert picked.cases[("b", "t")].structures[0].certified_match
    picked = read_structure_export(path, cases=[case_b])
    assert not picked.cases[("b", "t")].structures[0].certified_match
    with pytest.raises(DomainError):
        resumed.write({**record_c, "attempts": 2})  # every written line is validated


@pytest.fixture
def csp(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import csp_evaluation_v7

    return csp_evaluation_v7


def _strip(case):  # type: ignore[no-untyped-def]
    return {key: value for key, value in case.items() if key != "seconds"}


@pytest.mark.ml
def test_the_harness_exports_what_it_measured(csp, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    from test_csp_evaluation_v7 import _stored_target, _tiny_generator

    from crystalatlas.errors import InvariantViolation
    from crystalatlas.learned import LearnedCrystalGenerator
    from crystalatlas.pipeline import GenerationMode, GenerationRequest

    generator = _tiny_generator()
    stored = _stored_target(csp, generator)
    candidates, seed = 6, 29
    request = GenerationRequest(
        mode=GenerationMode.CSP, composition=stored.composition, samples=candidates, seed=seed
    )
    traces = generator.sample(request)
    valid = [index for index, trace in enumerate(traces) if trace.succeeded]
    assert len(valid) >= 3
    hit = valid[-1]
    physical = traces[hit].sample.physical_primitive
    target = replace(
        stored,
        cover=traces[hit].sample.cover_sample.cover,
        payload=encode_physical_structure(
            physical.lattice, physical.fractional_positions, physical.atomic_numbers
        ),
        primitive_atoms=len(physical.atomic_numbers),
    )
    options = dict(track="reduced-formula", candidates=candidates, seed=seed,
                   cover_protocol="iid-v1", select_map=False)
    records: list[dict[str, object]] = []
    case = csp.evaluate_case(generator, target, export=records.append, **options)
    # Opt-in only: without the sink the case is the same measurement.
    assert _strip(csp.evaluate_case(generator, target, **options)) == _strip(case)
    assert len(records) == 1
    exported = ExportedCase.from_json({**records[0], "sources": []})
    assert exported.case_sha256 == case_digest(case)
    assert (exported.record_id, exported.track, exported.seed) == (
        target.record_id, "reduced-formula", seed,
    )
    assert exported.cover_protocol == "iid-v1" and exported.attempts == candidates
    assert exported.target_payload == target.payload
    assert exported.target.same_as(structure_from_payload(target.payload))
    for trace, entry in zip(traces, exported.structures, strict=True):
        assert entry.decoded == trace.succeeded
        if trace.succeeded:
            cell = trace.sample.physical_primitive
            assert entry.structure is not None
            assert entry.structure.lattice.tobytes() == np.asarray(cell.lattice).tobytes()
            assert entry.structure.fractional_positions.tobytes() == np.asarray(
                cell.fractional_positions
            ).tobytes()
            assert entry.structure.atomic_numbers.tolist() == list(cell.atomic_numbers)
        else:
            assert entry.failure == trace.failed_stage
    assert sum(entry.valid for entry in exported.structures) == case["valid"]
    assert [entry.attempt for entry in exported.structures if entry.certified_match] == case[
        "matches"
    ]
    assert hit in case["matches"]
    rms = [
        entry.certified_rms for entry in exported.structures if entry.certified_rms is not None
    ]
    assert min(rms) == case["best_rms"]
    assert exported.structures[0].certified_rms == case["first"]["rms"]
    assert [entry.shortest_distance for entry in exported.structures] == case[
        "shortest_distances"
    ]

    # A decoded attempt without a payload keeps its cell and its evaluation label.
    victim = next(
        index for index in valid
        if index != hit and len(traces[index].sample.physical_primitive.atomic_numbers) >= 2
    )
    cell = traces[victim].sample.physical_primitive
    collapsed = np.array(cell.fractional_positions)
    collapsed[1] = collapsed[0] + np.array([1.0e-7, 0.0, 0.0])
    staged = list(traces)
    staged[victim] = replace(
        traces[victim],
        sample=replace(
            traces[victim].sample,
            physical_primitive=replace(cell, fractional_positions=collapsed),
        ),
    )
    records.clear()
    with monkeypatch.context() as patch:
        patch.setattr(LearnedCrystalGenerator, "sample", lambda self, request: tuple(staged))
        collided = csp.evaluate_case(generator, target, export=records.append, **options)
    entry = ExportedCase.from_json({**records[0], "sources": []}).structures[victim]
    assert entry.decoded and not entry.valid and not entry.certified_match
    assert entry.failure == "evaluation/coincident-atoms"
    assert entry.structure is not None
    assert entry.structure.fractional_positions.tobytes() == collapsed.tobytes()
    assert collided["failed_stages"]["evaluation/coincident-atoms"] == 1

    # A refused request: every attempt is an undecoded miss labelled "request".
    def refused(self, request):  # type: ignore[no-untyped-def]
        raise InvariantViolation("no formula-unit multiplier has an arithmetic cover")

    records.clear()
    with monkeypatch.context() as patch:
        patch.setattr(LearnedCrystalGenerator, "sample", refused)
        missed = csp.evaluate_case(generator, target, export=records.append, **options)
    exported = ExportedCase.from_json({**records[0], "sources": []})
    assert missed["request_error"] and exported.case_sha256 == case_digest(missed)
    assert all(
        not entry.decoded and entry.failure == "request" and entry.structure is None
        for entry in exported.structures
    )


@pytest.mark.ml
def test_a_resumed_run_exports_each_case_once_before_reporting_it(  # type: ignore[no-untyped-def]
    csp, tmp_path: Path
) -> None:
    from test_csp_evaluation_v7 import _stored_target, _tiny_generator

    generator = _tiny_generator()
    targets = (_stored_target(csp, generator, "mp-a"), _stored_target(csp, generator, "mp-b"))
    path = tmp_path / "smoke.structures.jsonl"
    run_header = {"protocol": "unit-test", "record_ids": ["mp-a", "mp-b"]}
    writer = StructureExportWriter.create(path, run_header)
    events: list[tuple[str, str, str]] = []

    def export(record):  # type: ignore[no-untyped-def]
        events.append(("export", str(record["record_id"]), str(record["track"])))
        writer.write(record)

    def report(case):  # type: ignore[no-untyped-def]
        events.append(("case", str(case["record_id"]), str(case["track"])))

    first = csp.evaluate_csp(
        generator, targets, candidates=3, seed=11, likelihood_steps=2, on_case=report,
        cover_protocol="iid-v1", export=export,
    )
    keys = [(case["record_id"], case["track"]) for case in first["cases"]]
    assert events == [(kind, *key) for key in keys for kind in ("export", "case")]
    read = read_structure_export(path, cases=first["cases"])
    assert set(read.cases) == set(keys) and read.unused_records == 0
    for case in first["cases"]:
        exported = read.cases[(case["record_id"], case["track"])]
        assert [e.attempt for e in exported.structures if e.certified_match] == case["matches"]

    # Resume with three finished cases: only the fourth is computed and exported.
    done = {
        key: json.loads(json.dumps(case))
        for key, case in zip(keys, first["cases"], strict=True)
    }
    del done[keys[-1]]
    resumed = StructureExportWriter.resume(path, run_header, done.values())
    events.clear()

    def export_again(record):  # type: ignore[no-untyped-def]
        events.append(("export", str(record["record_id"]), str(record["track"])))
        resumed.write(record)

    second = csp.evaluate_csp(
        generator, targets, candidates=3, seed=11, likelihood_steps=2, done=done,
        cover_protocol="iid-v1", export=export_again,
    )
    assert events == [("export", *keys[-1])]
    assert [_strip(case) for case in second["cases"]] == [
        _strip(case) for case in first["cases"]
    ]
    read = read_structure_export(path, cases=second["cases"])
    assert read.unused_records == 1  # the recomputed fourth case, identical to the first
    assert read_structure_export(path).unused_records == 1

    # End to end with the pymatgen interpreter when one is configured.
    interpreter = os.environ.get("CRYSTALATLAS_PYMATGEN_PYTHON")
    if not interpreter:
        return
    output = tmp_path / "scores.json"
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    completed = subprocess.run(
        [interpreter, str(SCRIPTS / "score_benchmark_pymatgen_v7.py"), "csp",
         "--structures", str(path), "--output", str(output), "--fit",
         "--recompute-certified", "--certified-mirror"],
        env=environment, capture_output=True, text=True, timeout=600, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    scores = json.loads(output.read_text())
    assert set(scores["tracks"]) == {"reduced-formula", "primitive-count"}
    for track, summary in scores["tracks"].items():
        assert summary["population"] == summary["cases_present"] == 2, track
        assert summary["attempt_counts"]["attempts"] == 6
        # The certified decisions recomputed in the other environment are the recorded ones.
        assert summary["certified_recorded_vs_recomputed_disagreements"] == 0
        certified = summary["metrics"]["harness"]["certified"]
        recorded = [case for case in first["cases"] if case["track"] == track]
        assert certified["at_1"]["matches"] == sum(case["first"]["match"] for case in recorded)
        assert certified["at_3"]["matches"] == sum(case["match_count"] > 0 for case in recorded)
