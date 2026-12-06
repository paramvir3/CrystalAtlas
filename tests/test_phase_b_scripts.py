"""Phase B scorer and report (review 2026-11-20): exact class NLL, effects, gate, rule."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

PHASE_B = Path(__file__).resolve().parents[1] / "artifacts/peer_review_2026-11-20/phase_b"


def _module(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(f"phase_b_{name}", PHASE_B / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.ml
@pytest.mark.parametrize("factorization", ("nu-first-v1", "group-first-v1"))
def test_the_class_score_is_the_exact_class_mass(factorization: str) -> None:
    pytest.importorskip("torch")
    import test_cover_exact_search as exact

    from crystalatlas.composition import Composition
    from crystalatlas.nn.cover_search import class_key

    scorer = _module("class_nll")
    sampler = exact._sampler()
    if factorization == "group-first-v1":
        import test_cover_group_first as group_first

        sampler = group_first._sampler()  # type: ignore[attr-defined]
    composition = Composition(((8, 2), (14, 1)))
    ranked = list(sampler.covers_by_probability(composition))
    masses: dict[object, float] = {}
    for item in ranked:
        key = class_key(sampler, item.cover)
        masses[key] = masses.get(key, 0.0) + math.exp(item.log_probability)
    for item in ranked[:12]:
        entry = scorer.score_record(sampler, composition, item.cover)
        assert entry["class_log_mass"] == pytest.approx(
            math.log(masses[class_key(sampler, item.cover)]), abs=1e-5
        )
        assert entry["table_log_probability"] <= entry["class_log_mass"] + 1e-12
        assert entry["head"] + entry["rows_class"] == pytest.approx(entry["class_log_mass"])
        factors = entry["factors"]
        assert entry["head"] == pytest.approx(
            factors["nu"] + factors["group"] + factors["multiplier"]
        )


def _write_run(root: Path, name: str, values: list[float], own: float) -> None:
    run = root / name
    run.mkdir(parents=True)
    history = [{"phase_epoch": 1 + i // 2, "weights": ("raw", "ema")[i % 2],
                "cover_nll": value, "epoch": 1 + i // 2} for i, value in enumerate(values)]
    (run / "selection-cover.json").write_text(json.dumps(
        {"history": history, "selected": {"cover_nll": min(values)}}))
    (run / "after-cover-evaluation.json").write_text(json.dumps(
        {"validation": {"cover_nll": own}}))


def test_the_gate_demands_a_bit_identical_history(tmp_path: Path) -> None:
    report = _module("phase_b_report")
    _write_run(tmp_path, "new", [9.1, 9.2, 8.5], 0.0)
    _write_run(tmp_path, "old", [9.1, 9.2, 8.5], 0.0)
    _write_run(tmp_path, "off", [9.1, 9.2, 8.500000000000002], 0.0)
    assert report.gate(tmp_path / "new", tmp_path / "old")[0]
    ok, message = report.gate(tmp_path / "off", tmp_path / "old")
    assert not ok and "evaluation 2" in message


def test_effects_and_verdicts_follow_the_registered_contrasts(tmp_path: Path) -> None:
    report = _module("phase_b_report")
    # Two test records; class NLL by arm (the same at every seed): record a gains 0.4 from
    # canonical labels and 0.2 from group-first, record b gains 0.2 and 0.0.
    nll = {"a": {"A00": 3.0, "A01": 2.8, "A10": 2.6, "A11": 2.4},
           "b": {"A00": 5.0, "A01": 5.0, "A10": 4.8, "A11": 4.8}}
    for arm in report.ARMS:
        for seed in report.SEEDS:
            entries = [{"record_id": rid, "partition": "test",
                        "class_log_mass": -values[arm], "head": -1.0,
                        "rows_class": 1.0 - values[arm], "table_log_probability": -9.0}
                       for rid, values in nll.items()]
            (tmp_path / f"{arm}_s{seed}_class_nll.json").write_text(
                json.dumps({"entries": entries}))
    scores = report.load_scores(tmp_path)
    result = report.effects(scores, "test", "class_log_mass")
    assert result["C1"]["mean"] == pytest.approx(0.3)  # (0.4 + 0.2) / 2
    assert result["C2"]["mean"] == pytest.approx(0.1)  # (0.2 + 0.0) / 2
    assert result["interaction"]["mean"] == pytest.approx(0.0)
    assert result["C1"]["se"] == pytest.approx(statistics_stdev([0.4, 0.2]) / math.sqrt(2))
    assert report.verdict({"mean": 0.30, "se": 0.10}, 0.05) == "S"
    assert report.verdict({"mean": 0.04, "se": 0.01}, 0.05) == "W"
    assert report.verdict({"mean": 0.15, "se": 0.10}, 0.05) == "N"
    assert report.verdict({"mean": -0.30, "se": 0.10}, 0.05) == "H"


def statistics_stdev(values: list[float]) -> float:
    import statistics

    return statistics.stdev(values)
