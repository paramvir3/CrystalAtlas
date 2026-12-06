"""Phase A primitive-count measurement script (review 2026-11-20, M6): class labels."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "artifacts/peer_review_2026-11-20/phase_a/csp_protocol_track.py"
)


@pytest.fixture(scope="module")
def script():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("phase_a_csp_protocol_track", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.ml
def test_class_labels_rank_and_flag_every_cover(script) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("torch")
    from test_cover_exact_search import _sampler

    from crystalatlas.composition import Composition
    from crystalatlas.nn.cover_search import class_key

    sampler = _sampler()
    composition = Composition(((8, 2), (14, 1)))
    covers = [item.cover for item in list(sampler.covers_by_probability(composition))[:8]]
    target_key = class_key(sampler, covers[0])
    other_key = class_key(sampler, covers[-1])
    key_rank = {target_key: 1, other_key: 2}
    ranks, in_target = script.class_labels(sampler, covers, target_key, key_rank)
    for cover, rank, flag in zip(covers, ranks, in_target, strict=True):
        key = class_key(sampler, cover)
        assert flag == (key == target_key)
        assert rank == key_rank.get(key, 0)
    assert in_target[0] and ranks[0] == 1


def test_the_report_is_the_reduced_formula_rule(script) -> None:  # type: ignore[no-untyped-def]
    import csp_allocation

    assert script.report is csp_allocation.report
    assert (script.K, script.PROTOCOL_SEED, script.REPLICATES) == (20, 20261530, 3)
