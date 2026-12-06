"""Phase C run-2 phase-flip script (review 2026-11-20, M3): the time-shift wrapper and rules.

The wrapper reads the geometry field at ``t + shift`` without touching the sampler.  It must
shift every field call exactly once in both samplers (``forward`` calls ``forward_packed``,
``forward_padded`` calls ``_forward_padded``; only the two entry points are wrapped), change
nothing at shift zero, and leave the field as it was afterwards.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_mixed_sampler import _assert_same_traces, _request  # noqa: E402
from test_padded_batching import mixed_model  # noqa: E402,F401 - pytest fixture

from crystalatlas.learned import LearnedCrystalGenerator  # noqa: E402

pytestmark = pytest.mark.ml

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "artifacts/peer_review_2026-11-20/phase_c/m3_run2_phase_flip.py"
)


@pytest.fixture(scope="module")
def script():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("phase_c_m3_run2", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _inner_times(field, sampler: str, run):  # type: ignore[no-untyped-def]
    """Every time the inner field implementation sees while ``run()`` samples."""

    name = "_forward_padded" if sampler == "mixed-v1" else "forward_packed"
    original = getattr(field, name)
    seen: list[float] = []

    def spy(*args, **kwargs):  # type: ignore[no-untyped-def]
        time_value = args[1] if name == "_forward_padded" else args[0]
        seen.extend(torch.as_tensor(time_value).reshape(-1).double().tolist())
        return original(*args, **kwargs)

    object.__setattr__(field, name, spy)
    try:
        traces = run()
    finally:
        object.__delattr__(field, name)
    return traces, seen


@pytest.mark.parametrize("sampler", ("bucket-v1", "mixed-v1"))
def test_the_shift_applies_once_and_only_inside_the_context(  # noqa: F811
    script, mixed_model, sampler: str  # type: ignore[no-untyped-def]  # noqa: F811
) -> None:
    generator = LearnedCrystalGenerator(
        mixed_model, allow_untrained=True, geometry_sampler=sampler
    )
    field = mixed_model.geometry_field
    reference, times = _inner_times(field, sampler, lambda: generator.sample(_request()))
    calls = [0]
    with script.field_time_shift(mixed_model, 0.0, calls):
        same = generator.sample(_request())
    assert calls == [0]
    _assert_same_traces(mixed_model, same, reference, 0.0)

    def shifted_run():  # type: ignore[no-untyped-def]
        with script.field_time_shift(mixed_model, script.SHIFT, calls):
            return generator.sample(_request())

    shifted, shifted_times = _inner_times(field, sampler, shifted_run)
    assert calls[0] > 0
    assert len(shifted_times) == len(times)
    np.testing.assert_allclose(
        np.asarray(shifted_times), np.asarray(times) + script.SHIFT, rtol=0, atol=1e-6
    )
    moved = False
    for trace, base in zip(shifted, reference, strict=True):
        if trace.succeeded and base.succeeded:
            assert trace.sample.cover_sample == base.sample.cover_sample
            moved |= not np.allclose(
                trace.sample.geometry.lattice_latent, base.sample.geometry.lattice_latent
            )
    assert moved
    assert "forward" not in vars(field) and "forward_padded" not in vars(field)
    after = generator.sample(_request())
    _assert_same_traces(mixed_model, after, reference, 0.0)


def _row(rho: float, spike: float, d64: float, d256: float) -> dict:  # type: ignore[type-arg]
    return {
        "record_id": "r",
        "attempt": 0,
        "stages": {"64": None, "65": None, "66": None},
        "latent_64_65": rho,
        "latent_65_66": 1.0,
        "latent_63_65": spike * rho,
        "D_64": d64,
        "D_256": d256,
        "error_to_256": {"63": 1.0, "64": 2.0, "65": 1.0, "66": 1.0},
        "cartesian_64_256": 0.1,
        "cartesian_65_256": 0.05,
    }


def test_the_decision_rule_and_the_replay_gate(script) -> None:  # type: ignore[no-untyped-def]
    aliased = script.summarize([_row(3.0, 0.5, 2.0, 0.1) for _ in range(5)])
    assert aliased["decision"] == "aliasing"
    assert aliased["phase_flip_ratio_D64_over_D256"]["median"] == pytest.approx(20.0)
    assert aliased["spike_S_63_65_over_64_65"]["median"] == pytest.approx(0.5)
    smooth = script.summarize([_row(1.1, 2.1, 0.2, 0.1) for _ in range(5)])
    assert smooth["decision"] == "no aliasing"
    middle = script.summarize([_row(1.1, 2.1, 0.5, 0.1) for _ in range(5)])
    assert middle["decision"] == "inconclusive"
    rows = [_row(3.0, 0.5, 2.0, 0.1)]
    stored = {"checkpoint_sha256": "x", "g2": [dict(rows[0])]}
    assert script.replay_gate(rows, stored)["passed"] is True
    stored["g2"][0]["latent_64_65"] = 3.0 * (1.0 + 1e-5)
    gate = script.replay_gate(rows, stored)
    assert gate["passed"] is False and gate["failure_count"] == 1
    assert script.replay_gate(rows, None)["passed"] is None
