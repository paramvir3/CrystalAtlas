"""Opt-in ``sample_given_covers`` (review 2026-11-20, M6): chosen covers, kept streams."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_mixed_sampler import _assert_same_traces, _request  # noqa: E402
from test_padded_batching import mixed_model  # noqa: E402,F401 - pytest fixture

from crystalatlas.composition import Composition  # noqa: E402
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.learned import LearnedCrystalGenerator  # noqa: E402

pytestmark = pytest.mark.ml


def _drawn_covers(generator, request):  # type: ignore[no-untyped-def]
    """The cover records :meth:`sample` draws, replayed from their own streams."""

    device, _ = generator._device_dtype()
    covers = []
    for child in np.random.SeedSequence(request.seed).spawn(request.samples):
        seeds = child.generate_state(4, dtype=np.uint64)
        covers.append(
            generator._cover_sampler.sample(
                request.composition,
                generator=generator._torch_generator(int(seeds[2]), device),
                device=device,
                primitive_atom_count=request.primitive_atom_count,
            )
        )
    return tuple(covers)


@pytest.mark.parametrize("sampler", ("bucket-v1", "mixed-v1"))
def test_the_sampled_covers_reproduce_sample_exactly(mixed_model, sampler: str) -> None:  # noqa: F811
    generator = LearnedCrystalGenerator(
        mixed_model, allow_untrained=True, geometry_sampler=sampler
    )
    request = _request()
    reference = generator.sample(request)
    covers = _drawn_covers(generator, request)
    for trace, cover in zip(reference, covers, strict=True):
        if trace.succeeded:
            assert trace.sample.cover_sample == cover
    _assert_same_traces(
        mixed_model, generator.sample_given_covers(request, covers), reference, 0.0
    )


@pytest.mark.parametrize("sampler", ("bucket-v1", "mixed-v1"))
def test_every_attempt_takes_its_given_cover_and_keeps_its_seed(  # noqa: F811
    mixed_model, sampler: str  # noqa: F811
) -> None:
    generator = LearnedCrystalGenerator(
        mixed_model, allow_untrained=True, geometry_sampler=sampler
    )
    request = _request()
    covers = _drawn_covers(generator, request)
    reference = generator.sample(request)
    chosen = (covers[-1],) * request.samples
    traces = generator.sample_given_covers(request, chosen)
    assert [trace.sample_index for trace in traces] == list(range(request.samples))
    assert [trace.seed for trace in traces] == [trace.seed for trace in reference]
    assert any(trace.succeeded for trace in traces)
    for trace in traces:
        if trace.succeeded:
            assert trace.sample.cover_sample == chosen[0]


def test_requests_the_given_covers_cannot_serve_are_refused(mixed_model) -> None:  # noqa: F811
    generator = LearnedCrystalGenerator(mixed_model, allow_untrained=True)
    request = _request(samples=3)
    covers = _drawn_covers(generator, request)
    with pytest.raises(DomainError, match="one cover sample per attempt"):
        generator.sample_given_covers(request, covers[:2])
    with pytest.raises(DomainError, match="primitive-count"):
        generator.sample_given_covers(replace(request, primitive_atom_count=37), covers)
    other = replace(request, composition=Composition.from_counts({6: 1, 8: 2}))
    with pytest.raises(DomainError, match="composition"):
        generator.sample_given_covers(other, covers)
    with pytest.raises(TypeError, match="NeuralCoverSample"):
        generator.sample_given_covers(request, tuple(item.cover for item in covers))


@pytest.mark.parametrize("sampler", ("bucket-v1", "mixed-v1"))
def test_conditioned_covers_reproduce_the_conditioned_sample(mixed_model, sampler: str) -> None:  # noqa: F811
    generator = LearnedCrystalGenerator(
        mixed_model, allow_untrained=True, geometry_sampler=sampler
    )
    request = replace(_request(), primitive_atom_count=2)
    reference = generator.sample(request)
    covers = _drawn_covers(generator, request)
    assert all(generator._meets_primitive_count(item.cover, 2) for item in covers)
    _assert_same_traces(
        mixed_model, generator.sample_given_covers(request, covers), reference, 0.0
    )
