"""The generic hidden translation index is memoized by the species pattern (2026-11-29).

A hidden translation ``t`` maps the coloured motif ``{(x, s)}`` onto itself: ``{(x + t, s)} =
{(x, s)}``.  A bijection of the species labels leaves that equation unchanged, and the generic
parameters of :func:`generic_hidden_translation_index` depend only on each orbit's row slot, in
the cover's orbit order.  The index is therefore a function of the setting, the multiplier and
the orbit sequence with each species replaced by the rank of its first appearance, and caching
it under that key is exact.  The CSP benchmark's cover search tests about 220 tables per
primitive-count case at about 0.1 s each; tables of one prototype recur across compositions.

Checked here: the invariance on tables whose index is 2 (a body-centred fixed-point pair of one
species) and 1 (the same rows with two species, which the centring would swap); a relabelled
table is answered from the cache without decoding again; distinct patterns are distinct keys;
the key carries the catalogue fingerprint and the attempt count; a failure is not cached.
"""

from __future__ import annotations

import pytest

from crystalatlas import cover_legality
from crystalatlas.catalogue import MINIMAL_CATALOGUE
from crystalatlas.composition import Composition
from crystalatlas.cover_legality import generic_hidden_translation_index
from crystalatlas.errors import InvariantViolation
from crystalatlas.geometry import ContinuousCover, OrbitType


def _cover(first: int, second: int) -> ContinuousCover:
    """Orbits ``1a`` and ``1h`` of P-1, one atom each, holding ``first`` and ``second``."""

    if first == second:
        return ContinuousCover(2, "P-1", Composition.from_counts({first: 1}),
                               (OrbitType("1a", first), OrbitType("1h", second)))
    return ContinuousCover(1, "P-1", Composition.from_counts({first: 1, second: 1}),
                           (OrbitType("1a", first), OrbitType("1h", second)))


@pytest.fixture(autouse=True)
def empty_cache():  # type: ignore[no-untyped-def]
    cover_legality._HIDDEN_INDEX_CACHE.clear()
    yield
    cover_legality._HIDDEN_INDEX_CACHE.clear()


def _uncached(cover: ContinuousCover) -> int:
    cover_legality._HIDDEN_INDEX_CACHE.clear()
    return generic_hidden_translation_index(cover, MINIMAL_CATALOGUE)


def test_the_index_depends_on_the_species_pattern_not_the_elements() -> None:
    assert _uncached(_cover(8, 8)) == 2  # one species on 1a and 1h: body centring is hidden
    assert _uncached(_cover(14, 14)) == 2
    assert _uncached(_cover(8, 14)) == 1  # two species: the centring would swap them
    assert _uncached(_cover(14, 8)) == 1


def test_a_relabelled_table_is_answered_without_decoding_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crystalatlas import decoder

    calls = []
    original = decoder.ExactCrystalDecoder.decode

    def counted(self, scaffold, metric):  # type: ignore[no-untyped-def]
        calls.append(scaffold)
        return original(self, scaffold, metric)

    monkeypatch.setattr(decoder.ExactCrystalDecoder, "decode", counted)
    assert generic_hidden_translation_index(_cover(8, 8), MINIMAL_CATALOGUE) == 2
    decoded = len(calls)
    assert decoded >= 1
    assert generic_hidden_translation_index(_cover(14, 14), MINIMAL_CATALOGUE) == 2
    assert len(calls) == decoded  # same pattern: from the cache
    assert generic_hidden_translation_index(_cover(8, 14), MINIMAL_CATALOGUE) == 1
    assert len(calls) > decoded  # another pattern: decoded
    assert len(cover_legality._HIDDEN_INDEX_CACHE) == 2
    keys = list(cover_legality._HIDDEN_INDEX_CACHE)
    assert all(key[0] == MINIMAL_CATALOGUE.fingerprint and key[1] == 3 for key in keys)
    generic_hidden_translation_index(_cover(8, 8), MINIMAL_CATALOGUE, attempts=2)
    assert len(cover_legality._HIDDEN_INDEX_CACHE) == 3  # the attempt count is in the key


def test_a_failure_is_raised_every_time_and_never_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crystalatlas import decoder

    def failing(self, scaffold, metric):  # type: ignore[no-untyped-def]
        raise InvariantViolation("staged")

    monkeypatch.setattr(decoder.ExactCrystalDecoder, "decode", failing)
    for _ in range(2):
        with pytest.raises(InvariantViolation, match="no generic parameter"):
            generic_hidden_translation_index(_cover(8, 8), MINIMAL_CATALOGUE)
    assert not cover_legality._HIDDEN_INDEX_CACHE
