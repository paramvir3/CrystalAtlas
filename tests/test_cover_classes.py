"""Exact normalizer classes of cover tables (review 2026-11-20, C1)."""

from __future__ import annotations

import pytest

from crystalatlas.composition import Composition
from crystalatlas.cover import canonical_rows
from crystalatlas.cover_classes import (
    canonical_table,
    cover_table,
    cover_with_table,
    equivalent_covers,
    equivalent_tables,
    row_permutations,
    table_from_orbits,
)
from crystalatlas.errors import DomainError
from crystalatlas.full_catalogue import build_space_group_setting
from crystalatlas.geometry import ContinuousCover, OrbitType


@pytest.fixture(scope="module")
def settings():  # type: ignore[no-untyped-def]
    return {number: build_space_group_setting(number) for number in (1, 2, 47, 198, 221, 225)}


def test_rock_salt_labels_form_one_class(settings) -> None:  # type: ignore[no-untyped-def]
    fm3m = settings[225]
    stored = table_from_orbits(fm3m, (("4a", 11), ("4b", 17)))
    swapped = table_from_orbits(fm3m, (("4b", 11), ("4a", 17)))
    assert equivalent_tables(fm3m, stored) == tuple(sorted((stored, swapped)))
    canonical = canonical_table(fm3m, stored)
    assert canonical == canonical_table(fm3m, swapped) == min(stored, swapped)


def test_general_position_tables_are_their_own_class(settings) -> None:  # type: ignore[no-untyped-def]
    fm3m = settings[225]
    general = canonical_rows(fm3m)[-1].label
    table = table_from_orbits(fm3m, ((general, 6), (general, 6)))
    assert equivalent_tables(fm3m, table) == (table,)


def test_p1_has_no_finite_row_action(settings) -> None:  # type: ignore[no-untyped-def]
    assert row_permutations(settings[1]) == ((0,),)


@pytest.mark.parametrize("number", (2, 47, 221, 225))
def test_row_actions_form_a_group_preserving_row_type(settings, number) -> None:  # type: ignore[no-untyped-def]
    setting = settings[number]
    specs = canonical_rows(setting)
    actions = set(row_permutations(setting))
    assert tuple(range(len(specs))) in actions
    for first in actions:
        for second in actions:
            assert tuple(first[i] for i in second) in actions
        for source, target in enumerate(first):
            assert specs[source].multiplicity == specs[target].multiplicity
            assert specs[source].free_dimension == specs[target].free_dimension


def test_inversion_centres_of_p_minus_one_are_one_class(settings) -> None:  # type: ignore[no-untyped-def]
    p1bar = settings[2]
    fixed = [spec.label for spec in canonical_rows(p1bar) if spec.free_dimension == 0]
    assert len(fixed) == 8
    table = table_from_orbits(p1bar, ((fixed[0], 8),))
    assert len(equivalent_tables(p1bar, table)) == 8


def test_improper_classes_contain_the_proper_ones(settings) -> None:  # type: ignore[no-untyped-def]
    p213 = settings[198]
    proper = set(row_permutations(p213))
    racemic = set(row_permutations(p213, improper=True))
    assert proper <= racemic


def test_cover_round_trip_and_class_order(settings) -> None:  # type: ignore[no-untyped-def]
    fm3m = settings[225]
    salt = Composition(((11, 1), (17, 1)))
    cover = ContinuousCover(4, fm3m.key, salt, (OrbitType("4b", 11), OrbitType("4a", 17)))
    table = cover_table(fm3m, cover)
    rebuilt = cover_with_table(cover, fm3m, table)
    assert cover_table(fm3m, rebuilt) == table
    members = equivalent_covers(fm3m, cover)
    assert len(members) == 2
    assert cover_table(fm3m, members[0]) == canonical_table(fm3m, table)
    with pytest.raises(DomainError):
        cover_table(settings[221], cover)
