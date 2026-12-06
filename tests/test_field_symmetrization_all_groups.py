"""Exact equivariance of the ``reynolds-v1`` field in every space-group type (review C3).

Tests 1-3 of ``test_field_symmetrization.py`` on the general-position orbit of each
of the 230 pinned settings, which every normalizer element keeps, so the cover's
linear quotient is the setting's whole ``N / (G T)``:

* ``normalizer-v3`` (proper and improper classes) on all 230 types;
* ``normalizer-v2`` on the 43 Sohncke types that are not enantiomorphic, the only
  ones where it averages over a smaller group than ``normalizer-v3``.

The field is a randomly initialized float64 field on the primitive expansion
(``primitive-v2``, at most 48 atoms).  Each case checks, for every normalizer map
and the whole residual group or 32 uniform draws of it, ``||v_bar(t, gamma q) -
D_gamma v_bar(t, q)|| / ||v_bar(t, q)|| < 1e-12``; the fixed subspace at a fixed point
of every class with one; and that the unaveraged field is exact on the
translations.  The exact crystallography costs about two seconds per type on a
laptop CPU, so the parameter ids carry a shard: run the six shards one at a time,

    pytest tests/test_field_symmetrization_all_groups.py -k shard0   # ... shard5

and pass ``--junitxml`` to keep each case's report (``record_property``).
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable

import pytest

pytest.importorskip("torch")

from test_field_symmetrization import BOUND, equivariance_report  # noqa: E402
from test_normalizer import ENANTIOMORPHIC_PAIRS, SOHNCKE  # noqa: E402

pytestmark = pytest.mark.ml

SHARDS = 6
INDEX_TWO = sorted(SOHNCKE - set(itertools.chain.from_iterable(ENANTIOMORPHIC_PAIRS)))
CASES = [(number, "normalizer-v3") for number in range(1, 231)] + [
    (number, "normalizer-v2") for number in INDEX_TWO
]


def test_the_case_list_covers_every_type_and_the_index_two_sohncke_types() -> None:
    assert len(INDEX_TWO) == 43
    assert {number for number, _ in CASES} == set(range(1, 231))
    assert len(CASES) == 273


@pytest.mark.parametrize(
    ("number", "gauge"),
    CASES,
    ids=[f"shard{number % SHARDS}-{number:03d}-{gauge}" for number, gauge in CASES],
)
def test_reynolds_field_is_exactly_equivariant_in_every_setting(
    number: int, gauge: str, record_property: Callable[[str, object], None]
) -> None:
    report = equivariance_report(number, gauge, cell="primitive-v2", cap=32)
    record_property("report", json.dumps(report, sort_keys=True))
    assert report["averaged_violation"] < BOUND, report
    assert report["averaged_fixed_defect"] < BOUND, report
    assert report["base_violation_in_h"] < BOUND, report
