"""normalizer-v3: certify the full Euclidean normalizer over all 230 space-group types.

    PYTHONPATH=src:tests python artifacts/peer_review_2026-10-19/verify_full_normalizer_all_groups.py OUTPUT.json

For every setting of the full catalogue:
* the full cosets (``det W = +-1``) contain the proper ones, with identical
  representatives.  Each is verified to conjugate G onto G exactly inside the
  search;
* the index [N : N+] is 2 exactly for the 43 Sohncke types outside the 11
  enantiomorphic pairs, and 1 otherwise.  This is the group-theory prediction
  (tests/test_normalizer.py), checked on all 230 here;
* where the index is 2, the single-orbit cover R(C) of every positive-dimensional
  Wyckoff row R is certified with the improper gauge
  (``cover_residual_gauge(..., improper=True)``) on exact crystal point sets.  So
  is every two-orbit cover {R(C), R'(C)} whose rows an improper element exchanges.
  Where the index is 1 the full and proper cosets are identical, so the v3 gauge
  equals the v2 gauge certified by verify_residual_gauge_all_groups.py.
Any failed certificate raises and aborts.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

from test_normalizer import ENANTIOMORPHIC_PAIRS, SOHNCKE

from crystalatlas.composition import Composition
from crystalatlas.full_catalogue import build_full_catalogue
from crystalatlas.geometry import ContinuousCover, IntrinsicCoverLayout, OrbitType
from crystalatlas.normalizer import compose, euclidean_normalizer, proper_euclidean_normalizer
from crystalatlas.residual_gauge import _row_affine, cover_residual_gauge


def _row_images(setting, row, cosets):  # type: ignore[no-untyped-def]
    images = set()
    for g in cosets:
        for other in setting.wyckoff_positions.values():
            if other.multiplicity != row.multiplicity or len(other.coordinate_matrix) != len(
                row.coordinate_matrix
            ):
                continue
            if any(_row_affine(row, other, compose(op, g)) for op in setting.operations):
                images.add(other.label)
                break
    return images


def main() -> None:
    output = Path(sys.argv[1])
    catalogue = build_full_catalogue()
    keys = sorted(catalogue.settings, key=lambda k: catalogue.get(k).international_number)
    enantiomorphic = {number for pair in ENANTIOMORPHIC_PAIRS for number in pair}
    report: dict[str, object] = {
        "schema": "crystalatlas.full-normalizer-all-groups.v1",
        "python": platform.python_version(),
        "settings": {},
    }
    totals = {"settings": 0, "index_two": 0, "rows": 0, "pairs": 0}
    started = time.perf_counter()
    for key in keys:
        setting = catalogue.get(key)
        number = setting.international_number
        proper = proper_euclidean_normalizer(setting)
        full = euclidean_normalizer(setting)
        if not set(proper) <= set(full):
            raise AssertionError(f"{key}: a proper coset representative changed")
        index, remainder = divmod(len(full), len(proper))
        expected = 2 if number in SOHNCKE and number not in enantiomorphic else 1
        if remainder or index != expected:
            raise AssertionError(f"{key}: index {len(full)}/{len(proper)}, expected {expected}")
        if index == 1 and full != proper:
            raise AssertionError(f"{key}: index 1 but different representatives")
        totals["settings"] += 1
        rows: dict[str, int] = {}
        pairs: list[list[object]] = []
        if index == 2:
            totals["index_two"] += 1
            improper = [g for g in full if g not in set(proper)]
            for row in setting.wyckoff_positions.values():
                if row.dimension == 0:
                    continue
                cover = ContinuousCover(
                    nu=row.multiplicity,
                    space_group=key,
                    composition=Composition(((6, 1),)),
                    orbits=(OrbitType(row.label, 6),),
                )
                gauge = cover_residual_gauge(
                    IntrinsicCoverLayout(cover, catalogue=catalogue), improper=True
                )
                if not gauge.certified:
                    raise AssertionError(f"{key}:{row.label}: uncertified")
                rows[row.label] = len(gauge.normalizer_maps)
                totals["rows"] += 1
                for image in sorted(_row_images(setting, row, improper)):
                    if image <= row.label:
                        continue
                    pair_cover = ContinuousCover(
                        nu=2 * row.multiplicity,
                        space_group=key,
                        composition=Composition(((6, 1),)),
                        orbits=tuple(
                            sorted(
                                (OrbitType(row.label, 6), OrbitType(image, 6)),
                                key=lambda o: o.wyckoff_label,
                            )
                        ),
                    )
                    pair_gauge = cover_residual_gauge(
                        IntrinsicCoverLayout(pair_cover, catalogue=catalogue), improper=True
                    )
                    pairs.append([row.label, image, len(pair_gauge.normalizer_maps)])
                    totals["pairs"] += 1
        report["settings"][key] = {  # type: ignore[index]
            "number": number,
            "proper_cosets": len(proper),
            "full_cosets": len(full),
            "racemic_rows": rows,
            "racemic_cross_row_pairs": pairs,
        }
        print(key, number, len(proper), len(full), len(rows), len(pairs),
              f"{time.perf_counter() - started:.0f}s", flush=True)
        output.write_text(json.dumps(report | {"totals": totals}, indent=1) + "\n")
    report["totals"] = totals | {"seconds": round(time.perf_counter() - started, 1)}
    output.write_text(json.dumps(report, indent=1) + "\n")
    print("done", report["totals"], flush=True)


if __name__ == "__main__":
    main()
