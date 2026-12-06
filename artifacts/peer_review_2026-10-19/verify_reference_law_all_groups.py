"""Review m3: the untrained reference law over all 230 space-group types.

    PYTHONPATH=src python artifacts/peer_review_2026-10-19/verify_reference_law_all_groups.py OUTPUT.json

For the default domain (40 conventional atoms) and the MP-20 domain (20
primitive / 80 conventional atoms), the reference geometry sampler is built
over every setting of the full catalogue.  Construction succeeds only if, for
every Wyckoff row a feasible cover can occupy, the smallest sufficient odd grid
denominator is at most MAX_PARAMETER_GRID_DENOMINATOR, and the exact
disjointness/multiplicity certificate passes for every pooled orbit.  The
report records the resolved denominators.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

from crystalatlas.config import CrystalAtlasConfig, DomainConfig
from crystalatlas.full_catalogue import build_full_catalogue
from crystalatlas.reference import (
    MAX_PARAMETER_GRID_DENOMINATOR,
    ReferenceGeometrySampler,
    ReferenceLawConfig,
)

DOMAINS = {
    "default-40": DomainConfig(),
    "mp20-primitive-20": DomainConfig(max_primitive_atoms=20, max_raw_atoms=80),
}


def main() -> None:
    output = Path(sys.argv[1])
    catalogue = build_full_catalogue()
    keys = tuple(sorted(catalogue.settings, key=lambda key: catalogue.get(key).international_number))
    report: dict[str, object] = {
        "schema": "crystalatlas.reference-law-all-groups.v1",
        "python": platform.python_version(),
        "settings": len(keys),
        "max_parameter_grid_denominator": MAX_PARAMETER_GRID_DENOMINATOR,
        "domains": {},
    }
    for name, domain in DOMAINS.items():
        started = time.perf_counter()
        sampler = ReferenceGeometrySampler(
            CrystalAtlasConfig(domain=domain), ReferenceLawConfig(space_groups=keys), catalogue
        )
        denominators = sampler.parameter_grid_denominators
        worst = max(denominators.items(), key=lambda item: item[1])
        report["domains"][name] = {  # type: ignore[index]
            "seconds": round(time.perf_counter() - started, 1),
            "pooled_rows": len(denominators),
            "denominator_histogram": dict(sorted(Counter(denominators.values()).items())),
            "largest_denominator": {"setting": worst[0][0], "row": worst[0][1], "q": worst[1]},
            "certificate": "passed for every pooled orbit of every setting",
            "denominators": {f"{group}:{row}": q for (group, row), q in denominators.items()},
        }
        print(name, {k: v for k, v in report["domains"][name].items() if k != "denominators"}, flush=True)  # type: ignore[index]
    output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
