"""B3 verification: each deliberate defect in the physical matcher must fail a test.

Each mutation is applied to a temporary copy of ``src``; the matcher test file
is then run against that copy.  A mutation that leaves every test passing is a
gap in the test suite and is reported as SURVIVED.
Usage (repository root): python artifacts/peer_review_2026-10-19/verify_b3_mutations.py
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd()
TARGET = Path("crystalatlas/physical_matching.py")
MUTATIONS = {
    "improper rotations allowed (O(3) instead of SO(3))": [
        (
            "                if _determinant3(rows) != 1:\n                    continue\n",
            "                if abs(_determinant3(rows)) != 1:\n                    continue\n",
        ),
        (
            "    if _determinant3(rows) != 1:\n"
            '        raise ValueError("basis change must be unimodular and proper")\n'
            "    inverse = _adjugate3(rows)\n",
            "    inverse = _adjugate3(rows)\n"
            "    if _determinant3(rows) == -1:\n"
            "        inverse = [[-v for v in r] for r in inverse]\n",
        ),
    ],
    "least-squares refinement removed": [
        ("_REFINEMENT_STEPS: Final = 3\n", "_REFINEMENT_STEPS: Final = 0\n"),
    ],
    "single least-squares step instead of three": [
        ("_REFINEMENT_STEPS: Final = 3\n", "_REFINEMENT_STEPS: Final = 1\n"),
    ],
    "closest-vector search replaced by componentwise wrapping": [
        (
            "    for n0 in range(floor(-b0 - radius * r0), "
            "ceil(-b0 + radius * r0) + 1):\n",
            "    for n0 in range(0, 0):\n",
        ),
    ],
    "single LLL-like reference basis instead of all successive-minima bases": [
        ("    for reference in references:\n", "    for reference in references[:1]:\n"),
    ],
    "only one reference role (byte order) instead of both": [
        ("    for role in (0, 1):\n", "    for role in (0,):\n"),
    ],
    "anchor by coordinate order instead of invariant signature": [
        (
            "    anchor = _anchor_atom(\n",
            "    anchor = anchor_block[0]\n    _bypassed_anchor = _anchor_atom(\n",
        ),
    ],
}


def main() -> int:
    survived = 0
    for name, edits in MUTATIONS.items():
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(ROOT / "src", Path(tmp) / "src")
            path = Path(tmp) / "src" / TARGET
            text = path.read_text()
            for old, new in edits:
                if text.count(old) != 1:
                    raise SystemExit(f"mutation anchor not unique for {name!r}: {old[:60]!r}")
                text = text.replace(old, new)
            path.write_text(text)
            env = dict(os.environ, PYTHONPATH=str(Path(tmp) / "src"))
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                 "tests/test_physical_matching.py"],
                capture_output=True, text=True, env=env, cwd=ROOT,
            )
            failed = [line.split("::")[-1] for line in result.stdout.splitlines()
                      if line.startswith("FAILED")]
            status = "KILLED" if failed else "SURVIVED"
            survived += not failed
            print(f"{status:8s} {name}: {len(failed)} failing test(s)")
            for test in failed:
                print(f"           - {test}")
    print(f"survived: {survived} of {len(MUTATIONS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
