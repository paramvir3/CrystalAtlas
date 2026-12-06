"""Run-level dense geometry workspace cap (owner decision 2026-11-28: 8 GB for new runs).

The numerics default stays 2 GB, so every existing run and checkpoint rebuilds unchanged; a
run that sets ``--geometry-workspace-bytes`` has that value in its scientific config and its
fingerprint, and every tool that rebuilds a run from its contract reads it back.
"""

from __future__ import annotations

from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
EIGHT_GB = 8_000_000_000


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import train_research_v7

    return train_research_v7


def test_the_default_is_the_legacy_config(runner) -> None:  # type: ignore[no-untyped-def]
    from crystalatlas.config import NumericsConfig

    legacy = runner.model_config("research-medium", "v7")
    assert legacy.numerics == NumericsConfig()
    assert legacy.numerics.max_geometry_workspace_bytes == 2_000_000_000
    explicit = runner.model_config("research-medium", "v7", geometry_workspace_bytes=None)
    rebuilt = runner.run_config({"profile": "research-medium", "domain": "v7"})
    assert legacy.fingerprint == explicit.fingerprint == rebuilt.fingerprint


def test_a_raised_cap_is_recorded_and_rebuilt(runner) -> None:  # type: ignore[no-untyped-def]
    raised = runner.model_config("research-medium", "v7", geometry_workspace_bytes=EIGHT_GB)
    assert raised.numerics.max_geometry_workspace_bytes == EIGHT_GB
    legacy = runner.model_config("research-medium", "v7")
    assert raised.fingerprint != legacy.fingerprint
    assert raised.to_dict()["numerics"]["max_geometry_workspace_bytes"] == EIGHT_GB
    # Every other numerics value is the default.
    others = {k: v for k, v in raised.to_dict()["numerics"].items()
              if k != "max_geometry_workspace_bytes"}
    assert others == {k: v for k, v in legacy.to_dict()["numerics"].items()
                      if k != "max_geometry_workspace_bytes"}
    rebuilt = runner.run_config({"profile": "research-medium", "domain": "v7",
                                 "options": "default", "geometry_workspace_bytes": EIGHT_GB})
    assert rebuilt.fingerprint == raised.fingerprint


def test_the_cap_is_validated(runner) -> None:  # type: ignore[no-untyped-def]
    from crystalatlas.errors import DomainError

    with pytest.raises(DomainError, match="max_geometry_workspace_bytes"):
        runner.model_config("research-medium", "v7", geometry_workspace_bytes=0)
