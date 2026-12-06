"""Opt-in ``host-lapack-v1`` backend of the tangent-rank certificate (2026-12-01).

The certificate of (3.10) reads the singular values of each crystal's translation-centred
Float64 Jacobian.  On CUDA, ``torch.linalg.svdvals`` of a batch of 64 such matrices took
480-620 ms once a crystal has more than about 32 tangent coordinates (29 % of a production
geometry step, 2026-11-30 profile); LAPACK on the host takes 5.5-8.6 ms.  The singular values
only decide the certificate, so:

* every reduction returns the same tensor, bit for bit, under both backends, on the CPU and
  on CUDA, and refuses the same inputs with the same message.  The one exception is the
  condition number printed for an exactly rank-deficient matrix: its smallest singular value
  is rounding noise (the printed value is about 1e16), and cuSOLVER and LAPACK round
  differently, so that number is compared only on the CPU, where both backends are LAPACK;
* on CUDA the host singular values agree with the device ones to rounding;
* the field carries the backend as a runtime choice (validated, ``device-v1`` by default,
  absent from the state dict) and passes it to the reductions on the training path, where the
  losses are bit-identical; the runner and the CSP evaluator declare the option with the
  ``device-v1`` default.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from crystalatlas.nn import field  # noqa: E402
from crystalatlas.nn.field import (  # noqa: E402
    RANK_CERTIFICATE_BACKENDS,
    TangentRankError,
    reduce_cartesian_to_intrinsic,
    reduce_cartesian_to_intrinsic_packed,
    reduce_cartesian_to_intrinsic_padded,
)

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _batch(device: str, *, batch: int = 6, atoms: int = 20, width: int = 40, seed: int = 0):  # type: ignore[no-untyped-def]
    generator = torch.Generator().manual_seed(seed)
    vectors = torch.randn(batch, atoms, 3, generator=generator, dtype=torch.float64)
    jacobian = torch.randn(batch, atoms, 3, width, generator=generator, dtype=torch.float64)
    counts = torch.tensor([atoms - (index % 3) for index in range(batch)])
    mask = torch.arange(atoms)[None, :] < counts[:, None]
    dimensions = torch.tensor([width - 2 * (index % 4) for index in range(batch)])
    return (vectors.to(device), jacobian.to(device), mask.to(device), dimensions.to(device))


def _outcome(call):  # type: ignore[no-untyped-def]
    try:
        return call(), None
    except TangentRankError as error:
        return None, str(error)


def _same(first, second, *, printed_number: bool = True) -> None:  # type: ignore[no-untyped-def]
    (value_a, error_a), (value_b, error_b) = first, second
    if printed_number or error_a is None or error_b is None:
        assert error_a == error_b
    else:  # the same refusal; the printed condition number of a deficient matrix is noise
        assert error_a.split(" (")[0] == error_b.split(" (")[0]
    if error_a is None:
        assert value_a.dtype == value_b.dtype and torch.equal(value_a, value_b)


@pytest.mark.parametrize("device", DEVICES)
def test_every_reduction_is_bit_identical_under_both_backends(device: str) -> None:
    vectors, jacobian, mask, dimensions = _batch(device)
    for backend_pair in (RANK_CERTIFICATE_BACKENDS,):
        results = [
            _outcome(lambda b=b: reduce_cartesian_to_intrinsic_padded(
                vectors, jacobian, mask, dimensions, rank_certificate=b))
            for b in backend_pair
        ]
        _same(*results)
        assert results[0][1] is None  # a well-conditioned batch is certified
        packed = [
            _outcome(lambda b=b: reduce_cartesian_to_intrinsic_packed(
                vectors, jacobian, rank_certificate=b))
            for b in backend_pair
        ]
        _same(*packed)
        single = [
            _outcome(lambda b=b: reduce_cartesian_to_intrinsic(
                vectors[0], jacobian[0], rank_certificate=b))
            for b in backend_pair
        ]
        _same(*single)


@pytest.mark.parametrize("device", DEVICES)
def test_both_backends_refuse_the_same_inputs_with_the_same_message(device: str) -> None:
    vectors, jacobian, mask, dimensions = _batch(device, batch=3, atoms=6, width=12)
    deficient = jacobian.clone()
    deficient[1, :, :, 5] = deficient[1, :, :, 4]  # two equal columns: rank deficient
    stretched = jacobian.clone()
    stretched[2, :, :, 0] *= 1.0e9  # condition number far beyond the 1e6 bound
    for case in (deficient, stretched):
        results = [
            _outcome(lambda b=b, case=case: reduce_cartesian_to_intrinsic_padded(
                vectors, case, mask, dimensions, rank_certificate=b))
            for b in RANK_CERTIFICATE_BACKENDS
        ]
        _same(*results, printed_number=device == "cpu")
        assert results[0][1] is not None
    with pytest.raises(ValueError, match="rank_certificate"):
        reduce_cartesian_to_intrinsic_padded(vectors, jacobian, mask, dimensions,
                                             rank_certificate="host")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_host_singular_values_agree_with_the_device_ones() -> None:
    matrices = torch.randn(64, 60, 57, dtype=torch.float64, device="cuda:0")
    device = field._certificate_singular_values(matrices, "device-v1")
    host = field._certificate_singular_values(matrices, "host-lapack-v1")
    assert host.device == device.device
    relative = ((host - device).abs() / device.abs()).max().item()
    assert relative < 1.0e-11


def test_the_field_carries_a_validated_runtime_backend(tmp_path: Path) -> None:
    from test_training_objectives import _setup

    store, model, _, _, _ = _setup(tmp_path)
    try:
        geometry = model.geometry_field
        assert geometry.rank_certificate == "device-v1"
        before = set(geometry.state_dict())
        geometry.set_rank_certificate("host-lapack-v1")
        assert geometry.rank_certificate == "host-lapack-v1"
        assert set(geometry.state_dict()) == before  # not saved with the field
        with pytest.raises(ValueError, match="rank_certificate"):
            geometry.set_rank_certificate("cpu")
    finally:
        store.close()


@pytest.mark.parametrize("paths", ["per-record-v1", "batched-v1"])
def test_the_training_path_passes_the_backend_and_keeps_the_losses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, paths: str
) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_research_v7 as runner
    from test_training_objectives import _setup

    from crystalatlas.trainer import TrainingPhase
    from crystalatlas.training_objectives import (
        CrystalAtlasTrainingObjective,
        ExactBatchCrystallographicAudit,
        ObjectiveDataMeasure,
    )

    seen: list[str] = []
    original = field._certificate_singular_values

    def recording(matrix, backend):  # type: ignore[no-untyped-def]
        seen.append(backend)
        return original(matrix, backend)

    monkeypatch.setattr(field, "_certificate_singular_values", recording)
    store, model, dataset, _, _ = _setup(tmp_path)
    try:
        objective = CrystalAtlasTrainingObjective(
            model, ObjectiveDataMeasure.from_dataset(dataset), geometry_path_batching=paths)
        audit = ExactBatchCrystallographicAudit(model)
        kwargs = dict(seed=5, batch_size=2, phases=(TrainingPhase.GEOMETRY,), draws=1)
        default = runner.evaluate_losses(model, dataset, objective, audit, **kwargs)
        assert seen and set(seen) == {"device-v1"}
        seen.clear()
        model.geometry_field.set_rank_certificate("host-lapack-v1")
        host = runner.evaluate_losses(model, dataset, objective, audit, **kwargs)
        assert seen and set(seen) == {"host-lapack-v1"}
        assert host == default  # every loss bit for bit
    finally:
        store.close()


def test_the_scripts_declare_the_option_with_the_device_default() -> None:
    root = Path(__file__).resolve().parents[1] / "scripts"
    for name in ("train_research_v7.py", "evaluate_csp_research_v7.py"):
        text = (root / name).read_text()
        assert '"--rank-certificate"' in text and 'default="device-v1"' in text
    assert RANK_CERTIFICATE_BACKENDS == ("device-v1", "host-lapack-v1")
