"""Checkpoint invariants checked before a restored model reaches either backend."""

from __future__ import annotations

import io
import json
import zipfile
from itertools import combinations
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from echo import CoupledForecaster, EnsembleForecaster, _checkpoint, _fast
from echo._fusion_config import ROLES
from echo._numeric import ISSUED_ARMS, SCALE_BITS
from echo.coupled import NPOOL

_BACKENDS = ("numpy", "numba") if _fast.available() else ("numpy",)


def _archive(arrays: dict[str, Any]) -> io.BytesIO:
    result = io.BytesIO()
    np.savez(file=result, **arrays)
    result.seek(0)
    return result


@pytest.fixture(scope="module")
def warm(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Keep the original tensors untouched. Each corruption uses a private copy."""
    path = tmp_path_factory.mktemp("checkpoints") / "warm.npz"
    model = CoupledForecaster(capacity=3, horizons=(1, 3), backend="numpy", observation_guard=True)
    model.register(name="x")
    model.register(name="u", kind="binary")
    for t in range(360):
        model.observe(
            timestamp=t - 400, observations={"x": 1 + 0.1 * np.cos(t / 10), "u": float(t % 2)}
        )
    assert model.fusion.dist_count[0] > 0
    model.save(path=path)
    with np.load(file=path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_disturbance_and_admission_bounds_before_restore(
    warm: dict[str, Any], backend: str
) -> None:
    """Load only. Invalid counters must never reach an update kernel."""
    invalid = {
        "fus_dist_prob": (-0.1, 1.1, np.nan, np.inf),
        "fus_dist_drift": (np.nan, -np.inf),
        "fus_dist_scale": (-0.1, np.nan, np.inf),
        "fus_dist_count": (-1, 0, 361),
        "cpl_raw_count": (-1, 361),
        "cpl_trusted_count": (-1, 361),
        "cpl_seed_count": (-1, 22),
        "cpl_pending_count": (-1, 5),
    }
    for field, values in invalid.items():
        for value in values:
            arr = warm[field].copy()
            arr[0] = value
            with pytest.raises(ValueError, match="invalid tensor|inconsistent disturbance"):
                CoupledForecaster.load(path=_archive(arrays={**warm, field: arr}), backend=backend)
    good = dict(warm)
    for key, value in (
        ("cpl_seed_count", 21),
        ("fus_dist_prob", 1.0),
        ("fus_dist_scale", 0.0),
    ):
        good[key] = warm[key].copy()
        good[key][0] = value
    buf = _archive(arrays=good)
    model = CoupledForecaster.load(path=buf, backend=backend)
    assert not buf.closed and model.fusion.dist_prob[0] == 1.0
    assert model.extra.seed_count[0] == 21


@pytest.mark.integration
def test_checkpoint_rejects_inconsistent_metadata(warm: dict[str, Any]) -> None:
    original = json.loads(str(warm["metadata"]))
    for field, bad in (
        ("registry", {"x": 0.25, "u": 1}),
        ("registry", {"x": 0, "u": 0}),
        ("registry", {"x": 0, "u": 3}),
        ("registry", {"x": 0, "u": True}),
        ("generations", {"x": 0}),
        ("generations", {"x": 0, "u": 0}),
        ("generations", {"x": -1, "u": 1}),
        ("next_generation", 1),
        ("timestamp", None),
        ("timestamp", 1.5),
        ("timestamp", True),
        ("timestamp", -(1 << 63)),
        ("count", -1),
        ("count", 359),
        ("count", 361),
        ("count", 1.25),
        ("format_version", True),
        ("format_version", 4),
        ("observation_guard", False),
        ("observation_guard", 1),
        ("forecast_history", False),
        ("forecast_history", 1),
        ("forecast_history", None),
        ("budget", np.inf),
        ("lam", 1.0000000000000002),
        ("lam", -1e-12),
        ("config", {**original["config"], "capacity": 10**9}),
        ("config", {**original["config"], "width": 10**9}),
        ("config", {**original["config"], "horizons": [1, 1]}),
    ):
        meta = np.array(json.dumps({**original, field: bad}))
        with pytest.raises(ValueError):
            CoupledForecaster.load(
                path=_archive(arrays={**warm, "metadata": meta}), backend="numpy"
            )


@pytest.mark.integration
def test_current_checkpoint_needs_complete_typed_groups(warm: dict[str, Any]) -> None:
    for key in (
        "roles",
        "binary",
        "cpl_observation_guard",
        "cpl_forecast_ring",
        "cpl_history_starts",
        "ens_issued_scale",
        "cpl_ewma_fast",
        "cpl_pending_count",
        "ens_period_score",
        "fus_dist_drift",
        "fus_dist_bias",
        "fus_dist_cusum_pos",
        "fus_shadow_long_xhat",
    ):
        stripped = dict(warm)
        del stripped[key]
        with pytest.raises(ValueError):
            CoupledForecaster.load(path=_archive(arrays=stripped), backend="numpy")
    for key, bad in (
        ("binary", np.array([False, True])),
        ("binary", np.array([0, 2, 0])),
        ("binary", np.array([False, True, True])),
        ("roles", np.array([0, 1, 1], dtype=np.uint8)),
        ("roles", np.array([0, 1, 0], dtype=np.float64)),
        ("ens_issued_scale", warm["ens_issued_scale"].astype(np.uint16)),
        ("cpl_observation_guard", warm["cpl_observation_guard"][:, :3]),
        ("cpl_history_starts", warm["cpl_history_starts"].astype(np.float64)),
    ):
        with pytest.raises(ValueError):
            CoupledForecaster.load(path=_archive(arrays={**warm, key: bad}), backend="numpy")


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_channel_names_preserve_exact_code_points_across_reloads(
    cls: type[EnsembleForecaster] | type[CoupledForecaster], backend: str, tmp_path: Path
) -> None:
    """JSON escape decoding must never combine two code points in a channel name."""
    pair = "\ud83c\udf0e"
    scalar = "\U0001f30e"
    path = tmp_path / "names.npz"
    model = cls(capacity=1, width=25, horizons=(1,), backend=backend)
    model.register(name=pair, role="control")
    model.observe(timestamp=0, observations={pair: 1.0})
    model.save(path=path)
    reader = _BACKENDS[-1] if backend == "numpy" else "numpy"
    model = cls.load(path=path, backend=reader)
    assert list(model.registry) == [pair]
    assert model.predict(delta_t=0) == {pair: 1.0}

    # Each spelling owns a different slot, including the literal escape text.
    names = (pair, scalar, "\ud83c", "\udf0e", r"\ud83c\udf0e")
    for name in names[1:]:
        model.register(name=name, role="control")
    model.observe(timestamp=1, observations={name: float(i) for i, name in enumerate(names)})
    model.save(path=path)
    restored = cls.load(path=path, backend=backend)
    assert tuple(restored.registry) == names
    assert restored.registry == model.registry
    base = model.base if isinstance(model, CoupledForecaster) else model
    loaded = restored.base if isinstance(restored, CoupledForecaster) else restored
    assert loaded.generations == base.generations
    assert restored.predict(delta_t=1) == model.predict(delta_t=1)
    updates: dict[str, float | None] = {name: float(i + 10) for i, name in enumerate(names)}
    restored.observe(timestamp=2, observations=updates)
    assert restored.predict(delta_t=0) == updates


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
@pytest.mark.filterwarnings("error")
def test_malformed_npy_syntax_is_invalid_for_both_header_versions(
    cls: type[EnsembleForecaster] | type[CoupledForecaster], backend: str, tmp_path: Path
) -> None:
    """An incomplete header in an otherwise valid checkpoint must fail during preflight."""
    path = tmp_path / "syntax.npz"
    model = cls(capacity=1, horizons=(1,), backend=backend)
    model.register(name="x", role="control")
    model.observe(timestamp=0, observations={"x": 2.0})
    model.save(path=path)
    with zipfile.ZipFile(file=path) as archive:
        members = {key: archive.read(key) for key in archive.namelist()}

    for key in ("metadata.npy", "binary.npy"):
        array = np.load(file=io.BytesIO(members[key]), allow_pickle=False)
        for major in (1, 2):
            encoded = io.BytesIO()
            np.lib.format.write_array(
                fp=encoded, array=array, version=(major, 0), allow_pickle=False
            )
            intact = encoded.getvalue()
            before, close, after = intact.partition(b"}")
            assert close == b"}"
            for closing_byte in (close, b" ", b"\x00"):
                with zipfile.ZipFile(file=path, mode="w") as archive:
                    for name, payload in members.items():
                        data = before + closing_byte + after if name == key else payload
                        archive.writestr(name, data)
                stream = io.BytesIO(path.read_bytes())
                for source in (path, stream):
                    with np.errstate(all="raise"):
                        if closing_byte == close:
                            restored = cls.load(path=source, backend=backend)
                            assert restored.predict(delta_t=0) == {"x": 2.0}
                        else:
                            with pytest.raises(
                                ValueError, match="^invalid checkpoint array header$"
                            ) as failure:
                                cls.load(path=source, backend=backend)
                            if closing_byte == b" ":
                                assert failure.value.__cause__ is not None
                assert not stream.closed


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_short_dtype_descriptors_fail_before_array_loading(
    cls: type[EnsembleForecaster] | type[CoupledForecaster], backend: str, tmp_path: Path
) -> None:
    """Both supported NPY header versions require a complete subarray descriptor."""
    path = tmp_path / "short-descriptor.npz"
    for write_header in (
        np.lib.format.write_array_header_1_0,
        np.lib.format.write_array_header_2_0,
    ):
        for descriptor in ((), ("i4",), [("nested", ())], ",i"):
            with (
                zipfile.ZipFile(file=path, mode="w") as archive,
                archive.open(name="metadata.npy", mode="w") as member,
            ):
                write_header(member, {"descr": descriptor, "shape": (), "fortran_order": False})
            stream = io.BytesIO(path.read_bytes())
            for source in (path, stream):
                with pytest.raises(ValueError):
                    cls.load(path=source, backend=backend)
            assert not stream.closed


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_checkpoint_extraction_version_preserves_stream_and_io_errors(
    cls: type[EnsembleForecaster] | type[CoupledForecaster], backend: str, tmp_path: Path
) -> None:
    model = cls(capacity=1, horizons=(1,), backend=backend)
    model.register(name="x", role="control")
    model.observe(timestamp=0, observations={"x": 1.0})
    path = tmp_path / "version.npz"
    with pytest.raises(FileNotFoundError):
        cls.load(path=path, backend=backend)
    model.save(path=path)
    with zipfile.ZipFile(file=path) as archive:
        members = {key: archive.read(key) for key in archive.namelist()}
    for version in (20, 70):
        with zipfile.ZipFile(file=path, mode="w") as archive:
            for key, data in members.items():
                member = zipfile.ZipInfo(filename=key)
                member.extract_version = version
                archive.writestr(member, data)
        stream = io.BytesIO(path.read_bytes())
        for source in (path, stream):
            if version == 20:
                restored = cls.load(path=source, backend=backend)
                assert restored.predict(delta_t=1) == model.predict(delta_t=1)
            else:
                with pytest.raises(ValueError) as failure:
                    cls.load(path=source, backend=backend)
                assert isinstance(failure.value.__cause__, NotImplementedError)
        assert not stream.closed


@pytest.mark.integration
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_leading_npy_is_rejected_before_any_array_dispatch(
    cls: type[EnsembleForecaster] | type[CoupledForecaster],
    backend: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "mixed.npz"
    model = cls(capacity=1, horizons=(1,), backend=backend)
    model.register(name="x", role="control")
    model.observe(timestamp=0, observations={"x": 3.0})
    model.save(path=path)
    valid = path.read_bytes()
    # Append after a real NPY so all ZIP offsets include its prefix.
    stream = io.BytesIO()
    np.save(file=stream, arr=np.array([1.0]), allow_pickle=False)
    with zipfile.ZipFile(file=path) as archive, zipfile.ZipFile(file=stream, mode="a") as mixed:
        for name in archive.namelist():
            mixed.writestr(name, archive.read(name))
    path.write_bytes(stream.getvalue())

    def unexpected_reader(*args: object, **kwargs: object) -> None:
        pytest.fail("The reader must not dispatch to a standalone array")

    monkeypatch.setattr(np, "load", unexpected_reader)
    with monkeypatch.context() as patch:
        patch.setattr(_checkpoint, "NpzFile", unexpected_reader)
        for source in (path, stream):
            with pytest.raises(ValueError, match="ZIP header"):
                cls.load(path=source, backend=backend)
    assert not stream.closed
    path.write_bytes(valid)
    stream = io.BytesIO(valid)
    for source in (path, stream):
        assert cls.load(path=source, backend=backend).predict(delta_t=0) == {"x": 3.0}
    assert not stream.closed


@pytest.mark.integration
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_zip_directory_limits_precede_archive_materialization(
    cls: type[EnsembleForecaster] | type[CoupledForecaster],
    backend: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "directory.npz"
    model = cls(capacity=1, horizons=(1,), backend=backend)
    model.register(name="x", role="control")
    model.observe(timestamp=0, observations={"x": 3.0})
    with monkeypatch.context() as patch:
        patch.setattr(zipfile, "ZIP_FILECOUNT_LIMIT", 1)
        model.save(path=path)
        with zipfile.ZipFile(file=path, mode="a") as archive:
            archive.comment = b"checkpoint"
    data = path.read_bytes()
    assert b"PK\x06\x06" in data
    for source in (path, io.BytesIO(data)):
        assert cls.load(path=source, backend=backend).predict(delta_t=0) == {"x": 3.0}

    def unexpected_archive(*args: object, **kwargs: object) -> None:
        pytest.fail("ZipFile must not materialize an oversized directory")

    excess = 257
    stream = io.BytesIO()
    with zipfile.ZipFile(file=stream, mode="w") as archive:
        for index in range(excess):
            archive.writestr(f"field{index}.npy", b"")
    packed = stream.getvalue()
    end = packed.rindex(b"PK\x05\x06")
    # Forge both 16-bit counts while retaining the real directory byte range.
    understated = packed[: end + 8] + b"\x01\x00" * 2 + packed[end + 12 :]
    monkeypatch.setattr(zipfile, "ZipFile", unexpected_archive)
    for raw, limit in ((packed, 1024**2), (understated, 1024**2), (data, 1)):
        monkeypatch.setattr(_checkpoint, "_MAX_DIRECTORY", limit)
        path.write_bytes(raw)
        stream = io.BytesIO(raw)
        for source in (path, stream):
            with pytest.raises(ValueError, match="member count|directory size"):
                cls.load(path=source, backend=backend)
        assert not stream.closed


@pytest.mark.integration
@pytest.mark.parametrize(
    "limit", ["_MAX_MEMBERS", "_MAX_MEMBER", "_MAX_EXPANDED", "_MAX_METADATA", "_MAX_HEADER"]
)
def test_preflight_limits_before_array_loading(
    warm: dict[str, Any],
    limit: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_load(*args: object, **kwargs: object) -> None:
        pytest.fail("NumPy was called before checking the archive budget")

    stream = _archive(arrays=warm)
    monkeypatch.setattr(_checkpoint, limit, 1)
    monkeypatch.setattr(_checkpoint, "NpzFile", unexpected_load)
    with pytest.raises(ValueError):
        CoupledForecaster.load(path=stream, backend="numpy")


@pytest.mark.integration
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_live_registration_clock_and_atomic_save(
    cls: type[EnsembleForecaster] | type[CoupledForecaster],
    tmp_path: Path,
) -> None:
    model = cls(capacity=1, horizons=(1,), backend="numpy")
    model.register(name="x")
    with pytest.raises(ValueError):
        model.register(name=cast(str, 1))
    for stamp in (-(1 << 63) - 1, 1 << 63):
        with pytest.raises(ValueError):
            model.observe(timestamp=stamp, observations={})
    model.observe(timestamp=-(1 << 63), observations={"x": 1.0})
    dest = tmp_path / "state.npz"
    expected = model.predict(delta_t=1)
    model.save(path=dest)
    original = dest.read_bytes()
    model.register(name="n" * 140_000)
    with pytest.raises(ValueError, match="budget"):
        model.save(path=dest)
    assert original == dest.read_bytes()
    assert list(tmp_path.iterdir()) == [dest]
    assert cls.load(path=dest, backend="numpy").predict(delta_t=1) == expected


@pytest.mark.parametrize("backend", _BACKENDS)
def test_channel_snapshots_cannot_mutate_a_live_cursor(backend: str) -> None:
    model = CoupledForecaster(capacity=2, horizons=(1, 3), backend=backend)
    model.register(name="x")
    model.register(name="u", kind="binary")
    for t in range(32):
        model.observe(timestamp=t, observations={"x": 1.0, "u": 0})
    cursor = model.rollout(hold={"u": 1.0})
    before = cursor.at(t=1.0)
    model.roles[:] = 99
    model.base.roles[:] = 1
    model.base.binary[:] = True
    model.base.horizons[:] = 1
    model.base.config["horizons"][0] = 42
    assert model.channel_roles == {"x": "state", "u": "control"}
    assert model.base.binary.tolist() == [False, True]
    assert model.base.horizons.tolist() == [1, 3]
    assert cursor.at(t=1.0) == before and cursor.at(t=2.0)["x"] is not None


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_invalid_constructor_settings_fail_before_observation(
    cls: type[EnsembleForecaster] | type[CoupledForecaster], backend: str
) -> None:
    non_integral = (True, np.True_, 1.0, 1.25, "1")
    invalid: dict[str, tuple[object, ...]] = {
        "capacity": (*non_integral, 0),
        "width": (24, 25.0, 25.5),
        "max_capacity": (*non_integral, 0),
        "stride": (*non_integral, 0, 1 << 63),
        "horizons": ((), (True,), (1, np.True_), (1.8, 2.8), (0,), (1, 1), (2, 1), (1440,)),
    }
    bad_real = (-1.0, np.inf, -np.inf, np.nan, True, np.False_, "1")
    if cls is EnsembleForecaster:
        for field in ("learning_rate", "half_life", "risk_decay", "ridge"):
            invalid[field] = (*bad_real, 0.0)
        invalid["gate"] = (0, 2, "false")
        invalid["ridge"] += (5e-324,)
    else:
        for field in ("budget", "lam", "fast_decay", "gate_alpha"):
            invalid[field] = bad_real
        invalid["lam"] += (1.0000000000000002, 2.0, 1e308)
        invalid["observation_guard"] = (0, 1, "false")
    for field, values in invalid.items():
        for value in values:
            options: dict[str, Any] = {"capacity": 1, "horizons": (1,), field: value}
            with pytest.raises((TypeError, ValueError), match=field):
                cls(backend=backend, **options)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_numpy_settings_round_trip_and_are_owned(
    cls: type[EnsembleForecaster] | type[CoupledForecaster], backend: str, tmp_path: Path
) -> None:
    one, two, width = np.array([1, 2, 25], dtype=np.int64)
    horizons = np.array([1, 1439], dtype=np.uint16)
    positive, zero = np.array([0.25, 0.0], dtype=np.float32)
    options: dict[str, Any] = dict(
        capacity=one, max_capacity=two, horizons=horizons, width=width, stride=one
    )
    if cls is EnsembleForecaster:
        options.update(
            learning_rate=positive, half_life=one, risk_decay=two, ridge=positive, gate=np.True_
        )
    else:
        options.update(
            budget=zero, lam=zero, fast_decay=zero, gate_alpha=zero, observation_guard=np.False_
        )
    model = cls(backend=backend, **options)
    horizons[:] = 0
    model.register(name="x")
    for tick in range(10):
        model.observe(timestamp=tick, observations={"x": 1.0})
    path = tmp_path / "state.npz"
    model.save(path=path)
    restored = cls.load(path=path, backend=backend)
    base = restored.base if isinstance(restored, CoupledForecaster) else restored
    snapshot = base.config
    assert snapshot["horizons"] == [1, 1439]
    assert all(type(v) in (list, int, float, bool) for v in snapshot.values())
    snapshot["width"] = 0
    snapshot["horizons"].clear()
    assert base.config["width"] == 25 and base.config["horizons"] == [1, 1439]
    restored.observe(timestamp=10, observations={"x": 1.0})
    model.observe(timestamp=10, observations={"x": 1.0})
    assert restored.predict(delta_t=1) == model.predict(delta_t=1)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
@pytest.mark.parametrize("previous_version", [False, True])
def test_invalid_state_is_rejected_by_load(
    cls: type[EnsembleForecaster] | type[CoupledForecaster],
    backend: str,
    previous_version: bool,
    tmp_path: Path,
) -> None:
    """Mix live, held, and never-observed channels. Corrupt just one tensor at a time."""
    model = cls(capacity=3, horizons=(1, 2), backend=backend)
    model.register(name="x")
    model.register(name="cold")
    for t in range(26):
        model.observe(timestamp=t - 100, observations={"x": 5 + 0.01 * t})
    model.observe(timestamp=-74, observations={})
    path = tmp_path / "valid.npz"
    model.save(path=path)
    prefix = "ens_" if cls is CoupledForecaster else ""
    with np.load(file=path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    if previous_version:
        del arrays[prefix + "issued_scale"]
        meta = json.loads(str(arrays["metadata"]))
        meta["format_version"] -= 1
        arrays["metadata"] = np.array(json.dumps(meta))
    restored = cls.load(path=_archive(arrays=arrays), backend=backend)
    assert restored.predict(delta_t=1) == model.predict(delta_t=1)
    for field, row, value in (
        ("scale", 0, 0),
        ("scale", 0, np.inf),
        ("period", 0, 0),
        ("period", 0, 11),
        ("period", 0, 1441),
        ("period_score", 0, np.nan),
        ("packets", 0, -1),
        ("packets", 0, 28),
        ("rejections", 0, -1),
        ("rejections", 0, 27),
        ("packet_buffer", 0, np.nan),
        ("low", 0, np.nan),
        ("high", 0, 1.0),
        ("first", 0, np.inf),
        ("first", 1, np.inf),
        ("first", 2, 1.0),
        ("current", 11, np.inf),
        ("issued", 0, -np.inf),
        ("last", 0, 9777),
        ("last_time", 0, 24),
        ("last_time", 0, 9777),
        ("history", 26, 9777),
        ("ages", 26, 0),
        ("ages", 23, 0.5),
        ("stamps", 23, 21),
        ("labels", 0, -1),
        ("risk_count", 0, 28),
        ("risk", 0, np.nan),
        ("risk_time", 0, 5.5),
        ("risk_time", 0, 26),
        ("n_weights", 0, np.nan),
        ("a_inverse", 0, np.inf),
    ):
        key = prefix + field
        corrupt = arrays[key].copy()
        corrupt.reshape((len(corrupt), -1))[row, 0] = value
        with pytest.raises(ValueError):
            cls.load(path=_archive(arrays={**arrays, key: corrupt}), backend=backend)
    for field, slot in (
        ("current", (11, 0, 1)),
        ("issued", (0, 0, 2, 0)),
        ("n_weights", (0, 1, 0)),
        ("d_weights", (0, 2, 0)),
        ("e_inverse", (0, 2, 0, 1)),
    ):
        key = prefix + field
        corrupt = arrays[key].copy()
        corrupt[slot] = 0.75
        with pytest.raises(ValueError):
            cls.load(path=_archive(arrays={**arrays, key: corrupt}), backend=backend)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_legacy_learning_from_a_long_hold_survives_migration(
    tmp_path: Path, backend: str, cls: type[EnsembleForecaster] | type[CoupledForecaster]
) -> None:
    """A historical hold is evidence, but an absent origin or target is not."""
    model = cls(capacity=1, horizons=(1,), width=25, backend=backend)
    model.register(name="x", role="control")
    resumed_at = 185
    for t in range(resumed_at + 1):
        reports: dict[str, float | None] = {"x": 2.0} if t in (1, 2, resumed_at) else {}
        model.observe(timestamp=t, observations=reports)
    base = model.base if isinstance(model, CoupledForecaster) else model
    # Current learners skip a held origin older than 180 intervals.
    assert base.state.risk_time[0, 0] == 2
    path = tmp_path / "state.npz"
    model.save(path=path)
    with np.load(file=path, allow_pickle=False) as z:
        old = {key: z[key] for key in z.files if not key.startswith("fus_")}
    prefix = "ens_" if cls is CoupledForecaster else ""
    meta = json.loads(str(old["metadata"]))
    meta["format_version"] = 1
    del old[prefix + "issued_scale"]
    clocks = [prefix + "risk_time"]
    if cls is CoupledForecaster:
        del old["cpl_forecast_ring"], old["cpl_history_starts"], meta["forecast_history"]
        clocks.extend(("cpl_clock", "cpl_gate_clock"))
    old["metadata"] = np.array(json.dumps(meta))
    for name in clocks:
        old[name][0, 0] = resumed_at
    for name in clocks:
        for invalid in (1, resumed_at - 1, resumed_at + 1, 1.5):
            corrupt = old[name].copy()
            corrupt[0, 0] = invalid
            with pytest.raises(ValueError):
                cls.load(path=_archive(arrays={**old, name: corrupt}), backend=backend)
    # A clock at tick two cannot account for three one-step labels.
    old[prefix + "risk_time"][0, 0] = 2
    old[prefix + "labels"][0, 0] = 3
    with pytest.raises(ValueError):
        cls.load(path=_archive(arrays=old), backend=backend)
    old[prefix + "risk_time"][0, 0] = resumed_at
    old[prefix + "labels"][0, 0] = 1
    migrated = cls.load(path=_archive(arrays=old), backend=backend)
    migrated.observe(timestamp=resumed_at + 1, observations={})
    migrated.save(path=path)
    restored = cls.load(path=path, backend=backend)
    owner = restored.base if isinstance(restored, CoupledForecaster) else restored
    assert owner.state.risk_time[0, 0] == resumed_at
    if isinstance(restored, CoupledForecaster):
        assert restored.extra.clock[0, 0] == restored.extra.gate_clock[0, 0] == resumed_at
    restored.observe(timestamp=resumed_at + 2, observations={"x": 3.0})
    assert owner.state.risk_time[0, 0] == resumed_at + 2
    restored.save(path=path)
    assert cls.load(path=path, backend=backend).predict(delta_t=1) == restored.predict(delta_t=1)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_lag_and_shadow_corruption_cannot_replace_valid_file(
    warm: dict[str, Any], backend: str, tmp_path: Path
) -> None:
    model = CoupledForecaster.load(path=_archive(arrays=warm), backend=backend)
    path = tmp_path / "valid.npz"
    model.save(path=path)
    original = path.read_bytes()
    for name, slot, value in (
        ("ring", (0, 0), np.inf),
        ("ring", (0, 1), 1.0),
        ("ring", (0, 1), 2.0),
        ("ring", (0, 1), np.nan),
        ("ring_stamps", (0,), 360),
        ("ring_stamps", (0,), -5),
        ("ring_stamps", (0,), 351),
        ("xhat", (1,), 2.0),
        ("obs_mean", (0,), np.inf),
        ("shadow_xhat", (0,), np.inf),
        ("shadow_anchor", (0,), -np.inf),
        ("shadow_long_xhat", (0,), np.inf),
        ("dist_count", (1,), 1),
        ("dist_count", (2,), 1),
        ("rate_labels", (0,), 0),
        ("shadow_count", (0,), 0),
    ):
        key = f"fus_{name}"
        corrupt = warm[key].copy()
        corrupt[slot] = value
        with pytest.raises(ValueError):
            CoupledForecaster.load(path=_archive(arrays={**warm, key: corrupt}), backend=backend)
        tensor = getattr(model.fusion, name)
        saved = tensor[slot]
        tensor[slot] = value
        with pytest.raises(ValueError):
            model.save(path=path)
        tensor[slot] = saved
        assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    restored = CoupledForecaster.load(path=path, backend=backend)
    for resumed in (model, restored):
        resumed.observe(timestamp=-40, observations={"x": 1.0, "u": 1.0})
    assert restored.predict(delta_t=1) == model.predict(delta_t=1)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_unowned_admission_and_predictor_state_is_rejected(
    warm: dict[str, Any], backend: str, tmp_path: Path
) -> None:
    # Slot two was never registered. It cannot supply a target or a driver.
    for key, slot in (
        ("cpl_W", (0, 2, 0)),
        ("cpl_W", (0, 0, NPOOL + 2)),
        ("cpl_P", (0, NPOOL + 2, 0)),
        ("cpl_contexts", (0, NPOOL + 2)),
        ("fus_eW", (2, 0)),
        ("fus_rP", (2, 0, 0)),
        ("fus_eP", (0, 3, 0)),
        ("fus_rW", (0, 3)),
        ("fus_ring", (0, 2)),
    ):
        corrupt = warm[key].copy()
        corrupt[slot] = 0.5
        with pytest.raises(ValueError):
            CoupledForecaster.load(path=_archive(arrays={**warm, key: corrupt}), backend=backend)
    model = CoupledForecaster(capacity=1, horizons=(1, 2), backend=backend, observation_guard=True)
    model.register(name="old")
    for t in range(6):
        model.observe(timestamp=t, observations={"old": 3.0})
    path = tmp_path / "startup.npz"
    model.save(path=path)
    with np.load(file=path, allow_pickle=False) as z:
        arrays = {name: z[name] for name in z.files}
    resumed = CoupledForecaster.load(path=path, backend=backend)
    resumed.observe(timestamp=6, observations={"old": 3.0})
    assert resumed.predict(delta_t=0)["old"] == 3.0
    meta = json.loads(str(arrays["metadata"]))
    meta.update(registry={}, generations={})
    arrays["metadata"] = np.array(json.dumps(meta))
    with pytest.raises(ValueError):
        CoupledForecaster.load(path=_archive(arrays=arrays), backend=backend)
    model.retire(name="old")
    model.save(path=path)
    clean = CoupledForecaster.load(path=path, backend=backend)
    clean.register(name="new")
    clean.observe(timestamp=6, observations={"new": 3.0})
    assert clean.predict(delta_t=0)["new"] is None


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("source", ("control", "sink", "state", "exogenous"))
def test_startup_evidence_must_match_the_real_channel_role(
    backend: str, source: str, tmp_path: Path
) -> None:
    model = CoupledForecaster(capacity=1, width=25, horizons=(1,), backend=backend)
    model.register(name="x", role=source)
    path = tmp_path / "startup.npz"
    guarded = ("state", "exogenous")
    reports = 7 if source in guarded else 1
    for tick in range(reports):
        model.observe(timestamp=tick, observations={"x": 2.0})
    model.save(path=path)
    original = path.read_bytes()
    with np.load(file=path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    for replacement in ("control", "sink") if source in guarded else guarded:
        arrays["roles"][0] = ROLES.index(replacement)
        stream = _archive(arrays=arrays)
        with pytest.raises(ValueError):
            CoupledForecaster.load(path=stream, backend=backend)
        assert not stream.closed
        model.base._roles[0] = ROLES.index(replacement)  # pyright: ignore[reportPrivateUsage] - simulate corruption in memory
        with pytest.raises(ValueError):
            model.save(path=path)
        assert path.read_bytes() == original
    restored = CoupledForecaster.load(path=path, backend=backend)
    assert restored.channel_roles["x"] == source
    restored.observe(timestamp=reports, observations={"x": 2.0})
    assert restored.predict(delta_t=0)["x"] == 2.0


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_trusted_startup_inliers_and_sink_overlap(backend: str, tmp_path: Path) -> None:
    model = CoupledForecaster(capacity=4, width=25, horizons=(1,), backend=backend)
    for role in ("state", "exogenous", "sink", "control"):
        model.register(name=role, role=role)
    # The full seed excludes its final outlier, while the early seed retains
    # all seven reports in order. Both yield exactly one admitted packet.
    reports = [-1.0, 0.0, 1.0] * 6 + [-1.0, 0.0, 1e6]
    for tick, value in enumerate(reports):
        observations = {"exogenous": value, "control": 1.0}
        if tick < 7:
            observations["state"] = 20.0 + 0.01 * tick
        if tick == len(reports) - 1:
            observations["sink"] = 20.0
        model.observe(timestamp=tick, observations=observations)
    path = tmp_path / "trusted.npz"
    model.save(path=path)
    original = path.read_bytes()
    with np.load(file=path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    for name, length in (("state", 7), ("exogenous", 20), ("sink", 1)):
        j = model.registry[name]
        assert model.base.state.packets[j] == 1 and model.extra.trusted_count[j] == length
        for index in {0, length - 1}:
            trusted = model.extra.trusted_buffer
            previous = trusted[j, index]
            trusted[j, index] = 1e6
            with pytest.raises(ValueError, match="trusted_buffer"):
                CoupledForecaster.load(
                    path=_archive(arrays={**arrays, "cpl_trusted_buffer": trusted}), backend=backend
                )
            with pytest.raises(ValueError, match="trusted_buffer"):
                model.save(path=path)
            assert path.read_bytes() == original
            trusted[j, index] = previous
        if length > 1:
            model.extra.trusted_count[j] -= 1
            with pytest.raises(ValueError, match="trusted_count"):
                model.save(path=path)
            assert path.read_bytes() == original
            model.extra.trusted_count[j] += 1
    resumed = CoupledForecaster.load(path=path, backend=backend)
    resumed.observe(timestamp=len(reports), observations={"sink": 1e6, "state": 1e6})
    assert resumed.predict(delta_t=0) == model.predict(delta_t=0)
    for tick in range(1, 80):
        resumed.observe(timestamp=len(reports) + tick, observations={"sink": 20.0 + tick / 100})
    resumed.save(path=path)
    j = resumed.registry["sink"]
    resumed.extra.trusted_buffer[j, 0] = 1e6
    with pytest.raises(ValueError, match="trusted_buffer"):
        resumed.save(path=path)
    resumed = CoupledForecaster.load(path=path, backend=backend)
    resumed.extra.buffer[j, 0] = 1e6
    with pytest.raises(ValueError, match="sink admission"):
        resumed.save(path=path)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("role", ("state", "exogenous"))
def test_recent_value_cannot_replace_an_older_short_slot(
    tmp_path: Path, backend: str, role: str
) -> None:
    model = CoupledForecaster(capacity=1, horizons=(1,), width=25, backend=backend)
    model.register(name="x", role=role)
    for tick, value in enumerate([20.0] * 7 + [21.0] * 2):
        model.observe(timestamp=tick, observations={"x": value})
    path = tmp_path / "recent.npz"
    model.save(path=path)
    original = path.read_bytes()
    with np.load(file=path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    assert model.extra.buffer[0, 4] == 20.0
    # Even a complete fill would contradict the clipped packets. A real
    # full-window recovery emits its raw reading without clipping.
    assert model.base.state.packet_buffer[0, 2] != 21.0
    original_short = model.extra.buffer.copy()
    for indices in (slice(4, 5), slice(None)):
        model.extra.buffer[0, indices] = 21.0
        with pytest.raises(ValueError, match="admission buffer"):
            CoupledForecaster.load(
                path=_archive(arrays={**arrays, "cpl_buffer": model.extra.buffer}), backend=backend
            )
        with pytest.raises(ValueError, match="admission buffer"):
            model.save(path=path)
        assert path.read_bytes() == original
        model.extra.buffer[:] = original_short
    clean = CoupledForecaster.load(path=path, backend=backend)
    clean.extra.reference_scale[0] *= 2
    with pytest.raises(ValueError, match="reference_scale"):
        clean.save(path=path)
    assert path.read_bytes() == original
    clean = CoupledForecaster.load(path=path, backend=backend)
    for candidate in (model, clean):
        candidate.observe(timestamp=9, observations={"x": 21.0})
    assert clean.predict(delta_t=1) == model.predict(delta_t=1)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_short_admission_window_and_reanchors(tmp_path: Path, backend: str) -> None:
    model = CoupledForecaster(capacity=3, horizons=(1,), width=25, backend=backend)
    for role in ("state", "exogenous", "sink"):
        model.register(name=role, role=role)
    path = tmp_path / "window.npz"
    for length in (8, 79):
        for tick in range(model.base.count, length):
            model.observe(timestamp=tick, observations=dict.fromkeys(model.registry, 10.0))
        model.save(path=path)
        original = path.read_bytes()
        with np.load(file=path, allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        for j in model.registry.values():
            model.extra.buffer[j, 2:6] = 1e6
            with pytest.raises(ValueError):
                CoupledForecaster.load(
                    path=_archive(arrays={**arrays, "cpl_buffer": model.extra.buffer}),
                    backend=backend,
                )
            with pytest.raises(ValueError):
                model.save(path=path)
            assert path.read_bytes() == original
            model.extra.buffer[j, :] = 10.0
        clean = CoupledForecaster.load(path=path, backend=backend)
        clean.observe(timestamp=length, observations=dict.fromkeys(model.registry, 10.0))
        assert clean.predict(delta_t=0) == dict.fromkeys(model.registry, 10.0)
    # A real recovery after a gap replaces all seven short entries at once.
    for tick in range(model.base.count, model.base.count + 8):
        model.observe(timestamp=tick, observations={})
    model.observe(timestamp=model.base.count, observations={"state": 11.0})
    assert np.all(model.extra.buffer[model.registry["state"]] == 11.0)
    model.save(path=path)
    clean = CoupledForecaster.load(path=path, backend=backend)
    assert clean.predict(delta_t=0)["state"] == 11.0


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_disturbance_requires_a_trained_real_state(backend: str, tmp_path: Path) -> None:
    model = CoupledForecaster(capacity=5, horizons=(1,), backend=backend)
    for role in ("state", "sink", "control", "exogenous"):
        model.register(name=role, role=role)
    model.register(name="cold")
    readings = {name: 1.0 for name in model.registry if name != "cold"}
    path = tmp_path / "roles.npz"
    for t in range(210):
        model.observe(timestamp=t, observations=readings)
        if t == 25:
            model.fusion.dist_count[0] = 1
            with pytest.raises(ValueError):
                model.save(path=path)
            model.fusion.dist_count[0] = 0
    assert model.fusion.dist_count[0] > 0
    model.save(path=path)
    restored = CoupledForecaster.load(path=path, backend=backend)
    assert restored.disturbances() == model.disturbances()
    for name in ("sink", "control", "exogenous", "cold"):
        j = model.registry[name]
        assert restored.disturbances()[name] is None
        model.fusion.dist_count[j] = 1
        with pytest.raises(ValueError):
            model.save(path=path)
        model.fusion.dist_count[j] = 0


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_long_gap_backfill_and_sparse_clocks_survive_migration(
    backend: str, tmp_path: Path
) -> None:
    model = CoupledForecaster(capacity=2, horizons=(1, 2), backend=backend)
    model.register(name="bit", kind="binary")
    model.register(name="level", role="control")
    path = tmp_path / "held.npz"
    for t in range(18):
        obs = {"bit": 0.0, "level": 1.0} if t < 4 else {}
        model.observe(timestamp=t, observations=obs)
    model.observe(timestamp=18, observations={"bit": 1.0, "level": 7.0})
    model.observe(timestamp=19, observations={}, learn={"level": 0.0})
    assert model.fusion.ring[5, 0] == 1.0
    assert model.base.state.history[5, 0] == 0.0
    model.save(path=path)
    restored = CoupledForecaster.load(path=path, backend=backend)
    np.testing.assert_array_equal(restored.fusion.ring, model.fusion.ring)
    with np.load(file=path, allow_pickle=False) as z:
        old = {key: z[key] for key in z.files if not key.startswith("fus_")}
    del old["ens_issued_scale"], old["cpl_forecast_ring"], old["cpl_history_starts"]
    meta = json.loads(str(old["metadata"]))
    del meta["forecast_history"]
    meta["format_version"] = 2
    old["metadata"] = np.array(json.dumps(meta))
    migrated = CoupledForecaster.load(path=_archive(arrays=old), backend=backend)
    assert np.all(migrated.fusion.ring_stamps == -1)
    for t in range(20, 24):
        migrated.save(path=path)
        migrated = CoupledForecaster.load(path=path, backend=backend)
        assert migrated.predict(delta_t=0) == model.predict(delta_t=0)
        migrated.observe(timestamp=t, observations={})


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_coupled_invalid_learner_state(warm: dict[str, Any], backend: str) -> None:
    for key, bad_value in (
        ("cpl_W", np.nan),
        ("cpl_P", np.inf),
        ("cpl_counts", -1),
        ("cpl_clock", 2.5),
        ("cpl_gate_clock", 360),
        ("cpl_clipped", 361),
        ("cpl_reference_scale", 0.0),
        ("fus_rW", np.inf),
        ("fus_eP", np.nan),
        ("fus_rate_labels", -1),
        ("fus_last_time", 9777),
        ("fus_last_obs", 9777),
    ):
        corrupt = warm[key].copy()
        corrupt.flat[0] = bad_value
        with pytest.raises(ValueError):
            CoupledForecaster.load(path=_archive(arrays={**warm, key: corrupt}), backend=backend)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_absolute_metrics_validate_on_load_and_atomic_save(
    warm: dict[str, Any], backend: str, tmp_path: Path
) -> None:
    """Even a single negative speed, deviation or error invalidates the archive."""
    path = tmp_path / "working.npz"
    model = CoupledForecaster.load(path=_archive(arrays=warm), backend=backend)
    model.save(path=path)
    saved = path.read_bytes()
    for name in ("step_speed", "eq_err", "eq_mad", "shadow_err", "shadow_frz", "shadow_age_err"):
        field = f"fus_{name}"
        tensor = warm[field].copy()
        for value in (-5e-324, -2.0):
            tensor.flat[0] = value
            with pytest.raises(ValueError, match=name):
                CoupledForecaster.load(
                    path=_archive(arrays={**warm, field: tensor}), backend=backend
                )
        for value in (0.0, 0.75):
            tensor.flat[0] = value
            restored = CoupledForecaster.load(
                path=_archive(arrays={**warm, field: tensor}), backend=backend
            )
            assert getattr(restored.fusion, name).flat[0] == value
        live = getattr(model.fusion, name)
        original = live.flat[0]
        live.flat[0] = -0.25
        with pytest.raises(ValueError, match=name):
            model.save(path=path)
        live.flat[0] = original
        assert path.read_bytes() == saved
        assert list(tmp_path.iterdir()) == [path]


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("version", [4, 5])
def test_retirement_clears_inactive_context_and_preserves_new_rows(
    tmp_path: Path, backend: str, version: int
) -> None:
    model = CoupledForecaster(backend=backend, capacity=2, horizons=(1, 3))
    model.register(name="old", kind="binary")
    model.register(name="peer", role="control")
    for t in range(8):
        model.observe(timestamp=t, observations={"old": float(t % 2), "peer": 1.0 + t})
    stale = model.extra.contexts.copy()
    assert np.any(stale)
    peer = model.predict(delta_t=1)["peer"]
    model.retire(name="old")
    assert model.predict(delta_t=1)["peer"] == peer
    assert np.all(model.extra.stamps < 0) and not np.any(model.extra.contexts)
    model.register(name="replacement", kind="binary")
    model.register(name="other")
    assert not np.any(model.extra.contexts)
    model.observe(timestamp=8, observations={"replacement": 0.0, "peer": 9.0})
    active = model.extra.stamps >= 0
    assert np.count_nonzero(active) == 1
    path = tmp_path / "clean.npz"
    model.save(path=path)
    with np.load(file=path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    assert not np.any(arrays["cpl_contexts"][~active])
    arrays["cpl_contexts"][~active, : stale.shape[1]] = stale[~active]
    if version == 4:
        del arrays["ens_issued_scale"], arrays["cpl_forecast_ring"], arrays["cpl_history_starts"]
        meta = json.loads(str(arrays["metadata"]))
        del meta["forecast_history"]
        meta["format_version"] = version
        arrays["metadata"] = np.array(json.dumps(meta))
    restored = CoupledForecaster.load(path=_archive(arrays=arrays), backend=backend)
    np.testing.assert_array_equal(restored.extra.contexts, model.extra.contexts)
    restored.save(path=path)
    with np.load(file=path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["cpl_contexts"], model.extra.contexts)
    for t in range(9, 15):
        reports = {"replacement": float(t % 2), "peer": 1.0 + t}
        model.observe(timestamp=t, observations=reports)
        restored.observe(timestamp=t, observations=reports)
    assert np.all(restored.extra.stamps >= 0)
    np.testing.assert_array_equal(restored.extra.contexts, model.extra.contexts)
    assert restored.predict(delta_t=1) == model.predict(delta_t=1)
    for name in tuple(restored.registry):
        restored.retire(name=name)
    restored.observe(timestamp=15, observations={})
    # A live row can be entirely zero. Only the stamp determines ownership.
    assert np.count_nonzero(restored.extra.stamps >= 0) == 1
    assert not np.any(restored.extra.contexts)
    restored.save(path=path)
    loaded = CoupledForecaster.load(path=path, backend=backend)
    np.testing.assert_array_equal(loaded.extra.stamps, restored.extra.stamps)


@pytest.mark.integration
def test_checkpoint_hold_predating_wrapped_history(tmp_path: Path) -> None:
    """An old anchor survives a rejection and an entire ring of missing reports."""
    model = EnsembleForecaster(capacity=1, horizons=(1,), backend=_BACKENDS[-1])
    model.register(name="x")
    for tick in range(6):
        model.observe(timestamp=tick, observations={"x": 2.0})
    model.observe(timestamp=6, observations={"x": 1000.0})
    assert model.state.rejections[0] == 1
    for tick in range(7, 7 + len(model.state.history)):
        model.observe(timestamp=tick, observations={})
    path = tmp_path / "stale.npz"
    model.save(path=path)
    restored = EnsembleForecaster.load(path=path, backend="numpy")
    assert restored.predict(delta_t=0) == {"x": 2.0}
    # Packet zero still witnesses the first report even though the history
    # window now contains only holds. The rejected outlier is not an extremum.
    with np.load(file=path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    for key, slot in (("packet_buffer", (0, 0)), ("first", (0,)), ("high", (0,))):
        changed = arrays[key].copy()
        changed[slot] = 3.0
        with pytest.raises(ValueError):
            EnsembleForecaster.load(path=_archive(arrays={**arrays, key: changed}), backend="numpy")
    restored.observe(timestamp=model.count, observations={"x": 2.5})
    assert restored.predict(delta_t=0) == {"x": 2.5}


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_coupled_forecast_and_admission_tensors(warm: dict[str, Any], backend: str) -> None:
    """One damaged cell must fail even on a cold channel or an older ring entry."""
    fields = (
        "current",
        "anchor_ring",
        "bases",
        "issued",
        "bounds",
        "blended_ring",
        "forecast_ring",
        "buffer",
        "trusted_buffer",
        "seed_buffer",
        "ewma_fast",
        "ewma_slow",
    )
    for name in fields:
        key = "cpl_" + name
        assert np.isfinite(warm[key].flat[0])
        for bad_value in (np.inf, np.nan):
            corrupt = warm[key].copy()
            corrupt.flat[0] = bad_value
            with pytest.raises(ValueError):
                CoupledForecaster.load(
                    path=_archive(arrays={**warm, key: corrupt}), backend=backend
                )
    for key, slot, bad_value in (
        ("cpl_stamps", (2,), -1),
        ("cpl_stamps", (2,), 357),
        ("cpl_bounds", (2, 0), -1),
        ("cpl_bases", (2, 1, 2), 0.0),
        ("cpl_issued", (2, 1, 2), 0.0),
        ("cpl_blended_ring", (2, 1, 2), 0.0),
        ("cpl_forecast_ring", (2, 2, 2), 0.0),
        ("cpl_forecast_ring", (2, 2, 0), np.nan),
        ("cpl_forecast_ring", (3, 2, 0), 100.0),
        ("cpl_history_starts", (0,), 359),
        ("cpl_history_starts", (2,), 360),
        ("cpl_current", (1, 1, 0), np.inf),
        ("cpl_current", (1, 0, 0), np.nan),
        ("cpl_current", (1, 0, 2), 100.0),
        ("cpl_ewma_slow", (1,), 1.0),
        ("cpl_seed_count", (0,), 0),
        ("cpl_reference_scale", (0,), 5e-324),
        ("cpl_reference_scale", (1,), 0.1),
        ("cpl_trusted_count", (0,), 0),
        ("cpl_pending_count", (0,), 4),
        ("cpl_raw_count", (0,), 359),
        ("fus_eq_labels", (0,), 100),
    ):
        corrupt = warm[key].copy()
        corrupt[slot] = bad_value
        with pytest.raises(ValueError):
            CoupledForecaster.load(path=_archive(arrays={**warm, key: corrupt}), backend=backend)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_rejected_sink_before_first_admission(tmp_path: Path, backend: str) -> None:
    """A rejected extreme is a counted report, but contributes no learner evidence."""
    model = CoupledForecaster(capacity=2, horizons=(1, 3), backend=backend)
    model.register(name="bit", kind="binary")
    model.register(name="y", role="sink")
    j = model.registry["y"]
    path = tmp_path / "startup.npz"
    for tick, value in enumerate((1e12 + 1, None, -1e200)):
        model.observe(timestamp=tick, observations={"bit": float(tick % 2), "y": value})
        model.save(path=path)
        model = CoupledForecaster.load(path=path, backend=backend)
        assert model.registry["y"] == j
        assert model.predict(delta_t=0) == {"bit": float(tick % 2), "y": None}
        assert model.base.state.packets[j] == model.extra.quarantined[j] == 0
        assert model.extra.seed_count[j] == model.extra.trusted_count[j] == 0
        for counter in (model.extra.raw_count, model.extra.rejected_extreme, model.extra.clipped):
            assert counter[j] == (2 if tick == 2 else 1)

    saved = path.read_bytes()
    for counter in (model.extra.raw_count, model.extra.rejected_extreme, model.extra.clipped):
        counter[j] -= 1
        with pytest.raises(ValueError):
            model.save(path=path)
        assert path.read_bytes() == saved
        counter[j] += 1

    with np.load(file=path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    # Changing the role must not transfer the sink's rejection allowance.
    roles = arrays["roles"].copy()
    roles[j] = roles[model.registry["bit"]]
    with pytest.raises(ValueError):
        CoupledForecaster.load(path=_archive(arrays={**arrays, "roles": roles}), backend=backend)
    for key, slot, value in (
        ("cpl_seed_buffer", (j, 0), 1.0),
        ("cpl_quarantined", (j,), 1),
        ("cpl_W", (0, j, 0), 0.5),
    ):
        corrupt = arrays[key].copy()
        corrupt[slot] = value
        with pytest.raises(ValueError):
            CoupledForecaster.load(path=_archive(arrays={**arrays, key: corrupt}), backend=backend)

    # Earlier writers could persist these rejections before public forecast
    # history was available. Resume from that state at the acceptance boundary.
    del arrays["ens_issued_scale"], arrays["cpl_forecast_ring"], arrays["cpl_history_starts"]
    meta = json.loads(str(arrays["metadata"]))
    del meta["forecast_history"]
    meta["format_version"] = 4
    arrays["metadata"] = np.array(json.dumps(meta))
    model = CoupledForecaster.load(path=_archive(arrays=arrays), backend=backend)
    assert model.extra.rejected_extreme[j] == model.extra.raw_count[j] == 2
    model.observe(timestamp=3, observations={"y": 1e12})
    model.save(path=path)
    model = CoupledForecaster.load(path=path, backend=backend)
    assert model.predict(delta_t=0)["y"] == 1e12
    model.retire(name="y")
    model.register(name="replacement")
    model.save(path=path)
    model = CoupledForecaster.load(path=path, backend=backend)
    assert (
        model.extra.raw_count[j] == model.extra.rejected_extreme[j] == model.extra.clipped[j] == 0
    )


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_first_admission_sets_exact_scale_before_restore_or_replacement(
    cls: type[EnsembleForecaster] | type[CoupledForecaster], backend: str, tmp_path: Path
) -> None:
    model = cls(capacity=1, width=25, horizons=(1,), backend=backend)
    model.register(name="old", role="control")
    model.observe(timestamp=0, observations={"old": -20.0})
    model.retire(name="old")
    model.register(name="active", role="control")
    model.register(name="cold", role="control")
    for tick in range(1, 10):
        model.observe(timestamp=tick, observations={"active": 29.0 + tick})
    path = tmp_path / "scale.npz"
    model.save(path=path)
    saved = path.read_bytes()
    with np.load(file=path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    base = model.base if isinstance(model, CoupledForecaster) else model
    key = "ens_scale" if cls is CoupledForecaster else "scale"
    for name, expected in (("active", 1.5), ("cold", 1.0)):
        slot = model.registry[name]
        assert base.state.scale[slot] == expected
        for wrong in (np.nextafter(expected, np.inf), 5e-324, 1e12):
            base.state.scale[slot] = wrong
            stream = _archive(arrays={**arrays, key: base.state.scale})
            with pytest.raises(ValueError, match="scale"):
                cls.load(path=stream, backend=backend)
            assert not stream.closed
            with pytest.raises(ValueError, match="scale"):
                model.save(path=path)
            assert path.read_bytes() == saved
            base.state.scale[slot] = expected
    restored = cls.load(path=path, backend=backend)
    for continuing in (model, restored):
        continuing.observe(timestamp=10, observations={"active": 39.0, "cold": 0.0})
    assert restored.predict(delta_t=1) == model.predict(delta_t=1)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_persistence_units_match_each_origin_before_load_or_replace(
    tmp_path: Path, backend: str, cls: type[EnsembleForecaster] | type[CoupledForecaster]
) -> None:
    path = tmp_path / "units.npz"
    prefix = "ens_" if cls is CoupledForecaster else ""
    for value in (5e-324, -1e-120, 0.0, float(np.finfo(float).max)):
        model = cls(capacity=1, width=25, horizons=(1, 3), backend=backend)
        model.register(name="x", role="control")
        model.observe(timestamp=0, observations={"x": value})
        model.observe(timestamp=1, observations={})
        model.save(path=path)
        saved = path.read_bytes()
        base = model.base if isinstance(model, CoupledForecaster) else model
        with np.load(file=path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        codes = base.state.issued_scale
        # Each horizon retains both origins. At the latest origin the
        # untrained blend uses the persistence forecast as well.
        for row, h, arm in ((0, 0, 0), (1, 1, 0), (1, 0, ISSUED_ARMS)):
            original = codes[row, h, 0]
            codes[row, h, 0] ^= 1 << (arm * SCALE_BITS)
            stream = _archive(arrays={**arrays, prefix + "issued_scale": codes})
            with pytest.raises(ValueError, match="issued_scale"):
                cls.load(path=stream, backend=backend)
            assert not stream.closed
            with pytest.raises(ValueError, match="issued_scale"):
                model.save(path=path)
            assert path.read_bytes() == saved
            codes[row, h, 0] = original
        # The rounded mantissa also has to match, even within a single ULP.
        past = arrays[prefix + "issued"]
        with np.errstate(under="ignore"):
            past[0, 0, 0, 0] = np.nextafter(past[0, 0, 0, 0], np.float32(np.inf))
        with pytest.raises(ValueError, match="issued_scale"):
            cls.load(path=_archive(arrays=arrays), backend=backend)
        restored = cls.load(path=path, backend=backend)
        assert restored.predict(delta_t=1) == model.predict(delta_t=1)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_raw_float32_persistence_survives_migration_and_a_new_scaled_issue(
    tmp_path: Path, backend: str, cls: type[EnsembleForecaster] | type[CoupledForecaster]
) -> None:
    path = tmp_path / "raw.npz"
    prefix = "ens_" if cls is CoupledForecaster else ""
    model = cls(capacity=1, width=25, horizons=(1, 3), backend=backend)
    model.register(name="x", role="control")
    value = -1e-43
    model.observe(timestamp=0, observations={"x": value})
    model.save(path=path)
    with np.load(file=path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    # The earlier writer rounded the constant first issue directly to float32.
    with np.errstate(under="ignore"):
        raw = np.float32(value)
    assert float(raw) != value and raw != 0
    del arrays[prefix + "issued_scale"]
    arrays[prefix + "issued"][0] = raw
    arrays[prefix + "current"][:] = raw
    meta = json.loads(str(arrays["metadata"]))
    meta["format_version"] = 4 if cls is CoupledForecaster else 2
    if cls is CoupledForecaster:
        del arrays["cpl_forecast_ring"], arrays["cpl_history_starts"]
        del meta["forecast_history"], meta["observation_guard"]
        arrays["cpl_bases"][0] = raw
        arrays["cpl_current"][0] = raw
    arrays["metadata"] = np.array(json.dumps(meta))
    with np.errstate(all="raise"):
        restored = cls.load(path=_archive(arrays=arrays), backend=backend)
        restored.observe(timestamp=1, observations={})
        restored.save(path=path)
        loaded = cls.load(path=path, backend=backend)
        base = loaded.base if isinstance(loaded, CoupledForecaster) else loaded
        assert base.state.issued[0, 0, 0, 0] == raw
        assert base.state.issued_scale[0, 0, 0] == 0
        assert base.state.issued_scale[1, 0, 0] != 0


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_binary_forecasts_and_scaled_base_must_agree(tmp_path: Path, backend: str) -> None:
    """Exercise a missing binary report and a base forecast outside float32 range."""
    model = CoupledForecaster(capacity=2, horizons=(1, 3), backend=backend)
    model.register(name="bit", kind="binary")
    model.register(name="x", role="control")
    for tick in range(8):
        model.observe(
            timestamp=tick,
            observations={"bit": None if tick == 6 else float(tick % 2), "x": 1e200},
        )
    path = tmp_path / "forecasts.npz"
    model.save(path=path)
    model = CoupledForecaster.load(path=path, backend=backend)
    assert model.base.predict(delta_t=1) == model.predict(delta_t=1, arm="base")
    assert model.base.state.issued_scale[3, 0, 1] != 0
    saved = path.read_bytes()
    with np.load(file=path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    # Row two is held at the previous binary value. Even an in-domain edit
    # to its anchor or to the newest base candidate changes a public result.
    for key, slot, bad in (
        ("cpl_forecast_ring", (2, 0, 0), 0.0),
        ("cpl_forecast_ring", (2, 1, 0), 42.0),
        ("cpl_bases", (2, 0, 0), -0.01),
        ("cpl_issued", (2, 0, 0), 42.0),
        ("cpl_blended_ring", (2, 0, 0), -0.01),
        ("cpl_current", (1, 0, 0), 42.0),
        ("ens_current", (-1, 0, 0), 0.125),
        ("ens_current", (-1, 0, 1), 0.5 * float(arrays["ens_current"][-1, 0, 1])),
    ):
        tensor = model.base.state.current if key == "ens_current" else getattr(model.extra, key[4:])
        original = tensor[slot]
        assert original != bad
        corrupt = arrays[key].copy()
        corrupt[slot] = bad
        with pytest.raises(ValueError):
            CoupledForecaster.load(path=_archive(arrays={**arrays, key: corrupt}), backend=backend)
        tensor[slot] = bad
        with pytest.raises(ValueError):
            model.save(path=path)
        assert path.read_bytes() == saved
        tensor[slot] = original


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_v5_requires_complete_forecast_history(warm: dict[str, Any], backend: str) -> None:
    """Neither a partial group nor whole-group removal can erase issued forecasts."""
    fields = ("forecast_history", "cpl_forecast_ring", "cpl_history_starts")
    for count in range(1, len(fields) + 1):
        for missing in combinations(fields, count):
            arrays = dict(warm)
            meta = json.loads(str(warm["metadata"]))
            for field in missing:
                if field == "forecast_history":
                    del meta[field]
                else:
                    del arrays[field]
            arrays["metadata"] = np.array(json.dumps(meta))
            stream = _archive(arrays=arrays)
            with pytest.raises(ValueError, match="forecast history"):
                CoupledForecaster.load(path=stream, backend=backend)
            assert not stream.closed


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_forecast_ownership_after_migration_and_retirement(
    warm: dict[str, Any], backend: str, tmp_path: Path
) -> None:
    """Origins predating a v3 migration stay unavailable across save and retirement."""
    earlier = {
        key: value
        for key, value in warm.items()
        if not key.startswith(("fus_dist_", "fus_shadow_age_", "fus_shadow_long_"))
    }
    del earlier["roles"], earlier["ens_issued_scale"], earlier["cpl_observation_guard"]
    del earlier["cpl_forecast_ring"], earlier["cpl_history_starts"]
    meta = json.loads(str(earlier["metadata"]))
    del meta["forecast_history"], meta["observation_guard"]
    meta["format_version"] = 3
    earlier["metadata"] = np.array(json.dumps(meta))
    model = CoupledForecaster.load(path=_archive(arrays=earlier), backend=backend)
    path = tmp_path / "updated.npz"
    model.save(path=path)
    model = CoupledForecaster.load(path=path, backend=backend)
    old = model.error(delta_t=1)["x"]
    base = model.error(delta_t=1, arm="base")["x"]
    assert old is not None and old.residual is None and old.z_score is None
    assert base is not None and base.residual is not None
    model.observe(timestamp=-40, observations={"x": 1.0})
    issued = model.predict(delta_t=1)["x"]
    assert issued is not None
    model.retire(name="u")
    model.register(name="replacement")
    model.register(name="cold")
    model.register(name="grow")
    model.save(path=path)
    model = CoupledForecaster.load(path=path, backend=backend)
    model.observe(timestamp=-39, observations={"x": 1.0, "replacement": 2.5})
    new = model.error(delta_t=1)["x"]
    assert new is not None and new.residual == 1.0 - issued
    old = model.error(delta_t=3)["x"]
    assert old is not None and old.residual is None and old.z_score is None
    assert model.error(delta_t=1)["replacement"] is None
    model.save(path=path)
    assert CoupledForecaster.load(path=path, backend=backend).error(delta_t=1)["x"] == new


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_pending_window_and_retained_samples_after_reanchor(backend: str, tmp_path: Path) -> None:
    model = CoupledForecaster(capacity=1, horizons=(1, 3), backend=backend)
    model.register(name="x")
    path = tmp_path / "pending.npz"
    baseline_ticks = 24
    pending_ticks = model.extra.pending_buffer.shape[1] - 1
    for tick in range(baseline_ticks + pending_ticks):
        model.observe(timestamp=tick, observations={"x": 2.5 if tick < baseline_ticks else 6.0})
    model.save(path=path)
    model = CoupledForecaster.load(path=path, backend=backend)
    assert model.extra.pending_count[0] == pending_ticks
    with np.load(file=path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    arrays["cpl_pending_buffer"][0, pending_ticks - 1] = np.nan
    with pytest.raises(ValueError, match="pending_buffer"):
        CoupledForecaster.load(path=_archive(arrays=arrays), backend=backend)
    for bad in (2.5, -6.0, 1e6):
        arrays["cpl_pending_buffer"][0, pending_ticks - 1] = bad
        with pytest.raises(ValueError, match="pending_buffer"):
            CoupledForecaster.load(path=_archive(arrays=arrays), backend=backend)
    model.observe(timestamp=baseline_ticks + pending_ticks, observations={"x": 6.0})
    assert model.extra.pending_count[0] == 0
    model.save(path=path)
    assert CoupledForecaster.load(path=path, backend=backend).predict(delta_t=0)["x"] == 6.0
    model.extra.buffer[0, :2] = 2.5
    with pytest.raises(ValueError, match="admission buffer"):
        model.save(path=path)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_v4_checkpoint_without_shadow_noise_loads_with_zero_default(
    warm: dict[str, Any], backend: str
) -> None:
    """Format-v4 checkpoints predating fus_shadow_noise load cleanly with 0.0 defaults and
    fall back to shadow_err in trust evaluation, while current v5 requires fus_shadow_noise."""
    stripped_v5 = {k: v for k, v in warm.items() if k != "fus_shadow_noise"}
    with pytest.raises(ValueError, match="missing tensor shadow_noise"):
        CoupledForecaster.load(path=_archive(arrays=stripped_v5), backend=backend)

    v4 = dict(stripped_v5)
    del v4["ens_issued_scale"], v4["cpl_forecast_ring"], v4["cpl_history_starts"]
    del v4["cpl_observation_guard"]
    meta = json.loads(str(v4["metadata"]))
    del meta["forecast_history"], meta["observation_guard"]
    meta["format_version"] = 4
    v4["metadata"] = np.array(json.dumps(meta))
    restored = CoupledForecaster.load(path=_archive(arrays=v4), backend=backend)
    assert np.all(restored.fusion.shadow_noise == 0.0)
    # Rollout and trust computation fall back seamlessly to shadow_err.
    pred = restored.rollout(hold={"u": 1.0}).at(t=15.0)["x"]
    assert pred is not None and np.isfinite(pred)

