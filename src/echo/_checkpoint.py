"""Shared forecaster configuration and local checkpoint contracts."""

from __future__ import annotations

import json
import math
import os
import tempfile
import zipfile
import zlib
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import Context
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from struct import Struct
from tokenize import TokenError
from typing import IO, Any, BinaryIO, Protocol, TypedDict, cast

import numpy as np
import numpy.typing as npt
from numpy.lib.npyio import NpzFile

from echo._fusion_config import NPOOL
from echo._numeric import F64_MAX, checked_choice, checked_items, checked_length

ENSEMBLE_VERSION = 3
COUPLED_VERSION = 5
_MAX_MEMBERS = 256
_MAX_DIRECTORY = 1024**2
_ZIP_LOCAL_MAGIC = b"PK\x03\x04"
# ZIP APPNOTE 4.3.12–16. Read only the fixed parts of directory entries,
# including the three lengths of their variable fields.
_ZIP_ENTRY = Struct("<4s24x3H12x")
_ZIP_END = Struct("<4s4H2IH")
_ZIP_END_MAGIC = b"PK\x05\x06"
_ZIP64_LOCATOR = Struct("<4sIQI")
_ZIP64_END = Struct("<4sQ2H2I4Q")
_ZIP64_BODY_SIZE = _ZIP64_END.size - Struct("<4sQ").size
_ZIP_MAX_COMMENT = (1 << 16) - 1
_MAX_METADATA = 1024**2
_MAX_MEMBER = 256 * 1024**2
_MAX_EXPANDED = 512 * 1024**2
_MAX_HEADER = 10_000
_NPY_V1 = b"\x93NUMPY\x01\x00"
_NPY_V2 = b"\x93NUMPY\x02\x00"
_NPY_PREFIX_SIZE = len(_NPY_V1)
_MAX_COUNT = (1 << 63) - 1
_MAX_HORIZON = 1439
_SUPPORTED = {
    "echo.ensemble": (1, 2, ENSEMBLE_VERSION),
    "causal_online_suite": (1,),
    "echo.coupled": (1, 2, 3, 4, COUPLED_VERSION),
    "coupled4g": (6, 7, 8),
}


# NumPy's scalar bit width is immaterial at the constructor boundary.
type IntegerSetting = int | np.integer[Any]
type NumberSetting = float | np.floating[Any] | np.integer[Any]
type Horizons = Sequence[IntegerSetting] | npt.NDArray[np.integer[Any]]


class Config(TypedDict):
    """Constructor fields serialized by both forecasters."""

    capacity: int
    horizons: list[int]
    width: int
    stride: int
    learning_rate: float
    half_life: float
    risk_decay: float
    gate: bool
    ridge: float
    max_capacity: int | None


@dataclass(frozen=True, slots=True)
class Metadata:
    """Checked, archive-local values for constructing and adopting the model."""

    format: str
    version: int
    config: Config
    registry: dict[str, int]
    generations: dict[str, int]
    next_generation: int
    timestamp: int | None
    count: int
    binary: npt.NDArray[np.bool_]
    roles: npt.NDArray[np.uint8] | None
    budget: float
    lam: float
    fast_decay: float
    gate_alpha: float
    observation_guard: bool
    inputs: dict[str, tuple[str, ...]] | None = None
    guard_while_frozen: bool = False


def _check_header(member: IO[bytes], size: int, metadata: bool) -> tuple[int, ...]:
    """Check embedded shape arithmetic before allowing NumPy to allocate an array."""
    magic = member.read(_NPY_PREFIX_SIZE)
    if magic not in (_NPY_V1, _NPY_V2):
        raise ValueError("invalid checkpoint array header")
    width = 2 if magic == _NPY_V1 else 4
    raw = member.read(width)
    length = int.from_bytes(raw, byteorder="little")
    overhead = _NPY_PREFIX_SIZE + width + length
    if len(raw) != width or length > _MAX_HEADER or overhead > size:
        raise ValueError("invalid checkpoint header length")
    body = member.read(length)
    # NPY v1 and v2 headers are padded Python literals. A raw null byte is
    # invalid source text and can interrupt tokenization before a syntax error.
    if len(body) != length or b"\x00" in body:
        raise ValueError("invalid checkpoint array header")
    header = BytesIO(raw + body)
    read = (
        np.lib.format.read_array_header_1_0 if width == 2 else np.lib.format.read_array_header_2_0
    )
    try:
        shape, _, dtype = read(header)
    except (
        TokenError,
        SyntaxError,
        LookupError,
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
        UserWarning,
        SyntaxWarning,
        DeprecationWarning,
        FutureWarning,
    ) as exc:
        # NumPy parses literals, normalizes legacy tokens and decodes dtype
        # descriptors here. Parser warnings can also be promoted to exceptions.
        raise ValueError("invalid checkpoint array header") from exc
    if metadata:
        if shape or dtype.kind != "U":
            raise ValueError("invalid checkpoint metadata array")
    elif len(shape) > 4 or dtype.kind not in "bfiu" or dtype.itemsize > 8:
        raise ValueError("invalid checkpoint numeric array")
    if any(d < 0 or d > _MAX_MEMBER for d in shape) or (
        math.prod(shape) * dtype.itemsize != size - overhead
    ):
        raise ValueError("invalid checkpoint payload size")
    return shape


def _zip_record(*, source: BinaryIO, offset: int, layout: Struct) -> tuple[Any, ...]:
    """Read a single fixed-size ZIP record without following unchecked lengths."""
    if offset < 0:
        raise ValueError("invalid checkpoint ZIP offset")
    source.seek(offset)
    data = source.read(layout.size)
    if len(data) != layout.size:
        raise ValueError("truncated checkpoint ZIP record")
    return layout.unpack(data)


def _check_directory(*, source: BinaryIO) -> None:
    """Bound directory bytes and actual entries before ZipFile creates any ZipInfo."""
    source.seek(0)
    if source.read(len(_ZIP_LOCAL_MAGIC)) != _ZIP_LOCAL_MAGIC:
        raise ValueError("missing checkpoint ZIP header at offset zero")
    source.seek(0, os.SEEK_END)
    end = source.tell() - _ZIP_END.size
    footer = _zip_record(source=source, offset=end, layout=_ZIP_END)
    if footer[0] != _ZIP_END_MAGIC or footer[-1]:
        # A ZIP archive comment follows its end record. Search only the
        # maximum possible comment and the fixed record itself.
        start = max(0, end - _ZIP_MAX_COMMENT)
        source.seek(start)
        tail = source.read(end - start + _ZIP_END.size)
        index = tail.rfind(_ZIP_END_MAGIC)
        if index < 0 or index + _ZIP_END.size > len(tail):
            raise ValueError("missing checkpoint ZIP directory")
        footer = _ZIP_END.unpack_from(tail, index)
        if start + index + footer[-1] != end:
            raise ValueError("invalid checkpoint ZIP comment")
        end = start + index

    _, disk, first_disk, local_count, count, size, offset, _ = footer
    if end >= _ZIP64_LOCATOR.size:
        locator = _zip_record(
            source=source, offset=end - _ZIP64_LOCATOR.size, layout=_ZIP64_LOCATOR
        )
        if locator[0] == b"PK\x06\x07":
            end -= _ZIP64_LOCATOR.size + _ZIP64_END.size
            if locator[1:] != (0, end, 1):
                raise ValueError("invalid checkpoint ZIP64 locator")
            wide = _zip_record(source=source, offset=end, layout=_ZIP64_END)
            if wide[0] != b"PK\x06\x06" or wide[1] != _ZIP64_BODY_SIZE:
                raise ValueError("invalid checkpoint ZIP64 directory")
            # Each ordinary field must agree with its wider counterpart
            # unless its width-specific all-ones sentinel redirects the reader.
            for narrow, full, sentinel in zip(
                footer[1:7], wide[4:], (0xFFFF,) * 4 + (0xFFFFFFFF,) * 2, strict=True
            ):
                if narrow not in (full, sentinel):
                    raise ValueError("inconsistent checkpoint ZIP64 directory")
            disk, first_disk, local_count, count, size, offset = wide[4:]

    if disk or first_disk or local_count != count or not 0 < count <= _MAX_MEMBERS:
        raise ValueError("invalid checkpoint member count")
    if size > _MAX_DIRECTORY or offset + size != end:
        raise ValueError("invalid checkpoint directory size")
    # ZipFile walks the declared byte range even if the reported entry count
    # is too low. Each header must fit and together they must exhaust the range.
    for _ in range(count):
        if offset + _ZIP_ENTRY.size > end:
            raise ValueError("truncated checkpoint directory")
        magic, name_size, extra_size, comment_size = _zip_record(
            source=source, offset=offset, layout=_ZIP_ENTRY
        )
        if magic != b"PK\x01\x02":
            raise ValueError("invalid checkpoint directory entry")
        offset += _ZIP_ENTRY.size + name_size + extra_size + comment_size
    if offset != end:
        raise ValueError("inconsistent checkpoint member count")


def _check_archive(source: BinaryIO) -> dict[str, tuple[int, ...]]:
    """Bound member counts and expanded data, including unused legacy arrays."""
    _check_directory(source=source)
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        if not 0 < len(members) <= _MAX_MEMBERS:
            raise ValueError("invalid checkpoint member count")
        if sum(entry.file_size for entry in members) > _MAX_EXPANDED:
            raise ValueError("checkpoint expanded size exceeds budget")
        shapes: dict[str, tuple[int, ...]] = {}
        for entry in members:
            key = entry.filename.removesuffix(".npy")
            if not key.isidentifier() or entry.filename != key + ".npy" or key in shapes:
                raise ValueError("invalid or duplicate checkpoint member")
            if (
                entry.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED)
                or entry.flag_bits & 1
            ):
                raise ValueError("unsupported checkpoint compression")
            metadata = key == "metadata"
            if entry.file_size > (_MAX_METADATA if metadata else _MAX_MEMBER):
                raise ValueError("checkpoint member exceeds size budget")
            with archive.open(entry) as member:
                shapes[key] = _check_header(member=member, size=entry.file_size, metadata=metadata)
        if "metadata" not in shapes:
            raise ValueError("missing checkpoint metadata")
        return shapes


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate checkpoint metadata key")
    return out


def _mapping(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"invalid checkpoint {field}")
    # _object only constructs dictionaries with JSON string keys.
    return cast(dict[str, object], value)


def _integer(value: object, field: str, minimum: int = 0, maximum: int = _MAX_COUNT) -> int:
    # Timedeltas subclass np.integer but are not dimensionless integer counts.
    if isinstance(value, np.integer) and not isinstance(value, np.timedelta64):
        value = int(cast(IntegerSetting, value))
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"invalid {field}: expected an integer in [{minimum}, {maximum}]")
    return int(value)


def number(value: object, field: str, *, positive: bool = False) -> float:
    """Validate tuning parameters before exposing ordinary Python floats to the kernels."""
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(
        value, (float, int, np.floating, np.integer)
    ):
        raise ValueError(f"invalid {field}: expected a real number")
    try:
        result = float(cast(NumberSetting, value))
    except OverflowError as exc:
        raise ValueError(f"invalid {field}: expected a finite number") from exc
    if not math.isfinite(result) or result < 0.0 or (positive and result == 0.0):
        sign = "positive" if positive else "nonnegative"
        raise ValueError(f"invalid {field}: expected a finite {sign} number")
    return result


def backend_name(*, value: object) -> str:
    """Reject array-like selectors and compare only immutable built-in strings."""
    return checked_choice(
        value=value,
        choices=("auto", "numpy", "numba"),
        message="backend must be one of 'auto', 'numba', 'numpy'",
    )


def risk_mix(*, value: object) -> float:
    """Validate the fast-profile share at construction and checkpoint restore."""
    lam = number(value=value, field="lam")
    if lam > 1.0:
        raise ValueError("invalid lam: expected a number in [0, 1]")
    return lam


def configuration(cfg: Mapping[str, object]) -> Config:
    """Normalize constructor and decoded JSON values without lossy integer conversions."""
    capacity = _integer(value=cfg.get("capacity"), field="capacity", minimum=1)
    width = _integer(value=cfg.get("width"), field="width", minimum=25)
    # The oldest window lag is multiplied in signed 64-bit arithmetic by Numba.
    stride = _integer(
        value=cfg.get("stride"), field="stride", minimum=1, maximum=_MAX_COUNT // (width - 1)
    )
    raw = cfg.get("horizons")
    if (
        not isinstance(raw, (Sequence, np.ndarray))
        or isinstance(raw, (str, bytes, bytearray))
        or (isinstance(raw, np.ndarray) and raw.ndim != 1)
    ):
        raise ValueError("invalid horizons: expected a one-dimensional sequence")
    # The sequence's elements are untrusted until checked individually.
    values = cast(Sequence[object], raw)
    count = checked_length(value=values, field="horizons", limit=_MAX_HORIZON)
    if not count:
        raise ValueError(f"invalid horizons: expected 1 to {_MAX_HORIZON} entries")
    horizons: list[int] = []
    for item in checked_items(value=values, field="horizons", count=count):
        horizon = _integer(value=item, field="horizons", minimum=1, maximum=_MAX_HORIZON)
        if horizons and horizon <= horizons[-1]:
            raise ValueError("invalid horizons: expected strictly increasing integers")
        horizons.append(horizon)
    max_capacity = cfg.get("max_capacity")
    if max_capacity is not None:
        max_capacity = _integer(value=max_capacity, field="max_capacity", minimum=capacity)
    gate = cfg.get("gate")
    if not isinstance(gate, (bool, np.bool_)):
        raise ValueError("invalid gate: expected a boolean")
    ridge = number(value=cfg.get("ridge"), field="ridge", positive=True)
    if not math.isfinite(1.0 / ridge):
        raise ValueError("invalid ridge: expected a finite reciprocal")
    return Config(
        capacity=capacity,
        horizons=horizons,
        width=width,
        stride=stride,
        gate=bool(cast(bool | np.bool_, gate)),
        learning_rate=number(value=cfg.get("learning_rate"), field="learning_rate", positive=True),
        half_life=number(value=cfg.get("half_life"), field="half_life", positive=True),
        risk_decay=number(value=cfg.get("risk_decay"), field="risk_decay", positive=True),
        ridge=ridge,
        max_capacity=max_capacity,
    )


def _configuration(raw: object, current: bool, coupled: bool) -> Config:
    cfg = _mapping(value=raw, field="config")
    if current and "max_capacity" not in cfg:
        raise ValueError("missing checkpoint max_capacity")
    config = configuration(cfg=cfg)
    if coupled and config["gate"]:
        raise ValueError("invalid checkpoint gate")
    # Bound reconstruction independently of the supplied array sizes. Include
    # history, forecast rings, per-horizon matrices and the cubic fusion heads.
    h = len(config["horizons"])
    b = config["horizons"][-1] + 1
    d = config["capacity"]
    width = config["width"]
    cells = (10_081 + b) * (2 * d + 1) + 24 * width + d * 64 + h * d * (1600 + 2 * width + 7 * b)
    if coupled:
        features = NPOOL + 2 * d
        cells += d * ((2 * d + 2) ** 2 + (d + 1) ** 2 + 8 * d + 256)
        cells += h * features * (features + d) + b * (features + 3 * d + 1) + h * d * (4 * b + 32)
    if cells * 8 > _MAX_EXPANDED:
        raise ValueError("checkpoint dimensions exceed state budget")
    return config


def validate_counts(*, count: int, **counters: npt.NDArray[np.int64]) -> None:
    """Check monotone counters against the observation clock before any kernel update."""
    for name, values in counters.items():
        if np.any((values < 0) | (values > count)):
            raise ValueError(f"invalid tensor {name}")


def validate_cold_slots(
    *,
    cold: npt.NDArray[np.bool_],
    fields: Mapping[str, npt.NDArray[Any]],
    references: Mapping[str, npt.NDArray[Any]],
    axes: Mapping[str, int],
) -> None:
    """A never-used or retired target must match its own initialized prior."""
    slots = np.flatnonzero(cold)
    if not slots.size:
        return
    for name, axis in axes.items():
        values = np.moveaxis(fields[name], source=axis, destination=0)
        fresh = np.moveaxis(references[name], source=axis, destination=0)
        for j in slots:
            if not np.array_equal(values[j], fresh[j], equal_nan=True):
                raise ValueError(f"invalid tensor {name} on a cold channel")


def validate_clock(
    *,
    metadata: Metadata,
    name: str,
    clock: npt.NDArray[np.float64],
    updates: npt.NDArray[np.int64],
    ages: npt.NDArray[np.float64],
    last_time: npt.NDArray[np.float64],
) -> None:
    """A learning tick needs a report and evidence at or before its origin.

    Ordinary holds and frozen learning can make the clock older than the last
    report. A period reset clears rolling counts but retains their clocks.
    Earlier learners allowed longer holds. Their clocks survive migration,
    so today's training age cutoff cannot validate historical evidence.
    """
    count = metadata.count
    if not np.all((clock >= 0) & (clock <= last_time) & (clock == np.floor(clock))):
        raise ValueError(f"invalid tensor {name}")
    if np.any((updates > 0) & (clock == 0)):
        raise ValueError(f"invalid tensor {name} without a learning tick")
    span = len(ages)
    for hi, lag in enumerate(metadata.config["horizons"]):
        for j in np.flatnonzero(clock[hi]):
            tick = int(clock[hi, j])
            origin = tick - lag
            if origin < 0 or tick >= count or updates[hi, j] > origin + 1:
                raise ValueError(f"invalid tensor {name} for its horizon")
            if tick >= count - span and ages[tick % span, j] != 0:
                raise ValueError(f"invalid tensor {name} at a missing report")
            if origin >= count - span:
                age = float(ages[origin % span, j])
                if not 0.0 <= age <= origin:
                    raise ValueError(f"invalid tensor {name} at a missing origin")


def validate_finite(
    *, limit: float = F64_MAX, nonnegative: bool = False, **tensors: npt.NDArray[np.float64]
) -> None:
    """Reject nonfinite values and magnitudes unsafe for the next learner update."""
    lower = 0.0 if nonnegative else -limit
    for name, values in tensors.items():
        if values.size and not (lower <= np.min(values) and np.max(values) <= limit):
            raise ValueError(f"invalid tensor {name}")


def _metadata(
    z: NpzFile, coupled: bool, shapes: Mapping[str, tuple[int, ...]], role_count: int
) -> Metadata:
    raw = _mapping(
        value=json.loads(s=str(z["metadata"]), object_pairs_hook=_object), field="metadata"
    )
    tag = raw.get("format")
    version = _integer(value=raw.get("format_version"), field="format_version")
    accepted = (
        ("echo.coupled", "coupled4g") if coupled else ("echo.ensemble", "causal_online_suite")
    )
    if not isinstance(tag, str) or tag not in accepted or version not in _SUPPORTED[tag]:
        raise ValueError("explicit migration required")
    current = version == (COUPLED_VERSION if coupled else ENSEMBLE_VERSION)
    config = _configuration(raw=raw.get("config"), current=current, coupled=coupled)
    d = config["capacity"]
    base_prefix = "b_" if tag == "coupled4g" else ("ens_" if coupled else "")
    h = len(config["horizons"])
    b = config["horizons"][-1] + 1
    # Compare metadata-driven allocation axes against concrete array headers.
    expected = {
        "binary": (d,),
        base_prefix + "history": (10_081 + b, d),
        base_prefix + "d_weights": (h, d, 2 * config["width"] + 2),
        base_prefix + "issued": (b, h, d, 11),
    }
    if current or "roles" in shapes:
        expected["roles"] = (d,)
    for key, shape in expected.items():
        if shapes.get(key) != shape:
            raise ValueError(f"invalid {key} checkpoint dimensions")
    registry = {
        name: _integer(value=idx, field="registry", maximum=d - 1)
        for name, idx in _mapping(value=raw.get("registry"), field="registry").items()
    }
    if "" in registry or len(set(registry.values())) != len(registry):
        raise ValueError("invalid checkpoint registry")
    next_gen = _integer(value=raw.get("next_generation"), field="next_generation")
    generations = {
        name: _integer(value=index, field="generations", maximum=next_gen - 1)
        for name, index in _mapping(value=raw.get("generations"), field="generations").items()
    }
    if generations.keys() != registry.keys() or len(set(generations.values())) != len(registry):
        raise ValueError("invalid checkpoint generations")
    count = _integer(value=raw.get("count"), field="count", maximum=_MAX_COUNT - 1)
    stamp = raw["timestamp"]
    if stamp is not None:
        # The first timestamp must also fit the consecutive signed 64-bit clock.
        stamp = _integer(value=stamp, field="timestamp", minimum=-_MAX_COUNT - 1 + (count - 1))
    if (stamp is None) != (count == 0):
        raise ValueError("invalid checkpoint timestamp")
    flags = np.asarray(z["binary"])
    if flags.shape != (d,) or flags.dtype != np.bool_ or np.any(flags.view(np.uint8) > 1):
        raise ValueError("invalid checkpoint binary flags")
    roles = None
    if current or "roles" in z.files:
        roles = np.asarray(z["roles"])
        if roles.shape != (d,) or roles.dtype != np.uint8 or np.any(roles >= role_count):
            raise ValueError("invalid roles")
    for j in set(range(d)).difference(registry.values()):
        if flags[j] or (roles is not None and roles[j] != 0):
            raise ValueError("invalid unregistered checkpoint slot")
    guard_disabled = False
    enabled = raw.get("observation_guard", guard_disabled)
    if (
        type(enabled) is not bool
        or enabled != ("cpl_observation_guard" in z.files)
        or (enabled and not (coupled and current))
        or (coupled and current and "observation_guard" not in raw)
    ):
        raise ValueError("invalid observation guard metadata")
    guard_while_frozen_raw = raw.get("guard_while_frozen", False)
    if type(guard_while_frozen_raw) is not bool or (
        guard_while_frozen_raw and not (coupled and current)
    ):
        raise ValueError("invalid guard_while_frozen metadata")
    scale_key = base_prefix + "issued_scale"
    if (scale_key in z.files) != current:
        raise ValueError("invalid checkpoint issued_scale schema")
    if coupled and current:
        if not all(k in raw for k in ("lam", "fast_decay", "gate_alpha")):
            raise ValueError("incomplete coupled checkpoint metadata")
        if (
            raw.get("forecast_history") is not True
            or "cpl_forecast_ring" not in shapes
            or "cpl_history_starts" not in shapes
        ):
            raise ValueError("invalid coupled checkpoint forecast history")
    inputs: dict[str, tuple[str, ...]] | None = None
    if "inputs" in raw:
        if not (coupled and current):
            raise ValueError("invalid checkpoint inputs metadata")
        raw_inputs = _mapping(value=raw["inputs"], field="inputs")
        parsed_inputs: dict[str, tuple[str, ...]] = {}
        for target_name, raw_sources in raw_inputs.items():
            if target_name not in registry:
                raise ValueError("invalid checkpoint inputs target")
            if not isinstance(raw_sources, list):
                raise ValueError("invalid checkpoint inputs sources")
            seen_sources: set[str] = set()
            source_list: list[str] = []
            for src in cast(list[object], raw_sources):
                if not isinstance(src, str) or not src or src in seen_sources:
                    raise ValueError("invalid checkpoint inputs source")
                seen_sources.add(src)
                source_list.append(src)
            parsed_inputs[target_name] = tuple(source_list)
        inputs = parsed_inputs
    return Metadata(
        format=tag,
        version=version,
        config=config,
        registry=registry,
        generations=generations,
        next_generation=next_gen,
        timestamp=stamp,
        count=count,
        binary=flags,
        roles=roles,
        budget=number(value=raw.get("budget") if coupled else 0.0, field="budget"),
        lam=risk_mix(value=raw.get("lam", 0.0)),
        fast_decay=number(value=raw.get("fast_decay", 0.0), field="fast_decay"),
        gate_alpha=number(value=raw.get("gate_alpha", 0.0), field="gate_alpha"),
        observation_guard=enabled,
        inputs=inputs,
        guard_while_frozen=guard_while_frozen_raw,
    )


@contextmanager
def read(
    path: str | Path | BinaryIO, coupled: bool, role_count: int
) -> Generator[tuple[NpzFile, Metadata]]:
    """Preflight and load through the same file handle. Never permit pickled values."""
    try:
        with (
            Path(path).open("rb") if isinstance(path, (str, Path)) else nullcontext(path)
        ) as source:
            try:
                shapes = _check_archive(source=source)
            except NotImplementedError as exc:
                # ZIP readers use this for unsupported extraction versions and flags.
                raise ValueError("unsupported checkpoint archive format") from exc
            source.seek(0)
            # Decode only the validated archive. Generic format detection can
            # select an independent leading NPY array in a prefixed ZIP file.
            with NpzFile(
                fid=source, own_fid=False, allow_pickle=False, max_header_size=_MAX_HEADER
            ) as z:
                yield z, _metadata(z=z, coupled=coupled, shapes=shapes, role_count=role_count)
    except (
        KeyError,
        TypeError,
        OverflowError,
        RecursionError,
        zipfile.BadZipFile,
        EOFError,
        zlib.error,
    ) as exc:
        raise ValueError("invalid checkpoint archive or missing required field") from exc


class _Restore(Protocol):
    def __call__(self, *, path: Path, backend: str) -> object: ...


def write(
    path: str | Path, payload: Mapping[str, npt.NDArray[np.generic]], restore: _Restore
) -> None:
    """Replace a local checkpoint only after its reader can restore the complete archive."""
    if len(payload) > _MAX_MEMBERS or sum(a.nbytes for a in payload.values()) > _MAX_EXPANDED:
        raise ValueError("checkpoint exceeds aggregate budget")
    for name, a in payload.items():
        if a.nbytes > (_MAX_METADATA if name == "metadata" else _MAX_MEMBER):
            raise ValueError("checkpoint member exceeds size budget")
        if a.dtype.hasobject:
            raise ValueError("object arrays are not supported")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            temp_path = Path(tmp.name)
            # Early NumPy 2.x treats allow_pickle as a payload key. All values
            # above have already been checked for object dtypes.
            np.savez_compressed(file=tmp, **cast(Mapping[str, Any], payload))
        # Validation is part of this save. Isolate the temporary model's
        # constructor counters from the caller's OpenTelemetry recording.
        Context().run(restore, path=temp_path, backend="numpy")
        os.replace(temp_path, target)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
