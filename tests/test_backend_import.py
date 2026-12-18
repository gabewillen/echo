"""Optional acceleration is selected by model construction."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from echo import CoupledForecaster, EnsembleForecaster


@pytest.mark.integration
def test_import_and_numpy_leave_numba_cache_untouched(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    program = """
import sys
import echo
assert "echo._fast" not in sys.modules
for cls in (echo.EnsembleForecaster, echo.CoupledForecaster):
    model = cls(capacity=1, backend="numpy")
    model.register(name="x")
    model.observe(timestamp=0, observations={"x": 1.0})
    assert model.backend == "numpy"
assert "echo._fast" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-B", "-c", program],
        env={**os.environ, "NUMBA_CACHE_DIR": str(cache)},
        check=True,
    )
    assert not any(cache.iterdir())


@pytest.mark.integration
@pytest.mark.parametrize(
    "module", ["echo._fast", "benchmarks.predictive_control", "benchmarks.causal_roles"]
)
def test_direct_import_leaves_numba_cache_untouched(tmp_path: Path, module: str) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    program = """
import importlib
import sys

module = sys.argv[1]
importlib.import_module(module)
if module.startswith("benchmarks."):
    assert "echo._fast" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-B", "-c", program, module],
        env={**os.environ, "NUMBA_CACHE_DIR": str(cache)},
        check=True,
    )
    assert not any(cache.iterdir())


@pytest.mark.integration
def test_numba_selection_enables_disk_cache(tmp_path: Path) -> None:
    pytest.importorskip("numba")
    cache = tmp_path / "cache"
    cache.mkdir()
    program = """
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from echo import EnsembleForecaster, _fast

assert _fast.available()
assert _fast.resolve(backend="numpy") == "numpy"
assert not any(Path(sys.argv[1]).iterdir())
assert "echo._numba_cache" not in sys.modules

def select(backend):
    return EnsembleForecaster(capacity=1, backend=backend).backend

with ThreadPoolExecutor(max_workers=8) as pool:
    assert list(pool.map(select, ("auto", "numba") * 16)) == ["numba"] * 32
assert "echo._numba_cache" in sys.modules
# Compile one small kernel to exercise cache writes without a full model warmup.
assert _fast._safe_hypot(a=3.0, b=4.0) == 5.0
"""
    subprocess.run(
        [sys.executable, "-B", "-c", program, str(cache)],
        env={**os.environ, "NUMBA_CACHE_DIR": str(cache), "NUMBA_DISABLE_JIT": "0"},
        check=True,
    )
    assert any(cache.rglob("*.nbc"))


def test_model_backend_selection_without_numba(monkeypatch: pytest.MonkeyPatch) -> None:
    from echo import _fast

    monkeypatch.setattr(_fast, "njit", None)
    for cls in (EnsembleForecaster, CoupledForecaster):
        assert cls(capacity=1, backend="auto").backend == "numpy"
        with pytest.raises(ValueError, match="not installed"):
            cls(capacity=1, backend="numba")
        with pytest.raises(ValueError, match="backend must be one of"):
            cls(capacity=1, backend="unknown")


@pytest.mark.integration
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_backend_is_an_owned_string_on_construction_and_restore(
    cls: type[EnsembleForecaster] | type[CoupledForecaster], tmp_path: Path
) -> None:
    from echo import _fast

    path = tmp_path / "owned.npz"
    cls(capacity=1, horizons=(1,), backend="numpy").save(path=path)
    for name in ("numpy", "auto", "numba"):
        for invalid in (np.array(name), np.array([name]), [name], None):
            bad = cast(str, invalid)
            with pytest.raises(ValueError, match="backend must be one of"):
                _fast.resolve(backend=bad)
            with pytest.raises(ValueError, match="backend must be one of"):
                cls(capacity=1, backend=bad)
            with pytest.raises(ValueError, match="backend must be one of"):
                cls.load(path=path, backend=bad)
        if name == "numba" and not _fast.available():
            continue
        expected = name if name != "auto" else ("numba" if _fast.available() else "numpy")
        for requested in (name, np.str_(name)):
            initial = cls(capacity=1, backend=requested)
            restored = cls.load(path=path, backend=requested)
            for model in (initial, restored):
                assert type(model.backend) is str and model.backend == expected
                model.register(name="x", role="control")
                model.observe(timestamp=0, observations={"x": 2.0})
                assert model.predict(delta_t=0)["x"] == 2.0
