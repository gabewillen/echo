"""Full benchmark parity harness: C++20 ECHO vs cached Python/Numba baselines.

Runs all four benchmark suites in ``benchmarks/`` through the C++20 ECHO library
(``cpp/build/libecho_c_api.{dylib,so,dll}``) via a drop-in ``CppCoupledForecaster``
shim, saves the full results to ``benchmarks/.cache/cpp_eval_parity.json``, and
compares every numeric metric against the cached Python/Numba baselines in:

- ``benchmarks/.cache/stress.json``    (closed-loop 4-zone HVAC, spikes, degradation, warmup)
- ``benchmarks/.cache/synthetic.json`` (9 synthetic domains)
- ``benchmarks/.cache/horizons.json``  (7 public datasets x 6 horizons + history bins)
- ``benchmarks/.cache/public.json``    (16 targets x 5 rolling origins = 80 blackout windows)

Usage:
    uv run python -m benchmarks.cpp_eval_parity
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from benchmarks import (
    forecasting_horizons,
    public_datasets,
    stress_tests,
    synthetic_domains,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CPP_BUILD_DIR = REPO_ROOT / "cpp" / "build"
CACHE_DIR = REPO_ROOT / "benchmarks" / ".cache"
DEFAULT_DATA_DIR = CACHE_DIR / "public_datasets"
DEFAULT_OUT = CACHE_DIR / "cpp_eval_parity.json"


def _lib_path() -> Path:
    if sys.platform == "darwin":
        return CPP_BUILD_DIR / "libecho_c_api.dylib"
    if sys.platform == "win32":
        return CPP_BUILD_DIR / "echo_c_api.dll"
    return CPP_BUILD_DIR / "libecho_c_api.so"


def load_c_api() -> ctypes.CDLL:
    """Load and bind the C++20 ECHO shared library."""
    path = _lib_path()
    if not path.exists():
        raise FileNotFoundError(
            f"C++20 shared library not found at {path}. "
            "Build it with: cmake -S cpp -B cpp/build && cmake --build cpp/build"
        )
    lib = ctypes.CDLL(str(path))
    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_i64 = ctypes.c_int64
    c_d = ctypes.c_double
    p_d = ctypes.POINTER(ctypes.c_double)

    lib.echo_cpl_create.argtypes = [c_i]
    lib.echo_cpl_create.restype = c_vp
    lib.echo_cpl_clone.argtypes = [c_vp]
    lib.echo_cpl_clone.restype = c_vp
    lib.echo_cpl_destroy.argtypes = [c_vp]
    lib.echo_cpl_destroy.restype = None
    lib.echo_cpl_register.argtypes = [c_vp, c_i, c_i]
    lib.echo_cpl_register.restype = c_i
    lib.echo_cpl_observe.argtypes = [c_vp, c_i64, p_d, c_i]
    lib.echo_cpl_observe.restype = c_i
    lib.echo_cpl_predict.argtypes = [c_vp, c_d, c_i, p_d, c_i]
    lib.echo_cpl_predict.restype = c_i
    lib.echo_cpl_base_last.argtypes = [c_vp, p_d, c_i]
    lib.echo_cpl_base_last.restype = c_i
    return lib


_LIB: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = load_c_api()
    return _LIB


class _StateProxy:
    """Provides ``fc.base.state.last`` backed by ``echo_cpl_base_last``."""

    __slots__ = ("_owner",)

    def __init__(self, owner: CppCoupledForecaster) -> None:
        self._owner = owner

    @property
    def last(self) -> npt.NDArray[np.float64]:
        return self._owner._read_base_last()


class _BaseProxy:
    """Provides ``fc.base.state`` for ``forecasting_horizons.py`` compatibility."""

    __slots__ = ("state",)

    def __init__(self, owner: CppCoupledForecaster) -> None:
        self.state = _StateProxy(owner)


class CppCoupledForecaster:
    """Drop-in ``CoupledForecaster`` wrapper delegating all math to C++20 ECHO."""

    def __init__(self, capacity: int = 32, **_kwargs: Any) -> None:
        lib = _get_lib()
        ptr = lib.echo_cpl_create(int(capacity))
        if not ptr:
            raise RuntimeError(f"echo_cpl_create({capacity}) returned NULL")
        self._lib: ctypes.CDLL = lib
        self._cap: int = int(capacity)
        self._ptr: int | None = int(ptr)
        self._registry: dict[str, int] = {}
        self._obs_buf = (ctypes.c_double * self._cap)()
        self._pred_buf = (ctypes.c_double * self._cap)()
        self._last_buf = (ctypes.c_double * self._cap)()
        self.base = _BaseProxy(self)

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._lib.echo_cpl_destroy(ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()

    def __deepcopy__(self, memo: dict[int, Any]) -> CppCoupledForecaster:
        if not self._ptr:
            raise RuntimeError("Cannot deepcopy a closed CppCoupledForecaster")
        cloned_ptr = self._lib.echo_cpl_clone(self._ptr)
        if not cloned_ptr:
            raise RuntimeError("echo_cpl_clone returned NULL")
        obj = CppCoupledForecaster.__new__(CppCoupledForecaster)
        obj._lib = self._lib
        obj._cap = self._cap
        obj._ptr = int(cloned_ptr)
        obj._registry = dict(self._registry)
        obj._obs_buf = (ctypes.c_double * self._cap)()
        obj._pred_buf = (ctypes.c_double * self._cap)()
        obj._last_buf = (ctypes.c_double * self._cap)()
        obj.base = _BaseProxy(obj)
        memo[id(self)] = obj
        return obj

    def register(self, name: str, kind: str = "real") -> int:
        if name in self._registry:
            return self._registry[name]
        slot = len(self._registry)
        if slot >= self._cap:
            raise ValueError(f"Capacity {self._cap} exhausted registering {name!r}")
        is_binary = 1 if kind == "binary" else 0
        rc = int(self._lib.echo_cpl_register(self._ptr, slot, is_binary))
        if rc != 0:
            raise RuntimeError(f"echo_cpl_register({name!r}, slot={slot}) failed: rc={rc}")
        self._registry[name] = slot
        return slot

    def observe(self, timestamp: int, values: Mapping[str, float | None]) -> None:
        buf = self._obs_buf
        nan = math.nan
        for i in range(self._cap):
            buf[i] = nan
        reg = self._registry
        for name, val in values.items():
            if val is None:
                continue
            slot = reg.get(name)
            if slot is not None:
                buf[slot] = float(val)
        rc = int(self._lib.echo_cpl_observe(self._ptr, int(timestamp), buf, self._cap))
        if rc != 0:
            raise RuntimeError(f"echo_cpl_observe(t={timestamp}) failed: rc={rc}")

    def predict(self, delta_t: float, arm: str = "coupled") -> dict[str, float | None]:
        arm_id = 0 if arm == "base" else 1
        buf = self._pred_buf
        rc = int(self._lib.echo_cpl_predict(self._ptr, float(delta_t), arm_id, buf, self._cap))
        if rc != 0:
            raise RuntimeError(f"echo_cpl_predict(dt={delta_t}, arm={arm!r}) failed: rc={rc}")
        out: dict[str, float | None] = {}
        isfinite = math.isfinite
        for name, slot in self._registry.items():
            v = float(buf[slot])
            out[name] = v if isfinite(v) else None
        return out

    def _read_base_last(self) -> npt.NDArray[np.float64]:
        rc = int(self._lib.echo_cpl_base_last(self._ptr, self._last_buf, self._cap))
        if rc != 0:
            raise RuntimeError(f"echo_cpl_base_last failed: rc={rc}")
        return np.ctypeslib.as_array(self._last_buf).copy()


@contextmanager
def _patch_benchmarks() -> Iterator[None]:
    """Temporarily replace ``CoupledForecaster`` in all 4 benchmark modules."""
    modules: tuple[Any, ...] = (
        stress_tests,
        synthetic_domains,
        forecasting_horizons,
        public_datasets,
    )
    originals = [m.CoupledForecaster for m in modules]
    try:
        for m in modules:
            m.CoupledForecaster = CppCoupledForecaster
        yield
    finally:
        for m, orig in zip(modules, originals, strict=True):
            m.CoupledForecaster = orig


def _walk_diffs(
    path: str,
    ref: Any,
    got: Any,
    diffs: list[dict[str, Any]],
    *,
    skip_keys: frozenset[str] = frozenset({"wall_s"}),
) -> None:
    """Recursively compare every numeric/bool leaf between ref and got."""
    if isinstance(ref, dict) and isinstance(got, dict):
        for k, rv in ref.items():
            if k in skip_keys:
                continue
            sub = f"{path}.{k}" if path else str(k)
            if k not in got:
                diffs.append({"path": sub, "ref": rv, "got": "<MISSING>", "abs": math.inf})
                continue
            _walk_diffs(sub, rv, got[k], diffs, skip_keys=skip_keys)
    elif isinstance(ref, list) and isinstance(got, list):
        if len(ref) != len(got):
            diffs.append(
                {
                    "path": f"{path}.__len__",
                    "ref": len(ref),
                    "got": len(got),
                    "abs": abs(len(ref) - len(got)),
                }
            )
            return
        for i, (rv, gv) in enumerate(zip(ref, got, strict=True)):
            _walk_diffs(f"{path}[{i}]", rv, gv, diffs, skip_keys=skip_keys)
    elif isinstance(ref, bool) or isinstance(got, bool):
        if ref != got:
            diffs.append({"path": path, "ref": ref, "got": got, "abs": 1.0, "rel": 1.0})
    elif isinstance(ref, (int, float)) and isinstance(got, (int, float)):
        rf = float(ref)
        gf = float(got)
        ad = abs(gf - rf)
        denom = max(abs(rf), 1e-12)
        rd = ad / denom if ad > 0.0 else 0.0
        diffs.append({"path": path, "ref": rf, "got": gf, "abs": ad, "rel": rd})


def _summarize_suite(
    name: str,
    ref: Any,
    got: Any,
    *,
    abs_tol: float = 0.02,
    rel_tol: float = 1e-3,
) -> dict[str, Any]:
    diffs: list[dict[str, Any]] = []
    _walk_diffs("", ref, got, diffs)
    # Separate core scalar metrics from 80-point downsampled traces
    core = [d for d in diffs if ".trace." not in d["path"]]
    trace = [d for d in diffs if ".trace." in d["path"]]

    def _stats(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"count": 0, "exact": 0, "max_abs": 0.0, "max_rel": 0.0, "flagged": []}
        exact = sum(1 for d in items if d["abs"] == 0.0)
        worst_abs = max(items, key=lambda d: d["abs"])
        worst_rel = max(items, key=lambda d: d.get("rel", 0.0))
        flagged = [
            d
            for d in items
            if d["abs"] > abs_tol and d.get("rel", 0.0) > rel_tol
        ]
        # Also flag any exact-count / bool / win-rate mismatch or >0.02 abs on gain/MAE
        for d in items:
            if (
                (d["path"].endswith(("_pct", "wins_vs_frozen", "wins_vs_rls", "in15_pct"))
                 or isinstance(d["ref"], bool))
                and d["abs"] > abs_tol
                and d not in flagged
            ):
                flagged.append(d)
        return {
            "count": len(items),
            "exact": exact,
            "max_abs": worst_abs["abs"],
            "max_abs_item": worst_abs,
            "max_rel": worst_rel.get("rel", 0.0),
            "max_rel_item": worst_rel,
            "flagged": flagged,
        }

    return {
        "suite": name,
        "core": _stats(core),
        "trace": _stats(trace),
    }


def _print_comparison_tables(
    refs: dict[str, Any],
    gots: dict[str, Any],
    runtimes: dict[str, float],
    summaries: dict[str, dict[str, Any]],
) -> None:
    print("\n" + "=" * 96)
    print("C++20 ECHO vs PYTHON/NUMBA FULL BENCHMARK PARITY REPORT")
    print("=" * 96)

    # 1a. Closed-Loop 4-Zone HVAC
    print("\n--- 1. Closed-Loop 4-Zone HVAC Control (stress.json) ---")
    print(
        f"{'Schedule':38s} | {'Ctrl':10s} | {'Py MAE':>7s} {'C++ MAE':>7s} {'ΔMAE':>7s} | "
        f"{'Py in1.5':>8s} {'C++ in1.5':>9s} | {'Py Range':>12s} {'C++ Range':>12s}"
    )
    print("-" * 118)
    for r_sc, g_sc in zip(
        refs["stress"]["closed_loop_hvac"], gots["stress"]["closed_loop_hvac"], strict=True
    ):
        for ctrl in ("oracle", "echo_fused", "online_rls", "frozen"):
            rc = r_sc["controllers"][ctrl]
            gc = g_sc["controllers"][ctrl]
            print(
                f"{r_sc['schedule']:38s} | {ctrl:10s} | "
                f"{rc['mae']:7.2f} {gc['mae']:7.2f} {gc['mae'] - rc['mae']:+7.3f} | "
                f"{rc['in15_pct']:7d}% {gc['in15_pct']:8d}% | "
                f"[{rc['min']:4.1f},{rc['max']:4.1f}] [{gc['min']:4.1f},{gc['max']:4.1f}]"
            )

    # 1b. Spike resilience
    print("\n--- 1b. Adversarial Spike Resilience (stress.json) ---")
    rs = refs["stress"]["spike_resilience"]
    gs = gots["stress"]["spike_resilience"]
    for k in (
        "n_injected_spikes",
        "mae_frozen",
        "mae_rls",
        "mae_fused",
        "max_err_rls",
        "max_err_fused",
        "post_outage_1e6_spike_rejected",
        "post_outage_recovery_err",
    ):
        rv, gv = rs[k], gs[k]
        if isinstance(rv, bool):
            print(f"  {k:32s}: Py={str(rv):>10s}  C++={str(gv):>10s}  match={rv == gv}")
        else:
            print(
                f"  {k:32s}: Py={float(rv):10.4f}  C++={float(gv):10.4f}  "
                f"Δ={float(gv) - float(rv):+10.6f}"
            )

    # 1c. Multi-sensor degradation curve
    print("\n--- 1c. 6-Cell Li-ion Degradation Curve (stress.json) ---")
    print(
        f"{'Scenario':32s} | {'Py Frz':>7s} {'C++ Frz':>7s} | "
        f"{'Py ECHO':>7s} {'C++ ECHO':>8s} {'ΔMAE':>8s} | {'Py Gain':>7s} {'C++ Gain':>8s}"
    )
    print("-" * 102)
    for r, g in zip(
        refs["stress"]["degradation_curve"], gots["stress"]["degradation_curve"], strict=True
    ):
        d_mae = g["mae_fused"] - r["mae_fused"]
        print(
            f"{r['label']:32s} | {r['mae_frozen']:7.4f} {g['mae_frozen']:7.4f} | "
            f"{r['mae_fused']:7.4f} {g['mae_fused']:8.4f} {d_mae:+8.5f} | "
            f"{r['gain_pct']:+6.1f}% {g['gain_pct']:+7.1f}%"
        )

    # 1d. Warmup curve
    print("\n--- 1d. Warmup / Sample-Efficiency Curve (stress.json) ---")
    print(
        f"{'Warmup':>8s} | {'Py Frz':>7s} {'C++ Frz':>7s} | "
        f"{'Py ECHO':>7s} {'C++ ECHO':>8s} {'ΔMAE':>8s} | {'Py Gain':>7s} {'C++ Gain':>8s}"
    )
    print("-" * 78)
    for r, g in zip(refs["stress"]["warmup_curve"], gots["stress"]["warmup_curve"], strict=True):
        d_mae = g["mae_fused"] - r["mae_fused"]
        print(
            f"{r['warmup_steps']:8d} | {r['mae_frozen']:7.4f} {g['mae_frozen']:7.4f} | "
            f"{r['mae_fused']:7.4f} {g['mae_fused']:8.4f} {d_mae:+8.5f} | "
            f"{r['gain_pct']:+6.1f}% {g['gain_pct']:+7.1f}%"
        )

    # 2. Synthetic Domains
    print("\n--- 2. 9 Synthetic Domains (synthetic.json) ---")
    print(
        f"{'Benchmark':36s} | {'Py MAE':>7s} {'C++ MAE':>7s} {'ΔMAE':>8s} | "
        f"{'Py Gain':>7s} {'C++ Gain':>8s} | {'Py r':>6s} {'C++ r':>6s}"
    )
    print("-" * 102)
    for r, g in zip(refs["synthetic"], gots["synthetic"], strict=True):
        print(
            f"{r['name']:36s} | {r['mae_fused']:7.4f} {g['mae_fused']:7.4f} "
            f"{g['mae_fused'] - r['mae_fused']:+8.5f} | "
            f"{r['gain_pct']:+6.1f}% {g['gain_pct']:+7.1f}% | "
            f"{r['corr']:+6.3f} {g['corr']:+6.3f}"
        )

    # 3. Live Multi-Horizon Forecasting (7 datasets x 6 horizons)
    print("\n--- 3. Live Multi-Horizon Forecasting (horizons.json) ---")
    print(
        f"{'Dataset':29s} | {'Py Base':>7s} {'C++ Base':>8s} | "
        f"{'Py Cpl':>7s} {'C++ Cpl':>8s} | "
        f"{'Max |ΔMAE|':>10s} {'Max |ΔGain|':>11s} {'Max |ΔBin|':>10s} | {'p0 err':>8s}"
    )
    print("-" * 116)
    for r, g in zip(refs["horizons"], gots["horizons"], strict=True):
        max_mae_d = 0.0
        max_gain_d = 0.0
        for h_key, rh in r["horizons"].items():
            gh = g["horizons"][h_key]
            for mk in ("mae_base", "mae_coupled", "rmse_base", "rmse_coupled"):
                max_mae_d = max(max_mae_d, abs(gh[mk] - rh[mk]))
            for gk in ("gain_base_pct", "gain_coupled_pct"):
                max_gain_d = max(max_gain_d, abs(gh[gk] - rh[gk]))
        max_bin_d = 0.0
        for rb, gb in zip(r["history_sweep"], g["history_sweep"], strict=True):
            max_bin_d = max(
                max_bin_d,
                abs(gb["mean_gain_base_pct"] - rb["mean_gain_base_pct"]),
                abs(gb["mean_gain_coupled_pct"] - rb["mean_gain_coupled_pct"]),
            )
            for hk in rb["per_horizon_coupled_pct"]:
                max_bin_d = max(
                    max_bin_d,
                    abs(gb["per_horizon_coupled_pct"][hk] - rb["per_horizon_coupled_pct"][hk]),
                )
        print(
            f"{r['name']:29s} | "
            f"{r['mean_gain_base_pct']:+6.1f}% {g['mean_gain_base_pct']:+7.1f}% | "
            f"{r['mean_gain_coupled_pct']:+6.1f}% {g['mean_gain_coupled_pct']:+7.1f}% | "
            f"{max_mae_d:10.5f} {max_gain_d:10.2f}% {max_bin_d:9.2f}% | "
            f"{g['live_p0_max_err']:8.2e}"
        )

    # 4. Rolling-Origin Public Dataset Blackouts (16 targets x 5 origins = 80 windows)
    print("\n--- 4. Rolling-Origin Public Dataset Blackouts (public.json, 80 windows) ---")
    print(
        f"{'Target':38s} | {'Py MAE':>7s} {'C++ MAE':>7s} {'ΔMAE':>8s} | "
        f"{'Py Gain':>7s} {'C++ Gain':>8s} | {'WinF':>5s} {'WinR':>5s} | {'Py r':>6s} {'C++ r':>6s}"
    )
    print("-" * 116)
    tot_w = 0
    py_wf = cpp_wf = py_wr = cpp_wr = 0
    for r, g in zip(refs["public"], gots["public"], strict=True):
        tot_w += int(g["n_windows"])
        py_wf += int(r["wins_vs_frozen"])
        cpp_wf += int(g["wins_vs_frozen"])
        py_wr += int(r["wins_vs_rls"])
        cpp_wr += int(g["wins_vs_rls"])
        print(
            f"{r['name']:38s} | {r['mae_fused']:7.4f} {g['mae_fused']:7.4f} "
            f"{g['mae_fused'] - r['mae_fused']:+8.5f} | "
            f"{r['gain_pct']:+6.1f}% {g['gain_pct']:+7.1f}% | "
            f"{r['wins_vs_frozen']}/{g['wins_vs_frozen']:>3d} "
            f"{r['wins_vs_rls']}/{g['wins_vs_rls']:>3d} | "
            f"{r['corr']:+6.3f} {g['corr']:+6.3f}"
        )
    print(
        f"Aggregate Wins ({tot_w} windows): "
        f"vs Frozen Py={py_wf}/{tot_w} C++={cpp_wf}/{tot_w} | "
        f"vs RLS Py={py_wr}/{tot_w} C++={cpp_wr}/{tot_w}"
    )

    # Summary & wall-clock runtimes
    print("\n--- Parity Summary & Wall-Clock Runtimes ---")
    print(
        f"{'Suite':12s} | {'Wall (s)':>8s} | {'Core Metrics':>14s} | "
        f"{'Max |Δ|':>10s} | {'Max Rel Δ':>10s} | {'Trace Max |Δ|':>13s} | {'Flagged':>7s}"
    )
    print("-" * 92)
    total_wall = 0.0
    total_flagged = 0
    for suite in ("stress", "synthetic", "horizons", "public"):
        s = summaries[suite]
        c = s["core"]
        tr = s["trace"]
        total_wall += runtimes[suite]
        total_flagged += len(c["flagged"])
        print(
            f"{suite:12s} | {runtimes[suite]:8.2f} | "
            f"{c['exact']:5d}/{c['count']:<8d} | "
            f"{c['max_abs']:10.6f} | {c['max_rel']:10.2e} | "
            f"{tr['max_abs']:13.6f} | {len(c['flagged']):7d}"
        )
    print(
        f"Total C++20 eval wall time: {total_wall:.2f}s | "
        f"Total flagged core metrics: {total_flagged}"
    )

    for suite in ("stress", "synthetic", "horizons", "public"):
        c = summaries[suite]["core"]
        if c["flagged"]:
            print(f"\n[FLAGGED in {suite}] ({len(c['flagged'])} metrics):")
            for item in c["flagged"][:25]:
                print(
                    f"  {item['path']}: ref={item['ref']} got={item['got']} "
                    f"abs={item['abs']:.6g} rel={item.get('rel', 0.0):.3e}"
                )
        elif c["max_abs"] > 0.0:
            wa = c["max_abs_item"]
            print(
                f"  [{suite}] worst core |Δ| = {wa['abs']:.6g} at {wa['path']} "
                f"(ref={wa['ref']}, got={wa['got']})"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument(
        "--suites",
        nargs="+",
        choices=("stress", "synthetic", "horizons", "public"),
        default=["stress", "synthetic", "horizons", "public"],
    )
    ap.add_argument(
        "--verify-live",
        action="store_true",
        help="Re-run suites with cached diffs under live Python HEAD to verify exact parity.",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any core metric differs from its comparison baseline.",
    )
    args = ap.parse_args()

    # Eagerly load shared library before running benchmarks
    _get_lib()

    gots: dict[str, Any] = {}
    runtimes: dict[str, float] = {}

    with _patch_benchmarks():
        if "stress" in args.suites:
            print("=== Running Suite 1/4: stress_tests (C++20) ===", flush=True)
            t0 = time.perf_counter()
            gots["stress"] = {
                "spike_resilience": stress_tests.run_spike_resilience(),
                "degradation_curve": stress_tests.run_multi_sensor_degradation(),
                "warmup_curve": stress_tests.run_warmup_curve(),
                "closed_loop_hvac": stress_tests.run_closed_loop_hvac(),
            }
            runtimes["stress"] = time.perf_counter() - t0

        if "synthetic" in args.suites:
            print("\n=== Running Suite 2/4: synthetic_domains (C++20) ===", flush=True)
            t0 = time.perf_counter()
            gots["synthetic"] = synthetic_domains.run_all()
            runtimes["synthetic"] = time.perf_counter() - t0

        if "horizons" in args.suites:
            print("\n=== Running Suite 3/4: forecasting_horizons (C++20) ===", flush=True)
            t0 = time.perf_counter()
            gots["horizons"] = forecasting_horizons.run_all(args.data_dir)
            runtimes["horizons"] = time.perf_counter() - t0

        if "public" in args.suites:
            print("\n=== Running Suite 4/4: public_datasets (C++20) ===", flush=True)
            t0 = time.perf_counter()
            gots["public"] = public_datasets.run_all(args.data_dir, n_windows=args.windows)
            runtimes["public"] = time.perf_counter() - t0

    refs: dict[str, Any] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for suite in args.suites:
        ref_path = CACHE_DIR / f"{suite}.json"
        refs[suite] = json.loads(ref_path.read_text())
        summaries[suite] = _summarize_suite(suite, refs[suite], gots[suite])

    if set(args.suites) == {"stress", "synthetic", "horizons", "public"}:
        _print_comparison_tables(refs, gots, runtimes, summaries)
    else:
        for suite in args.suites:
            c = summaries[suite]["core"]
            print(
                f"[{suite}] wall={runtimes[suite]:.2f}s exact={c['exact']}/{c['count']} "
                f"max_abs={c['max_abs']:.6g} max_rel={c['max_rel']:.3e} "
                f"flagged={len(c['flagged'])}"
            )

    live_checks: dict[str, Any] = {}
    if args.verify_live:
        for suite in args.suites:
            if not summaries[suite]["core"]["flagged"]:
                continue
            print(f"\n=== Verifying {suite} against live Python/Numba HEAD ===", flush=True)
            t0 = time.perf_counter()
            if suite == "stress":
                live_ref: Any = {
                    "spike_resilience": stress_tests.run_spike_resilience(),
                    "degradation_curve": stress_tests.run_multi_sensor_degradation(),
                    "warmup_curve": stress_tests.run_warmup_curve(),
                    "closed_loop_hvac": stress_tests.run_closed_loop_hvac(),
                }
            elif suite == "synthetic":
                live_ref = synthetic_domains.run_all()
            elif suite == "horizons":
                live_ref = forecasting_horizons.run_all(args.data_dir)
            else:
                live_ref = public_datasets.run_all(args.data_dir, n_windows=args.windows)
            live_wall = time.perf_counter() - t0
            live_sum = _summarize_suite(f"{suite}_vs_live_python", live_ref, gots[suite])
            lc = live_sum["core"]
            print(
                f"[LIVE PY vs C++20: {suite}] Py={live_wall:.2f}s C++={runtimes[suite]:.2f}s "
                f"({live_wall / max(runtimes[suite], 1e-9):.2f}x) | "
                f"exact={lc['exact']}/{lc['count']} max_abs={lc['max_abs']:.6f} "
                f"max_rel={lc['max_rel']:.3e} flagged={len(lc['flagged'])}",
                flush=True,
            )
            live_checks[suite] = {
                "live_python_wall_s": round(live_wall, 3),
                "summary": live_sum,
            }

    payload = {
        "runtimes_s": {k: round(v, 3) for k, v in runtimes.items()},
        "summaries": summaries,
        "live_python_verification": live_checks,
        "results": gots,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {args.out}")

    if args.strict:
        effective_flagged = sum(
            len(
                live_checks[s]["summary"]["core"]["flagged"]
                if s in live_checks
                else summaries[s]["core"]["flagged"]
            )
            for s in args.suites
        )
        if effective_flagged > 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
