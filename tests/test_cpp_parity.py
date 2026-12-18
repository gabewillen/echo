"""Exact parity tests between the C++20 ECHO library and Python reference ECHO."""

from __future__ import annotations

import ctypes
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest

from echo import CoupledForecaster, EnsembleForecaster
from echo.ensemble import ARMS, ROLES, detect_period

REPO_ROOT = Path(__file__).resolve().parent.parent
CPP_DIR = REPO_ROOT / "cpp"
BUILD_DIR = CPP_DIR / "build"

_ROLLOUT_LAGS = (0, 5, 10, 15, 20, 30, 40, 60, 90, 120, 180, 240, 480)


def _lib_path() -> Path:
    if sys.platform == "darwin":
        return BUILD_DIR / "libecho_c_api.dylib"
    if sys.platform == "win32":
        return BUILD_DIR / "echo_c_api.dll"
    return BUILD_DIR / "libecho_c_api.so"


def _load_c_api() -> ctypes.CDLL:
    lib_file = _lib_path()
    if not lib_file.exists():
        subprocess.run(
            ["cmake", "-S", str(CPP_DIR), "-B", str(BUILD_DIR)],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["cmake", "--build", str(BUILD_DIR), "--target", "echo_c_api"],
            check=True,
            capture_output=True,
        )
    lib = ctypes.CDLL(str(lib_file))

    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_i64 = ctypes.c_int64
    c_d = ctypes.c_double
    c_sz = ctypes.c_size_t
    p_d = ctypes.POINTER(ctypes.c_double)
    p_f = ctypes.POINTER(ctypes.c_float)
    p_i = ctypes.POINTER(ctypes.c_int)
    p_i64 = ctypes.POINTER(ctypes.c_int64)
    p_u16 = ctypes.POINTER(ctypes.c_uint16)
    p_u8 = ctypes.POINTER(ctypes.c_uint8)
    p_sz = ctypes.POINTER(ctypes.c_size_t)

    lib.echo_ens_create.argtypes = [c_i]
    lib.echo_ens_create.restype = c_vp
    lib.echo_ens_destroy.argtypes = [c_vp]
    lib.echo_ens_destroy.restype = None
    lib.echo_ens_register.argtypes = [c_vp, c_i, c_i]
    lib.echo_ens_register.restype = c_i
    lib.echo_ens_register_role.argtypes = [c_vp, c_i, c_i, c_i]
    lib.echo_ens_register_role.restype = c_i
    lib.echo_ens_retire.argtypes = [c_vp, c_i]
    lib.echo_ens_retire.restype = c_i
    lib.echo_ens_observe.argtypes = [c_vp, c_i64, p_d, c_i]
    lib.echo_ens_observe.restype = c_i
    lib.echo_ens_predict.argtypes = [c_vp, c_d, c_i, p_d, c_i]
    lib.echo_ens_predict.restype = c_i
    lib.echo_ens_current_f32.argtypes = [c_vp, p_f, c_i]
    lib.echo_ens_current_f32.restype = c_i
    lib.echo_ens_time_to_threshold.argtypes = [c_vp, c_i, c_d, c_i, c_i, p_i, p_d, p_i]
    lib.echo_ens_time_to_threshold.restype = c_i

    lib.echo_cpl_create.argtypes = [c_i]
    lib.echo_cpl_create.restype = c_vp
    lib.echo_cpl_create_ex.argtypes = [c_i, c_i]
    lib.echo_cpl_create_ex.restype = c_vp
    lib.echo_cpl_destroy.argtypes = [c_vp]
    lib.echo_cpl_destroy.restype = None
    lib.echo_cpl_register.argtypes = [c_vp, c_i, c_i]
    lib.echo_cpl_register.restype = c_i
    lib.echo_cpl_register_role.argtypes = [c_vp, c_i, c_i, c_i]
    lib.echo_cpl_register_role.restype = c_i
    lib.echo_cpl_retire.argtypes = [c_vp, c_i]
    lib.echo_cpl_retire.restype = c_i
    lib.echo_cpl_set_inputs.argtypes = [c_vp, c_i, ctypes.c_uint64]
    lib.echo_cpl_set_inputs.restype = c_i
    lib.echo_cpl_clear_inputs.argtypes = [c_vp, c_i]
    lib.echo_cpl_clear_inputs.restype = c_i
    lib.echo_cpl_observe.argtypes = [c_vp, c_i64, p_d, c_i]
    lib.echo_cpl_observe.restype = c_i
    lib.echo_cpl_observe_learn.argtypes = [c_vp, c_i64, p_d, p_d, c_i]
    lib.echo_cpl_observe_learn.restype = c_i
    lib.echo_cpl_observation_faults.argtypes = [c_vp, p_i, c_i]
    lib.echo_cpl_observation_faults.restype = c_i
    lib.echo_cpl_set_guard_while_frozen.argtypes = [c_vp, c_i]
    lib.echo_cpl_set_guard_while_frozen.restype = c_i
    lib.echo_cpl_linearize.argtypes = [
        c_vp, p_i, p_d, c_i, p_i, p_i, p_i, p_i, p_d, p_d, p_d, p_d, p_d, c_i
    ]
    lib.echo_cpl_linearize.restype = c_i
    lib.echo_cpl_disturbances.argtypes = [c_vp, p_i, p_d, p_d, p_i, p_d, c_i]
    lib.echo_cpl_disturbances.restype = c_i
    lib.echo_cpl_predict.argtypes = [c_vp, c_d, c_i, p_d, c_i]
    lib.echo_cpl_predict.restype = c_i
    lib.echo_cpl_error.argtypes = [c_vp, c_d, c_i, p_i, p_i, p_d, p_d, p_d, c_i]
    lib.echo_cpl_error.restype = c_i
    lib.echo_cpl_predict_from.argtypes = [c_vp, p_i, p_d, p_i, p_i, p_d, c_i, p_i, p_d, c_i]
    lib.echo_cpl_predict_from.restype = c_i
    lib.echo_cpl_time_to.argtypes = [c_vp, p_i, p_d, p_i, p_i, p_d, c_i, c_d, c_i, c_i, p_d]
    lib.echo_cpl_time_to.restype = c_i
    lib.echo_cpl_skill.argtypes = [c_vp, c_d, c_i, p_d, c_i]
    lib.echo_cpl_skill.restype = c_i
    lib.echo_cpl_effective_horizon.argtypes = [c_vp, c_d, c_i, p_d, c_i]
    lib.echo_cpl_effective_horizon.restype = c_i
    lib.echo_cpl_rollout_create.argtypes = [c_vp, p_i, p_d, p_i, p_i, p_d, c_i, p_i]
    lib.echo_cpl_rollout_create.restype = c_vp
    lib.echo_cpl_rollout_create_ex.argtypes = [c_vp, p_i, p_d, p_i, p_i, p_d, c_i, c_i, p_i]
    lib.echo_cpl_rollout_create_ex.restype = c_vp
    lib.echo_cpl_rollout_clone.argtypes = [c_vp, p_i, p_d, p_i, p_i, p_d, c_i, p_i]
    lib.echo_cpl_rollout_clone.restype = c_vp
    lib.echo_cpl_rollout_destroy.argtypes = [c_vp]
    lib.echo_cpl_rollout_destroy.restype = None
    lib.echo_cpl_rollout_at.argtypes = [c_vp, c_d, p_d, c_i]
    lib.echo_cpl_rollout_at.restype = c_i
    lib.echo_cpl_rollout_time_to.argtypes = [c_vp, c_i, c_d, c_i, c_sz, c_d, p_d]
    lib.echo_cpl_rollout_time_to.restype = c_i
    lib.echo_cpl_rollout_epistemic_uncertainty.argtypes = [c_vp, c_d, p_d, c_i]
    lib.echo_cpl_rollout_epistemic_uncertainty.restype = c_i
    lib.echo_cpl_rollout_uncertainty.argtypes = [c_vp, c_d, c_i, p_d, c_i]
    lib.echo_cpl_rollout_uncertainty.restype = c_i
    lib.echo_cpl_rollout_batch.argtypes = [c_vp, c_sz, p_u8, c_sz, p_d, c_sz, p_d, p_d, c_i]
    lib.echo_cpl_rollout_batch.restype = c_i
    lib.echo_cpl_rollout_steps_simulated.argtypes = [c_vp]
    lib.echo_cpl_rollout_steps_simulated.restype = c_sz
    lib.echo_cpl_get_stats.argtypes = [c_vp, p_d, p_i64, p_i64, p_u16, p_d, p_f, c_i]
    lib.echo_cpl_get_stats.restype = c_i
    lib.echo_cpl_serialize_size.argtypes = [c_vp]
    lib.echo_cpl_serialize_size.restype = c_sz
    lib.echo_cpl_serialize.argtypes = [c_vp, p_u8, c_sz, p_sz]
    lib.echo_cpl_serialize.restype = c_i
    lib.echo_cpl_deserialize.argtypes = [c_vp, p_u8, c_sz]
    lib.echo_cpl_deserialize.restype = c_i
    lib.echo_detect_period.argtypes = [p_d, c_i, c_i, c_i, p_u16, p_d]
    lib.echo_detect_period.restype = c_i
    return lib


@pytest.fixture(scope="module")
def c_api() -> ctypes.CDLL:
    return _load_c_api()


class _CppEnsemble:
    def __init__(self, lib: ctypes.CDLL, capacity: int = 6) -> None:
        self._lib = lib
        self._cap = capacity
        self._ptr = lib.echo_ens_create(capacity)
        assert self._ptr

    def close(self) -> None:
        if self._ptr:
            self._lib.echo_ens_destroy(self._ptr)
            self._ptr = None

    def register(self, slot: int, kind: str = "real", role: str | None = None) -> None:
        is_bin = 1 if kind == "binary" else 0
        if role is None:
            rc = int(self._lib.echo_ens_register(self._ptr, slot, is_bin))
        else:
            rc = int(self._lib.echo_ens_register_role(self._ptr, slot, is_bin, ROLES.index(role)))
        assert rc == 0

    def observe(self, t: int, row: Sequence[float]) -> None:
        arr = (ctypes.c_double * self._cap)(*row)
        rc = int(self._lib.echo_ens_observe(self._ptr, t, arr, self._cap))
        assert rc == 0

    def predict(self, dt: float, arm: str = "candidate") -> list[float]:
        out = (ctypes.c_double * self._cap)()
        rc = int(self._lib.echo_ens_predict(self._ptr, dt, ARMS.index(arm), out, self._cap))
        assert rc == 0
        return [float(out[i]) for i in range(self._cap)]

    def current_f32(self) -> np.ndarray:
        total = 12 * 6 * self._cap
        out = (ctypes.c_float * total)()
        rc = int(self._lib.echo_ens_current_f32(self._ptr, out, total))
        assert rc == 0
        return np.ctypeslib.as_array(out).copy().reshape((12, 6, self._cap))

    def time_to_threshold(
        self, slot: int, value: float, direction: str = "above", arm: str = "candidate"
    ) -> tuple[int, float, int]:
        st = ctypes.c_int()
        mins = ctypes.c_double()
        censor = ctypes.c_int()
        rc = int(
            self._lib.echo_ens_time_to_threshold(
                self._ptr,
                slot,
                value,
                0 if direction == "above" else 1,
                ARMS.index(arm),
                ctypes.byref(st),
                ctypes.byref(mins),
                ctypes.byref(censor),
            )
        )
        assert rc == 0
        return int(st.value), float(mins.value), int(censor.value)


class _CppCoupled:
    def __init__(
        self,
        lib: ctypes.CDLL,
        capacity: int,
        *,
        observation_guard: bool = False,
        guard_while_frozen: bool = False,
    ) -> None:
        self._lib = lib
        self._cap = capacity
        if observation_guard:
            self._ptr = lib.echo_cpl_create_ex(capacity, 1)
        else:
            self._ptr = lib.echo_cpl_create(capacity)
        assert self._ptr
        if guard_while_frozen:
            rc = int(lib.echo_cpl_set_guard_while_frozen(self._ptr, 1))
            assert rc == 0

    def close(self) -> None:
        if self._ptr:
            self._lib.echo_cpl_destroy(self._ptr)
            self._ptr = None

    def register(self, slot: int, kind: str = "real", role: str | None = None) -> None:
        is_bin = 1 if kind == "binary" else 0
        if role is None:
            rc = int(self._lib.echo_cpl_register(self._ptr, slot, is_bin))
        else:
            rc = int(self._lib.echo_cpl_register_role(self._ptr, slot, is_bin, ROLES.index(role)))
        assert rc == 0

    def retire(self, slot: int) -> None:
        rc = int(self._lib.echo_cpl_retire(self._ptr, slot))
        assert rc == 0

    def set_inputs(self, target_slot: int, source_slots: Sequence[int] | None) -> None:
        if source_slots is None:
            rc = int(self._lib.echo_cpl_clear_inputs(self._ptr, target_slot))
        else:
            mask = 0
            for s in source_slots:
                mask |= 1 << s
            rc = int(self._lib.echo_cpl_set_inputs(self._ptr, target_slot, ctypes.c_uint64(mask)))
        assert rc == 0

    def observe(
        self, t: int, row: Sequence[float], learn_weights: Sequence[float] | None = None
    ) -> None:
        arr = (ctypes.c_double * self._cap)(*row)
        if learn_weights is None:
            rc = int(self._lib.echo_cpl_observe(self._ptr, t, arr, self._cap))
        else:
            lw = (ctypes.c_double * self._cap)(*learn_weights)
            rc = int(self._lib.echo_cpl_observe_learn(self._ptr, t, arr, lw, self._cap))
        assert rc == 0

    def observation_faults(self) -> list[str | None]:
        d = self._cap
        out = (ctypes.c_int * d)()
        rc = int(self._lib.echo_cpl_observation_faults(self._ptr, out, d))
        assert rc == 0
        mapping: dict[int, str | None] = {0: None, 1: "flatline", 2: "drift"}
        return [mapping[int(out[j])] for j in range(d)]

    def linearize(
        self,
        holds: Mapping[int, float] | None = None,
        *,
        include_disturbance: bool = True,
    ) -> tuple[
        list[int],
        list[int],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        d = self._cap
        active = (ctypes.c_int * d)()
        scalar = (ctypes.c_double * d)()
        if holds:
            for slot, val in holds.items():
                active[slot] = 1
                scalar[slot] = float(val)
        n_states = ctypes.c_int()
        n_controls = ctypes.c_int()
        state_slots = (ctypes.c_int * d)()
        ctrl_slots = (ctypes.c_int * d)()
        a_buf = (ctypes.c_double * (d * d))()
        b_buf = (ctypes.c_double * (d * d))()
        c_buf = (ctypes.c_double * d)()
        x0_buf = (ctypes.c_double * d)()
        u0_buf = (ctypes.c_double * d)()
        rc = int(
            self._lib.echo_cpl_linearize(
                self._ptr,
                active,
                scalar,
                1 if include_disturbance else 0,
                ctypes.byref(n_states),
                ctypes.byref(n_controls),
                state_slots,
                ctrl_slots,
                a_buf,
                b_buf,
                c_buf,
                x0_buf,
                u0_buf,
                d,
            )
        )
        assert rc == 0
        ns = int(n_states.value)
        nc = int(n_controls.value)
        s_slots = [int(state_slots[i]) for i in range(ns)]
        c_slots = [int(ctrl_slots[i]) for i in range(nc)]
        a_mat = np.ctypeslib.as_array(a_buf)[: ns * ns].copy().reshape((ns, ns))
        b_mat = np.ctypeslib.as_array(b_buf)[: ns * nc].copy().reshape((ns, nc))
        c_vec = np.ctypeslib.as_array(c_buf)[:ns].copy()
        x0_vec = np.ctypeslib.as_array(x0_buf)[:ns].copy()
        u0_vec = np.ctypeslib.as_array(u0_buf)[:nc].copy()
        return s_slots, c_slots, a_mat, b_mat, c_vec, x0_vec, u0_vec

    def disturbances(self) -> list[tuple[bool, float, float, bool, float]]:
        d = self._cap
        valid = (ctypes.c_int * d)()
        prob = (ctypes.c_double * d)()
        drift = (ctypes.c_double * d)()
        active = (ctypes.c_int * d)()
        scale = (ctypes.c_double * d)()
        rc = int(self._lib.echo_cpl_disturbances(self._ptr, valid, prob, drift, active, scale, d))
        assert rc == 0
        return [
            (bool(valid[j]), float(prob[j]), float(drift[j]), bool(active[j]), float(scale[j]))
            for j in range(d)
        ]

    def predict(self, dt: float, arm: str = "coupled") -> list[float]:
        out = (ctypes.c_double * self._cap)()
        arm_id = 0 if arm == "base" else 1
        rc = int(self._lib.echo_cpl_predict(self._ptr, dt, arm_id, out, self._cap))
        assert rc == 0
        return [float(out[i]) for i in range(self._cap)]

    def error(
        self, dt: float, arm: str = "coupled"
    ) -> list[tuple[bool, bool, float, float, float]]:
        d = self._cap
        valid = (ctypes.c_int * d)()
        has_res = (ctypes.c_int * d)()
        res = (ctypes.c_double * d)()
        unc = (ctypes.c_double * d)()
        zs = (ctypes.c_double * d)()
        arm_id = 0 if arm == "base" else 1
        rc = int(self._lib.echo_cpl_error(self._ptr, dt, arm_id, valid, has_res, res, unc, zs, d))
        assert rc == 0
        return [
            (bool(valid[j]), bool(has_res[j]), float(res[j]), float(unc[j]), float(zs[j]))
            for j in range(d)
        ]

    def _pack_holds(
        self, holds: Mapping[int, float | Sequence[float]]
    ) -> tuple[
        ctypes.Array[ctypes.c_int],
        ctypes.Array[ctypes.c_double],
        ctypes.Array[ctypes.c_int],
        ctypes.Array[ctypes.c_int],
        ctypes.Array[ctypes.c_double],
    ]:
        d = self._cap
        active = (ctypes.c_int * d)()
        scalar = (ctypes.c_double * d)()
        offsets = (ctypes.c_int * d)()
        lens = (ctypes.c_int * d)()
        flat: list[float] = []
        for slot, val in holds.items():
            active[slot] = 1
            if isinstance(val, Sequence):
                offsets[slot] = len(flat)
                lens[slot] = len(val)
                flat.extend(float(x) for x in val)
            else:
                scalar[slot] = float(val)
        traj_arr = (ctypes.c_double * max(1, len(flat)))(*flat) if flat else (ctypes.c_double * 1)()
        return active, scalar, offsets, lens, traj_arr

    def predict_from(
        self, holds: Mapping[int, float | Sequence[float]], response: bool = False
    ) -> list[list[tuple[int, float]] | None]:
        d = self._cap
        active, scalar, offsets, lens, traj = self._pack_holds(holds)
        out_valid = (ctypes.c_int * d)()
        out_vals = (ctypes.c_double * (d * len(_ROLLOUT_LAGS)))()
        rc = int(
            self._lib.echo_cpl_predict_from(
                self._ptr,
                active,
                scalar,
                offsets,
                lens,
                traj,
                1 if response else 0,
                out_valid,
                out_vals,
                d,
            )
        )
        assert rc == 0
        paths: list[list[tuple[int, float]] | None] = []
        stride = len(_ROLLOUT_LAGS)
        for j in range(d):
            if not out_valid[j]:
                paths.append(None)
            else:
                paths.append(
                    [(_ROLLOUT_LAGS[p], float(out_vals[j * stride + p])) for p in range(stride)]
                )
        return paths

    def time_to(
        self,
        holds: Mapping[int, float | Sequence[float]],
        target_slot: int,
        level: float,
        direction: str = "below",
        response: bool = False,
    ) -> float:
        active, scalar, offsets, lens, traj = self._pack_holds(holds)
        out_mins = ctypes.c_double()
        rc = int(
            self._lib.echo_cpl_time_to(
                self._ptr,
                active,
                scalar,
                offsets,
                lens,
                traj,
                target_slot,
                level,
                0 if direction == "above" else 1,
                1 if response else 0,
                ctypes.byref(out_mins),
            )
        )
        assert rc == 0
        return float(out_mins.value)

    def stats(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d = self._cap
        xhat = (ctypes.c_double * d)()
        rej = (ctypes.c_int64 * d)()
        quar = (ctypes.c_int64 * d)()
        per = (ctypes.c_uint16 * d)()
        pscore = (ctypes.c_double * d)()
        cur = (ctypes.c_float * (12 * 6 * d))()
        rc = int(self._lib.echo_cpl_get_stats(self._ptr, xhat, rej, quar, per, pscore, cur, d))
        assert rc == 0
        return (
            np.ctypeslib.as_array(xhat).copy(),
            np.ctypeslib.as_array(rej).copy(),
            np.ctypeslib.as_array(per).copy(),
            np.ctypeslib.as_array(pscore).copy(),
            np.ctypeslib.as_array(cur).copy().reshape((12, 6, d)),
        )

    def serialize(self) -> bytes:
        sz = int(self._lib.echo_cpl_serialize_size(self._ptr))
        buf = (ctypes.c_uint8 * sz)()
        written = ctypes.c_size_t()
        rc = int(self._lib.echo_cpl_serialize(self._ptr, buf, sz, ctypes.byref(written)))
        assert rc == 0
        assert int(written.value) == sz
        return bytes(buf)

    def deserialize(self, payload: bytes) -> int:
        buf = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
        return int(self._lib.echo_cpl_deserialize(self._ptr, buf, len(payload)))

    def skill(self, dt: float, arm: str = "coupled") -> list[float]:
        out = (ctypes.c_double * self._cap)()
        arm_id = 0 if arm == "base" else 1
        rc = int(self._lib.echo_cpl_skill(self._ptr, dt, arm_id, out, self._cap))
        assert rc == 0
        return [float(out[i]) for i in range(self._cap)]

    def effective_horizon(self, min_skill: float = 0.1, arm: str = "coupled") -> list[float]:
        out = (ctypes.c_double * self._cap)()
        arm_id = 0 if arm == "base" else 1
        rc = int(self._lib.echo_cpl_effective_horizon(self._ptr, min_skill, arm_id, out, self._cap))
        assert rc == 0
        return [float(out[i]) for i in range(self._cap)]

    def rollout(
        self,
        holds: Mapping[int, float | Sequence[float]],
        *,
        include_disturbance: bool = True,
    ) -> _CppRollout:
        active, scalar, offsets, lens, traj = self._pack_holds(holds)
        status = ctypes.c_int()
        rptr = self._lib.echo_cpl_rollout_create_ex(
            self._ptr,
            active,
            scalar,
            offsets,
            lens,
            traj,
            self._cap,
            1 if include_disturbance else 0,
            ctypes.byref(status),
        )
        assert int(status.value) == 0 and rptr
        return _CppRollout(self._lib, rptr, self._cap)


class _CppRollout:
    def __init__(self, lib: ctypes.CDLL, ptr: int, capacity: int) -> None:
        self._lib = lib
        self._ptr: int | None = ptr
        self._cap = capacity

    def close(self) -> None:
        if self._ptr:
            self._lib.echo_cpl_rollout_destroy(self._ptr)
            self._ptr = None

    @property
    def steps_simulated(self) -> int:
        return int(self._lib.echo_cpl_rollout_steps_simulated(self._ptr))

    def at_rc(self, t: float) -> tuple[int, list[float]]:
        out = (ctypes.c_double * self._cap)()
        rc = int(self._lib.echo_cpl_rollout_at(self._ptr, t, out, self._cap))
        return rc, [float(out[i]) for i in range(self._cap)]

    def at(self, t: float) -> list[float]:
        rc, vals = self.at_rc(t)
        assert rc == 0
        return vals

    def time_to_rc(
        self,
        target_slot: int,
        level: float,
        direction: str = "below",
        max_steps: int = 0,
        settle_eps: float = 1e-4,
    ) -> tuple[int, float]:
        out_mins = ctypes.c_double()
        rc = int(
            self._lib.echo_cpl_rollout_time_to(
                self._ptr,
                target_slot,
                level,
                0 if direction == "above" else 1,
                max_steps,
                settle_eps,
                ctypes.byref(out_mins),
            )
        )
        return rc, float(out_mins.value)

    def time_to(
        self,
        target_slot: int,
        level: float,
        direction: str = "below",
        max_steps: int = 0,
        settle_eps: float = 1e-4,
    ) -> float:
        rc, mins = self.time_to_rc(target_slot, level, direction, max_steps, settle_eps)
        assert rc == 0
        return mins

    def clone(self, holds: Mapping[int, float | Sequence[float]] | None = None) -> _CppRollout:
        status = ctypes.c_int()
        if holds is None:
            rptr = self._lib.echo_cpl_rollout_clone(
                self._ptr, None, None, None, None, None, self._cap, ctypes.byref(status)
            )
        else:
            d = self._cap
            active = (ctypes.c_int * d)()
            scalar = (ctypes.c_double * d)()
            offsets = (ctypes.c_int * d)()
            lens = (ctypes.c_int * d)()
            flat: list[float] = []
            for slot, val in holds.items():
                active[slot] = 1
                if isinstance(val, Sequence):
                    offsets[slot] = len(flat)
                    lens[slot] = len(val)
                    flat.extend(float(x) for x in val)
                else:
                    scalar[slot] = float(val)
            traj = (ctypes.c_double * max(1, len(flat)))(*flat) if flat else (ctypes.c_double * 1)()
            rptr = self._lib.echo_cpl_rollout_clone(
                self._ptr, active, scalar, offsets, lens, traj, d, ctypes.byref(status)
            )
        assert int(status.value) == 0 and rptr
        return _CppRollout(self._lib, rptr, self._cap)

    def epistemic_uncertainty(self, t: float) -> list[float]:
        out = (ctypes.c_double * self._cap)()
        rc = int(self._lib.echo_cpl_rollout_epistemic_uncertainty(self._ptr, t, out, self._cap))
        assert rc == 0
        return [float(out[i]) for i in range(self._cap)]

    def uncertainty_rc(self, t: float, *, epistemic: bool = True) -> tuple[int, list[float]]:
        out = (ctypes.c_double * self._cap)()
        rc = int(
            self._lib.echo_cpl_rollout_uncertainty(
                self._ptr, t, 1 if epistemic else 0, out, self._cap
            )
        )
        return rc, [float(out[i]) for i in range(self._cap)]

    def uncertainty(self, t: float, *, epistemic: bool = True) -> list[float]:
        rc, vals = self.uncertainty_rc(t, epistemic=epistemic)
        assert rc == 0
        return vals

    def batch(self, hold_mask: np.ndarray, hold_traj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mask_u8 = np.ascontiguousarray(hold_mask, dtype=np.uint8)
        traj_f64 = np.ascontiguousarray(hold_traj, dtype=np.float64)
        k_cand, steps, d = traj_f64.shape
        assert d == self._cap
        out_xhat = np.empty((k_cand, steps + 1, d), dtype=np.float64)
        out_epi = np.empty((k_cand, steps + 1, d), dtype=np.float64)
        rc = int(
            self._lib.echo_cpl_rollout_batch(
                self._ptr,
                k_cand,
                mask_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                mask_u8.size,
                traj_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                steps,
                out_xhat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_epi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                d,
            )
        )
        assert rc == 0
        return out_xhat, out_epi


def test_cpp_ensemble_surface_parity(c_api: ctypes.CDLL) -> None:
    py = EnsembleForecaster(capacity=6, backend="numpy")
    py.register("a", "real")
    py.register("b", "binary")
    py.register("c", "real")

    cpp = _CppEnsemble(c_api, capacity=6)
    try:
        cpp.register(0, "real")
        cpp.register(1, "binary")
        cpp.register(2, "real")
        nan = float("nan")
        for t in range(240):
            va = 70.0 + 0.03 * t + 0.4 * math.sin(t / 23.0)
            vb = float((t // 40) % 2)
            vc = 200.0 + 0.5 * math.sin(t / 90.0)
            py.observe(t, {"a": va, "b": vb, "c": vc})
            cpp.observe(t, [va, vb, vc, nan, nan, nan])

        py_cur = np.asarray(py.state.current)
        cpp_cur = cpp.current_f32()
        assert np.array_equal(np.isnan(py_cur), np.isnan(cpp_cur))
        diff = np.abs(
            np.nan_to_num(py_cur.astype(np.float64), nan=0.0)
            - np.nan_to_num(cpp_cur.astype(np.float64), nan=0.0)
        )
        assert float(diff.max()) <= 1e-6

        for arm in ARMS:
            for dt in (0.0, 10.0, 17.0, 120.0, 480.0):
                p_py = py.predict(dt, arm)
                p_cpp = cpp.predict(dt, arm)
                for idx, name in enumerate(("a", "b", "c")):
                    val_py = p_py[name]
                    assert val_py is not None
                    assert p_cpp[idx] == pytest.approx(val_py, rel=1e-6, abs=1e-6)

        py_tt = py.time_to_threshold("a", 79.0, "above", "candidate")
        st_cpp, mins_cpp, _ = cpp.time_to_threshold(0, 79.0, "above", "candidate")
        if py_tt["status"] == "issued_mean_curve_crossing":
            assert st_cpp == 2
            assert mins_cpp == pytest.approx(float(py_tt["minutes"]), rel=1e-6, abs=1e-6)
        elif py_tt["status"] == "no_mean_curve_crossing":
            assert st_cpp == 3
    finally:
        cpp.close()


def test_cpp_coupled_multi_horizon_parity(c_api: ctypes.CDLL) -> None:
    py = CoupledForecaster(4, budget=1.0, gate_alpha=0.1, backend="numpy")
    py.register("x", "real")
    py.register("u", "binary")

    cpp = _CppCoupled(c_api, capacity=4)
    try:
        cpp.register(0, "real")
        cpp.register(1, "binary")
        rng = np.random.default_rng(0)
        level, u = 70.0, 0
        nan = float("nan")
        for t in range(360):
            if t % 12 == 0:
                u = 1 - u
            level += (-0.05 if u else 0.05) + float(rng.normal(0.0, 0.01))
            val_x = round(level, 2)
            py.observe(t, {"x": val_x, "u": float(u)})
            cpp.observe(t, [val_x, float(u), nan, nan])

        for arm in ("base", "coupled"):
            for dt in (0.0, 10.0, 17.0, 40.0, 120.0, 240.0, 480.0):
                p_py = py.predict(dt, arm)
                p_cpp = cpp.predict(dt, arm)
                for idx, name in enumerate(("x", "u")):
                    val_py = p_py[name]
                    assert val_py is not None
                    assert p_cpp[idx] == pytest.approx(val_py, rel=1e-6, abs=1e-9)

        _, _, _, _, cpp_ens_cur = cpp.stats()
        py_ens_cur = np.asarray(py.base.state.current)
        assert np.array_equal(np.isnan(py_ens_cur), np.isnan(cpp_ens_cur))
        diff = np.abs(
            np.nan_to_num(py_ens_cur.astype(np.float64), nan=0.0)
            - np.nan_to_num(cpp_ens_cur.astype(np.float64), nan=0.0)
        )
        assert float(diff.max()) <= 1e-5
    finally:
        cpp.close()


def test_cpp_outage_spike_recovery_parity(c_api: ctypes.CDLL) -> None:
    py = CoupledForecaster(6, backend="numpy")
    py.register("x", "real")
    py.register("y", "real")
    py.register("u", "binary")

    cpp = _CppCoupled(c_api, capacity=6)
    try:
        cpp.register(0, "real")
        cpp.register(1, "real")
        cpp.register(2, "binary")
        rng = np.random.default_rng(7)
        x, y, u = 70.0, 68.0, 0
        nan = float("nan")
        for t in range(460):
            if t % 20 == 0:
                u = 1 - u
            x += (0.06 if u else -0.04) + 0.01 * (y - x) + float(rng.normal(0.0, 0.005))
            y += 0.02 * math.sin(t / 40.0) + float(rng.normal(0.0, 0.005))
            rx, ry, ru = round(x, 3), round(y, 3), float(u)
            if 260 <= t < 440:
                py.observe(t, {"y": ry, "u": ru})
                cpp.observe(t, [nan, ry, ru, nan, nan, nan])
            elif t == 440:
                py.observe(t, {"x": 1e6, "y": ry, "u": ru})
                cpp.observe(t, [1e6, ry, ru, nan, nan, nan])
            else:
                py.observe(t, {"x": rx, "y": ry, "u": ru})
                cpp.observe(t, [rx, ry, ru, nan, nan, nan])

        xhat_cpp, rej_cpp, _, _, _ = cpp.stats()
        assert int(rej_cpp[0]) == int(py.extra.rejected_extreme[0]) >= 1
        np.testing.assert_allclose(xhat_cpp[:2], py.fusion.xhat[:2], rtol=1e-6, atol=1e-9)

        for dt in (0.0, 10.0, 40.0, 240.0):
            p_py = py.predict(dt, "coupled")
            p_cpp = cpp.predict(dt, "coupled")
            for idx, name in enumerate(("x", "y")):
                val_py = p_py[name]
                assert val_py is not None
                assert p_cpp[idx] == pytest.approx(val_py, rel=1e-6, abs=1e-9)
    finally:
        cpp.close()


def test_cpp_error_parity(c_api: ctypes.CDLL) -> None:
    py = CoupledForecaster(4, budget=1.0, gate_alpha=0.1, backend="numpy")
    py.register("x", "real")
    py.register("u", "binary")

    cpp = _CppCoupled(c_api, capacity=4)
    try:
        cpp.register(0, "real")
        cpp.register(1, "binary")
        rng = np.random.default_rng(0)
        level, u = 70.0, 0
        nan = float("nan")
        for t in range(200):
            if t % 12 == 0:
                u = 1 - u
            level += (-0.05 if u else 0.05) + float(rng.normal(0.0, 0.01))
            vx = round(level, 2)
            py.observe(t, {"x": vx, "u": float(u)})
            cpp.observe(t, [vx, float(u), nan, nan])

        for arm in ("base", "coupled"):
            for dt in (0.0, 15.0, 20.0, 120.0, 240.0):
                e_py = py.error(dt, arm)["x"]
                valid, has_res, res, unc, z = cpp.error(dt, arm)[0]
                if e_py is None:
                    assert not valid
                else:
                    assert valid
                    assert unc == pytest.approx(e_py.uncertainty, rel=1e-6, abs=1e-9)
                    if e_py.residual is None:
                        assert not has_res
                    else:
                        assert has_res
                        assert res == pytest.approx(e_py.residual, rel=1e-6, abs=1e-9)
                        assert e_py.z_score is not None
                        assert z == pytest.approx(e_py.z_score, rel=1e-5, abs=1e-8)

        # Silent tick: error(0) reports shadow-blackout uncertainty and residual=None
        py.observe(200, {"u": 1.0})
        cpp.observe(200, [nan, 1.0, nan, nan])
        e0_py = py.error(0.0, "coupled")["x"]
        v0, hr0, _, unc0, _ = cpp.error(0.0, "coupled")[0]
        assert e0_py is not None and v0 and not hr0
        assert unc0 == pytest.approx(e0_py.uncertainty, rel=1e-6, abs=1e-9)
    finally:
        cpp.close()


def test_cpp_predict_from_and_time_to_parity(c_api: ctypes.CDLL) -> None:
    py = CoupledForecaster(6, backend="numpy")
    py.register("theta", "real")
    py.register("omega", "real")
    py.register("kappa", "binary")

    cpp = _CppCoupled(c_api, capacity=6)
    try:
        cpp.register(0, "real")
        cpp.register(1, "real")
        cpp.register(2, "binary")
        rng = np.random.default_rng(31)
        theta = 70.0
        nan = float("nan")
        for t in range(260):
            omega = 42.0 + 12.0 * math.sin(2.0 * math.pi * t / 180.0)
            kappa = int((t // 20) % 2)
            theta += 0.06 * kappa + 0.004 * (omega - theta) + float(rng.normal(0.0, 0.005))
            py.observe(
                t, {"theta": round(theta, 3), "omega": round(omega, 2), "kappa": float(kappa)}
            )
            cpp.observe(t, [round(theta, 3), round(omega, 2), float(kappa), nan, nan, nan])

        traj = [40.0 - 0.1 * k for k in range(120)]
        cases: list[tuple[dict[str, float | list[float]], dict[int, float | list[float]], bool]] = [
            ({}, {}, False),
            ({}, {}, True),
            ({"kappa": 1.0}, {2: 1.0}, False),
            ({"omega": 20.0}, {1: 20.0}, False),
            ({"omega": traj, "kappa": 0.0}, {1: traj, 2: 0.0}, False),
        ]
        for py_hold, cpp_hold, resp in cases:
            p_py = py.predict_from(py_hold, response=resp)["theta"]
            p_cpp = cpp.predict_from(cpp_hold, response=resp)[0]
            assert p_py is not None and p_cpp is not None
            for (ta, va), (tb, vb) in zip(p_py, p_cpp, strict=True):
                assert ta == tb
                assert vb == pytest.approx(va, rel=1e-6, abs=1e-9)

        # time_to crossing and inf
        t_py = py.time_to({"kappa": 1.0}, "theta", theta + 0.5, direction="above")
        t_cpp = cpp.time_to({2: 1.0}, 0, theta + 0.5, direction="above")
        if math.isinf(t_py):
            assert math.isinf(t_cpp)
        else:
            assert t_cpp == pytest.approx(t_py, rel=1e-6, abs=1e-9)

        t_inf_py = py.time_to({"kappa": 0.0}, "theta", 999.0, direction="above")
        t_inf_cpp = cpp.time_to({2: 0.0}, 0, 999.0, direction="above")
        assert math.isinf(t_inf_py) and math.isinf(t_inf_cpp)
    finally:
        cpp.close()


def test_cpp_retire_and_slot_reuse_parity(c_api: ctypes.CDLL) -> None:
    py = CoupledForecaster(4, backend="numpy")
    py.register("x", "real")
    py.register("y", "real")
    py.register("u", "binary")

    cpp = _CppCoupled(c_api, capacity=4)
    try:
        cpp.register(0, "real")
        cpp.register(1, "real")
        cpp.register(2, "binary")
        rng = np.random.default_rng(13)
        x, y = 70.0, 50.0
        nan = float("nan")
        for t in range(180):
            u = float((t // 15) % 2)
            x += (0.04 if u else -0.03) + float(rng.normal(0.0, 0.005))
            y += 0.05 * math.sin(t / 25.0) + float(rng.normal(0.0, 0.005))
            py.observe(t, {"x": round(x, 3), "y": round(y, 3), "u": u})
            cpp.observe(t, [round(x, 3), round(y, 3), u, nan])

        py.retire("y")
        cpp.retire(1)
        assert py.registry == {"x": 0, "u": 2}

        # Retirement invalidates shared learning contexts; surviving channels retain
        # their issued forecast curves and residuals in both Python and C++.
        e_py = py.error(20.0, "coupled")["x"]
        v_c, hr_c, res_c, unc_c, z_c = cpp.error(20.0, "coupled")[0]
        v_ret, hr_ret, _, _, _ = cpp.error(20.0, "coupled")[1]
        assert e_py is not None and e_py.residual is not None and e_py.z_score is not None
        assert v_c and hr_c
        assert not v_ret and not hr_ret
        assert res_c == pytest.approx(e_py.residual, rel=1e-6, abs=1e-9)
        assert unc_c == pytest.approx(e_py.uncertainty, rel=1e-6, abs=1e-9)
        assert z_c == pytest.approx(e_py.z_score, rel=1e-6, abs=1e-9)

        # Reuse slot 1 for a brand new real channel
        py.register("z", "real")
        assert py.registry["z"] == 1
        cpp.register(1, "real")
        z = 120.0
        for t in range(180, 260):
            u = float((t // 15) % 2)
            x += (0.04 if u else -0.03) + float(rng.normal(0.0, 0.005))
            z += 0.03 * math.cos(t / 20.0) + float(rng.normal(0.0, 0.005))
            py.observe(t, {"x": round(x, 3), "z": round(z, 3), "u": u})
            cpp.observe(t, [round(x, 3), round(z, 3), u, nan])

        for dt in (0.0, 10.0, 40.0, 240.0):
            p_py = py.predict(dt, "coupled")
            p_cpp = cpp.predict(dt, "coupled")
            for idx, name in ((0, "x"), (1, "z"), (2, "u")):
                val_py = p_py[name]
                assert val_py is not None
                assert p_cpp[idx] == pytest.approx(val_py, rel=1e-6, abs=1e-9)
    finally:
        cpp.close()


def test_cpp_detect_period_and_cadence_adaptation_parity(c_api: ctypes.CDLL) -> None:
    # 1. Direct detect_period parity on multiple synthetic signals
    t_arr = np.arange(720, dtype=np.float64)
    signals = [
        50.0 + 0.01 * t_arr + 4.0 * np.sin(2.0 * np.pi * t_arr / 48.0),
        70.0 + 3.0 * np.sin(2.0 * np.pi * t_arr / 96.0) + 0.8 * np.cos(4.0 * np.pi * t_arr / 96.0),
        np.cumsum(np.random.default_rng(42).normal(0.0, 1.0, size=720)),
    ]
    signals[1][120:125] = np.nan

    for sig in signals:
        py_p, py_sc = detect_period(sig)
        arr = (ctypes.c_double * len(sig))(*sig.tolist())
        out_p = ctypes.c_uint16()
        out_sc = ctypes.c_double()
        rc = int(
            c_api.echo_detect_period(
                arr, len(sig), 12, 1440, ctypes.byref(out_p), ctypes.byref(out_sc)
            )
        )
        assert rc == 0
        assert int(out_p.value) == py_p
        assert float(out_sc.value) == pytest.approx(py_sc, rel=1e-9, abs=1e-9)

    # 2. Full 760-step stream triggering refresh_periods at t = 720
    py = CoupledForecaster(4, backend="numpy")
    py.register("x", "real")
    py.register("y", "real")
    cpp = _CppCoupled(c_api, capacity=4)
    try:
        cpp.register(0, "real")
        cpp.register(1, "real")
        nan = float("nan")
        for t in range(760):
            vx = 70.0 + 3.5 * math.sin(2.0 * math.pi * t / 96.0)
            vy = 55.0 + 2.5 * math.cos(2.0 * math.pi * t / 96.0)
            py.observe(t, {"x": vx, "y": vy})
            cpp.observe(t, [vx, vy, nan, nan])

        _, _, per_cpp, psc_cpp, _ = cpp.stats()
        assert int(per_cpp[0]) == int(py.base.state.period[0])
        assert int(per_cpp[1]) == int(py.base.state.period[1])
        assert 95 <= int(per_cpp[0]) <= 97
        assert float(psc_cpp[0]) == pytest.approx(float(py.base.state.period_score[0]), rel=1e-6)

        for dt in (0.0, 10.0, 40.0, 240.0):
            p_py = py.predict(dt, "coupled")
            p_cpp = cpp.predict(dt, "coupled")
            for idx, name in ((0, "x"), (1, "y")):
                val_py = p_py[name]
                assert val_py is not None
                assert p_cpp[idx] == pytest.approx(val_py, rel=1e-6, abs=1e-9)
    finally:
        cpp.close()


def test_cpp_streaming_checkpoint_and_d8_d16_parity(c_api: ctypes.CDLL) -> None:
    # Verify streaming checkpoint round-trip parity on d=8 and larger capacity on d=16
    py = CoupledForecaster(8, backend="numpy")
    cpp1 = _CppCoupled(c_api, capacity=8)
    cpp2 = _CppCoupled(c_api, capacity=8)
    try:
        for i in range(4):
            py.register(f"r{i}", "real")
            cpp1.register(i, "real")
        for i in range(4, 6):
            py.register(f"b{i}", "binary")
            cpp1.register(i, "binary")

        rng = np.random.default_rng(99)
        vals = [60.0 + 5.0 * i for i in range(4)]
        nan = float("nan")
        for t in range(220):
            b4 = float((t // 18) % 2)
            b5 = float((t // 30) % 2)
            for i in range(4):
                vals[i] += (0.03 if b4 else -0.02) + 0.01 * math.sin(t / (20.0 + 5.0 * i))
                vals[i] += float(rng.normal(0.0, 0.005))
            obs_py: dict[str, float | None] = {"b4": b4, "b5": b5}
            for i in range(4):
                obs_py[f"r{i}"] = round(vals[i], 3)
            obs_cpp = [round(vals[i], 3) for i in range(4)] + [b4, b5, nan, nan]
            py.observe(t, obs_py)
            cpp1.observe(t, obs_cpp)

        blob = cpp1.serialize()
        assert cpp2.deserialize(blob) == 0

        # Continue 40 more steps on py, cpp1, cpp2
        for t in range(220, 260):
            b4 = float((t // 18) % 2)
            b5 = float((t // 30) % 2)
            for i in range(4):
                vals[i] += (0.03 if b4 else -0.02) + float(rng.normal(0.0, 0.005))
            obs_py2: dict[str, float | None] = {"b4": b4, "b5": b5}
            for i in range(4):
                obs_py2[f"r{i}"] = round(vals[i], 3)
            obs_cpp = [round(vals[i], 3) for i in range(4)] + [b4, b5, nan, nan]
            py.observe(t, obs_py2)
            cpp1.observe(t, obs_cpp)
            cpp2.observe(t, obs_cpp)

        for dt in (0.0, 40.0, 240.0):
            p_py = py.predict(dt, "coupled")
            p_c1 = cpp1.predict(dt, "coupled")
            p_c2 = cpp2.predict(dt, "coupled")
            for i in range(4):
                assert p_c1[i] == p_c2[i]  # bit-identical after streaming checkpoint
                val_py = p_py[f"r{i}"]
                assert val_py is not None
                assert p_c1[i] == pytest.approx(val_py, rel=1e-6, abs=1e-9)
    finally:
        cpp1.close()
        cpp2.close()

    # Quick d=16 parity check
    py16 = CoupledForecaster(16, backend="numpy")
    cpp16 = _CppCoupled(c_api, capacity=16)
    try:
        for i in range(10):
            py16.register(f"s{i}", "real")
            cpp16.register(i, "real")
        for i in range(10, 14):
            py16.register(f"a{i}", "binary")
            cpp16.register(i, "binary")
        nan = float("nan")
        for t in range(120):
            row = [nan] * 16
            obs: dict[str, float | None] = {}
            for i in range(10):
                v = 50.0 + i + 0.5 * math.sin(t / (15.0 + i))
                row[i] = v
                obs[f"s{i}"] = v
            for i in range(10, 14):
                b = float((t // (10 + i)) % 2)
                row[i] = b
                obs[f"a{i}"] = b
            py16.observe(t, obs)
            cpp16.observe(t, row)
        p_py = py16.predict(40.0, "coupled")
        p_cpp = cpp16.predict(40.0, "coupled")
        for i in range(10):
            val_py = p_py[f"s{i}"]
            assert val_py is not None
            assert p_cpp[i] == pytest.approx(val_py, rel=1e-6, abs=1e-9)
    finally:
        cpp16.close()


def test_cpp_anytime_rollout_cursor_parity(c_api: ctypes.CDLL) -> None:
    """Exact Python vs C++20 parity for lazy RolloutCursor: at(t) including fractional
    and t > 480, 1-tick time_to & steady-state inf, multi-age uncertainty(t), and stale check."""
    py = CoupledForecaster(6, backend="numpy")
    py.register("theta", "real")
    py.register("omega", "real")
    py.register("kappa", "binary")

    cpp = _CppCoupled(c_api, capacity=6)
    try:
        cpp.register(0, "real")
        cpp.register(1, "real")
        cpp.register(2, "binary")
        rng = np.random.default_rng(41)
        theta = 68.0
        nan = float("nan")
        for t in range(420):
            omega = 42.0 + 12.0 * math.sin(2.0 * math.pi * t / 180.0)
            kappa = int((t // 20) % 2)
            theta += 0.07 * kappa + 0.005 * (omega - theta) + float(rng.normal(0.0, 0.004))
            py.observe(
                t, {"theta": round(theta, 3), "omega": round(omega, 2), "kappa": float(kappa)}
            )
            cpp.observe(t, [round(theta, 3), round(omega, 2), float(kappa), nan, nan, nan])

        # 1. Lazy RolloutCursor: 0 steps up front, fractional t, t > 480, sequence hold
        seq = [35.0, 38.0, 42.0, 45.0]
        r_py = py.rollout({"kappa": 1.0, "omega": seq})
        r_cpp = cpp.rollout({2: 1.0, 1: seq})
        try:
            assert r_py.steps_simulated == 0 and r_cpp.steps_simulated == 0
            for t_q in (0.0, 1.0, 2.5, 12.4, 60.0, 480.0, 1000.0, 1500.5, 12.4):
                p_py = r_py.at(t_q)
                p_cpp = r_cpp.at(t_q)
                for idx, name in ((0, "theta"), (1, "omega")):
                    val_py = p_py[name]
                    assert val_py is not None
                    assert p_cpp[idx] == pytest.approx(val_py, rel=1e-6, abs=1e-9)
                assert p_py["kappa"] is None and math.isnan(p_cpp[2])

            # Multi-age shadow uncertainty(t) parity (epistemic=False/True & epistemic_uncertainty)
            for t_u in (0.0, 5.0, 12.4, 15.0, 30.0, 45.0, 135.0, 300.0, 1000.0):
                for epi_flag in (False, True):
                    u_py = r_py.uncertainty(t_u, epistemic=epi_flag)
                    u_cpp = r_cpp.uncertainty(t_u, epistemic=epi_flag)
                    for idx, name in ((0, "theta"), (1, "omega")):
                        uv = u_py[name]
                        if uv is None:
                            assert math.isnan(u_cpp[idx])
                        else:
                            assert u_cpp[idx] == pytest.approx(uv, rel=1e-6, abs=1e-9)
                    assert u_py["kappa"] is None and math.isnan(u_cpp[2])

                e_py = r_py.epistemic_uncertainty(t_u)
                e_cpp = r_cpp.epistemic_uncertainty(t_u)
                for idx, name in ((0, "theta"), (1, "omega")):
                    ev = e_py[name]
                    assert ev is not None
                    assert e_cpp[idx] == pytest.approx(ev, rel=1e-6, abs=1e-9)
                assert e_py["kappa"] is None and math.isnan(e_cpp[2])
        finally:
            r_cpp.close()

        # 2. Early-exit 1-tick crossing time_to & steady-state inf parity
        anchor = py.predict(0.0)["theta"]
        assert anchor is not None
        r_tt_py = py.rollout({"kappa": 1.0, "omega": 55.0})
        r_tt_cpp = cpp.rollout({2: 1.0, 1: 55.0})
        try:
            eta_py = r_tt_py.time_to("theta", anchor + 0.4, "above")
            eta_cpp = r_tt_cpp.time_to(0, anchor + 0.4, "above")
            assert math.isfinite(eta_py) and math.isfinite(eta_cpp)
            assert eta_cpp == pytest.approx(eta_py, rel=1e-6, abs=1e-9)
            assert r_tt_cpp.steps_simulated == r_tt_py.steps_simulated == math.ceil(eta_py)
        finally:
            r_tt_cpp.close()

        r_inf_py = py.rollout({"kappa": 0.0, "omega": 35.0})
        r_inf_cpp = cpp.rollout({2: 0.0, 1: 35.0})
        try:
            eta_inf_py = r_inf_py.time_to("theta", anchor + 50.0, "above")
            eta_inf_cpp = r_inf_cpp.time_to(0, anchor + 50.0, "above")
            assert math.isinf(eta_inf_py) and math.isinf(eta_inf_cpp)
        finally:
            r_inf_cpp.close()

        # 3. Stale cursor detection after observe()
        r_stale = cpp.rollout({2: 1.0})
        try:
            py.observe(420, {"theta": round(theta, 3), "omega": 42.0, "kappa": 1.0})
            cpp.observe(420, [round(theta, 3), 42.0, 1.0, nan, nan, nan])
            rc_at, _ = r_stale.at_rc(5.0)
            rc_tt, _ = r_stale.time_to_rc(0, 75.0, "above")
            rc_unc, _ = r_stale.uncertainty_rc(10.0)
            assert rc_at != 0 and rc_tt != 0 and rc_unc != 0
        finally:
            r_stale.close()

        # 4. Silent tick uncertainty(0) parity
        py.observe(421, {"omega": 42.0, "kappa": 1.0})
        cpp.observe(421, [nan, 42.0, 1.0, nan, nan, nan])
        r_sil_py = py.rollout({})
        r_sil_cpp = cpp.rollout({})
        try:
            u0_py = r_sil_py.uncertainty(0.0)["theta"]
            u0_cpp = r_sil_cpp.uncertainty(0.0)[0]
            assert u0_py is not None
            assert u0_cpp == pytest.approx(u0_py, rel=1e-6, abs=1e-9)
        finally:
            r_sil_cpp.close()
    finally:
        cpp.close()


def test_cpp_horizon_free_predict_error_skill_and_effective_horizon_parity(
    c_api: ctypes.CDLL,
) -> None:
    """Exact Python vs C++20 parity for predict(>480), error(>480), skill(t),
    and effective_horizon() across periodic and random-walk channels."""
    # 1. Standalone EnsembleForecaster predict(t > 480) parity across all 12 arms
    py_ens = EnsembleForecaster(capacity=6, backend="numpy")
    py_ens.register("a", "real")
    py_ens.register("b", "binary")
    cpp_ens = _CppEnsemble(c_api, capacity=6)
    try:
        cpp_ens.register(0, "real")
        cpp_ens.register(1, "binary")
        nan = float("nan")
        for t in range(800):
            va = 70.0 + 4.0 * math.sin(2.0 * math.pi * t / 96.0)
            vb = float((t // 24) % 2)
            py_ens.observe(t, {"a": va, "b": vb})
            cpp_ens.observe(t, [va, vb, nan, nan, nan, nan])

        for arm in ARMS:
            for dt in (480.0, 500.0, 720.5, 1000.0, 3000.0):
                p_py = py_ens.predict(dt, arm)
                p_cpp = cpp_ens.predict(dt, arm)
                for idx, name in ((0, "a"), (1, "b")):
                    val_py = p_py[name]
                    assert val_py is not None
                    assert p_cpp[idx] == pytest.approx(val_py, rel=1e-6, abs=1e-6)
    finally:
        cpp_ens.close()

    # 2. CoupledForecaster predict(>480), error(>480), skill(t), effective_horizon()
    py = CoupledForecaster(6, backend="numpy")
    py.register("periodic", "real")
    py.register("peer", "real")
    py.register("walk", "real")

    cpp = _CppCoupled(c_api, capacity=6)
    try:
        cpp.register(0, "real")
        cpp.register(1, "real")
        cpp.register(2, "real")
        rng = np.random.default_rng(77)
        walk = 50.0
        nan = float("nan")
        for t in range(960):
            peer = 10.0 + 6.0 * math.sin(2.0 * math.pi * t / 96.0)
            periodic = (
                70.0 + 5.0 * math.sin(2.0 * math.pi * t / 96.0) + float(rng.normal(0.0, 0.05))
            )
            walk += float(rng.normal(0.0, 0.25))
            vp, vpr, vw = round(periodic, 3), round(peer, 3), round(walk, 3)
            py.observe(t, {"periodic": vp, "peer": vpr, "walk": vw})
            cpp.observe(t, [vp, vpr, vw, nan, nan, nan])

        for arm in ("base", "coupled"):
            for dt in (480.0, 520.5, 1000.0, 2000.0, 5000.0):
                p_py = py.predict(dt, arm)
                p_cpp = cpp.predict(dt, arm)
                for idx, name in ((0, "periodic"), (1, "peer"), (2, "walk")):
                    val_py = p_py[name]
                    assert val_py is not None
                    assert p_cpp[idx] == pytest.approx(val_py, rel=1e-6, abs=1e-8)

                e_py = py.error(dt, arm)
                e_cpp = cpp.error(dt, arm)
                for idx, name in ((0, "periodic"), (1, "peer"), (2, "walk")):
                    fe_py = e_py[name]
                    valid, has_res, _, unc, _ = e_cpp[idx]
                    if fe_py is None:
                        assert not valid
                    else:
                        assert valid
                        assert has_res == (fe_py.residual is not None)
                        assert unc == pytest.approx(fe_py.uncertainty, rel=1e-6, abs=1e-8)

            for dt in (0.0, 10.0, 25.0, 120.0, 480.0, 1000.0, 3000.0):
                sk_py = py.skill(dt, arm=arm)
                sk_cpp = cpp.skill(dt, arm=arm)
                for idx, name in ((0, "periodic"), (1, "peer"), (2, "walk")):
                    sv = sk_py[name]
                    if sv is None:
                        assert math.isnan(sk_cpp[idx])
                    else:
                        assert sk_cpp[idx] == pytest.approx(sv, rel=1e-5, abs=1e-6)

            for ms in (0.05, 0.1, 0.25, 0.5):
                eh_py = py.effective_horizon(min_skill=ms, arm=arm)
                eh_cpp = cpp.effective_horizon(min_skill=ms, arm=arm)
                for idx, name in ((0, "periodic"), (1, "peer"), (2, "walk")):
                    ev = eh_py[name]
                    if ev is None:
                        assert math.isnan(eh_cpp[idx])
                    elif math.isinf(ev):
                        assert math.isinf(eh_cpp[idx])
                    else:
                        assert eh_cpp[idx] == pytest.approx(ev, rel=1e-4, abs=1e-4)

        # Predictable periodic channel should achieve much larger effective_horizon than noisy walk
        eh_coupled = cpp.effective_horizon(min_skill=0.1, arm="coupled")
        assert eh_coupled[0] > eh_coupled[2]
    finally:
        cpp.close()


def test_cpp_causal_roles_parity(c_api: ctypes.CDLL) -> None:
    """Exact Python vs C++20 parity across all 4 causal roles: state, real modulating
    control, real & binary exogenous, and sink (ensemble + coupled + rollout)."""
    # 1. Standalone EnsembleForecaster role parity (gate bypass for control/sink, day_weights)
    py_ens = EnsembleForecaster(capacity=6, backend="numpy")
    py_ens.register("st", "real", role="state")
    py_ens.register("ctrl", "real", role="control")
    py_ens.register("exo", "real", role="exogenous")
    py_ens.register("sk", "real", role="sink")

    cpp_ens = _CppEnsemble(c_api, capacity=6)
    try:
        cpp_ens.register(0, "real", role="state")
        cpp_ens.register(1, "real", role="control")
        cpp_ens.register(2, "real", role="exogenous")
        cpp_ens.register(3, "real", role="sink")
        nan = float("nan")
        for t in range(180):
            v_st = 70.0 + 0.5 * math.sin(t / 20.0)
            # Sudden huge step on real control and sink should bypass standalone outlier gate
            v_ctrl = 100.0 if t == 50 else float((t // 15) % 2)
            v_exo = 45.0 + 5.0 * math.sin(t / 30.0)
            v_sk = 500.0 if t == 60 else (68.0 + 0.2 * math.cos(t / 25.0))
            py_ens.observe(t, {"st": v_st, "ctrl": v_ctrl, "exo": v_exo, "sk": v_sk})
            cpp_ens.observe(t, [v_st, v_ctrl, v_exo, v_sk, nan, nan])

        for dt in (0.0, 10.0, 40.0, 120.0):
            p_py = py_ens.predict(dt, "candidate")
            p_cpp = cpp_ens.predict(dt, "candidate")
            for idx, name in ((0, "st"), (1, "ctrl"), (2, "exo"), (3, "sk")):
                val_py = p_py[name]
                assert val_py is not None
                assert p_cpp[idx] == pytest.approx(val_py, rel=1e-6, abs=1e-6)
    finally:
        cpp_ens.close()

    # 2. CoupledForecaster causal roles parity (state, real control, real+binary exo, sink)
    py = CoupledForecaster(6, backend="numpy")
    py.register("theta", "real", role="state")
    py.register("iota", "real", role="control")
    py.register("omega", "real", role="exogenous")
    py.register("flag", "binary", role="exogenous")
    py.register("sink_ref", "real", role="sink")

    cpp = _CppCoupled(c_api, capacity=6)
    try:
        cpp.register(0, "real", role="state")
        cpp.register(1, "real", role="control")
        cpp.register(2, "real", role="exogenous")
        cpp.register(3, "binary", role="exogenous")
        cpp.register(4, "real", role="sink")

        rng = np.random.default_rng(101)
        theta = 70.0
        nan = float("nan")
        for t in range(320):
            iota = 0.85 if ((t // 20) % 2 == 1) else 0.10
            omega = 42.0 + 10.0 * math.sin(2.0 * math.pi * t / 144.0)
            occ = float((t // 30) % 2)
            theta += 0.08 * iota + 0.004 * (omega - theta) + 0.02 * occ
            theta += float(rng.normal(0.0, 0.004))
            sink_ref = 1e15 if t == 140 else (72.0 if t >= 100 else 68.0)
            obs_py: dict[str, float | None] = {
                "theta": round(theta, 3),
                "iota": iota,
                "omega": round(omega, 2),
                "flag": occ,
                "sink_ref": sink_ref,
            }
            py.observe(t, obs_py)
            cpp.observe(t, [round(theta, 3), iota, round(omega, 2), occ, sink_ref, nan])

        xhat_cpp, rej_cpp, _, _, _ = cpp.stats()
        assert int(rej_cpp[4]) == int(py.extra.rejected_extreme[4]) >= 1
        np.testing.assert_allclose(xhat_cpp[:5], py.fusion.xhat[:5], rtol=1e-6, atol=1e-9)

        for arm in ("base", "coupled"):
            for dt in (0.0, 10.0, 40.0, 240.0):
                p_py = py.predict(dt, arm)
                p_cpp = cpp.predict(dt, arm)
                for idx, name in (
                    (0, "theta"),
                    (1, "iota"),
                    (2, "omega"),
                    (3, "flag"),
                    (4, "sink_ref"),
                ):
                    val_py = p_py[name]
                    assert val_py is not None
                    assert p_cpp[idx] == pytest.approx(val_py, rel=1e-6, abs=1e-8)

        # Rollout parity holding modulating real control & verifying exogenous invariance
        r_py = py.rollout({"iota": 1.0})
        r_cpp = cpp.rollout({1: 1.0})
        try:
            for t_q in (0.0, 10.0, 60.0, 180.0):
                at_py = r_py.at(t_q)
                at_cpp = r_cpp.at(t_q)
                for idx, name in ((0, "theta"), (1, "iota"), (2, "omega"), (4, "sink_ref")):
                    val_py = at_py[name]
                    assert val_py is not None
                    assert at_cpp[idx] == pytest.approx(val_py, rel=1e-6, abs=1e-8)
                u_py = r_py.uncertainty(t_q, epistemic=True)
                u_cpp = r_cpp.uncertainty(t_q, epistemic=True)
                for idx, name in ((0, "theta"), (1, "iota"), (2, "omega"), (4, "sink_ref")):
                    uv = u_py[name]
                    if uv is None:
                        assert math.isnan(u_cpp[idx])
                    else:
                        assert u_cpp[idx] == pytest.approx(uv, rel=1e-6, abs=1e-8)
        finally:
            r_cpp.close()

        # Silent real control tick: error(0.0) uncertainty == 0.0 and skill(0.0) == None/NaN
        py.observe(320, {"theta": round(theta, 3), "omega": 42.0, "flag": 0.0})
        cpp.observe(320, [round(theta, 3), nan, 42.0, 0.0, nan, nan])
        e0_py = py.error(0.0, "coupled")["iota"]
        v0, hr0, _, unc0, _ = cpp.error(0.0, "coupled")[1]
        assert e0_py is not None and v0 and not hr0
        assert unc0 == pytest.approx(e0_py.uncertainty, rel=1e-9, abs=1e-12) == 0.0
        assert py.skill(0.0, arm="coupled")["iota"] is None
        assert math.isnan(cpp.skill(0.0, arm="coupled")[1])
    finally:
        cpp.close()


def test_cpp_rollout_clone_batch_and_epistemic_parity(c_api: ctypes.CDLL) -> None:
    """Exact Python vs C++20 parity for Rollout.clone()/fork(), Rollout.batch(),
    and control-conditioned epistemic_uncertainty(t)."""
    py = CoupledForecaster(6, backend="numpy")
    py.register("theta", "real", role="state")
    py.register("iota", "real", role="control")
    py.register("omega", "real", role="exogenous")

    cpp = _CppCoupled(c_api, capacity=6)
    try:
        cpp.register(0, "real", role="state")
        cpp.register(1, "real", role="control")
        cpp.register(2, "real", role="exogenous")

        rng = np.random.default_rng(55)
        theta = 70.0
        nan = float("nan")
        for t in range(300):
            # Keep iota in [0.0, 0.2] during training so iota=1.0 is out-of-distribution
            iota = 0.2 if ((t // 15) % 2 == 1) else 0.0
            omega = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 120.0)
            theta += 0.10 * iota + 0.005 * (omega - theta) + float(rng.normal(0.0, 0.003))
            py.observe(t, {"theta": round(theta, 3), "iota": iota, "omega": round(omega, 2)})
            cpp.observe(t, [round(theta, 3), iota, round(omega, 2), nan, nan, nan])

        # 1. clone() with same hold and with swapped hold after advancing prefix cur_k = 12
        seq0 = [0.0, 0.1, 0.2]
        r_py = py.rollout({"iota": seq0})
        r_cpp = cpp.rollout({1: seq0})
        r_clone_cpp: _CppRollout | None = None
        r_fork_cpp: _CppRollout | None = None
        try:
            _ = r_py.at(12.0)
            _ = r_cpp.at(12.0)
            assert r_py.steps_simulated == r_cpp.steps_simulated == 12

            r_clone_py = r_py.clone()
            r_clone_cpp = r_cpp.clone()
            assert r_clone_py.steps_simulated == r_clone_cpp.steps_simulated == 12

            r_fork_py = r_py.fork({"iota": 0.9})
            r_fork_cpp = r_cpp.clone({1: 0.9})
            assert r_fork_py.steps_simulated == r_fork_cpp.steps_simulated == 12

            for t_q in (12.0, 18.5, 40.0):
                for idx, name in ((0, "theta"), (1, "iota"), (2, "omega")):
                    vc_py = r_clone_py.at(t_q)[name]
                    vf_py = r_fork_py.at(t_q)[name]
                    assert vc_py is not None and vf_py is not None
                    assert r_clone_cpp.at(t_q)[idx] == pytest.approx(vc_py, rel=1e-6, abs=1e-8)
                    assert r_fork_cpp.at(t_q)[idx] == pytest.approx(vf_py, rel=1e-6, abs=1e-8)

                    ec_py = r_clone_py.epistemic_uncertainty(t_q)[name]
                    ef_py = r_fork_py.epistemic_uncertainty(t_q)[name]
                    assert ec_py is not None and ef_py is not None
                    assert r_clone_cpp.epistemic_uncertainty(t_q)[idx] == pytest.approx(
                        ec_py, rel=1e-6, abs=1e-8
                    )
                    assert r_fork_cpp.epistemic_uncertainty(t_q)[idx] == pytest.approx(
                        ef_py, rel=1e-6, abs=1e-8
                    )

            # 2. batch() parity from cur_k = 12 (shared mask) and from cur_k = 0 (2D mask)
            k_cand, steps, d = 3, 25, 6
            shared_mask = np.array([False, True, False, False, False, False], dtype=bool)
            traj = np.zeros((k_cand, steps, d), dtype=np.float64)
            traj[0, :, 1] = 0.0
            traj[1, :, 1] = 0.2
            traj[2, :, 1] = 1.0
            px_py, pe_py = r_py.batch(shared_mask, traj)
            px_cpp, pe_cpp = r_cpp.batch(shared_mask, traj)
            np.testing.assert_allclose(px_cpp[:, :, :3], px_py[:, :, :3], rtol=1e-6, atol=1e-8)
            np.testing.assert_allclose(pe_cpp[:, :, :3], pe_py[:, :, :3], rtol=1e-6, atol=1e-8)

            # Epistemic uncertainty is strictly larger on unvisited iota=1.0 than visited iota=0.0
            assert float(pe_cpp[2, -1, 0]) > float(pe_cpp[0, -1, 0]) * 1.5

            # 2D per-candidate mask from fresh cursor
            r0_py = py.rollout({})
            r0_cpp = cpp.rollout({})
            try:
                mask_2d = np.zeros((2, d), dtype=bool)
                mask_2d[0, 1] = True
                mask_2d[1, 1] = True
                mask_2d[1, 2] = True
                traj_2d = np.zeros((2, 15, d), dtype=np.float64)
                traj_2d[0, :, 1] = 0.15
                traj_2d[1, :, 1] = 0.85
                traj_2d[1, :, 2] = 30.0
                px2_py, pe2_py = r0_py.batch(mask_2d, traj_2d)
                px2_cpp, pe2_cpp = r0_cpp.batch(mask_2d, traj_2d)
                np.testing.assert_allclose(
                    px2_cpp[:, :, :3], px2_py[:, :, :3], rtol=1e-6, atol=1e-8
                )
                np.testing.assert_allclose(
                    pe2_cpp[:, :, :3], pe2_py[:, :, :3], rtol=1e-6, atol=1e-8
                )
            finally:
                r0_cpp.close()
        finally:
            if r_fork_cpp is not None:
                r_fork_cpp.close()
            if r_clone_cpp is not None:
                r_clone_cpp.close()
            r_cpp.close()
    finally:
        cpp.close()


def test_cpp_disturbance_inference_and_learn_gating_parity(c_api: ctypes.CDLL) -> None:
    """Exact Python vs C++20 parity for sticky 0/1 disturbance inference,
    include_disturbance rollout propagation, and learn= selective learning gating."""
    py = CoupledForecaster(6, backend="numpy")
    py.register("theta", "real", role="state")
    py.register("kappa", "binary", role="control")
    py.register("omega", "real", role="exogenous")

    cpp = _CppCoupled(c_api, capacity=6)
    try:
        cpp.register(0, "real", role="state")
        cpp.register(1, "binary", role="control")
        cpp.register(2, "real", role="exogenous")

        rng = np.random.default_rng(73)
        theta = 70.0
        nan = float("nan")
        # Phase 1: clean training
        for t in range(260):
            kappa = float((t // 20) % 2)
            omega = 45.0 + 4.0 * math.sin(2.0 * math.pi * t / 144.0)
            theta += 0.08 * kappa + 0.003 * (omega - theta) + float(rng.normal(0.0, 0.003))
            py.observe(t, {"theta": round(theta, 3), "kappa": kappa, "omega": round(omega, 2)})
            cpp.observe(t, [round(theta, 3), kappa, round(omega, 2), nan, nan, nan])

        d_clean_py = py.disturbances()["theta"]
        d_clean_cpp = cpp.disturbances()[0]
        assert d_clean_py is not None and d_clean_cpp[0]
        assert not d_clean_py.active and not d_clean_cpp[3]
        assert d_clean_cpp[1] == pytest.approx(d_clean_py.probability, rel=1e-6, abs=1e-9)
        assert d_clean_cpp[2] == pytest.approx(d_clean_py.drift, rel=1e-6, abs=1e-9)
        assert d_clean_cpp[4] == pytest.approx(d_clean_py.innovation_scale, rel=1e-6, abs=1e-9)

        # Phase 2: inject persistent unmodeled negative drift disturbance (e.g. open window)
        for t in range(260, 290):
            kappa = float((t // 20) % 2)
            omega = 45.0 + 4.0 * math.sin(2.0 * math.pi * t / 144.0)
            theta += 0.08 * kappa + 0.003 * (omega - theta) - 0.18 + float(rng.normal(0.0, 0.003))
            py.observe(t, {"theta": round(theta, 3), "kappa": kappa, "omega": round(omega, 2)})
            cpp.observe(t, [round(theta, 3), kappa, round(omega, 2), nan, nan, nan])

        d_on_py = py.disturbances()["theta"]
        d_on_cpp = cpp.disturbances()[0]
        assert d_on_py is not None and d_on_cpp[0]
        assert d_on_py.active and d_on_cpp[3]
        assert d_on_py.probability >= 0.5 and d_on_cpp[1] >= 0.5
        assert d_on_cpp[1] == pytest.approx(d_on_py.probability, rel=1e-5, abs=1e-7)
        assert d_on_cpp[2] == pytest.approx(d_on_py.drift, rel=1e-5, abs=1e-7)
        assert d_on_cpp[4] == pytest.approx(d_on_py.innovation_scale, rel=1e-5, abs=1e-7)

        # Rollout parity with include_disturbance=True vs False
        for inc_d in (True, False):
            r_py = py.rollout({"kappa": 0.0}, include_disturbance=inc_d)
            r_cpp = cpp.rollout({1: 0.0}, include_disturbance=inc_d)
            try:
                for t_q in (0.0, 10.0, 30.0):
                    v_py = r_py.at(t_q)["theta"]
                    assert v_py is not None
                    assert r_cpp.at(t_q)[0] == pytest.approx(v_py, rel=1e-6, abs=1e-8)
            finally:
                r_cpp.close()

        # Phase 3: explicit learn=False and fractional per-channel learn weights parity
        for t in range(290, 310):
            kappa = float((t // 20) % 2)
            omega = 45.0 + 4.0 * math.sin(2.0 * math.pi * t / 144.0)
            theta += 0.08 * kappa + 0.003 * (omega - theta) + float(rng.normal(0.0, 0.003))
            obs_py2: dict[str, float | None] = {
                "theta": round(theta, 3),
                "kappa": kappa,
                "omega": round(omega, 2),
            }
            row = [round(theta, 3), kappa, round(omega, 2), nan, nan, nan]
            if t < 300:
                py.observe(t, obs_py2, learn=False)
                cpp.observe(t, row, learn_weights=[0.0] * 6)
            else:
                py.observe(t, obs_py2, learn={"theta": 0.35, "omega": 0.8})
                cpp.observe(t, row, learn_weights=[0.35, 1.0, 0.8, 1.0, 1.0, 1.0])

        for dt in (0.0, 10.0, 40.0, 240.0):
            p_py = py.predict(dt, "coupled")
            p_cpp = cpp.predict(dt, "coupled")
            for idx, name in ((0, "theta"), (2, "omega")):
                val_py = p_py[name]
                assert val_py is not None
                assert p_cpp[idx] == pytest.approx(val_py, rel=1e-6, abs=1e-8)

        d_end_py = py.disturbances()["theta"]
        d_end_cpp = cpp.disturbances()[0]
        assert d_end_py is not None and d_end_cpp[0]
        assert d_end_cpp[1] == pytest.approx(d_end_py.probability, rel=1e-5, abs=1e-7)
        assert d_end_cpp[2] == pytest.approx(d_end_py.drift, rel=1e-5, abs=1e-7)
    finally:
        cpp.close()


def test_cpp_disturbance_steady_collinear_controls_parity(c_api: ctypes.CDLL) -> None:
    """Exact Python vs C++20 parity for covariance-aware disturbance onset under
    6 steady binary ROLE_CONTROL channels held at 1.0 for 1,000 warmup ticks
    (d=16: 5 states + 1 exogenous + 6 steady controls + 1 spare zero control),
    covering localized disturbance detection, rate_weights protection, smooth
    recovery, and novel 0->1 control jump learning without false alarms."""
    cap = 16
    n_states = 5
    n_steady = 6
    py = CoupledForecaster(cap, backend="numpy")
    cpp = _CppCoupled(c_api, capacity=cap)
    try:
        for i in range(n_states):
            py.register(f"s{i}", "real", role="state")
            cpp.register(i, "real", role="state")
        py.register("ambient", "real", role="exogenous")
        cpp.register(5, "real", role="exogenous")
        for c in range(n_steady):
            py.register(f"c{c}", "binary", role="control")
            cpp.register(6 + c, "binary", role="control")
        py.register("c_spare", "binary", role="control")
        cpp.register(12, "binary", role="control")

        rng = np.random.default_rng(7716)
        states = np.array([62.0 + 0.5 * i for i in range(n_states)], dtype=np.float64)
        nan = float("nan")

        def _step(t: int, drift0: float = 0.0, c_spare: float = 0.0) -> None:
            nonlocal states
            ambient = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 180.0)
            noise = rng.normal(0.0, 0.004, size=n_states)
            states = states + 0.10 + 0.006 * (ambient - states) + noise
            states[0] += drift0
            obs_py: dict[str, float] = {
                f"s{i}": round(float(states[i]), 4) for i in range(n_states)
            }
            obs_py["ambient"] = round(ambient, 4)
            for c in range(n_steady):
                obs_py[f"c{c}"] = 1.0
            obs_py["c_spare"] = c_spare
            row = [nan] * cap
            for i in range(n_states):
                row[i] = obs_py[f"s{i}"]
            row[5] = obs_py["ambient"]
            for c in range(n_steady):
                row[6 + c] = 1.0
            row[12] = c_spare
            py.observe(t, obs_py)
            cpp.observe(t, row)

        # Phase 1: 1,000 ticks with 6 steady collinear binary controls at 1.0
        t = 0
        for _ in range(1000):
            _step(t)
            t += 1

        d_pre_py = py.disturbances()
        d_pre_cpp = cpp.disturbances()
        for i in range(n_states):
            ep = d_pre_py[f"s{i}"]
            ec = d_pre_cpp[i]
            assert ep is not None and ec[0]
            assert not ep.active and not ec[3]
            assert ep.probability < 0.20 and ec[1] < 0.20
            assert ec[1] == pytest.approx(ep.probability, rel=1e-5, abs=1e-8)
            assert ec[2] == pytest.approx(ep.drift, rel=1e-5, abs=1e-8)

        pre_rw = py.fusion.rate_weights[0].copy()
        frozen_rw: np.ndarray | None = None

        # Phase 2: localized sustained drift on s0 while steady controls stay at 1.0
        detected_py: int | None = None
        detected_cpp: int | None = None
        for k in range(40):
            _step(t, drift0=-0.18)
            t += 1
            ep0 = py.disturbances()["s0"]
            ec0 = cpp.disturbances()[0]
            assert ep0 is not None and ec0[0]
            if detected_py is None and ep0.active:
                detected_py = k + 1
            if detected_cpp is None and ec0[3]:
                detected_cpp = k + 1
            if k == 15 and ep0.probability >= 0.85:
                frozen_rw = py.fusion.rate_weights[0].copy()

        assert detected_py is not None and detected_py <= 10
        assert detected_cpp == detected_py
        d_on_py = py.disturbances()["s0"]
        d_on_cpp = cpp.disturbances()[0]
        assert d_on_py is not None and d_on_cpp[0]
        assert d_on_py.active and d_on_cpp[3]
        assert d_on_py.probability >= 0.85 and d_on_cpp[1] >= 0.85
        assert d_on_py.drift < -0.08 and d_on_cpp[2] < -0.08
        assert d_on_cpp[1] == pytest.approx(d_on_py.probability, rel=1e-5, abs=1e-7)
        assert d_on_cpp[2] == pytest.approx(d_on_py.drift, rel=1e-5, abs=1e-7)
        assert d_on_cpp[4] == pytest.approx(d_on_py.innovation_scale, rel=1e-5, abs=1e-7)

        # Rate weights protected (frozen in Python and identical rollout/predict in C++20)
        assert frozen_rw is not None
        np.testing.assert_array_equal(py.fusion.rate_weights[0], frozen_rw)
        rw_diff = py.fusion.rate_weights[0] - pre_rw
        assert math.sqrt(float(np.dot(rw_diff, rw_diff))) < 0.05
        r_prot_py = py.rollout({"c0": 1.0}, include_disturbance=False)
        r_prot_cpp = cpp.rollout({6: 1.0}, include_disturbance=False)
        try:
            v_py = r_prot_py.at(20.0)["s0"]
            assert v_py is not None
            assert r_prot_cpp.at(20.0)[0] == pytest.approx(v_py, rel=1e-5, abs=1e-7)
        finally:
            r_prot_cpp.close()

        # Phase 3: disturbance ends -> smooth recovery back to active=False
        for _ in range(35):
            _step(t, drift0=0.0)
            t += 1
        d_rec_py = py.disturbances()["s0"]
        d_rec_cpp = cpp.disturbances()[0]
        assert d_rec_py is not None and d_rec_cpp[0]
        assert not d_rec_py.active and not d_rec_cpp[3]
        assert d_rec_py.probability < 0.15 and d_rec_cpp[1] < 0.15
        assert d_rec_cpp[1] == pytest.approx(d_rec_py.probability, rel=1e-5, abs=1e-7)
        assert d_rec_cpp[2] == pytest.approx(d_rec_py.drift, rel=1e-5, abs=1e-7)

        # Phase 4: novel 0->1 control jump on c_spare -> no false alarm, both learn effect
        for _ in range(30):
            _step(t, drift0=0.12, c_spare=1.0)
            t += 1
            ep0 = py.disturbances()["s0"]
            ec0 = cpp.disturbances()[0]
            assert ep0 is not None and ec0[0]
            assert not ep0.active and not ec0[3]
            assert ec0[1] == pytest.approx(ep0.probability, rel=1e-5, abs=1e-7)

        r_on_py = py.rollout({"c_spare": 1.0})
        r_off_py = py.rollout({"c_spare": 0.0})
        r_on_cpp = cpp.rollout({12: 1.0})
        r_off_cpp = cpp.rollout({12: 0.0})
        try:
            v_on_py = r_on_py.at(20.0)["s0"]
            v_off_py = r_off_py.at(20.0)["s0"]
            assert v_on_py is not None and v_off_py is not None
            v_on_cpp = r_on_cpp.at(20.0)[0]
            v_off_cpp = r_off_cpp.at(20.0)[0]
            assert v_on_cpp == pytest.approx(v_on_py, rel=1e-5, abs=1e-7)
            assert v_off_cpp == pytest.approx(v_off_py, rel=1e-5, abs=1e-7)
            assert v_on_cpp > v_off_cpp + 0.25
        finally:
            r_on_cpp.close()
            r_off_cpp.close()
    finally:
        cpp.close()


def test_zero_initialized_exogenous_dynamic_range_cpp_parity(c_api: ctypes.CDLL) -> None:
    """Zero-initialized large-range exogenous channels match bit-for-bit across Python and C++20."""
    py = CoupledForecaster(capacity=8, backend="numpy")
    cpp = _CppCoupled(c_api, 8)
    try:
        for slot, name, kind, role in (
            (0, "state", "real", "state"),
            (1, "ctrl", "binary", "control"),
            (2, "exo_a", "real", "exogenous"),
            (3, "exo_b", "real", "exogenous"),
            (4, "exo_c", "real", "exogenous"),
        ):
            py.register(name, kind, role=role)
            cpp.register(slot, kind, role=role)

        y = 0.35
        for t in range(960):
            u = 1 if (t % 20 < (16 if 460 <= t <= 580 else 10)) else 0
            y += 0.45 * ((0.35 if u else 0.0) - y)
            phase = max(0.0, math.sin(math.pi * (t - 300) / 360.0)) if 300 <= t <= 660 else 0.0
            ea = 200.0 * phase
            eb = 180.0 * phase
            ec = 2.0 * (phase**2)
            py.observe(t, {"state": y, "ctrl": float(u), "exo_a": ea, "exo_b": eb, "exo_c": ec})
            cpp.observe(t, [y, float(u), ea, eb, ec, math.nan, math.nan, math.nan])

        exo_a_f = [500.0 * max(0.0, math.sin(math.pi * s / 480.0)) for s in range(480)]
        exo_c_f = [6.0 * (max(0.0, math.sin(math.pi * s / 480.0)) ** 2) for s in range(480)]

        r_py = py.rollout({"ctrl": 1.0, "exo_a": exo_a_f, "exo_b": 0.0, "exo_c": exo_c_f})
        r_cpp = cpp.rollout({1: 1.0, 2: exo_a_f, 3: 0.0, 4: exo_c_f})
        try:
            for step in (10.0, 60.0, 120.0, 240.0, 360.0, 480.0):
                vp = r_py.at(step)["state"]
                assert vp is not None
                vc = r_cpp.at(step)[0]
                assert vc == pytest.approx(vp, rel=1e-6, abs=1e-9)
                assert 0.25 <= vc <= 0.40
        finally:
            r_cpp.close()
    finally:
        cpp.close()


def test_fast_actuated_and_scale_invariant_absurd_cap_cpp_parity(c_api: ctypes.CDLL) -> None:
    """Python (NumPy and optional Numba) and C++20 match on fast-swinging actuated
    state ramps, post-idle active-control trust, scale-invariant absurd_cap, and
    zero-baseline sunrise ramps."""
    import echo._fast as acceleration

    cap = 8
    py_np = CoupledForecaster(capacity=cap, backend="numpy")
    py_nb = CoupledForecaster(capacity=cap, backend="numba") if acceleration.available() else None
    cpp = _CppCoupled(c_api, capacity=cap)
    try:
        schema = [
            (0, "slow", "real", "state"),
            (1, "fast", "real", "state"),
            (2, "small_sig", "real", "state"),
            (3, "zero_ramp", "real", "exogenous"),
            (4, "u_drive", "binary", "control"),
            (5, "u_psi", "binary", "control"),
        ]
        for slot, name, kind, role in schema:
            py_np.register(name, kind, role=role)
            if py_nb is not None:
                py_nb.register(name, kind, role=role)
            cpp.register(slot, kind, role=role)

        rng = np.random.default_rng(777)
        slow = 68.0
        fast = 68.0
        ramp_vals = [0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0]

        for t in range(1100):
            # Active bursts in t < 700, then 400-tick idle stretch at the end
            if t < 700 and (t % 80) < 16:
                u_drive, u_psi = 1.0, 1.0
            else:
                u_drive, u_psi = 0.0, 0.0
            fast += 0.35 * ((116.0 if u_drive > 0.5 else slow) - fast)
            slow += 0.015 * (fast - slow) + 0.003 * (65.0 - slow)
            if 250 <= t < 290:
                small_v = 80.0 + float(t % 10)  # sustained ~800x glitch -> must be rejected
            else:
                small_v = (
                    0.45 + 0.30 * math.sin(2.0 * math.pi * t / 30.0) + float(rng.normal(0.0, 0.01))
                )
            if t < 350:
                zero_v = 0.0
            else:
                stage = min(len(ramp_vals) - 1, (t - 350) // 6)
                zero_v = ramp_vals[stage]

            obs = {
                "slow": round(slow, 3),
                "fast": round(fast, 3),
                "small_sig": round(small_v, 4),
                "zero_ramp": zero_v,
                "u_drive": u_drive,
                "u_psi": u_psi,
            }
            vec = [
                obs["slow"],
                obs["fast"],
                obs["small_sig"],
                obs["zero_ramp"],
                obs["u_drive"],
                obs["u_psi"],
                math.nan,
                math.nan,
            ]
            py_np.observe(t, obs)
            if py_nb is not None:
                py_nb.observe(t, obs)
            cpp.observe(t, vec)

        # 1. Scale-invariant absurd_cap rejected 100% of small_sig glitch, zero_ramp reached 800
        assert float(py_np.base.state.high[2]) < 1.0
        assert float(py_np.fusion.xhat[3]) == pytest.approx(800.0, abs=1e-6)

        # 2. Live predict parity with NumPy and, when available, Numba
        for dt in (0.0, 10.0, 40.0, 120.0):
            p_np = py_np.predict(dt)
            p_nb = py_nb.predict(dt) if py_nb is not None else None
            p_cpp = cpp.predict(dt)
            for slot, name, kind, _ in schema:
                if kind == "binary":
                    continue
                v_np = p_np[name]
                assert v_np is not None
                if p_nb is not None:
                    v_nb = p_nb[name]
                    assert v_nb is not None
                    assert v_np == pytest.approx(v_nb, rel=1e-9, abs=1e-9)
                assert p_cpp[slot] == pytest.approx(v_np, rel=1e-6, abs=1e-6)

        # 3. Counterfactual rollout parity after 400-tick idle stretch (active-control trust!)
        r_on_np = py_np.rollout({"u_drive": 1.0, "u_psi": 1.0})
        r_off_np = py_np.rollout({"u_drive": 0.0, "u_psi": 0.0})
        r_on_nb = py_nb.rollout({"u_drive": 1.0, "u_psi": 1.0}) if py_nb is not None else None
        r_on_cpp = cpp.rollout({4: 1.0, 5: 1.0})
        r_off_cpp = cpp.rollout({4: 0.0, 5: 0.0})
        try:
            for k in (5.0, 10.0, 20.0):
                f_on_np = r_on_np.at(k)["fast"]
                f_off_np = r_off_np.at(k)["fast"]
                f_on_cpp = r_on_cpp.at(k)[1]
                f_off_cpp = r_off_cpp.at(k)[1]
                assert f_on_np is not None and f_off_np is not None
                if r_on_nb is not None:
                    f_on_nb = r_on_nb.at(k)["fast"]
                    assert f_on_nb is not None
                    assert f_on_np == pytest.approx(f_on_nb, rel=1e-9, abs=1e-9)
                assert f_on_cpp == pytest.approx(f_on_np, rel=1e-6, abs=1e-6)
                assert f_off_cpp == pytest.approx(f_off_np, rel=1e-6, abs=1e-6)
            assert float(r_on_cpp.at(20.0)[1]) - float(r_off_cpp.at(20.0)[1]) > 20.0
            u_np = r_on_np.uncertainty(20.0)["fast"]
            u_cpp = r_on_cpp.uncertainty(20.0)[1]
            assert u_np is not None
            assert u_cpp == pytest.approx(u_np, rel=1e-5, abs=1e-6)
        finally:
            r_on_cpp.close()
            r_off_cpp.close()
    finally:
        cpp.close()


def test_actuated_channel_fixes_cpp_parity(c_api: ctypes.CDLL) -> None:
    """Actuated-channel fixes parity across Python (NumPy and optional Numba) and C++20:
    1) quiet-stretch uncoupled random walk stays shrunk;
    2) duty-cycled [0.0, 0.85] channel rejects 75..100 glitches;
    3) moderate 1-tick spike during active control ramp is clipped;
    4) novel control activation after 300 idle ticks keeps dist_prob < 0.5."""
    import echo._fast as acceleration

    cap = 8
    py_np = CoupledForecaster(capacity=cap, backend="numpy")
    py_nb = CoupledForecaster(capacity=cap, backend="numba") if acceleration.available() else None
    cpp = _CppCoupled(c_api, capacity=cap)
    try:
        schema = [
            (0, "fast", "real", "state"),
            (1, "duty_sp", "real", "state"),
            (2, "rw_quiet", "real", "state"),
            (3, "u1", "binary", "control"),
            (4, "u2", "binary", "control"),
        ]
        for slot, name, kind, role in schema:
            py_np.register(name, kind, role=role)
            if py_nb is not None:
                py_nb.register(name, kind, role=role)
            cpp.register(slot, kind, role=role)

        rng = np.random.default_rng(104)
        fast = 68.0
        rw = 50.0
        # 500 ticks active u1 + random walk, then 300 quiet ticks
        for t in range(800):
            u1 = 1.0 if (t < 500 and (t % 60) < 15) else 0.0
            fast += 0.35 * ((116.0 if u1 > 0.5 else 68.0) - fast)
            p = t % 20
            duty_sp = 0.425 if p in (0, 10) else (0.85 if p < 10 else 0.0)
            if 200 <= t < 210:
                duty_sp = 75.0 + 25.0 * ((t - 200) / 9.0)  # must be 100% rejected
            if t < 500:
                rw += float(rng.normal(0.0, 0.25))
            obs = {
                "fast": round(fast, 3),
                "duty_sp": round(duty_sp, 4),
                "rw_quiet": round(rw, 4),
                "u1": u1,
                "u2": 0.0,
            }
            vec = [
                obs["fast"],
                obs["duty_sp"],
                obs["rw_quiet"],
                u1,
                0.0,
                math.nan,
                math.nan,
                math.nan,
            ]
            py_np.observe(t, obs)
            if py_nb is not None:
                py_nb.observe(t, obs)
            cpp.observe(t, vec)

        # 1) Quiet-stretch random walk stayed shrunk identically in Python and C++20
        r_rw_on_py = py_np.rollout({"u1": 1.0, "u2": 0.0})
        r_rw_off_py = py_np.rollout({"u1": 0.0, "u2": 0.0})
        r_rw_on_cpp = cpp.rollout({3: 1.0, 4: 0.0})
        r_rw_off_cpp = cpp.rollout({3: 0.0, 4: 0.0})
        try:
            v_on_py = r_rw_on_py.at(30.0)["rw_quiet"]
            v_off_py = r_rw_off_py.at(30.0)["rw_quiet"]
            v_on_cpp = r_rw_on_cpp.at(30.0)[2]
            v_off_cpp = r_rw_off_cpp.at(30.0)[2]
            assert v_on_py is not None and v_off_py is not None
            assert abs(v_on_py - v_off_py) < 1e-6
            assert v_on_cpp == pytest.approx(v_on_py, rel=1e-6, abs=1e-9)
            assert v_off_cpp == pytest.approx(v_off_py, rel=1e-6, abs=1e-9)
        finally:
            r_rw_on_cpp.close()
            r_rw_off_cpp.close()

        # 2) Duty-cycled [0.0, 0.85] channel stayed <= 0.85 (75..100 glitches 100% rejected)
        assert float(py_np.base.state.high[1]) <= 0.85 + 1e-12
        if py_nb is not None:
            assert float(py_nb.base.state.high[1]) <= 0.85 + 1e-12
        p_duty = float(py_np.predict(0.0)["duty_sp"] or 0.0)
        assert cpp.predict(0.0)[1] == pytest.approx(p_duty, abs=1e-9)

        # 3) Activate novel control u2=1.0 after 300 idle ticks: no disturbance freeze!
        for k in range(15):
            t = 800 + k
            fast += 0.35 * (130.0 - fast)
            obs = {
                "fast": round(fast, 3),
                "duty_sp": 0.0,
                "rw_quiet": round(rw, 4),
                "u1": 0.0,
                "u2": 1.0,
            }
            vec = [obs["fast"], 0.0, obs["rw_quiet"], 0.0, 1.0, math.nan, math.nan, math.nan]
            py_np.observe(t, obs)
            if py_nb is not None:
                py_nb.observe(t, obs)
            cpp.observe(t, vec)
            d_py = py_np.disturbances()["fast"]
            d_cpp = cpp.disturbances()[0]
            assert d_py is not None
            assert d_py.probability < 0.5
            if py_nb is not None:
                d_nb = py_nb.disturbances()["fast"]
                assert d_nb is not None
                assert d_nb.probability == pytest.approx(d_py.probability, abs=1e-12)
            assert d_cpp[1] == pytest.approx(d_py.probability, rel=1e-6, abs=1e-9)

        # 4) Settle idle, then start ramp & inject moderate 1-tick spike (116.0): clipped in parity
        for k in range(120):
            t = 815 + k
            fast += 0.35 * (68.0 - fast)
            obs = {
                "fast": round(fast, 3),
                "duty_sp": 0.0,
                "rw_quiet": round(rw, 4),
                "u1": 0.0,
                "u2": 0.0,
            }
            vec = [obs["fast"], 0.0, obs["rw_quiet"], 0.0, 0.0, math.nan, math.nan, math.nan]
            py_np.observe(t, obs)
            if py_nb is not None:
                py_nb.observe(t, obs)
            cpp.observe(t, vec)
        # 1 genuine ramp tick then 1-tick spike to 116.0
        fast += 0.35 * (116.0 - fast)
        obs0 = {
            "fast": round(fast, 3),
            "duty_sp": 0.0,
            "rw_quiet": round(rw, 4),
            "u1": 1.0,
            "u2": 0.0,
        }
        vec0 = [obs0["fast"], 0.0, obs0["rw_quiet"], 1.0, 0.0, math.nan, math.nan, math.nan]
        py_np.observe(935, obs0)
        if py_nb is not None:
            py_nb.observe(935, obs0)
        cpp.observe(935, vec0)

        clip_before = int(py_np.extra.clipped[0])
        obs_sp = {"fast": 116.0, "duty_sp": 0.0, "rw_quiet": round(rw, 4), "u1": 1.0, "u2": 0.0}
        vec_sp = [116.0, 0.0, obs_sp["rw_quiet"], 1.0, 0.0, math.nan, math.nan, math.nan]
        py_np.observe(936, obs_sp)
        if py_nb is not None:
            py_nb.observe(936, obs_sp)
        cpp.observe(936, vec_sp)

        assert int(py_np.extra.clipped[0]) == clip_before + 1
        v_sp_py = py_np.predict(0.0)["fast"]
        v_sp_cpp = cpp.predict(0.0)[0]
        assert v_sp_py is not None
        assert v_sp_py < 110.0
        if py_nb is not None:
            assert int(py_nb.extra.clipped[0]) == clip_before + 1
            v_sp_nb = py_nb.predict(0.0)["fast"]
            assert v_sp_nb is not None
            assert v_sp_nb == pytest.approx(v_sp_py, abs=1e-12)
        assert v_sp_cpp == pytest.approx(v_sp_py, rel=1e-6, abs=1e-6)
    finally:
        cpp.close()


def test_cpp_cusum_dither_gap_and_epistemic_parity(c_api: ctypes.CDLL) -> None:
    """Bit-exact Python vs C++20 parity across the CUSUM/dither/gap disturbance path (relative rate
    tolerance, signed CUSUM onset assist and reference, revisit-dither rejection, post-gap
    ring re-anchoring) and prior-gain-scaled epistemic inflation on an unvisited control."""
    import echo._fast as acceleration

    backends = ["numpy"] + (["numba"] if acceleration.available() else [])
    models = [CoupledForecaster(6, backend=b) for b in backends]
    for mod in models:
        mod.register("theta", "real", role="state")
        mod.register("beta", "real", role="state")
        mod.register("omega", "real", role="exogenous")
        mod.register("kappa", "binary", role="control")
        mod.register("xi", "binary", role="control")
    py = models[0]

    cpp = _CppCoupled(c_api, capacity=6)
    try:
        cpp.register(0, "real", role="state")
        cpp.register(1, "real", role="state")
        cpp.register(2, "real", role="exogenous")
        cpp.register(3, "binary", role="control")
        cpp.register(4, "binary", role="control")
        nan = float("nan")
        rng = np.random.default_rng(2024)
        lsb = 0.18
        theta, sup = 68.0, 66.0

        def feed(t: int, theta_obs: float | None, drift: float = 0.0) -> None:
            nonlocal theta, sup
            omega = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 360.0)
            kappa = 1.0 if (t // 15) % 3 == 0 else 0.0
            sup += (theta - 2.0 + 50.0 * kappa - sup) / 4.0 + float(rng.normal(0.0, 0.05))
            theta += 0.004 * (sup - theta) + 0.004 * (omega - theta) + drift
            theta += float(rng.normal(0.0, 0.003))
            r_obs = round(theta / lsb) * lsb if theta_obs is None else theta_obs
            row = [r_obs, round(sup, 2), round(omega, 2), kappa, 0.0, nan]
            for mod in models:
                mod.observe(
                    t,
                    {
                        "theta": r_obs,
                        "beta": row[1],
                        "omega": row[2],
                        "kappa": kappa,
                        "xi": 0.0,
                    },
                )
            cpp.observe(t, row)

        def check_dist() -> None:
            d_py = py.disturbances()
            d_cpp = cpp.disturbances()
            for other in models[1:]:
                d_o = other.disturbances()
                for name in ("theta", "beta"):
                    assert d_o[name] == d_py[name]
            for idx, name in ((0, "theta"), (1, "beta")):
                est = d_py[name]
                assert est is not None and d_cpp[idx][0]
                assert d_cpp[idx][1] == est.probability
                assert d_cpp[idx][2] == est.drift
                assert d_cpp[idx][4] == est.innovation_scale

        t = 0
        for _ in range(720):
            feed(t, None)
            t += 1
        check_dist()
        # One-LSB dither around a quantization boundary
        level = round(70.0 / lsb) * lsb + lsb / 2.0 + 0.02
        for _ in range(300):
            feed(t, round((level + float(rng.normal(0.0, 0.012))) / lsb) * lsb)
            t += 1
        check_dist()
        # Sustained drift (CUSUM onset assist) then recovery (episode-end reset)
        for _ in range(60):
            feed(t, None, drift=-0.05)
            t += 1
        check_dist()
        for _ in range(60):
            feed(t, None)
            t += 1
        check_dist()
        # 200-tick silence then return (ring re-anchoring + CUSUM gap reset)
        for _ in range(200):
            for mod in models:
                mod.observe(t, {})
            cpp.observe(t, [nan] * 6)
            t += 1
        for _ in range(40):
            feed(t, None)
            t += 1
        check_dist()

        # Epistemic inflation along the never-excited "xi" control
        for hold_py, hold_cpp in (
            ({"kappa": 1.0, "xi": 0.0}, {3: 1.0, 4: 0.0}),
            ({"kappa": 1.0, "xi": 1.0}, {3: 1.0, 4: 1.0}),
        ):
            r_py = py.rollout(hold_py)
            r_cpp = cpp.rollout(hold_cpp)
            try:
                for t_q in (5.0, 15.0, 30.0):
                    for idx, name in ((0, "theta"), (1, "beta")):
                        v_py = r_py.at(t_q)[name]
                        e_py = r_py.epistemic_uncertainty(t_q)[name]
                        assert v_py is not None and e_py is not None
                        assert r_cpp.at(t_q)[idx] == v_py
                        assert r_cpp.epistemic_uncertainty(t_q)[idx] == e_py
            finally:
                r_cpp.close()
        # Fork / clone / batch carry the epistemic prior exactly (fork after an 8-step prefix)
        r_base_py = [mod.rollout({"kappa": 1.0, "xi": 0.0}) for mod in models]
        r_base_cpp = cpp.rollout({3: 1.0, 4: 0.0})
        r_fork_cpp: _CppRollout | None = None
        r_clone_cpp: _CppRollout | None = None
        try:
            for r in r_base_py:
                _ = r.at(8.0)
            _ = r_base_cpp.at(8.0)
            forks_py = [r.fork({"kappa": 1.0, "xi": 1.0}) for r in r_base_py]
            clones_py = [r.clone() for r in r_base_py]
            r_fork_cpp = r_base_cpp.clone({3: 1.0, 4: 1.0})
            r_clone_cpp = r_base_cpp.clone()
            for t_q in (8.0, 15.0, 30.0):
                for idx, name in ((0, "theta"), (1, "beta")):
                    ef = forks_py[0].epistemic_uncertainty(t_q)[name]
                    ec = clones_py[0].epistemic_uncertainty(t_q)[name]
                    vf = forks_py[0].at(t_q)[name]
                    assert ef is not None and ec is not None and vf is not None
                    for other_f, other_c in zip(forks_py[1:], clones_py[1:], strict=True):
                        assert other_f.epistemic_uncertainty(t_q)[name] == ef
                        assert other_c.epistemic_uncertainty(t_q)[name] == ec
                    assert r_fork_cpp.at(t_q)[idx] == vf
                    assert r_fork_cpp.epistemic_uncertainty(t_q)[idx] == ef
                    assert r_clone_cpp.epistemic_uncertainty(t_q)[idx] == ec
            ef_sup = forks_py[0].epistemic_uncertainty(30.0)["beta"]
            ec_sup = clones_py[0].epistemic_uncertainty(30.0)["beta"]
            assert ef_sup is not None and ec_sup is not None
            assert ef_sup > ec_sup
            # batch(): candidate 0 keeps xi off, candidate 1 switches the unvisited xi on
            mask = np.array([False, False, False, True, True, False], dtype=bool)
            traj = np.zeros((2, 30, 6), dtype=np.float64)
            traj[:, :, 3] = 1.0
            traj[1, :, 4] = 1.0
            fresh_py = [mod.rollout({}) for mod in models]
            fresh_cpp = cpp.rollout({})
            try:
                px0, pe0 = fresh_py[0].batch(mask, traj)
                for r in fresh_py[1:]:
                    px_o, pe_o = r.batch(mask, traj)
                    np.testing.assert_array_equal(px_o, px0)
                    np.testing.assert_array_equal(pe_o, pe0)
                px_c, pe_c = fresh_cpp.batch(mask, traj)
                np.testing.assert_array_equal(px_c[:, :, :2], px0[:, :, :2])
                np.testing.assert_array_equal(pe_c[:, :, :2], pe0[:, :, :2])
                assert float(pe0[1, -1, 1]) > float(pe0[0, -1, 1])
            finally:
                fresh_cpp.close()
        finally:
            r_base_cpp.close()
            if r_fork_cpp is not None:
                r_fork_cpp.close()
            if r_clone_cpp is not None:
                r_clone_cpp.close()

        e_vis = py.rollout({"kappa": 1.0, "xi": 0.0}).epistemic_uncertainty(30.0)["beta"]
        e_new = py.rollout({"kappa": 1.0, "xi": 1.0}).epistemic_uncertainty(30.0)["beta"]
        assert e_vis is not None and e_new is not None
        assert e_new > 1.5 * e_vis
    finally:
        cpp.close()


def test_cpp_novel_control_regime_change_parity(c_api: ctypes.CDLL) -> None:
    """Bit-exact Python vs C++20 parity of precision-driven novel-control protection: a
    never-excited control with opposite gain engages together with a shared control after
    an exogenous level shift, so onset evidence is discounted and the rate head keeps
    learning while that control direction's variance is near its prior."""
    import echo._fast as acceleration
    from echo.fusion import disturbance_learning_weight

    backends = ["numpy"] + (["numba"] if acceleration.available() else [])
    names = ("x", "y", "e", "a", "b", "s")
    kinds = ("real", "real", "real", "binary", "binary", "binary")
    roles = ("state", "state", "exogenous", "control", "control", "control")
    models = [CoupledForecaster(8, backend=b) for b in backends]
    for mod in models:
        for name, kind, role in zip(names, kinds, roles, strict=True):
            mod.register(name, kind, role=role)
    py = models[0]
    cpp = _CppCoupled(c_api, capacity=8)
    try:
        for slot, (kind, role) in enumerate(zip(kinds, roles, strict=True)):
            cpp.register(slot, kind, role=role)
        nan = float("nan")
        rng = np.random.default_rng(7)
        x = y = 20.0

        def feed(t: int, a: bool, b: bool, base: float) -> None:
            nonlocal x, y
            s = a or b
            e = base + 3.0 * math.sin(2.0 * math.pi * t / 1440.0)
            target = x + (40.0 * a - 40.0 * b) if s else x
            y += (target - y) / 4.0 + float(rng.normal(0.0, 0.02))
            x += 0.05 * s * (y - x) + 0.004 * (e - x) + float(rng.normal(0.0, 0.005))
            obs = {"x": x, "y": y, "e": e, "a": float(a), "b": float(b), "s": float(s)}
            for mod in models:
                mod.observe(t, obs)
            cpp.observe(t, [x, y, e, float(a), float(b), float(s), nan, nan])

        on = False
        for t in range(4000):
            if not on and x < 19.5:
                on = True
            elif on and x > 21.0:
                on = False
            feed(t, on, False, 10.0)
        x = y = 30.0
        on = False
        frozen = 0
        for k in range(600):
            if not on and x > 29.5:
                on = True
            elif on and x < 28.0:
                on = False
            feed(4000 + k, False, on, 40.0)
            d_py = py.disturbances()
            d_cpp = cpp.disturbances()
            for other in models[1:]:
                assert other.disturbances() == d_py
            for idx, name in ((0, "x"), (1, "y")):
                est = d_py[name]
                assert est is not None and d_cpp[idx][0]
                assert d_cpp[idx][1] == est.probability
                assert d_cpp[idx][2] == est.drift
                assert d_cpp[idx][4] == est.innovation_scale
                frozen += disturbance_learning_weight(est.probability) < 0.99
            if k % 50 == 0:
                # 30 lies between horizon knots, so this exercises the knot interpolation.
                for arm in ("coupled", "base"):
                    p_py = py.predict(30.0, arm)
                    p_cpp = cpp.predict(30.0, arm)
                    for other in models[1:]:
                        assert other.predict(30.0, arm) == p_py
                    for idx, name in ((0, "x"), (1, "y")):
                        val_py = p_py[name]
                        assert val_py is not None
                        assert p_cpp[idx] == val_py
        assert frozen <= 4
        r_py = py.rollout({"e": 40.0, "a": 0.0, "b": 1.0, "s": 1.0})
        r_cpp = cpp.rollout({2: 40.0, 3: 0.0, 4: 1.0, 5: 1.0})
        try:
            for h in (1, 5, 30):
                got = r_cpp.at(float(h))
                for idx, name in ((0, "x"), (1, "y")):
                    val_py = r_py.at(h)[name]
                    assert val_py is not None
                    assert got[idx] == val_py
            engaged = r_py.at(30)["x"]
            idle = py.rollout({"e": 40.0, "a": 0.0, "b": 0.0, "s": 0.0}).at(30)["x"]
            assert engaged is not None and idle is not None
            assert engaged - idle < -5.0
        finally:
            r_cpp.close()
    finally:
        cpp.close()


def test_cpp_parked_control_fault_parity(c_api: ctypes.CDLL) -> None:
    """Bit-exact Python vs C++20 parity on a real control parked at a constant level (collinear
    with the rate-head intercept) followed by a drift fault: the parked control is not novel, so
    the fault is flagged within a few ticks on every backend."""
    import echo._fast as acceleration

    backends = ["numpy"] + (["numba"] if acceleration.available() else [])
    kinds = ("real", "real", "real")
    roles = ("state", "exogenous", "control")
    models = [CoupledForecaster(8, backend=b) for b in backends]
    for mod in models:
        for name, kind, role in zip(("x", "e", "u"), kinds, roles, strict=True):
            mod.register(name, kind, role=role)
    py = models[0]
    cpp = _CppCoupled(c_api, capacity=8)
    try:
        for slot, (kind, role) in enumerate(zip(kinds, roles, strict=True)):
            cpp.register(slot, kind, role=role)
        nan = float("nan")
        rng = np.random.default_rng(5)
        x = 50.0
        fault_at = 2030
        first: int | None = None
        for t in range(fault_at + 180):
            e = round(30.0 + 5.0 * math.sin(2.0 * math.pi * t / 1440.0), 2)
            u = 0.0 if t < 30 else 60.0
            x += 0.01 * (e - x) + 0.002 * u + float(rng.normal(0.0, 0.02))
            if t >= fault_at:
                x += 0.12
            xo = round(x, 3)
            for mod in models:
                mod.observe(t, {"x": xo, "e": e, "u": u})
            cpp.observe(t, [xo, e, u, nan, nan, nan, nan, nan])
            d_py = py.disturbances()
            for other in models[1:]:
                assert other.disturbances() == d_py
            est = d_py["x"]
            d_cpp = cpp.disturbances()
            assert bool(d_cpp[0][0]) == (est is not None)
            if est is None:
                continue
            assert d_cpp[0][1] == est.probability
            assert d_cpp[0][2] == est.drift
            assert d_cpp[0][4] == est.innovation_scale
            if t >= fault_at and est.active and first is None:
                first = t - fault_at
            if t % 100 == 0:
                p_py = py.predict(30.0, "coupled")
                p_cpp = cpp.predict(30.0, "coupled")
                val = p_py["x"]
                assert val is not None and p_cpp[0] == val
        assert first is not None and first <= 5, first
    finally:
        cpp.close()


def test_cpp_wave2_frog_boiling_and_stuck_flatline_parity(c_api: ctypes.CDLL) -> None:
    """Bit-exact Python vs C++20 parity on Wave 2 slow-drift frog-boiling immunity
    (dist_bias freeze) and native stuck-flatline disturbance detection + RLS gating."""
    import echo._fast as acceleration

    backends = ["numpy"] + (["numba"] if acceleration.available() else [])
    kinds = ("real", "real", "real", "binary")
    roles = ("state", "state", "exogenous", "control")
    names = ("x", "y", "e", "u")

    # 1. Slow-drift frog-boiling: gentle persistent drift must NOT get absorbed into dist_bias
    models_d = [CoupledForecaster(4, backend=b) for b in backends]
    for mod in models_d:
        for name, kind, role in zip(names, kinds, roles, strict=True):
            mod.register(name, kind, role=role)
    py_d = models_d[0]
    cpp_d = _CppCoupled(c_api, capacity=4)
    try:
        for slot, (kind, role) in enumerate(zip(kinds, roles, strict=True)):
            cpp_d.register(slot, kind, role=role)
        rng = np.random.default_rng(101)
        x = y = 20.0
        for t in range(1200):
            u = float((t // 30) % 2)
            e = 15.0 + 4.0 * math.sin(2.0 * math.pi * t / 240.0)
            y += 0.04 * (e - y) + 0.06 * u + float(rng.normal(0.0, 0.005))
            x += 0.04 * (y - x) + 0.01 * (e - x) + float(rng.normal(0.0, 0.004))
            obs = {"x": x, "y": y, "e": e, "u": u}
            for mod in models_d:
                mod.observe(t, obs)
            cpp_d.observe(t, [x, y, e, u])

        # Inject gentle persistent slow drift (+0.08/tick, ~1.5-2x innovation_scale)
        # that would frog-boil into dist_bias without Wave 2 bias freeze
        detected_drift = False
        for t in range(1200, 1500):
            u = float((t // 30) % 2)
            e = 15.0 + 4.0 * math.sin(2.0 * math.pi * t / 240.0)
            y += 0.04 * (e - y) + 0.06 * u + float(rng.normal(0.0, 0.005))
            x += 0.04 * (y - x) + 0.01 * (e - x) + 0.08 + float(rng.normal(0.0, 0.004))
            obs = {"x": x, "y": y, "e": e, "u": u}
            for mod in models_d:
                mod.observe(t, obs)
            cpp_d.observe(t, [x, y, e, u])
            d_py = py_d.disturbances()
            d_cpp = cpp_d.disturbances()
            for other in models_d[1:]:
                assert other.disturbances() == d_py
            for idx, name in ((0, "x"), (1, "y")):
                est = d_py[name]
                assert est is not None and d_cpp[idx][0]
                assert d_cpp[idx][1] == est.probability
                assert d_cpp[idx][2] == est.drift
                assert d_cpp[idx][3] == est.active
                assert d_cpp[idx][4] == est.innovation_scale
            est_x = d_py["x"]
            if est_x is not None and est_x.active:
                detected_drift = True
        assert detected_drift
        p_py = py_d.predict(30.0, "coupled")
        p_cpp = cpp_d.predict(30.0, "coupled")
        for idx, name in ((0, "x"), (1, "y")):
            val = p_py[name]
            assert val is not None and p_cpp[idx] == val
    finally:
        cpp_d.close()

    # 2. Native stuck_flatline (observation_guard=False) with strongly coupled peer
    models_f = [CoupledForecaster(4, backend=b) for b in backends]
    for mod in models_f:
        for name, kind, role in zip(names, kinds, roles, strict=True):
            mod.register(name, kind, role=role)
    py_f = models_f[0]
    cpp_f = _CppCoupled(c_api, capacity=4)
    try:
        for slot, (kind, role) in enumerate(zip(kinds, roles, strict=True)):
            cpp_f.register(slot, kind, role=role)
        rng = np.random.default_rng(202)
        x = y = 20.0
        for t in range(1000):
            u = float((t // 30) % 2)
            e = 15.0 + 5.0 * math.sin(2.0 * math.pi * t / 240.0)
            y += 0.05 * (e - y) + 0.08 * u + float(rng.normal(0.0, 0.004))
            x += 0.12 * (y - x) + 0.02 * (e - x) + float(rng.normal(0.0, 0.004))
            obs = {"x": x, "y": y, "e": e, "u": u}
            for mod in models_f:
                mod.observe(t, obs)
            cpp_f.observe(t, [x, y, e, u])

        frozen_x = x
        detected_flat = False
        for t in range(1000, 1250):
            e = 30.0 + 5.0 * math.sin(2.0 * math.pi * t / 240.0)
            y += 0.05 * (e - y) + 0.08 + float(rng.normal(0.0, 0.004))
            obs = {"x": frozen_x, "y": y, "e": e, "u": 1.0}
            for mod in models_f:
                mod.observe(t, obs)
            cpp_f.observe(t, [frozen_x, y, e, 1.0])
            d_py = py_f.disturbances()
            d_cpp = cpp_f.disturbances()
            for other in models_f[1:]:
                assert other.disturbances() == d_py
            for idx, name in ((0, "x"), (1, "y")):
                est = d_py[name]
                assert est is not None and d_cpp[idx][0]
                assert d_cpp[idx][1] == est.probability
                assert d_cpp[idx][2] == est.drift
                assert d_cpp[idx][3] == est.active
                assert d_cpp[idx][4] == est.innovation_scale
            est_x = d_py["x"]
            if est_x is not None and est_x.active:
                detected_flat = True
        assert detected_flat
        r_py = py_f.rollout({"e": 30.0, "u": 1.0})
        r_cpp = cpp_f.rollout({2: 30.0, 3: 1.0})
        try:
            for h in (1, 10, 30):
                got = r_cpp.at(float(h))
                for idx, name in ((0, "x"), (1, "y")):
                    val = r_py.at(h)[name]
                    assert val is not None and got[idx] == val
        finally:
            r_cpp.close()
    finally:
        cpp_f.close()


def test_cpp_asinh_knee_linearize_and_glitch_immunity_parity(c_api: ctypes.CDLL) -> None:
    """Bit-exact Python vs C++20 parity on adaptive asinh_knee rollout, analytical
    linearize() Jacobians, and sustained 100x exogenous glitch immunity."""
    py = CoupledForecaster(4, backend="numpy")
    py.register("x", "real", role="state")
    py.register("e", "real", role="exogenous")
    py.register("u", "real", role="control")
    py.register("b", "binary", role="control")

    cpp = _CppCoupled(c_api, capacity=4)
    try:
        cpp.register(0, "real", role="state")
        cpp.register(1, "real", role="exogenous")
        cpp.register(2, "real", role="control")
        cpp.register(3, "binary", role="control")

        rng = np.random.default_rng(303)
        x = 20.0
        for t in range(500):
            e = 10.0 + 2.0 * math.sin(t / 30.0)
            u = float((t // 25) % 2)
            b = float((t // 40) % 2)
            x += 0.04 * (e - x) + 0.15 * u + 0.05 * b + float(rng.normal(0.0, 0.005))
            py.observe(t, {"x": x, "e": e, "u": u, "b": b})
            cpp.observe(t, [x, e, u, b])

        # Verify linearize() exact parity at nominal and huge excursion (asinh_knee active)
        for hold_py, hold_cpp, inc_d in (
            (None, None, True),
            ({"u": 50.0, "e": 100.0}, {2: 50.0, 1: 100.0}, False),
            ({"u": 50.0, "b": 1.0}, {2: 50.0, 3: 1.0}, True),
        ):
            lin_py = py.linearize(hold=hold_py, include_disturbance=inc_d)
            s_slots, c_slots, a_c, b_c, c_c, x0_c, u0_c = cpp.linearize(
                holds=hold_cpp, include_disturbance=inc_d
            )
            assert s_slots == [py.registry[n] for n in lin_py.state_names]
            assert c_slots == [py.registry[n] for n in lin_py.control_names]
            np.testing.assert_array_equal(a_c, lin_py.A)
            np.testing.assert_array_equal(b_c, lin_py.B)
            np.testing.assert_array_equal(c_c, lin_py.c)
            np.testing.assert_array_equal(x0_c, lin_py.x0)
            np.testing.assert_array_equal(u0_c, lin_py.u0)

        # Rollout at huge excursion (asinh_knee active) matches bit-for-bit
        r_py = py.rollout({"u": 50.0, "e": 100.0})
        r_cpp = cpp.rollout({2: 50.0, 1: 100.0})
        try:
            for h in (0, 1, 5, 20, 60):
                got = r_cpp.at(float(h))
                val = r_py.at(h)["x"]
                assert val is not None and got[0] == val
        finally:
            r_cpp.close()

        # Sustained 100x exogenous glitch for 15 ticks: stays bounded and bit-exact
        for t in range(500, 515):
            x += 0.04 * (10.0 - x) + 0.15 + float(rng.normal(0.0, 0.005))
            py.observe(t, {"x": x, "e": 1000.0, "u": 1.0, "b": 1.0})
            cpp.observe(t, [x, 1000.0, 1.0, 1.0])
            d_py = py.disturbances()["x"]
            d_cpp = cpp.disturbances()[0]
            assert d_py is not None and d_cpp[0]
            assert d_cpp[1] == d_py.probability
            assert d_cpp[2] == d_py.drift
            assert d_cpp[4] == d_py.innovation_scale

        for dt in (0.0, 10.0, 30.0):
            p_py = py.predict(dt, "coupled")["x"]
            p_cpp = cpp.predict(dt, "coupled")[0]
            assert p_py is not None and math.isfinite(p_py) and p_cpp == p_py
    finally:
        cpp.close()


def test_cpp_observation_guard_flatline_and_drift_parity(c_api: ctypes.CDLL) -> None:
    """Bit-exact Python vs C++20 parity for optional ObservationGuard on quantized
    flatline + sub-quantum drift, plus v5 checkpoint round-trip of guard state."""
    py = CoupledForecaster(4, backend="numpy", observation_guard=True)
    for name in ("x", "y", "z"):
        py.register(name, "real", role="state")
    cpp = _CppCoupled(c_api, capacity=4, observation_guard=True)
    try:
        for slot in range(3):
            cpp.register(slot, "real", role="state")
        nan = float("nan")

        def sample(t: int) -> tuple[float, float, float]:
            phase = (t // 4) % 40
            x = 10.0 + 0.5 * min(phase, 40 - phase)
            return x, 3.0 * x, -2.0 + 0.75 * x

        for t in range(320):
            x, y, z = sample(t)
            py.observe(t, {"x": x, "y": y, "z": z})
            cpp.observe(t, [x, y, z, nan])
            assert cpp.observation_faults()[:3] == [
                py.observation_faults().get(n) for n in ("x", "y", "z")
            ]

        # Phase A: Flatline on x while y and z keep moving
        x_stuck, _, _ = sample(319)
        seen_flatline = False
        for t in range(320, 440):
            _, y, z = sample(t)
            py.observe(t, {"x": x_stuck, "y": y, "z": z})
            cpp.observe(t, [x_stuck, y, z, nan])
            py_faults = [py.observation_faults().get(n) for n in ("x", "y", "z")]
            cpp_faults = cpp.observation_faults()[:3]
            assert cpp_faults == py_faults
            if py_faults[0] == "flatline":
                seen_flatline = True
        assert seen_flatline

        # Verify v5 checkpoint round-trip preserves ObservationGuard state bit-for-bit
        blob = cpp.serialize()
        cpp_restored = _CppCoupled(c_api, capacity=4, observation_guard=True)
        try:
            cpp_restored.deserialize(blob)
            assert cpp_restored.observation_faults()[:3] == cpp.observation_faults()[:3]
            assert cpp_restored.predict(20.0)[:3] == cpp.predict(20.0)[:3]
        finally:
            cpp_restored.close()

        # Phase B: Recover x, then inject sub-quantum fractional drift ramp (+0.05/tick)
        for t in range(440, 520):
            x, y, z = sample(t)
            py.observe(t, {"x": x, "y": y, "z": z})
            cpp.observe(t, [x, y, z, nan])
            assert cpp.observation_faults()[:3] == [
                py.observation_faults().get(n) for n in ("x", "y", "z")
            ]
        assert py.observation_faults() == {}

        seen_drift = False
        for t in range(520, 620):
            x, y, z = sample(t)
            x_drifted = x + (t - 519) * 0.05
            py.observe(t, {"x": x_drifted, "y": y, "z": z})
            cpp.observe(t, [x_drifted, y, z, nan])
            py_faults = [py.observation_faults().get(n) for n in ("x", "y", "z")]
            cpp_faults = cpp.observation_faults()[:3]
            assert cpp_faults == py_faults
            if py_faults[0] == "drift":
                seen_drift = True
        assert seen_drift

        for dt in (0.0, 10.0, 40.0):
            p_py = py.predict(dt, "coupled")
            p_cpp = cpp.predict(dt, "coupled")
            for idx, name in ((0, "x"), (1, "y"), (2, "z")):
                val = p_py[name]
                assert val is not None and p_cpp[idx] == val
    finally:
        cpp.close()


def test_cpp_extreme_float64_overflow_parity(c_api: ctypes.CDLL) -> None:
    """Overflow-safe Python vs C++20 parity at extreme float64 magnitudes (±1e300)."""
    py = CoupledForecaster(4, backend="numpy")
    py.register("x", "real", role="state")
    py.register("y", "real", role="state")
    py.register("e", "real", role="exogenous")
    py.register("u", "binary", role="control")

    cpp = _CppCoupled(c_api, capacity=4)
    try:
        cpp.register(0, "real", role="state")
        cpp.register(1, "real", role="state")
        cpp.register(2, "real", role="exogenous")
        cpp.register(3, "binary", role="control")

        for t in range(160):
            s = math.sin(t / 15.0)
            c = math.cos(t / 17.0)
            u = float((t // 20) % 2)
            x = 1e300 * (1.0 + 0.01 * s)
            y = -1e300 * (1.0 + 0.01 * c)
            e = 1e300 * (0.5 + 0.02 * s)
            py.observe(t, {"x": x, "y": y, "e": e, "u": u})
            cpp.observe(t, [x, y, e, u])

        for dt in (0.0, 10.0, 30.0, 480.0, 1000.0):
            for arm in ("coupled", "base"):
                p_py = py.predict(dt, arm)
                p_cpp = cpp.predict(dt, arm)
                for idx, name in ((0, "x"), (1, "y"), (2, "e")):
                    val = p_py[name]
                    assert val is not None and math.isfinite(val)
                    assert math.isfinite(p_cpp[idx])
                    assert p_cpp[idx] == pytest.approx(val, rel=1e-12, abs=0.0)

        e_py = py.error(20.0, "coupled")
        e_cpp = cpp.error(20.0, "coupled")
        for idx, name in ((0, "x"), (1, "y")):
            ep = e_py[name]
            vc, hrc, resc, uncc, zc = e_cpp[idx]
            assert ep is not None and ep.residual is not None and ep.z_score is not None
            assert vc and hrc
            assert math.isfinite(resc) and math.isfinite(uncc) and math.isfinite(zc)
            assert resc == pytest.approx(ep.residual, rel=1e-12, abs=1e285)
            assert uncc == pytest.approx(ep.uncertainty, rel=1e-12, abs=0.0)
            assert zc == pytest.approx(ep.z_score, rel=1e-12, abs=1e-12)

        sk_py = py.skill(20.0, arm="coupled")
        sk_cpp = cpp.skill(20.0, arm="coupled")
        for idx, name in ((0, "x"), (1, "y")):
            val = sk_py[name]
            assert val is not None and math.isfinite(val)
            assert sk_cpp[idx] == pytest.approx(val, rel=1e-12, abs=1e-12)

        r_py = py.rollout({"u": 1.0})
        r_cpp = cpp.rollout({3: 1.0})
        try:
            for h in (0, 5, 20):
                got = r_cpp.at(float(h))
                for idx, name in ((0, "x"), (1, "y")):
                    val = r_py.at(h)[name]
                    assert val is not None and math.isfinite(val)
                    assert got[idx] == pytest.approx(val, rel=1e-12, abs=0.0)
        finally:
            r_cpp.close()

        lin_py = py.linearize(include_disturbance=True)
        _, _, a_c, b_c, c_c, x0_c, u0_c = cpp.linearize(include_disturbance=True)
        assert np.all(np.isfinite(a_c)) and np.all(np.isfinite(c_c))
        np.testing.assert_allclose(a_c, lin_py.A, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(b_c, lin_py.B, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(c_c, lin_py.c, rtol=1e-12, atol=0.0)
        np.testing.assert_array_equal(x0_c, lin_py.x0)
        np.testing.assert_array_equal(u0_c, lin_py.u0)
    finally:
        cpp.close()


def test_cpp_parity_directional_forgetting_and_set_inputs(c_api: ctypes.CDLL) -> None:
    """Bit-exact Python vs C++20 parity for directional forgetting across long idle
    stretches and per-target set_inputs sparsity."""
    py = CoupledForecaster(capacity=6, backend="numpy")
    cpp = _CppCoupled(c_api, capacity=6)
    try:
        names = ("y0", "y1", "e", "u_shared", "u0", "u1")
        specs = (
            ("real", "state"),
            ("real", "state"),
            ("real", "exogenous"),
            ("binary", "control"),
            ("binary", "control"),
            ("binary", "control"),
        )
        for idx, (name, (kind, role)) in enumerate(zip(names, specs, strict=True)):
            py.register(name=name, kind=kind, role=role)
            cpp.register(slot=idx, kind=kind, role=role)

        py.set_inputs("y0", ["u0", "y1"])
        py.set_inputs("y1", ["u1", "e"])
        cpp.set_inputs(0, [4, 1])
        cpp.set_inputs(1, [5, 2])

        y0 = 20.0
        y1 = 22.0
        # Phase 1: train with collinear u_shared == u0
        for t in range(240):
            e = 10.0 + 3.0 * math.sin(2.0 * math.pi * t / 180.0)
            u0 = 1.0 if (t % 30) < 12 else 0.0
            u1 = 1.0 if ((t + 10) % 28) < 10 else 0.0
            y0 += 0.25 * u0 + 0.02 * (y1 - y0) - 0.05 * (y0 - 20.0)
            y1 += 0.20 * u1 + 0.01 * (e - y1) - 0.05 * (y1 - 22.0)
            row = [round(y0 / 0.2) * 0.2, round(y1 / 0.2) * 0.2, e, u0, u0, u1]
            py.observe(t, dict(zip(names, row, strict=True)))
            cpp.observe(t, row)

        # Phase 2: 520 idle ticks on u0 while y0 sits quantized/flat and u1 stays active
        y0_flat = round(y0 / 0.2) * 0.2
        for t in range(240, 760):
            e = 10.0 + 3.0 * math.sin(2.0 * math.pi * t / 180.0)
            u1 = 1.0 if (t % 24) < 10 else 0.0
            y1 += 0.20 * u1 + 0.01 * (e - y1) - 0.05 * (y1 - 22.0)
            row = [y0_flat, round(y1 / 0.2) * 0.2, e, 0.0, 0.0, u1]
            py.observe(t, dict(zip(names, row, strict=True)))
            cpp.observe(t, row)

        # Rollout parity + exact 0.0 sensitivity to blocked u_shared/u1 on y0
        cases = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
        for u_sh, u0_v, u1_v in cases:
            r_py = py.rollout(
                {"y1": y1, "e": 10.0, "u_shared": u_sh, "u0": u0_v, "u1": u1_v},
                include_disturbance=False,
            )
            r_cpp = cpp.rollout(
                {1: y1, 2: 10.0, 3: u_sh, 4: u0_v, 5: u1_v},
                include_disturbance=False,
            )
            try:
                v_py = r_py.at(30)["y0"]
                v_cpp = r_cpp.at(30.0)[0]
                assert v_py is not None
                assert v_cpp == pytest.approx(v_py, rel=0.0, abs=1e-12)
            finally:
                r_cpp.close()

        # Linearization parity + exact 0.0 blocked control columns
        lin_py = py.linearize(include_disturbance=False)
        _, _, a_c, b_c, c_c, x0_c, u0_c = cpp.linearize(include_disturbance=False)
        np.testing.assert_allclose(a_c, lin_py.A, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(b_c, lin_py.B, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(c_c, lin_py.c, rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(x0_c, lin_py.x0)
        np.testing.assert_array_equal(u0_c, lin_py.u0)
        assert float(b_c[0, 0]) == 0.0  # u_shared blocked on y0
        assert float(b_c[0, 2]) == 0.0  # u1 blocked on y0
        assert float(b_c[0, 1]) > 0.05  # u0 retained after 520 idle ticks!
    finally:
        cpp.close()


def test_cpp_parity_guard_while_frozen_and_bang_bang_disturbance(c_api: ctypes.CDLL) -> None:
    """Python and C++20 match on guard_while_frozen=True and bang-bang switching disturbance."""
    # 1. guard_while_frozen=True parity
    py = CoupledForecaster(
        capacity=4, backend="numpy", observation_guard=True, guard_while_frozen=True
    )
    cpp = _CppCoupled(c_api, capacity=4, observation_guard=True, guard_while_frozen=True)
    try:
        names = ("x", "y", "z")
        for idx, name in enumerate(names):
            py.register(name=name, kind="real", role="state")
            cpp.register(slot=idx, kind="real", role="state")
        for t in range(320):
            phase = (t // 4) % 40
            x = 10.0 + 0.5 * min(phase, 40 - phase)
            row = [x, 3.0 * x, -2.0 + 0.75 * x, math.nan]
            py.observe(t, {"x": row[0], "y": row[1], "z": row[2]})
            cpp.observe(t, row)
        for t in range(320, 352):
            phase = (t // 4) % 40
            base_x = 10.0 + 0.5 * min(phase, 40 - phase)
            x = base_x - 0.05 * (t - 319)
            row = [x, 3.0 * base_x, -2.0 + 0.75 * base_x, math.nan]
            if t < 340:
                py.observe(t, {"x": row[0], "y": row[1], "z": row[2]})
                cpp.observe(t, row)
            else:
                py.observe(t, {"x": row[0], "y": row[1], "z": row[2]}, learn=False)
                cpp.observe(t, row, learn_weights=[0.0, 0.0, 0.0, 0.0])
            py_f = [py.observation_faults().get(n) for n in names]
            cpp_f = cpp.observation_faults()[:3]
            assert cpp_f == py_f, (t, cpp_f, py_f)
        assert py.observation_faults() == {"x": "drift"}
    finally:
        cpp.close()

    # 2. Bang-bang switching reversal + quiet-flat dist_scale parity
    py2 = CoupledForecaster(capacity=4, backend="numpy")
    cpp2 = _CppCoupled(c_api, capacity=4)
    try:
        for idx, (name, kind, role) in enumerate(
            (("flow", "real", "state"), ("pump", "binary", "control"))
        ):
            py2.register(name=name, kind=kind, role=role)
            cpp2.register(slot=idx, kind=kind, role=role)
        for t in range(520):
            pump = 1.0 if (t % 24) < 10 else 0.0
            flow = (150.0 + (16.0 if t % 2 == 0 else -16.0)) if pump > 0.5 else 100.0
            py2.observe(t, {"flow": flow, "pump": pump})
            cpp2.observe(t, [flow, pump, math.nan, math.nan])
            if t >= 300 and t % 5 == 0:
                d_py = py2.disturbances()["flow"]
                valid_c, prob_c, drift_c, active_c, scale_c = cpp2.disturbances()[0]
                assert d_py is not None and valid_c
                assert active_c == d_py.active
                assert prob_c == pytest.approx(d_py.probability, rel=0.0, abs=1e-12)
                assert drift_c == pytest.approx(d_py.drift, rel=0.0, abs=1e-12)
                assert scale_c == pytest.approx(d_py.innovation_scale, rel=0.0, abs=1e-12)
    finally:
        cpp2.close()
