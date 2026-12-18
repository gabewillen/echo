"""Opt-in admission checks for suspect repeated state-channel reports."""

from __future__ import annotations

import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

from echo import CoupledForecaster, _observations
from echo import _fast as acceleration
from echo.ensemble import EnsembleState

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")
_BACKENDS = ("numpy", "numba") if acceleration.available() else ("numpy",)


def _sample(t: int) -> dict[str, float]:
    """Three co-moving states with different scales and a four-tick quantization dwell."""
    phase = (t // 4) % 40
    x = 10.0 + 0.5 * min(phase, 40 - phase)
    return {"x": x, "y": 3 * x, "z": -2.0 + 0.75 * x}


def _trained(*, backend: str) -> CoupledForecaster:
    model = CoupledForecaster(capacity=3, backend=backend, observation_guard=True)
    for name in ("x", "y", "z"):
        model.register(name=name, role="state")
    for t in range(320):
        model.observe(timestamp=t, observations=_sample(t=t))
    return model


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_observation_guard_round_trip(backend: str, tmp_path: Path) -> None:
    model = CoupledForecaster(capacity=3, backend=backend, observation_guard=True)
    for name in ("x", "y", "z"):
        model.register(name=name, role="state")
    for tick in range(320):
        model.observe(timestamp=tick, observations=_sample(t=tick))
    checkpoint = tmp_path / "observation-guard.npz"
    model.save(path=checkpoint)
    restored = CoupledForecaster.load(path=checkpoint, backend=backend)
    assert restored.observation_faults() == model.observation_faults()
    assert restored.predict(delta_t=1) == model.predict(delta_t=1)
    with pytest.raises(TypeError, match="observation_guard"):
        CoupledForecaster(observation_guard=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("seed", "history", "earliest_clean_flag", "latest_freeze_flag"),
    [
        (233148, "correlated_noise", 64, None),
        (757235, "repeated_rest", None, None),
        (768540, "correlated_noise", None, None),
        (815092, "correlated_noise", None, None),
        (232992, "correlated_noise", None, None),
        (410191, "correlated_noise", 96, None),
        (459553, "correlated_noise", None, None),
        (245855, "correlated_noise", None, None),
        (457054, "correlated_noise", None, 72),
    ],
)
def test_long_peer_evidence_tracks_freeze_and_noisy_rest_tradeoff(
    seed: int, history: str, earliest_clean_flag: int | None, latest_freeze_flag: int | None
) -> None:
    """Earlier frozen-report warnings can also warn during a noisy healthy rest."""
    onset, duration = 640, 180
    ticks = np.arange(onset + duration) - onset
    rng = np.random.default_rng(seed=seed)
    quantum = float(rng.choice([0.25, 0.5, 1.0, 2.0]))
    amplitude = float(rng.uniform(8.0, 13.0))
    phase = float(rng.uniform(-0.1, 0.1))
    period = float(rng.uniform(144.0, 236.0))
    target = np.round(amplitude * np.sin(2 * math.pi * ticks / period + phase))
    if history == "repeated_rest":
        target[240:336] = target[240]
    progress = np.clip(ticks / 88.0, 0.0, 1.0)
    noise = rng.normal(size=(len(ticks), 3))
    noise_scale = float(rng.uniform(0.18, 0.90)) * amplitude
    shift = float(rng.uniform(0.50, 1.3)) * amplitude

    def first_flag(case: str) -> int | None:
        held = target.copy()
        if case != "normal":
            held[onset:] = target[onset - 1]
        peers: list[npt.NDArray[np.float64]] = []
        for channel in range(2):
            disturbance = noise[:, channel]
            if history == "correlated_noise":
                disturbance = np.convolve(disturbance, np.ones(50) / math.sqrt(50.0), mode="same")
            level = target.copy()
            if case != "normal":
                level[onset:] = target[onset - 1]
                if case == "frozen":
                    level[onset:] += progress[onset:] * shift
            peers.append(np.round(level + noise_scale * disturbance))
        reports = np.column_stack([held, *peers]) * quantum
        state = cast(
            EnsembleState,
            SimpleNamespace(
                history=reports,
                ages=np.zeros(reports.shape, dtype=np.intp),
                last_time=np.zeros(reports.shape[1], dtype=np.intp),
            ),
        )
        peer_indices: npt.NDArray[np.intp] = np.arange(reports.shape[1], dtype=np.intp)
        grid = 0.0
        for tick in range(onset, onset + duration, 8):
            if tick % 128 == 0:
                grid = _observations._resolution(  # pyright: ignore[reportPrivateUsage] - white-box observation check
                    reports[tick - 512 : tick, 0]
                )
            if (
                grid == 0
                or reports[tick, 0] != reports[tick - 64, 0]
                or reports[tick, 0] != reports[tick - 1, 0]
            ):
                continue
            state.last_time[:] = tick - 1
            if _observations._flatline(  # pyright: ignore[reportPrivateUsage] - white-box observation check
                s=state, j=0, t=tick, peers=peer_indices, value=reports[tick, 0]
            ):
                return tick - onset
        return None

    frozen_flag = first_flag("frozen")
    assert frozen_flag is not None and frozen_flag < duration
    if latest_freeze_flag is not None:
        assert frozen_flag <= latest_freeze_flag
    clean_flag = first_flag("clean_rest")
    if earliest_clean_flag is None:
        assert clean_flag is None
    else:
        assert clean_flag is None or clean_flag >= earliest_clean_flag
    assert first_flag("normal") is None


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("units", ["native", "large", "mixed", "jitter", "ulp", "lagged"])
def test_freeze_after_shared_rest_is_independent_of_units(backend: str, units: str) -> None:
    """Compare a frozen report with continuing motion and a second common rest."""
    rest_start, rest_end = 240, 440
    onset, duration = 640, 180
    scale, origin = 2.0**1000, 2.0**1017

    def report(*, t: int) -> dict[str, float]:
        sample = _sample(t=rest_start if rest_start <= t < rest_end else t)
        if units == "jitter":
            # A short excursion and isolated disagreements at both edges of a shared rest.
            if t in (rest_start, 300, rest_end - 1):
                sample["y"] += 0.5
            if 282 <= t < 286:
                sample["z"] -= 0.375
        if units == "ulp" and rest_start <= t < rest_end and t % 2:
            sample["y"] = math.nextafter(sample["y"], math.inf)
        if units == "lagged":
            # The peer changes halfway between two target updates.
            earlier = t - 2
            peer_time = rest_start if rest_start <= earlier < rest_end else earlier
            sample["y"] = _sample(t=peer_time)["y"] + 0.001 * math.sin(t)
        if units == "large":
            return {key: origin + scale * x for key, x in sample.items()}
        if units in ("mixed", "lagged"):
            sample["x"] /= scale
            sample["y"] = origin - scale * sample["y"]
        return sample

    m = CoupledForecaster(
        capacity=3, backend=backend, width=25, horizons=(1,), observation_guard=True
    )
    for name in ("x", "y", "z"):
        m.register(name=name)
    for t in range(onset):
        m.observe(timestamp=t, observations=report(t=t))
        assert not m.observation_faults()
    stuck, resting = deepcopy(m), deepcopy(m)
    last = report(t=onset - 1)
    held: list[int] = []
    for t in range(onset, onset + duration):
        sample = report(t=t)
        m.observe(timestamp=t, observations=sample)
        resting.observe(timestamp=t, observations=last)
        stuck.observe(timestamp=t, observations=sample | {"x": last["x"]})
        assert not m.observation_faults()
        assert not resting.observation_faults()
        if stuck.observation_faults():
            assert stuck.observation_faults() == {"x": "flatline"}
            held.append(t)
    # With this cadence the first 80 ticks establish enough expected changes.
    expected_delay = 80
    assert held == list(range(onset + expected_delay, onset + duration))


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("departure", [False, True])
@pytest.mark.parametrize(
    ("amplitude", "intermittent"), [(0.04, False), (0.2, False), (0.5, False), (0.2, True)]
)
def test_repeated_rests_distinguish_peer_noise_from_sustained_motion(
    backend: str, departure: bool, amplitude: float, intermittent: bool
) -> None:
    """A single sustained excursion rules out one peer despite two quiet plateaus."""
    onset, duration = 640, 100
    scale, origin = 2.0**1000, 2.0**1017
    model = CoupledForecaster(
        capacity=3, width=25, horizons=(1,), backend=backend, observation_guard=True
    )
    for name in ("x", "y", "z"):
        model.register(name=name)

    def report(*, tick: int, level: int) -> dict[str, float]:
        # The peers have opposite signs and very different measurement units.
        if intermittent:
            # Two short impulses per cycle on one peer and staggered,
            # one-sided impulses on the other.
            sign = -1.0 if (tick // 11) % 2 else 1.0
            y = level + (sign * amplitude if tick % 11 < 2 else 0.0)
            z = level + (amplitude if tick % 7 == 3 else 0.0)
        else:
            y = level + amplitude * math.sin(tick)
            z = level + amplitude * math.cos(0.17 * tick)
        if departure and 212 <= tick < 220:
            y += 1
        return {"x": level, "y": origin - scale * y, "z": z / scale}

    for tick in range(onset):
        paused = 168 <= tick < 296 or 360 <= tick < 488
        level = 0 if paused else round(14 * math.sin(2 * math.pi * (tick - onset) / 104))
        model.observe(timestamp=tick, observations=report(tick=tick, level=level))
        assert not model.observation_faults()

    resting, plateau = deepcopy(model), deepcopy(model)
    for step in range(duration):
        tick = onset + step
        row = report(tick=tick, level=round(step / 5))
        model.observe(timestamp=tick, observations=row)
        resting.observe(timestamp=tick, observations=report(tick=tick, level=0))
        plateau.observe(timestamp=tick, observations=row | {"x": 0})
        assert not model.observation_faults()
        assert not resting.observation_faults()
        if departure:
            assert not plateau.observation_faults()
    if not departure:
        assert plateau.observation_faults() == {"x": "flatline"}


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    ("noise", "departure"),
    [
        ("isolated", None),
        ("alternating", None),
        ("independent", None),
        ("intermittent", None),
        ("balanced", None),
        ("balanced", 200),
        ("balanced", 392),
        ("bursts", None),
        ("slow", None),
        ("lagged", None),
        ("edge", None),
        ("edge", 272),
        ("spike", None),
        ("lagged", 272),
        ("bursts", 200),
        ("slow", 392),
    ],
)
def test_freeze_after_noisy_shared_rest_on_a_rounded_wave(
    backend: str, noise: str, departure: int | None
) -> None:
    """An isolated excursion or recurring sub-step jitter leaves the later ramp informative."""
    onset, duration = 640, 180
    model = CoupledForecaster(capacity=3, observation_guard=True, backend=backend)
    for name in ("x", "y", "z"):
        model.register(name=name)
    rng = np.random.default_rng(seed=32814)
    jitter = rng.uniform(low=-0.5, high=0.5, size=(onset + duration, 2))

    def prior(*, tick: int) -> int:
        phase = 2 * math.pi * (tick - onset) / 164
        return 0 if 200 <= tick < 400 else round(12 * math.sin(phase))

    def report(*, tick: int, level: int) -> dict[str, float]:
        if noise == "independent":
            dy, dz = map(float, jitter[tick])
        elif noise == "alternating":
            dy = 0.375 if tick % 2 else -0.375
            dz = -dy
        elif noise == "intermittent":
            dy = 0.2 if tick % 16 == 0 else -0.2 if tick % 8 == 0 else 0.0
            dz = 0.0
        elif noise == "balanced":
            # Broad alternating pulses, with and without a complete cycle
            # inside each window. Both peers keep the same central level.
            dy = 0.75 * (-1.0) ** (tick // 4) if tick % 4 == 0 else 0.0
            dz = -1.5 * (-1.0) ** (tick // 6) if tick % 6 == 0 else 0.0
        elif noise == "bursts":
            dy = 0.2 * (-1.0) ** (tick // 24) if tick % 24 < 4 else 0.0
            dz = 0.32 * (-1.0) ** (tick // 39) if tick % 39 < 7 else 0.0
        elif noise in ("lagged", "edge", "spike"):
            earlier = tick if noise == "spike" else tick - 3
            # At this phase the seven-report burst abuts a three-report lag.
            phase = earlier - 200 if noise == "edge" else earlier
            amplitude = 0.5 if noise == "edge" else 0.2
            dy = amplitude * (-1.0) ** (phase // 39) if phase % 39 < 7 else 0.0
            if earlier < onset:
                dy += prior(tick=earlier) - level
            elif level:
                dy += round(14 * min(1.0, (earlier - onset) / 75)) - level
            if noise == "spike" and tick == 233:
                dy += 1.0  # An isolated spike just before seven jittered readings.
            dz = 0.0
        elif noise == "slow":
            dy = 0.1 * math.sin(2 * math.pi * (tick + 72) / 240)
            dz = 0.5 * math.sin(2 * math.pi * (tick + 100) / 750)
        else:
            dy, dz = float(tick == 300), -float(tick == 301)
        # A full step lasting eight reports at either edge of the rest
        # rules out this peer, even when its other readings are steady.
        if departure is not None and departure <= tick < departure + 8:
            dy -= 1.0
        return {"x": level, "y": level + dy, "z": level + dz}

    for tick in range(onset):
        x = prior(tick=tick)
        model.observe(timestamp=tick, observations=report(tick=tick, level=x))
        assert not model.observation_faults()

    frozen, resting = deepcopy(model), deepcopy(model)
    held: list[int] = []
    for step in range(duration):
        tick = onset + step
        level = round(14 * min(1.0, step / 75))
        row = report(tick=tick, level=level)
        model.observe(timestamp=tick, observations=row)
        resting.observe(timestamp=tick, observations=report(tick=tick, level=0))
        frozen.observe(timestamp=tick, observations=row | {"x": 0})
        assert not model.observation_faults()
        assert not resting.observation_faults()
        if frozen.observation_faults():
            assert frozen.observation_faults() == {"x": "flatline"}
            held.append(step)
    expected_delay = 72
    expected = list(range(expected_delay, duration)) if departure is None else []
    assert held == expected


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("signal", ["signed", "tiny", "offset"])
def test_guard_accepts_finite_grid_transitions(backend: str, signal: str) -> None:
    m = CoupledForecaster(
        capacity=3, backend=backend, width=25, horizons=(1,), observation_guard=True
    )
    names = ("x", "y", "z")
    for name in names:
        m.register(name=name)
    duration = 520
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for t in range(duration):
            if signal == "signed":
                x = sys.float_info.max if t % 4 < 2 else -sys.float_info.max
            elif signal == "tiny":
                x = (t // 4 % 5) * 1e-300 if t < 155 else 1e20
            else:
                x = 1e308 + (t // 2 % 20 if t < 200 else 19) * 1e300
            m.observe(timestamp=t, observations=dict.fromkeys(names, x))
            assert not m.observation_faults()
    assert all(v is not None and math.isfinite(v) for v in m.predict(delta_t=1).values())


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("rate", [0.0, -0.05, 0.05])
def test_fault_quarantine_matches_missing_then_recovers(backend: str, rate: float) -> None:
    m = _trained(backend=backend)
    j = m.registry["x"]
    stuck = _sample(t=319)["x"]
    reference = None
    accepted = -1
    for t in range(320, 396):
        obs = _sample(t=t)
        obs["x"] = obs["x"] + rate * (t - 319) if rate else stuck
        m.observe(timestamp=t, observations=obs)
        if reference is not None:
            del obs["x"]
            reference.observe(timestamp=t, observations=obs)
            assert m.predict(delta_t=0) == reference.predict(delta_t=0)
            np.testing.assert_array_equal(m.fusion.rate_weights, reference.fusion.rate_weights)
            np.testing.assert_array_equal(m.fusion.eq_weights, reference.fusion.eq_weights)
        if m.observation_faults():
            assert m.observation_faults() == {"x": "drift" if rate else "flatline"}
            if reference is None:
                reference = deepcopy(m)
                accepted = int(m.fusion.last_time[j])
                assert accepted == t - 1
    assert reference is not None
    assert m.fusion.last_time[j] == accepted
    m.observe(timestamp=396, observations={"x": 11.0, "y": 33.0, "z": 6.25})
    assert m.observation_faults() == {}
    assert m.fusion.last_time[j] == 396


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_quarantine_survives_checkpoint_and_growth_then_clears(
    tmp_path: Path, backend: str
) -> None:
    m = _trained(backend=backend)
    for t in range(320, 336):
        obs = _sample(t=t)
        obs["x"] += 0.05 * (t - 319)
        m.observe(timestamp=t, observations=obs)
    assert m.observation_faults() == {"x": "drift"}
    path = tmp_path / "active.npz"
    m.save(path=path)
    restored = CoupledForecaster.load(path=path, backend=backend)
    assert restored.observation_faults() == m.observation_faults()
    assert restored.state_bytes == m.state_bytes
    for model in (m, restored):
        model.register(name="u", kind="binary", role="control")
        obs = _sample(t=336)
        obs["x"] += 0.05 * 17
        model.observe(timestamp=336, observations=obs)
        assert model.observation_faults() == {"x": "drift"}
    assert restored.predict(delta_t=30) == m.predict(delta_t=30)
    m.observe(timestamp=337, observations={})
    assert m.observation_faults() == {}
    m.observe(timestamp=338, observations=_sample(t=338))
    assert m.fusion.last_time[m.registry["x"]] == 338
    restored.retire(name="x")
    assert restored.observation_faults() == {}
    restored.register(name="fresh")
    assert restored.observation_faults() == {}


def test_guard_leaves_clean_motion_and_long_plateaus_alone() -> None:
    m = _trained(backend="auto")
    for t in range(320, 640):
        # All channels rest, then a sustained real ramp starts between former quantization levels.
        x = 10.5 + 0.05 * max(0, t - 540)
        m.observe(timestamp=t, observations={"x": x, "y": 3 * x, "z": -2 + 0.75 * x})
        assert m.observation_faults() == {}
        assert m.fusion.last_time[m.registry["x"]] == t
    for t in range(640, 800):
        m.observe(timestamp=t, observations=_sample(t=t))
        assert not m.observation_faults()


def test_guard_ignores_common_motion_frozen_reports_and_nonstate_roles() -> None:
    m = _trained(backend="auto")
    for name in ("control", "exogenous", "sink"):
        m.register(name=name, role=name)
    for t in range(320, 640):
        obs = _sample(t=t)
        offset = 0.05 * max(0, t - 599)
        for name in ("control", "exogenous", "sink"):
            obs[name] = obs["x"] + offset
        for name in ("x", "y", "z"):
            obs[name] += offset
        m.observe(timestamp=t, observations=obs)
        assert not m.observation_faults()
    # Two states can respond with different gains and signs. The larger
    # response can exceed the maximum offset considered for an observation fault.
    m = _trained(backend="auto")
    for t in range(320, 356):
        obs = _sample(t=t)
        obs["x"] += 0.05 * (t - 319)
        obs["z"] -= 0.10 * (t - 319)
        m.observe(timestamp=t, observations=obs)
        assert not m.observation_faults()
    m = _trained(backend="auto")
    before = m.fusion.rate_weights[m.registry["x"]].copy()
    for t in range(320, 356):
        obs = _sample(t=t)
        obs["x"] += 0.05 * (t - 319)
        m.observe(timestamp=t, observations=obs, learn={"x": False})
        assert m.observation_faults() == {}
        assert m.fusion.last_obs[m.registry["x"]] == obs["x"]
    np.testing.assert_array_equal(m.fusion.rate_weights[m.registry["x"]], before)


@pytest.mark.integration
def test_default_and_legacy_checkpoint_preserve_unfiltered_reports(tmp_path: Path) -> None:
    m = CoupledForecaster(capacity=3)
    for name in ("x", "y", "z"):
        m.register(name=name)
    for t in range(320):
        m.observe(timestamp=t, observations=_sample(t=t))
    path = tmp_path / "legacy.npz"
    m.save(path=path)
    restored = CoupledForecaster.load(path=path)
    for t in range(320, 340):
        obs = _sample(t=t)
        obs["x"] += 0.05 * (t - 319)
        for model in (m, restored):
            model.observe(timestamp=t, observations=obs)
            assert model.observation_faults() == {}
            assert model.fusion.last_obs[model.registry["x"]] == obs["x"]


def test_sink_exogenous_and_controls_cannot_confirm_a_flatline() -> None:
    """Only one other state is present, even though several downstream series move."""
    m = CoupledForecaster(capacity=5, observation_guard=True)
    m.register(name="x")
    m.register(name="y")
    for name in ("exogenous", "control", "sink"):
        m.register(name=name, role=name)
    for t in range(396):
        obs = _sample(t=t)
        obs["sink"] = obs.pop("z")
        obs["exogenous"] = obs["x"]
        obs["control"] = obs["x"]
        if t >= 320:
            obs["x"] = _sample(t=319)["x"]
        m.observe(timestamp=t, observations=obs)
        assert not m.observation_faults()
    for t in range(396, 416):
        obs = _sample(t=t)
        obs["sink"] = obs.pop("z")
        obs["exogenous"] = obs["x"]
        obs["control"] = obs["x"]
        # One downstream channel alone develops a repeated off-grid offset.
        obs["sink"] += 0.05 * (t - 395)
        m.observe(timestamp=t, observations=obs)
        assert not m.observation_faults()


@pytest.mark.parametrize("jump", [0.0, 0.5])
def test_single_state_linear_ramp_dither_and_dropouts_are_not_faults(jump: float) -> None:
    m = _trained(backend="auto")
    for t in range(320, 400):
        # A sustained smooth ramp can start immediately after a genuine step.
        obs = _sample(t=t)
        obs["x"] = 10.5 + jump + 0.05 * (t - 319)
        m.observe(timestamp=t, observations=obs)
        assert not m.observation_faults()
    for t in range(400, 520):
        obs = _sample(t=t)
        if t % 5:
            obs["x"] = 14.5 + (0.01 if t % 2 else -0.01)
        else:
            del obs["x"]
        m.observe(timestamp=t, observations=obs)
        assert not m.observation_faults()


@pytest.mark.integration
def test_guard_checkpoint_rejects_invalid_payloads(tmp_path: Path) -> None:
    m = CoupledForecaster(capacity=2, observation_guard=True)
    path = tmp_path / "guard.npz"
    m.save(path=path)
    with np.load(file=path, allow_pickle=False) as archive:
        entries = {name: archive[name] for name in archive.files if name != "cpl_observation_guard"}
    for invalid in (
        np.zeros(shape=(1, 4)),  # wrong capacity
        np.zeros(shape=(2, 4), dtype=np.int64),
        np.array([[0.0, np.nan, 0.0], [0.0, np.nan, 0.0]]),  # missing gap column
        np.array([[-1.0, np.nan, 0.0, 0], [0.0, np.nan, 0.0, 0]]),
        np.array([[1.0, 0.0, np.nan, 0], [0.0, np.nan, 0.0, 0]]),
        np.array([[1.0, np.nan, 0.1, 0], [0.0, np.nan, 0.0, 0]]),
        np.array([[1.0, 0.0, 0.4, 0], [0.0, np.nan, 0.0, 0]]),
        np.array([[1.0, 0.0, 0.1, -1], [0.0, np.nan, 0.0, 0]]),
        np.array([[1.0, 0.0, 0.1, 0.5], [0.0, np.nan, 0.0, 0]]),
        np.array([[1.0, np.nan, 0.0, 1], [0.0, np.nan, 0.0, 0]]),
    ):
        np.savez(file=path, **entries, cpl_observation_guard=invalid)
        with pytest.raises(ValueError, match="observation guard"):
            CoupledForecaster.load(path=path)
    np.savez(file=path, **entries)
    with pytest.raises(ValueError, match="observation guard"):
        CoupledForecaster.load(path=path)


@pytest.mark.integration
def test_guard_checkpoint_requires_matching_metadata(tmp_path: Path) -> None:
    m = _trained(backend="auto")
    path = tmp_path / "enabled.npz"
    m.save(path=path)
    with np.load(file=path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    meta: dict[str, object] = json.loads(s=str(arrays.pop("metadata")))
    del meta["observation_guard"]
    for updates in ({}, {"observation_guard": False}, {"observation_guard": 1}):
        encoded = np.array(json.dumps(obj=meta | updates))
        np.savez(file=path, **arrays, metadata=encoded)
        with pytest.raises(ValueError, match="observation guard"):
            CoupledForecaster.load(path=path)


@pytest.mark.integration
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("observations", [7, 120])
def test_guard_grid_must_predate_the_last_refresh(
    tmp_path: Path, reuse: bool, observations: int
) -> None:
    model = CoupledForecaster(capacity=1, width=25, horizons=(1,), observation_guard=True)
    if reuse:
        model.register(name="old")
    for t in range(128):
        row = {"old": _sample(t=t)["x"]} if reuse else {}
        model.observe(timestamp=t, observations=row)
    if reuse:
        model.retire(name="old")
    model.register(name="x")
    for t in range(128, 128 + observations):
        model.observe(timestamp=t, observations={"x": _sample(t=t)["x"]})
    # Even enough readings to infer a grid now cannot justify learning
    # it at tick 128, before any accepted report on this registration.
    path = tmp_path / "valid.npz"
    model.save(path=path)
    initial = path.read_bytes()
    with np.load(file=path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["cpl_observation_guard"][0, 0] = 0.5
    invalid = tmp_path / "invalid.npz"
    np.savez(file=invalid, **arrays)
    with pytest.raises(ValueError, match="observation guard"):
        CoupledForecaster.load(path=invalid)

    guard = model._observation_guard  # pyright: ignore[reportPrivateUsage] - simulate invalid live state
    assert guard is not None
    guard.state[0, 0] = 0.5
    with pytest.raises(ValueError, match="observation guard"):
        model.save(path=path)
    assert path.read_bytes() == initial


@pytest.mark.integration
def test_guard_grid_can_survive_later_refreshes_with_learning_frozen(tmp_path: Path) -> None:
    model = _trained(backend="auto")
    for t in range(320, 520):
        model.observe(timestamp=t, observations={"x": 10 + t / 500}, learn=False)
    path = tmp_path / "grid.npz"
    model.save(path=path)
    restored = CoupledForecaster.load(path=path)
    assert restored.predict(delta_t=0) == model.predict(delta_t=0)
    with np.load(file=path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    grid = arrays["cpl_observation_guard"]
    assert grid[model.registry["x"], 0] == 0.5
    # An arbitrary divisor of the grid was never an observed resolution.
    grid[model.registry["x"], 0] = 0.25
    np.savez(file=path, **arrays)
    with pytest.raises(ValueError, match="observation guard"):
        CoupledForecaster.load(path=path)


@pytest.mark.integration
@pytest.mark.parametrize(("gap", "missed"), [(1, 0), (3, 2), (5, 1)])
def test_guard_rejects_holds_without_matching_onset_history(
    tmp_path: Path, gap: int, missed: int
) -> None:
    model = _trained(backend="auto")
    for t in range(320, 320 + gap):
        model.observe(timestamp=t, observations={})
    path = tmp_path / "valid.npz"
    model.save(path=path)
    original = path.read_bytes()
    guard = model._observation_guard  # pyright: ignore[reportPrivateUsage] - simulate corrupted state
    assert guard is not None
    index = model.registry["x"]
    last = float(model.base.state.last[index])
    with np.load(file=path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    for offset in (0.0, 0.0625, -0.0625):
        # A valid grid and gap length alone cannot establish a fault.
        guard.state[index, 1:] = (last + (gap - missed) * offset, offset, missed)
        with pytest.raises(ValueError, match="observation guard"):
            model.save(path=path)
        assert path.read_bytes() == original
        invalid = tmp_path / "invalid.npz"
        arrays["cpl_observation_guard"] = guard.state
        np.savez(file=invalid, **arrays)
        with pytest.raises(ValueError, match="observation guard"):
            CoupledForecaster.load(path=invalid)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("scale", "rate"), [(1.0, 0.035), (2.0**1000, -0.0625), (2.0**-1000, 0.0625)]
)
def test_continuing_drift_phase_accounts_for_omissions_and_rounding(
    tmp_path: Path, scale: float, rate: float
) -> None:
    model = CoupledForecaster(capacity=3, width=25, horizons=(1,), observation_guard=True)
    for name in ("x", "y", "z"):
        model.register(name=name)
    adjustment = 0.0
    for tick in range(401):
        row = _sample(t=tick)
        if tick in (328, 329, 330, 380, 381, 399, 400):
            del row["x"]
        else:
            if tick > 324:
                # Each continuation is within tolerance. The cumulative
                # deviation is larger than one tick's allowance.
                adjustment += 4e-7
            row["x"] = scale * (row["x"] + max(0, tick - 319) * rate + adjustment)
        model.observe(timestamp=tick, observations=row)
    guard = model._observation_guard  # pyright: ignore[reportPrivateUsage] - simulate corrupted state
    assert guard is not None
    slot = model.registry["x"]
    assert guard.state[slot, 3] == 2
    path = tmp_path / "drift.npz"
    model.save(path=path)
    original = path.read_bytes()
    restored = CoupledForecaster.load(path=path)
    row = _sample(t=401)
    row["x"] = scale * (row["x"] + (401 - 319) * rate + adjustment)
    restored.observe(timestamp=401, observations=row)
    assert restored.observation_faults() == {"x": "drift"}

    with np.load(file=path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    guard.state[slot, 1] += scale * 0.125
    with pytest.raises(ValueError, match="observation guard"):
        model.save(path=path)
    assert path.read_bytes() == original
    invalid = tmp_path / "altered.npz"
    arrays["cpl_observation_guard"] = guard.state
    np.savez(file=invalid, **arrays)
    with pytest.raises(ValueError, match="observation guard"):
        CoupledForecaster.load(path=invalid)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    ("origin", "spike", "rate", "gaps"),
    [(0.0, 1e16, 0.05, 0), (0.0, -sys.float_info.max, -0.05, 2), (2.0**46, 1e16, 0.0625, 0)],
)
def test_drift_through_a_report_too_coarse_to_resolve_the_grid(
    tmp_path: Path, backend: str, origin: float, spike: float, rate: float, gaps: int
) -> None:
    def report(*, tick: int, drifting: bool = True) -> float:
        return origin + _sample(t=tick)["x"] + (max(0, tick - 319) * rate if drifting else 0)

    model = CoupledForecaster(
        capacity=1, width=25, horizons=(1,), observation_guard=True, backend=backend
    )
    model.register(name="x")
    for tick in range(324):
        model.observe(timestamp=tick, observations={"x": report(tick=tick)})

    path = tmp_path / "held.npz"
    returned = 326 + gaps
    for drifting in (False, True):
        live = deepcopy(model)
        restored = None
        resumed = report(tick=returned, drifting=drifting)
        reports: list[float | None] = [report(tick=324), spike, *([None] * gaps), resumed]
        for tick, value in enumerate(reports, start=324):
            row: dict[str, float] = {} if value is None else {"x": value}
            recovered = tick == returned and not drifting
            expected = {} if value is None or recovered else {"x": "drift"}
            live.observe(timestamp=tick, observations=row)
            assert live.observation_faults() == expected
            assert live.fusion.last_time[0] == (tick if recovered else 323)
            if restored is not None:
                restored.observe(timestamp=tick, observations=row)
                assert restored.observation_faults() == expected
                assert restored.predict(delta_t=1) == live.predict(delta_t=1)
            live.save(path=path)
            restored = CoupledForecaster.load(path=path, backend=backend)
            assert restored.observation_faults() == expected


@pytest.mark.parametrize("backend", _BACKENDS)
def test_coarse_report_during_drift_cannot_confirm_common_motion(backend: str) -> None:
    model = _trained(backend=backend)
    for tick in range(320, 326):
        row = _sample(t=tick)
        row["x"] = 1e16 if tick == 325 else row["x"] + (tick - 319) * 0.05
        row["y"] += (tick - 320) * 0.15
        model.observe(timestamp=tick, observations=row)
        if tick == 324:
            assert model.observation_faults() == {"x": "drift"}
    assert model.observation_faults() == {"x": "drift", "y": "drift"}


@pytest.mark.parametrize("backend", _BACKENDS)
def test_drift_requires_one_report_of_tolerance_even_after_gaps(backend: str) -> None:
    model = _trained(backend=backend)
    for tick in range(320, 330):
        row = _sample(t=tick)
        row["x"] += (tick - 319) * 0.05
        if tick in (327, 328):
            del row["x"]
        elif tick == 329:
            # Within accumulated tolerance but too far from the last held report.
            row["x"] += 7.5e-7
        model.observe(timestamp=tick, observations=row)
        expected = {"x": "drift"} if 324 <= tick <= 326 else {}
        assert model.observation_faults() == expected
    assert model.fusion.last_time[model.registry["x"]] == 329


@pytest.mark.integration
@pytest.mark.parametrize("rate", [0.0, -0.05])
def test_guard_restores_a_continuing_hold_after_peer_retirement(
    tmp_path: Path, rate: float
) -> None:
    model = _trained(backend="auto")
    fault = {"x": "drift" if rate else "flatline"}
    for t in range(320, 396):
        row = _sample(t=t)
        row["x"] = row["x"] + rate * (t - 319) if rate else _sample(t=319)["x"]
        model.observe(timestamp=t, observations=row)
    assert model.observation_faults() == fault
    model.retire(name="y")
    model.retire(name="z")
    model.observe(timestamp=396, observations={})
    path = tmp_path / "pending.npz"
    model.save(path=path)
    restored = CoupledForecaster.load(path=path)
    assert not restored.observation_faults()
    x = _sample(t=397)["x"] + rate * (397 - 319) if rate else _sample(t=319)["x"]
    restored.observe(timestamp=397, observations={"x": x})
    assert restored.observation_faults() == fault


@pytest.mark.integration
def test_guard_restore_checks_slot_eligibility_and_clock(tmp_path: Path) -> None:
    m = _trained(backend="auto")
    m.register(name="cold")
    m.register(name="driver", role="exogenous")
    m.register(name="flag", kind="binary", role="state")
    m.register(name="temporary")
    unused = m.registry["temporary"]
    m.retire(name="temporary")
    for t in range(320, 336):
        obs = _sample(t=t)
        obs["x"] += 0.05 * (t - 319)
        obs.update(driver=float(t), flag=float(t % 2))
        m.observe(timestamp=t, observations=obs)
    path = tmp_path / "slots.npz"
    m.save(path=path)
    assert CoupledForecaster.load(path=path).observation_faults() == {"x": "drift"}
    with np.load(file=path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    guard = arrays.pop("cpl_observation_guard")
    held = guard[m.registry["x"]]
    # A live report on y is incompatible with a simultaneous hold.
    for slot in (unused, *(m.registry[key] for key in ("cold", "driver", "flag", "y"))):
        bad = guard.copy()
        bad[slot] = held
        np.savez(file=path, **arrays, cpl_observation_guard=bad)
        with pytest.raises(ValueError, match="observation guard"):
            CoupledForecaster.load(path=path)
    np.savez(file=path, **arrays, cpl_observation_guard=guard[:, :3])
    with pytest.raises(ValueError, match="observation guard"):
        CoupledForecaster.load(path=path)


@pytest.mark.integration
@pytest.mark.skipif(not acceleration.available(), reason="Numba unavailable")
def test_guard_backend_parity_and_frozen_readmission(tmp_path: Path) -> None:
    m = _trained(backend="numba")
    path = tmp_path / "warm.npz"
    m.save(path=path)
    other = CoupledForecaster.load(path=path, backend="numpy")
    for t in range(320, 344):
        obs = _sample(t=t)
        obs["x"] -= 0.05 * (t - 319)
        for model in (m, other):
            model.observe(timestamp=t, observations=obs)
        assert m.observation_faults() == other.observation_faults()
        assert m.predict(delta_t=0) == pytest.approx(other.predict(delta_t=0), abs=1e-10)
    assert m.observation_faults() == {"x": "drift"}
    obs = _sample(t=344)
    obs["x"] -= 0.05 * 25
    for model in (m, other):
        model.observe(timestamp=344, observations=obs, learn=False)
        assert not model.observation_faults()
        assert model.fusion.last_time[model.registry["x"]] == 344


def test_resolution_refresh_uses_history_even_when_current_sample_is_missing() -> None:
    m = CoupledForecaster(capacity=3, observation_guard=True)
    for name in ("x", "y", "z"):
        m.register(name=name)
    for t in range(336):
        obs = _sample(t=t)
        if t % 128 == 0:
            del obs["x"]
        elif t >= 320:
            obs["x"] += 0.05 * (t - 319)
        m.observe(timestamp=t, observations=obs)
    assert m.observation_faults() == {"x": "drift"}


@pytest.mark.integration
def test_drift_evidence_survives_short_dropout_only(tmp_path: Path) -> None:
    m = _trained(backend="auto")
    for t in range(320, 336):
        obs = _sample(t=t)
        obs["x"] += 0.05 * (t - 319)
        m.observe(timestamp=t, observations=obs)
    assert m.observation_faults() == {"x": "drift"}
    last = int(m.fusion.last_time[m.registry["x"]])
    for t in range(336, 338):
        m.observe(timestamp=t, observations={})
        assert not m.observation_faults()
    path = tmp_path / "missing.npz"
    m.save(path=path)
    with np.load(file=path, allow_pickle=False) as checkpoint:
        guard = checkpoint["cpl_observation_guard"]
        assert guard.shape == (3, 4)
        assert guard[m.registry["x"], 3] == 2
    restored = CoupledForecaster.load(path=path)
    for model in (m, restored):
        obs = _sample(t=338)
        obs["x"] += 0.05 * 19
        model.observe(timestamp=338, observations=obs)
        assert model.observation_faults() == {"x": "drift"}
        assert model.fusion.last_time[model.registry["x"]] == last
        for t in range(339, 403):
            model.observe(timestamp=t, observations={})
        model.observe(timestamp=403, observations=_sample(t=403))
        assert not model.observation_faults()
        assert model.fusion.last_time[model.registry["x"]] == 403


_GAP_PERIOD = 8


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("phase", range(_GAP_PERIOD))
def test_freeze_with_periodic_gaps_and_matched_controls(backend: str, phase: int) -> None:
    """A peer skips one report per period even during calibration."""
    onset, duration = 320, 96
    model = CoupledForecaster(
        capacity=3, width=25, horizons=(1,), backend=backend, observation_guard=True
    )
    for name in ("x", "y", "z"):
        model.register(name=name)
    for t in range(onset):
        row = _sample(t=t)
        if t % _GAP_PERIOD == phase:
            del row["y"]
        model.observe(timestamp=t, observations=row)
        assert not model.observation_faults()

    last = _sample(t=onset - 1)
    for losses in (("x",), ("y",), ("x", "y", "z")):
        moving, resting, frozen = deepcopy(model), deepcopy(model), deepcopy(model)
        first = None
        for step in range(duration):
            t = onset + step
            motion = _sample(t=t)
            rest = last.copy()
            stuck = motion | {"x": last["x"]}
            if step % _GAP_PERIOD == phase:
                absent = losses[(step // _GAP_PERIOD) % len(losses)]
                for packet in (motion, rest, stuck):
                    del packet[absent]
            moving.observe(timestamp=t, observations=motion)
            resting.observe(timestamp=t, observations=rest)
            frozen.observe(timestamp=t, observations=stuck)
            assert not moving.observation_faults()
            assert not resting.observation_faults()
            if first is None and frozen.observation_faults():
                first = step
                assert frozen.fusion.last_time[frozen.registry["x"]] == t - 1
            if first is None or "x" not in stuck:
                assert not frozen.observation_faults()
            else:
                assert frozen.observation_faults() == {"x": "flatline"}
        # Sixty-four actual repeats, then at most one extra check interval
        # for lost reports and two ticks to reestablish a consecutive pair.
        earliest, latest = 64, 64 + _GAP_PERIOD + 2
        assert first is not None and earliest <= first <= latest, (losses, phase, first)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("channel", ["x", "y"])
def test_freeze_retries_respect_learning_weights_and_long_gaps(backend: str, channel: str) -> None:
    active = _trained(backend=backend)
    paused, interrupted = deepcopy(active), deepcopy(active)
    start, stop = 320, 420
    last = _sample(t=start - 1)["x"]
    slot = paused.registry[channel]
    weights = paused.fusion.rate_weights[slot].copy()
    for t in range(start, stop):
        packet = _sample(t=t) | {"x": last}
        if t % _GAP_PERIOD == 0:
            del packet["z"]
        active.observe(timestamp=t, observations=packet, learn={channel: 0.5})
        paused.observe(timestamp=t, observations=packet, learn={channel: 0.0})
        assert not paused.observation_faults()
        assert paused.fusion.last_time[paused.registry["x"]] == t
        if 336 <= t < 392:
            del packet[channel]
        interrupted.observe(timestamp=t, observations=packet)
        assert not interrupted.observation_faults()
    np.testing.assert_array_equal(paused.fusion.rate_weights[slot], weights)
    assert active.observation_faults() == {"x": "flatline"}
    active.observe(timestamp=stop, observations=_sample(t=stop) | {"x": last}, learn=False)
    assert not active.observation_faults()
    assert active.fusion.last_time[active.registry["x"]] == stop


@pytest.mark.parametrize("sign", [-1, 1])
def test_stuck_state_with_late_peers_and_sporadic_gaps(sign: int) -> None:
    m = CoupledForecaster(capacity=3, observation_guard=True)
    for name in ("x", "y", "z"):
        m.register(name=name)
    for t in range(412):
        obs = _sample(t=t)
        if t < 16:
            del obs["y"], obs["z"]
        else:
            obs["y"] *= sign
            obs["z"] *= sign
        if t >= 320:
            obs["x"] = _sample(t=319)["x"]
            if (t - 320) % 17 in (8, 9):
                del obs["x"]
        m.observe(timestamp=t, observations=obs)
        if "x" not in obs:
            assert not m.observation_faults()
    assert m.observation_faults() == {"x": "flatline"}


def test_peer_moves_within_normal_prediction_error_do_not_confirm_a_flatline() -> None:
    m = CoupledForecaster(capacity=3, observation_guard=True)
    for name in ("x", "y", "z"):
        m.register(name=name)
    for t in range(768):
        i = t - 640
        if i < 0:
            x = round(12 * np.sin(2 * np.pi * i / 192))
            y = round(x + 7 * np.sin(2 * np.pi * i / 47))
            z = round(x + 7 * np.sin(2 * np.pi * i / 73))
        else:
            x = 0
            y = z = round(6 * np.sin(2 * np.pi * i / 250))
        m.observe(timestamp=t, observations={"x": x, "y": y, "z": z})
        assert not m.observation_faults()


@pytest.mark.parametrize("backend", _BACKENDS)
def test_periodic_saturation_is_not_a_fault(backend: str) -> None:
    m = CoupledForecaster(capacity=3, observation_guard=True, backend=backend)
    for n in ("x", "y", "z"):
        m.register(name=n)
    for t in range(832):
        signal = round(12 * np.sin(2 * np.pi * (t - 640) / 192))
        m.observe(
            timestamp=t,
            observations={"x": min(signal, 1) - 25, "y": 2 * signal - 25, "z": signal - 25},
        )
        assert not m.observation_faults()


@pytest.mark.parametrize("motion", ["rest", "drift", "dither"])
def test_fine_measurement_grid_and_independent_active_peers(motion: str) -> None:
    rng = np.random.default_rng(seed=842)
    m = CoupledForecaster(capacity=3, observation_guard=True)
    for n in ("x", "y", "z"):
        m.register(name=n)
    last = 0.0
    # Most movements span several native increments. The input has occasional omissions.
    for t in range(640):
        x, y, z = map(float, np.round(a=rng.normal(loc=0.0, scale=0.04, size=3), decimals=2))
        if t == 511:
            last = x
        if t >= 512:
            if motion == "rest":
                x = last
            elif motion == "drift":
                x += 0.00125 * (t - 511)
            else:
                x += 0.005 * (t % 2)
        obs = {"x": x, "y": y, "z": z}
        if t % 23 == 0:
            del obs["x"]
        m.observe(timestamp=t, observations=obs)
        if t < 512 or "x" not in obs or motion != "drift":
            assert not m.observation_faults()
    if motion == "drift":
        assert m.observation_faults() == {"x": "drift"}


def test_common_fractional_motion_survives_resolution_refresh() -> None:
    """The slower peer must retain its previously known grid across a shared shift."""
    m = CoupledForecaster(capacity=2, observation_guard=True)
    m.register(name="x")
    m.register(name="z")
    for t in range(680):
        movement = max(0, t - 618)
        x = 100 + round(36 * np.sin(2 * np.pi * t / 170)) + 0.125 * movement
        z = 50 + round(12 * np.sin(2 * np.pi * t / 180)) - 0.33 * movement
        m.observe(timestamp=t, observations={"x": x, "z": z})
        assert not m.observation_faults()


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("frozen", [False, True])
def test_noisy_peers_distinguish_a_freeze_from_a_real_rest(sign: int, frozen: bool) -> None:
    """A short shared excursion during a rest does not establish persistent movement."""
    m = CoupledForecaster(capacity=3, observation_guard=True)
    for name in ("x", "y", "z"):
        m.register(name=name)
    rng = np.random.default_rng(seed=724)
    for t in range(820):
        if t < 640:
            truth = x = round(10 * np.sin(2 * np.pi * (t - 640) / 192))
        else:
            x = 0
            truth = round(8 * min(1.0, (t - 640) / 88)) if frozen else 0
        # Each peer is only moderately informative on its own. During a real
        # rest, one brief common excursion should still leave the reading live.
        excursion = 10 if not frozen and 720 <= t < 728 else 0
        y = round(truth + excursion + rng.normal(loc=0.0, scale=5.0))
        z = round(sign * (truth + excursion) + rng.normal(loc=0.0, scale=5.0))
        m.observe(timestamp=t, observations={"x": x, "y": y, "z": z})
        if t < 640 or not frozen:
            assert not m.observation_faults()
    if frozen:
        assert m.observation_faults() == {"x": "flatline"}
        m.observe(timestamp=820, observations={"x": 8, "y": 8, "z": sign * 8})
        assert not m.observation_faults()
        assert m.fusion.last_time[m.registry["x"]] == 820


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("seed,shared_noise", [(661273, False), (620286, False), (234643, True)])
def test_sustained_peer_motion_identifies_a_freeze_on_a_noisy_grid(
    backend: str, seed: int, shared_noise: bool
) -> None:
    """Pair a genuine rest and an injected freeze after exactly the same warm history."""
    rng = np.random.default_rng(seed=seed)
    step = float(rng.choice(a=[0.25, 0.5, 1.0, 2.0]))
    amplitude = float(rng.uniform(low=8.0, high=13.0))
    phase = float(rng.uniform(low=-0.1, high=0.1))
    period = float(rng.uniform(low=144.0, high=236.0))
    time = np.arange(820) - 640
    level = np.round(amplitude * np.sin(2 * np.pi * time / period + phase))
    noise = rng.normal(size=(len(time), 3))
    sigma = float(rng.uniform(low=0.18, high=0.90)) * amplitude
    motion = float(rng.uniform(low=0.50, high=1.30)) * amplitude
    if shared_noise:
        noise[:, :2] = (noise[:, :2] + 2 * noise[:, 2:]) / np.sqrt(5.0)

    def report(*, t: int, x: float, shift: float) -> dict[str, float]:
        y, z = np.round(x + shift + sigma * noise[t, :2])
        return {"x": step * x, "y": step * float(y), "z": step * float(z)}

    m = CoupledForecaster(capacity=3, backend=backend, observation_guard=True)
    for name in ("x", "y", "z"):
        m.register(name=name)
    for t in range(640):
        m.observe(timestamp=t, observations=report(t=t, x=float(level[t]), shift=0.0))
        assert not m.observation_faults()
    resting = deepcopy(m)
    x = float(level[639])
    for t in range(640, 820):
        shift = motion * min(1.0, (t - 640) / 88.0)
        m.observe(timestamp=t, observations=report(t=t, x=x, shift=shift))
        resting.observe(timestamp=t, observations=report(t=t, x=x, shift=0.0))
        assert not resting.observation_faults()
    assert m.observation_faults() == {"x": "flatline"}
    assert m.fusion.last_time[m.registry["x"]] < 819
    assert resting.fusion.last_time[resting.registry["x"]] == 819


@pytest.mark.parametrize("opposed", [0, 1, 2])
def test_neutral_peers_abstain_and_tied_votes_prevent_a_hold(opposed: int) -> None:
    m = CoupledForecaster(capacity=5, observation_guard=True)
    for name in ("x", "a", "b", "c", "d"):
        m.register(name=name)
    for t in range(420):
        level = _sample(t=t)["x"]
        initial = _sample(t=319)["x"]
        x = level if t < 320 else initial
        reverse = level if t < 320 else 2 * initial - level
        obs = {"x": x, "a": level, "b": level}
        obs["c"] = reverse if opposed >= 1 else x
        obs["d"] = reverse if opposed >= 2 else x
        if t < 320 and t % 41 == 0:
            del obs["a"]
        if t < 320 and t % 49 == 0:
            del obs["b"]
        m.observe(timestamp=t, observations=obs)
        if opposed == 2:
            assert "x" not in m.observation_faults()
    assert ("x" in m.observation_faults()) == (opposed < 2)


@pytest.mark.parametrize("shift", [6, 18])
def test_noisy_peer_moves_must_exceed_the_noise_of_their_averages(shift: int) -> None:
    """The smaller move is within the historical error of the peer averages."""
    m = CoupledForecaster(capacity=3, observation_guard=True)
    for name in ("x", "y", "z"):
        m.register(name=name)
    rng = np.random.default_rng(seed=29)
    for t in range(600):
        if t < 512:
            x = 0 if 220 <= t < 252 else round(50 * np.sin(2 * np.pi * (t - 512) / 240))
            y, z = np.round(x + rng.normal(scale=30.0, size=2))
        else:
            x = 0
            level = shift if t >= 528 else 0
            y = level + (1 if t % 2 else -1)
            z = level + (1 if t % 3 else -1)
        m.observe(timestamp=t, observations={"x": x, "y": float(y), "z": float(z)})
        if t < 512 or shift == 6:
            assert not m.observation_faults()
    assert ("x" in m.observation_faults()) == (shift == 18)


def _run_excited_flatline_scenario(
    *, backend: str
) -> tuple[CoupledForecaster, int | None, list[dict[str, str]], float, float, float]:
    m = CoupledForecaster(capacity=6, backend=backend, observation_guard=True)
    m.register(name="s", kind="real", role="state")
    m.register(name="u", kind="binary", role="control")
    s = 50.0
    t = 0
    # Warm up with quantized reports (q = 0.1) under cycling binary control excitation.
    for _ in range(360):
        u = 1.0 if (t % 24) < 8 else 0.0
        s = s - 0.03 * (s - 48.0) + 0.30 * u
        m.observe(timestamp=t, observations={"s": round(s, 1), "u": u})
        assert not m.observation_faults()
        t += 1

    # Idle quantized stability: u = 0 near equilibrium must produce zero false faults.
    for _ in range(20):
        s = s - 0.03 * (s - 48.0)
        m.observe(timestamp=t, observations={"s": round(s, 1), "u": 0.0})
        assert not m.observation_faults()
        t += 1

    # Capture 1-step excited model displacement right before freezing s.
    stuck = round(s, 1)
    one_step_pred = m.rollout(hold={"u": 1.0}).at(t=1.0)["s"]
    assert one_step_pred is not None
    one_step_delta = float(one_step_pred) - float(m.fusion.xhat[m.registry["s"]])

    # Excited flatline: freeze s away from saturation rails while u = 1 drives upward.
    first_detect: int | None = None
    onset_coupled_pred = float("nan")
    for k in range(12):
        s = s - 0.03 * (s - 48.0) + 0.30
        m.observe(timestamp=t, observations={"s": stuck, "u": 1.0})
        if m.observation_faults().get("s") == "flatline" and first_detect is None:
            first_detect = k
            pred_now = m.predict(delta_t=0.0, arm="coupled")["s"]
            assert pred_now is not None
            onset_coupled_pred = float(pred_now)
        t += 1
    xhat_quarantined = float(m.fusion.xhat[m.registry["s"]])

    # Resume live reports: fault clears cleanly.
    post_faults: list[dict[str, str]] = []
    for _ in range(5):
        s = s - 0.03 * (s - 48.0)
        m.observe(timestamp=t, observations={"s": round(s, 1), "u": 0.0})
        post_faults.append(m.observation_faults())
        t += 1
    return (
        m,
        first_detect,
        post_faults,
        xhat_quarantined,
        onset_coupled_pred - stuck,
        one_step_delta,
    )


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_excited_flatline_fast_detection_idle_safety_and_recovery(backend: str) -> None:
    """Control-verified excited flatline detects a stuck quantized state within ~5-8 ticks,
    retroactively un-pins xhat at onset, produces zero idle false positives, and recovers."""
    if backend == "numba" and not acceleration.available():
        pytest.skip("numba backend unavailable")
    (
        m,
        first_detect,
        post_faults,
        xhat_quarantined,
        onset_jump,
        one_step_delta,
    ) = _run_excited_flatline_scenario(backend=backend)
    assert first_detect is not None and 2 <= first_detect <= 8, first_detect
    # Onset predict(0.0, arm="coupled") must reflect multi-tick accumulated displacement,
    # not lag behind at stuck + 1 single step.
    assert one_step_delta > 0.0
    assert onset_jump > 2.0 * one_step_delta, (onset_jump, one_step_delta)
    assert xhat_quarantined > float(m.base.state.last[m.registry["s"]]) - 10.0
    assert post_faults[-1] == {}


@pytest.mark.integration
def test_excited_flatline_numpy_numba_parity_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Fast excited-flatline quarantine matches bit-exactly across numpy/numba and survives
    checkpoint save/load mid-quarantine."""
    if not acceleration.available():
        pytest.skip("numba backend unavailable")
    models: dict[str, CoupledForecaster] = {}
    detects: dict[str, int | None] = {}
    for backend in ("numpy", "numba"):
        m = CoupledForecaster(capacity=6, backend=backend, observation_guard=True)
        m.register(name="s", kind="real", role="state")
        m.register(name="u", kind="binary", role="control")
        s = 50.0
        t = 0
        for _ in range(360):
            u = 1.0 if (t % 24) < 8 else 0.0
            s = s - 0.03 * (s - 48.0) + 0.30 * u
            m.observe(timestamp=t, observations={"s": round(s, 1), "u": u})
            t += 1
        for _ in range(10):
            s = s - 0.03 * (s - 48.0)
            m.observe(timestamp=t, observations={"s": round(s, 1), "u": 0.0})
            t += 1
        stuck = round(s, 1)
        first_detect: int | None = None
        for k in range(10):
            s = s - 0.03 * (s - 48.0) + 0.30
            m.observe(timestamp=t, observations={"s": stuck, "u": 1.0})
            if m.observation_faults().get("s") == "flatline" and first_detect is None:
                first_detect = k
            t += 1
        models[backend] = m
        detects[backend] = first_detect

    d_np = detects["numpy"]
    assert d_np is not None and d_np == detects["numba"]
    assert 2 <= d_np <= 8
    g_np = models["numpy"]._observation_guard  # pyright: ignore[reportPrivateUsage]
    g_nb = models["numba"]._observation_guard  # pyright: ignore[reportPrivateUsage]
    assert g_np is not None and g_nb is not None
    assert g_np.state.shape == (6, 4) and g_np.state.dtype == np.float64
    np.testing.assert_array_equal(g_np.state, g_nb.state)
    np.testing.assert_array_equal(models["numpy"].fusion.xhat, models["numba"].fusion.xhat)

    # Save and restore mid-quarantine, verify fault persists on stuck repeat and clears on resume.
    path = tmp_path / "excited_flatline.npz"
    m_orig = models["numpy"]
    m_orig.save(path=path)
    m_rest = CoupledForecaster.load(path=path, backend="numpy")
    assert m_rest.observation_faults() == {"s": "flatline"}
    stuck_val = float(g_np.state[m_orig.registry["s"], 1])
    t_next = m_orig.base.count
    for model in (m_orig, m_rest):
        model.observe(timestamp=t_next, observations={"s": stuck_val, "u": 1.0})
        assert model.observation_faults() == {"s": "flatline"}
        model.observe(timestamp=t_next + 1, observations={"s": stuck_val + 1.0, "u": 0.0})
        assert model.observation_faults() == {}
    np.testing.assert_array_equal(m_orig.fusion.xhat, m_rest.fusion.xhat)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_guard_while_frozen_preserves_and_detects_faults_with_checkpoint(
    backend: str, tmp_path: Path
) -> None:
    """With guard_while_frozen=True, caller-frozen learn=False keeps active faults withheld
    and detects newly arising faults without updating weights, surviving checkpoint round-trip."""
    with pytest.raises(TypeError, match="guard_while_frozen"):
        CoupledForecaster(observation_guard=True, guard_while_frozen=1)  # type: ignore[arg-type]

    m = CoupledForecaster(
        capacity=3, backend=backend, observation_guard=True, guard_while_frozen=True
    )
    for name in ("x", "y", "z"):
        m.register(name=name, role="state")
    for t in range(320):
        m.observe(timestamp=t, observations=_sample(t=t))

    # Induce a drift fault on x while learning is enabled, then freeze learning.
    for t in range(320, 344):
        obs = _sample(t=t)
        obs["x"] -= 0.05 * (t - 319)
        m.observe(timestamp=t, observations=obs)
    assert m.observation_faults() == {"x": "drift"}

    jx = m.registry["x"]
    snap_rw = m.fusion.rate_weights.copy()
    last_before_freeze = int(m.fusion.last_time[jx])
    for t in range(344, 356):
        obs = _sample(t=t)
        obs["x"] -= 0.05 * (t - 319)
        m.observe(timestamp=t, observations=obs, learn=False)
        assert m.observation_faults() == {"x": "drift"}
        assert int(m.fusion.last_time[jx]) == last_before_freeze
    np.testing.assert_array_equal(m.fusion.rate_weights, snap_rw)

    # Checkpoint round-trip preserves guard_while_frozen and active hold under learn=False.
    ckpt = tmp_path / "guard_while_frozen.npz"
    m.save(path=ckpt)
    restored = CoupledForecaster.load(path=ckpt, backend=backend)
    assert restored.observation_faults() == {"x": "drift"}
    obs = _sample(t=356)
    obs["x"] -= 0.05 * (356 - 319)
    restored.observe(timestamp=356, observations=obs, learn=False)
    assert restored.observation_faults() == {"x": "drift"}
    # Clean live reading clears the fault even while frozen.
    restored.observe(timestamp=357, observations=_sample(t=357), learn=False)
    assert restored.observation_faults() == {}

    # Also verify a brand-new drift onset is detected while caller-frozen (learn={"x": 0.0}).
    m2 = CoupledForecaster(
        capacity=3, backend=backend, observation_guard=True, guard_while_frozen=True
    )
    for name in ("x", "y", "z"):
        m2.register(name=name, role="state")
    for t in range(320):
        m2.observe(timestamp=t, observations=_sample(t=t))
    snap_rw2 = m2.fusion.rate_weights[m2.registry["x"]].copy()
    detected = False
    for t in range(320, 344):
        obs = _sample(t=t)
        obs["x"] += 0.05 * (t - 319)
        m2.observe(timestamp=t, observations=obs, learn={"x": 0.0})
        if m2.observation_faults() == {"x": "drift"}:
            detected = True
    assert detected
    np.testing.assert_array_equal(m2.fusion.rate_weights[m2.registry["x"]], snap_rw2)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_quantized_sensor_comparable_prior_dwell_avoids_false_plateau(backend: str) -> None:
    """A quantized sensor whose new dwell slightly exceeds a recent benign dwell (while peers
    moved during that prior dwell) must not falsely trip flatline."""
    m = CoupledForecaster(capacity=3, backend=backend, observation_guard=True)
    for name in ("x", "y", "z"):
        m.register(name=name, role="state")
    # 560 ticks: x moves on integer steps with a 60-tick benign plateau (200..260) while y, z move.
    for t in range(560):
        base = 100.0 + 15.0 * math.sin(2.0 * math.pi * t / 120.0)
        x_val = 100.0 if 200 <= t < 260 else float(round(base))
        m.observe(
            timestamp=t,
            observations={"x": x_val, "y": round(base + 0.5, 2), "z": round(2.0 * base, 2)},
        )
        assert not m.observation_faults()
    # A new 72-tick dwell (only 20% longer than the 60-tick benign prior dwell) stays calm.
    for t in range(560, 632):
        base = 100.0 + 15.0 * math.sin(2.0 * math.pi * t / 120.0)
        m.observe(
            timestamp=t,
            observations={"x": 100.0, "y": round(base + 0.5, 2), "z": round(2.0 * base, 2)},
        )
        assert not m.observation_faults()
