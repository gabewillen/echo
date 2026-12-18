# ECHO — Ensemble, Coupled, History-based, Online

[![ci](https://github.com/gabewillen/echo/actions/workflows/ci.yml/badge.svg)](https://github.com/gabewillen/echo/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.13.x-blue.svg)](pyproject.toml)
[![types](https://img.shields.io/badge/types-strict%20basedpyright-blue.svg)](#design-notes)

A coupled online forecasting and cross-channel observation fusion library for uniform-step telemetry (online diurnal period discovery, learners, and state fusion adapt automatically across 1-min, 10-min, 15-min, 1-hour, and arbitrary cadences).

Four ingredients under one API:

- **Ensemble**: several simple forecasts ("arms") per reading — persistence,
  previous cycle, 7-cycle median, analog-cycle, and four online learners —
  with online dominant-period inference (`detect_period`) and a risk-weighted
  softmin that favours the arms that have been right lately.
- **Coupled**: a correction layer that looks at all channels together: pooled
  cross-channel context conditions online ridge heads, and cadence-/skill-adaptive
  cross-channel state fusion (`echo.fusion`) keeps silent real channels grounded
  in live real and binary channels with asymmetric physical floor/ceiling bounds —
  all behind a self-healing, age-aware robust admission gate with explicit startup quarantine.
- **History-based**: driven by bounded recent history (a fixed ring buffer plus
  fixed-width learner tensors whose stride, seasonal lookbacks, and decay time
  constants adapt dynamically to the inferred cycle).
- **Online**: learns step by step as data arrives — no pretraining, no replay
  epochs, no train/serve split.

## Installation

This release supports Python 3.13.x. The default installation uses NumPy only.

```bash
pip install echo
pip install "echo[numba]"       # optional fused kernels
pip install "echo[telemetry]"   # optional OpenTelemetry API
```

For development, run the checks in the environment synced by uv.

```bash
uv sync --group dev --extra numba
uv run --no-sync pytest -q
uv run --no-sync basedpyright src tests
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

## Quickstart

This example streams a simulated state, a binary control and an external
input. One integer step corresponds to one sample interval. See the
[Python API contract](#python-api-contract) for units, limits and failures.

```python
from echo import ControlSpec, CoupledForecaster, StateObjective

model = CoupledForecaster(capacity=3, max_capacity=8)
model.register(name="x_a", kind="real")
model.register(name="u_a", kind="binary")
model.register(name="ext_a", role="exogenous")

x_a = 20.0
for step in range(180):
    u_a = (step // 15) % 2
    x_a += 0.2 * u_a + 0.02 * (16.0 - x_a)
    model.observe(timestamp=step, observations={"x_a": x_a, "u_a": u_a, "ext_a": 16.0})

print(model.predict(delta_t=0)["x_a"])  # live or fused reading
print(model.predict(delta_t=12.5)["x_a"])  # forecast in sample intervals
print(model.error(delta_t=20)["x_a"])  # residual and rolling uncertainty
print(model.disturbances()["x_a"])  # estimated probability and drift

scenario = model.rollout(hold={"u_a": 1, "ext_a": 16.0})
print(scenario.at(t=30)["x_a"])
print(scenario.time_to(name="x_a", level=22.0, direction="above", max_steps=60))

plan = model.plan(
    states={"x_a": StateObjective(target=22.0)},
    controls={"u_a": ControlSpec(switch_cost=0.1)},
    exogenous={"ext_a": 16.0},
    horizon=30,
)
print(plan.action if plan.feasible else plan.binding_constraints)
```

The planner returns a proposed first action, a schedule, a cost breakdown and
a rollout. Check `plan.feasible` before using its action. The application owns
actuation and can replan after the next observation.

Keep objective states, planned controls and `exogenous` holds separate.
When you hold a `reference_channel`, the planner uses that path as the
target. Derived controls may vary by phase and must use separate channels
registered as controls. A candidate with a nonfinite total cost is
infeasible and carries the `cost:nonfinite` tag.

### Channel roles and learning

| `role` in `register()` | Meaning |
| --- | --- |
| `state` | A measured quantity affected by other channels. Default for real values. |
| `control` | An actuator command, including a continuously varying real command. Default for binary values. |
| `exogenous` | An external input that may affect the system and receive feedback only from other external inputs. |
| `sink` | A downstream reading or setpoint that must not feed back into the physical state. |

Use `observe(timestamp=step, observations=report, learn=False)` to track live data while freezing
parameter updates. A mapping such as `learn={"x_a": 0.25}` scales learning
for one channel. Omitted channels keep full weight. Automatic disturbance
detection can also reduce learning on affected state channels.

For numeric state channels with a stable measurement step,
`CoupledForecaster(observation_guard=True)` can treat suspect reports as
missing. After each observation, `observation_faults()` lists withheld
channels. A `flatline` requires a long plateau despite
movement in previously correlated peers. To identify an earlier shared
rest, the guard measures peer variation in learned channel steps. It allows slow
sub-step changes, brief bursts and isolated spikes. A short lag can leave
some peer reports at the previous level. Before discounting outliers, the
guard looks for a return toward the resting range within each eight-report
window. It distinguishes a distant level at the edge of a rest from a
neighboring burst of half-step jitter. Broad recurring fluctuations can
still indicate a shared rest when the means or medians of all overlapping
eight-report windows stay close together. Slower oscillations can look
like a sustained change and rule out a shared rest.
A `drift` requires a repeated fractional offset across both changing and
repeated measurement levels. During a hold, the guard checks the offset
since the last accepted reading and, when measurable, since the last
withheld report. A reading too large to resolve a measurement step stays
withheld and provides no evidence of shared movement. Short gaps advance
the expected offset without adding reports.
Channels with zero learning weight bypass this check.

The guard is off by default. It needs enough accepted history to infer a
measurement step and can miss faults on smooth or rarely changing signals.
A genuine slow change can look like report drift. These statuses describe
suspect observations, not a known physical cause. Withheld reports cannot
trigger `disturbances()`, so check both diagnostics when using the guard.

### Interacting controls

When the effect of one control depends on another, `ControlProducts` can
add their product as a learned input. Each declared pair uses one slot.
By default, ECHO adds no pairs. Use the same definition for observations,
held scenarios and planning.
Register products before collecting observations. Registration checks every
pair before binding a slot. If allocation fails, it leaves the model unchanged
and the same call can be retried.

```python
from echo import ControlProducts, ControlSpec, CoupledForecaster, StateObjective

model = CoupledForecaster(capacity=4)
model.register(name="x_a")
model.register(name="u_a", kind="binary")
model.register(name="u_b", kind="binary")
products = ControlProducts(pairs={"u_ab": ("u_a", "u_b")})
products.register(model=model)

x_a = 4.0
for step in range(480):
    u_a, u_b = (step // 11) % 2, (step // 17) % 2
    x_a += 0.3 * u_a * u_b - 0.04 * x_a
    row = products.observations(row={"x_a": x_a, "u_a": u_a, "u_b": u_b})
    model.observe(timestamp=step, observations=row)

held = products.hold(values={"u_a": 1, "u_b": [0, 0, 1]})
print(model.rollout(hold=held).at(t=20)["x_a"])
plan = model.plan(
    states={"x_a": StateObjective(target=3.0)},
    controls={"u_a": ControlSpec(), "u_b": ControlSpec()},
    derived_controls=products.derive,
    horizon=15,
)
```

If a report omits either factor, the product is unobserved. Supply both
factors explicitly for interventions and planning. Callable holds must return
the same value for repeated calls at the same step. A plan includes derived
values in its actions. Send only the original controls to the system. After
loading a checkpoint, reuse the pair definition without registering it again.

### Forecasts and scenarios

- `predict(delta_t=t)` accepts finite, nonnegative offsets. It interpolates between
  learned horizons and extrapolates beyond them. Use `skill(delta_t=t)` or
  `effective_horizon(min_skill=0.1)` to assess forecast usefulness.
- `predict_from(hold={"u_a": 1}, at=[0, 5, 20])` samples a held-input scenario.
  Holds can be constants, sequences or functions of the future step, starting
  at 1. A channel without a path maps to `None`. Individual samples can also
  be `None`. An empty hold uses `predict(delta_t=t)` unless `response=True`.
- `rollout()` simulates on demand. Create a new cursor after a new observation
  or a change to the channel registry. A stale cursor raises `RuntimeError`.
- The default rollout keeps the current probability-weighted disturbance
  drift constant at every future step when its probability reaches 0.25.
  This assumption can create a threshold crossing on its own. Compare with
  `rollout(include_disturbance=False)` to see the effect of the drift.
- `rollout().uncertainty(t=t)` combines uncertainty about control response with
  errors measured by hiding one channel at a time while its peers stay live.
  Errors may be larger when several sensors fail together. The estimate
  also excludes error from the constant-drift assumption.

## Benchmarks

Across 80 public sensor blackout windows, ECHO had lower mean absolute
error than the last observed value in **69/80** windows and online recursive
least squares in **55/80**. The mean gain over the last observed value
across 16 cases was **+59.2%**. The frozen reading performed better for
oil temperature and office temperature.

[BENCHMARKS.md](BENCHMARKS.md) reports the per-case errors, sample counts,
limitations and commands for reproducing the evaluation. Separate suites
cover live forecasting, learning curves, simulated control, sensor failures
and the cost of running each backend.

### Live Forecasting: ECHO vs. Existing Libraries & Algorithms (`h = 10..480`)

![ECHO vs Forecasting Libraries and Algorithms Bakeoff](docs/charts/library_bakeoff.svg)

![Live Multi-Horizon Prediction Trajectories h=40](docs/charts/prediction_traces.svg)

### Per-Dataset Horizon Sweep & Online Learning Curve

![Per-Dataset Horizon Sweep and Online History-Length Learning Curve](docs/charts/forecasting_horizons.svg)

### Sensor Fusion Blackouts, Closed-Loop Control & Scaling

![Rolling-Origin Public Sensor Blackout Benchmarks](docs/charts/public_datasets_gains.svg)

<details>
<summary>Real blackout trajectories, closed-loop 4-zone HVAC, 9 synthetic domains vs. Online RLS, stress tests &amp; latency/RAM scaling</summary>

![Real Public Sensor Blackout Trajectories](docs/charts/public_blackout_traces.svg)

![Closed-Loop Control, Stress Resilience, Multi-Domain and Scaling Dashboard](docs/charts/control_stress_perf.svg)

</details>

```bash
# Live forecasting vs. LightGBM, sklearn RidgeCV, DLinear, Nixtla StatsForecast & River
uv run --with scikit-learn --with lightgbm --with river --with statsforecast \
  python -m benchmarks.library_bakeoff --download

uv run python -m benchmarks.forecasting_horizons --download  # live h=10..480 + history sweep (7 datasets)
uv run python -m benchmarks.public_datasets --download       # 80 rolling-origin blackouts (4 baselines)
uv run python -m benchmarks.stress_tests                     # spikes, degradation, warmup & closed-loop HVAC
uv run python -m benchmarks.perf_scaling                     # latency, RAM & checkpoint scaling (d=8..64)
uv run --extra numba python -m benchmarks.causal_roles       # role assignments and feedback
uv run --extra numba python -m benchmarks.predictive_control # planning and disturbance learning
```

## Modules

| module | role |
| --- | --- |
| `echo.ensemble` | per-channel ensemble (`EnsembleForecaster`, `ARMS`, `HORIZONS`) |
| `echo.coupled` | coupled correction, admission gate, `CoupledForecaster`, `ForecastError`, checkpoints |
| `echo.fusion` | cross-channel state fusion, input-agnostic `predict_from()` / `time_to()` rollouts (`FusionState`, `LAGS`, `first_passage`) |
| `echo.control` | predictive planning with `StateObjective`, `ControlSpec`, `ActuatorHistory` and `Plan` |

## Python API contract

ECHO's Python package maintainers own this contract, including approvals for
breaking changes and compatibility exceptions. It covers the exported
forecasters and `plan_control`. The examples above illustrate the API.

### Python compatibility and migration

Pin the source revision when upgrading. Package version `0.1.0` alone
does not identify this API. [Checkpoint versions](#checkpoints) describe
archive formats only.

**Additive APIs** include channel roles, learning weights, observation checks,
disturbance estimates, rollout cursors, custom sample times, planning and
optional metrics.

**Breaking changes** affect callers that rely on these behaviors.

- **Path arithmetic.** Check `path = model.predict_from(hold=hold)[name]`
  for `None` before iterating. Each sample can also be missing, including
  at step zero because holds start at step one. For a sum over available
  samples, use `sum(v for _, v in path if v is not None)`. Preserve gaps
  when checking crossings.
- **Thresholds.** Check `name in model.registry` before calling
  `CoupledForecaster.time_to` or catch `KeyError` for an unknown name.
  For a registered channel, infinity means the search found no crossing.
- **Input validation.** Pass integer timestamps and horizons, finite numeric
  readings and holds, and boolean flags. Numeric strings and integer
  `response` flags raise `ValueError`. Check the bounds below before calling.
- **Channel mappings.** Use a `dict` or another `collections.abc.Mapping`
  for reports, holds, product inputs, actuator commands and counts, planning
  inputs and derived outputs. Convert lists of pairs with `dict(pairs)`.
  Invalid containers raise `TypeError`. Use `StateObjective`, `ControlSpec`
  and `ActuatorHistory` for the corresponding planner inputs.
- **Capacity and forecasts.** Set `max_capacity=capacity` for a fixed slot
  limit. To exclude extrapolation, check `delta_t` against the largest
  configured horizon before calling `predict`.

### Ownership and units

- **Dimensions.** Use positive integer `capacity` and `stride`, integer
  `width` of at least 25 and a nonempty sequence of strictly increasing
  integer `horizons` from 1 to 1,439. The oldest lag, `(width - 1) * stride`,
  must fit a signed 64-bit index. Set `max_capacity` to `None` or an integer
  at least as large as `capacity`.
- **Tuning.** The ensemble requires finite positive `learning_rate`,
  `half_life`, `risk_decay` and `ridge`, with a finite reciprocal for `ridge`.
  To keep updates finite, the optimizer caps each precision entry at
  magnitude `1e30` from initialization onward. The effective DLinear step
  size and the absolute ELF innovation are capped at the square root of
  the largest finite float64 value.
  The coupled model requires finite nonnegative `budget`, `fast_decay`
  and `gate_alpha`. Set `lam` in the closed interval [0, 1]. It selects the
  share of the fast horizon's relative error profile used at longer horizons.
  Zero keeps each horizon's own profile. One uses the fast profile alone
  once it has matured. The constructor flags `gate` and
  `observation_guard` take booleans.
  Both constructors accept matching NumPy scalar types. Invalid values
  raise `ValueError` except that nonboolean guard flags raise `TypeError`.
- **Registration.** Use a nonempty channel name. Allocation grows as needed
  up to `max_capacity`. Exhausting that limit raises `ValueError` without
  changing the registry. Retiring a channel frees its slot and clears shared
  learning contexts, including pooled features. Already issued forecasts
  for other channels remain available. History buffers stay bounded as the
  stream grows.
- **Synchronization.** Serialize all access to one model, including queries,
  checkpoints and use of its cursors. Keep inputs stable for each synchronous
  call. Callbacks must be pure, deterministic and non-reentrant. A cursor may
  retain a hold callback for its lifetime. During `Rollout.time_to`, callable
  holds are evaluated in chunks. Callback exceptions propagate. Completed
  chunks remain cached, but the failing chunk adds no simulated steps, even
  if some of its callbacks already returned. For example, an exception at
  step 65 leaves steps 1–64 cached. After correcting the callback, retry on
  the same cursor; it scans the cached prefix and, if needed, evaluates the
  failed chunk again from its first step.
- **Observation.** Feed consecutive signed 64-bit integer timestamps. Each
  increment represents one fixed sample interval. Horizons, offsets, dwell
  times and durations use these intervals. A one-minute cadence gives minutes.
  Reports are borrowed for the call. Use finite real scalars, exactly 0 or 1 for
  binary channels. Omit a channel or set its value to `None` for a missing
  reading. Pass `{}` for an entirely missing report. An empty report
  still advances the clock. Invalid timestamps, nonfinite values and invalid
  binary reports raise `ValueError` before the model advances. Unknown report
  names raise `KeyError`. Correct the rejected report and retry the same tick.
- **Queries.** Predictions and planning read the current state without
  training or actuation. Predictions, errors and thresholds use channel
  units. The coupled startup gate can require 7–21 real state or exogenous
  reports. Predictions are `None` until admission. A coupled threshold search
  returns `inf` when no crossing is found. The ensemble's
  `time_to_threshold` returns a status and nullable `minutes` field.
  Individual forecast arms use float32 precision with per-arm power-of-two
  scaling outside the normal float32 range. This preserves the scale of a
  small arm even when another arm on the same channel is very large.
  Forecast errors and skill scores that exceed the float64 range saturate
  at its finite limits.
- **Results.** Returned forecast dictionaries and paths belong to the caller.
  `registry` is a live read-only view. Role, kind and horizon arrays are copies.
  The model owns its internal tensors. Treat them as read-only. Objective
  sequences, control domains, actuator history mappings and hold sequences
  are copied. `ControlProducts.hold` snapshots all sequences, including those
  on channels outside the products. It retains callable inputs for later
  evaluation. A plan's action and phase dictionaries are independent snapshots.
  A `LinearDynamics` result holds read-only copies of its coefficient arrays;
  changes to constructor inputs cannot change later responses. Response arrays
  returned by its methods are caller-owned.

### Scenarios and planning

Creating a rollout requires an observation. A cursor borrows its model and
caches simulated steps. An observation, new registration or retirement makes
existing cursors stale. Queries and forks on them raise `RuntimeError`.
Re-registering the same kind and role is a no-op. A fork preserves the
simulated prefix. New holds take effect on the following tick. Pass an empty
mapping to release holds, or omit the mapping to keep them.

Query and planning flags such as `response`, `include_disturbance` and
`multi_phase` accept only Python or NumPy boolean scalars. Other values,
including integers and strings, raise `ValueError`. For `predict_from` and
`time_to`, supply a hold mapping even when empty. An empty mapping with
`response=False` uses the trained forecast. Any held key or `response=True`
selects the simulated path, regardless of the mapping's truth value.

A hold starts on the first future tick. A missing value at the origin
stays missing. `Rollout.time_to` and `echo.fusion.first_passage` return
the initial time when a finite initial value already meets the threshold.
Otherwise a crossing requires two adjacent finite values in the requested
direction. A missing sample breaks interpolation. Later pairs can still
cross. Pass aligned, nonempty one-dimensional arrays to `first_passage`,
with finite, nonnegative and strictly increasing times. Nonfinite values in
the measurement array mark gaps. Masked entries raise `ValueError`.
If a crossing fraction is too small for normal float precision,
`first_passage` interpolates the time exactly before rounding the result.

For slot capacity `D`, longest input sequence `L` and simulated prefix length
`K`, setup takes `O(D² + D*L)` time and space. Forking with a replacement
schedule takes `O(D*(K+1+L))`. Each cursor allows up to 128 MiB for history.
Use `Rollout.max_steps` to check its horizon. A batch has a separate 128 MiB
output limit and requires positive integer phase lengths. Invalid inputs
or requests over these limits raise `ValueError`. The default cursor threshold
search stops after at most 100,000 steps, subject to the cursor limit.
Each `sample` or `predict_from` call can request up to `max_steps + 1`
times, one per row of cursor capacity including the origin. This count
limit also applies with `response=False` and is independent of the limits
on individual times. A sized sequence must yield exactly its declared
number of items.

Batch hold masks accept booleans or numeric entries exactly equal to 0 or 1.
Use finite values in held columns. Unheld columns can contain nonfinite
placeholders. Masked entries in masks, trajectories or phase lengths raise
`ValueError` before simulation.

The [planning contract](src/echo/control.py) applies to `plan_control`,
`plan` and `optimize`. A horizon must fit the cursor before any callbacks
run. Each candidate batch must fit the output limit. `max_candidates`
limits evaluations across all batches and does not reserve memory.
Direct `Plan` construction requires a nonempty phase schedule whose durations
sum to the positive horizon, an action matching its first phase, and a positive
candidate count.
Before copying target, product or control domain sequences, the planner
checks their lengths against the maximum step count of a single-slot
cursor. The same limit applies to the number of mutual exclusion groups.
Each group must fit the registered controls. When planning with a model,
target and exogenous paths must fit its cursor. Before any callbacks run,
the planner checks every static exogenous value, including entries past
the horizon. Values must be finite, and binary channels accept only 0 or 1.
Oversized sequences and invalid values raise `ValueError`. The planner
evaluates callable holds once per requested step, starting at step 1.
The `feasible_fn` predicate must return a Python or NumPy boolean scalar.
Invalid predicate results and invalid option values raise `ValueError`.
Exceptions raised by callbacks propagate to the caller.

The planner passes `feasible_fn` a copy of the planned commands and their
derived outputs. Its use depends on the stage of planning.

- **First tick and scheduled phases.** A remaining coast period or exhausted
  active duration can force coast at tick one. The planner skips the predicate
  if a control must coast and every other planned control is inactive or
  also coasting. A whole phase qualifies if every tick includes a coasting
  control and every active planned control coasts throughout that phase.
  Derived commands, mutual exclusion, active-count limits, mode dwell and
  hard state bounds still apply.
- **Proposals.** The search may check hypothetical commands repeatedly,
  even if a cooldown or other timing rule prevents them at tick one.
  `False` rejects that proposal. An activation that cannot occur within
  the horizon because of forced coast cannot seed a pulse on its own.
- **Infeasible fallback.** The planner skips the predicate if forced coast
  covers every tick and every active planned control is forced to coast
  whenever active. Otherwise it scores every phase, including coast.
  Each tick adds at most one penalty for exceeding the active limit,
  violating mutual exclusion or receiving `False`. A held command can
  conflict for only part of a phase. The predicate runs for a phase only
  if some ticks pass both structural checks. Timing and state penalties
  are separate. Exceptions propagate even during proposal and fallback checks.

All names in `ActuatorHistory` and `u_current` must be registered controls.
For each control, `u_current` takes precedence over `ActuatorHistory.current`,
which takes precedence over the last known model value. The planner holds
supplied commands outside the decision set unless a future hold or derived
command sets their value for that step. Dwell and coast counts apply only
to the planned controls. Mutual exclusion applies to distinct registered
controls at every future tick, including held and derived commands.

When every planned control has a current value, an output derived from
those commands takes precedence over the output's last observation.
`u_current` and `ActuatorHistory.current` still override that derivation.
If a planned control has never been observed or supplied, the planner
starts its search at that control's idle value. Outputs derived from
this assumption cannot supply a missing current command or replace an
observed value, including zero. A scheduled idle phase can still issue
its own derived commands.

For a `StateObjective` with a `reference_channel`, tracking uses the
reference values in each candidate's rollout. An explicit future hold
supersedes `u_current` and actuator history. Planned and derived references
follow the candidate's commands as they change across phases. For binary
commands, read the values from `plan.schedule`. An unheld reference uses
its forecast. A known command can supply a target before the channel has
any observations. If a phase omits a derived reference, the planner uses
its known current value, including zero. Without that value or a future
hold, every phase must supply the reference. The planner raises `ValueError`
if no single candidate covers every required reference at every tick.

Each actuator keeps its required active and coast ticks when another
actuator starts later. If a previous command lies outside the new domain,
the planner must use an allowed active value for any remaining active
dwell. If the domain has no active value, that dwell makes the request
infeasible. A coast value can equal an active command. The planner checks
the timing of both against the completed schedule.

To enforce `min_mode_dwell`, supply a `mode_fn` that defines the application's
modes, for example `mode_fn=lambda u: u["u_a"] > 0`. Without `mode_fn`,
`min_mode_dwell` can lengthen the automatic horizon but cannot prevent
a switch. It leaves an explicit horizon unchanged. With `mode_fn`, set
`ActuatorHistory.mode_dwell_steps` to the time already spent in the current
mode. A switch starts a new minimum interval before the next switch.

For the initial mode, `mode_fn` receives only the planned controls and
the known derived keys for those commands. For each such key, `u_current` and
then `ActuatorHistory.current` override a derived value. The planner uses
that mode for any remaining dwell. Future mode checks use the proposed
commands and their phase-specific derived outputs.

Return a stable hashable label such as an integer, a NumPy scalar or a tuple.
Each label must equal itself, which excludes NaN. The `==` and `!=`
comparisons must return opposite Python or NumPy boolean scalars. Masked
labels and violations of these requirements raise `ValueError`.
This includes the initial label even when the minimum is zero. Exceptions
from `mode_fn` propagate unchanged.

Unknown channels raise `KeyError`. Invalid combinations or missing required
values raise `ValueError`. If no feasible proposal is found, inspect
`plan.binding_constraints` and `plan.cost.constraint_violation` and leave
the proposed action unused. A dwell penalty that exceeds the range of
float64 saturates at the largest finite value. The same limit applies when
adding this penalty to a finite state violation. A feasible plan is a model
prediction. The application decides whether to act.

### Checkpoints

`model.save(path=path)` creates missing parent directories and writes a
temporary compressed NumPy archive beside the destination. Before atomic
replacement, the writer restores the complete archive on NumPy to check
its contents. Invalid state raises `ValueError`. A failure before replacement
leaves the previous file intact. Temporary files are cleaned up on normal
exception paths. Parent directories may remain. There is no crash durability
guarantee. Serialize writers to a given path.

`CoupledForecaster.load(path=path)` and `EnsembleForecaster.load(path=path)`
return a new model. A caller-supplied seekable binary stream stays open and
its position may change. Local filesystem failures raise `OSError`.
Invalid formats and oversize archives raise `ValueError` without exposing
a partially restored model. Use trusted local archives. ECHO authenticates
neither the source nor the contents and never enables pickle.

| Writer format | Accepted reader inputs |
| --- | --- |
| `echo.ensemble` v3 | `echo.ensemble` v1–v3 and `causal_online_suite` v1 |
| `echo.coupled` v5 | `echo.coupled` v1–v5 and `coupled4g` v6–v8 |

The on-disk change is breaking for older readers. Upgrade readers first.
Each current archive requires JSON metadata, registration and time counters,
binary flags, roles, all model tensors and signed 64-bit packed per-arm
scale codes. Coupled v5 includes the `observation_guard` metadata field and
guard state exactly when enabled. Earlier formats use unit scale. The supported
`echo.coupled` v4 and `echo.ensemble` v2 layouts have no packed scale
fields. Experimental files that added unsigned 16-bit scale codes without
changing those version numbers are unsupported.

Loading checks the same `lam` range as construction and rejects negative
absolute errors, deviations and speeds. It clears inactive context rows
left by older writers and retains active rows, including all-zero rows.
Coupled restoration also checks the timestamps and values of usable
lags. A reported binary value must be 0 or 1. Missing reports and history
cleared during period recalibration remain valid. Disturbance estimates
require an observed real state channel. Vacant slots and channels without
observations cannot carry them. For a withheld channel report, the loader
checks the retained history of that channel at the start of the hold.
For continuing drift it checks the last withheld reading against the
accumulated offset through that reading, allowing for gaps and rounding.
It does not require earlier peer channels to remain registered. These checks
also run before save replaces a file. Historical formats without fusion
start with the last accepted values as anchors and no recorded lags.
Formats without a disturbance filter start with an empty filter.

For learning timestamps still covered by history, the reader checks that
the target was reported at the learning tick and that a reading existed
at or before the forecast origin. Older learners could use longer holds.
Those timestamps survive migration and later saves. For new updates the
maximum age of the reading at the origin is the greater of 180 sample
intervals and the forecast horizon.

Coupled v5 requires `forecast_history` set to `true` and both history arrays.
Missing or incomplete history raises `ValueError`. The `cpl_forecast_ring`
array stores the fused anchor and final prediction knots at each origin.
`cpl_history_starts` records when each history became available. The ring
retains `max(horizons) + 1` origins. Within the trained horizon,
`error(delta_t=h)` compares a fresh value with the prediction at offset
`h` from `round(h)` samples ago, including shrinkage and the anchor shift.
After loading a supported older format, coupled residuals and z-scores
are unavailable for origins before migration, even after another save.
New observations populate the ring. Base forecasts and rolling uncertainty
remain available when calibrated.

The [archive checks](src/echo/_checkpoint.py) limit input to 256 members,
256 MiB per member, 10,000 bytes per NPY header and 512 MiB expanded in
total. The JSON metadata and ZIP central directory each have a 1 MiB limit.
Estimated numeric reconstruction has a separate 512 MiB limit. These limits
do not bound total process memory.

### Optional OpenTelemetry metrics

Metrics are off by default. Install `echo[telemetry]` and supply an
OpenTelemetry meter. The application owns provider setup, resource metadata,
readers, export and shutdown. This example uses `opentelemetry-sdk` to
collect in memory without a network exporter.

```python
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

from echo import EnsembleForecaster, record_metrics

reader = InMemoryMetricReader()
provider = MeterProvider(metric_readers=[reader], shutdown_on_exit=False)
try:
    model = EnsembleForecaster(capacity=1)
    model.register(name="x")
    with record_metrics(meter=provider.get_meter(name="echo")) as recording:
        model.observe(timestamp=0, observations={"x": 1.0})
        model.predict(delta_t=1)
    assert not recording.failed
    assert reader.get_metrics_data() is not None
finally:
    provider.shutdown()
```

Use a nonblocking meter. Recording follows the current execution context,
including tasks that inherit it. Nested scopes restore the previous meter.
Setup errors propagate. If a counter write raises, ECHO marks the recording
as failed, stops writing to it and preserves the model result or exception.

The `echo.operations` counter increments by one per completed instrumented
call, including nested calls. It counts boundary invocations, so a single
`predict_from` can also increment `coupled.rollout`. All three planning
entry points count once at `coupled.plan`. Cardinality is bounded by two
attributes with at most 46 × 10 combinations per meter. Direct calls to
a rollout cursor or a product helper count even when recording starts after
construction. Cloning calls `fork`, and `step_response` calls `impulse_response`,
so each pair counts both operations. The four control record constructors
count validation in `__post_init__`. During a plan, its outcome covers candidate
phase construction and product derivation in that recording. Simulated steps,
individual products and channel values generate no separate measurements.

| Operation prefix | Fixed suffixes |
| --- | --- |
| `ensemble.` and `coupled.` | `init`, `register`, `retire`, `observe`, `predict`, `save`, `load` |
| `ensemble.` only | `time_to_threshold` |
| `coupled.` only | `observation_faults`, `disturbances`, `error`, `skill`, `effective_horizon`, `linearize`, `predict_from`, `rollout`, `time_to`, `plan` |
| `products.` | `init`, `register`, `observations`, `derive`, `hold` |
| `state_objective.`, `control_spec.`, `actuator_history.`, `phase.` | `init` |
| `fusion.` | `first_passage` |
| `linear.` | `impulse_response`, `step_response` |
| `rollout.` | `init`, `fork`, `clone`, `sample`, `at`, `batch`, `uncertainty`, `epistemic_uncertainty`, `time_to` |

| Attribute | Fixed values |
| --- | --- |
| `operation` | One prefix and one matching suffix from the table above |
| `outcome` | `held`, `rejected`, `empty`, `admitted`, `feasible`, `infeasible`, `ok`, `invalid`, `io_error`, `error` |

An observation counts once per tick. Any observation-guard hold takes precedence,
then any rejection or startup quarantine, then an empty or fully admitted
report. A plan records its feasibility. Other successes use `ok`.
`invalid` groups `KeyError`, `TypeError`, `ValueError` and `OverflowError`.
`io_error` groups `OSError`. Other exceptions use `error`. These categories
describe exception types, including those raised by callbacks.

Use only the two fixed fields for diagnostics. Names, values, thresholds,
paths, timestamps, identifiers, error text and stacks are excluded from the
attributes. ECHO emits no spans, logs, events or resource attributes and
detaches the caller's span from measurements. Check exception classes and
result fields locally. Exception messages may contain private input.

## Backends

Pass `backend` as a Python or NumPy string to the constructor or checkpoint reader.
Each instance stores its resolved backend as the Python string `"numpy"`
or `"numba"`. Unknown names and non-string inputs, including zero-dimensional
string arrays, raise `ValueError`.

- **Backends**: `"auto"` (default) uses the **numba** fused kernels when numba is installed, else the numpy port. Install the fast path with `pip install "echo[numba]"` (dev: `uv sync --extra numba`).
- The backends share state and semantics: same validation, same checkpoints, same public API. The ensemble layer's float32 surfaces are bit-equal across backends; float64 coupled surfaces agree within FP tolerance (`1e-6` relative in the parity tests). Each backend is individually deterministic.
- `src/echo/_fast.py` (the numba shim) is excluded from strict basedpyright (numba ships no stubs); its behavior is pinned by `tests/test_backends.py`.

## Design notes

- Given the same inputs, model state and backend, numerical computation is
  deterministic. It uses no external clock, random source or network service.
  Checkpoint I/O and optional caller-provided instrumentation are separate
  boundaries. Numba may compile and cache kernels on first use.
- The package ships `py.typed` for public type annotations.

## License

MIT — see [LICENSE](LICENSE).
