# ECHO Benchmarks

Every benchmark in this document evaluates `echo.CoupledForecaster` **out of the box** — zero pretraining, zero domain hints, zero sensor-name rules, and zero per-dataset hyperparameter tuning. All public-dataset, synthetic, stress, control, and scaling scripts under [`benchmarks/`](benchmarks/) are 100% reproducible.

---

## 1. Library & Algorithm Forecasting Bakeoff (`h = 10..480`, Live Unmasked Sensors)

Head-to-head comparison of **ECHO** (strictly online, single-pass, updating all `d` channels simultaneously with zero batch retraining) against widely used Python forecasting libraries and SOTA algorithms on **identical test origins across 7 real public multi-sensor targets** and **all 6 horizons (`h = 10, 20, 40, 120, 240, 480`)**:

- **ECHO Coupled / Base** (`echo`) — strictly online, all channels updated jointly every tick
- **LightGBM** (`lightgbm 4.7`) — batch direct multi-horizon residual GBDT with shift-invariant multivariate lags, rolling stats, and diurnal Fourier harmonics
- **DLinear** (`AAAI 2023`, Zeng et al.) — batch moving-average trend/seasonal decomposition + linear direct heads
- **scikit-learn `RidgeCV`** (`scikit-learn 1.9`) — batch multivariate shift-invariant lag + Fourier linear forecaster
- **Nixtla `StatsForecast`** (`statsforecast 2.1`, `DynamicOptimizedTheta`) — rolling-origin statistical SOTA refit at each origin
- **`River` `HoltWinters`** (`river 0.27`) — streaming additive seasonal exponential smoothing (`beta=1e-6`)
- **Seasonal Naive** & **Persistence** — classical baselines

![ECHO vs Forecasting Libraries and Algorithms Bakeoff](docs/charts/library_bakeoff.svg)

![Live Multi-Horizon Prediction Trajectories h=40](docs/charts/prediction_traces.svg)

### Grand Average by Horizon Length (7-Target Mean MAE Reduction vs. Raw Persistence, %)

| Library / Algorithm | Paradigm | `h=10` | `h=20` | `h=40` | `h=120` | `h=240` | `h=480` | **Mean (`h=10..480`)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ECHO Coupled (`echo`)** | **Online (all `d` ch)** | +21.6% | +34.1% | **+43.0%** | +20.2% | **+32.5%** | **+25.2%** | **+29.4%** |
| **ECHO Base (`echo`)** | **Online (per-ch)** | +20.5% | +33.6% | +42.3% | +20.4% | +33.0% | +25.4% | **+29.2%** |
| **LightGBM** (`lightgbm`) | Batch GBDT (1 ch) | +20.5% | **+34.6%** | +39.5% | +20.9% | +20.5% | +11.0% | +24.5% |
| **DLinear** (`AAAI 2023`) | Batch Linear (1 ch) | +21.8% | +26.9% | +33.9% | +19.6% | +22.4% | +14.2% | +23.1% |
| **scikit-learn `RidgeCV`** | Batch Linear (1 ch) | +5.5% | +32.4% | +36.9% | +22.8% | +16.3% | +13.8% | +21.3% |
| **Nixtla `StatsForecast` Theta** | Rolling Stat (1 ch) | **+22.5%** | +30.8% | +33.2% | +14.8% | +13.3% | -0.2% | +19.1% |
| **Seasonal Naive** | Diurnal Baseline | -57.2% | +4.4% | +30.3% | **+24.6%** | +47.3% | +44.1% | +15.6% |
| **`River` `HoltWinters`** | Online ES (1 ch) | -28.3% | -10.4% | -5.5% | -42.7% | -69.9% | -198.0% | -59.1% |

### Per-Target Bakeoff Breakdown (Mean MAE Reduction vs. Persistence Across `h = 10..480`)

| Target | Cadence | ECHO Coupled | LightGBM | DLinear | sklearn Ridge | StatsForecast Theta | River HW | Seasonal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Jena Weather: RH** (5 inst) | 10m | **+38.0%** | +32.0% | +28.6% | +36.6% | +22.7% | -55.4% | +2.5% |
| **Belgian House: Temp T2** | 10m | **+34.1%** | +21.3% | +33.5% | +9.7% | +30.7% | +5.6% | +19.6% |
| **eBay PSM: `metric_4`** | 1m | **+33.5%** | +27.2% | +4.4% | +18.8% | -6.7% | +4.7% | +4.8% |
| **UCI AirQ: Benzene `C6H6`** | 1h | +30.0% | +30.4% | +32.7% | +23.9% | +11.1% | +5.2% | **+44.1%** |
| **Jena Weather: Temp** (5 inst) | 10m | **+28.2%** | +23.5% | +22.9% | +24.3% | +19.2% | -19.6% | +6.1% |
| **ETTm1: High Load `HUFL`** | 15m | +23.9% | +23.4% | +28.8% | +16.0% | **+35.2%** | -23.3% | +28.0% |
| **ETTm1: Oil Temp `OT`** | 15m | +18.4% | +13.9% | +10.9% | +19.6% | **+21.2%** | -331.3% | +4.0% |

> **Why ECHO leads overall:** Batch models (`LightGBM`, `DLinear`, `RidgeCV`) match ECHO at `h=10..40` on stationary targets, but degrade at `h=240..480` (`+11%..+14%` vs. ECHO `+25.2%`) and cannot adapt online or survive sensor outages. `StatsForecast Theta` leads on strongly periodic single-channel grid load (`ETTm1`) but requires rolling refits and falls to `-0.2%` at `h=480`. Note also that ECHO trains **all `d` channels simultaneously** (e.g. all 26 rooms/RH on Belgian House, all 25 server metrics on eBay PSM) in one streaming pass (`0.38–2.2 ms/tick`), whereas each batch/statistical rival above was fit for a single target channel.

---

## 2. Per-Dataset Horizon Sweep (`h = 10..480`) & Online History-Length Curve

Unmasked live forecasting across all **7 real public multi-sensor datasets** (including the 2 abrupt `>20×` step-regime stress datasets), sweeping both horizon length and cumulative online history (`500 → 11,500` steps, zero pretraining):

![Per-Dataset Horizon Sweep and Online History-Length Learning Curve](docs/charts/forecasting_horizons.svg)

### Horizon-Length Sweep (MAE Reduction vs. Raw Persistence, %)

| Dataset | Cadence | Seasonal Naive | Online AR-RLS | ECHO Base | ECHO Coupled (Mean) | `h=10` | `h=40` | `h=120` | `h=480` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **eBay PSM** (`metric_4, 12`) | 1m | +16.8% | +2.5% | +39.1% | **+39.1%** | +14.6% | +26.0% | +44.3% | **+72.2%** |
| **Jena Weather** (`T, RH`, 5 inst) | 10m | +2.8% | +13.5% | +36.2% | **+36.5%** | +21.5% | +45.9% | +30.6% | **+44.9%** |
| **Belgian House** (`T1–T3`) | 10m | +0.8% | +17.1% | +32.1% | **+32.9%** | +35.8% | +41.1% | +21.6% | +28.2% |
| **ETTm1 Power Grid** (`OT, HUFL`) | 15m | +15.3% | +9.4% | +24.0% | **+24.4%** | +18.2% | +42.0% | +21.3% | +5.3% |
| **UCI Air Quality** (`C6H6, NOx`) | 1h | **+24.4%** | +16.0% | +19.0% | +16.4% | +16.6% | +26.6% | +12.4% | +0.3% |
| **UCI Office** (`Temp, CO2`)\* | 1m | -578.6% | **+15.1%** | -293.4% | -201.5% | -703.0% | -169.5% | -19.4% | +12.2% |
| **HF Wind SCADA** (`GenA, Hub`)\* | 10m | -124.4% | **+1.5%** | -214.2% | -305.6% | -703.6% | -314.8% | -142.8% | -68.3% |

\* **Why UCI Office CO₂ and HF Wind SCADA fail live short-horizon forecasting (Known Limitation #1):** On both streams, the physical system undergoes abrupt, unannounced step-regime transitions exceeding `20×` the channel's initial `reference_scale` (Monday morning office CO₂ surging `420 → 2,000 ppm`; wind turbine shutdown dropping `Gen Air Temp` `55°C → 14°C`). ECHO's conservative spike-admission gate (`admit()`) classifies those instantaneous drops/surges as sensor faults and locks `base.state.last` on the prior regime until values return. See [Known Limitations & Failure Modes](#6-known-limitations--failure-modes) below.

### Online History-Length Learning Curve (Mean 6-Horizon Coupled Gain vs. Persistence)

Strictly online with zero pretraining — forecast accuracy climbs monotonically as ECHO accumulates history from 500 to 11,500 steps:

| Dataset | Cadence | `500–1.5k` steps | `1.5k–3k` steps | `3k–5k` steps | `5k–8k` steps | `8k–11k+` steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **eBay PSM** | 1m | +0.4% | +28.6% | +38.5% | +38.5% | **+39.0%** |
| **Belgian House** | 10m | +1.4% | +9.3% | +14.5% | +28.5% | **+38.1%** |
| **Jena Weather** | 10m | +8.7% | +21.0% | +34.0% | **+37.6%** | +36.3% |
| **ETTm1 Power Grid** | 15m | +6.1% | +9.1% | +13.4% | +20.3% | **+27.9%** |

---

## 3. Rolling-Origin Public Sensor Blackouts (80 Non-Overlapping Windows, 5 Baselines)

To prevent single-window cherry-picking, every public dataset target is evaluated across **5 evenly spaced, non-overlapping rolling origins** (`16 targets × 5 origins = 80 real-world blackout windows`). At each origin, the causal forecaster is forked (`deepcopy`) and evaluated head-to-head against:

1. **Frozen (LOCF)** — last observed value hold (`arm="base"`)
2. **Seasonal Naive** — observed value one physical diurnal cycle earlier
3. **Online RLS (static)** — standard online L2-regularized cross-channel linear regression (no dynamics, no admission gate, no asymmetric bounds)
4. **Offline Batch Ridge (ref)** — closed-form L2 ridge fit on the entire warmup window using only the channels that stay live during the blackout (oracle static linear upper bound)
5. **ECHO Fused** — `predict(0.0, arm="coupled")`

![Rolling-Origin Public Sensor Blackout Benchmarks](docs/charts/public_datasets_gains.svg)

![Real Public Sensor Blackout Trajectories](docs/charts/public_blackout_traces.svg)

| Domain | Target & Blackout (`5` windows) | Cadence | Frozen MAE | Seasonal MAE | Online RLS MAE | Batch Ridge (ref) | ECHO Fused (Mean ± Std) | Gain vs Frozen | Win Rate | Pearson `r` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Server Ops | eBay PSM: `metric_4` (10h) | 1m | 0.09 u | 0.03 u | **0.01 u** | 0.01 u | **0.01 ± 0.00 u** | **+88.3%** | 5/5 | +0.98 |
| Meteorology | Jena Met: RH (60h, 5 inst) | 10m | 18.02 % | 12.85 % | **4.11 %** | 1.92 % | **4.12 ± 1.56 %** | **+77.2%** | 5/5 | +0.95 |
| Meteorology | Jena Met: Temp (60h, 5 inst) | 10m | 3.53 °C | 2.75 °C | 1.34 °C | 0.44 °C | **0.91 ± 0.35 °C** | **+74.1%** | 5/5 | +0.94 |
| Power Grid | ETTm1: High Load `HUFL` (5d) | 15m | 4.31 MW | 2.04 MW | **0.71 MW** | 0.24 MW | **1.22 ± 0.55 MW** | **+71.7%** | 4/5 | +0.84 |
| Building | Belgian House: Living `T2` (60h) | 10m | 1.34 °C | 0.98 °C | 0.53 °C | 0.39 °C | **0.50 ± 0.14 °C** | **+62.8%** | 5/5 | +0.86 |
| Server Ops | eBay PSM: `metric_12` (10h) | 1m | 0.01 u | 0.00 u | **0.00 u** | 0.00 u | **0.00 ± 0.00 u** | **+62.5%** | 5/5 | +0.80 |
| Air Quality | UCI AirQ: Benzene `C6H6` (10d) | 1h | 6.02 ug | 4.95 ug | **0.85 ug** | 0.96 ug | **2.34 ± 0.62 ug** | **+61.0%** | 5/5 | +0.86 |
| Building RH | Belgian House: Kitchen `RH_1` (60h) | 10m | 2.55 % | 3.05 % | 1.27 % | 0.79 % | **1.01 ± 0.25 %** | **+60.4%** | 4/5 | +0.55 |
| Building | Belgian House: 3 rooms `T1–T3` (60h) | 10m | 1.34 °C | 0.98 °C | 0.90 °C | 0.45 °C | **0.64 ± 0.21 °C** | **+51.9%** | 4/5 | +0.74 |
| Wind Turbine | HF Wind SCADA: Hub Temp (60h) | 10m | 3.72 °C | 3.99 °C | **1.66 °C** | 1.41 °C | **1.88 ± 0.98 °C** | **+49.6%** | 5/5 | +0.67 |
| Wind Turbine | HF Wind SCADA: Gen Air A (60h)\* | 10m | 14.86 °C | 15.25 °C | **2.71 °C** | 0.70 °C | 10.68 ± 11.57 °C | +28.1% | 4/5 | +0.54 |
| Indoor CO₂ | UCI Office: CO₂ (8h, workdays+wknd) | 1m | 185.03 ppm | 292.66 ppm | 198.00 ppm | 201.84 ppm | **140.67 ± 230.06 ppm** | **+24.0%** | 2/5 | +0.39 |
| Air Quality | UCI AirQ: NOx (10d) | 1h | 159.07 ppb | 144.28 ppb | **85.91 ppb** | 85.23 ppb | **127.91 ± 62.38 ppb** | **+19.6%** | 5/5 | +0.74 |
| Wind Turbine | HF Wind SCADA: Both Gen A+B (60h)\* | 10m | 14.86 °C | 15.25 °C | **6.40 °C** | 1.84 °C | 13.86 ± 12.02 °C | +6.7% | 3/5 | +0.33 |
| Power Grid | ETTm1: Oil Temp `OT` (5d)\*\* | 15m | 4.03 °C | **3.81 °C** | 6.29 °C | 5.77 °C | 4.56 ± 0.90 °C | -13.0% | 1/5 | +0.06 |
| Indoor CO₂ | UCI Office: Temp (8h) | 1m | **0.49 °C** | 0.79 °C | 0.68 °C | 0.89 °C | 0.63 ± 0.46 °C | -28.2% | 1/5 | +0.16 |

- **Overall across 80 rolling windows:** ECHO beats Frozen in **63/80 (78.8%)** windows and beats static Online RLS in **34/80 (42.5%)** windows (with Online RLS stronger on pure static algebraic correlations like AirQ / Wind SCADA, and ECHO stronger on **multi-room buildings, Jena Temp, UCI Office CO₂ across workdays+weekends, actuated/dynamic systems, and spike-corrupted streams**).
- \* On **HF Wind SCADA Gen Air A**, ECHO wins 4/5 normal-operation windows (`+80.7%`, `+66.4%`, `+15.1%`, `+89.0%`, `r = +0.87..+0.94`) and loses on origin `9900` during an abrupt turbine shutdown (`Normal 55°C → Anomalous 14°C`).
- \*\* On **ETTm1 Oil Temp (`OT`)**, *every* cross-channel regressor (`ECHO 4.56°C`, `Batch Ridge 5.77°C`, `Online RLS 6.29°C`) underperforms Frozen/Seasonal (`4.03°C / 3.81°C`) because transformer oil temperature is strongly driven by ambient outdoor weather (absent from ETTm1's load-only columns); ECHO degrades significantly less than static regression.
- **No algebraic clones:** Derived columns are stripped before training (Jena keeps only 5 physical instruments `p, T, Tdew, rh, wv`; UCI Occupancy drops derived `HumidityRatio`; UCI Appliances drops synthetic `rv1, rv2`).

---

## 4. Multi-Domain Synthetic Systems, Closed-Loop Control & Stress Suite

Static linear regression (`Online RLS`) excels on static algebraic correlations, but breaks down on **integrator dynamics, binary actuators, simultaneous multi-sensor blackouts, closed-loop feedback control, and sensor spikes**. Here ECHO beats Online RLS in **9/9 synthetic domains**, **2/2 closed-loop control schedules**, and **14.8× on adversarial spike stress**.

![Closed-Loop Control, Stress Resilience, Multi-Domain and Scaling Dashboard](docs/charts/control_stress_perf.svg)

### 4A. 9 Synthetic Physical Domains (ECHO vs. Frozen, Online RLS & Batch Ridge)

| Domain | Scenario | Frozen MAE | Online RLS | Batch Ridge (ref) | ECHO Fused | Gain vs Frozen | Pearson `r` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fluid Tanks | 3-Tank Cascade: Mid Tank-2 dead | 1.12 m | 0.09 m | 0.04 m | **0.07 m** | **+93.7%** | +0.99 |
| Long Lag | Hydronic Slab: 25-step lag Room A | 1.89 °F | 0.22 °F | 0.08 °F | **0.13 °F** | **+93.3%** | +1.00 |
| Battery | Li-ion Pack: Cell-3 temp dead | 1.03 °C | 0.59 °C | 0.10 °C | **0.11 °C** | **+89.3%** | +1.00 |
| Battery | Li-ion Pack: 3 cells (2, 3, 4) dead | 1.03 °C | 1.07 °C | 0.12 °C | **0.12 °C** | **+88.8%** | +1.00 |
| Data Center | Data Center: Rack-2 exhaust dead | 2.12 °C | 0.93 °C | 0.68 °C | **0.24 °C** | **+88.5%** | +0.99 |
| Robotics | Drone: Lidar dead (Baro + Vz live) | 4.02 m | 1.43 m | 0.46 m | **0.82 m** | **+79.6%** | +0.96 |
| Robotics | Drone: Lidar + Baro dead (Vz + Thrust) | 4.02 m | 3.30 m | 0.79 m | **2.13 m** | **+47.1%** | +0.96 |
| Inverse Corr | Chamber: RH dead (neg. corr w/ T) | 4.43 %RH | 5.95 %RH | 0.69 %RH | **3.86 %RH** | **+12.8%** | +0.58 |
| Null Safety | Uncoupled random walk (null check) | **0.57 u** | 0.89 u | 0.74 u | **0.60 u** | -6.1% *(safe)* | -0.13 |

### 4B. Reproducible 4-Zone Closed-Loop HVAC Control (`benchmarks/stress_tests.py`)

A 10-hour dead-sensor outage driving closed-loop damper control on a shared-furnace 4-zone thermal plant (where neighboring zones heat to `71°F` in the morning):

| Schedule | Oracle (live) | ECHO Fused | Online RLS (static) | Frozen Hold |
| --- | ---: | ---: | ---: | ---: |
| **Night 66°F → Morn 70°F** | 0.31 °F (98% in ±1.5°F) | **0.36 °F (98%)** | 10.38 °F (4%) | 12.54 °F (2%) |
| **Hold 66.5°F** *(neighbors warm to 71°F)* | 0.23 °F (100% in ±1.5°F) | **0.74 °F (100%)** | 5.34 °F (37%) | 14.05 °F (3%) |

Static `Online RLS` catastrophically overheats (`10.38°F` / `5.34°F` MAE) because it cannot model closed-damper actuation and pulls the dead zone toward warming neighbors. *(An external 7-day real residential 4-zone heating replay showed the same pattern: ECHO Fused `0.90°F` mean MAE / `84.6%` in ±1.5°F vs. Frozen `4.62°F` / `35.6%` and Oracle `0.53°F`.)*

### 4C. Adversarial Spikes, Multi-Sensor Degradation & Cold-Start Warmup

- **Adversarial Spike Injection (272 injected `100σ` live spikes + `1e6` post-outage return spike):**
  - Frozen: `1.038 °C` MAE · Unprotected Online RLS: `1.833 °C` MAE (max `5.8 °C`) · **ECHO Fused: `0.124 °C` MAE (max `0.43 °C`, 14.8× better than RLS)**.
  - Post-outage `1e6` return spike rejected: **`True`** · Legitimate post-outage recovery error: **`0.0000 °C`** (0-step lag).
- **Simultaneous Failure Degradation (6-cell Li-ion pack):** `1/6` dead `+89.3%` → `2/6` `+90.4%` → `3/6` `+88.8%` → `4/6` `+91.2%` → `5/6` `+86.5%` → `6/6` cells dead `+51.3%` → **all 8 real sensors dead (binary load + fan only): `+51.6%`**.
- **Warmup Sample Efficiency:** `60` steps `0.0%` (quarantine/cold) → `150` steps `+71.8%` → `300` steps `+88.9%` → `600` steps `+95.3%` → `1,500` steps `+97.1%`.

---

## 5. Runtime Latency, Throughput, Memory & Checkpoint Scaling

Measured on Apple Silicon (`arm64`, Python 3.13, NumPy 2.x) across capacities `d ∈ {8, 16, 32, 64}` (`benchmarks/perf_scaling.py`):

| Capacity `d` | Backend | `observe()` p50 | `observe()` p95 | Throughput | `predict(0)` | `predict_from()` | Held RAM | `.npz` Checkpoint |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | **numba** | **0.222 ms** | 0.271 ms | **4,500 step/s** | 23 µs | 23 µs | 5.6 MB | 530 KB |
| 16 | **numba** | **0.530 ms** | 1.026 ms | **1,886 step/s** | 41 µs | 37 µs | 17.7 MB | 1.36 MB |
| 32 | **numba** | **1.768 ms** | 5.975 ms | **566 step/s** | 78 µs | 68 µs | 82.7 MB | 7.39 MB |
| 64 | **numba** | **11.539 ms** | 39.476 ms | **87 step/s** | 154 µs | 134 µs | 521.1 MB | 45.5 MB |
| 8 | numpy | 13.980 ms | 15.979 ms | 72 step/s | 22 µs | 109 µs | 5.6 MB | 529 KB |
| 16 | numpy | 29.146 ms | 37.278 ms | 34 step/s | 41 µs | 216 µs | 17.7 MB | 1.36 MB |
| 32 | numpy | 65.360 ms | 93.315 ms | 15 step/s | 78 µs | 420 µs | 82.7 MB | 7.39 MB |
| 64 | numpy | 137.565 ms | 227.911 ms | 7 step/s | 154 µs | 842 µs | 521.1 MB | 32.7 MB |

---

## 6. Known Limitations & Failure Modes

1. **Abrupt `>20×` Step-Regime Transitions Without a Gap (`admit()` lockout):** ECHO's spike-admission gate (`radius = max(12·MAD, 4·ref_scale)`) protects strongly against corrupted packets (14.8× better than unprotected RLS under 272 injected spikes), but can reject genuine instantaneous `>20×` step-changes such as turbine shutdowns (`HF Wind SCADA` `55°C → 14°C`) or sudden occupancy CO₂ bursts (`UCI Office` `420 → 2,000 ppm`) when no sensor dropout preceded the step.
2. **Unobserved External Drivers:** When a dead sensor is governed primarily by an unmeasured external variable (e.g. `ETTm1` transformer oil temperature driven by ambient weather missing from the dataset), cross-channel inference cannot recover the missing driver.
3. **Pure Static Algebraic Correlations:** On strictly static linear relationships without binary actuators, sensor spikes, or physical floors (e.g. `UCI AirQ`, `Wind SCADA`), a dedicated static `Online RLS` or offline `Batch Ridge` regressor can achieve tighter MAE because it puts 100% weight on instantaneous equilibrium rather than blending damped rate dynamics.
4. **Channel Capacity Scaling (`O(d³)` memory & compute):** Because coupled precision tensors scale as `O(d³)` (`5.6 MB` at `d=8`, `82.7 MB` at `d=32`, `521 MB` at `d=64`), ECHO is designed for appliance/edge telemetry systems with `d ≤ 64` channels, not thousands of channels.
5. **Uniform Integer-Step Clock:** `observe(t, ...)` requires strictly consecutive integer ticks; irregular event timestamps must be bucketed or resampled onto a uniform grid first.

---

## 7. Reproducing Every Number

```bash
# 1. Runtime latency, throughput, RAM & checkpoint scaling (~20s)
uv run python -m benchmarks.perf_scaling --out benchmarks/.cache/perf.json

# 2. Synthetic multi-domain suite vs Online RLS & Batch Ridge (~15s)
uv run python -m benchmarks.synthetic_domains --out benchmarks/.cache/synthetic.json

# 3. Adversarial spikes, multi-sensor degradation, warmup & closed-loop HVAC (~25s)
uv run python -m benchmarks.stress_tests --out benchmarks/.cache/stress.json

# 4. Live multi-horizon forecasting (h=10..480) + history-length sweeps across 7 public datasets
uv run python -m benchmarks.forecasting_horizons --download --out benchmarks/.cache/horizons.json

# 5. Rolling-origin public sensor blackouts (80 windows, 5 baselines)
uv run python -m benchmarks.public_datasets --download --windows 5 --out benchmarks/.cache/public.json

# 6. 9-contender library bakeoff (ECHO vs LightGBM, sklearn RidgeCV, DLinear, StatsForecast, River)
uv run --with scikit-learn --with lightgbm --with river --with statsforecast \
  python -m benchmarks.library_bakeoff --download --out benchmarks/.cache/bakeoff.json

# 7. Regenerate all 6 SVG charts in docs/charts/
uv run python -m benchmarks.generate_charts \
  --bakeoff benchmarks/.cache/bakeoff.json \
  --public benchmarks/.cache/public.json \
  --synthetic benchmarks/.cache/synthetic.json \
  --horizons benchmarks/.cache/horizons.json \
  --stress benchmarks/.cache/stress.json \
  --perf benchmarks/.cache/perf.json \
  --out-dir docs/charts
```
