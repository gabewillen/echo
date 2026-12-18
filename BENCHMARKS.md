# ECHO Benchmarks

The public-data benchmarks evaluate `echo.CoupledForecaster` without pretraining
or per-dataset tuning. The synthetic scenarios also test explicit channel roles,
actuator limits and known external inputs. The [benchmark scripts](benchmarks/)
specify their datasets, seeds and scoring windows. Runtime depends on hardware,
the Python environment and system load. Each suite reports a snapshot.
Sections 3 and 4C use the December 11, 2026 public-data and stress runs.
The other suites and the combined control dashboard are separate snapshots
and may give different values from a rerun of the current package.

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
| **ECHO Coupled (`echo`)** | **Online (all `d` ch)** | **+31.8%** | **+36.8%** | **+43.4%** | **+26.4%** | **+37.8%** | **+30.4%** | **+34.5%** |
| **ECHO Base (`echo`)** | **Online (per-ch)** | +30.8% | +35.7% | +43.3% | +26.1% | +38.6% | +32.1% | **+34.4%** |
| **LightGBM** (`lightgbm`) | Batch GBDT (1 ch) | +20.5% | +34.6% | +39.5% | +20.9% | +20.5% | +11.0% | +24.5% |
| **DLinear** (`AAAI 2023`) | Batch Linear (1 ch) | +21.8% | +26.9% | +33.9% | +19.6% | +22.4% | +14.2% | +23.1% |
| **scikit-learn `RidgeCV`** | Batch Linear (1 ch) | +5.5% | +32.4% | +36.9% | +22.8% | +16.3% | +13.8% | +21.3% |
| **Nixtla `StatsForecast` Theta** | Rolling Stat (1 ch) | +22.5% | +30.8% | +33.2% | +14.8% | +13.3% | -0.2% | +19.1% |
| **Seasonal Naive** | Diurnal Baseline | -57.2% | +4.4% | +30.3% | +24.6% | +47.3% | +44.1% | +15.6% |
| **`River` `HoltWinters`** | Online ES (1 ch) | -28.3% | -10.4% | -5.5% | -42.7% | -69.9% | -198.0% | -59.2% |

### Per-Target Bakeoff Breakdown (Mean MAE Reduction vs. Persistence Across `h = 10..480`)

| Target | Cadence | ECHO Coupled | LightGBM | DLinear | sklearn Ridge | StatsForecast Theta | River HW | Seasonal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Belgian House: Temp T2** | 10m | **+42.2%** | +21.3% | +33.5% | +9.7% | +30.7% | +5.6% | +19.6% |
| **ETTm1: High Load `HUFL`** | 15m | **+41.7%** | +23.4% | +28.8% | +16.0% | +35.2% | -23.3% | +28.0% |
| **Jena Weather: RH** (5 inst) | 10m | +36.2% | +32.0% | +28.6% | **+36.6%** | +22.7% | -55.4% | +2.5% |
| **UCI AirQ: Benzene `C6H6`** | 1h | +35.9% | +30.4% | +32.7% | +23.9% | +11.1% | +5.2% | **+44.1%** |
| **eBay PSM: `metric_4`** | 1m | **+31.8%** | +27.2% | +4.4% | +18.8% | -6.7% | +4.7% | +4.8% |
| **Jena Weather: Temp** (5 inst) | 10m | **+30.9%** | +23.5% | +22.9% | +24.3% | +19.2% | -19.6% | +6.1% |
| **ETTm1: Oil Temp `OT`** | 15m | **+22.5%** | +13.9% | +10.9% | +19.6% | +21.2% | -331.3% | +4.0% |

> **Why ECHO leads overall:** ECHO Coupled beats **every learned rival (`LightGBM`, `DLinear`, `RidgeCV`, `StatsForecast Theta`, `River`) at every single horizon (`h=10, 20, 40, 120, 240, 480`)** — sweeping `LightGBM` 7/7, `DLinear` 7/7, `StatsForecast Theta` 7/7, and `River` 7/7 for a **`+34.5%` grand average** (`+10.0 pp` ahead of LightGBM `+24.5%`, `+11.4 pp` ahead of DLinear `+23.1%`, `+13.2 pp` ahead of RidgeCV `+21.3%`, `+15.4 pp` ahead of Theta `+19.1%`). Online dominant-period discovery (`detect_period`), compact `O(d)` multi-scale EWMA momentum features, span-adaptive coupled budgets, and horizon-floored sampling decay adapt automatically across `15m`, `10m`, `1h`, and `1m` cadences with zero configuration, while training **all `d` channels simultaneously** in one streaming pass (`0.24–1.97 ms/tick`).

---

## 2. Per-Dataset Horizon Sweep (`h = 10..480`) & Online History-Length Curve

Unmasked live forecasting across all **7 real public multi-sensor datasets** (including abrupt step-regime streams `UCI Office CO₂` and `HF Wind SCADA`), sweeping both horizon length and cumulative online history (`500 → 11,500` steps, zero pretraining):

![Per-Dataset Horizon Sweep and Online History-Length Learning Curve](docs/charts/forecasting_horizons.svg)

### Horizon-Length Sweep (MAE Reduction vs. Raw Persistence, %)

| Dataset | Cadence | Seasonal Naive | Online AR-RLS | ECHO Base | ECHO Coupled (Mean) | `h=10` | `h=40` | `h=120` | `h=480` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **eBay PSM** (`metric_4, 12`) | 1m | +16.8% | +2.5% | +38.8% | **+39.1%** | +14.8% | +25.3% | +43.9% | **+72.5%** |
| **Belgian House** (`T1–T3`) | 10m | +0.8% | +17.1% | +36.0% | **+35.7%** | +37.0% | +44.8% | +25.9% | +30.7% |
| **Jena Weather** (`T, RH`, 5 inst) | 10m | +2.8% | +13.5% | +34.3% | **+34.4%** | +22.3% | +42.2% | +28.0% | **+43.3%** |
| **ETTm1 Power Grid** (`OT, HUFL`) | 15m | +15.3% | +9.4% | +32.6% | **+31.9%** | +30.6% | +44.3% | +30.4% | +8.0% |
| **UCI Air Quality** (`C6H6, NOx`) | 1h | **+24.4%** | +16.0% | +24.1% | +22.8% | +23.4% | +31.6% | +15.2% | +11.4% |
| **UCI Office** (`Temp, CO2`) | 1m | -578.6% | **+15.1%** | +1.5% | +7.6% | +29.1% | +16.2% | -9.3% | -4.2% |
| **HF Wind SCADA** (`GenA, Hub`) | 10m | -124.4% | +1.5% | -1.5% | **+2.0%** | +12.3% | +2.8% | +0.1% | -6.3% |

All **7/7 public datasets are net positive** — and ECHO beats unguarded `Online AR-RLS` on **6/7 datasets** (including `HF Wind SCADA +2.0%` vs. `+1.5%`) — because `admit()` confirms cross-channel corroborated physical shifts in 1–2 ticks (5 ticks when uncorroborated) while keeping isolated or simultaneous 1-tick `100σ` spikes and stuck `1e6` sentinels 100% rejected.

### Online History-Length Learning Curve (Mean 6-Horizon Coupled Gain vs. Persistence)

The last window outperforms the first on all four datasets. Intermediate
windows vary, particularly on Jena Weather.

| Dataset | Cadence | `500–1.5k` steps | `1.5k–3k` steps | `3k–5k` steps | `5k–8k` steps | `8k–11k+` steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **eBay PSM** | 1m | -2.3% | +32.2% | **+39.5%** | +38.8% | +39.3% |
| **Belgian House** | 10m | +6.4% | +9.4% | +24.4% | +33.3% | **+38.6%** |
| **Jena Weather** | 10m | +12.0% | +28.0% | **+44.6%** | +34.9% | +33.9% |
| **ETTm1 Power Grid** | 15m | +6.9% | +17.3% | +28.8% | +30.7% | **+32.9%** |

---

## 3. Rolling-Origin Public Sensor Blackouts

ECHO had lower mean absolute error (MAE) than the frozen reading in
**69/80** windows and online recursive least squares (RLS) in **55/80**.
It improved mean MAE over the frozen reading in **14/16 cases**. The
unweighted mean of the 16 reported gains was **+59.2%**.

The [benchmark](benchmarks/public_datasets.py) uses seven public datasets.
Each case has five non-overlapping windows. Some cases share a target and
time range but hide different sets of channels. At each origin the benchmark
copies the online models after training on the preceding observations. The
hidden channels stay unavailable throughout the window.

ECHO uses the coupled estimate at the current tick. The four baselines
are the frozen reading, the last available pre-window daily cycle, online
RLS and batch ridge regression. Ridge uses the preceding data and only
those predictors that stay available during the blackout.

![Gains and wins against the frozen reading](docs/charts/public_datasets_gains.svg)

![Sampled trajectories from the first origin of four cases](docs/charts/public_blackout_traces.svg)

Errors are means of the five window MAEs in the listed units. The ± value
is the population standard deviation of ECHO's window MAEs. Gain is
`100 × (1 − mean ECHO MAE / mean frozen MAE)`, calculated before rounding.
Wins count windows with strictly lower MAE. Pearson’s `r` is the mean
within-window correlation between ECHO and the hidden target.

| Case | Cadence | Outage | Unit | Frozen | Seasonal | RLS | Ridge | ECHO MAE ± SD | Gain | Wins vs frozen | Wins vs RLS | Pearson `r` |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wind SCADA, generator air A | 10m | 60 h | °C | 14.3700 | 15.2498 | 2.7066 | 0.7032 | 0.7278 ± 0.1215 | +94.9% | 5/5 | 5/5 | +0.986 |
| ETTm1, high load (HUFL) | 15m | 5 d | MW | 4.3057 | 2.0448 | 0.7092 | 0.2355 | 0.2625 ± 0.0209 | +93.9% | 5/5 | 5/5 | +0.989 |
| eBay PSM, metric_4 | 1m | 10 h | u | 0.0857 | 0.0284 | 0.0121 | 0.0062 | 0.0087 ± 0.0016 | +89.9% | 5/5 | 3/5 | +0.983 |
| Jena, relative humidity | 10m | 60 h | %RH | 18.0229 | 12.8463 | 4.1088 | 1.9221 | 1.9691 ± 0.4216 | +89.1% | 5/5 | 5/5 | +0.992 |
| Jena, temperature | 10m | 60 h | °C | 3.5277 | 2.7511 | 1.3355 | 0.4415 | 0.4411 ± 0.0902 | +87.5% | 5/5 | 5/5 | +0.989 |
| UCI Air Quality, benzene | 1h | 10 d | ug | 6.0160 | 4.9460 | 0.8534 | 0.9591 | 1.0338 ± 0.3024 | +82.8% | 5/5 | 2/5 | +0.972 |
| Wind SCADA, generator air A with B also hidden | 10m | 60 h | °C | 14.3700 | 15.2498 | 6.3975 | 1.8394 | 3.1247 ± 1.0601 | +78.3% | 5/5 | 5/5 | +0.926 |
| Belgian house, living room T2 | 10m | 60 h | °C | 1.3375 | 0.9778 | 0.5291 | 0.3872 | 0.4373 ± 0.1365 | +67.3% | 5/5 | 4/5 | +0.895 |
| Belgian house, kitchen RH_1 | 10m | 60 h | %RH | 2.5455 | 3.0495 | 1.2744 | 0.7919 | 0.8671 ± 0.2304 | +65.9% | 5/5 | 4/5 | +0.655 |
| eBay PSM, metric_12 | 1m | 10 h | u | 0.0065 | 0.0048 | 0.0017 | 0.0011 | 0.0025 ± 0.0003 | +62.2% | 5/5 | 0/5 | +0.797 |
| Wind SCADA, hub temperature | 10m | 60 h | °C | 3.7213 | 3.9900 | 1.6630 | 1.4064 | 1.5214 ± 0.1639 | +59.1% | 5/5 | 2/5 | +0.817 |
| Belgian house, T2 with T1 and T3 also hidden | 10m | 60 h | °C | 1.3375 | 0.9778 | 0.8980 | 0.4512 | 0.5945 ± 0.1129 | +55.6% | 5/5 | 3/5 | +0.734 |
| UCI Air Quality, NOx | 1h | 10 d | ppb | 159.0741 | 144.2826 | 85.9146 | 85.2323 | 123.4229 ± 59.1018 | +22.4% | 4/5 | 0/5 | +0.791 |
| UCI Office, CO₂ | 1m | 8 h | ppm | 96.1571 | 292.6649 | 197.9957 | 201.8419 | 77.9440 ± 114.8916 | +18.9% | 2/5 | 5/5 | +0.413 |
| ETTm1, oil temperature (OT) | 15m | 5 d | °C | 4.0321 | 3.8082 | 6.2924 | 5.7747 | 4.2250 ± 1.3774 | -4.8% | 2/5 | 4/5 | +0.079 |
| UCI Office, temperature | 1m | 8 h | °C | 0.4892 | 0.7851 | 0.6787 | 0.8897 | 0.5698 ± 0.5084 | -16.5% | 1/5 | 3/5 | +0.448 |

<details>
<summary>Mean of the five window RMSEs in the same units</summary>

| Case | Frozen | RLS | ECHO |
| --- | ---: | ---: | ---: |
| Wind SCADA, generator air A | 18.3706 | 3.2176 | 0.9855 |
| ETTm1, high load (HUFL) | 5.0240 | 0.8645 | 0.3790 |
| eBay PSM, metric_4 | 0.0980 | 0.0144 | 0.0106 |
| Jena, relative humidity | 21.1901 | 4.8841 | 2.4161 |
| Jena, temperature | 4.3712 | 1.5336 | 0.5756 |
| UCI Air Quality, benzene | 7.7333 | 1.1363 | 1.6825 |
| Wind SCADA, generator air A with B also hidden | 18.3706 | 7.4321 | 4.4576 |
| Belgian house, living room T2 | 1.5655 | 0.6097 | 0.5442 |
| Belgian house, kitchen RH_1 | 3.0327 | 1.5512 | 1.2525 |
| eBay PSM, metric_12 | 0.0081 | 0.0023 | 0.0035 |
| Wind SCADA, hub temperature | 4.7340 | 2.0409 | 1.9459 |
| Belgian house, T2 with T1 and T3 also hidden | 1.5655 | 1.0326 | 0.7451 |
| UCI Air Quality, NOx | 198.4041 | 114.6643 | 161.6346 |
| UCI Office, CO₂ | 115.2155 | 230.7341 | 93.2950 |
| ETTm1, oil temperature (OT) | 4.6522 | 7.0093 | 4.8058 |
| UCI Office, temperature | 0.6476 | 0.7248 | 0.7428 |

</details>

ECHO lost to the frozen reading on average for oil temperature and office
temperature. The office CO₂ case illustrates why the table also reports wins.
ECHO reduced mean error by 18.9% but won just two of the five windows.

---

## 4. Multi-Domain Synthetic Systems, Closed-Loop Control & Stress Suite

In these simulations, ECHO had lower MAE than online RLS in nine synthetic
domains and both closed-loop schedules. Section 4C reports the spike test
separately.

![Closed-Loop Control, Stress Resilience, Multi-Domain and Scaling Dashboard](docs/charts/control_stress_perf.svg)

### 4A. 9 Synthetic Physical Domains (ECHO vs. Frozen, Online RLS & Batch Ridge)

| Domain | Scenario | Frozen MAE | Online RLS | Batch Ridge (ref) | ECHO Fused | Gain vs Frozen | Pearson `r` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fluid Tanks | 3-Tank Cascade: Mid Tank-2 dead | 1.12 m | 0.09 m | 0.04 m | **0.03 m** | **+97.0%** | +1.00 |
| Long Lag | Hydronic Slab: 25-step lag Room A | 1.89 °F | 0.22 °F | 0.08 °F | **0.13 °F** | **+92.9%** | +1.00 |
| Robotics | Drone: Lidar dead (Baro + Vz live) | 4.02 m | 1.43 m | 0.46 m | **0.34 m** | **+91.5%** | +1.00 |
| Data Center | Data Center: Rack-2 exhaust dead | 2.12 °C | 0.93 °C | 0.68 °C | **0.22 °C** | **+89.8%** | +0.99 |
| Battery | Li-ion Pack: Cell-3 temp dead | 1.03 °C | 0.59 °C | 0.10 °C | **0.11 °C** | **+89.3%** | +1.00 |
| Battery | Li-ion Pack: 3 cells (2, 3, 4) dead | 1.03 °C | 1.07 °C | 0.12 °C | **0.12 °C** | **+88.8%** | +1.00 |
| Robotics | Drone: Lidar + Baro dead (Vz + Thrust) | 4.02 m | 3.30 m | 0.79 m | **0.75 m** | **+81.3%** | +0.97 |
| Null Safety | Uncoupled random walk (null check) | 0.57 u | 0.89 u | 0.74 u | **0.44 u** | **+23.2%** *(safe)* | +0.04 |
| Inverse Corr | Chamber: RH dead (neg. corr w/ T) | 4.43 %RH | 5.95 %RH | 0.69 %RH | **4.18 %RH** | **+5.6%** | +0.53 |

### 4B. Reproducible 4-Zone Closed-Loop HVAC Control (`benchmarks/stress_tests.py`)

A 10-hour dead-sensor outage driving closed-loop damper control on a shared-furnace 4-zone thermal plant (where neighboring zones heat to `71°F` in the morning):

| Schedule | Oracle (live) | ECHO Fused | Online RLS (static) | Frozen Hold |
| --- | ---: | ---: | ---: | ---: |
| **Night 66°F → Morn 70°F** | 0.31 °F (98% in ±1.5°F) | **0.35 °F (98%)** | 10.38 °F (4%) | 12.54 °F (2%) |
| **Hold 66.5°F** *(neighbors warm to 71°F)* | 0.23 °F (100% in ±1.5°F) | **0.61 °F (100%)** | 5.34 °F (37%) | 14.05 °F (3%) |

Static `Online RLS` catastrophically overheats (`10.38°F` / `5.34°F` MAE) because it cannot model closed-damper actuation and pulls the dead zone toward warming neighbors. *(An external 7-day real residential 4-zone heating replay showed the same pattern: ECHO Fused `0.82°F` mean MAE / `86.4%` in ±1.5°F vs. Frozen `4.62°F` / `35.6%` and Oracle `0.53°F`.)*

### 4C. Adversarial Spikes, Multi-Sensor Degradation & Cold-Start Warmup

The [stress test](benchmarks/stress_tests.py) injected 272 spikes.
ECHO's MAE was **0.1271 °C**, compared with 1.0379 °C for the frozen reading
and 1.8331 °C for online RLS. RLS had 14.4 times ECHO's error. ECHO rejected
the post-outage spike of `1e6` and recovered on the next valid reading.

| Hidden sensors | 1 cell | 2 cells | 3 cells | 4 cells | 5 cells | 6 cells | All 8 real sensors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gain vs frozen | +89.2% | +90.2% | +88.6% | +90.9% | +86.3% | +51.6% | +76.9% |

| Warmup steps | 60 | 150 | 300 | 600 | 1,500 | 3,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gain vs frozen | 0.0% | +73.7% | +88.7% | +95.3% | +97.1% | +92.3% |

### 4D. Causal roles, 2026-12-11

The synthetic runs in sections 4D and 4E use Python 3.13.0, NumPy 2.5.3 and Numba
0.67.0 on arm64. Each row compares a declared role against the default role
for the channel's type. Lower is better for each metric.

| Scenario and metric | Explicit role | Default role |
| --- | ---: | ---: |
| Downstream setpoint, maximum feedback into state at 120 steps | 0.0000 | 2.1270 |
| External driver, maximum reverse feedback at 120 steps | 0.0000 | 1.1564 |
| External driver, conditioned rollout MAE at 120 steps | 2.6990 | 2.6107 |
| Continuously varying control, counterfactual MAE at 40 steps | 0.2560 | 4.1600 |
| Binary external input, tracking MAE during an outage | 0.4397 | 0.5112 |

The `sink` and `exogenous` assignments removed reverse feedback in these
scenarios. The default role still gave slightly lower conditioned rollout
error for the external driver.

### 4E. Predictive control and disturbance learning, 2026-12-11

After 420 training steps on a 12-channel simulated system, both controllers
start from the same state, with the same noise sequence, three-step minimum
dwell and cooldown, and at most three active controls. The planner receives
25 steps of future targets and external inputs. The reactive controller uses
the current target. Each run covers 120 steps across five state channels.

| Metric | ECHO plan | Reactive controller |
| --- | ---: | ---: |
| Tracking MAE | 1.0957 | 1.0851 |
| Mean overshoot | 0.1647 | 0.1661 |
| Control switches | 65 | 109 |
| Observed upper-bound violations across 600 state samples | 9 | 37 |
| Sum of bound excesses | 1.2955 | 15.7763 |

The planner switched less often and reduced observed violations. Its
tracking MAE was slightly higher. Bounds on simulated trajectories do not
guarantee the corresponding measured states stay within bounds.

The second experiment trains two identical models for 360 steps and adds
an unobserved drift of −0.22 per step for 45 steps. The baseline clears the
detector count, probability and drift before each update through recovery.
**Both models use `include_disturbance=False` for every scored rollout.**
This isolates differences in learned dynamics from direct drift projection.

| Metric | Automatic gating | Detector reset |
| --- | ---: | ---: |
| Relative change in rate weights after 45 disturbed steps | 2.48% | 62.63% |
| Active-event MAE, 15 future steps after the 21st disturbed sample | 1.3017 | 1.0230 |
| Recovery MAE after 20 clean samples, 30 steps for each binary command | 0.3946 | 0.6627 |

Gating preserved the learned weights and improved recovery in this run.
The baseline adapted more to the ongoing drift and had lower error during
the event. Default rollouts can project a constant probability-weighted
drift, so their active-event errors may differ from these measurements.

---

## 5. Runtime Latency, Throughput, Memory & Checkpoint Scaling

### Default array storage, 2026-12-11

These measurements use `CoupledForecaster(capacity=d)` on arm64 with Python
3.13.0 and NumPy 2.5.3. NumPy and Numba use the same number of bytes at
each capacity. `state_bytes` counts model arrays and excludes interpreter
overhead, temporary allocations and compressed checkpoints.

| Capacity | `state_bytes` | MiB | Scale codes, bytes | Issued coupled curves, bytes |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 4,330,200 | 4.13 | 184,704 | 215,488 |
| 16 | 8,629,928 | 8.23 | 369,408 | 430,976 |
| 32 | 18,246,216 | 17.40 | 738,816 | 861,952 |
| 64 | 44,986,760 | 42.90 | 1,477,632 | 1,723,904 |

The totals include both columns on the right. The ensemble forecast
buffers store float32 values and one eight-byte integer per
origin, horizon and slot. The integer packs a separate scale for each arm
so very small and very large values can share a forecast row. With six
default horizons and 481 origins, the scale codes use
`8 × 6 × 481 = 23,088` bytes per allocated slot. The coupled residual
history holds the fused anchor and six final forecast knots in float64,
using `8 × 7 × 481 = 26,936` bytes per slot.

### Scaling benchmark recorded 2026-11-29

The table records the Apple Silicon measurements published in revision
`3e585a9` (`arm64`, Python 3.13, NumPy 2.x).

| Capacity `d` | Backend | `observe()` p50 | `observe()` p95 | Throughput | `predict(0)` | `predict_from()` | Held RAM | `.npz` Checkpoint |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | **numba** | **0.187 ms** | 0.202 ms | **5,343 step/s** | 23 µs | 225 µs | **3.8 MB** | 427 KB |
| 16 | **numba** | **0.367 ms** | 0.392 ms | **2,727 step/s** | 40 µs | 773 µs | **7.5 MB** | 883 KB |
| 32 | **numba** | **0.814 ms** | 0.874 ms | **1,229 step/s** | 79 µs | 2.88 ms | **15.9 MB** | 2.17 MB |
| 64 | **numba** | **2.387 ms** | 2.734 ms | **419 step/s** | 162 µs | 11.4 ms | **39.8 MB** | 8.34 MB |
| 8 | numpy | 13.040 ms | 13.367 ms | 77 step/s | 28 µs | 16.1 ms | **3.8 MB** | 427 KB |
| 16 | numpy | 26.820 ms | 27.632 ms | 37 step/s | 51 µs | 21.7 ms | **7.5 MB** | 883 KB |
| 32 | numpy | 56.696 ms | 59.057 ms | 18 step/s | 90 µs | 34.2 ms | **15.9 MB** | 2.17 MB |
| 64 | numpy | 113.888 ms | 145.533 ms | 9 step/s | 166 µs | 63.3 ms | **39.8 MB** | 6.76 MB |

---

## 6. Known Limitations & Failure Modes

1. **Delayed admission.** A real shift can initially resemble a faulty reading. Without corroboration from other channels, the admission gate can withhold valid measurements. The spike result in section 4C covers the injected pattern only.
2. **Missing predictors.** ETTm1 omits ambient weather. For oil temperature, ECHO averaged 4.2250 °C MAE against 4.0321 °C for the frozen reading (-4.8% gain, 2/5 wins). Seasonal persistence performed best at 3.8082 °C.
3. **Static correlations.** On UCI Air Quality NOx, ECHO improved over the frozen reading by 22.4%, but online RLS had lower MAE in all five windows. RLS averaged 85.9146 ppb and ECHO 123.4229 ppb.
4. **Channel capacity.** Coupled precision is shared per horizon and grows as `O(d²)`. Per-channel fusion precision grows as `O(d³)`. Use `max_capacity` to limit automatic growth.
5. **Uniform Integer-Step Clock:** `observe(t, ...)` requires strictly consecutive integer ticks; irregular event timestamps must be bucketed or resampled onto a uniform grid first.

---

## 7. Running the benchmarks

```bash
# 1. Runtime latency, throughput, RAM & checkpoint scaling (~20s)
uv run python -m benchmarks.perf_scaling --out benchmarks/.cache/perf.json

# 2. Synthetic multi-domain suite vs Online RLS & Batch Ridge (~15s)
uv run python -m benchmarks.synthetic_domains --out benchmarks/.cache/synthetic.json

# 3. Adversarial spikes, multi-sensor degradation, warmup & closed-loop HVAC (~25s)
uv run python -m benchmarks.stress_tests --out benchmarks/.cache/stress.json

# 4. Live multi-horizon forecasting (h=10..480) + history-length sweeps across 7 public datasets
uv run python -m benchmarks.forecasting_horizons --download --out benchmarks/.cache/horizons.json

# 5. Rolling-origin public sensor blackouts (80 windows, 4 baselines)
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

# 8. Synthetic roles, closed-loop control and disturbance learning
uv run --extra numba python -m benchmarks.causal_roles --out benchmarks/.cache/roles.json
uv run --extra numba python -m benchmarks.predictive_control --out benchmarks/.cache/control.json

# 9. Seeded Python checks for forecasts, checkpoints, held inputs and plans
uv run --extra numba python -m benchmarks.stateful_fuzz --seed 4100 --cases 384

# 10. Planner timing and lazy rollout speed on an idle Apple Silicon runner
uv run --extra numba python -m benchmarks.control_latency --backend numba
uv run python -m benchmarks.control_latency --backend numpy
```

The seeded checks compare NumPy and Numba on the same synthetic streams.
Each failure reports the seed, backend and traceback, and the process exits
with a nonzero status. To replay a single seed, use `--seed N --cases 1`.
Use `--backend numpy` to run without Numba.
