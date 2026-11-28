# ECHO Benchmarks

All benchmarks below evaluate `echo.CoupledForecaster` **out of the box** with zero domain hints, zero sensor-name rules, and zero per-dataset hyperparameter tuning. Each run streams raw multi-sensor data through `observe()` and evaluates `predict(0.0, arm="coupled")` (**ECHO Fused**) against `predict(0.0, arm="base")` (**Frozen** last-value hold) during masked sensor blackouts.

---

## 1. Real-World Public Multi-Sensor Datasets (7 Datasets, 16 Blackouts)

Spanning **1-minute, 10-minute, 15-minute, and 1-hour** cadences across power grids, buildings, meteorology, roadside air quality, production server clusters, indoor air quality, and wind turbines.

![Real-World Public Multi-Sensor Blackout Gains](docs/charts/public_datasets_gains.svg)

![Real-World Public Multi-Sensor Blackout Trajectories](docs/charts/public_blackout_traces.svg)

| Domain | Dataset & Blackout | Cadence | Frozen MAE | Fixed-Cadence (`2fb75ea`) | Adaptive (`b629e7d`) | Gain vs Frozen | Pearson `r` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Server Ops | eBay PSM: `metric_4` dead 10h | 1m | 0.118 u | 0.013 (+89.5%) | **0.012 u** | **+89.9%** | +0.99 |
| Power Grid | ETTm1: High Load (`HUFL`) dead 5d | 15m | 9.249 MW | 3.610 (+61.0%) | **1.275 MW** | **+86.2%** | +0.86 |
| Wind Turbine | HF Wind SCADA: Gen Air Temp A dead 60h | 10m | 21.543 °C | 8.255 (+61.7%) | **4.149 °C** | **+80.7%** | +0.94 |
| Building | Belgian House: 3 rooms (`T1,T2,T3`) dead 60h | 10m | 2.152 °C | 0.457 (+78.7%) | **0.476 °C** | **+77.9%** | +0.85 |
| Wind Turbine | HF Wind SCADA: Hub Temp dead 60h | 10m | 3.812 °C | 2.555 (+33.0%) | **0.885 °C** | **+76.8%** | +0.97 |
| Building | Belgian House: Living `T2` dead 60h | 10m | 2.152 °C | 0.602 (+72.0%) | **0.655 °C** | **+69.6%** | +0.86 |
| Air Quality | UCI AirQ: Benzene (`C6H6`) dead 10d | 1h | 3.554 ug | 2.663 (+25.1%) | **1.147 ug** | **+67.7%** | +0.86 |
| Server Ops | eBay PSM: `metric_12` dead 10h | 1m | 0.008 u | 0.003 (+64.9%) | **0.003 u** | **+64.6%** | +0.89 |
| Meteorology | Jena Met: RH dead 60h (5 physical inst) | 10m | 16.878 %RH | 14.813 (+12.2%) | **6.121 %RH** | **+63.7%** | +0.91 |
| Air Quality | UCI AirQ: NOx dead 10d | 1h | 34.076 ppb | 27.899 (+18.1%) | **12.770 ppb** | **+62.5%** | +0.86 |
| Meteorology | Jena Met: Temp dead 60h (5 physical inst) | 10m | 3.622 °C | 3.985 (-10.0%) | **1.454 °C** | **+59.9%** | +0.93 |
| Wind Turbine | HF Wind SCADA: Both Gen Temps A+B dead 60h | 10m | 21.543 °C | 15.122 (+29.8%) | **10.229 °C** | **+52.5%** | +0.92 |
| Indoor CO₂ | UCI Office: Temp dead 16h (`Occ+CO2+Lt`) | 1m | 1.116 °C | 0.910 (+18.5%) | **0.541 °C** | **+51.6%** | +0.95 |
| Power Grid | ETTm1: Oil Temp (`OT`) dead 5d | 15m | 6.301 °C | 4.319 (+31.5%) | **4.423 °C** | **+29.8%** | +0.46 |
| Building RH | Belgian House: Kitchen `RH_1` dead 60h | 10m | 1.440 %RH | 1.001 (+30.5%) | **1.068 %RH** | **+25.8%** | +0.56 |
| Indoor CO₂ | UCI Office: CO₂ dead 16h (empty weekend) | 1m | 19.868 ppm | 152.173 (-665.9%) | **29.479 ppm** | -48.4% *(5.2× lower)* | -0.11 |

> **Physical floor note (UCI Office CO₂):** During the unoccupied 16-hour weekend window, true CO₂ hovered near the outdoor atmospheric floor (`416.5–472.5 ppm`) while the frozen baseline happened to sit at `428.8 ppm`. Before asymmetric floor clamping, negative idle drift drove the estimate to an impossible `280.1 ppm` (`152.2 ppm` MAE). Asymmetric boundary headroom detects the right-skewed floor automatically and holds at `415.2 ppm` (`29.5 ppm` MAE, a 5.2× reduction).
>
> **No algebraic clones:** On Jena Weather, derived columns (`Tpot`, `VPmax`, `VPact`, `VPdef`, `sh`, `H2OC`, `rho`) are dropped so only 5 physically distinct instruments remain (`p`, `T`, `Tdew`, `rh`, `wv`). On UCI Room Occupancy, derived `HumidityRatio` is dropped. On UCI Appliances Energy, synthetic random columns `rv1`/`rv2` are dropped.

---

## 2. Multi-Domain Synthetic Generalization & Null Safety (9 Tests)

Self-contained simulations testing multi-sensor simultaneous blackouts, inverse correlation, 25-step actuator dead time, 2nd-order double-integrator dynamics, and false-coupling rejection.

![Multi-Domain Synthetic Generalization Suite](docs/charts/synthetic_domains.svg)

| Domain | Scenario | Frozen MAE | ECHO Fused MAE | Gain |
| --- | --- | ---: | ---: | ---: |
| Fluid Tanks | 3-Tank Cascade: Mid Tank-2 dead | 1.122 m | **0.071 m** | **+93.7%** |
| Long Lag | Hydronic Slab: 25-step lag Room A | 1.889 °F | **0.126 °F** | **+93.3%** |
| Battery | Li-ion Pack: Cell-3 temp dead | 1.027 °C | **0.110 °C** | **+89.3%** |
| Battery | Li-ion Pack: 3 cells (2, 3, 4) dead | 1.027 °C | **0.116 °C** | **+88.8%** |
| Data Center | Data Center: Rack-2 exhaust dead | 2.120 °C | **0.244 °C** | **+88.5%** |
| Robotics | Drone: Lidar dead (Baro + Vz live) | 4.025 m | **0.823 m** | **+79.6%** |
| Robotics | Drone: Lidar + Baro dead (Vz + Thrust) | 4.025 m | **2.131 m** | **+47.1%** |
| Inverse Corr | Chamber: RH dead (negatively correlated w/ T) | 4.431 %RH | **3.865 %RH** | **+12.8%** |
| Null Safety | Uncoupled random walk (independent of actuators) | 0.569 u | **0.604 u** | -6.1% *(safe)* |

---

## 3. Closed-Loop Multi-Zone Thermal Conditioning (9.6-Hour Sensor Outage)

Evaluated on a real 7-day multi-zone residential heating replay (1-minute telemetry, motorized zone dampers + multi-stage furnace) across **4 zones × 2 setpoint schedules** (`Night 66°F → Morning 70°F` and `Hold 66.5°F`) where a dead zone sensor drives closed-loop damper control:

| Controller | Mean Setpoint MAE (8 runs) | Mean Time within ±1.5°F | Peak Runaway Temp |
| --- | ---: | ---: | ---: |
| Oracle (live sensor) | 0.53 °F | 97% | 70.7 °F |
| **ECHO Fused (`b629e7d`)** | **0.90 °F** | **84.6%** | **71.4 °F** |
| ECHO Fused (`2fb75ea`) | 0.94 °F | 81.9% | 71.2 °F |
| Frozen last-value hold | 4.62 °F | 35.6% | 95.3 °F |

---

## Reproducing the Benchmarks

```bash
# 1. Synthetic multi-domain suite (zero external downloads, ~15s)
uv run python benchmarks/synthetic_domains.py --out benchmarks/.cache/synthetic.json

# 2. All 7 real public multi-sensor datasets (downloads into gitignored benchmarks/.cache/)
uv run python benchmarks/public_datasets.py --download --out benchmarks/.cache/public.json

# 3. Regenerate the SVG charts in docs/charts/
uv run python benchmarks/generate_charts.py \
  --public benchmarks/.cache/public.json \
  --synthetic benchmarks/.cache/synthetic.json \
  --out-dir docs/charts
```
