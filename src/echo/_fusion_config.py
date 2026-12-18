"""Numerical constants and schema dimensions shared by both Python backends."""

ROLE_STATE: int = 0
"""Endogenous physical state variable (default for ``kind="real"``)."""
ROLE_CONTROL: int = 1
"""Exogenous actuated control input (default for ``kind="binary"``)."""
ROLE_EXOGENOUS: int = 2
"""External driving input observed independently of system controls."""
ROLE_SINK: int = 3
"""Downstream output channel driven by other channels without feeding back into state."""
ROLES: tuple[str, ...] = ("state", "control", "exogenous", "sink")
"""Canonical causal channel role names, indexed by ``ROLE_*`` constants."""

AR_LAGS = (1, 2, 3, 5, 10, 20, 40, 60)
AR_FEATURES = 1 + len(AR_LAGS)  # 9 features: bias + fine local lags
AR_HALF_LIFE = 2880.0  # 2-day forgetting for fast local AR-RLS
S_FEATURES = 18  # 15 original seasonal/analog features + 3 short lags (3, 5, 20)

SEASONAL_CYCLES = 7  # past cycles contributing to the phase median
ANALOG_DISTANCE_CAP = 4.0  # maximum normalized contribution of one level or shape difference

# Admission limits for real-valued reports, in observed or normalized units.
CONTROL_SWITCH_FLOOR = 1e-6
CONTROL_SWITCH_FRACTION = 0.05
REFERENCE_SCALE_FLOOR = 0.1
REFERENCE_SCALE_FRACTION = 0.05
REFERENCE_MAD_GAIN = 1.5
NO_SCALE_THRESHOLD = 1e-9
NO_SCALE_REJECTION_FLOOR = 500.0
NO_SCALE_REJECTION_GAIN = 1000.0
REJECTION_DATA_GAIN = 30.0
REJECTION_REFERENCE_GAIN = 40.0
REJECTION_MAD_GAIN = 60.0
REJECTION_SPEED_GAIN = 100.0
RAMP_STEP_GAIN = 1.35
RAMP_CLIP_GAIN = 1.5

# Temperature and logit bounds for the coupled versus base forecast blend.
BLEND_RISK_FRACTION = 0.1
BLEND_SCALE_FRACTION = 0.001
BLEND_TEMPERATURE_FLOOR = 1e-9
BLEND_LOGIT_LIMIT = 30.0

NPOOL = 22
"""Cross-channel summaries in the pooled context."""
SHRINK_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.15)
"""Interior shrinkage grid evaluated by the online fast-MAE gate (clamped at 1.0)."""
FULL_GAIN_INDEX = len(SHRINK_GRID) - 2  # unit gain followed by one extrapolated gain
CPL_PREC_INIT = 0.1
"""Initial coupled RLS precision diagonal (ridge = 10.0 for regularized cross-channel fit)."""

PRECISION_DIAGONAL_CAP = 1000.0
RING_SPAN = 16
BIN_LAG_HI = 12  # oldest control sample in the lagged feature

MIN_DAMP = 0.002  # minimum self-damping per observation step
MAX_EPI_DAMP = 0.5  # cap on epistemic uncertainty damping per step
RATE_RIDGE = 20.0
SHADOW_HORIZON = 30  # observation steps per short shadow blackout
RELATIVE_SCALE_FLOOR = 1e-9  # minimum denominator for relative rollout changes
CTRL_PRIOR_BUDGET = 2.0 / RATE_RIDGE  # one control's level and lag priors together
EPI_NOVELTY_FLOOR = 0.13  # per-feature control novelty q/(p0*|phi|^2) treated as visited
CTRL_CAP_GAIN = 5.0  # rate-cap multiple of summed control gains
CTRL_NOVELTY_GAIN = 3.0  # novel-control tolerance: prior-gain multiples per unit novelty excess
CTRL_NOVELTY_HOLD = 0.04  # novelty excess above which the disturbance reference stops adapting
EXO_EXPAND_GAIN = 1.0  # expanding exogenous dynamic-range tolerance multiplier on step-speed scale
EXO_EXPAND_GATE = 0.30  # velocity gate above which expanding exogenous scale defers RLS features

VEL_LAG = 10
BIN_LAG_LO = 4
EQ_RIDGE = 5.0
RATE_HALF_LIFE = 4320.0  # 3-day forgetting for rate dynamics
EQ_HALF_LIFE = 10080.0  # 7-day forgetting for cross-channel level equilibrium
EQ_PULL = 0.006  # baseline equilibrium restoring pull during silence (~167-step tau)
EQ_PULL_MAX = 0.35  # upper cap on adaptive equilibrium pull for actuated/dynamic channels
STATIC_PULL_MAX = 0.92  # upper cap for proven unactuated algebraic channel arrays
ACT_GUARD = 0.04  # control-weight share above which static override is fully throttled
REF_STEP_FRAC = 0.006  # reference 1-min step fraction of observed range
SKILL_BOOST_LO = 0.78  # eq skill threshold above which equilibrium pull accelerates
MAX_RATE_SCALE = 0.15  # baseline cap |dx/dt| <= 0.15 * scale per step
MAX_RATE_CAP = 50.0  # hard ceiling on adaptive normalized rate cap
EQ_LIN_CAP = 200.0 / 3.0  # linear equilibrium feature/target saturation cap
SPEED_ALPHA = 0.02  # EWMA rate for per-step normalized movement speed
MEAN_ALPHA = 0.002  # slow EWMA rate (~500-step window) for local eq_mad and boundary skew
EQ_STAT_ALPHA = 0.02  # EWMA rate for out-of-sample equilibrium skill tracking
POS_LO_TIGHT = 0.22  # mean-position threshold for tight physical lower floor
POS_HI_TIGHT = 0.78  # mean-position threshold for tight physical upper ceiling
POS_BLEND_SPAN = 0.18  # smooth transition width from tight boundary to full headroom
MIN_BOUND_MULT = 0.02  # floor/ceiling margin multiplier when distribution hugs a boundary
WARM_LABELS = 60  # minimum observations before propagating a silent channel
FRESH_AGE = 90  # max age (min) for another real channel to count as fresh
MAX_TRAIN_DT = 60  # max gap (min) used to train the rate head
EQ_STRIDE = 5  # train equilibrium head every 5 minutes on fresh reports
SHADOW_WARM = 60  # minimum scored shadow ticks before activating predictability shrinkage
SHADOW_ALPHA = 0.005  # EWMA rate for online shadow blackout vs Frozen MAE
SHADOW_FULL_SKILL = 0.20  # shadow gain vs Frozen above which full propagation trust applies
SHADOW_AGES: tuple[int, ...] = (5, 15, 45, 135)
"""Ages of the single-channel shadow-blackout error checkpoints behind ``Rollout.uncertainty``.

Each channel's shadow is blacked out alone while every other channel keeps its
live observations, so these errors do not measure joint open-loop error.
"""
SHADOW_MIN_AGE = SHADOW_AGES[0]  # first scored age of the short shadow
SHADOW_AGE_COUNT = len(SHADOW_AGES)
SHADOW_LONG_HORIZON = SHADOW_AGES[-1]
# Exact 1-step Gaussian white-noise std multiplier from short-shadow MAE averaged over
# ages SHADOW_MIN_AGE..SHADOW_HORIZON: sqrt(pi / 2) / mean(sqrt(h) for h in 5..30).
SHADOW_SIGMA_SCALE = 0.3076007108219787
SHADOW_AGE_ALPHA = 0.05  # EWMA rate for multi-age observational shadow MAE

DIST_P_STAY_ON = 0.95  # sticky Markov P(z_t=1 | z_{t-1}=1)
DIST_P_ONSET = 0.02  # sticky Markov P(z_t=1 | z_{t-1}=0)
DIST_SCALE_SPEED_FRACTION = 0.25
DIST_SCALE_CTRL_FRACTION = 0.08  # resting model-error floor as fraction of max control gain
DIST_SCALE_FLOOR = 1e-4  # normalized innovation scale
DIST_SCALE_ALPHA = 0.015  # slow EWMA rate for normal-regime innovation scale
DIST_SCALE_CLIP = 4.5  # innovation clip (in sigma0) when updating dist_scale
DIST_DRIFT_ALPHA = 0.25  # EWMA rate for inferred unmodeled drift during disturbance
DIST_DRIFT_DECAY = 0.80  # decay rate for inferred drift when returning to normal
DIST_ROLLOUT_MIN_PROB = 0.25  # minimum posterior before propagating drift into rollouts
DIST_GATE_LO = 0.50  # disturbance posterior below which learning weight is 1.0
DIST_GATE_HI = 0.85  # disturbance posterior at/above which learning weight is 0.0
DIST_GATE_WIDTH = DIST_GATE_HI - DIST_GATE_LO
DIST_ACTIVE = 0.5  # posterior class boundary for the disturbance filter
DIST_DRIFT_MIN_PROB = 0.15  # start adapting the drift estimate
DIST_REVISIT_MIN_PROB = 0.10  # retain drift during a return to a previous sample
DIST_LLR_ONSET = 1.75  # maximum log-likelihood gain at onset
DIST_LLR_ACTIVE = 3.5  # maximum gain during an established disturbance
DIST_LLR_MIN = -4.0  # lower log-likelihood bound
DIST_LOGIT_LIMIT = 40.0  # bound the posterior log odds before exponentiation
DIST_CTRL_NOVELTY = 0.60  # control-transition Rayleigh novelty floor (share of unvisited prior)
DIST_CTRL_VIS_GAIN = 0.45  # onset epistemic speed multiplier for visited control transitions
DIST_CTRL_EPI_GAIN = 1.25  # onset epistemic cap multiplier for genuinely novel control steps
DIST_PRED_RATE_TOL = 0.25  # relative tolerance on predicted rate magnitude
DIST_CUSUM_SLACK = 0.89  # signed CUSUM deadzone in units of sigma0 (MAD)
DIST_CUSUM_Z_CAP = 3.0  # per-tick standardized innovation clamp for CUSUM
DIST_CUSUM_ALARM = 10.0  # signed CUSUM alarm threshold
DIST_CUSUM_CAP = 12.0  # signed CUSUM saturation ceiling for fast post-drift recovery
DIST_BIAS_ALPHA = 0.006  # slow EWMA rate (~115-tick half-life) of the CUSUM innovation reference
DIST_BIAS_CLIP = 3.0  # innovation clip (in sigma0) when updating the CUSUM reference
DIST_FLAT_MIN_EQ_SKILL = 0.55  # minimum peer-equilibrium skill to flag a flatlined sensor
DIST_FLAT_EQ_MULT = 3.5  # equilibrium-MAE multiple required for flatline disagreement
DIST_FLAT_SPAN_FRAC = 0.12  # observed-span floor for flatline disagreement
