"""Physical constants, configuration, and state containers for HS348-PhysARX.

Foundation:
    TightHotStorageReservePolicy (`hot_storage348_nov14`) from
    `smart-buildings-hot-storage348-nov14-new.ipynb`.
Enhancements:
    Selected verified physics, geometry, dual-regime boiler ID, exact reward-aligned
    objective, and pure-NumPy efficiency improvements from `physarx_hs`.
"""

from __future__ import annotations

import dataclasses
import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Simulator physical constants (exact match to smart_control/simulator)
# ---------------------------------------------------------------------------
DT_SEC = 300.0
CV_SIDE_M = 0.20
CV_AREA_M2 = 0.04
FLOOR_HEIGHT_M = 3.0
FACE_AREA_M2 = CV_SIDE_M * FLOOR_HEIGHT_M  # 0.60 m^2

AIR_DENSITY = 1.2
AIR_HEAT_CAPACITY = 1006.0
AIR_CAPACITY = AIR_DENSITY * AIR_HEAT_CAPACITY  # 1207.2 J/(m^3 K)

WATER_DENSITY = 1000.0
WATER_HEAT_CAPACITY = 4180.0
CAP_WATER = WATER_DENSITY * WATER_HEAT_CAPACITY  # 4.18e6 J/(m^3 K)
VALVE_KV_M3_PER_HOUR = 0.108
KV_MAX_M3S_PER_SQRT_BAR = VALVE_KV_M3_PER_HOUR / 3600.0  # 3.0e-5 m^3/(s*sqrt(bar))
WATER_VALVE_CAPACITY = CAP_WATER * KV_MAX_M3S_PER_SQRT_BAR  # 125.4 W/(K*sqrt(bar))

DESIGN_PRESSURE = 2000.0
MIN_PRESSURE = 200.0
MIN_DAMPER = 0.10
MAX_RECIRCULATION = 0.70
MAX_DISCHARGE_K = 308.15
FAN_EFF = 0.90
COOLING_COP = 3.5
PUMP_EFF = 0.98
PUMP_PA_OVER_EFF = 1.0e5 / PUMP_EFF  # W / (m^3/s * bar)
AHU_MAX_FLOW_M3S = 20.0
HWS_MAX_DP_BAR = 20.0
SQRT_MAX_DP_BAR = math.sqrt(HWS_MAX_DP_BAR)
WATER_VALVE_CAP_MAX = WATER_VALVE_CAPACITY * SQRT_MAX_DP_BAR  # ~560.8058 W/K

SUPPLY_AIR_MIN_K = 285.0
SUPPLY_AIR_MAX_K = 305.0
WATER_TEMP_MIN_K = 310.0
WATER_TEMP_MAX_K = 350.0

BOILER_DEFAULT_VOLUME_M3 = 1.5
BOILER_C_TANK_JK = CAP_WATER * BOILER_DEFAULT_VOLUME_M3  # 6.27e6 J/K
BOILER_K_TANK_WK = BOILER_C_TANK_JK / DT_SEC  # 20900.0 W/K per 5-min step
BOILER_MAX_STEP_DELTA_K = 2.5
BOILER_UA_LOSS_WK = (2.0 * math.pi * 2.0) / (
    math.log(0.56 / 0.50) / 0.067 + 1.0 / (5.6 * 0.56)
)  # ~6.25135 W/K

# Interior partition & door nominal conductances for floor-plan neighbor graph
G_INT_WALL_FACE_WK = FACE_AREA_M2 / (0.20 / 0.525 + 0.20 / 53.2)  # ~1.559 W/K
G_INT_DOUBLE_WALL_FACE_WK = FACE_AREA_M2 / (0.40 / 0.525 + 0.20 / 53.2)  # ~0.784 W/K
G_INT_DOOR_FACE_WK = FACE_AREA_M2 * (53.2 / 0.40)  # 79.8 W/K

# ---------------------------------------------------------------------------
# Reward & Tariff / Carbon constants (exact match to smart_control/reward)
# ---------------------------------------------------------------------------
W_PROD = 0.6
W_COST = 0.2
W_CARB = 0.2
PROD_DEV_REF_K = 5.0
P_ELEC_REF_PER_AHU = 80000.0
P_GAS_REF_PER_AHU = 205000.0
KWH_PER_MMBTU = 293.07107
JOULES_PER_KWH = 3.6e6

# Exact monthly schedule from natural_gas_energy_cost.py (mean = 90.60 / 12 = 7.55)
GAS_PRICE_BY_MONTH_USD: tuple[float, ...] = (
    9.02, 8.35, 7.77, 7.26, 6.69, 6.86,
    6.77, 6.76, 6.99, 7.19, 7.96, 8.98,
)
GAS_PRICE_MEAN_USD_PER_MMBTU = sum(GAS_PRICE_BY_MONTH_USD) / len(GAS_PRICE_BY_MONTH_USD)
GAS_CO2_KG_PER_MMBTU = 53.12
GAS_PRICE_USD_PER_J = GAS_PRICE_MEAN_USD_PER_MMBTU / KWH_PER_MMBTU / JOULES_PER_KWH
EF_GAS_KG_PER_J = GAS_CO2_KG_PER_MMBTU / KWH_PER_MMBTU / JOULES_PER_KWH

WEEKDAY_ELEC_CENTS_KWH: tuple[float, ...] = (
    16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
    18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
    20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
    16.0, 16.0, 16.0, 16.0, 16.0,
)
CARBON_KG_PER_MWH_BY_HOUR: tuple[float, ...] = (
    88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183,
    89.70663283, 93.97947901, 98.85868291, 100.7853521, 101.3866866, 101.7795612,
    102.5919168, 103.4403736, 104.1380294, 104.7359292, 102.0714466, 97.04226176,
    93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995,
)
WEEKDAY_ELEC_USD_PER_J = (
    np.asarray(WEEKDAY_ELEC_CENTS_KWH, dtype=np.float64) / 100.0 / 1000.0 / 3600.0
)
WEEKEND_ELEC_USD_PER_J = 16.0 / 100.0 / 1000.0 / 3600.0
CARBON_ELEC_KG_PER_J = (
    np.asarray(CARBON_KG_PER_MWH_BY_HOUR, dtype=np.float64) / 1.0e6 / 3600.0
)

FLOW_PRODUCT_TOLERANCE = float(8.0 * np.finfo(np.float32).eps)

# Backwards-compatible aliases from hot-storage348 `parameters` dicts
_LEGACY_PARAM_ALIASES: dict[str, str] = {
    "comfort_margin": "comfort_margin_k",
    "standby_minimum": "standby_min_k",
    "standby_maximum": "standby_max_k",
    "gas_cost_ratio": "fallback_gas_cost_ratio",
    "comfort_cost": "fallback_comfort_cost",
    "hot_water_target": "hot_storage_high_k",
}


@dataclass(frozen=True)
class HS348PhysARXConfig:
    """Configuration for HS348-PhysARX with explicit ablation switches.

    Defaults preserve the proven `hot_storage348_nov14` foundation while enabling
    only verified physics/reward/geometry/dual-regime upgrades from `physarx_hs`.
    Negative-EV heuristics (such as mechanical TOU pre-cooling for a ~3% tariff
    discount and unconstrained pulse cycling) are disabled by default.
    """

    # ------------------------------------------------------------------
    # Layer 1: Geometry & Neighbor Graph
    # ------------------------------------------------------------------
    enable_floor_plan_graph: bool = True
    enable_double_wall_neighbors: bool = True

    # ------------------------------------------------------------------
    # Layer 2: Split Dual-Observer (Ref-RLS + Gated Storage-ARX-RLS)
    # ------------------------------------------------------------------
    forgetting_factor: float = 0.997
    disturbance_rate: float = 0.35
    response_scale: float = 0.75
    slow_tau_steps: float = 48.0
    observation_delay: int = 1
    ref_cov_norm_cap: float = 15.0  # Prevents covariance windup on long idle stretches
    ref_gain_min_ratio: float = 0.40  # Supports heavy_masonry (slow response)
    ref_gain_max_ratio: float = 2.20  # Supports light curtain_wall (fast response)
    ref_ua_upper_bound: float = 8.0  # Supports leaky curtain_wall (U ~ 2.1 W/m2K)
    arx_cov_norm_cap: float = 10.0
    storage_error_ratio: float = 0.90
    min_gate_steps: int = 24
    initial_storage_retention: float = 0.70
    max_arx_response_ratio: float = 4.0
    gate_min_ratio: float = 0.35
    gate_max_ratio: float = 2.50
    gate_min_ref_error_k: float = 0.002
    observer_blend: float = 1.0

    # ------------------------------------------------------------------
    # Layer 3a: Online Causal Climate Adaptation (zero station/ID hardcoding)
    # ------------------------------------------------------------------
    enable_climate_adaptation: bool = True
    climate_cold_ref_k: float = 273.15  # 0 C: onset of cold-climate adaptation
    climate_cold_span_k: float = 30.0  # -30 C: full subarctic severity (s_cold = 1)
    climate_hot_ref_k: float = 301.15  # 28 C: onset of hot-climate adaptation
    climate_hot_span_k: float = 14.0  # 42 C: full desert heat severity (s_hot = 1)
    climate_standby_min_cold_boost_k: float = 11.0  # 270 -> 281 K in -30 C subarctic
    climate_standby_max_hot_drop_k: float = 2.5  # 307 -> 304.5 K in 42 C desert heat
    climate_precond_heat_cold_boost_h: float = 1.5  # 5.0 -> 6.5 h in -30 C subarctic
    climate_arctic_exp_cold_drop: float = 0.12  # 0.70 -> 0.58 more front-loaded
    climate_guard_hours_boost: float = 1.0  # 2.0 -> 3.0 h in extreme cold/heat
    climate_guard_limit_boost_k: float = 0.10  # 0.25 -> 0.35 K in extreme cold/heat
    climate_eod_taper_cold_boost_k: float = 5.0  # 6.0 -> 11.0 K margin in subarctic
    enable_extreme_heat_precond: bool = True
    extreme_heat_zone_margin_k: float = 2.5  # > eco_high + 2.5 K (300.5 K) heat-soaked
    precond_max_cool_hours: float = 2.0
    extreme_heat_precond_flow_frac: float = 0.65  # Gentle low-fan^3 cooling ramp
    enable_free_econ_flush: bool = True  # High-DTR zero-chiller morning flush ONLY
    econ_flush_dtr_onset_k: float = 9.0
    econ_flush_dtr_span_k: float = 7.0
    econ_flush_min_s_dtr: float = 0.20
    econ_flush_hot_afternoon_margin_k: float = 2.5  # daily_max > comfort_high + 2.5 K
    econ_flush_start_hour: float = 8.0
    econ_flush_end_hour: float = 12.0
    econ_flush_max_depth_k: float = 0.75

    # ------------------------------------------------------------------
    # Layer 3b: Online Causal Building-Construction Adaptation (zero IDs)
    # ------------------------------------------------------------------
    enable_building_adaptation: bool = True
    building_warmup_steps: int = 12
    building_full_conf_steps: int = 144  # 12 hours to reach full confidence
    building_slow_tau_min_steps: float = 20.0  # ~1.7h for ultra-light curtain_wall
    building_slow_tau_max_steps: float = 84.0  # ~7.0h for heavy_masonry
    building_slow_tau_heavy_boost: float = 0.65
    building_slow_tau_light_drop: float = 0.50
    building_standby_min_heavy_cold_boost_k: float = 2.5
    building_standby_max_heavy_hot_drop_k: float = 1.0
    building_standby_min_leaky_drop_k: float = 2.0
    building_precond_heavy_boost: float = 0.15
    building_precond_light_drop: float = 0.15
    building_guard_limit_heavy_boost: float = 0.20
    building_guard_limit_light_drop: float = 0.15
    building_guard_hours_heavy_boost: float = 0.25
    building_guard_hours_light_drop: float = 0.15
    building_leaky_margin_boost_k: float = 0.02

    # ------------------------------------------------------------------
    # Layer 3c: Adaptive Band, Vacancy/Holiday FSM & Pre-Conditioning
    # ------------------------------------------------------------------
    comfort_margin_k: float = 0.08
    stable_error_thresh_k: float = 0.01
    stable_margin_fraction: float = 0.50
    error_reserve_base_k: float = 0.08
    error_reserve_gain: float = 0.50
    error_reserve_cap_k: float = 0.25
    standby_min_k: float = 270.0  # Balances night heat savings vs cold-slab recoverability
    standby_max_k: float = 307.0
    recovery_steps: float = 1.0
    precondition_hours: float = 1.0
    use_step_aligned_smoothstep: bool = True
    enable_smooth_cooling_prestart: bool = True
    enable_arctic_precond: bool = True
    arctic_zone_margin_k: float = 2.0
    arctic_slab_margin_k: float = 3.0
    precond_min_hours: float = 0.25
    precond_max_heat_hours: float = 5.0
    arctic_ramp_exponent: float = 0.70
    arctic_safety_factor: float = 1.35
    enable_bayesian_holiday: bool = True
    holiday_prior: float = 0.04
    holiday_bayes_prob: float = 0.99
    holiday_min_hours: float = 0.25
    empty_confirmation_hours: float = 0.50  # Exact hot-storage348 30-min hard cap
    afternoon_departure_hour: float = 13.0
    clock_tolerance_hours: float = 1.0e-6

    # ------------------------------------------------------------------
    # Layer 4: Air-Side Search, Exact Physics & Symmetric ARX Guards
    # ------------------------------------------------------------------
    use_exact_reward_weights: bool = True
    gamma_persist: float = 12.5
    quad_tiebreak: float = 0.35
    fallback_gas_cost_ratio: float = 0.30
    fallback_comfort_cost: float = 65000.0
    include_pump_power_in_air_obj: bool = True
    sat_grid_step_k: float = 0.5
    recirc_grid: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
    warm_oa_recirc_grid: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6)
    enable_warm_oa_free_heat: bool = True
    enable_pass2_return_air: bool = True
    pass2_spread_thresh_k: float = 0.20
    enable_priority_flow_cap: bool = True
    ahu_max_flow_m3s: float = AHU_MAX_FLOW_M3S
    enable_heat_guard: bool = True
    enable_cool_guard: bool = True
    guard_first_service_hours: float = 2.0
    heat_guard_limit_k: float = 0.25
    cool_guard_limit_k: float = 0.25
    guard_refinement_passes: int = 2
    guard_min_disagreement_k: float = 0.03
    guard_max_prior_error_k: float = 0.05
    heat_guard_prev_reheat_w: float = 50.0
    cool_guard_prev_cond_wk: float = 10.0
    enable_legacy_charge_shift: bool = True
    charge_shift_band_guard_k: float = 0.50
    charge_shift_improvement_tol: float = 0.90
    charge_shift_gas_efficiency: float = 0.80

    # ------------------------------------------------------------------
    # Layer 5: Hydronics & Dual-Regime Hot-Storage348 FSM
    # ------------------------------------------------------------------
    pump_safety_factor: float = 1.001
    pump_fallback_safety_factor: float = 1.05
    hot_storage_low_k: float = 348.0  # Core hot-storage348 operating floor
    hot_storage_high_k: float = 350.0  # Core hot-storage348 recharge ceiling
    hot_storage_high_tol_k: float = 0.05  # Float32-safe stop tolerance (349.95 K)
    release_command_k: float = WATER_TEMP_MIN_K
    active_reheat_thresh_w: float = 10.0
    use_resonant_legacy_low: bool = True
    enable_boiler_regime_id: bool = True
    legacy_hold_steps: int = 72 * 12
    legacy_min_heating_target_k: float = 320.0
    legacy_coast_after_expiry: bool = True  # Preserves hot-storage348 ObservedWaterCoastPolicy
    coil_capacity_headroom: float = 0.95
    water_target_headroom_k: float = 2.0
    capacity_short_margin_k: float = 0.5
    eod_taper_hours: float = 0.75
    eod_taper_margin_k: float = 6.0
    eod_weekend_taper_hours: float = 1.50
    eod_weekend_taper_margin_k: float = 3.0
    legacy_release_gas_scale: float = 0.30
    eb_weekday_taper_gas_scale: float = 0.95  # Tank retains ~96% energy overnight
    eb_weekend_taper_gas_scale: float = 0.80
    enable_arctic_tank_prewarm: bool = True
    arctic_tank_prewarm_thresh_k: float = 345.0
    arctic_tank_prewarm_extra_steps: int = 2
    enable_legacy_opportunistic_recharge: bool = True
    opportunistic_recharge_recent_steps: int = 6
    opportunistic_recharge_min_rem_hours: float = 0.50
    enable_legacy_loop_opt: bool = True
    loop_extra_flow_fraction: float = 1.0
    loop_heat_rel_tol: float = 4.0e-6
    loop_heat_abs_tol_w: float = 0.01

    def with_overrides(self, parameters: Mapping[str, Any]) -> HS348PhysARXConfig:
        """Return a new config applying field overrides (supports legacy aliases)."""
        valid_fields = {f.name for f in dataclasses.fields(self)}
        updates: dict[str, Any] = {}
        unknown: list[str] = []
        for raw_key, value in parameters.items():
            key = _LEGACY_PARAM_ALIASES.get(str(raw_key), str(raw_key))
            if key in valid_fields:
                updates[key] = value
            elif raw_key == "model_residual_gain":
                continue  # Unused legacy key present in hot-storage348 DEFAULTS
            else:
                unknown.append(str(raw_key))
        if unknown:
            raise ValueError(f"Unknown HS348PhysARXConfig parameters: {sorted(unknown)}")
        return dataclasses.replace(self, **updates) if updates else self


@dataclass(frozen=True)
class ActionRange:
    """Linear normalization bounds between native physical units and [-1, 1]."""

    min_native: float
    max_native: float
    min_norm: float = -1.0
    max_norm: float = 1.0
    native_to_norm_scale: float = field(init=False)
    norm_to_native_scale: float = field(init=False)

    def __post_init__(self) -> None:
        native_span = max(self.max_native - self.min_native, 1.0e-12)
        norm_span = max(self.max_norm - self.min_norm, 1.0e-12)
        object.__setattr__(self, "native_to_norm_scale", norm_span / native_span)
        object.__setattr__(self, "norm_to_native_scale", native_span / norm_span)


@dataclass(frozen=True)
class IndexMaps:
    """Static metadata indices, action ranges, and precomputed reward tables."""

    K: int
    V: int
    n_discrete: int
    n_continuous: int
    n_obs: int
    ahu_max_flow_m3s: float
    ahu_ids: tuple[str, ...]
    zone_ids: tuple[str, ...]
    groups: tuple[np.ndarray, ...]
    zone_ahu: np.ndarray

    # Observation indices
    zone_temp_obs: np.ndarray
    zone_low_obs: np.ndarray
    zone_high_obs: np.ndarray
    zone_flow_obs: np.ndarray
    outside_obs: tuple[int | None, ...]
    water_sensor: int | None
    hod_sin_idx: int | None
    hod_cos_idx: int | None
    dow_sin_idx: int | None
    dow_cos_idx: int | None
    comfort_now_idx: int | None
    comfort_soon_idx: int | None
    occupancy_idx: int | None

    # Pre-extracted observation normalization stats (mean, std)
    zone_temp_mean: float
    zone_temp_std: float
    zone_low_sp_has_norm: bool
    zone_low_sp_mean: float
    zone_low_sp_std: float
    zone_high_sp_has_norm: bool
    zone_high_sp_mean: float
    zone_high_sp_std: float
    outside_mean: float
    outside_std: float
    water_mean: float
    water_std: float

    # Action indices
    ahu_temp_indices: tuple[int, ...]
    ahu_press_indices: tuple[int, ...]
    ahu_recirc_indices: tuple[int, ...]
    ahu_disc_indices: tuple[int, ...]
    hws_temp_idx: int | None
    hws_press_idx: int | None
    hws_disc_idx: int
    has_hws_disc: bool
    damper_indices: np.ndarray
    valve_indices: np.ndarray

    # Action ranges
    ahu_temp_ranges: tuple[ActionRange, ...]
    ahu_press_ranges: tuple[ActionRange, ...]
    ahu_recirc_ranges: tuple[ActionRange, ...]
    hws_temp_range: ActionRange
    hws_press_range: ActionRange
    damper_range: ActionRange
    valve_range: ActionRange

    # Schedule metadata
    comfort_band: tuple[float, float]
    eco_band: tuple[float, float]
    start_hour: float
    end_hour: float

    # Exact per-Watt reward weight tables indexed by [is_workday, hour]
    energy_lambda_elec_table: np.ndarray
    energy_lambda_gas_table: np.ndarray
    w_comf_per_zone: float

    # Precomputed static observation masks & encoded float32 constants
    zone_sp_valid_pos: np.ndarray
    zone_low_obs_valid: np.ndarray
    zone_high_obs_valid: np.ndarray
    zone_flow_valid_pos: np.ndarray
    zone_flow_obs_valid: np.ndarray
    zero_valves_f32: np.ndarray
    zero_dp_f32: np.float32
    min_damper_f32: np.float32


@dataclass(frozen=True)
class AirSearchCache:
    """Precomputed static candidate arrays for Layer 4 AHU operating-point search."""

    sat_base_targets: np.ndarray
    base_setpoints_template: np.ndarray
    recirc_grid_arr: np.ndarray
    warm_oa_recirc_arr: np.ndarray


@dataclass(frozen=True)
class DecodedObs:
    """Clean, decoded physical observation for the current step."""

    zone_temps_k: np.ndarray
    zone_low_sp: np.ndarray
    zone_high_sp: np.ndarray
    zone_sp_valid: np.ndarray
    zone_max_flows: np.ndarray
    outside_ahu: np.ndarray
    outside_zone: np.ndarray
    water_temp_k: float
    water_valid: bool
    hour_float: float
    hour_int: int
    weekday: int
    comfort_now: bool
    comfort_soon: bool
    num_occupants: float
    num_occupants_valid: bool


@dataclass(frozen=True)
class GeometryPriors:
    """Pure-NumPy physical priors extracted from floor_plan and zone_map."""

    zone_area: np.ndarray
    zone_ua_ext: np.ndarray
    n_int_faces: np.ndarray
    w_nbr: np.ndarray | None
    has_neighbors: np.ndarray
    initial_gain: np.ndarray
    group_area_weights: tuple[np.ndarray, ...]
    used_floor_plan: bool
    used_zone_map: bool


@dataclass(slots=True)
class HistoryEntry:
    """Physically delivered HVAC quantities for one executed step."""

    conductance: np.ndarray
    supply: np.ndarray
    reheat: np.ndarray
    outside: np.ndarray
    mode: bool
    slow: np.ndarray


@dataclass
class ObserverState:
    """Mutable state for Layer 2 Split Dual-Observer (Ref-RLS + Gated Storage-ARX-RLS)."""

    # Model A: Reference 6-feature bounded RLS (used for control inversion & non-gated obs)
    ref_theta: np.ndarray
    ref_cov: np.ndarray
    ref_prior: np.ndarray
    ref_lower: np.ndarray
    ref_upper: np.ndarray
    ref_residual: np.ndarray
    ref_prefit_error: np.ndarray

    # Model B: Storage-ARX 6-feature bounded RLS (used for gated 1-step obs & slab guards)
    arx_theta: np.ndarray
    arx_cov: np.ndarray
    arx_prior: np.ndarray
    arx_lower: np.ndarray
    arx_upper: np.ndarray
    arx_residual: np.ndarray
    arx_prefit_error: np.ndarray
    arx_observed: np.ndarray | None
    arx_previous_delta: np.ndarray
    arx_current_delta: np.ndarray

    # Selective gate & temporal state
    storage_gate: np.ndarray
    slow_temperature: np.ndarray | None
    previous_observed: np.ndarray | None
    history: deque[HistoryEntry]

    # Diagnostics
    arx_updates: int = 0
    arx_error_sum: float = 0.0
    arx_error_count: int = 0
    gated_zone_steps: int = 0
    storage_ref_ratio_sum: float = 0.0


@dataclass
class ClimateState:
    """Episode-local rolling OAT statistics for causal online climate adaptation."""

    initialized: bool = False
    oat_ema_24h: float = 290.0
    oat_ema_72h: float = 290.0
    dtr_ema_k: float = 10.0
    daily_max_ema_k: float = 295.0
    daily_min_ema_k: float = 285.0
    day_min_k: float = 450.0
    day_max_k: float = 150.0
    day_steps: int = 0
    last_hour_int: int = -1
    last_weekday: int = -1
    last_hour_float: float = -1.0
    # 24-hour hourly min/max ring buffer for fast day-1 diurnal tracking
    hourly_min_ring: np.ndarray = field(default_factory=lambda: np.full(24, np.nan, dtype=np.float64))
    hourly_max_ring: np.ndarray = field(default_factory=lambda: np.full(24, np.nan, dtype=np.float64))
    frac_sat_inert: float = 0.0
    frac_cooling: float = 0.0
    frac_heating: float = 0.0
    econ_flush_steps: int = 0
    extreme_heat_precond_steps: int = 0


@dataclass(slots=True, frozen=True)
class ClimateProfile:
    """Smooth continuous climate-adapted parameters for the current step."""

    s_cold: float
    s_hot: float
    s_dtr: float
    oat_ema_24h: float
    dtr_est_k: float
    daily_max_est_k: float
    standby_min_k: float
    standby_max_k: float
    precond_max_heat_hours: float
    precond_max_cool_hours: float
    arctic_ramp_exponent: float
    heat_guard_hours: float
    cool_guard_hours: float
    heat_guard_limit_k: float
    cool_guard_limit_k: float
    eod_taper_margin_k: float


@dataclass
class BuildingState:
    """Episode-local static geometry & online RLS construction fingerprints."""

    mean_area_m2: float
    perimeter_ratio: float
    mean_exposure_w_per_m2k: float
    door_coupling_ratio: float
    max_group_size: int
    ext_zone_mask: np.ndarray
    gain_ratio_ema: float = 1.0
    u_ratio_ema: float = 1.0
    arx_ret_ema: float = 0.70
    confidence: float = 0.0


@dataclass(slots=True, frozen=True)
class BuildingProfile:
    """Smooth continuous building-adapted parameters for the current step."""

    s_heavy: float
    s_light: float
    s_leaky: float
    s_tight: float
    gain_ratio_ema: float
    u_ratio_ema: float
    confidence: float
    slow_tau_steps: float
    precond_safety_scale: float
    econ_flush_scale: float
    guard_limit_scale: float
    guard_hours_scale: float
    standby_min_shift_k: float
    standby_max_shift_k: float
    leaky_margin_boost_k: float


@dataclass
class ScheduleState:
    """Mutable state for Layer 3 Occupancy, Bayesian Holiday & Vacancy FSM."""

    last_weekday: int = -1
    last_hour_float: float = -1.0
    seen_occ_today: bool = False
    max_occ_seen: float = 0.0
    midday_occ_ema: float = 0.0
    midday_samples: int = 0
    p_holiday: float = 0.04
    holiday_confirmed: bool = False
    afternoon_empty_locked: bool = False
    empty_day_relaxed_steps: int = 0
    bayesian_early_relaxed_steps: int = 0
    afternoon_locked_steps: int = 0
    adaptive_margin_zone_steps: int = 0
    arctic_precond_steps: int = 0
    startup_shape_steps: int = 0


@dataclass(frozen=True)
class BandDecision:
    """Target temperature bands and schedule flags emitted by Layer 3."""

    low: np.ndarray
    high: np.ndarray
    control_occupied: bool
    physical_schedule_mode: bool
    in_precond: bool
    arctic_active: bool
    any_frozen: bool
    precond_heat_hours: float
    elapsed_hours: float
    rem_to_start_hours: float
    rem_to_end_hours: float
    next_day_is_workday: bool


@dataclass(slots=True)
class AHUChoice:
    """Selected operating point for one AHU and its served zones."""

    run: int
    pressure: float
    setpoint: float
    recirc: float
    damper: np.ndarray
    conductance: np.ndarray
    supply: np.ndarray
    reheat: np.ndarray
    required_water_k: float
    reheat_sum_w: float
    predicted: np.ndarray
    elec_power_w: float = 0.0
    chiller_power_w: float = 0.0
    comfort_penalty: float = 0.0
    heat_guard_used: bool = False
    cool_guard_used: bool = False
    warm_oa_used: bool = False
    free_warm_used: bool = False
    flow_capped: bool = False
    load_shift_used: bool = False
    guard_shortfall_reduced_k: float = 0.0
    guard_target_shift_k: float = 0.0


@dataclass(slots=True, frozen=True)
class HydronicContext:
    """Pre-air-step hydronic dispatch context derived from current tank observation."""

    water_obs_k: float
    water_valid: bool
    boiler_mode: str
    low_thresh_k: float
    high_stop_k: float
    dt_cool_k: float
    dt_heat_k: float
    effective_lam_gas_scale: float
    is_charge_step_if_heating: bool
    is_precharge_buffer_step: bool


@dataclass
class HydronicState:
    """Mutable state for Layer 5 Dual-Regime Hot-Storage348 FSM & Boiler ID."""

    last_heating_step: int = -10000
    ever_heated: bool = False
    charging: bool = True
    boiler_mode: str = "unknown"  # "unknown" | "energy_balance" | "legacy_follower" | "instantaneous"
    eb_votes: int = 0
    legacy_votes: int = 0
    eb_idle_votes: int = 0
    legacy_idle_votes: int = 0
    # Two-point load-vs-drop anchors for tank-size-invariant boiler ID under loaded release
    rel_min_load_w: float | None = None
    rel_min_load_drop_k: float = 0.0
    rel_max_load_w: float | None = None
    rel_max_load_drop_k: float = 0.0
    learned_dt_cool_k: float = 0.5
    learned_dt_heat_k: float = 2.5
    learned_k_tank_wk: float = BOILER_K_TANK_WK
    dt_cool_samples: int = 0
    dt_heat_samples: int = 0
    k_tank_samples: int = 0
    prev_water_sp_k: float | None = None
    prev_water_obs_k: float | None = None
    prev_reheat_sum_w: float = 0.0
    prev_outside_mean_k: float = 290.0
    held_water_target: float | None = None
    last_valid_water_k: float | None = None
    initial_reserve_water_k: float | None = None
    maximum_water_target_k: float = WATER_TEMP_MIN_K
    # Diagnostics
    invalid_water_observations: int = 0
    charge_steps: int = 0
    release_steps: int = 0
    taper_steps: int = 0
    arctic_prewarm_steps: int = 0
    opportunistic_charge_steps: int = 0
    legacy_hold_coast_steps: int = 0
    passive_coast_steps: int = 0
    sensor_fallback_steps: int = 0
    hydraulic_quant_fallback_steps: int = 0
    loop_adjusted_steps: int = 0
    loop_estimated_gas_saved_wsteps: float = 0.0
    loop_pump_extra_wsteps: float = 0.0
    hot_storage_temp_sum_k: float = 0.0
    hot_storage_req_sum_k: float = 0.0


@dataclass(slots=True)
class HydronicDecision:
    """Quantization-safe hydronic commands and physically delivered reheat."""

    hws_run: int
    hws_dp_bar: float
    hws_water_sp_k: float
    encoded_dp_f32: np.float32
    encoded_valves_f32: np.ndarray
    encoded_water_sp_f32: np.float32
    actual_reheat: np.ndarray
