"""Physical constants, configuration, and state containers for PhysARX-HS."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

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

BOILER_C_TANK_JK = 6.27e6
BOILER_K_TANK_WK = BOILER_C_TANK_JK / DT_SEC  # 20900.0 W/K per 5-min step
BOILER_MAX_STEP_DELTA_K = 2.5
BOILER_UA_LOSS_WK = (2.0 * math.pi * 2.0) / (
    math.log(0.56 / 0.50) / 0.067 + 1.0 / (5.6 * 0.56)
)  # ~6.25135 W/K

# Interior partition & door nominal conductances for floor-plan neighbor graph
G_INT_WALL_FACE_WK = FACE_AREA_M2 / (0.20 / 0.525 + 0.20 / 53.2)  # ~1.559 W/K per face
G_INT_DOOR_FACE_WK = FACE_AREA_M2 * (53.2 / 0.40)  # 79.8 W/K per face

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
GAS_PRICE_MEAN_USD_PER_MMBTU = 7.64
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
WEEKDAY_ELEC_USD_PER_J = np.asarray(WEEKDAY_ELEC_CENTS_KWH, dtype=np.float64) / 100.0 / 1000.0 / 3600.0
WEEKEND_ELEC_USD_PER_J = 16.0 / 100.0 / 1000.0 / 3600.0
CARBON_ELEC_KG_PER_J = np.asarray(CARBON_KG_PER_MWH_BY_HOUR, dtype=np.float64) / 1.0e6 / 3600.0

FLOW_PRODUCT_TOLERANCE = float(8.0 * np.finfo(np.float32).eps)


@dataclass(frozen=True)
class PhysARXHSConfig:
    """Configuration parameters for PhysARX-HS (exact match to spec.md Section 8.1)."""

    # Layer 2: Observer & Dual Per-Zone RLS
    forgetting_factor: float = 0.997
    disturbance_rate: float = 0.35
    response_scale: float = 0.75
    slow_tau_steps: float = 48.0
    storage_error_ratio: float = 0.99
    min_gate_steps: int = 24
    initial_storage_retention: float = 0.70
    max_arx_response_ratio: float = 4.0
    arx_cov_norm_cap: float = 10.0

    # Layer 3: Occupancy FSM, Adaptive Margin & Physics-Adaptive Pre-Conditioning
    comfort_margin_k: float = 0.08
    stable_error_thresh_k: float = 0.01
    stable_margin_fraction: float = 0.50
    error_reserve_base_k: float = 0.08
    error_reserve_gain: float = 0.50
    error_reserve_cap_k: float = 0.25
    standby_min_k: float = 262.0
    standby_max_k: float = 307.0
    recovery_steps: float = 1.0
    holiday_prior: float = 0.04
    holiday_bayes_prob: float = 0.99
    holiday_min_hours: float = 0.25
    holiday_max_hours: float = 0.50
    clock_tolerance_hours: float = 1.0e-6
    precond_min_hours: float = 0.25
    precond_max_heat_hours: float = 4.5
    precond_max_cool_hours: float = 1.0
    arctic_ramp_exponent: float = 0.70
    # Economic TOU & Free-Economizer Pre-Cooling
    enable_tou_precool: bool = True
    tou_precool_start_hour: float = 9.0
    tou_precool_end_hour: float = 12.0
    tou_precool_max_depth_k: float = 1.5
    econ_precool_start_hour: float = 8.0
    econ_precool_depth_k: float = 1.0

    # Layer 4: Air-Side Optimizer, Symmetric ARX Slab Guards & Pulse Cycling
    gamma_persist: float = 12.5
    quad_tiebreak: float = 0.35
    sat_grid_step_k: float = 0.5
    recirc_grid: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
    pass2_spread_thresh_k: float = 0.20
    heat_guard_hours: float = 2.0
    heat_guard_limit_k: float = 0.25
    heat_guard_passes: int = 2
    heat_guard_min_disagreement_k: float = 0.03
    heat_guard_max_prior_error_k: float = 0.05
    heat_guard_prev_reheat_w: float = 50.0
    cool_guard_limit_k: float = 0.25
    cool_guard_min_disagreement_k: float = 0.03
    cool_guard_max_prior_error_k: float = 0.05
    enable_pulse_cycling: bool = False
    pulse_horizons: tuple[int, ...] = (2, 3)
    pulse_band_guard_k: float = 0.50
    pulse_improvement_tol: float = 0.90

    # Layer 5: Hydronics & Dual-Regime Smart Hot-Storage FSM
    pump_safety_factor: float = 1.001
    hot_storage_low_k: float = 348.0
    hot_storage_high_k: float = 350.0
    hot_storage_high_tol_k: float = 0.05
    eod_taper_hours: float = 0.75
    eod_taper_margin_k: float = 6.0
    eod_weekend_taper_hours: float = 1.50
    eod_weekend_taper_margin_k: float = 3.0
    coil_capacity_headroom: float = 0.95
    water_target_headroom_k: float = 2.0
    legacy_hold_steps: int = 72 * 12
    legacy_min_heating_target_k: float = 320.0
    enable_precharge: bool = False
    precharge_lead_extra_steps: int = 2
    precharge_window_hours: float = 3.5
    # Hydronic-Air Coupling & Legacy Saturated-Coil Loop Optimizer
    release_gas_weight_scale: float = 0.15
    taper_gas_weight_scale: float = 0.25
    charge_shift_max_k: float = 0.35
    charge_shift_gas_efficiency: float = 0.80
    opportunistic_recharge_recent_steps: int = 6
    opportunistic_recharge_min_rem_hours: float = 0.50
    enable_legacy_loop_opt: bool = True
    loop_extra_flow_fraction: float = 1.0
    loop_heat_rel_tol: float = 4.0e-6
    loop_heat_abs_tol_w: float = 0.01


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

    # Precomputed static observation masks & common encoded action constants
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
    recirc_sp_arr: np.ndarray
    warm_oa_sp: np.ndarray
    warm_oa_rc: np.ndarray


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
    """Fast pure-NumPy physical priors extracted from floor_plan and zone_map."""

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
    """Mutable state for Layer 2 Dual Per-Zone Causal Observer."""

    # Model A: Reference 6-feature bounded RLS
    ref_theta: np.ndarray
    ref_cov: np.ndarray
    ref_prior: np.ndarray
    ref_lower: np.ndarray
    ref_upper: np.ndarray
    ref_residual: np.ndarray
    ref_prefit_error: np.ndarray

    # Model B: Storage-ARX 6-feature bounded RLS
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

    # Gating & shared temporal state
    storage_gate: np.ndarray
    slow_temperature: np.ndarray | None
    previous_observed: np.ndarray | None
    history: deque[HistoryEntry]

    # Diagnostics
    arx_updates: int = 0
    gated_zone_steps: int = 0


@dataclass
class ScheduleState:
    """Mutable state for Layer 3 Occupancy, Holiday & Vacancy FSM."""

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
    afternoon_locked_steps: int = 0
    adaptive_margin_zone_steps: int = 0


@dataclass(frozen=True)
class BandDecision:
    """Target temperature bands and occupancy/schedule flags from Layer 3."""

    low: np.ndarray
    high: np.ndarray
    control_occupied: bool
    physical_schedule_mode: bool
    in_precond: bool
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
    pulse_used: bool = False
    pulse_horizon: int = 1
    load_shift_used: bool = False


@dataclass(slots=True, frozen=True)
class HydronicContext:
    """Pre-air-step hydronic dispatch context derived from current tank observation."""

    water_obs_k: float
    boiler_mode: str
    low_thresh_resonant_k: float
    high_stop_k: float
    dt_cool_k: float
    dt_heat_k: float
    effective_lam_gas_scale: float
    is_charge_step_if_heating: bool
    is_precharge_buffer_step: bool


@dataclass
class HydronicState:
    """Mutable state for Layer 5 Dual-Regime Smart Hot-Storage & Boiler Identification."""

    last_heating_step: int = -10000
    ever_heated: bool = False
    charging: bool = True
    boiler_mode: str = "unknown"  # "unknown" | "energy_balance" | "legacy_follower" | "instantaneous"
    energy_balance_detected: bool = True
    eb_votes: int = 0
    legacy_votes: int = 0
    learned_dt_cool_k: float = 0.5
    learned_dt_heat_k: float = 2.5
    dt_cool_samples: int = 0
    dt_heat_samples: int = 0
    prev_water_sp_k: float | None = None
    prev_water_obs_k: float | None = None
    prev_reheat_sum_w: float = 0.0
    prev_outside_mean_k: float = 290.0
    held_water_target: float | None = None
    last_valid_water_k: float | None = None
    charge_steps: int = 0
    release_steps: int = 0
    taper_steps: int = 0
    precharge_steps: int = 0
    opportunistic_charge_steps: int = 0
    passive_coast_steps: int = 0
    loop_adjusted_steps: int = 0
    loop_estimated_gas_saved_wsteps: float = 0.0
    loop_pump_extra_wsteps: float = 0.0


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
