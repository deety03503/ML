"""Physical constants, configuration, and state containers for PG-AEMPC."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Physical & plant constants (matched 1:1 with simulator source)
# ---------------------------------------------------------------------------
DT_SEC: float = 300.0
Z_HEIGHT_M: float = 3.0
CV_SIDE_M: float = 0.20
CV_AREA_M2: float = 0.04             # 0.20 * 0.20
CV_VOL_M3: float = 0.12              # 0.04 * 3.0

RHO_AIR: float = 1.2                 # kg/m^3
CP_AIR_PDE: float = 1005.0           # J/(kg*K) in FDM grid
CP_AIR_HVAC: float = 1006.0          # J/(kg*K) in AHU & VAV
CAP_AIR_HVAC: float = RHO_AIR * CP_AIR_HVAC          # 1207.2 J/(m^3*K)
CAP_AIR_CV_PDE: float = RHO_AIR * CP_AIR_PDE * CV_VOL_M3  # 144.72 J/K/CV

RHO_WATER: float = 1000.0            # kg/m^3
CP_WATER: float = 4180.0             # J/(kg*K)
CAP_WATER: float = RHO_WATER * CP_WATER              # 4.18e6 J/(m^3*K)

# Interior thermal mass & envelope priors (materials.py & building.py)
CP_MASS: float = 1000.0              # J/(kg*K)
K_MASS: float = 15.0                 # W/(m*K) -> G_m/A = 5.0 W/(m^2*K)
GM_PER_M2: float = 5.0
RHO_MASS_GRID: tuple[float, ...] = (10.0, 15.0, 20.0, 30.0, 40.0)
RHO_MASS_PRIOR: float = 20.0
K_EXT_PRIOR: float = math.sqrt(0.15 * 0.55)          # 0.287228 W/(m*K)
RHO_EXT_PRIOR: float = math.sqrt(350.0 * 2400.0)     # 916.5151 kg/m^3
CP_EXT_PRIOR: float = 920.0                          # J/(kg*K)
K_INT_WALL_PRIOR: float = 0.525                      # W/(m*K)
RHO_INT_WALL_PRIOR: float = math.sqrt(110.0 * 700.0) # 277.4887 kg/m^3
CP_INT_WALL_PRIOR: float = 900.0                     # J/(kg*K)
U_EXT_PRIOR: float = 1.95                            # W/(m^2*K)

# Fast wall-air half-CV conductances per CV face (A_face = 0.20 * 3.0 = 0.6 m^2)
G_IN_EXT_FACE_PRIOR: float = 0.6 / (0.1 / 50.0 + 0.1 / K_EXT_PRIOR)       # ~1.713 W/K
G_IN_INT_FACE_PRIOR: float = 0.6 / (0.1 / 50.0 + 0.1 / K_INT_WALL_PRIOR)  # ~3.117 W/K

# HVAC device limits (air_handler.py, vav.py, hot_water_system.py, boiler.py, pump.py)
VAV_MAX_FLOW_M3S: float = 2.0
VAV_MIN_DAMPER: float = 0.1
VAV_DESIGN_SP_PA: float = 2000.0
VAV_KV_MAX_M3H: float = 0.108
KV_MAX_M3S_PER_SQRT_BAR: float = VAV_KV_MAX_M3H / 3600.0  # 3.0e-5 m^3/(s*sqrt(bar))
VAV_MAX_DISCHARGE_K: float = 308.15
VAV_MIN_FLOW_FLOOR_M3S: float = 1e-5

AHU_MAX_FLOW_M3S: float = 20.0
AHU_MIN_SP_PA: float = 200.0
AHU_MAX_SP_PA: float = 2000.0
AHU_MAX_RECIRC: float = 0.70
AHU_COOLING_COP: float = 3.5
AHU_FAN_EFF: float = 0.90
ECON_COOL_K_PER_PA: float = AHU_COOLING_COP / (AHU_FAN_EFF * CAP_AIR_HVAC)  # ~0.00322141 K/Pa
ECON_HEAT_K_PER_PA: float = 0.001841

BOILER_TANK_VOL_M3: float = 1.5
BOILER_C_TANK_JK: float = CAP_WATER * BOILER_TANK_VOL_M3  # 6.27e6 J/K
BOILER_HEATING_RATE_K_PER_MIN: float = 0.5
BOILER_MAX_BURN_EXCESS_W: float = BOILER_C_TANK_JK * BOILER_HEATING_RATE_K_PER_MIN / 60.0  # 52,250 W
BOILER_UA_LOSS_WK: float = (2.0 * math.pi * 2.0) / (
    math.log(0.56 / 0.50) / 0.067 + 1.0 / (5.6 * 0.56)
)  # ~6.250809 W/K

PUMP_EFF: float = 0.98
HWS_MIN_DP_BAR: float = 0.05
HWS_MAX_DP_BAR: float = 20.0
CAP_WATER_PER_SQRT_BAR: float = CAP_WATER * KV_MAX_M3S_PER_SQRT_BAR  # 125.4 W/(K*sqrt(bar))
CAP_WATER_VAV_MAX: float = CAP_WATER_PER_SQRT_BAR * math.sqrt(HWS_MAX_DP_BAR)  # ~560.8058 W/K

WATER_TEMP_MIN_K: float = 310.0
WATER_TEMP_MAX_K: float = 350.0
SUPPLY_AIR_MIN_K: float = 285.0
SUPPLY_AIR_MAX_K: float = 305.0

# Reward, PG&E tariff & carbon intensity (zero-leakage annual average gas price)
PROD_DEV_REF_K: float = 5.0
W_PROD: float = 0.6
W_COST: float = 0.2
W_CARB: float = 0.2
P_ELEC_REF_PER_AHU: float = 80_000.0
P_GAS_REF_PER_AHU: float = 205_000.0

KWH_PER_MMBTU: float = 293.07107
JOULES_PER_KWH: float = 3.6e6
GAS_PRICE_MEAN_USD_PER_MMBTU: float = 7.64  # mean of EIA 2020 monthly prices
GAS_PRICE_USD_PER_J: float = GAS_PRICE_MEAN_USD_PER_MMBTU / KWH_PER_MMBTU / JOULES_PER_KWH
GAS_CO2_KG_PER_MMBTU: float = 53.12
EF_GAS_KG_PER_J: float = GAS_CO2_KG_PER_MMBTU / KWH_PER_MMBTU / JOULES_PER_KWH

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
WEEKDAY_ELEC_USD_PER_J: np.ndarray = (
    np.asarray(WEEKDAY_ELEC_CENTS_KWH, dtype=np.float64) / 100.0 / 1000.0 / 3600.0
)
WEEKEND_ELEC_USD_PER_J: float = 16.0 / 100.0 / 1000.0 / 3600.0
CARBON_ELEC_KG_PER_J: np.ndarray = (
    np.asarray(CARBON_KG_PER_MWH_BY_HOUR, dtype=np.float64) / 1.0e6 / 3600.0
)


# ---------------------------------------------------------------------------
# Configuration & state containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PolicyConfig:
    """Scale-invariant dimensionless hyperparameters & fixed solver settings."""

    delta_pad_k: float = 0.20
    tau_smooth: float = 0.88
    delta_on_margin: float = 1.5e-4
    alpha_empc: float = 1.0
    theta_hol: float = 0.985
    eta_risk: float = 3.0

    horizon_steps: int = 84
    block_sizes: tuple[int, ...] = (1, 1, 4, 6, 12, 12, 24, 24)
    admm_iters: int = 12
    admm_alpha: float = 1.5
    admm_rho0: float = 0.5
    admm_refresh_interval: int = 12
    huber_delta_k: float = 0.05
    lambda_df: float = 0.985
    rls_min_phi_norm: float = 2.0
    rls_huber_wm2: float = 12.0
    ahu_min_dwell: int = 2
    hws_q_on_w: float = 250.0
    hws_q_off_w: float = 50.0
    u_valve_target: float = 0.96


@dataclass(frozen=True)
class ActionRange:
    min_native: float
    max_native: float
    min_norm: float = -1.0
    max_norm: float = 1.0


@dataclass(frozen=True)
class IndexMaps:
    K: int
    V: int
    n_discrete: int
    n_continuous: int
    ahu_ids: tuple[str, ...]
    room_ids: tuple[str, ...]
    vav_ids: tuple[str, ...]
    room_nums: np.ndarray
    zone_to_ahu: np.ndarray
    ahu_zone_slices: tuple[np.ndarray, ...]

    obs_zone_temp_idx: np.ndarray
    obs_zone_temp_mean: float
    obs_zone_temp_std: float
    obs_zone_damper_idx: np.ndarray
    obs_zone_damper_mean: float
    obs_zone_damper_std: float
    obs_zone_reheat_idx: np.ndarray
    obs_zone_reheat_mean: float
    obs_zone_reheat_std: float
    obs_zone_flow_sp_idx: np.ndarray
    obs_ahu_oat_idx: np.ndarray
    obs_ahu_oat_mean: np.ndarray
    obs_ahu_oat_std: np.ndarray
    obs_ahu_flow_idx: np.ndarray
    obs_hws_supply_water_temp_idx: int | None
    obs_hws_supply_water_mean: float
    obs_hws_supply_water_std: float
    obs_hod_sin_idx: int | None
    obs_hod_cos_idx: int | None
    obs_dow_sin_idx: int | None
    obs_dow_cos_idx: int | None
    obs_comfort_now_idx: int | None
    obs_comfort_soon_idx: int | None
    obs_num_occupants_idx: int | None
    obs_num_occupants_mean: float
    obs_num_occupants_std: float

    act_ahu_temp_idx: np.ndarray
    act_ahu_press_idx: np.ndarray
    act_ahu_recirc_idx: np.ndarray
    act_ahu_disc_idx: np.ndarray
    act_hws_temp_idx: int | None
    act_hws_press_idx: int | None
    act_hws_disc_idx: int
    act_zone_damper_idx: np.ndarray
    act_zone_reheat_idx: np.ndarray

    ahu_temp_ranges: tuple[ActionRange, ...]
    ahu_press_ranges: tuple[ActionRange, ...]
    ahu_recirc_ranges: tuple[ActionRange, ...]
    hws_temp_range: ActionRange
    hws_press_range: ActionRange
    zone_damper_range: ActionRange
    zone_reheat_range: ActionRange

    morning_start_hour: int
    evening_start_hour: int
    comfort_temp_window: tuple[float, float]
    eco_temp_window: tuple[float, float]
    metadata_holidays: frozenset[int]


@dataclass(frozen=True)
class DecodedObs:
    zone_temps_k: np.ndarray
    zone_dampers: np.ndarray
    zone_reheats: np.ndarray
    zone_max_flows: np.ndarray
    ahu_oats_k: np.ndarray
    t_out_mean_k: float
    ahu_flows_m3s: np.ndarray
    t_water_k: float
    hour: int
    minute: int
    sec_of_day: float
    weekday: int
    comfort_now: bool
    comfort_soon: bool
    num_occupants: float


@dataclass(frozen=True)
class ZoneGeometry:
    used_floor_plan: bool
    n_tot: np.ndarray
    area_m2: np.ndarray
    l_ext_m: np.ndarray
    n_ext_faces: np.ndarray
    n_int_faces: np.ndarray
    l_int_wall_mat: np.ndarray
    l_door_mat: np.ndarray


@dataclass
class RCParams:
    c_air_0: np.ndarray
    c_wall_fast_0: np.ndarray
    c_wall_slow_0: np.ndarray
    c_slab_per_rho: np.ndarray
    g_m: np.ndarray
    g_ext_0: np.ndarray
    g_int_0: np.ndarray

    theta_glob: np.ndarray
    theta_zone_c_wall: np.ndarray
    theta_zone_ext: np.ndarray
    rho_m_hat: float

    c_eff: np.ndarray
    c_m: np.ndarray
    g_ext: np.ndarray
    g_int: np.ndarray


@dataclass
class FluxRecord:
    t_out: float
    t_w: float
    comfort_now: bool
    n_occ_tot: float
    ahu_run: np.ndarray
    t_sup: np.ndarray
    g_air: np.ndarray
    q_reheat: np.ndarray
    q_int: np.ndarray
    q_occ_est: np.ndarray


@dataclass
class PendingStep:
    t_air_start: np.ndarray
    t_air_prior: np.ndarray
    t_mass_prior: np.ndarray
    d_prior: np.ndarray
    P_prior: np.ndarray
    flux: FluxRecord
    t_air_mmae: np.ndarray
    t_mass_mmae: np.ndarray


@dataclass
class ObserverState:
    t_air: np.ndarray
    t_mass: np.ndarray
    d_hat: np.ndarray
    P: np.ndarray
    t_air_mmae: np.ndarray
    t_mass_mmae: np.ndarray
    mmae_log_probs: np.ndarray
    pending: PendingStep | None = None


@dataclass
class RLSState:
    R_glob: np.ndarray
    R_glob_0: np.ndarray
    h_zone: np.ndarray
    g_zone: np.ndarray
    n_updates: int = 0


@dataclass
class WeatherForecastState:
    w_harm: np.ndarray
    P_harm: np.ndarray
    n_samples: int = 0
    last_t_out: float = 293.15


@dataclass
class OccupancyState:
    last_weekday: int = -1
    last_minute_of_day: int = -1
    seen_occ_today: bool = False
    zero_occ_steps_in_arrival: int = 0
    p_holiday: float = 0.0
    afternoon_empty_locked: bool = False
    p_m_occ: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5], dtype=np.float64))
    max_occ_seen: float = 0.0
    midday_occ_ema: float = 0.0
    midday_samples: int = 0


@dataclass(frozen=True)
class ExogenousHorizon:
    t_out_hat: np.ndarray
    n_occ_tot_hat: np.ndarray
    comfort_band_low: np.ndarray
    comfort_band_high: np.ndarray
    comfort_active: np.ndarray
    c_heat_per_w: np.ndarray
    c_cool_per_w: np.ndarray
    next_comfort_low: float
    next_comfort_high: float
    steps_to_next_comfort: int
    regime_key: tuple[int, bool, bool]


@dataclass
class AHUFSMState:
    is_on: np.ndarray
    steps_in_state: np.ndarray


@dataclass
class HWSFSMState:
    is_on: bool = False
    steps_in_state: int = 0


@dataclass
class ADMMState:
    s_blk: np.ndarray | None = None
    s_scale: np.ndarray | None = None
    m_inv: np.ndarray | None = None
    r_shift: np.ndarray | None = None
    u_tilde: np.ndarray | None = None
    z_traj: np.ndarray | None = None
    nu_u: np.ndarray | None = None
    nu_z: np.ndarray | None = None
    z_full_prev: np.ndarray | None = None
    last_refresh_step: int = -999
    last_regime_key: tuple[int, bool, bool] | None = None
    last_theta_glob: np.ndarray | None = None


@dataclass(frozen=True)
class MPCPlan:
    q_hvac_target_w: np.ndarray
    t_aim_next_k: np.ndarray
    t_free_next_k: np.ndarray
    d_z0_stiffness: np.ndarray
    u_blocks_w: np.ndarray
    z_blocks_k: np.ndarray
    w_risk_blocks: np.ndarray
    l_blocks: np.ndarray
    u_lim_blocks: np.ndarray
    q_heat_fut_total_w: np.ndarray
    q_heat_fut_peak_w: np.ndarray


@dataclass(frozen=True)
class PlantDecision:
    ahu_run: np.ndarray
    ahu_t_sp_k: np.ndarray
    ahu_p_st_pa: np.ndarray
    ahu_recirc: np.ndarray
    zone_damper: np.ndarray
    zone_reheat_req_w: np.ndarray
    zone_t_sup_k: np.ndarray
    zone_c_air: np.ndarray
    hws_run: int
    hws_dp_bar: float
    hws_water_sp_k: float
    zone_reheat_valve: np.ndarray
