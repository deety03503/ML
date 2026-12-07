"""Physical constants, configuration, and state containers for PhysROM-BiEMPC."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

DT_SEC = 300.0
Z_HEIGHT_M = 3.0
CV_SIDE_M = 0.20
CV_AREA_M2 = 0.04
CV_VOL_M3 = 0.12
EXPAND_EXTERIOR_WALLS_CV = 2.0
DIFFUSER_SPACING_CV = 10
DIFFUSER_BUFFER_CV = 3
DIFFUSER_MIN_ROOM_CVS = 350

RHO_AIR = 1.2
CP_AIR_PDE = 1005.0
CP_AIR_HVAC = 1006.0
CAP_AIR_HVAC = RHO_AIR * CP_AIR_HVAC
CAP_AIR_CV_PDE = RHO_AIR * CP_AIR_PDE * CV_VOL_M3
K_AIR_PDE = 50.0
K_AIR_CONV_EFF = 53.2
RHO_WATER = 1000.0
CP_WATER = 4180.0
CAP_WATER = RHO_WATER * CP_WATER

CP_MASS = 1000.0
K_MASS = 15.0
GM_PER_M2 = 5.0
C_MASS_PER_RHO_M2 = 3000.0
K_EXT_BOUNDS = (0.15, 0.55)
RHO_CP_EXT_BOUNDS = (2.94e5, 2.40e6)
RHO_M_BOUNDS = (10.0, 40.0)
K_INT_WALL_BOUNDS = (0.45, 0.60)
RHO_INT_WALL_BOUNDS = (110.0, 700.0)
H_WIND_BOUNDS = (5.0, 35.0)
K_EXT_PRIOR = math.sqrt(K_EXT_BOUNDS[0] * K_EXT_BOUNDS[1])
H_WIND_PRIOR = 18.0
U_EFF_PRIOR = 1.0 / (1.0 / H_WIND_PRIOR + 0.1 / K_EXT_PRIOR)
ETA_SURF_PRIOR = (1.0 / H_WIND_PRIOR) / (1.0 / H_WIND_PRIOR + 0.1 / K_EXT_PRIOR)
RHO_CP_EXT_PRIOR = math.sqrt(RHO_CP_EXT_BOUNDS[0] * RHO_CP_EXT_BOUNDS[1])
RHO_M_PRIOR = 20.0
K_INT_WALL_PRIOR = 0.525
RHO_INT_WALL_PRIOR = math.sqrt(RHO_INT_WALL_BOUNDS[0] * RHO_INT_WALL_BOUNDS[1])
CP_INT_WALL_PRIOR = 900.0

VAV_MAX_FLOW_M3S = 2.0
VAV_MIN_DAMPER = 0.1
VAV_DESIGN_SP_PA = 2000.0
VAV_KV_MAX_M3H = 0.108
KV_MAX_M3S_PER_SQRT_BAR = 3.0e-5
VAV_MAX_DISCHARGE_K = 308.15
VAV_MIN_FLOW_FLOOR_M3S = 1.0e-5
AHU_MAX_FLOW_M3S = 20.0
AHU_MIN_SP_PA = 200.0
AHU_MAX_SP_PA = 2000.0
AHU_MAX_RECIRC = 0.70
AHU_COOLING_COP = 3.5
AHU_FAN_EFF = 0.90
ECON_COOL_K_PER_PA = AHU_COOLING_COP / (AHU_FAN_EFF * CAP_AIR_HVAC)
BOILER_C_TANK_JK = 6.27e6
BOILER_K_TANK_WK = 20900.0
BOILER_MAX_STEP_DELTA_K = 2.5
BOILER_MAX_BURN_EXCESS_W = 52250.0
BOILER_UA_LOSS_WK = (2.0 * math.pi * 2.0) / (
    math.log(0.56 / 0.50) / 0.067 + 1.0 / (5.6 * 0.56)
)
PUMP_EFF = 0.98
HWS_MIN_DP_BAR = 0.05
HWS_MAX_DP_BAR = 20.0
CAP_WATER_PER_SQRT_BAR = 125.4
CAP_WATER_VAV_MAX = CAP_WATER_PER_SQRT_BAR * math.sqrt(HWS_MAX_DP_BAR)
PUMP_W_PER_VALVE_BAR32 = 1.0e5 * 0.108 / (3600.0 * PUMP_EFF)
WATER_TEMP_MIN_K = 310.0
WATER_TEMP_MAX_K = 350.0
SUPPLY_AIR_MIN_K = 285.0
SUPPLY_AIR_MAX_K = 305.0

PROD_DEV_REF_K = 5.0
W_PROD = 0.6
W_COST = 0.2
W_CARB = 0.2
Q_INT_COMFORT_WM2 = 10.0
Q_INT_ECO_WM2 = 2.0
OCC_SENSIBLE_HEAT_W = 70.0
KALMAN_MEAS_VAR_K2 = 9.0e-4
KALMAN_Q_DIAG = (0.02, 0.04, 0.05, 0.10, 0.15)
SRUKF_EIG_MIN = 1.0e-8
SRUKF_EIG_MAX = 25.0
SRUKF_FORGET_MIN = 0.90
SRUKF_FORGET_MAX = 0.9999
SRUKF_BASE_PRIOR_STD = (0.12, 0.25, 0.18, 0.18, 0.04, 0.18)
P_ELEC_REF_PER_AHU = 80000.0
P_GAS_REF_PER_AHU = 205000.0
KWH_PER_MMBTU = 293.07107
JOULES_PER_KWH = 3.6e6
GAS_PRICE_MEAN_USD_PER_MMBTU = 7.64
GAS_CO2_KG_PER_MMBTU = 53.12
GAS_PRICE_USD_PER_J = GAS_PRICE_MEAN_USD_PER_MMBTU / KWH_PER_MMBTU / JOULES_PER_KWH
EF_GAS_KG_PER_J = GAS_CO2_KG_PER_MMBTU / KWH_PER_MMBTU / JOULES_PER_KWH
WEEKDAY_ELEC_CENTS_KWH = (
    16.0, 16.0, 16.0, 16.0, 16.0, 16.0, 18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
    20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 16.0, 16.0, 16.0, 16.0, 16.0,
)
CARBON_KG_PER_MWH_BY_HOUR = (
    88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183,
    89.70663283, 93.97947901, 98.85868291, 100.7853521, 101.3866866, 101.7795612,
    102.5919168, 103.4403736, 104.1380294, 104.7359292, 102.0714466, 97.04226176,
    93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995,
)
WEEKDAY_ELEC_USD_PER_J = np.asarray(WEEKDAY_ELEC_CENTS_KWH) / 100.0 / 1000.0 / 3600.0
WEEKEND_ELEC_USD_PER_J = 16.0 / 100.0 / 1000.0 / 3600.0
CARBON_ELEC_KG_PER_J = np.asarray(CARBON_KG_PER_MWH_BY_HOUR) / 1.0e6 / 3600.0


@dataclass(frozen=True)
class PhysROMConfig:
    kappa_wx: float = 0.22
    kappa_pad: float = 0.45
    base_pad_k: float = 0.14
    id_prior_scale: float = 1.0
    id_forgetting: float = 0.994
    costate_curv_scale: float = 1.0
    ahu_hyst_reward: float = 1.2e-4
    reachable_tube_alpha: float = 0.72
    enable_coarse_pde_calib: bool = True
    coarse_target_max_cvs: int = 24000
    perim_band_m: float = 1.60
    turn0_calib_budget_sec: float = 4.0
    d_struct_decay: float = 0.92
    d_occ_decay: float = 0.92
    d_struct_max_wm2: float = 10.0
    id_start_step: int = 3
    id_stride: int = 4
    id_settled_step: int = 96
    id_settled_stride: int = 12
    id_settled_innov_k: float = 0.25
    sobol_rescue_innov_k: float = 0.80
    sobol_rescue_streak: int = 6
    sobol_rescue_cooldown: int = 72
    sobol_rescue_window: int = 24
    sobol_rescue_points: int = 16
    sobol_rescue_min_gain: float = 0.25
    gp_lengthscale_sec: float = 14400.0
    gp_prior_amp_k: float = 4.5
    gp_peak_hour: float = 15.0
    gp_q_inflate_thresh: float = 2.0
    gp_q_inflate_max: float = 12.0
    aci_gamma: float = 0.025
    aci_target_alpha: float = 0.20
    theta_hol: float = 0.985
    horizon_steps: int = 288
    block_sizes: tuple[int, ...] = (1, 1, 2, 3, 5, 12, 12, 12, 12, 12, 24, 24, 24, 24, 24, 24, 36, 36)
    supervisory_stride: int = 4
    admm_iters_cold: int = 16
    admm_iters_warm: int = 10
    admm_alpha: float = 1.5
    admm_rho_q: float = 0.40
    admm_rho_z: float = 0.50
    lti_refresh_interval: int = 12
    huber_delta_k: float = 0.04
    alns_max_candidates: int = 0
    alns_inner_iters: int = 3
    alns_tabu_len: int = 3
    alns_time_budget_ms: float = 10.0
    dp_brent_evals: int = 4
    micro_de_pop: int = 6
    micro_de_gens: int = 1
    micro_de_f: float = 0.65
    micro_de_cr: float = 0.85
    vav_damper_grid: int = 5
    vav_damper_refine_iters: int = 1
    recirc_fp_iters: int = 0
    bitflip_border_margin: float = 5e-4
    bitflip_max_candidates: int = 3
    hws_future_guard_w: float = 400.0
    hws_q_on_w: float = 200.0
    hws_q_off_w: float = 40.0
    u_valve_target: float = 0.98
    ahu_min_dwell: int = 2
    gamma_cbf: float = 0.25
    hydronic_horizon_steps: int = 36
    hydronic_block_sizes: tuple[int, ...] = (1, 2, 3, 6, 12, 12)
    use_closed_form_plant: bool = True
    enable_heating_pruning: bool = True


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
    obs_ahu_static_press_idx: np.ndarray
    obs_ahu_recirc_idx: np.ndarray
    obs_ahu_run_idx: np.ndarray
    obs_hws_supply_water_temp_idx: int | None
    obs_hws_supply_water_mean: float
    obs_hws_supply_water_std: float
    obs_hws_dp_idx: int | None
    obs_hws_dp_mean: float
    obs_hws_dp_std: float
    obs_hws_run_idx: int | None
    obs_hws_run_mean: float
    obs_hws_run_std: float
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
    energy_lambda_elec_table: np.ndarray = field(
        default_factory=lambda: np.zeros((2, 24), dtype=np.float64)
    )
    energy_lambda_gas_table: np.ndarray = field(
        default_factory=lambda: np.zeros((2, 24), dtype=np.float64)
    )
    energy_p_elec_table: np.ndarray = field(
        default_factory=lambda: np.zeros((2, 24), dtype=np.float64)
    )
    energy_ef_elec_table: np.ndarray = field(
        default_factory=lambda: np.zeros((2, 24), dtype=np.float64)
    )


@dataclass(frozen=True)
class DecodedObs:
    zone_temps_k: np.ndarray
    zone_dampers: np.ndarray
    zone_reheats: np.ndarray
    zone_max_flows: np.ndarray
    ahu_oats_k: np.ndarray
    t_out_mean_k: float
    ahu_flows_m3s: np.ndarray
    ahu_static_press_pa: np.ndarray
    ahu_recirc: np.ndarray
    ahu_run_obs: np.ndarray
    t_water_k: float
    hws_dp_bar_obs: float
    hws_run_obs: bool
    hour: int
    minute: int
    sec_of_day: float
    weekday: int
    comfort_now: bool
    comfort_soon: bool
    num_occupants: float


@dataclass(frozen=True)
class PROMGeometry5State:
    used_floor_plan: bool
    used_coarse_calib: bool
    n_tot: np.ndarray
    n_mass: np.ndarray
    n_core: np.ndarray
    n_perim: np.ndarray
    n_ext_wall_adj: np.ndarray
    area_m2: np.ndarray
    area_core_m2: np.ndarray
    area_perim_m2: np.ndarray
    area_mass_m2: np.ndarray
    frac_core: np.ndarray
    frac_perim: np.ndarray
    alpha_diff_core: np.ndarray
    a_ext_edge_m2: np.ndarray
    a_ext_corner_m2: np.ndarray
    a_wall_inner_m2: np.ndarray
    a_cp_m2: np.ndarray
    d_cp_m: np.ndarray
    a_int_wall_mat: np.ndarray
    a_door_mat: np.ndarray
    n_int_wall_faces: np.ndarray
    has_ext_wall: np.ndarray
    calib_g_cp: np.ndarray
    calib_g_ext: np.ndarray
    calib_g_int: np.ndarray


@dataclass(frozen=True)
class PhysicalTheta6:
    z_theta: np.ndarray
    k_ext: float
    h_wind: float
    rho_cp_ext: float
    rho_m: float
    k_int_wall: float
    rho_int_wall: float


@dataclass(frozen=True)
class ZoneLTI5StateParams:
    c_core: np.ndarray
    c_perim: np.ndarray
    c_mass: np.ndarray
    c_w1: np.ndarray
    c_w2: np.ndarray
    g_cp: np.ndarray
    g_m_core: np.ndarray
    g_m_perim: np.ndarray
    g_p_w1: np.ndarray
    g_w1_w2: np.ndarray
    g_w2_amb: np.ndarray
    g_int: np.ndarray
    a2_base: np.ndarray
    c_prev_x: np.ndarray
    c_out: np.ndarray
    d_z0: np.ndarray | None = None
    inv_a2_h: np.ndarray | None = None
    g_int_row_sum: np.ndarray | None = None


@dataclass
class PendingStep5Node:
    x_start: np.ndarray
    x_prior: np.ndarray
    p_prior: np.ndarray
    t_obs: np.ndarray
    t_out: float
    t_water: float
    q_hvac_air: np.ndarray
    q_exo: np.ndarray
    g_air: np.ndarray
    t_sup: np.ndarray


@dataclass
class HistoryWindow24:
    x_start: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 5), dtype=np.float64))
    t_obs: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    t_out: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    q_hvac_air: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    q_exo: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    g_air: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    t_sup: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))


@dataclass
class EstimatorState5Node:
    x_state: np.ndarray
    P_state: np.ndarray
    d_struct: np.ndarray
    d_occ: np.ndarray
    theta: PhysicalTheta6
    S_theta: np.ndarray
    pending: PendingStep5Node | None = None
    history24: HistoryWindow24 = field(default_factory=HistoryWindow24)
    innov_rms: float = 0.0
    high_innov_streak: int = 0
    last_rescue_step: int = -999
    id_updates: int = 0


@dataclass
class GPWeatherState:
    s_gp: np.ndarray
    P_gp: np.ndarray
    aci_scale: np.ndarray = field(default_factory=lambda: np.ones(8, dtype=np.float64))
    pred_fifo: list[tuple[int, float, float, float]] = field(default_factory=list)
    err_1h_ema: float = 0.0
    n_samples: int = 0


@dataclass
class OccupancyBayesState:
    last_weekday: int = -1
    last_minute_of_day: int = -1
    seen_occ_today: bool = False
    zero_occ_steps_in_arrival: int = 0
    p_holiday: float = 0.04
    holiday_active_today: bool = False
    afternoon_empty_locked: bool = False
    p_m_occ: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5], dtype=np.float64))
    max_occ_seen: float = 0.0
    midday_occ_ema: float = 0.0
    midday_samples: int = 0
    prev_n_occ: float = 0.0


@dataclass(frozen=True)
class Forecast24hBundle:
    t_out_q10: np.ndarray
    t_out_q50: np.ndarray
    t_out_q90: np.ndarray
    t_out_eff: np.ndarray
    sigma_out: np.ndarray
    n_occ_hat: np.ndarray
    sigma_n_occ: np.ndarray
    p_occ_nz: np.ndarray
    comfort_band_low: np.ndarray
    comfort_band_high: np.ndarray
    comfort_active: np.ndarray
    p_elec: np.ndarray
    ef_elec: np.ndarray
    lambda_elec: np.ndarray
    lambda_gas: np.ndarray
    occ_holiday_active: bool
    afternoon_empty_locked: bool
    steps_to_next_comfort: int = 0
    next_comfort_low: float = 294.0
    next_comfort_high: float = 297.0


@dataclass
class LTIBlockOps24h:
    K_init: np.ndarray
    K_q: np.ndarray
    K_exo: np.ndarray
    K_out: np.ndarray
    S_blk: np.ndarray
    M_0_inv: np.ndarray
    M_5: np.ndarray
    g_u_5: np.ndarray
    g_exo_5: np.ndarray
    g_out_5: np.ndarray
    last_refresh_step: int = -999
    last_theta: np.ndarray | None = None


@dataclass
class SupervisoryWarmState:
    q_prev: np.ndarray
    z_disc_prev: np.ndarray
    t_hw_prev: np.ndarray
    tabu_hashes: list[bytes] = field(default_factory=list)
    last_solve_step: int = -999
    last_regime_key: tuple[int, bool, bool] | None = None
    last_costate: CostateBundle | None = None


@dataclass(frozen=True)
class CostateBundle:
    t_star_next: np.ndarray
    t_hw_star_next: float
    lambda_t: np.ndarray
    mu_t: np.ndarray
    lambda_hw: float
    mu_hw: float
    q_heat_fut_max_3h_w: float
    l_reach_now: np.ndarray
    u_reach_now: np.ndarray
    t_aim_next: np.ndarray | None = None
    q_target_0: np.ndarray | None = None
    z_blk_fut: np.ndarray | None = None
    r_shift: np.ndarray | None = None
    w_blk_fut: np.ndarray | None = None
    l_blk_fut: np.ndarray | None = None
    u_blk_fut: np.ndarray | None = None
    tau_sat_fut: np.ndarray | None = None
    lambda_energy: np.ndarray | None = None
    q_heat_fut_total_w: np.ndarray | None = None
    q_heat_fut_peak_w: np.ndarray | None = None


@dataclass
class PlantFSMState:
    ahu_is_on: np.ndarray
    ahu_steps_in_state: np.ndarray
    hws_is_on: bool = False
    hws_steps_in_state: int = 2
    ahu_max_flows: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))


@dataclass(frozen=True)
class PlantDecision:
    ahu_run: np.ndarray
    ahu_t_sp_k: np.ndarray
    ahu_p_st_pa: np.ndarray
    ahu_recirc: np.ndarray
    zone_damper: np.ndarray
    zone_reheat_valve: np.ndarray
    zone_reheat_req_w: np.ndarray
    zone_t_sup_k: np.ndarray
    zone_c_air: np.ndarray
    hws_run: int
    hws_dp_bar: float
    hws_water_sp_k: float