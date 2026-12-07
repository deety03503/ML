"""Physical constants, RLMPCConfig, and 3-Node state/bundle containers for PG-RL-MPC."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Physical & plant constants (matched 1:1 with simulator source & SYSTEM.md)
# ---------------------------------------------------------------------------
DT_SEC: float = 300.0
Z_HEIGHT_M: float = 3.0
CV_SIDE_M: float = 0.20
CV_AREA_M2: float = 0.04                   # 0.20 * 0.20 m^2
CV_VOL_M3: float = 0.12                    # 0.04 * 3.0 m^3

RHO_AIR: float = 1.2                       # kg/m^3
CP_AIR_PDE: float = 1005.0                 # J/(kg*K) in finite-difference grid
CP_AIR_HVAC: float = 1006.0                # J/(kg*K) in AHU & VAV air-side
CAP_AIR_HVAC: float = RHO_AIR * CP_AIR_HVAC            # 1207.2 J/(m^3*K)
CAP_AIR_CV_PDE: float = RHO_AIR * CP_AIR_PDE * CV_VOL_M3  # 144.72 J/K/CV

RHO_WATER: float = 1000.0                  # kg/m^3
CP_WATER: float = 4180.0                   # J/(kg*K)
CAP_WATER: float = RHO_WATER * CP_WATER                # 4.18e6 J/(m^3*K)

# Interior thermal mass & envelope priors (materials.py & building.py)
CP_MASS: float = 1000.0                    # J/(kg*K)
K_MASS: float = 15.0                       # W/(m*K) -> G_m/A_mass = 5.0 W/(m^2*K)
GM_PER_M2: float = 5.0
RHO_MASS_GRID: tuple[float, ...] = (10.0, 15.0, 20.0, 30.0, 40.0)
RHO_MASS_PRIOR: float = 20.0
K_EXT_PRIOR: float = math.sqrt(0.15 * 0.55)            # 0.28722813 W/(m*K)
RHO_EXT_PRIOR: float = math.sqrt(350.0 * 2400.0)       # 916.515139 kg/m^3
CP_EXT_PRIOR: float = 920.0                            # J/(kg*K)
K_INT_WALL_PRIOR: float = 0.525                        # W/(m*K)
RHO_INT_WALL_PRIOR: float = math.sqrt(110.0 * 700.0)   # 277.488739 kg/m^3
CP_INT_WALL_PRIOR: float = 900.0                       # J/(kg*K)
U_EXT_PRIOR: float = 1.95                              # W/(m^2*K)

# Fast wall-air half-CV conductances per CV face (A_face = 0.20 * 3.0 = 0.6 m^2)
G_IN_EXT_FACE_PRIOR: float = 0.6 / (0.1 / 50.0 + 0.1 / K_EXT_PRIOR)
G_IN_INT_FACE_PRIOR: float = 0.6 / (0.1 / 50.0 + 0.1 / K_INT_WALL_PRIOR)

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
ECON_COOL_K_PER_PA: float = AHU_COOLING_COP / (AHU_FAN_EFF * CAP_AIR_HVAC)
ECON_HEAT_K_PER_PA: float = 0.001841

BOILER_TANK_VOL_M3: float = 1.5
BOILER_C_TANK_JK: float = CAP_WATER * BOILER_TANK_VOL_M3  # 6.27e6 J/K
BOILER_HEATING_RATE_K_PER_MIN: float = 0.5
BOILER_MAX_STEP_DELTA_K: float = BOILER_HEATING_RATE_K_PER_MIN * (DT_SEC / 60.0)  # 2.5 K/step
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
GAS_PRICE_MEAN_USD_PER_MMBTU: float = 7.64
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

# ZLP-Forecaster 12 horizon knots (steps of 300s up to 16h)
ZLP_KNOTS: tuple[int, ...] = (1, 3, 6, 12, 18, 24, 36, 48, 72, 96, 144, 192)


# ---------------------------------------------------------------------------
# Configuration & State Containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RLMPCConfig:
    """Scale-invariant dimensionless hyperparameters and solver settings for PG-RL-MPC."""

    # Base physics / MPC nominal parameters
    delta_pad_k: float = 0.20
    tau_smooth: float = 0.88
    delta_on_margin: float = 1.5e-4
    alpha_empc: float = 1.0
    theta_hol: float = 0.985
    eta_risk: float = 3.0

    # Horizons & Move-Blocking
    horizon_steps: int = 84
    block_sizes: tuple[int, ...] = (1, 1, 4, 6, 12, 12, 24, 24)
    hydronic_horizon_steps: int = 36
    hydronic_block_sizes: tuple[int, ...] = (1, 2, 3, 6, 12, 12)

    # ADMM & Huber-Hinge
    admm_iters: int = 12
    admm_alpha: float = 1.5
    admm_rho0: float = 0.5
    admm_refresh_interval: int = 12
    huber_delta_k: float = 0.05

    # 3-Node Estimator, 5x5 DF-RLS, Bayesian Neural Linear
    lambda_df: float = 0.985
    rls_min_phi_norm: float = 2.0
    rls_huber_wm2: float = 12.0
    d_struct_decay: float = 0.94
    d_occ_decay: float = 0.92
    res_nl_start_step: int = 12
    lambda_res_nl: float = 0.995
    lambda0_nl: float = 0.05
    tau_trust_wm2: float = 8.0
    tikhonov_eps: float = 1e-3
    geo_kappa_max: float = 0.45

    # Forecaster & CC-ARC & ACI
    aci_gamma: float = 0.02
    aci_target_alpha: float = 0.20
    cc_arc_wx_kappa_max: float = 0.25
    cc_arc_sigma_gain: float = 0.15

    # RL Trigger & OOD Shield 1 & Reachable DCBF Shield 2
    rl_stride: int = 3
    rl_innov_trigger_k: float = 0.35
    ood_dm_thresh: float = 5.85
    ood_dm_scale: float = 1.50
    ood_innov_thresh: float = 0.60
    ood_innov_scale: float = 0.80
    ood_warmup_steps: float = 6.0
    gamma_cbf: float = 0.25
    reachable_alpha_tube: float = 0.70
    night_safety_w: float = 0.008

    # Plant & Hydronic FSM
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
class ZoneGeometry3Node:
    used_floor_plan: bool
    n_tot: np.ndarray
    n_ext_aug: np.ndarray
    n_mass: np.ndarray
    area_m2: np.ndarray
    area_mass_m2: np.ndarray
    l_ext_m: np.ndarray
    n_ext_faces: np.ndarray
    n_int_faces: np.ndarray
    l_int_wall_mat: np.ndarray
    l_door_mat: np.ndarray
    g_z: np.ndarray
    e_raw: np.ndarray
    edge_src: np.ndarray
    edge_dst: np.ndarray
    w_adj: np.ndarray
    boundary_exposure: np.ndarray


@dataclass
class RCParams3Node:
    c_air_0: np.ndarray
    c_int_w_fast_0: np.ndarray
    c_int_w_slow_0: np.ndarray
    c_wall_0: np.ndarray
    c_slab_per_rho: np.ndarray
    g_m: np.ndarray
    g_ext_0: np.ndarray
    g_int_0: np.ndarray

    psi_ca: np.ndarray
    psi_cm: np.ndarray
    psi_cw: np.ndarray
    psi_gext: np.ndarray
    psi_gint: np.ndarray
    eta_w: np.ndarray
    e_stat: np.ndarray

    theta_glob: np.ndarray
    theta_zone_cw: np.ndarray
    theta_zone_ext: np.ndarray
    rho_m_hat: float

    c_eff: np.ndarray
    c_m: np.ndarray
    c_w: np.ndarray
    g_ext: np.ndarray
    g_w_in: np.ndarray
    g_w_out: np.ndarray
    g_int: np.ndarray


@dataclass
class FluxRecord3Node:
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
class Pending3Node:
    t_air_start: np.ndarray
    t_mass_start: np.ndarray
    t_wall_start: np.ndarray
    t_air_prior: np.ndarray
    t_mass_prior: np.ndarray
    t_wall_prior: np.ndarray
    d_prior: np.ndarray
    P_prior: np.ndarray
    flux: FluxRecord3Node
    t_air_mmae: np.ndarray
    t_mass_mmae: np.ndarray
    t_wall_mmae: np.ndarray
    phi_start: np.ndarray
    sigma_aleo_sq_start: np.ndarray
    t_phys_pred: np.ndarray


@dataclass
class WorldModelStateBundle:
    t_air: np.ndarray
    t_mass: np.ndarray
    t_wall: np.ndarray
    d_struct: np.ndarray
    d_occ: np.ndarray
    P: np.ndarray
    t_air_mmae: np.ndarray
    t_mass_mmae: np.ndarray
    t_wall_mmae: np.ndarray
    mmae_log_probs: np.ndarray
    pending: Pending3Node | None = None

    R_glob: np.ndarray = field(default_factory=lambda: np.eye(5, dtype=np.float64))
    R_glob_0: np.ndarray = field(default_factory=lambda: np.eye(5, dtype=np.float64))
    h_zone: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 2), dtype=np.float64))
    g_zone: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    rls_updates: int = 0

    Lambda_nl: np.ndarray = field(default_factory=lambda: np.eye(13, dtype=np.float64))
    eta_nl: np.ndarray = field(default_factory=lambda: np.zeros(13, dtype=np.float64))
    beta_nl: np.ndarray = field(default_factory=lambda: np.zeros(13, dtype=np.float64))
    nl_updates: int = 0

    h_wm_shared: np.ndarray = field(default_factory=lambda: np.zeros((0, 32), dtype=np.float32))
    phi_k: np.ndarray = field(default_factory=lambda: np.zeros((0, 13), dtype=np.float64))
    sigma_aleo_sq: np.ndarray = field(default_factory=lambda: np.ones(0, dtype=np.float64))
    sigma_epi_sq: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    sigma_t: np.ndarray = field(default_factory=lambda: np.full(0, 0.1, dtype=np.float64))
    gamma_trust_wm: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    kalman_innov_bar: float = 0.0
    ahu_max_flows: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    prev_t_obs: np.ndarray | None = None


@dataclass
class LTIBlockOps:
    K_init: np.ndarray
    K_q: np.ndarray
    K_out: np.ndarray
    K_m_init: np.ndarray
    K_m_q: np.ndarray
    K_m_out: np.ndarray
    S_blk: np.ndarray
    S_tilde: np.ndarray
    s_scale: np.ndarray
    s_m_end: np.ndarray
    M_inv_0: np.ndarray
    M_mat_3: np.ndarray
    g_u_3: np.ndarray
    g_out_3: np.ndarray
    d_z0_3: np.ndarray
    W_mem: np.ndarray
    W_amb: np.ndarray
    M_coup: np.ndarray
    alpha_w: np.ndarray
    beta_w: np.ndarray
    gamma_w: np.ndarray
    alpha_m: np.ndarray
    r_shift: np.ndarray
    g_int_used: np.ndarray
    last_refresh_step: int = -999
    last_regime_key: tuple[int, bool, bool] | None = None
    last_theta_glob: np.ndarray | None = None
    last_rho_m_hat: float = 20.0
    last_theta_zone_ext: np.ndarray | None = None


@dataclass
class WeatherMLState:
    w_harm: np.ndarray
    P_harm: np.ndarray
    n_samples: int = 0
    last_t_out: float = 293.15
    t_out_hist: np.ndarray = field(default_factory=lambda: np.full(289, 293.15, dtype=np.float64))
    hist_count: int = 0
    vol_ema_1h: float = 1.0
    aci_alphas: np.ndarray = field(default_factory=lambda: np.full(12, 0.20, dtype=np.float64))
    pred_hist_q10: np.ndarray = field(default_factory=lambda: np.zeros((193, 12), dtype=np.float64))
    pred_hist_q50: np.ndarray = field(default_factory=lambda: np.zeros((193, 12), dtype=np.float64))
    pred_hist_q90: np.ndarray = field(default_factory=lambda: np.zeros((193, 12), dtype=np.float64))


@dataclass
class OccupancyBayesState:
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
    prev_n_occ: float = 0.0


@dataclass(frozen=True)
class ForecastBundle:
    t_out_q10: np.ndarray
    t_out_q50: np.ndarray
    t_out_q90: np.ndarray
    t_out_eff: np.ndarray
    sigma_out: np.ndarray
    t_out_16h_q50: np.ndarray
    n_occ_tot_hat: np.ndarray
    sigma_n_occ: np.ndarray
    p_occ_nonzero: np.ndarray
    m_occ_hat: float
    comfort_band_low: np.ndarray
    comfort_band_high: np.ndarray
    comfort_active: np.ndarray
    c_heat_per_w: np.ndarray
    c_cool_per_w: np.ndarray
    next_comfort_low: float
    next_comfort_high: float
    steps_to_next_comfort: int
    regime_key: tuple[int, bool, bool]
    occ_holiday_active: bool
    afternoon_empty_locked: bool
    p_elec_0: float
    ef_elec_0: float
    lambda_elec_0: float
    lambda_gas_0: float
    delta_pad_lo: np.ndarray
    delta_pad_hi: np.ndarray
    sigma_tot: np.ndarray


@dataclass(frozen=True)
class TerminalValueParams:
    gamma_pos: np.ndarray
    gamma_neg: np.ndarray
    beta: np.ndarray
    gamma_m: np.ndarray
    t_ref: np.ndarray
    t_m_ref: np.ndarray
    tank_gamma_pos: float
    tank_gamma_neg: float
    tank_beta: float
    tank_t_ref: float
    v_ens_mean: float
    v_ens_std: float


@dataclass(frozen=True)
class ResidualActionBundle:
    delta_pad_heat: float
    delta_pad_cool: float
    alpha_empc_mult: float
    tau_smooth_delta: float
    delta_t_hw_boost: float
    kappa_night_mult: float
    delta_t_aim_res: np.ndarray
    m_prio: np.ndarray
    delta_q_bias: np.ndarray
    delta_on_ahu: np.ndarray
    delta_p_floor_ahu: np.ndarray
    delta_t_sp_bias_ahu: np.ndarray
    lambda_trust_global: float
    d_mahal: float
    ens_std: float


@dataclass
class RLCacheState:
    last_eval_step: int = -999
    last_regime_key: tuple[int, bool, bool] | None = None
    term_val: TerminalValueParams | None = None
    res_act: ResidualActionBundle | None = None
    raw_ens_outputs: dict[str, np.ndarray] | None = None


@dataclass
class AHUFSMState:
    is_on: np.ndarray
    steps_in_state: np.ndarray


@dataclass
class HWSFSMState:
    is_on: bool = False
    steps_in_state: int = 0


@dataclass
class ADMMState3Node:
    u_tilde: np.ndarray | None = None
    z_traj: np.ndarray | None = None
    nu_u: np.ndarray | None = None
    nu_z: np.ndarray | None = None
    z_full_prev: np.ndarray | None = None


@dataclass(frozen=True)
class MPCPlan3Node:
    q_hvac_target_w: np.ndarray
    t_aim_next_k: np.ndarray
    t_free_next_k: np.ndarray
    t_free_h_k: np.ndarray
    t_m_free_h_k: np.ndarray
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
    t_aim_safe_k: np.ndarray
    r_heat_max_k: np.ndarray
    r_cool_max_k: np.ndarray
    l_reach_k: np.ndarray
    u_reach_k: np.ndarray
