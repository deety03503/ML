"""Five-state filtering, global parameter identification, and deterministic rescue."""

from __future__ import annotations

import math

import numpy as np

try:
    from scipy.stats import qmc
except ImportError:  # pragma: no cover - optional fallback
    qmc = None

from .geometry_prom import _physical_bounds, build_5state_params, decode_physical_theta6
from .types import (
    CAP_AIR_CV_PDE,
    CP_INT_WALL_PRIOR,
    CV_AREA_M2,
    CV_VOL_M3,
    C_MASS_PER_RHO_M2,
    DT_SEC,
    GM_PER_M2,
    KALMAN_MEAS_VAR_K2,
    KALMAN_Q_DIAG,
    K_AIR_CONV_EFF,
    K_EXT_BOUNDS,
    K_INT_WALL_BOUNDS,
    OCC_SENSIBLE_HEAT_W,
    Q_INT_COMFORT_WM2,
    Q_INT_ECO_WM2,
    RHO_CP_EXT_BOUNDS,
    RHO_INT_WALL_BOUNDS,
    RHO_M_BOUNDS,
    SRUKF_BASE_PRIOR_STD,
    SRUKF_EIG_MAX,
    SRUKF_EIG_MIN,
    SRUKF_FORGET_MAX,
    SRUKF_FORGET_MIN,
    DecodedObs,
    EstimatorState5Node,
    HistoryWindow24,
    IndexMaps,
    PendingStep5Node,
    PhysROMConfig,
    PhysicalTheta6,
    PlantDecision,
    PROMGeometry5State,
    ZoneLTI5StateParams,
)

_KALMAN_Q_MAT = np.diag(np.asarray(KALMAN_Q_DIAG, dtype=np.float64))
_EYE5_BATCH = np.eye(5, dtype=np.float64)[None, :, :]
_IDX5 = np.arange(5, dtype=np.intp)


def _prior_z_theta() -> np.ndarray:
    k_ext = math.sqrt(0.15 * 0.55)
    h_wind = 18.0
    u_eff = 1.0 / (1.0 / h_wind + 0.1 / k_ext)
    eta = (1.0 / h_wind) / (1.0 / h_wind + 0.1 / k_ext)
    return np.asarray(
        [
            math.log(u_eff),
            math.log(eta / (1.0 - eta)),
            math.log(math.sqrt(2.94e5 * 2.40e6)),
            math.log(20.0),
            0.525,
            math.log(math.sqrt(110.0 * 700.0)),
        ],
        dtype=np.float64,
    )


def _z_bounds() -> tuple[np.ndarray, np.ndarray]:
    corners = [
        (k, h)
        for k in (0.15, 0.55)
        for h in (5.0, 35.0)
    ]
    u_values = [1.0 / (1.0 / h + 0.1 / k) for k, h in corners]
    eta_values = [(1.0 / h) / (1.0 / h + 0.1 / k) for k, h in corners]
    lo = np.asarray(
        [
            math.log(min(u_values)),
            math.log(min(eta_values) / (1.0 - min(eta_values))),
            math.log(2.94e5),
            math.log(10.0),
            0.45,
            math.log(110.0),
        ],
        dtype=np.float64,
    )
    hi = np.asarray(
        [
            math.log(max(u_values)),
            math.log(max(eta_values) / (1.0 - max(eta_values))),
            math.log(2.40e6),
            math.log(40.0),
            0.60,
            math.log(700.0),
        ],
        dtype=np.float64,
    )
    return lo, hi


def _broadcast_zone(value: np.ndarray | float, n_batch: int, n_zones: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        return np.full((n_batch, n_zones), float(array), dtype=np.float64)
    if array.shape == (n_zones,):
        return np.broadcast_to(array, (n_batch, n_zones))
    if array.shape == (n_batch,):
        return np.broadcast_to(array[:, None], (n_batch, n_zones))
    if array.shape == (n_batch, n_zones):
        return array
    return np.broadcast_to(array.reshape(1, n_zones), (n_batch, n_zones))


def _build_5state_system(
    state: np.ndarray,
    q_hvac_air: np.ndarray | float,
    q_exo: np.ndarray | float,
    t_out: np.ndarray | float,
    g_air: np.ndarray | float,
    t_sup: np.ndarray | float,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    batch_count, zone_count, _ = state.shape
    air_power = _broadcast_zone(q_hvac_air, batch_count, zone_count)
    exo_power = _broadcast_zone(q_exo, batch_count, zone_count)
    air_conductance = np.maximum(_broadcast_zone(g_air, batch_count, zone_count), 0.0)
    supply_temp = _broadcast_zone(t_sup, batch_count, zone_count)
    ambient_temp = _broadcast_zone(t_out, batch_count, zone_count)

    capacities_dt = (
        np.stack(
            [params.c_core, params.c_perim, params.c_mass, params.c_w1, params.c_w2],
            axis=1,
        )
        / DT_SEC
    )
    alpha = geom.alpha_diff_core
    one_minus_alpha = 1.0 - alpha
    if params.g_int_row_sum is not None:
        g_int_zero = params.g_int
        sum_g_int = params.g_int_row_sum
    else:
        g_int_zero = params.g_int.copy()
        if zone_count > 0:
            np.fill_diagonal(g_int_zero, 0.0)
        sum_g_int = np.sum(g_int_zero, axis=1)

    g_core = air_conductance * alpha[None, :]
    g_perim = air_conductance * one_minus_alpha[None, :]

    matrix = np.zeros((batch_count, zone_count, 5, 5), dtype=np.float64)
    matrix[:, :, 0, 0] = (
        capacities_dt[:, 0] + params.g_cp + params.g_m_core + sum_g_int
    )[None, :] + g_core
    matrix[:, :, 1, 1] = (
        capacities_dt[:, 1] + params.g_cp + params.g_m_perim + params.g_p_w1
    )[None, :] + g_perim
    matrix[:, :, 2, 2] = (
        capacities_dt[:, 2] + params.g_m_core + params.g_m_perim
    )[None, :]
    matrix[:, :, 3, 3] = (
        capacities_dt[:, 3] + params.g_p_w1 + params.g_w1_w2
    )[None, :]
    matrix[:, :, 4, 4] = (
        capacities_dt[:, 4] + params.g_w1_w2 + params.g_w2_amb
    )[None, :]

    matrix[:, :, 0, 1] = matrix[:, :, 1, 0] = -params.g_cp[None, :]
    matrix[:, :, 0, 2] = matrix[:, :, 2, 0] = -params.g_m_core[None, :]
    matrix[:, :, 1, 2] = matrix[:, :, 2, 1] = -params.g_m_perim[None, :]
    matrix[:, :, 1, 3] = matrix[:, :, 3, 1] = -params.g_p_w1[None, :]
    matrix[:, :, 3, 4] = matrix[:, :, 4, 3] = -params.g_w1_w2[None, :]

    rhs = state * capacities_dt[None, :, :]
    if zone_count > 1:
        rhs[:, :, 0] += state[:, :, 0] @ g_int_zero.T
    rhs[:, :, 0] += (
        g_core * supply_temp
        + alpha[None, :] * air_power
        + geom.frac_core[None, :] * exo_power
    )
    rhs[:, :, 1] += (
        g_perim * supply_temp
        + one_minus_alpha[None, :] * air_power
        + geom.frac_perim[None, :] * exo_power
    )
    rhs[:, :, 4] += params.g_w2_amb[None, :] * ambient_temp
    return matrix, rhs, capacities_dt


def propagate_5state_batch(
    x_batch: np.ndarray,
    q_hvac_air: np.ndarray | float,
    q_exo: np.ndarray | float,
    t_out: float,
    g_air: np.ndarray | float,
    t_sup: np.ndarray | float,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
) -> np.ndarray:
    state = np.asarray(x_batch, dtype=np.float64)
    single = state.ndim == 2
    if single:
        state = state[None, ...]
    batch_count, zone_count, _ = state.shape
    if zone_count == 0:
        return state[0].copy() if single else state.copy()

    matrix, rhs, _ = _build_5state_system(
        state, q_hvac_air, q_exo, t_out, g_air, t_sup, params, geom
    )
    result = np.linalg.solve(matrix, rhs[..., None])[..., 0]
    result = np.nan_to_num(result, nan=293.15, posinf=360.0, neginf=180.0)
    result = np.clip(result, 180.0, 360.0)
    return result[0] if single else result


def _propagate_state_and_covariance(
    x_start: np.ndarray,
    p_post: np.ndarray,
    q_hvac_air: np.ndarray,
    q_exo: np.ndarray,
    t_out: float,
    g_air: np.ndarray,
    t_sup: np.ndarray,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
) -> tuple[np.ndarray, np.ndarray]:
    zone_count = x_start.shape[0]
    if zone_count == 0:
        return x_start.copy(), p_post.copy()

    matrix, rhs, capacities_dt = _build_5state_system(
        x_start[None, ...], q_hvac_air, q_exo, t_out, g_air, t_sup, params, geom
    )
    diag_c = np.zeros((zone_count, 5, 5), dtype=np.float64)
    diag_c[:, _IDX5, _IDX5] = capacities_dt
    combined_rhs = np.concatenate((rhs[0, :, :, None], diag_c), axis=-1)
    try:
        solved = np.linalg.solve(matrix[0], combined_rhs)
    except np.linalg.LinAlgError:
        return x_start.copy(), p_post.copy()

    x_next = solved[:, :, 0]
    f_mat = solved[:, :, 1:]
    p_next = f_mat @ p_post @ np.swapaxes(f_mat, -1, -2) + _KALMAN_Q_MAT[None, :, :]
    p_next = 0.5 * (p_next + np.swapaxes(p_next, -1, -2))

    if not (np.all(np.isfinite(x_next)) and np.all(np.isfinite(p_next))):
        return x_start.copy(), p_post.copy()

    x_next = np.clip(x_next, 180.0, 360.0)
    diag_raw = np.diagonal(p_next, axis1=-2, axis2=-1).copy()
    diag_clipped = np.clip(diag_raw, 1.0e-6, 25.0)
    scale = np.sqrt(diag_clipped / np.maximum(diag_raw, 1.0e-12))
    p_next = p_next * (scale[:, :, None] * scale[:, None, :])
    p_next[:, _IDX5, _IDX5] = diag_clipped
    p_next = 0.5 * (p_next + np.swapaxes(p_next, -1, -2))
    if not np.all(np.isfinite(p_next)):
        return x_next, p_post.copy()
    return x_next, p_next


def init_estimator_state(
    t_obs_0: np.ndarray,
    t_out_0: float,
    geom: PROMGeometry5State,
    cfg: PhysROMConfig,
) -> tuple[EstimatorState5Node, ZoneLTI5StateParams]:
    theta = decode_physical_theta6(_prior_z_theta())
    params = build_5state_params(geom, theta)
    observed = np.asarray(t_obs_0, dtype=np.float64).reshape(-1)
    zone_count = geom.n_tot.size
    if observed.size != zone_count:
        observed = np.resize(observed, zone_count)
    x_state = np.empty((zone_count, 5), dtype=np.float64)
    x_state[:, 0] = observed
    x_state[:, 1] = observed
    x_state[:, 2] = observed
    x_state[:, 3] = np.where(geom.has_ext_wall, 0.70 * observed + 0.30 * t_out_0, observed)
    x_state[:, 4] = np.where(geom.has_ext_wall, 0.30 * observed + 0.70 * t_out_0, observed)
    covariance = np.broadcast_to(np.diag([0.04, 0.08, 1.5, 3.0, 5.0]), (zone_count, 5, 5)).copy()
    prior_std = float(cfg.id_prior_scale) * np.asarray(SRUKF_BASE_PRIOR_STD, dtype=np.float64)
    state = EstimatorState5Node(
        x_state=x_state,
        P_state=covariance,
        d_struct=np.zeros(zone_count, dtype=np.float64),
        d_occ=np.zeros(zone_count, dtype=np.float64),
        theta=theta,
        S_theta=np.diag(prior_std),
    )
    return state, params


def _air_temperature(x_state: np.ndarray, geom: PROMGeometry5State) -> np.ndarray:
    return geom.frac_core * x_state[:, 0] + geom.frac_perim * x_state[:, 1]


def _measurement_update(
    x_prior: np.ndarray, p_prior: np.ndarray, observed: np.ndarray, geom: PROMGeometry5State
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    zone_count = x_prior.shape[0]
    innovation = observed - _air_temperature(x_prior, geom)
    if zone_count == 0:
        return x_prior.copy(), p_prior.copy(), innovation

    h = np.zeros((zone_count, 5), dtype=np.float64)
    h[:, 0] = geom.frac_core
    h[:, 1] = geom.frac_perim

    ph = np.einsum("vij,vj->vi", p_prior, h)
    s_var = np.einsum("vi,vi->v", h, ph) + KALMAN_MEAS_VAR_K2
    gain = ph / np.maximum(s_var[:, None], 1.0e-12)
    x_post = x_prior + gain * innovation[:, None]

    i_minus_kh = _EYE5_BATCH - gain[:, :, None] * h[:, None, :]
    p_post = (
        i_minus_kh @ p_prior @ np.swapaxes(i_minus_kh, -1, -2)
        + KALMAN_MEAS_VAR_K2 * (gain[:, :, None] * gain[:, None, :])
    )
    p_post = 0.5 * (p_post + np.swapaxes(p_post, -1, -2))

    if not (np.all(np.isfinite(x_post)) and np.all(np.isfinite(p_post))):
        return x_prior.copy(), p_prior.copy(), np.nan_to_num(innovation, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(x_post, 180.0, 360.0), p_post, innovation


def _plant_inputs(
    plant: PlantDecision | None,
    geom: PROMGeometry5State,
    prev_comfort_now: bool,
    d_occ: np.ndarray,
    d_struct: np.ndarray,
    occupants: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    zone_count = geom.n_tot.size
    if plant is None:
        g_air = np.zeros(zone_count, dtype=np.float64)
        t_sup = np.full(zone_count, 293.15, dtype=np.float64)
        q_hvac = np.zeros(zone_count, dtype=np.float64)
    else:
        g_air = np.asarray(plant.zone_c_air, dtype=np.float64)
        t_sup = np.asarray(plant.zone_t_sup_k, dtype=np.float64)
        q_hvac = np.asarray(plant.zone_reheat_req_w, dtype=np.float64)
    q_int = (Q_INT_COMFORT_WM2 if prev_comfort_now else Q_INT_ECO_WM2) * geom.area_m2
    q_occ = OCC_SENSIBLE_HEAT_W * max(0.0, float(occupants)) / max(1, zone_count)
    q_exo = q_int + q_occ + d_occ + d_struct * geom.area_m2
    return q_hvac, q_exo, g_air, t_sup


def _build_multi_theta_base(
    points: np.ndarray, geom: PROMGeometry5State
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=np.float64)
    m_count = pts.shape[0]
    v_count = geom.n_tot.size
    u_bounds, eta_bounds = _physical_bounds()

    u_eff = np.clip(np.exp(np.clip(pts[:, 0], -40.0, 40.0)), *u_bounds)
    eta = np.clip(1.0 / (1.0 + np.exp(-np.clip(pts[:, 1], -40.0, 40.0))), *eta_bounds)
    k_ext = np.clip(0.1 * u_eff / np.maximum(1.0 - eta, 1.0e-12), *K_EXT_BOUNDS)
    h_wind = np.clip(u_eff / np.maximum(eta, 1.0e-12), 5.0, 35.0)
    rho_cp_ext = np.clip(np.exp(np.clip(pts[:, 2], -40.0, 40.0)), *RHO_CP_EXT_BOUNDS)
    rho_m = np.clip(np.exp(np.clip(pts[:, 3], -40.0, 40.0)), *RHO_M_BOUNDS)
    k_int_wall = np.clip(pts[:, 4], *K_INT_WALL_BOUNDS)
    rho_int_wall = np.clip(np.exp(np.clip(pts[:, 5], -40.0, 40.0)), *RHO_INT_WALL_BOUNDS)

    no_perim = geom.frac_perim <= 0.0
    no_ext = ~geom.has_ext_wall

    c_int_fast = (
        0.25
        * CV_VOL_M3
        * rho_int_wall[:, None]
        * geom.n_int_wall_faces[None, :]
        * CP_INT_WALL_PRIOR
    )
    c_core = CAP_AIR_CV_PDE * geom.n_core[None, :] + geom.frac_core[None, :] * c_int_fast
    c_perim = np.where(
        no_perim[None, :],
        1.0,
        CAP_AIR_CV_PDE * geom.n_perim[None, :] + geom.frac_perim[None, :] * c_int_fast,
    )
    c_mass = C_MASS_PER_RHO_M2 * rho_m[:, None] * geom.area_mass_m2[None, :]
    c_wall = np.where(
        no_ext[None, :],
        1.0,
        0.5 * CV_VOL_M3 * rho_cp_ext[:, None] * geom.n_ext_wall_adj[None, :],
    )
    capacities_dt = (
        np.stack([c_core, c_perim, c_mass, c_wall, c_wall], axis=-1) / DT_SEC
    )

    g_cp = np.where(
        no_perim,
        0.0,
        geom.calib_g_cp * K_AIR_CONV_EFF * geom.a_cp_m2 / np.maximum(geom.d_cp_m, 0.4),
    )
    g_m_core = GM_PER_M2 * geom.area_core_m2
    g_m_perim = GM_PER_M2 * geom.area_perim_m2
    wall_thickness = np.clip(
        CV_VOL_M3 * geom.n_ext_wall_adj / np.maximum(geom.a_wall_inner_m2, 0.1),
        0.20,
        0.80,
    )
    inner_scaled = (geom.calib_g_ext * geom.a_wall_inner_m2)[None, :]
    g_p_w1 = np.where(
        (no_perim | no_ext)[None, :],
        0.0,
        inner_scaled / (0.10 / K_AIR_CONV_EFF + 0.25 * wall_thickness[None, :] / k_ext[:, None]),
    )
    g_w1_w2 = np.where(
        no_ext[None, :],
        0.0,
        inner_scaled / (0.50 * wall_thickness[None, :] / k_ext[:, None]),
    )
    g_w2_amb = np.where(
        no_ext[None, :],
        0.0,
        geom.calib_g_ext[None, :]
        * (
            h_wind[:, None]
            * geom.a_ext_edge_m2[None, :]
            / (1.0 + h_wind[:, None] * 0.25 * wall_thickness[None, :] / k_ext[:, None])
            + h_wind[:, None]
            * geom.a_ext_corner_m2[None, :]
            / (1.0 + h_wind[:, None] * 0.125 * wall_thickness[None, :] / k_ext[:, None])
        ),
    )

    g_int_wall = geom.a_int_wall_mat[None, :, :] / (
        0.20 / k_int_wall[:, None, None] + 0.20 / K_AIR_CONV_EFF
    )
    g_int_door = geom.a_door_mat * (K_AIR_CONV_EFF / 0.40)
    g_int = geom.calib_g_int[None, :, :] * (g_int_wall + g_int_door[None, :, :])
    g_int = 0.5 * (g_int + np.swapaxes(g_int, -1, -2))
    if v_count > 0:
        diag_idx = np.arange(v_count)
        g_int[:, diag_idx, diag_idx] = 0.0
    sum_g_int = np.sum(g_int, axis=-1)

    a_base = np.zeros((m_count, v_count, 5, 5), dtype=np.float64)
    a_base[:, :, 0, 0] = capacities_dt[:, :, 0] + g_cp[None, :] + g_m_core[None, :] + sum_g_int
    a_base[:, :, 1, 1] = capacities_dt[:, :, 1] + g_cp[None, :] + g_m_perim[None, :] + g_p_w1
    a_base[:, :, 2, 2] = capacities_dt[:, :, 2] + g_m_core[None, :] + g_m_perim[None, :]
    a_base[:, :, 3, 3] = capacities_dt[:, :, 3] + g_p_w1 + g_w1_w2
    a_base[:, :, 4, 4] = capacities_dt[:, :, 4] + g_w1_w2 + g_w2_amb

    a_base[:, :, 0, 1] = a_base[:, :, 1, 0] = -g_cp[None, :]
    a_base[:, :, 0, 2] = a_base[:, :, 2, 0] = -g_m_core[None, :]
    a_base[:, :, 1, 2] = a_base[:, :, 2, 1] = -g_m_perim[None, :]
    a_base[:, :, 1, 3] = a_base[:, :, 3, 1] = -g_p_w1
    a_base[:, :, 3, 4] = a_base[:, :, 4, 3] = -g_w1_w2
    return a_base, capacities_dt, g_w2_amb, g_int


def _propagate_multi_theta_step(
    a_base: np.ndarray,
    capacities_dt: np.ndarray,
    g_w2_amb: np.ndarray,
    g_int: np.ndarray,
    x_start: np.ndarray,
    q_hvac_air: np.ndarray,
    q_exo: np.ndarray,
    t_out: float,
    g_air: np.ndarray,
    t_sup: np.ndarray,
    geom: PROMGeometry5State,
) -> np.ndarray:
    m_count, v_count, _, _ = a_base.shape
    if v_count == 0:
        return np.zeros((m_count, 0, 5), dtype=np.float64)

    air_cond = np.maximum(np.asarray(g_air, dtype=np.float64), 0.0)
    alpha = geom.alpha_diff_core
    one_minus_alpha = 1.0 - alpha
    g_core = air_cond * alpha
    g_perim = air_cond * one_minus_alpha

    matrix = a_base.copy()
    matrix[:, :, 0, 0] += g_core[None, :]
    matrix[:, :, 1, 1] += g_perim[None, :]

    rhs = capacities_dt * x_start[None, :, :]
    if v_count > 1:
        rhs[:, :, 0] += np.einsum("mvj,j->mv", g_int, x_start[:, 0])
    rhs[:, :, 0] += (
        g_core * t_sup
        + alpha * q_hvac_air
        + geom.frac_core * q_exo
    )[None, :]
    rhs[:, :, 1] += (
        g_perim * t_sup
        + one_minus_alpha * q_hvac_air
        + geom.frac_perim * q_exo
    )[None, :]
    rhs[:, :, 4] += g_w2_amb * float(t_out)

    solved = np.linalg.solve(matrix, rhs[..., None])[..., 0]
    solved = np.nan_to_num(solved, nan=293.15, posinf=360.0, neginf=180.0)
    return np.clip(solved, 180.0, 360.0)


def _stabilize_theta_covariance(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    sym = 0.5 * (cov + cov.T)
    sym = np.nan_to_num(sym, nan=1.0, posinf=SRUKF_EIG_MAX, neginf=SRUKF_EIG_MIN)
    sym = 0.5 * (sym + sym.T)
    try:
        eigvals, eigvecs = np.linalg.eigh(sym)
    except np.linalg.LinAlgError:
        return None
    eigvals = np.clip(eigvals, SRUKF_EIG_MIN, SRUKF_EIG_MAX)
    rebuilt = (eigvecs * eigvals[None, :]) @ eigvecs.T
    rebuilt = 0.5 * (rebuilt + rebuilt.T)
    try:
        chol = np.linalg.cholesky(rebuilt)
    except np.linalg.LinAlgError:
        try:
            chol = np.linalg.cholesky(rebuilt + np.eye(sym.shape[0]) * SRUKF_EIG_MIN)
        except np.linalg.LinAlgError:
            return None
    if not (np.all(np.isfinite(rebuilt)) and np.all(np.isfinite(chol))):
        return None
    return rebuilt, chol


def _unscented_parameter_update(
    est: EstimatorState5Node,
    pending: PendingStep5Node,
    observed: np.ndarray,
    geom: PROMGeometry5State,
    cfg: PhysROMConfig,
) -> None:
    zone_count = geom.n_tot.size
    if zone_count == 0 or observed.size != zone_count:
        return

    dim = 6
    alpha = 0.30
    beta = 2.0
    lam_ukf = alpha * alpha * dim - dim
    scale = dim + lam_ukf

    lam_forget = float(np.clip(cfg.id_forgetting, SRUKF_FORGET_MIN, SRUKF_FORGET_MAX))
    prior_std = float(cfg.id_prior_scale) * np.asarray(SRUKF_BASE_PRIOR_STD, dtype=np.float64)
    p_prior = np.diag(prior_std * prior_std)

    s_prev = np.nan_to_num(est.S_theta, nan=0.0, posinf=5.0, neginf=-5.0)
    s_prev = np.clip(s_prev, -5.0, 5.0)
    p_raw = lam_forget * (s_prev @ s_prev.T) + (1.0 - lam_forget) * p_prior
    stabilized = _stabilize_theta_covariance(p_raw)
    if stabilized is None:
        return
    p_minus, s_minus = stabilized

    root = math.sqrt(scale) * s_minus
    z_curr = np.asarray(est.theta.z_theta, dtype=np.float64)
    points = np.vstack((z_curr, z_curr + root.T, z_curr - root.T))
    lower, upper = _z_bounds()
    points = np.clip(points, lower, upper)

    weight_mean = np.full(2 * dim + 1, 1.0 / (2.0 * scale), dtype=np.float64)
    weight_cov = weight_mean.copy()
    weight_mean[0] = lam_ukf / scale
    weight_cov[0] = lam_ukf / scale + (1.0 - alpha * alpha + beta)

    try:
        a_base, capacities_dt, g_w2_amb, g_int = _build_multi_theta_base(points, geom)
        x_pred = _propagate_multi_theta_step(
            a_base,
            capacities_dt,
            g_w2_amb,
            g_int,
            pending.x_start,
            pending.q_hvac_air,
            pending.q_exo,
            pending.t_out,
            pending.g_air,
            pending.t_sup,
            geom,
        )
    except np.linalg.LinAlgError:
        return

    predictions = (
        x_pred[:, :, 0] * geom.frac_core[None, :]
        + x_pred[:, :, 1] * geom.frac_perim[None, :]
    )
    if not np.all(np.isfinite(predictions)):
        return

    y_mean = weight_mean @ predictions
    y_delta = predictions - y_mean[None, :]
    x_delta = points - (weight_mean @ points)[None, :]

    p_yy = (y_delta.T * weight_cov) @ y_delta + np.eye(zone_count) * KALMAN_MEAS_VAR_K2
    p_yy = 0.5 * (p_yy + p_yy.T)
    p_xy = (x_delta.T * weight_cov) @ y_delta
    if not (np.all(np.isfinite(p_yy)) and np.all(np.isfinite(p_xy))):
        return

    p_yy_spd = p_yy
    solved_fast = False
    if float(np.min(np.diag(p_yy))) >= KALMAN_MEAS_VAR_K2:
        try:
            chol_yy = np.linalg.cholesky(p_yy)
            z_half = np.linalg.solve(chol_yy, p_xy.T)
            gain = np.linalg.solve(chol_yy.T, z_half).T
            solved_fast = True
        except np.linalg.LinAlgError:
            solved_fast = False
    if not solved_fast:
        try:
            eig_yy, vec_yy = np.linalg.eigh(p_yy)
        except np.linalg.LinAlgError:
            return
        eig_yy = np.maximum(eig_yy, KALMAN_MEAS_VAR_K2)
        p_yy_spd = (vec_yy * eig_yy[None, :]) @ vec_yy.T
        p_yy_inv = (vec_yy / eig_yy[None, :]) @ vec_yy.T
        gain = p_xy @ p_yy_inv

    innovation = np.clip(observed - y_mean, -1.5, 1.5)
    z_new = np.clip(z_curr + gain @ innovation, lower, upper)
    p_new_raw = p_minus - gain @ p_yy_spd @ gain.T
    stabilized_new = _stabilize_theta_covariance(p_new_raw)
    if stabilized_new is None:
        return
    _, s_new = stabilized_new

    if not (np.all(np.isfinite(z_new)) and np.all(np.isfinite(s_new))):
        return

    est.theta = decode_physical_theta6(z_new)
    est.S_theta = s_new
    est.id_updates += 1


def _append_history(
    history: HistoryWindow24,
    pending: PendingStep5Node,
    observed: np.ndarray,
) -> None:
    if history.t_out.size == 0:
        starts = pending.x_start[None, ...]
        observations = observed[None, :]
        t_out = np.asarray([pending.t_out], dtype=np.float64)
        q_hvac = pending.q_hvac_air[None, :]
        q_exo = pending.q_exo[None, :]
        g_air = pending.g_air[None, :]
        t_sup = pending.t_sup[None, :]
    else:
        starts = np.concatenate((history.x_start, pending.x_start[None, ...]), axis=0)[-24:]
        observations = np.concatenate((history.t_obs, observed[None, :]), axis=0)[-24:]
        t_out = np.concatenate((history.t_out, np.asarray([pending.t_out])))[-24:]
        q_hvac = np.concatenate((history.q_hvac_air, pending.q_hvac_air[None, :]), axis=0)[-24:]
        q_exo = np.concatenate((history.q_exo, pending.q_exo[None, :]), axis=0)[-24:]
        g_air = np.concatenate((history.g_air, pending.g_air[None, :]), axis=0)[-24:]
        t_sup = np.concatenate((history.t_sup, pending.t_sup[None, :]), axis=0)[-24:]
    history.x_start = starts
    history.t_obs = observations
    history.t_out = t_out
    history.q_hvac_air = q_hvac
    history.q_exo = q_exo
    history.g_air = g_air
    history.t_sup = t_sup


def _sobol_rescue(
    step_count: int,
    est: EstimatorState5Node,
    geom: PROMGeometry5State,
    cfg: PhysROMConfig,
) -> None:
    history = est.history24
    n_hist = history.t_obs.shape[0]
    if n_hist < cfg.sobol_rescue_window or geom.n_tot.size == 0:
        return
    if qmc is not None:
        n_base2 = max(1, int(math.ceil(math.log2(max(2, cfg.sobol_rescue_points)))))
        unit = qmc.Sobol(d=6, scramble=False).random_base2(n_base2)[: cfg.sobol_rescue_points]
    else:
        primes = np.asarray([2, 3, 5, 7, 11, 13], dtype=np.float64)
        unit = np.zeros((cfg.sobol_rescue_points, 6), dtype=np.float64)
        for row in range(cfg.sobol_rescue_points):
            for col, prime in enumerate(primes):
                value, denominator, index = 0.0, 1.0, row + 1
                while index:
                    index, digit = divmod(index, int(prime))
                    denominator *= prime
                    value += digit / denominator
                unit[row, col] = value
    lower, upper = _z_bounds()
    candidate_z = lower + unit * (upper - lower)
    all_points = np.vstack((est.theta.z_theta[None, :], candidate_z))

    try:
        a_base, capacities_dt, g_w2_amb, g_int = _build_multi_theta_base(all_points, geom)
        losses = np.zeros(all_points.shape[0], dtype=np.float64)
        for index in range(n_hist):
            x_pred = _propagate_multi_theta_step(
                a_base,
                capacities_dt,
                g_w2_amb,
                g_int,
                history.x_start[index],
                history.q_hvac_air[index],
                history.q_exo[index],
                float(history.t_out[index]),
                history.g_air[index],
                history.t_sup[index],
                geom,
            )
            t_air = (
                x_pred[:, :, 0] * geom.frac_core[None, :]
                + x_pred[:, :, 1] * geom.frac_perim[None, :]
            )
            residual = t_air - history.t_obs[index][None, :]
            losses += np.mean(np.minimum(residual * residual, 2.25), axis=1)
    except np.linalg.LinAlgError:
        est.last_rescue_step = step_count
        return

    if not np.all(np.isfinite(losses)):
        est.last_rescue_step = step_count
        return

    current_loss = float(losses[0])
    best_idx = int(np.argmin(losses))
    best_loss = float(losses[best_idx])
    if current_loss < math.inf and best_loss < (1.0 - cfg.sobol_rescue_min_gain) * current_loss:
        z_new = np.clip(
            0.65 * all_points[best_idx] + 0.35 * est.theta.z_theta, lower, upper
        )
        if np.all(np.isfinite(z_new)):
            est.theta = decode_physical_theta6(z_new)
            diagonal = np.clip(np.abs(np.diag(est.S_theta).copy()) * 1.05, 1.0e-4, 5.0)
            est.S_theta = np.diag(diagonal)
    est.last_rescue_step = step_count


def step_estimator_and_id(
    step_count: int,
    dec: DecodedObs,
    prev_plant: PlantDecision | None,
    prev_t_out: float,
    prev_t_w: float,
    prev_comfort_now: bool,
    occ_holiday_active: bool,
    afternoon_empty_locked: bool,
    idx: IndexMaps,
    geom: PROMGeometry5State,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    cfg: PhysROMConfig,
) -> ZoneLTI5StateParams:
    del prev_t_w, idx
    if step_count <= 0:
        return params
    occupants_present = dec.num_occupants > 0.0 and not (
        occ_holiday_active or afternoon_empty_locked
    )
    if not occupants_present:
        est.d_occ.fill(0.0)

    current_params = params if params is not None else build_5state_params(geom, est.theta)

    if step_count == 1:
        q_hvac, q_exo, g_air, t_sup = _plant_inputs(
            prev_plant,
            geom,
            prev_comfort_now,
            est.d_occ,
            est.d_struct,
            dec.num_occupants if occupants_present else 0.0,
        )
        x_start = est.x_state.copy()
        predicted, p_next = _propagate_state_and_covariance(
            x_start,
            est.P_state,
            q_hvac,
            q_exo,
            prev_t_out,
            g_air,
            t_sup,
            current_params,
            geom,
        )
        est.x_state = predicted
        est.P_state = p_next
        est.pending = PendingStep5Node(
            x_start=x_start,
            x_prior=predicted.copy(),
            p_prior=p_next.copy(),
            t_obs=dec.zone_temps_k.copy(),
            t_out=prev_t_out,
            t_water=dec.t_water_k,
            q_hvac_air=q_hvac.copy(),
            q_exo=q_exo.copy(),
            g_air=g_air.copy(),
            t_sup=t_sup.copy(),
        )
        return current_params

    pending = est.pending
    if pending is None:
        q_hvac_init, q_exo_init, g_air_init, t_sup_init = _plant_inputs(
            prev_plant,
            geom,
            prev_comfort_now,
            est.d_occ,
            est.d_struct,
            dec.num_occupants if occupants_present else 0.0,
        )
        pending = PendingStep5Node(
            x_start=est.x_state.copy(),
            x_prior=est.x_state.copy(),
            p_prior=est.P_state.copy(),
            t_obs=dec.zone_temps_k.copy(),
            t_out=prev_t_out,
            t_water=dec.t_water_k,
            q_hvac_air=q_hvac_init.copy(),
            q_exo=q_exo_init.copy(),
            g_air=g_air_init.copy(),
            t_sup=t_sup_init.copy(),
        )

    x_post, p_post, innovation = _measurement_update(
        pending.x_prior, pending.p_prior, dec.zone_temps_k, geom
    )
    est.innov_rms = (
        float(np.sqrt(np.mean(innovation * innovation))) if innovation.size else 0.0
    )
    est.x_state = x_post
    est.P_state = p_post
    _append_history(est.history24, pending, dec.zone_temps_k)

    stiffness = (
        current_params.d_z0
        if current_params.d_z0 is not None
        else (current_params.c_core + current_params.c_perim) / DT_SEC
    )
    residual_w = innovation * stiffness
    if occupants_present and residual_w.size:
        occupancy_residual = residual_w - float(np.mean(residual_w))
        d_occ_cand = np.clip(
            cfg.d_occ_decay * est.d_occ + 0.035 * occupancy_residual, -160.0, 160.0
        )
        d_occ_cand -= float(np.mean(d_occ_cand))
        if np.all(np.isfinite(d_occ_cand)):
            est.d_occ = d_occ_cand
    else:
        est.d_occ.fill(0.0)
    structural_residual = residual_w - est.d_occ
    area = np.maximum(geom.area_m2, CV_AREA_M2)
    d_struct_cand = np.clip(
        cfg.d_struct_decay * est.d_struct + 0.035 * structural_residual / area,
        -cfg.d_struct_max_wm2,
        cfg.d_struct_max_wm2,
    )
    if np.all(np.isfinite(d_struct_cand)):
        est.d_struct = d_struct_cand

    if est.innov_rms > cfg.sobol_rescue_innov_k:
        est.high_innov_streak += 1
    else:
        est.high_innov_streak = 0
    base_stride = max(1, int(cfg.id_stride))
    eff_stride = (
        max(base_stride, int(cfg.id_settled_stride))
        if (step_count >= cfg.id_settled_step and est.innov_rms < cfg.id_settled_innov_k)
        else base_stride
    )
    if step_count >= cfg.id_start_step and step_count % eff_stride == 0:
        prev_updates = est.id_updates
        _unscented_parameter_update(est, pending, dec.zone_temps_k, geom, cfg)
        if est.id_updates != prev_updates or params is None:
            current_params = build_5state_params(geom, est.theta)
    if (
        est.high_innov_streak >= cfg.sobol_rescue_streak
        and step_count - est.last_rescue_step >= cfg.sobol_rescue_cooldown
    ):
        prev_z = est.theta.z_theta.copy()
        _sobol_rescue(step_count, est, geom, cfg)
        if not np.array_equal(est.theta.z_theta, prev_z) or params is None:
            current_params = build_5state_params(geom, est.theta)

    q_hvac, q_exo, g_air, t_sup = _plant_inputs(
        prev_plant,
        geom,
        prev_comfort_now,
        est.d_occ,
        est.d_struct,
        dec.num_occupants if occupants_present else 0.0,
    )
    x_start = est.x_state.copy()
    predicted, p_next = _propagate_state_and_covariance(
        x_start,
        est.P_state,
        q_hvac,
        q_exo,
        prev_t_out,
        g_air,
        t_sup,
        current_params,
        geom,
    )
    est.x_state = predicted
    est.P_state = p_next
    est.pending = PendingStep5Node(
        x_start=x_start,
        x_prior=predicted.copy(),
        p_prior=p_next.copy(),
        t_obs=dec.zone_temps_k.copy(),
        t_out=prev_t_out,
        t_water=dec.t_water_k,
        q_hvac_air=q_hvac.copy(),
        q_exo=q_exo.copy(),
        g_air=g_air.copy(),
        t_sup=t_sup.copy(),
    )
    return current_params
