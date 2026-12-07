"""3-Node Air-Mass-Wall Graph World Model (PIGR-WM), 5x5 DF-RLS, Bayesian Neural Linear, and H_cum BLAS LTI operators."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from .types import (
    CAP_AIR_HVAC,
    CAP_WATER,
    DT_SEC,
    KV_MAX_M3S_PER_SQRT_BAR,
    RHO_MASS_GRID,
    VAV_DESIGN_SP_PA,
    VAV_KV_MAX_M3H,
    VAV_MAX_DISCHARGE_K,
    VAV_MIN_DAMPER,
    VAV_MIN_FLOW_FLOOR_M3S,
    AHU_MAX_FLOW_M3S,
    DecodedObs,
    FluxRecord3Node,
    IndexMaps,
    LTIBlockOps,
    Pending3Node,
    PlantDecision,
    RCParams3Node,
    RLMPCConfig,
    WorldModelStateBundle,
    ZoneGeometry3Node,
)

_E0_4 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
_THETA_MIN = np.array([0.75, 0.35, 0.35, 0.35, 0.40], dtype=np.float64)
_THETA_MAX = np.array([1.60, 2.60, 2.85, 2.25, 2.00], dtype=np.float64)
_R_OBS = 9.0e-4
_TWO_PI_DAY = 2.0 * math.pi / 86400.0
_SIGMA_BETA_PRIOR = 5.0


def _silu_f32(x: np.ndarray) -> np.ndarray:
    x_safe = np.clip(x, -40.0, 40.0)
    return x * (1.0 / (1.0 + np.exp(-x_safe)))


def _layer_norm_f32(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def compute_3node_schur(
    rc: RCParams3Node,
    c_m_override: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute vectorized 3-Node Schur elimination terms (strictly SPD, 2-Node exact when c_w=0)."""
    c_eff_dt = rc.c_eff / DT_SEC
    c_m_use = rc.c_m if c_m_override is None else c_m_override
    c_m_dt = c_m_use / DT_SEC
    a_m = np.maximum(c_m_dt + rc.g_m, 1e-9)
    alpha_m = c_m_dt / a_m
    m_coup = alpha_m * rc.g_m

    has_ext = (rc.c_wall_0 > 0.0) & (rc.g_ext_0 > 0.0) & (rc.c_w > 0.0) & (rc.g_w_in > 0.0)
    c_w_dt = rc.c_w / DT_SEC
    a_w = np.where(has_ext, np.maximum(c_w_dt + rc.g_w_in + rc.g_w_out, 1e-9), 1.0)
    alpha_w = np.where(has_ext, c_w_dt / a_w, 0.0)
    beta_w = np.where(has_ext, rc.g_w_in / a_w, 0.0)
    gamma_w = np.where(has_ext, rc.g_w_out / a_w, 0.0)

    w_mem = np.where(has_ext, rc.g_w_in * alpha_w, 0.0)
    w_amb = np.where(has_ext, rc.g_w_in * gamma_w, rc.g_ext)
    d_z0_3 = c_eff_dt + m_coup + w_mem + w_amb + np.sum(rc.g_int, axis=1)
    return d_z0_3, m_coup, w_mem, w_amb, alpha_m, alpha_w, beta_w, gamma_w, has_ext


def refresh_rc_derived_3node(rc: RCParams3Node) -> None:
    """Recompute derived 3-Node thermal capacitances and conductances from theta & rho_m_hat."""
    rc.c_eff = rc.theta_glob[0] * rc.psi_ca * rc.c_air_0 + rc.theta_glob[1] * rc.c_int_w_fast_0
    rc.c_m = rc.rho_m_hat * rc.psi_cm * rc.c_slab_per_rho + rc.theta_glob[1] * rc.c_int_w_slow_0
    rc.c_w = rc.theta_zone_cw * rc.psi_cw * rc.c_wall_0
    rc.g_ext = rc.theta_zone_ext * rc.psi_gext * rc.g_ext_0
    has_ext = (rc.c_wall_0 > 0.0) & (rc.g_ext_0 > 0.0)
    rc.g_w_in = np.where(has_ext, rc.g_ext / np.maximum(rc.eta_w, 1e-6), 0.0)
    rc.g_w_out = np.where(has_ext, rc.g_ext / np.maximum(1.0 - rc.eta_w, 1e-6), 0.0)
    g_int = rc.theta_glob[4] * rc.psi_gint * rc.g_int_0
    g_int = 0.5 * (g_int + g_int.T)
    np.fill_diagonal(g_int, 0.0)
    rc.g_int = g_int


def _cholesky_solve_system(
    d_diag: np.ndarray,
    g_int: np.ndarray,
    rhs: np.ndarray,
    chol_l: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Solve (diag(d_diag) - g_int) x = rhs via fast diagonal path or Cholesky factorization."""
    v_zones = int(d_diag.size)
    if v_zones == 0:
        return np.empty(0, dtype=np.float64), chol_l
    if chol_l is None and (not np.any(g_int)):
        return rhs / np.maximum(d_diag, 1e-9), None
    if chol_l is None:
        a_sys = -g_int.copy()
        idx_d = np.arange(v_zones)
        a_sys[idx_d, idx_d] = d_diag
        a_sys = 0.5 * (a_sys + a_sys.T)
        try:
            chol_l = np.linalg.cholesky(a_sys)
        except np.linalg.LinAlgError:
            chol_l = None
    if chol_l is not None:
        y_tmp = np.linalg.solve(chol_l, rhs)
        x_sol = np.linalg.solve(chol_l.T, y_tmp)
        return x_sol, chol_l
    a_fallback = -g_int.copy()
    idx_d = np.arange(v_zones)
    a_fallback[idx_d, idx_d] = np.maximum(d_diag, 1e-9)
    try:
        return np.linalg.solve(a_fallback, rhs), None
    except np.linalg.LinAlgError:
        return rhs / np.maximum(d_diag, 1e-9), None


def _propagate_3node_mmae_batch(
    t_air_mmae: np.ndarray,
    t_mass_mmae: np.ndarray,
    t_wall_mmae: np.ndarray,
    d_tot: np.ndarray,
    flux: FluxRecord3Node,
    rc: RCParams3Node,
    zone_to_ahu: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 5-hypothesis MMAE 3-Node step using diagonal shortcut or single (5, V, V) batch solve."""
    v_zones = int(rc.c_eff.size)
    if v_zones == 0:
        return t_air_mmae.copy(), t_mass_mmae.copy(), t_wall_mmae.copy()

    rho_grid = np.asarray(RHO_MASS_GRID, dtype=np.float64)[:, None]  # (5, 1)
    c_m_h = rho_grid * (rc.psi_cm * rc.c_slab_per_rho)[None, :] + (rc.theta_glob[1] * rc.c_int_w_slow_0)[None, :]
    c_m_dt = c_m_h / DT_SEC
    g_m_b = rc.g_m[None, :]
    alpha_m = c_m_dt / np.maximum(c_m_dt + g_m_b, 1e-9)
    m_coup = alpha_m * g_m_b

    _, _, w_mem, w_amb, _, alpha_w, beta_w, gamma_w, has_ext = compute_3node_schur(rc)
    c_eff_dt = rc.c_eff / DT_SEC
    g_int_row = np.sum(rc.g_int, axis=1)
    base_diag = c_eff_dt + w_mem + w_amb + g_int_row + flux.g_air
    d_diag = base_diag[None, :] + m_coup  # (5, V)

    t_sup_zone = flux.t_sup[zone_to_ahu]
    rhs_common = (
        w_amb * flux.t_out
        + flux.g_air * t_sup_zone
        + flux.q_reheat
        + flux.q_int
        + flux.q_occ_est
        + d_tot
    )
    rhs = (
        c_eff_dt[None, :] * t_air_mmae
        + m_coup * t_mass_mmae
        + w_mem[None, :] * t_wall_mmae
        + rhs_common[None, :]
    )

    if not np.any(rc.g_int):
        t_air_next = rhs / np.maximum(d_diag, 1e-9)
    else:
        a_batch = np.broadcast_to(-rc.g_int[None, :, :], (5, v_zones, v_zones)).copy()
        idx_d = np.arange(v_zones)
        a_batch[:, idx_d, idx_d] = d_diag
        try:
            t_air_next = np.linalg.solve(a_batch, rhs[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            t_air_next = rhs / np.maximum(d_diag, 1e-9)

    t_air_next = np.clip(t_air_next, 180.0, 360.0)
    t_mass_next = np.clip(alpha_m * t_mass_mmae + (1.0 - alpha_m) * t_air_next, 200.0, 360.0)
    t_wall_next = np.where(
        has_ext[None, :],
        np.clip(
            alpha_w[None, :] * t_wall_mmae + beta_w[None, :] * t_air_next + (gamma_w * flux.t_out)[None, :],
            180.0,
            360.0,
        ),
        t_air_next,
    )
    return t_air_next, t_mass_next, t_wall_next


def propagate_3node_step(
    t_air: np.ndarray,
    t_mass: np.ndarray,
    t_wall: np.ndarray,
    d_tot: np.ndarray,
    flux: FluxRecord3Node,
    rc: RCParams3Node,
    zone_to_ahu: np.ndarray,
    c_m_override: np.ndarray | None = None,
    extra_rhs_w: np.ndarray | None = None,
    chol_l: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Propagate 3-Node Air-Mass-Wall Backward-Euler M-matrix state one step forward."""
    d_z0_3, m_coup, w_mem, w_amb, alpha_m, alpha_w, beta_w, gamma_w, has_ext = compute_3node_schur(
        rc, c_m_override=c_m_override
    )
    c_eff_dt = rc.c_eff / DT_SEC
    d_diag = d_z0_3 + flux.g_air

    t_sup_zone = flux.t_sup[zone_to_ahu]
    rhs = (
        c_eff_dt * t_air
        + m_coup * t_mass
        + w_mem * t_wall
        + w_amb * flux.t_out
        + flux.g_air * t_sup_zone
        + flux.q_reheat
        + flux.q_int
        + flux.q_occ_est
        + d_tot
    )
    if extra_rhs_w is not None:
        rhs = rhs + extra_rhs_w

    t_air_next, chol_l = _cholesky_solve_system(d_diag, rc.g_int, rhs, chol_l=chol_l)
    t_air_next = np.clip(t_air_next, 180.0, 360.0)
    t_mass_next = np.clip(alpha_m * t_mass + (1.0 - alpha_m) * t_air_next, 200.0, 360.0)
    t_wall_next = np.where(
        has_ext,
        np.clip(alpha_w * t_wall + beta_w * t_air_next + gamma_w * flux.t_out, 180.0, 360.0),
        t_air_next,
    )
    return t_air_next, t_mass_next, t_wall_next, chol_l


def reconstruct_step_flux(
    plant_prev: PlantDecision,
    dec_next: DecodedObs,
    t_air_start: np.ndarray,
    t_out_start: float,
    t_w_start: float,
    comfort_start: bool,
    idx: IndexMaps,
    ahu_max_flows: np.ndarray,
    area_m2: np.ndarray,
) -> FluxRecord3Node:
    """Reconstruct exact HVAC, reheat, internal, and occupancy fluxes on [t_m, t_{m+1})."""
    v_zones = idx.V
    k_ahus = idx.K

    d_eff = np.where(
        idx.obs_zone_damper_idx >= 0,
        dec_next.zone_dampers,
        plant_prev.zone_damper,
    )
    d_eff = np.maximum(d_eff, VAV_MIN_DAMPER)

    u_rh = np.where(
        idx.obs_zone_reheat_idx >= 0,
        dec_next.zone_reheats,
        plant_prev.zone_reheat_valve,
    )
    u_rh = np.clip(u_rh, 0.0, 1.0)
    v_max_zone = dec_next.zone_max_flows

    ahu_run = (np.asarray(plant_prev.ahu_run, dtype=np.int32) > 0).astype(np.int32)
    t_sup = np.empty(k_ahus, dtype=np.float64)
    v_dot_actual = np.full(v_zones, VAV_MIN_FLOW_FLOOR_M3S, dtype=np.float64)

    for a_idx in range(k_ahus):
        zones_a = idx.ahu_zone_slices[a_idx]
        if zones_a.size == 0:
            t_sup[a_idx] = t_out_start
            continue

        flow_meas = float(dec_next.ahu_flows_m3s[a_idx])
        if flow_meas > ahu_max_flows[a_idx] + 1e-2:
            ahu_max_flows[a_idx] = flow_meas

        if ahu_run[a_idx] == 0:
            v_unres_a = np.full(zones_a.size, VAV_MIN_FLOW_FLOOR_M3S, dtype=np.float64)
            v_actual_a = v_unres_a
        else:
            p_st = max(float(plant_prev.ahu_p_st_pa[a_idx]), 200.0)
            v_unres_a = np.maximum(
                d_eff[zones_a] * v_max_zone[zones_a] * np.sqrt(p_st / VAV_DESIGN_SP_PA),
                VAV_MIN_FLOW_FLOOR_M3S,
            )
            sum_unres = float(np.sum(v_unres_a))
            if 0.1 < flow_meas < sum_unres - 1e-2:
                ahu_max_flows[a_idx] = flow_meas
            alpha_a = min(1.0, float(ahu_max_flows[a_idx]) / max(sum_unres, 1e-9))
            v_actual_a = alpha_a * v_unres_a

        v_dot_actual[zones_a] = v_actual_a
        t_ret_a = float(
            np.dot(v_unres_a, t_air_start[zones_a]) / max(float(np.sum(v_unres_a)), 1e-12)
        )
        r_eff = float(np.clip(plant_prev.ahu_recirc[a_idx], 0.0, 0.70))
        t_mix_a = r_eff * t_ret_a + (1.0 - r_eff) * t_out_start
        if ahu_run[a_idx] > 0:
            t_sup[a_idx] = min(t_mix_a, float(plant_prev.ahu_t_sp_k[a_idx]))
        else:
            t_sup[a_idx] = t_mix_a

    g_air = CAP_AIR_HVAC * v_dot_actual

    k_v = VAV_KV_MAX_M3H * u_rh
    k_v_sum = float(np.sum(k_v))
    q_reheat = np.zeros(v_zones, dtype=np.float64)
    if int(plant_prev.hws_run) > 0 and k_v_sum > 1e-12 and float(plant_prev.hws_dp_bar) > 0.0:
        v_w_tot = (k_v_sum / 3600.0) * np.sqrt(max(float(plant_prev.hws_dp_bar), 0.0))
        v_w_zone = v_w_tot * (k_v / k_v_sum)
        c_w = CAP_WATER * v_w_zone
        c_a = g_air
        eps_raw = np.minimum(1.0, c_w / np.maximum(c_a, 1e-9))
        t_sup_zone = t_sup[idx.zone_to_ahu]
        gap = t_w_start - t_sup_zone
        eps_eff = np.where(
            gap > 0.0,
            np.minimum(
                eps_raw,
                np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup_zone) / np.maximum(gap, 1e-9),
            ),
            eps_raw,
        )
        q_reheat = np.where(gap > 0.0, eps_eff * c_a * gap, 0.0)

    q_int = (10.0 if comfort_start else 2.0) * area_m2
    q_occ_est = np.full(
        v_zones,
        70.0 * (float(dec_next.num_occupants) / max(float(v_zones), 1.0)),
        dtype=np.float64,
    )

    return FluxRecord3Node(
        t_out=float(t_out_start),
        t_w=float(t_w_start),
        comfort_now=bool(comfort_start),
        n_occ_tot=float(dec_next.num_occupants),
        ahu_run=ahu_run,
        t_sup=t_sup,
        g_air=g_air,
        q_reheat=q_reheat,
        q_int=q_int,
        q_occ_est=q_occ_est,
    )


def _build_phi_lin_5(
    t_air_end: np.ndarray,
    t_air_start: np.ndarray,
    t_wall_end: np.ndarray,
    t_wall_start: np.ndarray,
    t_out_interval: float,
    rc: RCParams3Node,
    area_m2: np.ndarray,
) -> np.ndarray:
    """Build causal 5-column physical basis Phi_lin [W/m^2] matching air+wall energy conservation."""
    area = np.maximum(area_m2, 1e-6)
    has_ext = (rc.c_wall_0 > 0.0) & (rc.g_ext_0 > 0.0)
    dt_air = t_air_end - t_air_start
    dt_wall = t_wall_end - t_wall_start

    phi0 = (rc.psi_ca * rc.c_air_0 / (DT_SEC * area)) * dt_air
    phi1 = (rc.c_int_w_fast_0 / (DT_SEC * area)) * dt_air
    phi2 = np.where(has_ext, (rc.psi_cw * rc.c_wall_0 / (DT_SEC * area)) * dt_wall, 0.0)
    phi3 = np.where(
        has_ext,
        (rc.psi_gext * rc.g_ext_0 / (np.maximum(1.0 - rc.eta_w, 1e-6) * area))
        * (t_wall_end - t_out_interval),
        (rc.psi_gext * rc.g_ext_0 / area) * (t_air_end - t_out_interval),
    )
    g_int_tilde = 0.5 * (rc.psi_gint * rc.g_int_0 + (rc.psi_gint * rc.g_int_0).T)
    np.fill_diagonal(g_int_tilde, 0.0)
    phi4 = (np.sum(g_int_tilde, axis=1) * t_air_end - (g_int_tilde @ t_air_end)) / area
    return np.column_stack((phi0, phi1, phi2, phi3, phi4))


def orthogonal_project_tikhonov(
    vec: np.ndarray,
    phi_lin: np.ndarray,
    eps: float = 1e-3,
) -> np.ndarray:
    """Column-normalized Tikhonov orthogonal projection v - Phi_tilde c (rank-loss safe)."""
    if vec.size == 0 or phi_lin.size == 0:
        return vec.copy()
    col_norms = np.linalg.norm(phi_lin, axis=0)
    active = col_norms > 1e-8
    if not np.any(active):
        return vec.copy()
    phi_tilde = np.zeros_like(phi_lin, dtype=np.float64)
    phi_tilde[:, active] = phi_lin[:, active] / col_norms[active][None, :]
    n_cols = phi_tilde.shape[1]
    gram = phi_tilde.T @ phi_tilde + float(eps) * np.eye(n_cols, dtype=np.float64)
    rhs = phi_tilde.T @ vec
    try:
        coeff = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coeff = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    return vec - (phi_tilde @ coeff)


def _propagate_cov_4x4(
    p_cur: np.ndarray,
    g_air: np.ndarray,
    rc: RCParams3Node,
    n_occ_tot: float,
    v_zones: int,
    m_occ_hat: float,
    cfg: RLMPCConfig,
) -> np.ndarray:
    """Propagate per-zone 4x4 Kalman covariance P through linearized 3-Node + d_struct Jacobian."""
    if v_zones == 0:
        return p_cur.copy()
    d_z0_3, m_coup, w_mem, _, alpha_m, alpha_w, beta_w, _, has_ext = compute_3node_schur(rc)
    c_eff_dt = rc.c_eff / DT_SEC
    d_z = np.maximum(d_z0_3 + g_air, 1e-9)

    f00 = c_eff_dt / d_z
    f01 = m_coup / d_z
    f02 = w_mem / d_z
    f03 = 1.0 / d_z
    one_m_am = 1.0 - alpha_m

    f_mat = np.zeros((v_zones, 4, 4), dtype=np.float64)
    f_mat[:, 0, 0] = f00
    f_mat[:, 0, 1] = f01
    f_mat[:, 0, 2] = f02
    f_mat[:, 0, 3] = f03

    f_mat[:, 1, 0] = one_m_am * f00
    f_mat[:, 1, 1] = alpha_m + one_m_am * f01
    f_mat[:, 1, 2] = one_m_am * f02
    f_mat[:, 1, 3] = one_m_am * f03

    f_mat[:, 2, 0] = beta_w * f00
    f_mat[:, 2, 1] = beta_w * f01
    f_mat[:, 2, 2] = alpha_w + beta_w * f02
    f_mat[:, 2, 3] = beta_w * f03

    f_mat[:, 3, 3] = float(cfg.d_struct_decay)

    p_next = np.einsum("vij,vjk,vlk->vil", f_mat, p_cur, f_mat)
    partial_occ = 0.0 < n_occ_tot < (max(m_occ_hat, 1.0) * float(v_zones) - 1e-6)
    q_t = 0.04**2 + (0.03**2 if partial_occ else 0.0)
    q_tm = 0.02**2
    q_tw = np.where(has_ext, 0.05**2, 0.01**2)
    q_d = (12.0 if partial_occ else 5.0) ** 2

    p_next[:, 0, 0] += q_t
    p_next[:, 1, 1] += q_tm
    p_next[:, 2, 2] += q_tw
    p_next[:, 3, 3] += q_d
    return 0.5 * (p_next + p_next.swapaxes(1, 2))


def _update_5x5_df_rls(
    t_obs_km1: np.ndarray,
    t_air_start: np.ndarray,
    t_mass_post: np.ndarray,
    t_wall_post: np.ndarray,
    t_wall_start: np.ndarray,
    flux_prev: FluxRecord3Node,
    idx: IndexMaps,
    rc: RCParams3Node,
    wm_state: WorldModelStateBundle,
    area_m2: np.ndarray,
    cfg: RLMPCConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Update 5x5 global DF-RLS + (V,2,2) local shrinkage strictly from clean energy target y_clean."""
    v_zones = idx.V
    area = np.maximum(area_m2, 1e-6)
    t_sup_zone = flux_prev.t_sup[idx.zone_to_ahu]
    y_num = (
        flux_prev.g_air * (t_sup_zone - t_obs_km1)
        + flux_prev.q_reheat
        + flux_prev.q_int
        + flux_prev.q_occ_est
        + rc.g_m * (t_mass_post - t_obs_km1)
    )
    y_clean = y_num / area

    phi = _build_phi_lin_5(
        t_air_end=t_obs_km1,
        t_air_start=t_air_start,
        t_wall_end=t_wall_post,
        t_wall_start=t_wall_start,
        t_out_interval=flux_prev.t_out,
        rc=rc,
        area_m2=area,
    )

    phi_norm = np.linalg.norm(phi, axis=1)
    act_mask = phi_norm > cfg.rls_min_phi_norm

    e_frozen = y_clean - (phi @ rc.theta_glob)
    w = np.minimum(1.0, cfg.rls_huber_wm2 / np.maximum(np.abs(e_frozen), 1e-9))

    if np.any(act_mask):
        phi_act = phi[act_mask]
        w_act = w[act_mask]
        e_act = e_frozen[act_mask]

        weighted_phi = phi_act * w_act[:, None]
        g_step = (weighted_phi.T @ phi_act) / float(max(v_zones, 1))
        g_step = 0.5 * (g_step + g_step.T)
        rhs_step = (weighted_phi.T @ e_act) / float(max(v_zones, 1))

        # Whitened Kulhavy directional forgetting (invariant to V & zone permutation)
        r_sym = 0.5 * (wm_state.R_glob + wm_state.R_glob.T)
        eigvals, eigvecs = np.linalg.eigh(r_sym)
        eigvals = np.maximum(eigvals, 1e-8)
        r_half = (eigvecs * np.sqrt(eigvals)[None, :]) @ eigvecs.T

        m_mat = r_half @ g_step @ r_half
        m_mat = 0.5 * (m_mat + m_mat.T)
        sigma, v_m = np.linalg.eigh(m_mat)
        sigma = np.maximum(sigma, 0.0)
        lam_eff = 1.0 - (1.0 - cfg.lambda_df) * (sigma / (sigma + 1.0))
        r_tilde = r_half @ ((v_m * lam_eff[None, :]) @ v_m.T) @ r_half

        leak_r0 = 1e-4 * wm_state.R_glob_0
        r_new = 0.5 * (r_tilde + r_tilde.T) + g_step + leak_r0
        rhs_glob = rhs_step + leak_r0 @ (np.ones(5, dtype=np.float64) - rc.theta_glob)
        try:
            delta_theta = np.linalg.solve(r_new, rhs_glob)
        except np.linalg.LinAlgError:
            delta_theta = rhs_glob / np.maximum(np.diag(r_new), 1e-6)

        rc.theta_glob = np.clip(rc.theta_glob + delta_theta, _THETA_MIN, _THETA_MAX)
        wm_state.R_glob = r_new
        wm_state.rls_updates += 1

        # Local (V, 2, 2) shrinkage on [theta_zone_cw, theta_zone_ext] = columns 2:4 of Phi
        r_loc = (
            y_clean
            - rc.theta_glob[0] * phi[:, 0]
            - rc.theta_glob[1] * phi[:, 1]
            - rc.theta_glob[4] * phi[:, 4]
        )
        phi_loc_act = phi[act_mask, 2:4]
        w_act_arr = w[act_mask]
        wm_state.h_zone[act_mask] = 0.99 * wm_state.h_zone[act_mask] + (
            w_act_arr[:, None, None] * (phi_loc_act[:, :, None] * phi_loc_act[:, None, :])
        )
        wm_state.g_zone[act_mask] = 0.99 * wm_state.g_zone[act_mask] + (
            (w_act_arr * r_loc[act_mask])[:, None] * phi_loc_act
        )

    tau_shrink = 50.0
    h_reg = wm_state.h_zone.copy()
    h_reg[:, 0, 0] += tau_shrink
    h_reg[:, 1, 1] += tau_shrink
    rhs_loc = wm_state.g_zone + tau_shrink * rc.theta_glob[2:4][None, :]

    det = h_reg[:, 0, 0] * h_reg[:, 1, 1] - h_reg[:, 0, 1] * h_reg[:, 1, 0]
    det_safe = np.maximum(det, 1e-12)
    th_cw_loc = (h_reg[:, 1, 1] * rhs_loc[:, 0] - h_reg[:, 0, 1] * rhs_loc[:, 1]) / det_safe
    th_ext_loc = (h_reg[:, 0, 0] * rhs_loc[:, 1] - h_reg[:, 1, 0] * rhs_loc[:, 0]) / det_safe

    lo_cw = max(float(_THETA_MIN[2]), 0.5 * float(rc.theta_glob[2]))
    hi_cw = min(float(_THETA_MAX[2]), 1.5 * float(rc.theta_glob[2]))
    lo_ext = max(float(_THETA_MIN[3]), 0.5 * float(rc.theta_glob[3]))
    hi_ext = min(float(_THETA_MAX[3]), 1.5 * float(rc.theta_glob[3]))

    rc.theta_zone_cw = np.clip(th_cw_loc, lo_cw, hi_cw)
    rc.theta_zone_ext = np.clip(th_ext_loc, lo_ext, hi_ext)

    theta_zone_vec = (
        rc.theta_glob[0] * phi[:, 0]
        + rc.theta_glob[1] * phi[:, 1]
        + rc.theta_zone_cw * phi[:, 2]
        + rc.theta_zone_ext * phi[:, 3]
        + rc.theta_glob[4] * phi[:, 4]
    )
    e_post = y_clean - theta_zone_vec
    return y_clean, phi, e_post


class ResDynNet:
    """Pure-NumPy GraphDiff + Intra-AHU SetAttn + DeepSets SNGP residual basis network (float32)."""

    def __init__(self, weights: Mapping[str, np.ndarray] | None = None) -> None:
        required = (
            "wm/dyn_stat_proj_w",
            "wm/dyn_in_w",
            "wm/dyn_gd_w",
            "wm/dyn_attn_wq",
            "wm/dyn_attn_wv",
            "wm/dyn_attn_wo",
            "wm/dyn_ds_w",
            "wm/dyn_up_w",
            "wm/dyn_ln_g",
            "wm/dyn_phi_w",
            "wm/dyn_aleo_w",
        )
        self.has_weights = weights is not None and all(k in weights for k in required)
        if self.has_weights and weights is not None:
            self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items() if k.startswith("wm/dyn_")}
            self.x_mean = np.asarray(
                weights.get("wm/dyn_x_mean", np.zeros(24, dtype=np.float32)), dtype=np.float32
            ).ravel()
            self.x_std = np.maximum(
                np.asarray(weights.get("wm/dyn_x_std", np.ones(24, dtype=np.float32)), dtype=np.float32).ravel(),
                np.float32(1e-4),
            )
            self.beta_prior = np.asarray(
                weights.get("wm/dyn_beta_prior", np.zeros(13, dtype=np.float64)), dtype=np.float64
            ).ravel()
        else:
            self.w = {}
            self.x_mean = np.zeros(24, dtype=np.float32)
            self.x_std = np.ones(24, dtype=np.float32)
            self.beta_prior = np.zeros(13, dtype=np.float64)

    @staticmethod
    def extract_dyn_features_24d(
        t_air: np.ndarray,
        t_mass: np.ndarray,
        t_wall: np.ndarray,
        t_out: float,
        dt_obs_1step: np.ndarray,
        g_air: np.ndarray,
        t_sup_zone: np.ndarray,
        q_reheat: np.ndarray,
        q_int: np.ndarray,
        q_occ: np.ndarray,
        d_struct: np.ndarray,
        d_occ: np.ndarray,
        sec_of_day: float,
        rc: RCParams3Node,
        geom: ZoneGeometry3Node,
    ) -> np.ndarray:
        """Build 24D dimensionless residual features matching SPEC.MD training/inference table."""
        v_zones = int(t_air.size)
        if v_zones == 0:
            return np.zeros((0, 24), dtype=np.float32)
        area = np.maximum(geom.area_m2, 1.0)
        ang = _TWO_PI_DAY * float(sec_of_day)
        sin_hod = math.sin(ang)
        cos_hod = math.cos(ang)

        feats = np.empty((v_zones, 24), dtype=np.float32)
        feats[:, 0] = (t_air - 295.0) / 5.0
        feats[:, 1] = (t_mass - 295.0) / 5.0
        feats[:, 2] = (t_wall - t_air) / 10.0
        feats[:, 3] = (t_air - float(t_out)) / 20.0
        feats[:, 4] = (float(t_out) - 285.0) / 20.0
        feats[:, 5] = np.clip(dt_obs_1step, -5.0, 5.0)
        feats[:, 6] = (g_air / area) / 20.0
        feats[:, 7] = (g_air * (t_sup_zone - t_air) / area) / 50.0
        feats[:, 8] = (q_reheat / area) / 50.0
        feats[:, 9] = (q_int / area) / 10.0
        feats[:, 10] = (q_occ / area) / 10.0
        feats[:, 11] = d_struct / (10.0 * area)
        feats[:, 12] = d_occ / (10.0 * area)
        feats[:, 13:17] = geom.boundary_exposure
        feats[:, 17] = np.log(area / 100.0)
        feats[:, 18] = (float(rc.rho_m_hat) - 20.0) / 10.0
        feats[:, 19] = float(rc.theta_glob[0]) - 1.0
        feats[:, 20] = float(rc.theta_glob[2]) - 1.0
        feats[:, 21] = rc.theta_zone_ext - 1.0
        feats[:, 22] = sin_hod
        feats[:, 23] = cos_hod
        return feats

    def forward(
        self,
        e_stat: np.ndarray,
        x_dyn_24: np.ndarray,
        geom: ZoneGeometry3Node,
        idx: IndexMaps,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (h_wm_shared (V,32) f32, phi_k (V,13) f64, sigma_aleo_sq (V,) f64)."""
        v_zones = int(x_dyn_24.shape[0])
        if v_zones == 0:
            return (
                np.zeros((0, 32), dtype=np.float32),
                np.zeros((0, 13), dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
        if not self.has_weights:
            phi_fb = np.zeros((v_zones, 13), dtype=np.float64)
            phi_fb[:, -1] = 1.0
            return (
                np.zeros((v_zones, 32), dtype=np.float32),
                phi_fb,
                np.full(v_zones, 0.01, dtype=np.float64),
            )

        w = self.w
        e_proj = _silu_f32(e_stat @ w["wm/dyn_stat_proj_w"] + w["wm/dyn_stat_proj_b"])
        x_norm = (x_dyn_24 - self.x_mean[None, :]) / self.x_std[None, :]
        x_in = np.concatenate((e_proj, x_norm), axis=1).astype(np.float32, copy=False)

        h1 = _silu_f32(x_in @ w["wm/dyn_in_w"] + w["wm/dyn_in_b"])

        # 1-hop GraphDiff
        h_nbr = geom.w_adj @ h1
        h_gd = h1 + _silu_f32((h_nbr - h1) @ w["wm/dyn_gd_w"] + w["wm/dyn_gd_b"])

        # Intra-AHU 2-head SetAttn padded to (K, M_slot >= 10, 32)
        k_ahus = idx.K
        if k_ahus > 0:
            max_z = max((int(s.size) for s in idx.ahu_zone_slices), default=0)
            m_slot = max(10, max_z)
            h_pad = np.zeros((k_ahus, m_slot, 32), dtype=np.float32)
            valid_mask = np.zeros((k_ahus, m_slot), dtype=bool)
            for a_idx, z_s in enumerate(idx.ahu_zone_slices):
                n_a = int(z_s.size)
                if n_a > 0:
                    h_pad[a_idx, :n_a] = h_gd[z_s]
                    valid_mask[a_idx, :n_a] = True

            q = (h_pad @ w["wm/dyn_attn_wq"] + w["wm/dyn_attn_bq"]).reshape(k_ahus, m_slot, 2, 8).transpose(0, 2, 1, 3)
            k = (h_pad @ w["wm/dyn_attn_wk"] + w["wm/dyn_attn_bk"]).reshape(k_ahus, m_slot, 2, 8).transpose(0, 2, 1, 3)
            v = (h_pad @ w["wm/dyn_attn_wv"] + w["wm/dyn_attn_bv"]).reshape(k_ahus, m_slot, 2, 16).transpose(0, 2, 1, 3)

            scores = np.matmul(q, k.swapaxes(-1, -2)) * np.float32(1.0 / math.sqrt(8.0))
            scores = np.where(valid_mask[:, None, None, :], scores, np.float32(-1e9))
            s_max = np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores - s_max) * valid_mask[:, None, None, :]
            attn_w = exp_s / np.maximum(np.sum(exp_s, axis=-1, keepdims=True), np.float32(1e-12))
            ctx = np.matmul(attn_w, v).transpose(0, 2, 1, 3).reshape(k_ahus, m_slot, 32)
            ctx_proj = ctx @ w["wm/dyn_attn_wo"] + w["wm/dyn_attn_bo"]

            h_attn = np.zeros((v_zones, 32), dtype=np.float32)
            for a_idx, z_s in enumerate(idx.ahu_zone_slices):
                n_a = int(z_s.size)
                if n_a > 0:
                    h_attn[z_s] = ctx_proj[a_idx, :n_a]
        else:
            h_attn = h_gd

        # DeepSets building pooling
        b_mean = np.mean(h_attn, axis=0, keepdims=True)
        h_bld_proj = _silu_f32(b_mean @ w["wm/dyn_ds_w"] + w["wm/dyn_ds_b"])

        fused_in = np.concatenate((h1, h_gd, h_attn + h_bld_proj), axis=1)
        h_up = h1 + _silu_f32(fused_in @ w["wm/dyn_up_w"] + w["wm/dyn_up_b"])
        h_wm_shared = _layer_norm_f32(h_up, w["wm/dyn_ln_g"], w["wm/dyn_ln_b"]).astype(np.float32, copy=False)

        phi_12 = np.tanh(h_wm_shared @ w["wm/dyn_phi_w"] + w["wm/dyn_phi_b"]).astype(np.float64)
        phi_k = np.concatenate((phi_12, np.ones((v_zones, 1), dtype=np.float64)), axis=1)
        log_var = np.clip(
            (h_wm_shared @ w["wm/dyn_aleo_w"] + w["wm/dyn_aleo_b"]).ravel().astype(np.float64),
            -12.0,
            4.0,
        )
        sigma_aleo_sq = np.exp(log_var)
        return h_wm_shared, phi_k, sigma_aleo_sq


def init_world_model_state(
    t_obs_0: np.ndarray,
    t_out_0: float,
    sec_of_day_0: float,
    rc: RCParams3Node,
    geom: ZoneGeometry3Node,
    idx: IndexMaps,
    ahu_max_flows: np.ndarray,
    dyn_net: ResDynNet | None = None,
    cfg: RLMPCConfig | None = None,
) -> WorldModelStateBundle:
    """Initialize delayed 3-Node Kalman (4x4), MMAE, 5x5 DF-RLS, Bayesian Neural Linear, and h_wm_shared."""
    t0 = np.asarray(t_obs_0, dtype=np.float64).copy()
    v_zones = int(t0.size)
    has_ext = (rc.c_wall_0 > 0.0) & (rc.g_ext_0 > 0.0)
    t_wall_0 = np.where(has_ext, rc.eta_w * float(t_out_0) + (1.0 - rc.eta_w) * t0, t0)

    p0 = np.zeros((v_zones, 4, 4), dtype=np.float64)
    if v_zones > 0:
        p0[:, 0, 0] = 0.05**2
        p0[:, 1, 1] = 0.25**2
        p0[:, 2, 2] = 1.00**2
        p0[:, 3, 3] = 10.0**2

    r_glob_0 = np.diag(np.array([2.0, 1.0, 4.0, 0.5, 0.5], dtype=np.float64))
    lambda_init = (1.0 / (_SIGMA_BETA_PRIOR**2)) * np.eye(13, dtype=np.float64)
    beta_prior = (
        dyn_net.beta_prior.copy()
        if (dyn_net is not None and dyn_net.has_weights)
        else np.zeros(13, dtype=np.float64)
    )
    eta_init = lambda_init @ beta_prior

    zeros_v = np.zeros(v_zones, dtype=np.float64)
    if dyn_net is not None and v_zones > 0:
        t_sup_0 = np.full(v_zones, float(t_out_0), dtype=np.float64)
        q_int_0 = 2.0 * geom.area_m2
        x_dyn_0 = ResDynNet.extract_dyn_features_24d(
            t_air=t0,
            t_mass=t0,
            t_wall=t_wall_0,
            t_out=t_out_0,
            dt_obs_1step=zeros_v,
            g_air=zeros_v,
            t_sup_zone=t_sup_0,
            q_reheat=zeros_v,
            q_int=q_int_0,
            q_occ=zeros_v,
            d_struct=zeros_v,
            d_occ=zeros_v,
            sec_of_day=sec_of_day_0,
            rc=rc,
            geom=geom,
        )
        h_wm_0, phi_0, sigma_aleo_0 = dyn_net.forward(rc.e_stat, x_dyn_0, geom, idx)
    else:
        h_wm_0 = np.zeros((v_zones, 32), dtype=np.float32)
        phi_0 = np.zeros((v_zones, 13), dtype=np.float64)
        if v_zones > 0:
            phi_0[:, -1] = 1.0
        sigma_aleo_0 = np.full(v_zones, 0.01, dtype=np.float64)

    d_z0_3, _, _, _, _, _, _, _, _ = compute_3node_schur(rc)
    area = np.maximum(geom.area_m2, 1.0)
    sigma_t_0 = np.clip(
        np.sqrt(p0[:, 0, 0] + ((area / np.maximum(d_z0_3, 1.0)) ** 2) * sigma_aleo_0),
        0.03,
        3.0,
    ) if v_zones > 0 else np.zeros(0, dtype=np.float64)

    return WorldModelStateBundle(
        t_air=t0.copy(),
        t_mass=t0.copy(),
        t_wall=t_wall_0.copy(),
        d_struct=np.zeros(v_zones, dtype=np.float64),
        d_occ=np.zeros(v_zones, dtype=np.float64),
        P=p0,
        t_air_mmae=np.broadcast_to(t0[None, :], (5, v_zones)).copy(),
        t_mass_mmae=np.broadcast_to(t0[None, :], (5, v_zones)).copy(),
        t_wall_mmae=np.broadcast_to(t_wall_0[None, :], (5, v_zones)).copy(),
        mmae_log_probs=np.zeros(5, dtype=np.float64),
        pending=None,
        R_glob=r_glob_0.copy(),
        R_glob_0=r_glob_0,
        h_zone=np.zeros((v_zones, 2, 2), dtype=np.float64),
        g_zone=np.zeros((v_zones, 2), dtype=np.float64),
        rls_updates=0,
        Lambda_nl=lambda_init,
        eta_nl=eta_init,
        beta_nl=np.zeros(13, dtype=np.float64),
        nl_updates=0,
        h_wm_shared=h_wm_0,
        phi_k=phi_0,
        sigma_aleo_sq=sigma_aleo_0,
        sigma_epi_sq=np.zeros(v_zones, dtype=np.float64),
        sigma_t=sigma_t_0,
        gamma_trust_wm=np.zeros(v_zones, dtype=np.float64),
        kalman_innov_bar=0.0,
        ahu_max_flows=np.asarray(ahu_max_flows, dtype=np.float64).copy(),
        prev_t_obs=t0.copy(),
    )


def _zero_sum_bounded_occ(
    d_raw: np.ndarray,
    n_occ_tot: float,
    m_occ_hat: float,
) -> np.ndarray:
    """Enforce sum(d_occ) == 0 and box [-70*n_bar, 70*(m_occ - n_bar)] by radial scaling."""
    v_zones = int(d_raw.size)
    if v_zones <= 1:
        return np.zeros(v_zones, dtype=np.float64)
    n_bar = float(n_occ_tot) / float(v_zones)
    lo = -70.0 * n_bar
    hi = 70.0 * max(float(m_occ_hat) - n_bar, 0.0)
    if lo >= -1e-9 or hi <= 1e-9:
        return np.zeros(v_zones, dtype=np.float64)
    d_zero = d_raw - float(np.mean(d_raw))
    scale = 1.0
    neg_min = float(np.min(d_zero))
    if neg_min < lo:
        scale = min(scale, lo / neg_min)
    pos_max = float(np.max(d_zero))
    if pos_max > hi:
        scale = min(scale, hi / pos_max)
    d_out = d_zero * max(0.0, min(1.0, scale))
    d_out -= float(np.mean(d_out))
    return np.clip(d_out, lo, hi)


def step_world_model(
    step_count: int,
    dec: DecodedObs,
    prev_plant: PlantDecision | None,
    prev_t_out: float,
    prev_t_w: float,
    prev_comfort_now: bool,
    idx: IndexMaps,
    rc: RCParams3Node,
    geom: ZoneGeometry3Node,
    wm_state: WorldModelStateBundle,
    dyn_net: ResDynNet | None,
    cfg: RLMPCConfig,
    m_occ_hat: float = 1.5,
    eco_empty_now: bool = False,
) -> None:
    """Advance 3-Node PIGR-WM honoring exact 1-step lag (k=0, k=1, k>=2) & 2-pass Cholesky."""
    v_zones = idx.V
    if v_zones == 0 or step_count <= 0 or prev_plant is None:
        wm_state.pending = None
        wm_state.prev_t_obs = dec.zone_temps_k.copy()
        return

    dt_obs_1step = (
        dec.zone_temps_k - wm_state.prev_t_obs
        if wm_state.prev_t_obs is not None
        else np.zeros(v_zones, dtype=np.float64)
    )
    wm_state.prev_t_obs = dec.zone_temps_k.copy()

    # Step k == 1: obs_1 still reports T(t_0); skip Kalman, MMAE, DF-RLS, and Neural Linear.
    if step_count == 1 or wm_state.pending is None:
        flux_0 = reconstruct_step_flux(
            plant_prev=prev_plant,
            dec_next=dec,
            t_air_start=wm_state.t_air,
            t_out_start=prev_t_out,
            t_w_start=prev_t_w,
            comfort_start=prev_comfort_now,
            idx=idx,
            ahu_max_flows=wm_state.ahu_max_flows,
            area_m2=geom.area_m2,
        )
        t_air_start = wm_state.t_air.copy()
        t_wall_start = wm_state.t_wall.copy()
        t_air_1, t_mass_1, t_wall_1, _ = propagate_3node_step(
            t_air_start,
            wm_state.t_mass,
            t_wall_start,
            wm_state.d_struct + wm_state.d_occ,
            flux_0,
            rc,
            idx.zone_to_ahu,
        )
        p_1 = _propagate_cov_4x4(
            wm_state.P, flux_0.g_air, rc, dec.num_occupants, v_zones, m_occ_hat, cfg
        )
        t_air_mmae_1, t_mass_mmae_1, t_wall_mmae_1 = _propagate_3node_mmae_batch(
            wm_state.t_air_mmae,
            wm_state.t_mass_mmae,
            wm_state.t_wall_mmae,
            wm_state.d_struct + wm_state.d_occ,
            flux_0,
            rc,
            idx.zone_to_ahu,
        )

        if dyn_net is not None:
            x_dyn_1 = ResDynNet.extract_dyn_features_24d(
                t_air=t_air_start,
                t_mass=wm_state.t_mass,
                t_wall=t_wall_start,
                t_out=flux_0.t_out,
                dt_obs_1step=dt_obs_1step,
                g_air=flux_0.g_air,
                t_sup_zone=flux_0.t_sup[idx.zone_to_ahu],
                q_reheat=flux_0.q_reheat,
                q_int=flux_0.q_int,
                q_occ=flux_0.q_occ_est,
                d_struct=wm_state.d_struct,
                d_occ=wm_state.d_occ,
                sec_of_day=dec.sec_of_day,
                rc=rc,
                geom=geom,
            )
            h_wm_1, phi_1, sigma_aleo_1 = dyn_net.forward(rc.e_stat, x_dyn_1, geom, idx)
        else:
            h_wm_1 = wm_state.h_wm_shared
            phi_1 = wm_state.phi_k
            sigma_aleo_1 = wm_state.sigma_aleo_sq

        wm_state.h_wm_shared = h_wm_1
        wm_state.phi_k = phi_1
        wm_state.sigma_aleo_sq = sigma_aleo_1
        wm_state.gamma_trust_wm = np.zeros(v_zones, dtype=np.float64)
        d_z0_3, _, _, _, _, _, _, _, _ = compute_3node_schur(rc)
        area = np.maximum(geom.area_m2, 1.0)
        wm_state.sigma_t = np.clip(
            np.sqrt(p_1[:, 0, 0] + ((area / np.maximum(d_z0_3 + flux_0.g_air, 1.0)) ** 2) * sigma_aleo_1),
            0.03,
            3.0,
        )
        wm_state.pending = Pending3Node(
            t_air_start=t_air_start,
            t_mass_start=wm_state.t_mass.copy(),
            t_wall_start=t_wall_start,
            t_air_prior=t_air_1.copy(),
            t_mass_prior=t_mass_1.copy(),
            t_wall_prior=t_wall_1.copy(),
            d_prior=(cfg.d_struct_decay * wm_state.d_struct).copy(),
            P_prior=p_1.copy(),
            flux=flux_0,
            t_air_mmae=t_air_mmae_1.copy(),
            t_mass_mmae=t_mass_mmae_1.copy(),
            t_wall_mmae=t_wall_mmae_1.copy(),
            phi_start=phi_1.copy(),
            sigma_aleo_sq_start=sigma_aleo_1.copy(),
            t_phys_pred=t_air_1.copy(),
        )
        wm_state.t_air = t_air_1
        wm_state.t_mass = t_mass_1
        wm_state.t_wall = t_wall_1
        wm_state.d_struct = cfg.d_struct_decay * wm_state.d_struct
        wm_state.d_occ = np.zeros(v_zones, dtype=np.float64) if (eco_empty_now or dec.num_occupants <= 0.0) else wm_state.d_occ
        wm_state.P = p_1
        wm_state.t_air_mmae = t_air_mmae_1
        wm_state.t_mass_mmae = t_mass_mmae_1
        wm_state.t_wall_mmae = t_wall_mmae_1
        return

    # Step k >= 2: obs_k reveals T(t_{k-1}), completing [t_{k-2}, t_{k-1}).
    pend = wm_state.pending
    t_obs_km1 = dec.zone_temps_k

    # 1. Delayed 4x4 3-Node Kalman measurement update
    nu = t_obs_km1 - pend.t_air_prior
    s_innov = np.maximum(pend.P_prior[:, 0, 0] + _R_OBS, 1e-12)
    k_gain = pend.P_prior[:, :, 0] / s_innov[:, None]  # (V, 4)

    x_prior = np.stack(
        (pend.t_air_prior, pend.t_mass_prior, pend.t_wall_prior, pend.d_prior),
        axis=-1,
    )
    x_post = x_prior + k_gain * nu[:, None]

    i_ke = np.eye(4, dtype=np.float64)[None, :, :] - k_gain[:, :, None] * _E0_4[None, None, :]
    p_post = np.einsum("vij,vjk,vlk->vil", i_ke, pend.P_prior, i_ke) + _R_OBS * (
        k_gain[:, :, None] * k_gain[:, None, :]
    )
    p_post = 0.5 * (p_post + p_post.swapaxes(1, 2))

    t_air_post = np.clip(x_post[:, 0], 180.0, 360.0)
    t_mass_post = np.clip(x_post[:, 1], 200.0, 360.0)
    t_wall_post = np.clip(x_post[:, 2], 180.0, 360.0)
    d_struct_post = np.clip(x_post[:, 3], -250.0, 250.0)

    abs_innov = float(np.mean(np.abs(nu)))
    wm_state.kalman_innov_bar = abs_innov if wm_state.rls_updates == 0 else (0.7 * wm_state.kalman_innov_bar + 0.3 * abs_innov)

    # Decoupled zero-sum d_occ update (cleared immediately when unoccupied/eco empty)
    d_z0_cur, _, _, _, _, alpha_w_rls, beta_w_rls, gamma_w_rls, has_ext_rls = compute_3node_schur(rc)
    n_occ_pend = float(pend.flux.n_occ_tot)
    if eco_empty_now or n_occ_pend <= 0.0:
        wm_state.d_occ.fill(0.0)
    elif n_occ_pend < (max(m_occ_hat, 1.0) * float(v_zones) - 1e-6):
        nu_tilde = nu - float(np.mean(nu))
        d_eff_step = d_z0_cur + pend.flux.g_air
        d_occ_raw = 0.85 * wm_state.d_occ + 0.15 * d_eff_step * nu_tilde
        wm_state.d_occ = _zero_sum_bounded_occ(d_occ_raw, n_occ_pend, m_occ_hat)
    else:
        wm_state.d_occ *= float(cfg.d_occ_decay)
        wm_state.d_occ -= float(np.mean(wm_state.d_occ))

    # 2. 5-point MMAE update for rho_m_hat (vectorized across hypotheses)
    inv_2sig2 = 1.0 / (2.0 * 0.15 * 0.15)
    t_mass_mmae_km1 = pend.t_mass_mmae.copy()
    t_wall_mmae_km1 = pend.t_wall_mmae.copy()
    mse_h = np.mean((t_obs_km1[None, :] - pend.t_air_mmae) ** 2, axis=1)
    wm_state.mmae_log_probs = 0.995 * wm_state.mmae_log_probs - mse_h * inv_2sig2
    diff_m = t_mass_post[None, :] - t_mass_mmae_km1
    t_mass_mmae_km1 += np.where(np.abs(diff_m) > 2.0, 0.10 * diff_m, 0.0)

    log_p_shift = wm_state.mmae_log_probs - np.max(wm_state.mmae_log_probs)
    probs = np.exp(log_p_shift)
    probs = probs / max(float(np.sum(probs)), 1e-12)
    probs = np.maximum(probs, 0.01)
    probs = probs / float(np.sum(probs))
    wm_state.mmae_log_probs = np.log(probs)
    rc.rho_m_hat = float(
        np.exp(np.dot(probs, np.log(np.asarray(RHO_MASS_GRID, dtype=np.float64))))
    )

    # 3. Clean 5x5 DF-RLS + Local Shrinkage on [t_{k-2}, t_{k-1}) using causal physical t_wall_phys_km1
    # (alpha_w_rls, beta_w_rls, gamma_w_rls, has_ext_rls depend only on wall params, unchanged by rho_m_hat)
    t_wall_phys_km1 = np.where(
        has_ext_rls,
        np.clip(
            alpha_w_rls * pend.t_wall_start
            + beta_w_rls * t_obs_km1
            + gamma_w_rls * pend.flux.t_out,
            180.0,
            360.0,
        ),
        t_obs_km1,
    )
    _, phi_lin_obs, e_post = _update_5x5_df_rls(
        t_obs_km1=t_obs_km1,
        t_air_start=pend.t_air_start,
        t_mass_post=t_mass_post,
        t_wall_post=t_wall_phys_km1,
        t_wall_start=pend.t_wall_start,
        flux_prev=pend.flux,
        idx=idx,
        rc=rc,
        wm_state=wm_state,
        area_m2=geom.area_m2,
        cfg=cfg,
    )
    refresh_rc_derived_3node(rc)

    # 4. Online Bayesian Neural Linear update (k >= res_nl_start_step and weights loaded)
    has_nn = dyn_net is not None and dyn_net.has_weights
    if has_nn and step_count >= cfg.res_nl_start_step:
        beta_prior = dyn_net.beta_prior
        if wm_state.nl_updates == 0:
            wm_state.Lambda_nl = (1.0 / (_SIGMA_BETA_PRIOR**2)) * np.eye(13, dtype=np.float64)
            wm_state.eta_nl = wm_state.Lambda_nl @ beta_prior

        e_perp = np.clip(
            orthogonal_project_tikhonov(e_post, phi_lin_obs, eps=cfg.tikhonov_eps),
            -30.0,
            30.0,
        )
        w_obs = 1.0 / np.maximum(pend.sigma_aleo_sq_start, 1.0)
        phi_p = pend.phi_start  # (V, 13)
        lam_r = float(cfg.lambda_res_nl)
        lam0 = float(cfg.lambda0_nl)
        w_phi = phi_p * w_obs[:, None]
        wm_state.Lambda_nl = (
            lam_r * wm_state.Lambda_nl
            + (1.0 - lam_r) * lam0 * np.eye(13, dtype=np.float64)
            + (w_phi.T @ phi_p) / float(v_zones)
        )
        wm_state.Lambda_nl = 0.5 * (wm_state.Lambda_nl + wm_state.Lambda_nl.T)
        wm_state.eta_nl = (
            lam_r * wm_state.eta_nl
            + (1.0 - lam_r) * lam0 * beta_prior
            + (w_phi.T @ e_perp) / float(v_zones)
        )
        try:
            wm_state.beta_nl = np.linalg.solve(wm_state.Lambda_nl, wm_state.eta_nl)
        except np.linalg.LinAlgError:
            wm_state.beta_nl = np.linalg.lstsq(wm_state.Lambda_nl, wm_state.eta_nl, rcond=None)[0]
        wm_state.nl_updates += 1

    # 5. Forward propagate t_{k-1} -> t_k over [t_{k-1}, t_k) via 2-Pass Causal Cholesky
    flux_km1 = reconstruct_step_flux(
        plant_prev=prev_plant,
        dec_next=dec,
        t_air_start=t_air_post,
        t_out_start=prev_t_out,
        t_w_start=prev_t_w,
        comfort_start=prev_comfort_now,
        idx=idx,
        ahu_max_flows=wm_state.ahu_max_flows,
        area_m2=geom.area_m2,
    )
    if eco_empty_now or dec.num_occupants <= 0.0:
        d_occ_step = np.zeros(v_zones, dtype=np.float64)
    else:
        d_occ_step = wm_state.d_occ

    d_tot_step = d_struct_post + d_occ_step
    t_phys_k, t_mass_k, t_wall_k, chol_l = propagate_3node_step(
        t_air_post,
        t_mass_post,
        t_wall_post,
        d_tot_step,
        flux_km1,
        rc,
        idx.zone_to_ahu,
    )

    if dyn_net is not None:
        x_dyn_k = ResDynNet.extract_dyn_features_24d(
            t_air=t_air_post,
            t_mass=t_mass_post,
            t_wall=t_wall_post,
            t_out=flux_km1.t_out,
            dt_obs_1step=dt_obs_1step,
            g_air=flux_km1.g_air,
            t_sup_zone=flux_km1.t_sup[idx.zone_to_ahu],
            q_reheat=flux_km1.q_reheat,
            q_int=flux_km1.q_int,
            q_occ=flux_km1.q_occ_est,
            d_struct=d_struct_post,
            d_occ=d_occ_step,
            sec_of_day=dec.sec_of_day,
            rc=rc,
            geom=geom,
        )
        h_wm_k, phi_k, sigma_aleo_k = dyn_net.forward(rc.e_stat, x_dyn_k, geom, idx)
    else:
        h_wm_k = wm_state.h_wm_shared
        phi_k = wm_state.phi_k
        sigma_aleo_k = wm_state.sigma_aleo_sq

    d_z0_3, _, _, _, alpha_m, alpha_w, beta_w, gamma_w, has_ext = compute_3node_schur(rc)
    area = np.maximum(geom.area_m2, 1.0)

    if has_nn and step_count >= cfg.res_nl_start_step:
        try:
            lambda_inv = np.linalg.inv(wm_state.Lambda_nl)
        except np.linalg.LinAlgError:
            lambda_inv = np.linalg.pinv(wm_state.Lambda_nl)
        sigma_epi_k = np.maximum(np.einsum("vi,ij,vj->v", phi_k, lambda_inv, phi_k), 0.0)
        tau2 = float(cfg.tau_trust_wm2)
        gamma_trust_k = tau2 / np.maximum(tau2 + sigma_epi_k, 1e-12)

        phi_lin_pred = _build_phi_lin_5(
            t_air_end=t_phys_k,
            t_air_start=t_air_post,
            t_wall_end=t_wall_k,
            t_wall_start=t_wall_post,
            t_out_interval=flux_km1.t_out,
            rc=rc,
            area_m2=area,
        )
        r_nn_raw = np.clip(phi_k @ wm_state.beta_nl, -25.0, 25.0)
        r_perp = np.clip(
            orthogonal_project_tikhonov(r_nn_raw, phi_lin_pred, eps=cfg.tikhonov_eps),
            -25.0,
            25.0,
        )
        extra_w = gamma_trust_k * area * r_perp
        delta_t_nn, _ = _cholesky_solve_system(
            d_z0_3 + flux_km1.g_air, rc.g_int, extra_w, chol_l=chol_l
        )
        t_air_k = np.clip(t_phys_k + delta_t_nn, 180.0, 360.0)
        t_mass_k = np.clip(alpha_m * t_mass_post + (1.0 - alpha_m) * t_air_k, 200.0, 360.0)
        t_wall_k = np.where(
            has_ext,
            np.clip(alpha_w * t_wall_post + beta_w * t_air_k + gamma_w * flux_km1.t_out, 180.0, 360.0),
            t_air_k,
        )
    else:
        sigma_epi_k = np.zeros(v_zones, dtype=np.float64)
        gamma_trust_k = np.zeros(v_zones, dtype=np.float64)
        t_air_k = t_phys_k

    p_k = _propagate_cov_4x4(p_post, flux_km1.g_air, rc, dec.num_occupants, v_zones, m_occ_hat, cfg)
    sigma_t_k = np.clip(
        np.sqrt(
            p_k[:, 0, 0]
            + ((area / np.maximum(d_z0_3 + flux_km1.g_air, 1.0)) ** 2)
            * np.maximum(sigma_epi_k + sigma_aleo_k, 1e-8)
        ),
        0.03,
        3.0,
    )

    t_air_mmae_k, t_mass_mmae_k, t_wall_mmae_k = _propagate_3node_mmae_batch(
        pend.t_air_mmae,
        t_mass_mmae_km1,
        t_wall_mmae_km1,
        d_tot_step,
        flux_km1,
        rc,
        idx.zone_to_ahu,
    )

    d_struct_next = float(cfg.d_struct_decay) * d_struct_post
    if eco_empty_now or dec.num_occupants <= 0.0:
        d_occ_next = np.zeros(v_zones, dtype=np.float64)
    else:
        d_occ_next = float(cfg.d_occ_decay) * d_occ_step
        d_occ_next -= float(np.mean(d_occ_next))

    wm_state.h_wm_shared = h_wm_k
    wm_state.phi_k = phi_k
    wm_state.sigma_aleo_sq = sigma_aleo_k
    wm_state.sigma_epi_sq = sigma_epi_k
    wm_state.sigma_t = sigma_t_k
    wm_state.gamma_trust_wm = gamma_trust_k

    wm_state.pending = Pending3Node(
        t_air_start=t_obs_km1.copy(),
        t_mass_start=t_mass_post.copy(),
        t_wall_start=t_wall_post.copy(),
        t_air_prior=t_air_k.copy(),
        t_mass_prior=t_mass_k.copy(),
        t_wall_prior=t_wall_k.copy(),
        d_prior=d_struct_next.copy(),
        P_prior=p_k.copy(),
        flux=flux_km1,
        t_air_mmae=t_air_mmae_k.copy(),
        t_mass_mmae=t_mass_mmae_k.copy(),
        t_wall_mmae=t_wall_mmae_k.copy(),
        phi_start=phi_k.copy(),
        sigma_aleo_sq_start=sigma_aleo_k.copy(),
        t_phys_pred=t_phys_k.copy(),
    )
    wm_state.t_air = t_air_k
    wm_state.t_mass = t_mass_k
    wm_state.t_wall = t_wall_k
    wm_state.d_struct = d_struct_next
    wm_state.d_occ = d_occ_next
    wm_state.P = p_k
    wm_state.t_air_mmae = t_air_mmae_k
    wm_state.t_mass_mmae = t_mass_mmae_k
    wm_state.t_wall_mmae = t_wall_mmae_k


def build_lti_block_ops(
    rc: RCParams3Node,
    cfg: RLMPCConfig,
    step_count: int = 0,
    regime_key: tuple[int, bool, bool] | None = None,
) -> LTIBlockOps:
    """Build exact H_cum 3-Node LTI impulse/block operators without (V, H, H) allocation."""
    block_sizes = np.asarray(cfg.block_sizes, dtype=np.int32)
    b_cnt = int(block_sizes.size)
    h_steps = int(cfg.horizon_steps)
    v_zones = int(rc.c_eff.size)

    if v_zones == 0:
        return LTIBlockOps(
            K_init=np.empty((0, b_cnt, 3), dtype=np.float64),
            K_q=np.empty((0, b_cnt, h_steps), dtype=np.float64),
            K_out=np.empty((0, b_cnt, h_steps), dtype=np.float64),
            K_m_init=np.empty((0, 3), dtype=np.float64),
            K_m_q=np.empty((0, h_steps), dtype=np.float64),
            K_m_out=np.empty((0, h_steps), dtype=np.float64),
            S_blk=np.empty((0, b_cnt, b_cnt), dtype=np.float64),
            S_tilde=np.empty((0, b_cnt, b_cnt), dtype=np.float64),
            s_scale=np.empty(0, dtype=np.float64),
            s_m_end=np.empty((0, b_cnt), dtype=np.float64),
            M_inv_0=np.empty((0, b_cnt, b_cnt), dtype=np.float64),
            M_mat_3=np.empty((0, 3, 3), dtype=np.float64),
            g_u_3=np.empty((0, 3), dtype=np.float64),
            g_out_3=np.empty((0, 3), dtype=np.float64),
            d_z0_3=np.empty(0, dtype=np.float64),
            W_mem=np.empty(0, dtype=np.float64),
            W_amb=np.empty(0, dtype=np.float64),
            M_coup=np.empty(0, dtype=np.float64),
            alpha_w=np.empty(0, dtype=np.float64),
            beta_w=np.empty(0, dtype=np.float64),
            gamma_w=np.empty(0, dtype=np.float64),
            alpha_m=np.empty(0, dtype=np.float64),
            r_shift=np.empty((0, max(b_cnt - 1, 0)), dtype=np.float64),
            g_int_used=np.empty((0, 0), dtype=np.float64),
            last_refresh_step=step_count,
            last_regime_key=regime_key,
            last_theta_glob=rc.theta_glob.copy(),
            last_rho_m_hat=float(rc.rho_m_hat),
            last_theta_zone_ext=rc.theta_zone_ext.copy(),
        )

    d_z0_3, m_coup, w_mem, w_amb, alpha_m, alpha_w, beta_w, gamma_w, _ = compute_3node_schur(rc)
    c_eff_dt = rc.c_eff / DT_SEC
    inv_d = 1.0 / np.maximum(d_z0_3, 1e-9)

    m00 = c_eff_dt * inv_d
    m01 = m_coup * inv_d
    m02 = w_mem * inv_d
    one_m_am = 1.0 - alpha_m

    m_mat = np.zeros((v_zones, 3, 3), dtype=np.float64)
    m_mat[:, 0, 0] = m00
    m_mat[:, 0, 1] = m01
    m_mat[:, 0, 2] = m02
    m_mat[:, 1, 0] = one_m_am * m00
    m_mat[:, 1, 1] = alpha_m + one_m_am * m01
    m_mat[:, 1, 2] = one_m_am * m02
    m_mat[:, 2, 0] = beta_w * m00
    m_mat[:, 2, 1] = beta_w * m01
    m_mat[:, 2, 2] = alpha_w + beta_w * m02

    g_u = np.column_stack((inv_d, one_m_am * inv_d, beta_w * inv_d))
    g_out = w_amb[:, None] * g_u
    g_out[:, 2] += gamma_w

    # Only rows 0 (air) and 1 (mass) of M^l are needed; propagate (V, 2, 3) and contract once via einsum.
    p01_all = np.empty((v_zones, h_steps + 1, 2, 3), dtype=np.float64)
    p01 = np.zeros((v_zones, 2, 3), dtype=np.float64)
    p01[:, 0, 0] = 1.0
    p01[:, 1, 1] = 1.0
    p01_all[:, 0, :, :] = p01
    for l_idx in range(h_steps):
        p01 = np.matmul(p01, m_mat)
        p01_all[:, l_idx + 1, :, :] = p01

    p0_prev = p01_all[:, :h_steps, 0, :]
    p1_prev = p01_all[:, :h_steps, 1, :]
    h_init = p01_all[:, 1:, 0, :]
    h_q_imp = np.einsum("vlk,vk->vl", p0_prev, g_u)
    h_o_imp = np.einsum("vlk,vk->vl", p0_prev, g_out)
    h_mq_imp = np.einsum("vlk,vk->vl", p1_prev, g_u)
    h_mo_imp = np.einsum("vlk,vk->vl", p1_prev, g_out)

    k_m_init = p01[:, 1, :].copy()
    k_m_q = h_mq_imp[:, ::-1].copy()
    k_m_out = h_mo_imp[:, ::-1].copy()

    hq_cum = np.zeros((v_zones, h_steps + 1), dtype=np.float64)
    hq_cum[:, 1:] = np.cumsum(h_q_imp, axis=1)
    ho_cum = np.zeros((v_zones, h_steps + 1), dtype=np.float64)
    ho_cum[:, 1:] = np.cumsum(h_o_imp, axis=1)

    edges = np.concatenate(([0], np.cumsum(block_sizes)))
    b_starts = edges[:-1]
    b_ends = edges[1:]
    t_grid = np.arange(h_steps, dtype=np.int32)

    k_init = np.empty((v_zones, b_cnt, 3), dtype=np.float64)
    k_q = np.empty((v_zones, b_cnt, h_steps), dtype=np.float64)
    k_out = np.empty((v_zones, b_cnt, h_steps), dtype=np.float64)

    for b_idx in range(b_cnt):
        s_b = int(b_starts[b_idx])
        e_b = int(b_ends[b_idx])
        m_b = float(e_b - s_b)
        k_init[:, b_idx, :] = np.mean(h_init[:, s_b:e_b, :], axis=1)
        hi = np.maximum(0, e_b - t_grid)
        lo = np.maximum(0, s_b - t_grid)
        k_q[:, b_idx, :] = (hq_cum[:, hi] - hq_cum[:, lo]) / m_b
        k_out[:, b_idx, :] = (ho_cum[:, hi] - ho_cum[:, lo]) / m_b

    s_blk = np.empty((v_zones, b_cnt, b_cnt), dtype=np.float64)
    s_m_end = np.empty((v_zones, b_cnt), dtype=np.float64)
    for c_idx in range(b_cnt):
        s_c = int(b_starts[c_idx])
        e_c = int(b_ends[c_idx])
        s_blk[:, :, c_idx] = np.sum(k_q[:, :, s_c:e_c], axis=2)
        s_m_end[:, c_idx] = np.sum(k_m_q[:, s_c:e_c], axis=1)

    s_scale = np.maximum(s_blk[:, 0, 0], 1e-8)
    s_tilde = s_blk / s_scale[:, None, None]

    gram = np.broadcast_to(np.eye(b_cnt, dtype=np.float64), (v_zones, b_cnt, b_cnt)) + np.matmul(
        s_tilde.swapaxes(1, 2), s_tilde
    )
    try:
        m_inv_0 = np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        m_inv_0 = np.broadcast_to(np.eye(b_cnt, dtype=np.float64), (v_zones, b_cnt, b_cnt)).copy()

    r_shift = np.empty((v_zones, max(b_cnt - 1, 0)), dtype=np.float64)
    h0_safe = np.maximum(h_q_imp[:, 0], 1e-8)
    for b_idx in range(1, b_cnt):
        s_b = int(b_starts[b_idx])
        e_b = int(b_ends[b_idx])
        r_shift[:, b_idx - 1] = np.mean(h_q_imp[:, s_b:e_b], axis=1) / h0_safe

    return LTIBlockOps(
        K_init=k_init,
        K_q=k_q,
        K_out=k_out,
        K_m_init=k_m_init,
        K_m_q=k_m_q,
        K_m_out=k_m_out,
        S_blk=s_blk,
        S_tilde=s_tilde,
        s_scale=s_scale,
        s_m_end=s_m_end,
        M_inv_0=m_inv_0,
        M_mat_3=m_mat,
        g_u_3=g_u,
        g_out_3=g_out,
        d_z0_3=d_z0_3,
        W_mem=w_mem,
        W_amb=w_amb,
        M_coup=m_coup,
        alpha_w=alpha_w,
        beta_w=beta_w,
        gamma_w=gamma_w,
        alpha_m=alpha_m,
        r_shift=r_shift,
        g_int_used=rc.g_int.copy(),
        last_refresh_step=step_count,
        last_regime_key=regime_key,
        last_theta_glob=rc.theta_glob.copy(),
        last_rho_m_hat=float(rc.rho_m_hat),
        last_theta_zone_ext=rc.theta_zone_ext.copy(),
    )


def evaluate_lti_blas(
    x0: np.ndarray,
    q_exo: np.ndarray,
    t_out_eff: np.ndarray,
    ops: LTIBlockOps,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact block-mean air temps, next-step air temp, and terminal T_m via BLAS."""
    v_zones = int(x0.shape[0])
    b_cnt = int(ops.K_init.shape[1])
    if v_zones == 0:
        return (
            np.empty((0, b_cnt), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    t_free_blk = (
        np.matmul(ops.K_init, x0[:, :, None])[:, :, 0]
        + np.matmul(ops.K_q, q_exo[:, :, None])[:, :, 0]
        + (ops.K_out @ t_out_eff)
    )
    t_free_next = (
        np.einsum("vj,vj->v", ops.M_mat_3[:, 0, :], x0)
        + ops.g_u_3[:, 0] * q_exo[:, 0]
        + ops.g_out_3[:, 0] * float(t_out_eff[0])
    )
    t_m_free_end = (
        np.einsum("vj,vj->v", ops.K_m_init, x0)
        + np.einsum("vh,vh->v", ops.K_m_q, q_exo)
        + (ops.K_m_out @ t_out_eff)
    )
    return t_free_blk, t_free_next, t_m_free_end


def compute_free_response_blas(
    t_air_hat: np.ndarray,
    t_mass_hat: np.ndarray,
    t_wall_hat: np.ndarray,
    d_struct: np.ndarray,
    d_occ: np.ndarray,
    rc: RCParams3Node,
    geom: ZoneGeometry3Node,
    comfort_active: np.ndarray,
    n_occ_tot_hat: np.ndarray,
    t_out_eff: np.ndarray,
    ops: LTIBlockOps,
    block_sizes: np.ndarray,
    d_struct_decay: float,
    d_occ_decay: float,
    z_full_prev: np.ndarray | None,
    dq_bias_zone: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3-Node passive free response with 1-pass Jacobi neighbor coupling via BLAS."""
    v_zones = int(t_air_hat.size)
    h_steps = int(ops.K_q.shape[2])
    if v_zones == 0:
        b_cnt = int(ops.K_init.shape[1])
        return (
            np.empty((0, b_cnt), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    x0 = np.column_stack((t_air_hat, t_mass_hat, t_wall_hat))
    q_int_all = np.where(comfort_active, 10.0, 2.0)[None, :] * geom.area_m2[:, None]
    q_occ_all = (70.0 / float(v_zones)) * n_occ_tot_hat[None, :]
    d_str_pow = float(d_struct_decay) ** np.arange(h_steps, dtype=np.float64)
    d_occ_pow = float(d_occ_decay) ** np.arange(h_steps, dtype=np.float64)
    q_d_all = d_struct[:, None] * d_str_pow[None, :] + d_occ[:, None] * d_occ_pow[None, :]
    q_fixed = q_int_all + q_occ_all + q_d_all

    if dq_bias_zone is not None:
        # Inject RL residual flux bias strictly within early active horizon steps (0..23)
        bias_mask = np.zeros(h_steps, dtype=np.float64)
        bias_mask[: min(24, h_steps)] = np.where(comfort_active[: min(24, h_steps)], 1.0, 0.25)
        q_fixed = q_fixed + dq_bias_zone[:, None] * bias_mask[None, :]

    if z_full_prev is not None and z_full_prev.shape == (v_zones, h_steps):
        t_nbr = np.empty((v_zones, h_steps), dtype=np.float64)
        t_nbr[:, :-1] = z_full_prev[:, 1:]
        t_nbr[:, -1] = z_full_prev[:, -1]
    else:
        t_flat = np.broadcast_to(t_air_hat[:, None], (v_zones, h_steps))
        q_exo_1 = q_fixed + ops.g_int_used @ t_flat
        t_blk_1, _, _ = evaluate_lti_blas(x0, q_exo_1, t_out_eff, ops)
        t_nbr = np.clip(np.repeat(t_blk_1, block_sizes, axis=1), 180.0, 360.0)

    q_exo = q_fixed + ops.g_int_used @ t_nbr
    t_free_blk, t_free_next, t_m_free_end = evaluate_lti_blas(x0, q_exo, t_out_eff, ops)
    return (
        np.clip(t_free_blk, 180.0, 360.0),
        np.clip(t_free_next, 180.0, 360.0),
        np.clip(t_m_free_end, 200.0, 360.0),
    )
