"""Two-node Kalman observer (1-step lag compensated), 5-point MMAE, and hierarchical DF-RLS."""

from __future__ import annotations

import numpy as np

from smart_buildings.baselines.pg_aempc.types import (
    CAP_AIR_HVAC,
    CAP_WATER,
    DT_SEC,
    GM_PER_M2,
    KV_MAX_M3S_PER_SQRT_BAR,
    RHO_MASS_GRID,
    VAV_DESIGN_SP_PA,
    VAV_KV_MAX_M3H,
    VAV_MAX_DISCHARGE_K,
    VAV_MIN_DAMPER,
    VAV_MIN_FLOW_FLOOR_M3S,
    DecodedObs,
    FluxRecord,
    IndexMaps,
    ObserverState,
    PendingStep,
    PlantDecision,
    PolicyConfig,
    RCParams,
    RLSState,
)

_E0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_THETA_MIN = np.array([0.75, 0.35, 0.40, 0.40], dtype=np.float64)
_THETA_MAX = np.array([1.50, 2.50, 2.20, 2.00], dtype=np.float64)
_R_OBS = 9.0e-4
_D_DECAY = 0.96


def init_observer_state(t_obs_0: np.ndarray, v_zones: int) -> ObserverState:
    """Initialize 2-Node Kalman observer and 5-hypothesis MMAE bank at k=0."""
    t0 = np.asarray(t_obs_0, dtype=np.float64).copy()
    p0 = np.zeros((v_zones, 3, 3), dtype=np.float64)
    p0[:, 0, 0] = 0.05**2
    p0[:, 1, 1] = 0.25**2
    p0[:, 2, 2] = 10.0**2
    return ObserverState(
        t_air=t0.copy(),
        t_mass=t0.copy(),
        d_hat=np.zeros(v_zones, dtype=np.float64),
        P=p0,
        t_air_mmae=np.broadcast_to(t0[None, :], (5, v_zones)).copy(),
        t_mass_mmae=np.broadcast_to(t0[None, :], (5, v_zones)).copy(),
        mmae_log_probs=np.zeros(5, dtype=np.float64),
        pending=None,
    )


def init_rls_state(v_zones: int) -> RLSState:
    """Initialize global 4x4 DF-RLS and local (V, 2, 2) shrinkage accumulators."""
    r0 = np.diag(np.array([2.0, 0.25, 0.5, 0.5], dtype=np.float64))
    return RLSState(
        R_glob=r0.copy(),
        R_glob_0=r0,
        h_zone=np.zeros((v_zones, 2, 2), dtype=np.float64),
        g_zone=np.zeros((v_zones, 2), dtype=np.float64),
        n_updates=0,
    )


def reconstruct_step_flux(
    plant_prev: PlantDecision,
    dec_next: DecodedObs,
    t_air_start: np.ndarray,
    t_out_start: float,
    t_w_start: float,
    comfort_start: bool,
    idx: IndexMaps,
    ahu_max_flows: np.ndarray,
    rc_area_m2: np.ndarray,
) -> FluxRecord:
    """Reconstruct exact HVAC, reheat, internal, and occupancy fluxes on [t_m, t_{m+1})."""
    v_zones = idx.V
    k_ahus = idx.K

    # Prefer observed damper/reheat commands reported in obs_{m+1}; fall back to commanded if absent.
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

    # Hydronic reheat flux matching vav.py:297-395 and hot_water_system.py:349-364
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
            np.minimum(eps_raw, np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup_zone) / np.maximum(gap, 1e-9)),
            eps_raw,
        )
        q_reheat = np.where(gap > 0.0, eps_eff * c_a * gap, 0.0)

    q_int = (10.0 if comfort_start else 2.0) * rc_area_m2
    q_occ_est = np.full(
        v_zones,
        70.0 * (float(dec_next.num_occupants) / max(float(v_zones), 1.0)),
        dtype=np.float64,
    )

    return FluxRecord(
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


def propagate_2node_step(
    t_air: np.ndarray,
    t_mass: np.ndarray,
    d_hat: np.ndarray,
    flux: FluxRecord,
    rc: RCParams,
    zone_to_ahu: np.ndarray,
    c_m_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate 2-Node Backward-Euler M-matrix state one step forward."""
    c_m_use = rc.c_m if c_m_override is None else c_m_override
    c_m_dt = c_m_use / DT_SEC
    c_eff_dt = rc.c_eff / DT_SEC

    c_inv_m = 1.0 / np.maximum(c_m_dt + rc.g_m, 1e-9)
    m_coup = c_m_dt * rc.g_m * c_inv_m
    alpha_m = c_m_dt * c_inv_m

    d_diag = c_eff_dt + rc.g_ext + np.sum(rc.g_int, axis=1) + flux.g_air + m_coup
    d_mat = -rc.g_int.copy()
    idx_diag = np.arange(d_diag.size)
    d_mat[idx_diag, idx_diag] = d_diag

    t_sup_zone = flux.t_sup[zone_to_ahu]
    rhs = (
        c_eff_dt * t_air
        + m_coup * t_mass
        + rc.g_ext * flux.t_out
        + flux.g_air * t_sup_zone
        + flux.q_reheat
        + flux.q_int
        + flux.q_occ_est
        + d_hat
    )

    try:
        t_air_next = np.linalg.solve(d_mat, rhs)
    except np.linalg.LinAlgError:
        t_air_next = rhs / np.maximum(d_diag, 1e-9)

    t_air_next = np.clip(t_air_next, 180.0, 360.0)
    t_mass_next = np.clip(alpha_m * t_mass + (1.0 - alpha_m) * t_air_next, 200.0, 360.0)
    d_next = _D_DECAY * d_hat
    return t_air_next, t_mass_next, d_next


def _propagate_cov(
    p_cur: np.ndarray,
    g_air: np.ndarray,
    rc: RCParams,
    n_occ_tot: float,
    v_zones: int,
    m_occ_hat: float,
) -> np.ndarray:
    """Propagate per-zone 3x3 Kalman covariance P through linearized 2-Node Jacobian."""
    c_m_dt = rc.c_m / DT_SEC
    c_eff_dt = rc.c_eff / DT_SEC
    c_inv_m = 1.0 / np.maximum(c_m_dt + rc.g_m, 1e-9)
    m_coup = c_m_dt * rc.g_m * c_inv_m
    alpha_m = c_m_dt * c_inv_m

    d_z = np.maximum(
        c_eff_dt + rc.g_ext + np.sum(rc.g_int, axis=1) + g_air + m_coup,
        1e-9,
    )
    f00 = c_eff_dt / d_z
    f01 = m_coup / d_z
    f02 = 1.0 / d_z
    one_m_a = 1.0 - alpha_m

    f_mat = np.zeros((v_zones, 3, 3), dtype=np.float64)
    f_mat[:, 0, 0] = f00
    f_mat[:, 0, 1] = f01
    f_mat[:, 0, 2] = f02
    f_mat[:, 1, 0] = one_m_a * f00
    f_mat[:, 1, 1] = alpha_m + one_m_a * f01
    f_mat[:, 1, 2] = one_m_a * f02
    f_mat[:, 2, 2] = _D_DECAY

    p_next = np.einsum("vij,vjk,vlk->vil", f_mat, p_cur, f_mat)

    partial_occ = 0.0 < n_occ_tot < (max(m_occ_hat, 1.0) * float(v_zones) - 1e-6)
    q_t = 0.04**2 + (0.03**2 if partial_occ else 0.0)
    q_tm = 0.02**2
    q_d = (12.0 if partial_occ else 5.0) ** 2

    p_next[:, 0, 0] += q_t
    p_next[:, 1, 1] += q_tm
    p_next[:, 2, 2] += q_d
    return 0.5 * (p_next + p_next.swapaxes(1, 2))


def _update_rls(
    t_obs_km1: np.ndarray,
    t_air_start: np.ndarray,
    t_mass_post: np.ndarray,
    flux_prev: FluxRecord,
    idx: IndexMaps,
    rc: RCParams,
    rls: RLSState,
    area_m2: np.ndarray,
    cfg: PolicyConfig,
) -> None:
    """Single-step whitened Kulhavy DF-RLS + per-zone Bayesian shrinkage."""
    v_zones = idx.V
    area = np.maximum(area_m2, 1e-6)
    delta_t = t_obs_km1 - t_air_start

    t_sup_zone = flux_prev.t_sup[idx.zone_to_ahu]
    y_num = (
        flux_prev.g_air * (t_sup_zone - t_obs_km1)
        + flux_prev.q_reheat
        + flux_prev.q_int
        + flux_prev.q_occ_est
        + rc.g_m * (t_mass_post - t_obs_km1)
    )
    y = y_num / area

    phi0 = (rc.c_air_0 / (DT_SEC * area)) * delta_t
    phi1 = (rc.c_wall_fast_0 / (DT_SEC * area)) * delta_t
    phi2 = (rc.g_ext_0 / area) * (t_obs_km1 - flux_prev.t_out)
    g_int_sum = np.sum(rc.g_int_0, axis=1)
    phi3 = (g_int_sum * t_obs_km1 - (rc.g_int_0 @ t_obs_km1)) / area
    phi = np.column_stack((phi0, phi1, phi2, phi3))

    phi_norm = np.linalg.norm(phi, axis=1)
    act_mask = phi_norm > cfg.rls_min_phi_norm

    e_frozen = y - (phi @ rc.theta_glob)
    w = np.minimum(1.0, cfg.rls_huber_wm2 / np.maximum(np.abs(e_frozen), 1e-9))

    if np.any(act_mask):
        phi_act = phi[act_mask]
        w_act = w[act_mask]
        e_act = e_frozen[act_mask]

        weighted_phi = phi_act * w_act[:, None]
        g_step = (weighted_phi.T @ phi_act) / float(v_zones)
        g_step = 0.5 * (g_step + g_step.T)
        rhs_step = (weighted_phi.T @ e_act) / float(v_zones)

        # Single-step whitened Kulhavy directional forgetting (invariant to zone order & V)
        r_sym = 0.5 * (rls.R_glob + rls.R_glob.T)
        eigvals, eigvecs = np.linalg.eigh(r_sym)
        eigvals = np.maximum(eigvals, 1e-8)
        r_half = (eigvecs * np.sqrt(eigvals)[None, :]) @ eigvecs.T

        m_mat = r_half @ g_step @ r_half
        m_mat = 0.5 * (m_mat + m_mat.T)
        sigma, v_m = np.linalg.eigh(m_mat)
        sigma = np.maximum(sigma, 0.0)
        lam_eff = 1.0 - (1.0 - cfg.lambda_df) * (sigma / (sigma + 1.0))
        r_tilde = r_half @ ((v_m * lam_eff[None, :]) @ v_m.T) @ r_half

        leak_r0 = 1e-4 * rls.R_glob_0
        r_new = 0.5 * (r_tilde + r_tilde.T) + g_step + leak_r0
        rhs_glob = rhs_step + leak_r0 @ (np.ones(4, dtype=np.float64) - rc.theta_glob)
        try:
            delta_theta = np.linalg.solve(r_new, rhs_glob)
        except np.linalg.LinAlgError:
            diag_r = np.maximum(np.diag(r_new), 1e-6)
            delta_theta = rhs_glob / diag_r

        rc.theta_glob = np.clip(rc.theta_glob + delta_theta, _THETA_MIN, _THETA_MAX)
        rls.R_glob = r_new
        rls.n_updates += 1

        # Per-zone Bayesian shrinkage on [theta_c_wall, theta_ext] for active zones
        r_loc = y - rc.theta_glob[0] * phi0 - rc.theta_glob[3] * phi3
        phi_loc_act = phi[act_mask, 1:3]
        w_act_arr = w[act_mask]
        rls.h_zone[act_mask] = 0.99 * rls.h_zone[act_mask] + (
            w_act_arr[:, None, None] * (phi_loc_act[:, :, None] * phi_loc_act[:, None, :])
        )
        rls.g_zone[act_mask] = 0.99 * rls.g_zone[act_mask] + (
            (w_act_arr * r_loc[act_mask])[:, None] * phi_loc_act
        )

    # Posterior update for all zones (non-active shrink toward updated theta_glob)
    tau_shrink = 50.0
    h_reg = rls.h_zone.copy()
    h_reg[:, 0, 0] += tau_shrink
    h_reg[:, 1, 1] += tau_shrink
    rhs_loc = rls.g_zone + tau_shrink * rc.theta_glob[1:3][None, :]

    det = h_reg[:, 0, 0] * h_reg[:, 1, 1] - h_reg[:, 0, 1] * h_reg[:, 1, 0]
    det_safe = np.maximum(det, 1e-12)
    th_c_loc = (h_reg[:, 1, 1] * rhs_loc[:, 0] - h_reg[:, 0, 1] * rhs_loc[:, 1]) / det_safe
    th_e_loc = (h_reg[:, 0, 0] * rhs_loc[:, 1] - h_reg[:, 1, 0] * rhs_loc[:, 0]) / det_safe

    lo_c = max(float(_THETA_MIN[1]), 0.5 * float(rc.theta_glob[1]))
    hi_c = min(float(_THETA_MAX[1]), 1.5 * float(rc.theta_glob[1]))
    lo_e = max(float(_THETA_MIN[2]), 0.5 * float(rc.theta_glob[2]))
    hi_e = min(float(_THETA_MAX[2]), 1.5 * float(rc.theta_glob[2]))

    rc.theta_zone_c_wall = np.clip(th_c_loc, lo_c, hi_c)
    rc.theta_zone_ext = np.clip(th_e_loc, lo_e, hi_e)


def _refresh_rc_derived(rc: RCParams) -> None:
    rc.c_eff = rc.theta_glob[0] * rc.c_air_0 + rc.theta_zone_c_wall * rc.c_wall_fast_0
    rc.c_m = rc.rho_m_hat * rc.c_slab_per_rho + rc.theta_zone_c_wall * rc.c_wall_slow_0
    rc.g_ext = rc.theta_zone_ext * rc.g_ext_0
    rc.g_int = rc.theta_glob[3] * rc.g_int_0


def step_estimator(
    step_count: int,
    dec: DecodedObs,
    prev_plant: PlantDecision | None,
    prev_t_out: float,
    prev_t_w: float,
    prev_comfort_now: bool,
    idx: IndexMaps,
    rc: RCParams,
    obs_state: ObserverState,
    rls_state: RLSState,
    ahu_max_flows: np.ndarray,
    area_m2: np.ndarray,
    cfg: PolicyConfig,
    m_occ_hat: float = 1.5,
) -> None:
    """Update delayed 2-Node Kalman, MMAE, DF-RLS and advance state estimate to t_k."""
    v_zones = idx.V
    if step_count <= 0 or prev_plant is None:
        obs_state.pending = None
        return

    if step_count == 1 or obs_state.pending is None:
        # obs_1 still reports T(t_0); skip Kalman measurement update & RLS, propagate t_0 -> t_1.
        flux_0 = reconstruct_step_flux(
            plant_prev=prev_plant,
            dec_next=dec,
            t_air_start=obs_state.t_air,
            t_out_start=prev_t_out,
            t_w_start=prev_t_w,
            comfort_start=prev_comfort_now,
            idx=idx,
            ahu_max_flows=ahu_max_flows,
            rc_area_m2=area_m2,
        )
        t_air_1, t_mass_1, d_1 = propagate_2node_step(
            obs_state.t_air,
            obs_state.t_mass,
            obs_state.d_hat,
            flux_0,
            rc,
            idx.zone_to_ahu,
        )
        p_1 = _propagate_cov(
            obs_state.P,
            flux_0.g_air,
            rc,
            dec.num_occupants,
            v_zones,
            m_occ_hat,
        )

        t_air_mmae_1 = np.empty_like(obs_state.t_air_mmae)
        t_mass_mmae_1 = np.empty_like(obs_state.t_mass_mmae)
        for h_idx, rho_h in enumerate(RHO_MASS_GRID):
            c_m_h = rho_h * rc.c_slab_per_rho + rc.theta_zone_c_wall * rc.c_wall_slow_0
            ta_h, tm_h, _ = propagate_2node_step(
                obs_state.t_air_mmae[h_idx],
                obs_state.t_mass_mmae[h_idx],
                obs_state.d_hat,
                flux_0,
                rc,
                idx.zone_to_ahu,
                c_m_override=c_m_h,
            )
            t_air_mmae_1[h_idx] = ta_h
            t_mass_mmae_1[h_idx] = tm_h

        obs_state.pending = PendingStep(
            t_air_start=obs_state.t_air.copy(),
            t_air_prior=t_air_1.copy(),
            t_mass_prior=t_mass_1.copy(),
            d_prior=d_1.copy(),
            P_prior=p_1.copy(),
            flux=flux_0,
            t_air_mmae=t_air_mmae_1.copy(),
            t_mass_mmae=t_mass_mmae_1.copy(),
        )
        obs_state.t_air = t_air_1
        obs_state.t_mass = t_mass_1
        obs_state.d_hat = d_1
        obs_state.P = p_1
        obs_state.t_air_mmae = t_air_mmae_1
        obs_state.t_mass_mmae = t_mass_mmae_1
        return

    # k >= 2: obs_k reveals T(t_{k-1}), completing interval [t_{k-2}, t_{k-1}).
    pend = obs_state.pending
    t_obs_km1 = dec.zone_temps_k

    # 1. Delayed Kalman measurement update at t_{k-1}
    nu = t_obs_km1 - pend.t_air_prior
    s_innov = np.maximum(pend.P_prior[:, 0, 0] + _R_OBS, 1e-12)
    k_gain = pend.P_prior[:, :, 0] / s_innov[:, None]  # (V, 3)

    x_prior = np.stack((pend.t_air_prior, pend.t_mass_prior, pend.d_prior), axis=-1)
    x_post = x_prior + k_gain * nu[:, None]

    i_ke = np.eye(3, dtype=np.float64)[None, :, :] - k_gain[:, :, None] * _E0[None, None, :]
    p_post = np.einsum("vij,vjk,vlk->vil", i_ke, pend.P_prior, i_ke) + _R_OBS * (
        k_gain[:, :, None] * k_gain[:, None, :]
    )
    p_post = 0.5 * (p_post + p_post.swapaxes(1, 2))

    t_air_post = np.clip(x_post[:, 0], 180.0, 360.0)
    t_mass_post = np.clip(x_post[:, 1], 200.0, 360.0)
    d_post = np.clip(x_post[:, 2], -180.0, 180.0)

    # 2. 5-point MMAE update for rho_m_hat
    inv_2sig2 = 1.0 / (2.0 * 0.15 * 0.15)
    t_mass_mmae_km1 = pend.t_mass_mmae.copy()
    for h_idx in range(len(RHO_MASS_GRID)):
        mse_h = float(np.mean((t_obs_km1 - pend.t_air_mmae[h_idx]) ** 2))
        obs_state.mmae_log_probs[h_idx] = (
            0.995 * obs_state.mmae_log_probs[h_idx] - mse_h * inv_2sig2
        )
        diff_m = t_mass_post - t_mass_mmae_km1[h_idx]
        t_mass_mmae_km1[h_idx] += np.where(np.abs(diff_m) > 2.0, 0.10 * diff_m, 0.0)

    log_p_shift = obs_state.mmae_log_probs - np.max(obs_state.mmae_log_probs)
    probs = np.exp(log_p_shift)
    probs = probs / max(float(np.sum(probs)), 1e-12)
    probs = np.maximum(probs, 0.01)
    probs = probs / float(np.sum(probs))
    obs_state.mmae_log_probs = np.log(probs)
    rc.rho_m_hat = float(
        np.exp(np.dot(probs, np.log(np.asarray(RHO_MASS_GRID, dtype=np.float64))))
    )

    # 3. Hierarchical DF-RLS update on [t_{k-2}, t_{k-1}) & refresh RC parameters
    _update_rls(
        t_obs_km1=t_obs_km1,
        t_air_start=pend.t_air_start,
        t_mass_post=t_mass_post,
        flux_prev=pend.flux,
        idx=idx,
        rc=rc,
        rls=rls_state,
        area_m2=area_m2,
        cfg=cfg,
    )
    _refresh_rc_derived(rc)

    # 4. Forward propagate t_{k-1} -> t_k over [t_{k-1}, t_k)
    flux_km1 = reconstruct_step_flux(
        plant_prev=prev_plant,
        dec_next=dec,
        t_air_start=t_air_post,
        t_out_start=prev_t_out,
        t_w_start=prev_t_w,
        comfort_start=prev_comfort_now,
        idx=idx,
        ahu_max_flows=ahu_max_flows,
        rc_area_m2=area_m2,
    )
    t_air_k, t_mass_k, d_k = propagate_2node_step(
        t_air_post,
        t_mass_post,
        d_post,
        flux_km1,
        rc,
        idx.zone_to_ahu,
    )
    p_k = _propagate_cov(
        p_post,
        flux_km1.g_air,
        rc,
        dec.num_occupants,
        v_zones,
        m_occ_hat,
    )

    t_air_mmae_k = np.empty_like(obs_state.t_air_mmae)
    t_mass_mmae_k = np.empty_like(obs_state.t_mass_mmae)
    for h_idx, rho_h in enumerate(RHO_MASS_GRID):
        c_m_h = rho_h * rc.c_slab_per_rho + rc.theta_zone_c_wall * rc.c_wall_slow_0
        ta_h, tm_h, _ = propagate_2node_step(
            pend.t_air_mmae[h_idx],
            t_mass_mmae_km1[h_idx],
            d_post,
            flux_km1,
            rc,
            idx.zone_to_ahu,
            c_m_override=c_m_h,
        )
        t_air_mmae_k[h_idx] = ta_h
        t_mass_mmae_k[h_idx] = tm_h

    obs_state.pending = PendingStep(
        t_air_start=t_obs_km1.copy(),
        t_air_prior=t_air_k.copy(),
        t_mass_prior=t_mass_k.copy(),
        d_prior=d_k.copy(),
        P_prior=p_k.copy(),
        flux=flux_km1,
        t_air_mmae=t_air_mmae_k.copy(),
        t_mass_mmae=t_mass_mmae_k.copy(),
    )
    obs_state.t_air = t_air_k
    obs_state.t_mass = t_mass_k
    obs_state.d_hat = d_k
    obs_state.P = p_k
    obs_state.t_air_mmae = t_air_mmae_k
    obs_state.t_mass_mmae = t_mass_mmae_k
