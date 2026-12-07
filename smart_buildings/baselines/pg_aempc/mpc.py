"""Move-blocked pre-scaled ADMM-EMPC planner with 2-node passive impulse response and C1 Huber-Hinge comfort."""

from __future__ import annotations

import numpy as np

from smart_buildings.baselines.pg_aempc.types import (
    DT_SEC,
    VAV_MAX_DISCHARGE_K,
    ADMMState,
    DecodedObs,
    ExogenousHorizon,
    IndexMaps,
    MPCPlan,
    PolicyConfig,
    RCParams,
    ZoneGeometry,
)


def huber_hinge_loss(
    z: np.ndarray,
    l_bound: np.ndarray,
    u_bound: np.ndarray,
    huber_delta_k: float = 0.05,
    w_ref: float = 5.0,
) -> np.ndarray:
    """Two-piece C1 smooth Huber-Hinge comfort deviation potential s_HH(z; L, U)."""
    d = np.maximum(0.0, np.maximum(l_bound - z, z - u_bound))
    h_d = float(huber_delta_k)
    w_r = float(w_ref)
    quad_linear = (d * d) / (2.0 * w_r * h_d)
    lin_mid = (d - 0.5 * h_d) / w_r
    excess = d - w_r
    quad_tail = (1.0 - 0.5 * h_d / w_r) + (excess / w_r) + (excess * excess) / (w_r * w_r)
    return np.where(
        d <= h_d,
        quad_linear,
        np.where(d <= w_r, lin_mid, quad_tail),
    )


def huber_hinge_deriv(
    d: np.ndarray,
    huber_delta_k: float = 0.05,
    w_ref: float = 5.0,
) -> np.ndarray:
    """Derivative ds_HH/dd >= 0 used for zone flow prioritization and KKT checks."""
    d_pos = np.maximum(0.0, d)
    h_d = float(huber_delta_k)
    w_r = float(w_ref)
    return np.where(
        d_pos <= h_d,
        d_pos / (w_r * h_d),
        np.where(
            d_pos <= w_r,
            1.0 / w_r,
            (1.0 / w_r) + 2.0 * (d_pos - w_r) / (w_r * w_r),
        ),
    )


def prox_u(
    v_u: np.ndarray,
    c_heat_tilde: np.ndarray,
    c_cool_tilde: np.ndarray,
    rho_admm: float,
    eps_u_tilde: np.ndarray,
    u_min: np.ndarray,
    u_max: np.ndarray,
) -> np.ndarray:
    """Closed-form box-constrained asymmetric shrinkage proximal operator for u_tilde."""
    rho_v = float(rho_admm) * v_u
    denom = np.maximum(float(rho_admm) + eps_u_tilde, 1e-12)
    u_raw = np.where(
        rho_v > c_heat_tilde,
        (rho_v - c_heat_tilde) / denom,
        np.where(
            rho_v < -c_cool_tilde,
            (rho_v + c_cool_tilde) / denom,
            0.0,
        ),
    )
    return np.clip(u_raw, u_min, u_max)


def prox_z(
    v_z: np.ndarray,
    alpha_comf: np.ndarray,
    l_bound: np.ndarray,
    u_bound: np.ndarray,
    rho_admm: float,
    gamma_term: float = 0.0,
    l_next: float | np.ndarray | None = None,
    u_next: float | np.ndarray | None = None,
    huber_delta_k: float = 0.05,
    w_ref: float = 5.0,
) -> np.ndarray:
    """Closed-form 4-branch C1 Huber-Hinge proximal operator with exact terminal shadow merge."""
    v_eff = np.array(v_z, dtype=np.float64, copy=True)
    rho_eff = np.full(v_eff.shape, float(rho_admm), dtype=np.float64)

    if gamma_term > 0.0 and l_next is not None and u_next is not None:
        if v_eff.ndim == 2:
            v_last = v_eff[:, -1]
            l_nxt_eff = np.maximum(l_next, l_bound[:, -1])
            u_nxt_eff = np.minimum(u_next, u_bound[:, -1])
            rho_plus_g = float(rho_admm) + float(gamma_term)
            below = v_last < l_nxt_eff
            above = v_last > u_nxt_eff
            v_eff[:, -1] = np.where(
                below,
                (float(rho_admm) * v_last + float(gamma_term) * l_nxt_eff) / rho_plus_g,
                np.where(
                    above,
                    (float(rho_admm) * v_last + float(gamma_term) * u_nxt_eff) / rho_plus_g,
                    v_last,
                ),
            )
            rho_eff[:, -1] = np.where(below | above, rho_plus_g, float(rho_admm))
        else:
            l_nxt_eff = np.maximum(l_next, l_bound)
            u_nxt_eff = np.minimum(u_next, u_bound)
            rho_plus_g = float(rho_admm) + float(gamma_term)
            below = v_eff < l_nxt_eff
            above = v_eff > u_nxt_eff
            v_eff = np.where(
                below,
                (float(rho_admm) * v_eff + float(gamma_term) * l_nxt_eff) / rho_plus_g,
                np.where(
                    above,
                    (float(rho_admm) * v_eff + float(gamma_term) * u_nxt_eff) / rho_plus_g,
                    v_eff,
                ),
            )
            rho_eff = np.where(below | above, rho_plus_g, float(rho_admm))

    h_d = float(huber_delta_k)
    w_r = float(w_ref)
    inv_rw = alpha_comf / (np.maximum(rho_eff, 1e-12) * w_r)

    d_v = np.maximum(0.0, np.maximum(l_bound - v_eff, v_eff - u_bound))
    d1 = h_d + inv_rw
    d2 = w_r + inv_rw

    b2 = (rho_eff * d_v) / np.maximum(rho_eff + alpha_comf / (w_r * h_d), 1e-12)
    b3 = d_v - inv_rw
    b4 = w_r + (rho_eff * (d_v - w_r) - alpha_comf / w_r) / np.maximum(
        rho_eff + 2.0 * alpha_comf / (w_r * w_r), 1e-12
    )

    d_star = np.where(
        d_v <= 0.0,
        0.0,
        np.where(
            d_v <= d1,
            b2,
            np.where(d_v <= d2, b3, b4),
        ),
    )

    return np.where(
        v_eff < l_bound,
        l_bound - d_star,
        np.where(v_eff > u_bound, u_bound + d_star, v_eff),
    )


class MoveBlockedADMMPlanner:
    """Pre-scaled move-blocked ADMM Economic MPC planner for V coupled zones."""

    def __init__(self, cfg: PolicyConfig) -> None:
        self.cfg = cfg
        self.block_sizes = np.asarray(cfg.block_sizes, dtype=np.int32)
        self.b_count = int(self.block_sizes.size)
        self.h_steps = int(cfg.horizon_steps)
        edges = np.concatenate(([0], np.cumsum(self.block_sizes)))
        self.b_starts = edges[:-1]
        self.b_ends = edges[1:]
        self.block_mids = 0.5 * (self.b_starts + self.b_ends).astype(np.float64)

    def _compute_passive_operators(
        self, rc: RCParams
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute vectorized 2-node passive step matrices M_z, g_{u,z}, and q_exo multipliers."""
        c_eff_dt = rc.c_eff / DT_SEC
        c_m_dt = rc.c_m / DT_SEC
        g_m = rc.g_m
        g_int_row_sum = np.sum(rc.g_int, axis=1)

        a11 = c_eff_dt + rc.g_ext + g_int_row_sum + g_m
        a22 = c_m_dt + g_m
        det = np.maximum(a11 * a22 - g_m * g_m, 1e-12)
        inv_det = 1.0 / det

        m00 = (a22 * c_eff_dt) * inv_det
        m01 = (g_m * c_m_dt) * inv_det
        m10 = (g_m * c_eff_dt) * inv_det
        m11 = (a11 * c_m_dt) * inv_det

        m_mat = np.empty((c_eff_dt.size, 2, 2), dtype=np.float64)
        m_mat[:, 0, 0] = m00
        m_mat[:, 0, 1] = m01
        m_mat[:, 1, 0] = m10
        m_mat[:, 1, 1] = m11

        g_u = np.column_stack((a22 * inv_det, g_m * inv_det))
        m_coup = (c_m_dt * g_m) / np.maximum(a22, 1e-9)
        d_z0 = c_eff_dt + rc.g_ext + g_int_row_sum + m_coup
        return m_mat, g_u, d_z0, m_coup, a22

    def _refresh_step_response(
        self,
        step_count: int,
        admm_state: ADMMState,
        rc: RCParams,
        exo: ExogenousHorizon,
        v_zones: int,
    ) -> None:
        """Build S_blk (V, B, B), pre-scaled M_inv (V, B, B), and shift sensitivity r_shift."""
        if v_zones == 0:
            admm_state.s_blk = np.empty((0, self.b_count, self.b_count), dtype=np.float64)
            admm_state.s_scale = np.empty(0, dtype=np.float64)
            admm_state.m_inv = np.empty((0, self.b_count, self.b_count), dtype=np.float64)
            admm_state.r_shift = np.empty((0, max(self.b_count - 1, 0)), dtype=np.float64)
            admm_state.last_refresh_step = step_count
            admm_state.last_regime_key = exo.regime_key
            admm_state.last_theta_glob = rc.theta_glob.copy()
            return

        m_mat, g_u, _, _, _ = self._compute_passive_operators(rc)
        h_imp = np.empty((v_zones, self.h_steps), dtype=np.float64)
        state = g_u.copy()
        for l_idx in range(self.h_steps):
            h_imp[:, l_idx] = state[:, 0]
            if l_idx + 1 < self.h_steps:
                state = np.einsum("vij,vj->vi", m_mat, state)

        h_cum = np.zeros((v_zones, self.h_steps + 1), dtype=np.float64)
        h_cum[:, 1:] = np.cumsum(h_imp, axis=1)

        s_step_blk = np.zeros((v_zones, self.h_steps, self.b_count), dtype=np.float64)
        j_grid = np.arange(self.h_steps, dtype=np.int32)
        for b_col in range(self.b_count):
            s_c = int(self.b_starts[b_col])
            e_c = int(self.b_ends[b_col])
            valid = j_grid >= s_c
            j_val = j_grid[valid]
            hi = j_val - s_c + 1
            lo = np.maximum(0, j_val - e_c + 1)
            s_step_blk[:, valid, b_col] = h_cum[:, hi] - h_cum[:, lo]

        s_blk = np.zeros((v_zones, self.b_count, self.b_count), dtype=np.float64)
        for b_row in range(self.b_count):
            s_r = int(self.b_starts[b_row])
            e_r = int(self.b_ends[b_row])
            s_blk[:, b_row, :] = np.mean(s_step_blk[:, s_r:e_r, :], axis=1)

        s_scale = np.maximum(s_blk[:, 0, 0], 1e-8)
        s_tilde = s_blk / s_scale[:, None, None]

        gram = np.broadcast_to(
            np.eye(self.b_count, dtype=np.float64), (v_zones, self.b_count, self.b_count)
        ) + np.einsum("vji,vjk->vik", s_tilde, s_tilde)
        try:
            m_inv = np.linalg.inv(gram)
        except np.linalg.LinAlgError:
            m_inv = np.broadcast_to(
                np.eye(self.b_count, dtype=np.float64), (v_zones, self.b_count, self.b_count)
            ).copy()

        r_shift = np.empty((v_zones, max(self.b_count - 1, 0)), dtype=np.float64)
        h0_safe = np.maximum(h_imp[:, 0], 1e-8)
        for b_row in range(1, self.b_count):
            s_r = int(self.b_starts[b_row])
            e_r = int(self.b_ends[b_row])
            r_shift[:, b_row - 1] = np.mean(h_imp[:, s_r:e_r], axis=1) / h0_safe

        admm_state.s_blk = s_blk
        admm_state.s_scale = s_scale
        admm_state.m_inv = m_inv
        admm_state.r_shift = r_shift
        admm_state.last_refresh_step = step_count
        admm_state.last_regime_key = exo.regime_key
        admm_state.last_theta_glob = rc.theta_glob.copy()

    def _compute_free_response(
        self,
        t_air_hat: np.ndarray,
        t_mass_hat: np.ndarray,
        d_hat: np.ndarray,
        rc: RCParams,
        geom: ZoneGeometry,
        exo: ExogenousHorizon,
        z_full_prev: np.ndarray | None,
    ) -> np.ndarray:
        """Roll out H-step passive 2-node response with 1-pass Jacobi neighbor coupling."""
        v_zones = int(t_air_hat.size)
        if v_zones == 0:
            return np.empty((0, self.h_steps), dtype=np.float64)

        m_mat, g_u, _, _, _ = self._compute_passive_operators(rc)
        q_int_all = np.where(exo.comfort_active, 10.0, 2.0)[None, :] * geom.area_m2[:, None]
        q_occ_all = (70.0 / float(v_zones)) * exo.n_occ_tot_hat[None, :]
        d_decay = 0.96 ** np.arange(self.h_steps, dtype=np.float64)
        q_d_all = d_hat[:, None] * d_decay[None, :]
        q_ext_all = rc.g_ext[:, None] * exo.t_out_hat[None, :]
        q_fixed = q_ext_all + q_int_all + q_occ_all + q_d_all

        def _rollout(t_nbr_traj: np.ndarray) -> np.ndarray:
            q_nbr = rc.g_int @ t_nbr_traj
            q_exo = q_fixed + q_nbr
            x = np.column_stack((t_air_hat, t_mass_hat))
            t_out = np.empty((v_zones, self.h_steps), dtype=np.float64)
            for j in range(self.h_steps):
                x = np.einsum("vij,vj->vi", m_mat, x) + g_u * q_exo[:, j : j + 1]
                t_out[:, j] = x[:, 0]
            return t_out

        if z_full_prev is not None and z_full_prev.shape == (v_zones, self.h_steps):
            t_nbr = np.empty((v_zones, self.h_steps), dtype=np.float64)
            t_nbr[:, :-1] = z_full_prev[:, 1:]
            t_nbr[:, -1] = z_full_prev[:, -1]
            return np.clip(_rollout(t_nbr), 180.0, 360.0)

        t_flat = np.broadcast_to(t_air_hat[:, None], (v_zones, self.h_steps))
        t_pass1 = np.clip(_rollout(t_flat), 180.0, 360.0)
        return np.clip(_rollout(t_pass1), 180.0, 360.0)

    def solve(
        self,
        step_count: int,
        dec: DecodedObs,
        t_air_hat: np.ndarray,
        t_mass_hat: np.ndarray,
        d_hat: np.ndarray,
        rc: RCParams,
        geom: ZoneGeometry,
        exo: ExogenousHorizon,
        idx: IndexMaps,
        admm_state: ADMMState,
    ) -> MPCPlan:
        """Compute B-block move-blocked ADMM EMPC plan over the 7-hour horizon."""
        del idx  # Kept explicit in signature for interface clarity.
        v_zones = int(t_air_hat.size)
        b_cnt = self.b_count
        h_cnt = self.h_steps

        if v_zones == 0:
            empty_vb = np.empty((0, b_cnt), dtype=np.float64)
            empty_v = np.empty(0, dtype=np.float64)
            zeros_h = np.zeros(h_cnt, dtype=np.float64)
            return MPCPlan(
                q_hvac_target_w=empty_v,
                t_aim_next_k=empty_v,
                t_free_next_k=empty_v,
                d_z0_stiffness=empty_v,
                u_blocks_w=empty_vb,
                z_blocks_k=empty_vb,
                w_risk_blocks=empty_vb,
                l_blocks=empty_vb,
                u_lim_blocks=empty_vb,
                q_heat_fut_total_w=zeros_h,
                q_heat_fut_peak_w=zeros_h,
            )

        need_refresh = (
            admm_state.s_blk is None
            or admm_state.s_blk.shape != (v_zones, b_cnt, b_cnt)
            or (step_count - admm_state.last_refresh_step) >= self.cfg.admm_refresh_interval
            or exo.regime_key != admm_state.last_regime_key
            or admm_state.last_theta_glob is None
            or float(np.max(np.abs(rc.theta_glob - admm_state.last_theta_glob))) > 0.04
        )
        if need_refresh:
            self._refresh_step_response(step_count, admm_state, rc, exo, v_zones)

        assert admm_state.s_blk is not None
        assert admm_state.s_scale is not None
        assert admm_state.m_inv is not None
        assert admm_state.r_shift is not None

        s_blk = admm_state.s_blk
        s_scale = admm_state.s_scale
        s_tilde = s_blk / s_scale[:, None, None]
        m_inv = admm_state.m_inv
        _, _, d_z0, _, _ = self._compute_passive_operators(rc)

        t_free_full = self._compute_free_response(
            t_air_hat,
            t_mass_hat,
            d_hat,
            rc,
            geom,
            exo,
            admm_state.z_full_prev,
        )
        t_free_blk = np.empty((v_zones, b_cnt), dtype=np.float64)
        for b_idx in range(b_cnt):
            s_r = int(self.b_starts[b_idx])
            e_r = int(self.b_ends[b_idx])
            t_free_blk[:, b_idx] = np.mean(t_free_full[:, s_r:e_r], axis=1)

        # Aggregate exogenous targets & costs per block
        c_heat_blk = np.empty(b_cnt, dtype=np.float64)
        c_cool_blk = np.empty(b_cnt, dtype=np.float64)
        n_occ_blk = np.empty(b_cnt, dtype=np.float64)
        comfort_active_blk = np.zeros(b_cnt, dtype=bool)
        l_blk_1d = np.empty(b_cnt, dtype=np.float64)
        u_blk_1d = np.empty(b_cnt, dtype=np.float64)
        for b_idx in range(b_cnt):
            s_r = int(self.b_starts[b_idx])
            e_r = int(self.b_ends[b_idx])
            comf_slice = exo.comfort_active[s_r:e_r]
            any_comf = bool(np.any(comf_slice))
            comfort_active_blk[b_idx] = any_comf
            if any_comf:
                l_blk_1d[b_idx] = float(np.max(exo.comfort_band_low[s_r:e_r][comf_slice]))
                u_blk_1d[b_idx] = float(np.min(exo.comfort_band_high[s_r:e_r][comf_slice]))
            else:
                l_blk_1d[b_idx] = float(np.max(exo.comfort_band_low[s_r:e_r]))
                u_blk_1d[b_idx] = float(np.min(exo.comfort_band_high[s_r:e_r]))
            c_heat_blk[b_idx] = float(np.mean(exo.c_heat_per_w[s_r:e_r]))
            c_cool_blk[b_idx] = float(np.mean(exo.c_cool_per_w[s_r:e_r]))
            n_occ_blk[b_idx] = float(np.mean(exo.n_occ_tot_hat[s_r:e_r]))

        l_blocks = np.broadcast_to(l_blk_1d, (v_zones, b_cnt)).copy()
        u_lim_blocks = np.broadcast_to(u_blk_1d, (v_zones, b_cnt)).copy()

        # Physical power bounds and pre-scaled ADMM parameters
        u_max_w = np.minimum(
            60000.0,
            2414.4 * np.maximum(VAV_MAX_DISCHARGE_K - t_air_hat, 8.0),
        )
        u_min_w = -np.minimum(
            60000.0,
            2414.4 * np.maximum(t_air_hat - min(285.0, float(dec.t_out_mean_k)), 8.0),
        )
        u_tilde_min = (s_scale * u_min_w)[:, None]
        u_tilde_max = (s_scale * u_max_w)[:, None]

        # Warm-start via temporal interpolation across blocks
        if (
            admm_state.u_tilde is not None
            and admm_state.z_traj is not None
            and admm_state.u_tilde.shape == (v_zones, b_cnt)
        ):
            shifted_mids = np.clip(self.block_mids + 1.0, self.block_mids[0], self.block_mids[-1])
            u_tilde_init = np.empty((v_zones, b_cnt), dtype=np.float64)
            z_init = np.empty((v_zones, b_cnt), dtype=np.float64)
            for z_idx in range(v_zones):
                u_tilde_init[z_idx] = np.interp(shifted_mids, self.block_mids, admm_state.u_tilde[z_idx])
                z_init[z_idx] = np.interp(shifted_mids, self.block_mids, admm_state.z_traj[z_idx])
            u_tilde_cur = np.clip(u_tilde_init, u_tilde_min, u_tilde_max)
            z_traj_cur = z_init
            nu_u = 0.5 * admm_state.nu_u if admm_state.nu_u is not None else np.zeros((v_zones, b_cnt))
            nu_z = 0.5 * admm_state.nu_z if admm_state.nu_z is not None else np.zeros((v_zones, b_cnt))
        else:
            u_tilde_cur = np.zeros((v_zones, b_cnt), dtype=np.float64)
            z_traj_cur = t_free_blk.copy()
            nu_u = np.zeros((v_zones, b_cnt), dtype=np.float64)
            nu_z = np.zeros((v_zones, b_cnt), dtype=np.float64)

        # Comfort risk weights (reward-scaled 0.6/V + >2.5K low-occupancy extreme tail boost)
        d_init = np.maximum(0.0, np.maximum(l_blocks - z_traj_cur, z_traj_cur - u_lim_blocks))
        base_w = 0.6 / float(v_zones)
        safety_w = 0.004 / float(v_zones)
        w_risk_blocks = np.zeros((v_zones, b_cnt), dtype=np.float64)
        for b_idx in range(b_cnt):
            if comfort_active_blk[b_idx] or n_occ_blk[b_idx] > 0.0:
                occ_b = n_occ_blk[b_idx]
                act_b = min(1.0, max(occ_b, 0.5 if comfort_active_blk[b_idx] else 0.0) / 0.5)
                tail_scale = min(1.0, 1.0 / max(1.0, occ_b))
                tail_boost = 1.0 + self.cfg.eta_risk * tail_scale * (d_init[:, b_idx] > 2.5)
                w_risk_blocks[:, b_idx] = act_b * base_w * tail_boost
            else:
                outside_safety = ((t_free_blk[:, b_idx] < 286.0) | (t_free_blk[:, b_idx] > 300.0) | (z_traj_cur[:, b_idx] < 286.0) | (z_traj_cur[:, b_idx] > 300.0))
                w_risk_blocks[:, b_idx] = np.where(outside_safety, safety_w, 0.0)

        # Terminal Next-Morning Shadow Cost when upcoming comfort starts within 9 hours (108 steps)
        if exo.steps_to_next_comfort <= 108 and not comfort_active_blk[-1]:
            ramp = max(0.0, 1.0 - max(0, exo.steps_to_next_comfort - 84) / 24.0)
            gamma_term = ramp * base_w * 6.0
        else:
            gamma_term = 0.0

        m_b = self.block_sizes.astype(np.float64)[None, :]
        c_heat_tilde = m_b * c_heat_blk[None, :] / s_scale[:, None]
        c_cool_tilde = m_b * c_cool_blk[None, :] / s_scale[:, None]
        eps_u_tilde = (1e-8 / (float(v_zones) * (s_scale * s_scale)))[:, None]
        alpha_comf = m_b * w_risk_blocks
        rho_admm = self.cfg.admm_rho0 / float(v_zones)
        alpha_relax = self.cfg.admm_alpha

        for _ in range(self.cfg.admm_iters):
            rhs = (u_tilde_cur - nu_u) + np.einsum(
                "vji,vj->vi", s_tilde, z_traj_cur - t_free_blk - nu_z
            )
            x = np.einsum("vij,vj->vi", m_inv, rhs)
            y_lin = t_free_blk + np.einsum("vij,vj->vi", s_tilde, x)

            x_hat = alpha_relax * x + (1.0 - alpha_relax) * u_tilde_cur
            y_hat = alpha_relax * y_lin + (1.0 - alpha_relax) * z_traj_cur

            u_tilde_cur = prox_u(
                x_hat + nu_u,
                c_heat_tilde,
                c_cool_tilde,
                rho_admm,
                eps_u_tilde,
                u_tilde_min,
                u_tilde_max,
            )
            z_traj_cur = prox_z(
                y_hat + nu_z,
                alpha_comf,
                l_blocks,
                u_lim_blocks,
                rho_admm,
                gamma_term=gamma_term,
                l_next=exo.next_comfort_low,
                u_next=exo.next_comfort_high,
                huber_delta_k=self.cfg.huber_delta_k,
                w_ref=5.0,
            )
            nu_u += x_hat - u_tilde_cur
            nu_z += y_hat - z_traj_cur

        u_blocks_w = u_tilde_cur / s_scale[:, None]
        q_hvac_target_w = u_blocks_w[:, 0].copy()
        t_free_next_k = t_free_full[:, 0].copy()
        mpc_target = t_free_next_k + q_hvac_target_w / np.maximum(d_z0, 1e-6)
        t_aim_next_k = np.where(
            np.abs(q_hvac_target_w) <= 1e-6,
            t_free_next_k,
            t_air_hat + self.cfg.tau_smooth * (mpc_target - t_air_hat),
        )
        t_aim_next_k = np.clip(t_aim_next_k, 260.0, 330.0)

        u_step_w = np.repeat(u_blocks_w, self.block_sizes, axis=1)
        q_heat_fut = np.maximum(0.0, u_step_w)
        q_heat_fut_total_w = np.sum(q_heat_fut, axis=0)
        q_heat_fut_peak_w = np.max(q_heat_fut, axis=0)

        admm_state.u_tilde = u_tilde_cur.copy()
        admm_state.z_traj = z_traj_cur.copy()
        admm_state.nu_u = nu_u.copy()
        admm_state.nu_z = nu_z.copy()
        admm_state.z_full_prev = np.repeat(z_traj_cur, self.block_sizes, axis=1)

        return MPCPlan(
            q_hvac_target_w=q_hvac_target_w,
            t_aim_next_k=t_aim_next_k,
            t_free_next_k=t_free_next_k,
            d_z0_stiffness=d_z0,
            u_blocks_w=u_blocks_w,
            z_blocks_k=z_traj_cur.copy(),
            w_risk_blocks=w_risk_blocks,
            l_blocks=l_blocks,
            u_lim_blocks=u_lim_blocks,
            q_heat_fut_total_w=q_heat_fut_total_w,
            q_heat_fut_peak_w=q_heat_fut_peak_w,
        )
