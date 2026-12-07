"""Shield 2 (3-Node Reachable Tube & Analytical 1-D DCBF), 99+3 AHU-VAV Plant Inversion, Night Cold-Air Lock, and Diff-Hydronic Hw=36."""

from __future__ import annotations

import math

import numpy as np

from .mapping import compute_marginal_energy_weights
from .types import (
    AHU_COOLING_COP,
    AHU_FAN_EFF,
    AHU_MAX_RECIRC,
    AHU_MAX_SP_PA,
    AHU_MIN_SP_PA,
    BOILER_C_TANK_JK,
    BOILER_MAX_BURN_EXCESS_W,
    BOILER_UA_LOSS_WK,
    CAP_AIR_HVAC,
    CAP_WATER,
    CAP_WATER_VAV_MAX,
    DT_SEC,
    ECON_COOL_K_PER_PA,
    ECON_HEAT_K_PER_PA,
    HWS_MAX_DP_BAR,
    HWS_MIN_DP_BAR,
    KV_MAX_M3S_PER_SQRT_BAR,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
    VAV_DESIGN_SP_PA,
    VAV_MAX_DISCHARGE_K,
    VAV_MAX_FLOW_M3S,
    VAV_MIN_DAMPER,
    VAV_MIN_FLOW_FLOOR_M3S,
    WATER_TEMP_MAX_K,
    WATER_TEMP_MIN_K,
    AHUFSMState,
    DecodedObs,
    ForecastBundle,
    HWSFSMState,
    IndexMaps,
    LTIBlockOps,
    MPCPlan3Node,
    PlantDecision,
    RCParams3Node,
    ResidualActionBundle,
    RLMPCConfig,
    TerminalValueParams,
    WorldModelStateBundle,
)


_LIN_11 = np.linspace(0.0, 1.0, 11, dtype=np.float64)
_LIN_9 = np.linspace(0.0, 1.0, 9, dtype=np.float64)
_MESH_T_UNIT, _MESH_P_UNIT = np.meshgrid(_LIN_11, _LIN_9, indexing="ij")
_MESH_T_UNIT = np.ascontiguousarray(_MESH_T_UNIT.ravel())
_MESH_P_UNIT = np.ascontiguousarray(_MESH_P_UNIT.ravel())


def _huber_hinge_loss(
    z: np.ndarray,
    l_b: np.ndarray,
    u_b: np.ndarray,
    h_d: float = 0.05,
    w_r: float = 5.0,
) -> np.ndarray:
    """C1 two-piece linear-quadratic Huber-Hinge comfort regret matching simulator."""
    d = np.maximum(l_b - z, z - u_b)
    np.maximum(d, 0.0, out=d)
    d_max = float(d.max()) if d.size > 0 else 0.0
    if d_max == 0.0:
        return d
    inv_w = 1.0 / w_r
    out = np.where(d <= h_d, (0.5 * inv_w / h_d) * (d * d), (d - 0.5 * h_d) * inv_w)
    if d_max > w_r:
        ex = np.maximum(d - w_r, 0.0) * inv_w
        out += ex * ex
    return out


def _huber_hinge_deriv(
    d: np.ndarray,
    h_d: float = 0.05,
    w_r: float = 5.0,
) -> np.ndarray:
    """Non-negative derivative ds_HH/dd for deviation d >= 0."""
    return np.where(
        d <= h_d,
        d / (w_r * h_d),
        np.where(d <= w_r, 1.0 / w_r, (1.0 / w_r) + 2.0 * (d - w_r) / (w_r * w_r)),
    )


def compute_reachable_tube(
    t_air_hat: np.ndarray,
    t_mass_hat: np.ndarray,
    t_wall_hat: np.ndarray,
    rc: RCParams3Node,
    ops: LTIBlockOps,
    dec: DecodedObs,
    fc: ForecastBundle,
    idx: IndexMaps,
    cfg: RLMPCConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3-Node cold-wall-aware max recovery rates and current-step reachable tube [L_reach, U_reach]."""
    v_zones = int(t_air_hat.size)
    if v_zones == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty

    t_comf_lo = float(fc.next_comfort_low)
    t_comf_hi = float(fc.next_comfort_high)
    t_out_ref = float(fc.t_out_q10[0]) if fc.t_out_q10.size > 0 else float(dec.t_out_mean_k)

    # Effective per-zone max airflow conductance
    v_max_eff = np.clip(dec.zone_max_flows, 0.05, VAV_MAX_FLOW_M3S)
    g_max_eff = CAP_AIR_HVAC * v_max_eff
    denom = np.maximum(ops.d_z0_3 + g_max_eff, 1.0)

    # 3-Node cold-wall & thermal-mass heat sinks during heating recovery
    q_sink_heat = (
        ops.W_mem * np.maximum(0.0, t_comf_lo - t_wall_hat)
        + ops.W_amb * np.maximum(0.0, t_comf_lo - t_out_ref)
        + rc.g_m * np.maximum(0.0, t_comf_lo - t_mass_hat)
    )
    # Available discharge temperature headroom (boiler can ramp at 2.5 K/step toward 350 K)
    steps_rem = max(0, int(fc.steps_to_next_comfort))
    t_w_avail = min(WATER_TEMP_MAX_K, float(dec.t_water_k) + 2.5 * min(steps_rem, 16))
    t_dis_cap = min(max(t_w_avail, SUPPLY_AIR_MAX_K), VAV_MAX_DISCHARGE_K)
    q_heat_cap_max = np.minimum(60000.0, g_max_eff * np.maximum(0.0, t_dis_cap - t_comf_lo))
    r_heat_max = np.clip(
        np.maximum(0.0, q_heat_cap_max - q_sink_heat) / denom,
        0.02,
        2.5,
    )

    # 3-Node warm-wall & thermal-mass heat gains during cooling recovery
    t_out_hi = float(fc.t_out_q90[0]) if fc.t_out_q90.size > 0 else float(dec.t_out_mean_k)
    q_sink_cool = (
        ops.W_mem * np.maximum(0.0, t_wall_hat - t_comf_hi)
        + ops.W_amb * np.maximum(0.0, t_out_hi - t_comf_hi)
        + rc.g_m * np.maximum(0.0, t_mass_hat - t_comf_hi)
    )
    t_sup_cool_cap = min(SUPPLY_AIR_MIN_K, t_out_ref)
    q_cool_cap_max = np.minimum(60000.0, g_max_eff * np.maximum(0.0, t_comf_hi - t_sup_cool_cap))
    r_cool_max = np.clip(
        np.maximum(0.0, q_cool_cap_max - q_sink_cool) / denom,
        0.02,
        2.5,
    )

    alpha_tube = float(cfg.reachable_alpha_tube)
    dk0 = float(max(0, steps_rem - 1)) if not bool(fc.comfort_active[0]) else 0.0
    l_reach = np.maximum(278.0, t_comf_lo - alpha_tube * r_heat_max * dk0)
    u_reach = np.minimum(303.0, t_comf_hi + alpha_tube * r_cool_max * dk0)
    bad = l_reach > u_reach
    if np.any(bad):
        mid = 0.5 * (l_reach + u_reach)
        l_reach = np.where(bad, mid, l_reach)
        u_reach = np.where(bad, mid, u_reach)
    return r_heat_max, r_cool_max, l_reach, u_reach


def compute_reachable_tube_blocks(
    r_heat_max: np.ndarray,
    r_cool_max: np.ndarray,
    fc: ForecastBundle,
    cfg: RLMPCConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-zone per-block night reachable set bounds (V, B) for ADMM-EMPC."""
    v_zones = int(r_heat_max.size)
    block_sizes = np.asarray(cfg.block_sizes, dtype=np.int32)
    b_cnt = int(block_sizes.size)
    if v_zones == 0:
        return np.empty((0, b_cnt), dtype=np.float64), np.empty((0, b_cnt), dtype=np.float64)

    b_ends = np.cumsum(block_sizes)
    steps_rem = max(0, int(fc.steps_to_next_comfort))
    dk_b = np.maximum(0, steps_rem - b_ends).astype(np.float64)  # (B,)
    alpha_tube = float(cfg.reachable_alpha_tube)
    t_comf_lo = float(fc.next_comfort_low)
    t_comf_hi = float(fc.next_comfort_high)

    l_blk = np.maximum(278.0, t_comf_lo - alpha_tube * r_heat_max[:, None] * dk_b[None, :])
    u_blk = np.minimum(303.0, t_comf_hi + alpha_tube * r_cool_max[:, None] * dk_b[None, :])
    bad = l_blk > u_blk
    if np.any(bad):
        mid = 0.5 * (l_blk + u_blk)
        l_blk = np.where(bad, mid, l_blk)
        u_blk = np.where(bad, mid, u_blk)
    return l_blk, u_blk


def apply_reachable_dcbf(
    t_aim_nom: np.ndarray,
    t_air_hat: np.ndarray,
    l_reach: np.ndarray,
    u_reach: np.ndarray,
    gamma_cbf: float = 0.25,
) -> np.ndarray:
    """One-sided analytical 1-D DCBF projection: blocks excursions without throttling cold/hot recovery."""
    g = float(np.clip(gamma_cbf, 0.0, 1.0))
    lo_cbf = np.where(t_air_hat >= l_reach, l_reach, l_reach + (1.0 - g) * (t_air_hat - l_reach))
    hi_cbf = np.where(t_air_hat <= u_reach, u_reach, u_reach + (1.0 - g) * (t_air_hat - u_reach))
    lo_eff = np.minimum(lo_cbf, hi_cbf)
    hi_eff = np.maximum(lo_cbf, hi_cbf)
    return np.clip(t_aim_nom, lo_eff, hi_eff)


def solve_economizer(
    t_sp: np.ndarray,
    p_st: np.ndarray,
    t_ret: float | np.ndarray,
    t_out: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form proportional economizer matching air_handler fan vs cooling power."""
    f_min = 1.0 - AHU_MAX_RECIRC  # 0.30
    dt_be_cool = ECON_COOL_K_PER_PA * p_st
    dt_be_heat = ECON_HEAT_K_PER_PA * p_st

    cool_mode = t_sp < t_ret
    cool_beneficial = cool_mode & (t_out < t_ret - dt_be_cool)
    heat_beneficial = (~cool_mode) & (t_out > t_ret + dt_be_heat)

    f_cool = np.minimum(np.maximum((t_ret - t_sp) / np.maximum(t_ret - t_out, 1e-9), f_min), 1.0)
    f_heat = np.minimum(np.maximum((t_sp - t_ret) / np.maximum(t_out - t_ret, 1e-9), f_min), 1.0)

    f_star = np.where(
        cool_beneficial,
        f_cool,
        np.where(heat_beneficial, f_heat, f_min),
    )
    r_star = np.minimum(np.maximum(1.0 - f_star, 0.0), AHU_MAX_RECIRC)
    t_mix = r_star * t_ret + (1.0 - r_star) * t_out
    t_sup = np.minimum(t_mix, t_sp)
    return r_star, t_mix, t_sup, 1.0 - r_star


def _invert_zones_dual_max(
    t_sup: np.ndarray,
    p_st: np.ndarray,
    t_air: np.ndarray,
    t_aim: np.ndarray,
    t_free: np.ndarray,
    d_z0: np.ndarray,
    v_max_z: np.ndarray,
    t_water_k: float,
    precomp_flow: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Backward-Euler zone cooling & Dual-Maximum Stage 1-2 reheat on (M, Va)."""
    if precomp_flow is not None:
        v_min_cand, v_max_cand, g_min, g_max = precomp_flow
    else:
        flow_scale = np.sqrt(np.maximum(p_st, AHU_MIN_SP_PA) / VAV_DESIGN_SP_PA)[:, None]
        v_max_cand = v_max_z[None, :] * flow_scale
        v_min_cand = VAV_MIN_DAMPER * v_max_cand
        g_max = CAP_AIR_HVAC * v_max_cand
        g_min = CAP_AIR_HVAC * v_min_cand

    t_sup_2d = t_sup[:, None]
    t_aim_2d = t_aim[None, :]
    t_free_2d = t_free[None, :]
    cool_mask_1d = t_aim < t_free
    all_cool = bool(np.all(cool_mask_1d))
    any_cool = all_cool or bool(np.any(cool_mask_1d))

    if any_cool:
        q_cool_num = (d_z0 * (t_free - t_aim))[None, :]
        g_cool_exact = np.minimum(
            np.maximum(q_cool_num / np.maximum(t_aim_2d - t_sup_2d, 1e-6), g_min),
            g_max,
        )
        g_cool = np.where(
            t_sup_2d < t_aim_2d - 1e-3,
            g_cool_exact,
            np.where(t_sup_2d < t_free_2d, g_max, g_min),
        )

    if all_cool:
        g_air = g_cool
        q_rh_req = np.zeros_like(g_air)
    else:
        t_dis_lim = np.minimum(np.maximum(float(t_water_k), t_sup_2d), VAV_MAX_DISCHARGE_K)
        t_air_2d = t_air[None, :]
        q_heat_num = (d_z0 * (t_aim - t_free))[None, :]
        q_rh_1 = q_heat_num + g_min * (t_aim_2d - t_sup_2d)
        headroom_dis = np.maximum(0.0, t_dis_lim - t_sup_2d)
        q_cap_1 = g_min * headroom_dis
        stage1_ok = q_rh_1 <= q_cap_1

        g_2a = np.minimum(
            np.maximum(q_heat_num / np.maximum(t_dis_lim - t_aim_2d, 1e-6), g_min),
            g_max,
        )
        g_stage2 = np.where(
            t_dis_lim > t_aim_2d + 0.1,
            g_2a,
            np.where(t_dis_lim > t_air_2d + 0.1, g_max, g_min),
        )

        g_heat = np.where(stage1_ok, g_min, g_stage2)
        q_heat = np.where(stage1_ok, np.maximum(0.0, q_rh_1), g_stage2 * headroom_dis)

        if any_cool:
            cool_mask = cool_mask_1d[None, :]
            g_air = np.where(cool_mask, g_cool, g_heat)
            q_rh_req = np.where(cool_mask, 0.0, q_heat)
        else:
            g_air = g_heat
            q_rh_req = q_heat

    d_cand = np.minimum(np.maximum(g_air / np.maximum(g_max, 1e-9), VAV_MIN_DAMPER), 1.0)
    v_unres = d_cand * v_max_cand
    return d_cand, v_unres, v_min_cand, v_max_cand, g_air, q_rh_req


def _apply_flow_cap_water_filling(
    d_cand: np.ndarray,
    v_unres: np.ndarray,
    v_min_cand: np.ndarray,
    v_max_cand: np.ndarray,
    q_rh_req: np.ndarray,
    t_sup: np.ndarray,
    t_water_k: float,
    ahu_cap: float,
    prio_z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enforce AHU volumetric flow ceiling (<= 20 m^3/s) via lowest-priority-first curtailment."""
    v_sum = np.sum(v_unres, axis=1)
    v_actual = v_unres.copy()
    d_out = d_cand.copy()
    q_out = q_rh_req.copy()

    over_idx = np.flatnonzero(v_sum > ahu_cap + 1e-9)
    if over_idx.size > 0:
        order = np.argsort(prio_z, kind="mergesort")
        for c_idx in over_idx:
            excess = float(v_sum[c_idx] - ahu_cap)
            for z_idx in order:
                if excess <= 1e-9:
                    break
                headroom = float(v_actual[c_idx, z_idx] - v_min_cand[c_idx, z_idx])
                if headroom > 0.0:
                    cut = min(excess, headroom)
                    v_actual[c_idx, z_idx] -= cut
                    d_out[c_idx, z_idx] = float(
                        np.clip(
                            v_actual[c_idx, z_idx] / max(float(v_max_cand[c_idx, z_idx]), 1e-9),
                            VAV_MIN_DAMPER,
                            1.0,
                        )
                    )
                    excess -= cut
            new_sum = float(np.sum(v_actual[c_idx]))
            if new_sum > ahu_cap + 1e-9:
                v_actual[c_idx] *= ahu_cap / max(new_sum, 1e-9)

        g_eff = CAP_AIR_HVAC * v_actual[over_idx]
        t_sup_over = t_sup[over_idx, None]
        t_dis_over = np.minimum(np.maximum(float(t_water_k), t_sup_over), VAV_MAX_DISCHARGE_K)
        q_cap = g_eff * np.maximum(0.0, t_dis_over - t_sup_over)
        q_out[over_idx] = np.minimum(q_out[over_idx], q_cap)

    g_air_eff = CAP_AIR_HVAC * v_actual
    return d_out, g_air_eff, q_out


def _eval_boiler_ode_batch(
    tw_sp_blk_batch: np.ndarray,
    t_w0: float,
    q_coil_seq: np.ndarray,
    q_coil_peak_seq: np.ndarray,
    t_out_q10_seq: np.ndarray,
    t_w_req_seq: np.ndarray,
    lam_gas_seq: np.ndarray,
    shortfall_weight: float,
    term_val: TerminalValueParams,
    block_sizes: np.ndarray,
    w_min: float,
    w_max: float,
) -> np.ndarray:
    """Vectorized exact boiler.py ODE evaluation on (M, B_w) setpoint block schedules over H_w=36 steps."""
    m_cnt = int(tw_sp_blk_batch.shape[0])
    tw_sp_steps = np.repeat(np.clip(tw_sp_blk_batch, w_min, w_max), block_sizes, axis=1)
    h_w = int(q_coil_seq.size)

    t_w = np.full(m_cnt, float(t_w0), dtype=np.float64)
    total_cost = np.zeros(m_cnt, dtype=np.float64)

    for j in range(h_w):
        q_coil_j = float(q_coil_seq[j])
        q_loss_j = BOILER_UA_LOSS_WK * np.maximum(0.0, t_w - float(t_out_q10_seq[j]))
        q_need_j = BOILER_C_TANK_JK * (tw_sp_steps[:, j] - t_w) / DT_SEC + q_coil_j + q_loss_j
        q_burn_j = np.clip(q_need_j, 0.0, q_coil_j + q_loss_j + BOILER_MAX_BURN_EXCESS_W)
        t_w_next = np.clip(
            t_w + ((q_burn_j - q_coil_j - q_loss_j) * DT_SEC) / BOILER_C_TANK_JK,
            w_min,
            w_max,
        )

        # Shortfall penalty if tank temperature cannot satisfy required peak coil water temperature
        if float(q_coil_peak_seq[j]) > 50.0:
            dq_short = CAP_WATER_VAV_MAX * np.maximum(0.0, float(t_w_req_seq[j]) - t_w)
            total_cost += shortfall_weight * dq_short

        total_cost += float(lam_gas_seq[j]) * q_burn_j
        t_w = t_w_next

    # Credit useful stored sensible heat remaining in the tank at H_w
    t_w_req_max = float(np.max(t_w_req_seq)) if np.any(q_coil_peak_seq > 50.0) else float(w_min)
    stored_useful_w = BOILER_C_TANK_JK * np.maximum(0.0, np.minimum(t_w, t_w_req_max) - float(t_w0)) / DT_SEC
    total_cost -= float(lam_gas_seq[-1]) * stored_useful_w

    # Terminal tank value Phi_psi^tank(T_{w, H_w})
    diff_term = t_w - float(term_val.tank_t_ref)
    phi_tank = (
        0.5 * float(term_val.tank_gamma_pos) * np.maximum(0.0, diff_term) ** 2
        + 0.5 * float(term_val.tank_gamma_neg) * np.maximum(0.0, -diff_term) ** 2
        + float(term_val.tank_beta) * diff_term
    )
    total_cost += phi_tank
    return total_cost


def solve_diff_hydronic(
    ahu_run: np.ndarray,
    zone_t_sup: np.ndarray,
    zone_c_air: np.ndarray,
    zone_reheat_req_w: np.ndarray,
    dec: DecodedObs,
    fc: ForecastBundle,
    mpc_plan: MPCPlan3Node,
    term_val: TerminalValueParams,
    res_act: ResidualActionBundle,
    hws_fsm: HWSFSMState,
    idx: IndexMaps,
    cfg: RLMPCConfig,
    t_air_hat: np.ndarray,
    lambda_elec_0: float,
    lambda_gas_0: float,
) -> tuple[int, float, float, np.ndarray]:
    """2-Phase Hydronic: Phase 1 exact valve/DP equalization; Phase 2 Diff-Hydronic Hw=36 (Bw=6) + Gas Trap Guard."""
    v_zones = idx.V
    w_min = max(WATER_TEMP_MIN_K, idx.hws_temp_range.min_native)
    w_max = min(WATER_TEMP_MAX_K, idx.hws_temp_range.max_native)
    if v_zones == 0:
        return 0, 0.0, float(w_min), np.empty(0, dtype=np.float64)

    ahu_on_zone = ahu_run[idx.zone_to_ahu] > 0
    q_rh_req = np.where(ahu_on_zone, np.maximum(0.0, zone_reheat_req_w), 0.0)
    q_rh_tot = float(np.sum(q_rh_req))

    req_mask = ahu_on_zone & (q_rh_req > 1e-6)
    min_t_sup_act = (
        float(np.min(zone_t_sup[req_mask])) if np.any(req_mask) else SUPPLY_AIR_MAX_K
    )

    # Phase 1: Pump Schmitt Trigger & exact valve/DP equalization at actual T_w(t_k)
    can_heat = (q_rh_tot > 0.0) and (dec.t_water_k > min_t_sup_act + 0.5)
    if not can_heat:
        next_hws_on = False
    elif q_rh_tot > cfg.hws_q_on_w:
        next_hws_on = True
    elif q_rh_tot < cfg.hws_q_off_w:
        next_hws_on = False
    else:
        next_hws_on = bool(hws_fsm.is_on)

    hws_run = 0
    hws_dp_bar = 0.0
    zone_reheat_valve = np.zeros(v_zones, dtype=np.float64)
    q_coil_actual = 0.0

    if next_hws_on:
        heat_z = req_mask & (dec.t_water_k > zone_t_sup + 0.5)
        v_w_req = np.zeros(v_zones, dtype=np.float64)
        if np.any(heat_z):
            c_a = np.maximum(zone_c_air[heat_z], 1e-6)
            t_sup_z = zone_t_sup[heat_z]
            gap_z = dec.t_water_k - t_sup_z
            q_cap_z = np.maximum(
                0.0,
                c_a * np.minimum(VAV_MAX_DISCHARGE_K - t_sup_z, gap_z),
            )
            q_eff_z = np.minimum(q_rh_req[heat_z], 0.999 * q_cap_z)
            c_w_req = np.minimum(c_a, q_eff_z / np.maximum(gap_z, 1.0))
            v_w_req[heat_z] = c_w_req / CAP_WATER

        v_w_max = float(np.max(v_w_req))
        if v_w_max <= 1e-11:
            next_hws_on = False
        else:
            u_tgt = cfg.u_valve_target
            dp_raw = (v_w_max / (KV_MAX_M3S_PER_SQRT_BAR * u_tgt)) ** 2
            if HWS_MIN_DP_BAR <= dp_raw <= HWS_MAX_DP_BAR:
                hws_dp_bar = float(dp_raw)
                zone_reheat_valve = np.clip(u_tgt * (v_w_req / v_w_max), 0.0, 1.0)
            elif dp_raw < HWS_MIN_DP_BAR:
                hws_dp_bar = HWS_MIN_DP_BAR
                zone_reheat_valve = np.clip(
                    v_w_req / (KV_MAX_M3S_PER_SQRT_BAR * math.sqrt(HWS_MIN_DP_BAR)),
                    0.0,
                    1.0,
                )
            else:
                hws_dp_bar = HWS_MAX_DP_BAR
                zone_reheat_valve = np.clip(
                    v_w_req / (KV_MAX_M3S_PER_SQRT_BAR * math.sqrt(HWS_MAX_DP_BAR)),
                    0.0,
                    1.0,
                )
            zone_reheat_valve[~heat_z] = 0.0
            hws_run = 1

            kv_sum = float(np.sum(zone_reheat_valve))
            if kv_sum > 1e-12:
                v_w_tot = kv_sum * KV_MAX_M3S_PER_SQRT_BAR * math.sqrt(hws_dp_bar)
                v_w_z = v_w_tot * (zone_reheat_valve / kv_sum)
                c_w_z = CAP_WATER * v_w_z
                eps_raw = np.minimum(1.0, c_w_z / np.maximum(zone_c_air, 1e-9))
                gap = dec.t_water_k - zone_t_sup
                headroom = np.maximum(0.0, VAV_MAX_DISCHARGE_K - zone_t_sup)
                eps = np.where(
                    gap > 0.0,
                    np.minimum(eps_raw, headroom / np.maximum(gap, 1e-9)),
                    eps_raw,
                )
                q_coil_actual = float(
                    np.sum(np.where(gap > 0.0, eps * zone_c_air * gap, 0.0))
                )
            else:
                hws_run = 0
                hws_dp_bar = 0.0
                next_hws_on = False

    if next_hws_on == hws_fsm.is_on:
        hws_fsm.steps_in_state += 1
    else:
        hws_fsm.is_on = next_hws_on
        hws_fsm.steps_in_state = 1

    hws_dp_bar = float(
        np.clip(hws_dp_bar, idx.hws_press_range.min_native, idx.hws_press_range.max_native)
    )

    # Phase 2: Boiler Gas Trap Guard over H_w = 36 steps (3 hours)
    h_w = min(int(cfg.hydronic_horizon_steps), int(mpc_plan.q_heat_fut_total_w.size))
    fut_hw_tot = mpc_plan.q_heat_fut_total_w[:h_w]
    max_fut_heat = float(np.max(fut_hw_tot)) if fut_hw_tot.size > 0 else 0.0
    if q_coil_actual <= 50.0 and max_fut_heat <= 500.0:
        return hws_run, hws_dp_bar, float(w_min), zone_reheat_valve

    # Build H_w = 36 step exogenous & coil demand sequences
    blk_w = np.asarray(cfg.hydronic_block_sizes, dtype=np.int32)
    b_w = int(blk_w.size)
    if int(np.sum(blk_w)) != h_w:
        # Adjust last block if horizon was shortened in a test config
        h_w = int(np.sum(blk_w))

    q_coil_seq = np.zeros(h_w, dtype=np.float64)
    q_coil_peak_seq = np.zeros(h_w, dtype=np.float64)
    n_avail = min(h_w, int(mpc_plan.q_heat_fut_total_w.size))
    q_coil_seq[:n_avail] = mpc_plan.q_heat_fut_total_w[:n_avail]
    q_coil_peak_seq[:n_avail] = mpc_plan.q_heat_fut_peak_w[:n_avail]
    q_coil_seq[0] = q_coil_actual

    t_out_q10_seq = np.full(h_w, float(dec.t_out_mean_k), dtype=np.float64)
    n_out = min(h_w, int(fc.t_out_q10.size))
    t_out_q10_seq[:n_out] = fc.t_out_q10[:n_out]

    t_ret_ref = float(np.clip(np.mean(t_air_hat), 289.0, 297.0))
    t_sup_ref = np.minimum(295.0, 0.70 * t_ret_ref + 0.30 * t_out_q10_seq)
    g_min_nom = CAP_AIR_HVAC * 0.2
    q_coil_peak_eff = q_coil_peak_seq + np.where(
        q_coil_peak_seq > 50.0,
        g_min_nom * np.maximum(0.0, t_ret_ref - t_sup_ref),
        0.0,
    )
    t_w_req_seq = np.clip(
        t_sup_ref + q_coil_peak_eff / (cfg.u_valve_target * CAP_WATER_VAV_MAX) + 1.5,
        w_min,
        w_max,
    )

    lam_gas_seq = np.full(h_w, float(lambda_gas_0), dtype=np.float64)
    if fc.c_heat_per_w.size >= n_avail and cfg.alpha_empc > 1e-6:
        lam_gas_seq[:n_avail] = np.maximum(fc.c_heat_per_w[:n_avail] / cfg.alpha_empc, 1e-12)

    active_ratio = float(
        np.clip(
            float(np.max(q_coil_seq)) / max(float(np.max(q_coil_peak_seq)), 500.0),
            1.0,
            float(max(v_zones, 1)),
        )
    )
    shortfall_weight = active_ratio * (0.6 / (5.0 * float(v_zones) * 1500.0)) + 2.0 * float(lambda_elec_0)

    # 25 strategic trajectories across B_w = 6 blocks (constant, early pre-charge, late ramp, peak-shave)
    cands = np.empty((25, b_w), dtype=np.float64)
    # 0..8: 9 constant setpoints spanning [w_min, w_max]
    const_vals = np.linspace(w_min, w_max, 9)
    cands[:9, :] = const_vals[:, None]
    # 9..16: 8 pre-charge ramps (rise early to target then hold or relax)
    t_ramp_vals = np.linspace(w_min + 5.0, w_max, 8)
    ramp_prof = np.linspace(0.4, 1.0, b_w)
    cands[9:17, :] = np.clip(w_min + (t_ramp_vals[:, None] - w_min) * ramp_prof[None, :], w_min, w_max)
    # 17..20: 4 aggressive immediate pre-charge then decay
    front_prof = np.array([1.0, 1.0, 0.9, 0.7, 0.4, 0.1], dtype=np.float64)[:b_w]
    if front_prof.size < b_w:
        front_prof = np.pad(front_prof, (0, b_w - front_prof.size), constant_values=0.1)
    for k_i, tgt in enumerate(np.linspace(w_min + 12.0, w_max, 4)):
        cands[17 + k_i, :] = np.clip(w_min + (tgt - w_min) * front_prof, w_min, w_max)
    # 21..24: 4 delayed ramps (stay low now, ramp in later blocks)
    delay_prof = np.array([0.0, 0.2, 0.5, 0.8, 1.0, 1.0], dtype=np.float64)[:b_w]
    if delay_prof.size < b_w:
        delay_prof = np.pad(delay_prof, (0, b_w - delay_prof.size), constant_values=1.0)
    for k_i, tgt in enumerate(np.linspace(w_min + 12.0, w_max, 4)):
        cands[21 + k_i, :] = np.clip(w_min + (tgt - w_min) * delay_prof, w_min, w_max)

    costs = _eval_boiler_ode_batch(
        tw_sp_blk_batch=cands,
        t_w0=float(dec.t_water_k),
        q_coil_seq=q_coil_seq,
        q_coil_peak_seq=q_coil_peak_seq,
        t_out_q10_seq=t_out_q10_seq,
        t_w_req_seq=t_w_req_seq,
        lam_gas_seq=lam_gas_seq,
        shortfall_weight=shortfall_weight,
        term_val=term_val,
        block_sizes=blk_w,
        w_min=w_min,
        w_max=w_max,
    )
    # Single vectorized refinement batch around best_blk (1 + 2*B_w perturbations + 1 combined step)
    best_idx0 = int(np.argmin(costs))
    best_blk = cands[best_idx0].copy()
    best_cost = float(costs[best_idx0])

    step_d = 1.5
    eye_bw = np.eye(b_w, dtype=np.float64) * step_d
    refine_batch = np.vstack(
        (
            np.clip(best_blk[None, :] + eye_bw, w_min, w_max),
            np.clip(best_blk[None, :] - eye_bw, w_min, w_max),
        )
    )
    r_costs = _eval_boiler_ode_batch(
        tw_sp_blk_batch=refine_batch,
        t_w0=float(dec.t_water_k),
        q_coil_seq=q_coil_seq,
        q_coil_peak_seq=q_coil_peak_seq,
        t_out_q10_seq=t_out_q10_seq,
        t_w_req_seq=t_w_req_seq,
        lam_gas_seq=lam_gas_seq,
        shortfall_weight=shortfall_weight,
        term_val=term_val,
        block_sizes=blk_w,
        w_min=w_min,
        w_max=w_max,
    )
    min_r_idx = int(np.argmin(r_costs))
    if float(r_costs[min_r_idx]) < best_cost:
        best_blk = refine_batch[min_r_idx]
        best_cost = float(r_costs[min_r_idx])

    # Check combined coordinate-descent step from the symmetric finite differences
    grad_est = (r_costs[:b_w] - r_costs[b_w:]) / (2.0 * step_d)
    g_norm = float(np.linalg.norm(grad_est))
    if g_norm > 1e-12:
        cand_comb = np.clip(best_blk - 2.0 * (grad_est / g_norm), w_min, w_max)
        c_comb = float(
            _eval_boiler_ode_batch(
                tw_sp_blk_batch=cand_comb[None, :],
                t_w0=float(dec.t_water_k),
                q_coil_seq=q_coil_seq,
                q_coil_peak_seq=q_coil_peak_seq,
                t_out_q10_seq=t_out_q10_seq,
                t_w_req_seq=t_w_req_seq,
                lam_gas_seq=lam_gas_seq,
                shortfall_weight=shortfall_weight,
                term_val=term_val,
                block_sizes=blk_w,
                w_min=w_min,
                w_max=w_max,
            )[0]
        )
        if c_comb < best_cost:
            best_blk = cand_comb

    best_tw_sp = float(np.clip(best_blk[0] + float(res_act.delta_t_hw_boost), w_min, w_max))
    return hws_run, hws_dp_bar, best_tw_sp, zone_reheat_valve


def invert_plant_and_diff_hydronic(
    dec: DecodedObs,
    wm_state: WorldModelStateBundle,
    rc: RCParams3Node,
    ops: LTIBlockOps,
    fc: ForecastBundle,
    mpc_plan: MPCPlan3Node,
    term_val: TerminalValueParams,
    res_act: ResidualActionBundle,
    r_heat_max: np.ndarray,
    r_cool_max: np.ndarray,
    l_reach: np.ndarray,
    u_reach: np.ndarray,
    ahu_fsm: AHUFSMState,
    hws_fsm: HWSFSMState,
    idx: IndexMaps,
    cfg: RLMPCConfig,
) -> PlantDecision:
    """Apply Shield 2 DCBF, invert 99+3 AHU-VAV grid with Night Cold-Air Lock, and solve Diff-Hydronic Hw=36."""
    del rc
    k_ahus = idx.K
    v_zones = idx.V
    t_air_hat = wm_state.t_air

    # Shield 2: Analytical 1-D Reachable DCBF projection on t_aim_nom
    t_aim_nom = mpc_plan.t_aim_next_k + res_act.delta_t_aim_res
    t_aim_safe_k = apply_reachable_dcbf(
        t_aim_nom=t_aim_nom,
        t_air_hat=t_air_hat,
        l_reach=l_reach,
        u_reach=u_reach,
        gamma_cbf=cfg.gamma_cbf,
    )

    is_tariff_wd = (dec.weekday < 5) and (not fc.occ_holiday_active)
    lambda_elec_0, lambda_gas_0, _, _ = compute_marginal_energy_weights(
        k_ahus, dec.hour, is_tariff_wd
    )

    ahu_run = np.zeros(k_ahus, dtype=np.int32)
    ahu_t_sp_k = np.full(k_ahus, SUPPLY_AIR_MAX_K, dtype=np.float64)
    ahu_p_st_pa = np.zeros(k_ahus, dtype=np.float64)
    ahu_recirc = np.ones(k_ahus, dtype=np.float64)

    zone_damper = np.zeros(v_zones, dtype=np.float64)
    zone_reheat_req_w = np.zeros(v_zones, dtype=np.float64)
    zone_t_sup_k = np.full(v_zones, dec.t_out_mean_k, dtype=np.float64)
    zone_c_air = np.full(v_zones, CAP_AIR_HVAC * VAV_MIN_FLOW_FLOOR_M3S, dtype=np.float64)

    block_sizes = np.asarray(cfg.block_sizes, dtype=np.float64)
    m_fut = block_sizes[1:]

    last_blk_len = int(cfg.block_sizes[-1]) if cfg.block_sizes else 24
    last_blk_comf = (
        bool(np.any(fc.comfort_active[-last_blk_len:]))
        if fc.comfort_active.size > 0
        else False
    )
    if fc.steps_to_next_comfort <= 108 and not last_blk_comf and v_zones > 0:
        ramp = max(0.0, 1.0 - max(0, fc.steps_to_next_comfort - 84) / 24.0)
        gamma_term = ramp * (0.6 / float(v_zones)) * 6.0
    else:
        gamma_term = 0.0

    is_night_unocc = (
        (not bool(fc.comfort_active[0]))
        and (float(fc.n_occ_tot_hat[0]) <= 0.0)
        and (dec.num_occupants <= 0.0)
    )

    for a_idx in range(k_ahus):
        z_slice = idx.ahu_zone_slices[a_idx]
        t_out_a = float(dec.ahu_oats_k[a_idx]) if a_idx < dec.ahu_oats_k.size else dec.t_out_mean_k
        t_sp_max_native = min(SUPPLY_AIR_MAX_K, idx.ahu_temp_ranges[a_idx].max_native)
        t_sp_min_native = max(SUPPLY_AIR_MIN_K, idx.ahu_temp_ranges[a_idx].min_native)

        if z_slice.size == 0:
            ahu_run[a_idx] = 0
            ahu_t_sp_k[a_idx] = t_sp_max_native
            ahu_p_st_pa[a_idx] = 0.0
            ahu_recirc[a_idx] = 1.0
            continue

        t_air_a = t_air_hat[z_slice]
        t_aim_a = t_aim_safe_k[z_slice]
        t_free_a = mpc_plan.t_free_next_k[z_slice]
        d_z0_a = mpc_plan.d_z0_stiffness[z_slice]
        v_max_a = dec.zone_max_flows[z_slice]
        q_hvac_a = mpc_plan.q_hvac_target_w[z_slice]
        m_prio_a = res_act.m_prio[z_slice]
        l_reach_a = l_reach[z_slice]
        u_reach_a = u_reach[z_slice]

        w_risk_a = mpc_plan.w_risk_blocks[z_slice]
        l_blk_a = mpc_plan.l_blocks[z_slice]
        u_blk_a = mpc_plan.u_lim_blocks[z_slice]
        z_blk_fut_a = mpc_plan.z_blocks_k[z_slice, 1:]
        r_shift_a = ops.r_shift[z_slice]

        w0_a = w_risk_a[:, 0]
        l0_a = l_blk_a[:, 0]
        u0_a = u_blk_a[:, 0]

        # 1. Build 99 base (T_sp, P_st) candidates + 3 analytical P_st^worst zone-rescue candidates
        p_min_native = max(AHU_MIN_SP_PA, idx.ahu_press_ranges[a_idx].min_native)
        p_max_native = min(AHU_MAX_SP_PA, idx.ahu_press_ranges[a_idx].max_native)
        p_min_eff = min(max(p_min_native + float(res_act.delta_p_floor_ahu[a_idx]), p_min_native), p_max_native)
        t_sp_cand = np.empty(102, dtype=np.float64)
        p_st_cand = np.empty(102, dtype=np.float64)
        t_sp_cand[:99] = t_sp_min_native + _MESH_T_UNIT * (t_sp_max_native - t_sp_min_native)
        p_st_cand[:99] = p_min_eff + _MESH_P_UNIT * (p_max_native - p_min_eff)

        # 3 analytical P_st^worst candidates targeting top-3 highest-need zones under this AHU
        need_score = np.maximum(
            np.maximum(l0_a - t_free_a, t_free_a - u0_a),
            np.abs(t_aim_a - t_free_a),
        ) * (1.0 + m_prio_a)
        top_k = min(3, z_slice.size)
        top_local = np.argsort(-need_score, kind="mergesort")[:top_k]
        t_dis_lim_a = min(max(float(dec.t_water_k), t_sp_min_native), VAV_MAX_DISCHARGE_K)
        t_bias_a = float(res_act.delta_t_sp_bias_ahu[a_idx])

        for e_i in range(3):
            zl = int(top_local[min(e_i, top_k - 1)])
            if t_aim_a[zl] >= t_free_a[zl]:
                g_req = d_z0_a[zl] * max(0.0, t_aim_a[zl] - t_free_a[zl]) / max(
                    t_dis_lim_a - t_aim_a[zl], 2.0
                )
                t_sp_e = min(max(t_sp_max_native + t_bias_a, t_sp_min_native), t_sp_max_native)
            else:
                g_req = d_z0_a[zl] * max(0.0, t_free_a[zl] - t_aim_a[zl]) / max(
                    t_aim_a[zl] - t_sp_min_native, 2.0
                )
                t_sp_e = min(max(t_sp_min_native + t_bias_a, t_sp_min_native), t_sp_max_native)
            v_req = g_req / CAP_AIR_HVAC
            p_worst = VAV_DESIGN_SP_PA * ((v_req / max(float(v_max_a[zl]), 0.05)) ** 2)
            t_sp_cand[99 + e_i] = t_sp_e
            p_st_cand[99 + e_i] = min(max(p_worst, p_min_eff), p_max_native)

        # Pass 1 Economizer & Dual-Max zone inversion using uniform T_ret
        t_ret_init = float(np.mean(t_air_a))
        r_1, t_mix_1, t_sup_1, _ = solve_economizer(t_sp_cand, p_st_cand, t_ret_init, t_out_a)
        d_1, v_unres_1, v_min_1, v_max_1, _, q_rh_1 = _invert_zones_dual_max(
            t_sup_1,
            p_st_cand,
            t_air_a,
            t_aim_a,
            t_free_a,
            d_z0_a,
            v_max_a,
            dec.t_water_k,
        )

        # Pass 2 flow-weighted T_ret refinement (skip when zone temps are uniform or t_sup unchanged)
        if float(t_air_a.max() - t_air_a.min()) > 0.25:
            v_sum_1 = np.maximum(np.sum(v_unres_1, axis=1), 1e-9)
            t_ret_2 = (v_unres_1 @ t_air_a) / v_sum_1
            r_2, t_mix_2, t_sup_2, _ = solve_economizer(t_sp_cand, p_st_cand, t_ret_2, t_out_a)
            if float(np.max(np.abs(t_sup_2 - t_sup_1))) > 1e-6:
                d_2, v_unres_2, v_min_2, v_max_2, _, q_rh_2 = _invert_zones_dual_max(
                    t_sup_2,
                    p_st_cand,
                    t_air_a,
                    t_aim_a,
                    t_free_a,
                    d_z0_a,
                    v_max_a,
                    dec.t_water_k,
                    precomp_flow=(v_min_1, v_max_1, CAP_AIR_HVAC * v_min_1, CAP_AIR_HVAC * v_max_1),
                )
            else:
                d_2, v_unres_2, v_min_2, v_max_2, q_rh_2 = d_1, v_unres_1, v_min_1, v_max_1, q_rh_1
        else:
            r_2, t_mix_2, t_sup_2 = r_1, t_mix_1, t_sup_1
            d_2, v_unres_2, v_min_2, v_max_2, q_rh_2 = d_1, v_unres_1, v_min_1, v_max_1, q_rh_1

        # Zone prioritization (with RL m_prio) & AHU volumetric flow cap water-filling
        dev_air = np.maximum(0.0, np.maximum(l0_a - t_air_a, t_air_a - u0_a))
        dev_free = np.maximum(0.0, np.maximum(l0_a - t_free_a, t_free_a - u0_a))
        grad_dev = _huber_hinge_deriv(np.maximum(dev_air, dev_free), cfg.huber_delta_k, 5.0)
        prio_a = (w0_a * grad_dev + 1e-4 * np.abs(q_hvac_a) / 1000.0) * m_prio_a
        ahu_cap = max(float(wm_state.ahu_max_flows[a_idx]), 0.1)

        d_on, g_air_on, q_rh_on = _apply_flow_cap_water_filling(
            d_2,
            v_unres_2,
            v_min_2,
            v_max_2,
            q_rh_2,
            t_sup_2,
            dec.t_water_k,
            ahu_cap,
            prio_a,
        )

        # Evaluate total Bellman + Energy reward loss for 102 ON candidates
        denom_on = np.maximum(d_z0_a[None, :] + g_air_on, 1e-6)
        t_pred_on = (
            d_z0_a[None, :] * t_free_a[None, :]
            + g_air_on * t_sup_2[:, None]
            + q_rh_on
        ) / denom_on

        comf_0_on = np.sum(
            w0_a[None, :] * _huber_hinge_loss(t_pred_on, l0_a[None, :], u0_a[None, :], cfg.huber_delta_k, 5.0),
            axis=1,
        )
        delta_pred_on = (t_pred_on - t_aim_a[None, :])[:, :, None]
        w_fut_a = m_fut[None, :] * w_risk_a[:, 1:]
        act_fut_cols = np.flatnonzero(np.any(w_fut_a > 0.0, axis=0))
        if act_fut_cols.size > 0:
            z_shift_act = z_blk_fut_a[None, :, act_fut_cols] + r_shift_a[None, :, act_fut_cols] * delta_pred_on
            bellman_on = np.sum(
                w_fut_a[None, :, act_fut_cols]
                * _huber_hinge_loss(
                    z_shift_act,
                    l_blk_a[None, :, 1 + act_fut_cols],
                    u_blk_a[None, :, 1 + act_fut_cols],
                    cfg.huber_delta_k,
                    5.0,
                ),
                axis=(1, 2),
            )
        else:
            bellman_on = np.zeros(t_pred_on.shape[0], dtype=np.float64)
        if gamma_term > 0.0 and z_blk_fut_a.shape[1] > 0:
            z_last_on = z_blk_fut_a[None, :, -1] + r_shift_a[None, :, -1] * (t_pred_on - t_aim_a[None, :])
            term_dev_on = np.maximum(
                0.0,
                np.maximum(fc.next_comfort_low - z_last_on, z_last_on - fc.next_comfort_high),
            )
            bellman_on += 0.5 * gamma_term * np.sum(term_dev_on * term_dev_on, axis=1)

        v_ahu_on = np.sum(g_air_on, axis=1) / CAP_AIR_HVAC
        p_chill_on = (
            CAP_AIR_HVAC * v_ahu_on * np.maximum(0.0, t_mix_2 - t_sup_2)
        ) / AHU_COOLING_COP
        p_fan_on = (2.0 - r_2) * v_ahu_on * p_st_cand / AHU_FAN_EFF
        e_elec_on = lambda_elec_0 * (p_chill_on + p_fan_on)
        e_gas_on = lambda_gas_0 * np.sum(q_rh_on, axis=1)
        loss_on = comf_0_on + bellman_on + e_elec_on + e_gas_on

        # Evaluate OFF candidate
        g_off = np.full(z_slice.size, CAP_AIR_HVAC * VAV_MIN_FLOW_FLOOR_M3S, dtype=np.float64)
        t_mix_off = AHU_MAX_RECIRC * t_ret_init + (1.0 - AHU_MAX_RECIRC) * t_out_a
        t_pred_off = (d_z0_a * t_free_a + g_off * t_mix_off) / np.maximum(d_z0_a + g_off, 1e-6)
        comf_0_off = float(
            np.sum(w0_a * _huber_hinge_loss(t_pred_off, l0_a, u0_a, cfg.huber_delta_k, 5.0))
        )
        z_shift_off = z_blk_fut_a + r_shift_a * (t_pred_off - t_aim_a)[:, None]
        bellman_off = float(
            np.sum(
                m_fut[None, :]
                * w_risk_a[:, 1:]
                * _huber_hinge_loss(
                    z_shift_off,
                    l_blk_a[:, 1:],
                    u_blk_a[:, 1:],
                    cfg.huber_delta_k,
                    5.0,
                )
            )
        )
        if gamma_term > 0.0 and z_shift_off.shape[1] > 0:
            term_dev_off = np.maximum(
                0.0,
                np.maximum(
                    fc.next_comfort_low - z_shift_off[:, -1],
                    z_shift_off[:, -1] - fc.next_comfort_high,
                ),
            )
            bellman_off += 0.5 * gamma_term * float(np.sum(term_dev_off * term_dev_off))
        loss_off = comf_0_off + bellman_off

        best_idx = int(np.argmin(loss_on))
        loss_best_on = float(loss_on[best_idx])

        margin_on = max(0.0, float(cfg.delta_on_margin) + float(res_act.delta_on_ahu[a_idx]))
        curr_on = bool(ahu_fsm.is_on[a_idx])
        want_on = curr_on
        if curr_on:
            if loss_off < loss_best_on - margin_on:
                want_on = False
        else:
            if loss_best_on < loss_off - margin_on:
                want_on = True

        # Night Cold-Air Lock (prevents midnight AHU cold-air flushing at -38 C while safe in reachable tube)
        cold_outdoor = t_out_a < (t_ret_init - 5.0)
        if is_night_unocc and cold_outdoor:
            dev_reach_off = np.maximum(0.0, np.maximum(l_reach_a - t_pred_off, t_pred_off - u_reach_a))
            emerg_on = bool(np.any(dev_reach_off > 0.15)) and (float(comf_0_on[best_idx]) + 1e-6 < comf_0_off)
            if not emerg_on and bool(np.all(dev_reach_off <= 0.15)):
                want_on = False
            emerg_off = not emerg_on
        else:
            dev_off = np.maximum(0.0, np.maximum(l0_a - t_pred_off, t_pred_off - u0_a))
            emerg_on_cond = bool(np.any((w0_a > 0.0) & (dev_off > 0.35)))
            best_improves_comf = (float(comf_0_on[best_idx]) + 1e-12 < comf_0_off) or (
                loss_best_on < loss_off
            )
            emerg_on = emerg_on_cond and best_improves_comf

            margin_in_off = np.minimum(t_pred_off - l0_a, u0_a - t_pred_off)
            emerg_off = bool(
                (not emerg_on)
                and (dec.num_occupants <= 0.0)
                and np.all(margin_in_off > 0.30)
                and np.all(np.abs(q_hvac_a) < 50.0)
            )

        if emerg_on:
            next_on = True
        elif emerg_off:
            next_on = False
        elif int(ahu_fsm.steps_in_state[a_idx]) < cfg.ahu_min_dwell:
            next_on = curr_on
        else:
            next_on = want_on

        if next_on == curr_on:
            ahu_fsm.steps_in_state[a_idx] += 1
        else:
            ahu_fsm.is_on[a_idx] = next_on
            ahu_fsm.steps_in_state[a_idx] = 1

        if next_on:
            ahu_run[a_idx] = 1
            ahu_t_sp_k[a_idx] = float(
                np.clip(
                    t_sp_cand[best_idx],
                    idx.ahu_temp_ranges[a_idx].min_native,
                    idx.ahu_temp_ranges[a_idx].max_native,
                )
            )
            ahu_p_st_pa[a_idx] = float(
                np.clip(
                    p_st_cand[best_idx],
                    idx.ahu_press_ranges[a_idx].min_native,
                    idx.ahu_press_ranges[a_idx].max_native,
                )
            )
            ahu_recirc[a_idx] = float(
                np.clip(
                    r_2[best_idx],
                    idx.ahu_recirc_ranges[a_idx].min_native,
                    idx.ahu_recirc_ranges[a_idx].max_native,
                )
            )
            zone_damper[z_slice] = d_on[best_idx]
            zone_reheat_req_w[z_slice] = q_rh_on[best_idx]
            zone_t_sup_k[z_slice] = float(t_sup_2[best_idx])
            zone_c_air[z_slice] = g_air_on[best_idx]
        else:
            ahu_run[a_idx] = 0
            ahu_t_sp_k[a_idx] = t_sp_max_native
            ahu_p_st_pa[a_idx] = float(max(0.0, idx.ahu_press_ranges[a_idx].min_native))
            ahu_recirc[a_idx] = float(min(1.0, idx.ahu_recirc_ranges[a_idx].max_native))
            zone_damper[z_slice] = float(max(0.0, idx.zone_damper_range.min_native))
            zone_reheat_req_w[z_slice] = 0.0
            zone_t_sup_k[z_slice] = t_mix_off
            zone_c_air[z_slice] = g_off

    hws_run, hws_dp_bar, hws_water_sp_k, zone_reheat_valve = solve_diff_hydronic(
        ahu_run=ahu_run,
        zone_t_sup=zone_t_sup_k,
        zone_c_air=zone_c_air,
        zone_reheat_req_w=zone_reheat_req_w,
        dec=dec,
        fc=fc,
        mpc_plan=mpc_plan,
        term_val=term_val,
        res_act=res_act,
        hws_fsm=hws_fsm,
        idx=idx,
        cfg=cfg,
        t_air_hat=t_air_hat,
        lambda_elec_0=lambda_elec_0,
        lambda_gas_0=lambda_gas_0,
    )

    return PlantDecision(
        ahu_run=ahu_run,
        ahu_t_sp_k=ahu_t_sp_k,
        ahu_p_st_pa=ahu_p_st_pa,
        ahu_recirc=ahu_recirc,
        zone_damper=zone_damper,
        zone_reheat_req_w=zone_reheat_req_w,
        zone_t_sup_k=zone_t_sup_k,
        zone_c_air=zone_c_air,
        hws_run=hws_run,
        hws_dp_bar=hws_dp_bar,
        hws_water_sp_k=hws_water_sp_k,
        zone_reheat_valve=zone_reheat_valve,
        t_aim_safe_k=t_aim_safe_k,
        r_heat_max_k=r_heat_max,
        r_cool_max_k=r_cool_max,
        l_reach_k=l_reach,
        u_reach_k=u_reach,
    )
