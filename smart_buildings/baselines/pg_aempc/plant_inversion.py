"""Vectorized nonlinear AHU-VAV plant inversion, closed-form economizer, water-filling, and 2-phase hydronic optimization."""

from __future__ import annotations

import math

import numpy as np

from smart_buildings.baselines.pg_aempc.mapping import compute_marginal_energy_weights
from smart_buildings.baselines.pg_aempc.mpc import huber_hinge_deriv, huber_hinge_loss
from smart_buildings.baselines.pg_aempc.types import (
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
    VAV_MIN_DAMPER,
    VAV_MIN_FLOW_FLOOR_M3S,
    WATER_TEMP_MAX_K,
    WATER_TEMP_MIN_K,
    AHUFSMState,
    DecodedObs,
    ExogenousHorizon,
    HWSFSMState,
    IndexMaps,
    MPCPlan,
    PlantDecision,
    PolicyConfig,
)


def solve_economizer(
    t_sp: np.ndarray,
    p_st: np.ndarray,
    t_ret: float | np.ndarray,
    t_out: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form proportional economizer matching air_handler fan vs cooling power.

    Returns ``(r_star, t_mix, t_sup, f_star)`` where ``r_star = 1 - f_star``.
    """
    f_min = 1.0 - AHU_MAX_RECIRC  # 0.30
    dt_be_cool = ECON_COOL_K_PER_PA * p_st
    dt_be_heat = ECON_HEAT_K_PER_PA * p_st

    cool_mode = t_sp < t_ret
    cool_beneficial = cool_mode & (t_out < t_ret - dt_be_cool)
    heat_beneficial = (~cool_mode) & (t_out > t_ret + dt_be_heat)

    f_cool = np.clip((t_ret - t_sp) / np.maximum(t_ret - t_out, 1e-9), f_min, 1.0)
    f_heat = np.clip((t_sp - t_ret) / np.maximum(t_out - t_ret, 1e-9), f_min, 1.0)

    f_star = np.where(
        cool_beneficial,
        f_cool,
        np.where(heat_beneficial, f_heat, f_min),
    )
    r_star = np.clip(1.0 - f_star, 0.0, AHU_MAX_RECIRC)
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve vectorized Backward-Euler zone cooling & Dual-Maximum reheat on (M, Va)."""
    flow_scale = np.sqrt(np.maximum(p_st, AHU_MIN_SP_PA) / VAV_DESIGN_SP_PA)[:, None]
    v_max_cand = v_max_z[None, :] * flow_scale
    v_min_cand = VAV_MIN_DAMPER * v_max_cand
    g_max = CAP_AIR_HVAC * v_max_cand
    g_min = CAP_AIR_HVAC * v_min_cand

    t_sup_2d = t_sup[:, None]
    t_dis_lim = np.minimum(np.maximum(float(t_water_k), t_sup_2d), VAV_MAX_DISCHARGE_K)

    t_aim_2d = t_aim[None, :]
    t_free_2d = t_free[None, :]
    t_air_2d = t_air[None, :]
    d_z0_2d = d_z0[None, :]

    # Cooling branch (t_aim < t_free)
    cool_mask = t_aim_2d < t_free_2d
    g_cool_exact = np.clip(
        d_z0_2d * (t_free_2d - t_aim_2d) / np.maximum(t_aim_2d - t_sup_2d, 1e-6),
        g_min,
        g_max,
    )
    g_cool = np.where(
        t_sup_2d < t_aim_2d - 1e-3,
        g_cool_exact,
        np.where(t_sup_2d < t_free_2d, g_max, g_min),
    )

    # Dual-Maximum heating branch (t_aim >= t_free)
    q_rh_1 = d_z0_2d * (t_aim_2d - t_free_2d) + g_min * (t_aim_2d - t_sup_2d)
    headroom_dis = np.maximum(0.0, t_dis_lim - t_sup_2d)
    q_cap_1 = g_min * headroom_dis
    stage1_ok = q_rh_1 <= q_cap_1

    g_2a = np.clip(
        d_z0_2d * (t_aim_2d - t_free_2d) / np.maximum(t_dis_lim - t_aim_2d, 1e-6),
        g_min,
        g_max,
    )
    g_stage2 = np.where(
        t_dis_lim > t_aim_2d + 0.1,
        g_2a,
        np.where(t_dis_lim > t_air_2d + 0.1, g_max, g_min),
    )

    g_heat = np.where(stage1_ok, g_min, g_stage2)
    q_heat = np.where(stage1_ok, np.maximum(0.0, q_rh_1), g_stage2 * headroom_dis)

    g_air = np.where(cool_mask, g_cool, g_heat)
    q_rh_req = np.where(cool_mask, 0.0, q_heat)

    d_cand = np.clip(g_air / np.maximum(g_max, 1e-9), VAV_MIN_DAMPER, 1.0)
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
    """Enforce AHU volumetric flow ceiling via lowest-priority-first curtailment."""
    n_cand, _ = v_unres.shape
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


def solve_hydronic(
    ahu_run: np.ndarray,
    zone_t_sup: np.ndarray,
    zone_c_air: np.ndarray,
    zone_reheat_req_w: np.ndarray,
    dec: DecodedObs,
    exo: ExogenousHorizon,
    mpc_plan: MPCPlan,
    hws_fsm: HWSFSMState,
    idx: IndexMaps,
    cfg: PolicyConfig,
    t_air_hat: np.ndarray,
    lambda_elec_0: float,
    lambda_gas_0: float,
) -> tuple[int, float, float, np.ndarray]:
    """Causal 2-phase hydronic valve/pressure allocation and boiler setpoint optimization."""
    v_zones = idx.V
    if v_zones == 0:
        return 0, 0.0, WATER_TEMP_MIN_K, np.empty(0, dtype=np.float64)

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

    # Respect metadata action bounds for boiler setpoint & DP
    w_min = max(WATER_TEMP_MIN_K, idx.hws_temp_range.min_native)
    w_max = min(WATER_TEMP_MAX_K, idx.hws_temp_range.max_native)
    hws_dp_bar = float(
        np.clip(hws_dp_bar, idx.hws_press_range.min_native, idx.hws_press_range.max_native)
    )

    # Phase 2: Boiler Gas Trap Guard & 12-step ramp adequacy optimization
    fut_12_tot = mpc_plan.q_heat_fut_total_w[:12]
    max_fut_heat = float(np.max(fut_12_tot)) if fut_12_tot.size > 0 else 0.0
    if q_coil_actual <= 50.0 and max_fut_heat <= 500.0:
        return hws_run, hws_dp_bar, float(w_min), zone_reheat_valve

    t_w = float(dec.t_water_k)
    t_out = float(dec.t_out_mean_k)
    q_loss = BOILER_UA_LOSS_WK * max(0.0, t_w - t_out)

    # Compute future peak water requirement over j = 1..12 (next 60 minutes)
    n_fut = min(12, int(mpc_plan.q_heat_fut_peak_w.size) - 1)
    if n_fut > 0:
        t_ret_ref = float(np.clip(np.mean(t_air_hat), 289.0, 297.0))
        q_peak_slice = mpc_plan.q_heat_fut_peak_w[1 : 1 + n_fut]
        t_out_slice = exo.t_out_hat[1 : 1 + n_fut]
        t_sup_ref = np.minimum(295.0, 0.70 * t_ret_ref + 0.30 * t_out_slice)
        # Account for min-damper outdoor air heat deficit only when future heating is active
        g_min_nom = CAP_AIR_HVAC * 0.2
        q_coil_peak = q_peak_slice + np.where(
            q_peak_slice > 50.0,
            g_min_nom * np.maximum(0.0, t_ret_ref - t_sup_ref),
            0.0,
        )
        t_w_req = np.clip(
            t_sup_ref
            + q_coil_peak / (cfg.u_valve_target * CAP_WATER_VAV_MAX)
            + 1.5,
            w_min,
            w_max,
        )
    else:
        t_w_req = np.empty(0, dtype=np.float64)

    tw_sp_grid = np.linspace(w_min, w_max, 9)
    shortfall_weight = 0.6 / (5.0 * float(v_zones) * 1500.0) + 1.5 * lambda_elec_0
    best_cost = math.inf
    best_tw_sp = float(w_min)
    j_offsets = np.arange(n_fut, dtype=np.float64)

    for tw_sp in tw_sp_grid:
        q_need = BOILER_C_TANK_JK * (float(tw_sp) - t_w) / DT_SEC + q_coil_actual + q_loss
        q_burn_0 = min(
            max(q_need, 0.0),
            max(q_coil_actual, 0.0) + q_loss + BOILER_MAX_BURN_EXCESS_W,
        )
        t_w1 = t_w + ((q_burn_0 - q_coil_actual - q_loss) * DT_SEC) / BOILER_C_TANK_JK
        if n_fut > 0:
            t_w_reach = np.minimum(w_max, t_w1 + 2.5 * j_offsets)
            dq_short = CAP_WATER_VAV_MAX * np.maximum(0.0, t_w_req - t_w_reach)
            shortfall_cost = float(np.sum(dq_short)) * shortfall_weight
        else:
            shortfall_cost = 0.0

        burn_cost = lambda_gas_0 * q_burn_0
        stand_loss_cost = (
            lambda_gas_0 * BOILER_UA_LOSS_WK * max(0.0, t_w1 - t_out) * 6.0
        )
        tot_cost = shortfall_cost + burn_cost + stand_loss_cost
        if tot_cost < best_cost - 1e-12:
            best_cost = tot_cost
            best_tw_sp = float(tw_sp)

    return hws_run, hws_dp_bar, best_tw_sp, zone_reheat_valve


def invert_plant(
    dec: DecodedObs,
    t_air_hat: np.ndarray,
    exo: ExogenousHorizon,
    mpc_plan: MPCPlan,
    admm_r_shift: np.ndarray,
    ahu_max_flows: np.ndarray,
    ahu_fsm: AHUFSMState,
    hws_fsm: HWSFSMState,
    idx: IndexMaps,
    cfg: PolicyConfig,
    occ_holiday_active: bool = False,
) -> PlantDecision:
    """Invert MPC heat fluxes into AHU, VAV, pump, and boiler setpoints across K AHUs."""
    k_ahus = idx.K
    v_zones = idx.V

    is_tariff_wd = (dec.weekday < 5) and (not occ_holiday_active)
    lambda_elec_0, lambda_gas_0 = compute_marginal_energy_weights(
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
        bool(np.any(exo.comfort_active[-last_blk_len:]))
        if exo.comfort_active.size > 0
        else False
    )
    if exo.steps_to_next_comfort <= 108 and not last_blk_comf and v_zones > 0:
        ramp = max(0.0, 1.0 - max(0, exo.steps_to_next_comfort - 84) / 24.0)
        gamma_term = ramp * (0.6 / float(v_zones)) * 6.0
    else:
        gamma_term = 0.0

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
        t_aim_a = mpc_plan.t_aim_next_k[z_slice]
        t_free_a = mpc_plan.t_free_next_k[z_slice]
        d_z0_a = mpc_plan.d_z0_stiffness[z_slice]
        v_max_a = dec.zone_max_flows[z_slice]
        q_hvac_a = mpc_plan.q_hvac_target_w[z_slice]

        w_risk_a = mpc_plan.w_risk_blocks[z_slice]
        l_blk_a = mpc_plan.l_blocks[z_slice]
        u_blk_a = mpc_plan.u_lim_blocks[z_slice]
        z_blk_fut_a = mpc_plan.z_blocks_k[z_slice, 1:]
        r_shift_a = admm_r_shift[z_slice]

        w0_a = w_risk_a[:, 0]
        l0_a = l_blk_a[:, 0]
        u0_a = u_blk_a[:, 0]

        # 1. Build (M=99,) candidate grid of (T_sp, P_st)
        p_min_native = max(AHU_MIN_SP_PA, idx.ahu_press_ranges[a_idx].min_native)
        p_max_native = min(AHU_MAX_SP_PA, idx.ahu_press_ranges[a_idx].max_native)
        t_grid = np.linspace(t_sp_min_native, t_sp_max_native, 11)
        p_grid = np.linspace(p_min_native, p_max_native, 9)
        t_mesh, p_mesh = np.meshgrid(t_grid, p_grid, indexing="ij")
        t_sp_cand = t_mesh.ravel()
        p_st_cand = p_mesh.ravel()

        # Pass 1 Economizer & Dual-Max zone inversion using uniform T_ret
        t_ret_init = float(np.mean(t_air_a))
        r_1, _, t_sup_1, _ = solve_economizer(t_sp_cand, p_st_cand, t_ret_init, t_out_a)
        _, v_unres_1, _, _, _, _ = _invert_zones_dual_max(
            t_sup_1,
            p_st_cand,
            t_air_a,
            t_aim_a,
            t_free_a,
            d_z0_a,
            v_max_a,
            dec.t_water_k,
        )

        # Pass 2 flow-weighted T_ret Economizer refinement & re-inversion
        v_sum_1 = np.maximum(np.sum(v_unres_1, axis=1), 1e-9)
        t_ret_2 = (v_unres_1 @ t_air_a) / v_sum_1
        r_2, t_mix_2, t_sup_2, _ = solve_economizer(t_sp_cand, p_st_cand, t_ret_2, t_out_a)
        d_2, v_unres_2, v_min_2, v_max_2, _, q_rh_2 = _invert_zones_dual_max(
            t_sup_2,
            p_st_cand,
            t_air_a,
            t_aim_a,
            t_free_a,
            d_z0_a,
            v_max_a,
            dec.t_water_k,
        )

        # Zone prioritization & AHU volumetric flow cap water-filling
        dev_air = np.maximum(0.0, np.maximum(l0_a - t_air_a, t_air_a - u0_a))
        dev_free = np.maximum(0.0, np.maximum(l0_a - t_free_a, t_free_a - u0_a))
        grad_dev = huber_hinge_deriv(
            np.maximum(dev_air, dev_free), cfg.huber_delta_k, 5.0
        )
        prio_a = w0_a * grad_dev + 1e-4 * np.abs(q_hvac_a) / 1000.0
        ahu_cap = max(float(ahu_max_flows[a_idx]), 0.1)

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

        # Evaluate total Bellman + Energy reward loss for 99 ON candidates
        denom_on = np.maximum(d_z0_a[None, :] + g_air_on, 1e-6)
        t_pred_on = (
            d_z0_a[None, :] * t_free_a[None, :]
            + g_air_on * t_sup_2[:, None]
            + q_rh_on
        ) / denom_on

        comf_0_on = np.sum(
            w0_a[None, :] * huber_hinge_loss(t_pred_on, l0_a[None, :], u0_a[None, :], cfg.huber_delta_k, 5.0),
            axis=1,
        )
        delta_pred_on = (t_pred_on - t_aim_a[None, :])[:, :, None]
        z_shift_on = z_blk_fut_a[None, :, :] + r_shift_a[None, :, :] * delta_pred_on
        bellman_on = np.sum(
            m_fut[None, None, :]
            * w_risk_a[None, :, 1:]
            * huber_hinge_loss(
                z_shift_on,
                l_blk_a[None, :, 1:],
                u_blk_a[None, :, 1:],
                cfg.huber_delta_k,
                5.0,
            ),
            axis=(1, 2),
        )
        if gamma_term > 0.0 and z_shift_on.shape[2] > 0:
            term_dev_on = np.maximum(
                0.0,
                np.maximum(
                    exo.next_comfort_low - z_shift_on[:, :, -1],
                    z_shift_on[:, :, -1] - exo.next_comfort_high,
                ),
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
            np.sum(w0_a * huber_hinge_loss(t_pred_off, l0_a, u0_a, cfg.huber_delta_k, 5.0))
        )
        z_shift_off = z_blk_fut_a + r_shift_a * (t_pred_off - t_aim_a)[:, None]
        bellman_off = float(
            np.sum(
                m_fut[None, :]
                * w_risk_a[:, 1:]
                * huber_hinge_loss(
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
                    exo.next_comfort_low - z_shift_off[:, -1],
                    z_shift_off[:, -1] - exo.next_comfort_high,
                ),
            )
            bellman_off += 0.5 * gamma_term * float(np.sum(term_dev_off * term_dev_off))
        loss_off = comf_0_off + bellman_off

        best_idx = int(np.argmin(loss_on))
        loss_best_on = float(loss_on[best_idx])

        curr_on = bool(ahu_fsm.is_on[a_idx])
        want_on = curr_on
        if curr_on:
            if loss_off < loss_best_on - cfg.delta_on_margin:
                want_on = False
        else:
            if loss_best_on < loss_off - cfg.delta_on_margin:
                want_on = True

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

    hws_run, hws_dp_bar, hws_water_sp_k, zone_reheat_valve = solve_hydronic(
        ahu_run=ahu_run,
        zone_t_sup=zone_t_sup_k,
        zone_c_air=zone_c_air,
        zone_reheat_req_w=zone_reheat_req_w,
        dec=dec,
        exo=exo,
        mpc_plan=mpc_plan,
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
    )
