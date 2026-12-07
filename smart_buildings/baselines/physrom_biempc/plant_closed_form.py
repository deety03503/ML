"""Exact closed-form Sherman-Morrison AHU-VAV plant optimizer and 3-hour boiler ODE.

Replaces iterative Micro-DE / damper-grid / dp-Brent search with exact analytical
inversions matching the simulator's implicit rank-1 air-side coupling, dual-fan
economizer break-even, Dual-Maximum VAV reheat with coil saturation & anti-fighting
reheat guard, priority flow-cap water-filling, exact hydronic valve/DP equalization,
and a vectorized 36-step (3-hour) energy-balanced boiler tank ODE.
"""

from __future__ import annotations

import math

import numpy as np

from .estimator_id import _air_temperature
from .types import (
    AHU_COOLING_COP,
    AHU_FAN_EFF,
    AHU_MAX_FLOW_M3S,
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
    HWS_MAX_DP_BAR,
    HWS_MIN_DP_BAR,
    KV_MAX_M3S_PER_SQRT_BAR,
    OCC_SENSIBLE_HEAT_W,
    PUMP_EFF,
    Q_INT_COMFORT_WM2,
    Q_INT_ECO_WM2,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
    VAV_DESIGN_SP_PA,
    VAV_MAX_DISCHARGE_K,
    VAV_MAX_FLOW_M3S,
    VAV_MIN_DAMPER,
    VAV_MIN_FLOW_FLOOR_M3S,
    WATER_TEMP_MAX_K,
    WATER_TEMP_MIN_K,
    CostateBundle,
    DecodedObs,
    EstimatorState5Node,
    Forecast24hBundle,
    IndexMaps,
    PhysROMConfig,
    PlantDecision,
    PlantFSMState,
    PROMGeometry5State,
    ZoneLTI5StateParams,
)

# Pre-computed unit meshes: power-warped pressure concentrates points in the
# low-pressure cubic-fan-law optimum (200-800 Pa) while spanning full 2000 Pa.
_LIN_7 = np.linspace(0.0, 1.0, 7, dtype=np.float64)
_POW_7 = np.linspace(0.0, 1.0, 7, dtype=np.float64) ** 1.4
_MESH_T_UNIT, _MESH_P_UNIT = np.meshgrid(_LIN_7, _POW_7, indexing="ij")
_MESH_T_UNIT = np.ascontiguousarray(_MESH_T_UNIT.ravel())
_MESH_P_UNIT = np.ascontiguousarray(_MESH_P_UNIT.ravel())
_COLD_P_UNIT = np.ascontiguousarray(np.linspace(0.0, 1.0, 11, dtype=np.float64) ** 1.4)

_INV_FAN_AIR = 1.0 / (AHU_FAN_EFF * CAP_AIR_HVAC)
_PUMP_PA_OVER_EFF = 1.0e5 / PUMP_EFF


def _s_exact_vec(temp: np.ndarray, lower: np.ndarray | float, upper: np.ndarray | float) -> np.ndarray:
    """Exact two-piece linear-quadratic productivity shortfall s(T; L, U)."""
    dev = np.maximum(0.0, np.maximum(lower - temp, temp - upper))
    if dev.size == 0 or float(np.max(dev)) == 0.0:
        return dev
    out = dev * 0.2
    if float(np.max(dev)) > 5.0:
        ex = np.maximum(dev - 5.0, 0.0) * 0.2
        out = np.where(dev <= 5.0, out, 1.0 + ex * ex)
    return out


def _zone_sherman_morrison_operators(
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached (d_z0, inv_a2_h) for exact rank-1 implicit air-side coupling."""
    if params.d_z0 is not None and params.inv_a2_h is not None:
        return params.d_z0, params.inv_a2_h
    a2 = params.a2_base
    det = np.maximum(a2[:, 0, 0] * a2[:, 1, 1] - a2[:, 0, 1] * a2[:, 0, 1], 1.0e-12)
    inv_a2_h = np.empty((a2.shape[0], 2), dtype=np.float64)
    inv_a2_h[:, 0] = (a2[:, 1, 1] * geom.frac_core - a2[:, 0, 1] * geom.frac_perim) / det
    inv_a2_h[:, 1] = (-a2[:, 0, 1] * geom.frac_core + a2[:, 0, 0] * geom.frac_perim) / det
    gamma = (
        inv_a2_h[:, 0] * geom.alpha_diff_core
        + inv_a2_h[:, 1] * (1.0 - geom.alpha_diff_core)
    )
    d_z0 = 1.0 / np.maximum(gamma, 1.0e-12)
    return d_z0, inv_a2_h


def _apply_reachable_dcbf(
    t_aim_nom: np.ndarray,
    t_air: np.ndarray,
    l_reach: np.ndarray,
    u_reach: np.ndarray,
    gamma_cbf: float,
) -> np.ndarray:
    """One-sided analytical 1-D discrete-time CBF projection onto [l_reach, u_reach]."""
    g = float(np.clip(gamma_cbf, 0.0, 1.0))
    lo_cbf = np.where(t_air >= l_reach, l_reach, l_reach + (1.0 - g) * (t_air - l_reach))
    hi_cbf = np.where(t_air <= u_reach, u_reach, u_reach + (1.0 - g) * (t_air - u_reach))
    lo_eff = np.minimum(lo_cbf, hi_cbf)
    hi_eff = np.maximum(lo_cbf, hi_cbf)
    return np.clip(t_aim_nom, lo_eff, hi_eff)


def solve_economizer_exact(
    t_sp: np.ndarray,
    p_st: np.ndarray,
    t_ret: float | np.ndarray,
    t_out: float,
    lam_elec: float,
    lam_gas: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form dual-fan economizer with dynamic tariff/carbon break-even."""
    f_min = 1.0 - AHU_MAX_RECIRC
    dt_be_cool = ECON_COOL_K_PER_PA * p_st
    fuel_ratio = float(lam_elec) / max(float(lam_gas), 1.0e-18)
    dt_be_heat = (fuel_ratio * _INV_FAN_AIR) * p_st

    cool_mode = t_sp < t_ret
    cool_beneficial = cool_mode & (t_out < t_ret - dt_be_cool)
    heat_beneficial = (~cool_mode) & (t_out > t_ret + dt_be_heat)

    f_cool = np.clip((t_ret - t_sp) / np.maximum(t_ret - t_out, 1.0e-9), f_min, 1.0)
    f_heat = np.clip((t_sp - t_ret) / np.maximum(t_out - t_ret, 1.0e-9), f_min, 1.0)
    f_star = np.where(cool_beneficial, f_cool, np.where(heat_beneficial, f_heat, f_min))
    r_star = np.clip(1.0 - f_star, 0.0, AHU_MAX_RECIRC)
    t_mix = r_star * t_ret + (1.0 - r_star) * t_out
    t_sup = np.minimum(t_mix, t_sp)
    return r_star, t_mix, t_sup


def _invert_zones_exact(
    t_sup: np.ndarray,
    t_mix: np.ndarray,
    p_st: np.ndarray,
    t_air: np.ndarray,
    t_aim: np.ndarray,
    t_free: np.ndarray,
    d_z0: np.ndarray,
    v_max_z: np.ndarray,
    l_guard: np.ndarray,
    t_water_k: float,
    precomp_flow: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact closed-form cooling, Dual-Max Stage 1-2 reheat, free warm-up & anti-fighting guard."""
    if precomp_flow is not None:
        v_min_cand, v_max_cand, g_min, g_max = precomp_flow
    else:
        flow_scale = np.sqrt(np.maximum(p_st, AHU_MIN_SP_PA) / VAV_DESIGN_SP_PA)[:, None]
        v_max_cand = v_max_z[None, :] * flow_scale
        v_min_cand = VAV_MIN_DAMPER * v_max_cand
        g_max = CAP_AIR_HVAC * v_max_cand
        g_min = CAP_AIR_HVAC * v_min_cand

    t_sup_2d = t_sup[:, None]
    t_mix_2d = t_mix[:, None]
    t_aim_2d = t_aim[None, :]
    t_free_2d = t_free[None, :]
    d_z0_2d = d_z0[None, :]

    cool_1d = t_aim < (t_free - 1.0e-5)
    heat_1d = t_aim > (t_free + 1.0e-5)
    all_cool = bool(np.all(cool_1d))

    if all_cool:
        q_cool_num = (d_z0 * (t_free - t_aim))[None, :]
        g_cool_exact = np.clip(
            q_cool_num / np.maximum(t_aim_2d - t_sup_2d, 1.0e-6), g_min, g_max
        )
        g_air = np.where(
            t_sup_2d < t_aim_2d - 1.0e-3,
            g_cool_exact,
            np.where(t_sup_2d < t_free_2d, g_max, g_min),
        )
        q_rh_req = np.zeros_like(g_air)
    else:
        hw_gap = np.maximum(0.0, float(t_water_k) - t_sup_2d)
        hw_ok = hw_gap > 0.5
        q_coil_lim = CAP_WATER_VAV_MAX * hw_gap
        t_dis_lim = np.minimum(np.maximum(float(t_water_k), t_sup_2d), VAV_MAX_DISCHARGE_K)
        headroom_dis = np.maximum(0.0, t_dis_lim - t_sup_2d)

        # Coasting zones: stay at minimum damper and only reheat against naturally
        # cold ventilation air (never fight active mechanical chiller cooling, and
        # avoid starting the boiler against free-cooling economizer air unless a
        # coasting zone is genuinely about to breach the true comfort floor).
        chiller_active = t_mix_2d > (t_sup_2d + 0.1)
        any_cool = bool(np.any(cool_1d))
        t_vent_min = (d_z0_2d * t_free_2d + g_min * t_sup_2d) / np.maximum(
            d_z0_2d + g_min, 1.0e-9
        )
        l_guard_2d = (l_guard - 0.15)[None, :] if any_cool else l_guard[None, :]
        q_cap_min = np.minimum(g_min * headroom_dis, q_coil_lim)
        q_guard_raw = d_z0_2d * (l_guard_2d - t_free_2d) + g_min * (l_guard_2d - t_sup_2d)
        q_coast = np.where(
            (~chiller_active) & hw_ok & (t_vent_min < l_guard_2d),
            np.clip(q_guard_raw, 0.0, q_cap_min),
            0.0,
        )
        g_air = g_min.copy()
        q_rh_req = q_coast

        if bool(np.any(cool_1d)):
            q_cool_num = (d_z0 * (t_free - t_aim))[None, :]
            g_cool_exact = np.clip(
                q_cool_num / np.maximum(t_aim_2d - t_sup_2d, 1.0e-6), g_min, g_max
            )
            g_cool = np.where(
                t_sup_2d < t_aim_2d - 1.0e-3,
                g_cool_exact,
                np.where(t_sup_2d < t_free_2d, g_max, g_min),
            )
            cool_2d = cool_1d[None, :]
            g_air = np.where(cool_2d, g_cool, g_air)
            q_rh_req = np.where(cool_2d, 0.0, q_rh_req)

        if bool(np.any(heat_1d)):
            q_heat_num = (d_z0 * np.maximum(0.0, t_aim - t_free))[None, :]
            # Free ambient warm-up when supply air is already warmer than free-float.
            free_warm = t_sup_2d > (t_free_2d + 1.0e-3)
            g_free_exact = np.clip(
                q_heat_num / np.maximum(t_sup_2d - t_aim_2d, 1.0e-6), g_min, g_max
            )
            g_free_warm = np.where(t_sup_2d > t_aim_2d + 1.0e-3, g_free_exact, g_max)

            # Dual-Maximum Stage 1 (min airflow + valve) & Stage 2 (max discharge temp).
            q_rh_1 = np.maximum(0.0, q_heat_num + g_min * (t_aim_2d - t_sup_2d))
            stage1_ok = q_rh_1 <= q_cap_min

            g_2a = np.clip(
                q_heat_num / np.maximum(t_dis_lim - t_aim_2d, 1.0e-6), g_min, g_max
            )
            t_air_2d = t_air[None, :]
            g_stage2_raw = np.where(
                t_dis_lim > t_aim_2d + 0.1,
                g_2a,
                np.where(t_dis_lim > t_air_2d + 0.1, g_max, g_min),
            )
            # Never open damper past water-valve saturation when supply air is cold
            # (otherwise extra cold outdoor air cools the zone without extra coil heat).
            g_valve_cap = np.where(
                headroom_dis > 1.0e-6,
                np.maximum(g_min, q_coil_lim / np.maximum(headroom_dis, 1.0e-6)),
                g_min,
            )
            g_stage2 = np.minimum(g_stage2_raw, g_valve_cap)
            q_stage2 = np.minimum(g_stage2 * headroom_dis, q_coil_lim)

            g_mech = np.where(hw_ok, np.where(stage1_ok, g_min, g_stage2), g_min)
            q_mech = np.where(hw_ok, np.where(stage1_ok, q_rh_1, q_stage2), 0.0)

            g_heat = np.where(free_warm & (t_sup_2d >= t_aim_2d - 0.1), g_free_warm, g_mech)
            q_heat = np.where(free_warm & (t_sup_2d >= t_aim_2d - 0.1), 0.0, q_mech)

            heat_2d = heat_1d[None, :]
            g_air = np.where(heat_2d, g_heat, g_air)
            q_rh_req = np.where(heat_2d, q_heat, q_rh_req)

    d_cand = np.clip(g_air / np.maximum(g_max, 1.0e-9), VAV_MIN_DAMPER, 1.0)
    v_unres = d_cand * v_max_cand
    return d_cand, v_unres, v_min_cand, v_max_cand, g_min, g_max, g_air, q_rh_req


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
    """Enforce AHU volumetric flow cap by curtailing lowest-priority zones first."""
    v_sum = np.sum(v_unres, axis=1)
    over_idx = np.flatnonzero(v_sum > ahu_cap + 1.0e-9)
    if over_idx.size == 0:
        return d_cand, CAP_AIR_HVAC * v_unres, q_rh_req

    v_actual = v_unres.copy()
    d_out = d_cand.copy()
    q_out = q_rh_req.copy()
    order = np.argsort(prio_z, kind="mergesort")
    for c_idx in over_idx:
        excess = float(v_sum[c_idx] - ahu_cap)
        for z_idx in order:
            if excess <= 1.0e-9:
                break
            headroom = float(v_actual[c_idx, z_idx] - v_min_cand[c_idx, z_idx])
            if headroom > 0.0:
                cut = min(excess, headroom)
                v_actual[c_idx, z_idx] -= cut
                d_out[c_idx, z_idx] = float(
                    np.clip(
                        v_actual[c_idx, z_idx] / max(float(v_max_cand[c_idx, z_idx]), 1.0e-9),
                        VAV_MIN_DAMPER,
                        1.0,
                    )
                )
                excess -= cut
        new_sum = float(np.sum(v_actual[c_idx]))
        if new_sum > ahu_cap + 1.0e-9:
            v_actual[c_idx] *= ahu_cap / max(new_sum, 1.0e-9)

    g_eff = CAP_AIR_HVAC * v_actual[over_idx]
    t_sup_over = t_sup[over_idx, None]
    hw_gap_over = np.maximum(0.0, float(t_water_k) - t_sup_over)
    t_dis_over = np.minimum(np.maximum(float(t_water_k), t_sup_over), VAV_MAX_DISCHARGE_K)
    q_cap = np.minimum(
        g_eff * np.maximum(0.0, t_dis_over - t_sup_over),
        CAP_WATER_VAV_MAX * hw_gap_over,
    )
    q_out[over_idx] = np.minimum(q_out[over_idx], q_cap)
    return d_out, CAP_AIR_HVAC * v_actual, q_out


def _eval_boiler_ode_batch(
    tw_sp_blk_batch: np.ndarray,
    t_w0: float,
    q_coil_seq: np.ndarray,
    q_coil_peak_seq: np.ndarray,
    t_out_q10_seq: np.ndarray,
    t_w_req_seq: np.ndarray,
    lam_gas_seq: np.ndarray,
    shortfall_weight: float,
    block_sizes: np.ndarray,
    w_min: float,
    w_max: float,
) -> np.ndarray:
    """Vectorized exact boiler energy-balance ODE evaluation over H_w=36 steps (3h)."""
    m_cnt = int(tw_sp_blk_batch.shape[0])
    tw_sp_steps = np.repeat(np.clip(tw_sp_blk_batch, w_min, w_max), block_sizes, axis=1)
    h_w = int(q_coil_seq.size)
    k_tank = BOILER_C_TANK_JK / DT_SEC
    inv_k_tank = 1.0 / k_tank

    t_w = np.full(m_cnt, float(t_w0), dtype=np.float64)
    total_cost = np.zeros(m_cnt, dtype=np.float64)
    for j in range(h_w):
        q_coil_j = float(q_coil_seq[j])
        q_loss_j = BOILER_UA_LOSS_WK * np.maximum(0.0, t_w - float(t_out_q10_seq[j]))
        q_need_j = k_tank * (tw_sp_steps[:, j] - t_w) + q_coil_j + q_loss_j
        q_burn_j = np.clip(q_need_j, 0.0, q_coil_j + q_loss_j + BOILER_MAX_BURN_EXCESS_W)
        t_w_next = np.clip(t_w + (q_burn_j - q_coil_j - q_loss_j) * inv_k_tank, 260.0, 355.0)
        if float(q_coil_peak_seq[j]) > 50.0:
            dq_short = CAP_WATER_VAV_MAX * np.maximum(0.0, float(t_w_req_seq[j]) - t_w)
            total_cost += shortfall_weight * dq_short
        total_cost += float(lam_gas_seq[j]) * q_burn_j
        t_w = t_w_next

    # Credit useful stored sensible heat remaining in tank at H_w (prevents horizon myopia).
    t_w_req_max = (
        float(np.max(t_w_req_seq[q_coil_peak_seq > 50.0]))
        if bool(np.any(q_coil_peak_seq > 50.0))
        else float(w_min)
    )
    stored_useful_w = k_tank * np.maximum(0.0, np.minimum(t_w, t_w_req_max) - float(t_w0))
    total_cost -= float(lam_gas_seq[-1]) * stored_useful_w
    return total_cost


def _solve_hydronic_v3(
    ahu_run: np.ndarray,
    zone_t_sup: np.ndarray,
    zone_c_air: np.ndarray,
    zone_reheat_req_w: np.ndarray,
    dec: DecodedObs,
    fc: Forecast24hBundle,
    costate: CostateBundle,
    prev_hws_on: bool,
    fsm_state: PlantFSMState | None,
    idx: IndexMaps,
    cfg: PhysROMConfig,
    t_air: np.ndarray,
    lam_elec_0: float,
    lam_gas_0: float,
) -> tuple[int, float, float, np.ndarray, np.ndarray]:
    """Phase 1 exact valve/DP equalization; Phase 2 3-hour boiler ODE + Gas Trap Guard."""
    v_zones = idx.V
    w_min = max(WATER_TEMP_MIN_K, idx.hws_temp_range.min_native)
    w_max = min(WATER_TEMP_MAX_K, idx.hws_temp_range.max_native)
    if v_zones == 0:
        empty = np.zeros(0, dtype=np.float64)
        return 0, 0.0, float(w_min), empty, empty.copy()

    ahu_on_zone = ahu_run[idx.zone_to_ahu] > 0
    q_rh_req = np.where(ahu_on_zone, np.maximum(0.0, zone_reheat_req_w), 0.0)
    q_rh_tot = float(np.sum(q_rh_req))

    req_mask = ahu_on_zone & (q_rh_req > 1.0e-6)
    min_t_sup_act = float(np.min(zone_t_sup[req_mask])) if bool(np.any(req_mask)) else SUPPLY_AIR_MAX_K
    can_heat = (q_rh_tot > 0.0) and (dec.t_water_k > min_t_sup_act + 0.5)

    if not can_heat:
        next_hws_on = False
    elif q_rh_tot > cfg.hws_q_on_w:
        next_hws_on = True
    elif q_rh_tot < cfg.hws_q_off_w:
        next_hws_on = False
    else:
        next_hws_on = bool(prev_hws_on)

    hws_run = 0
    hws_dp_bar = 0.0
    zone_reheat_valve = np.zeros(v_zones, dtype=np.float64)
    zone_q_actual = np.zeros(v_zones, dtype=np.float64)
    q_coil_actual = 0.0

    if next_hws_on:
        heat_z = req_mask & (dec.t_water_k > zone_t_sup + 0.5)
        v_w_req = np.zeros(v_zones, dtype=np.float64)
        if bool(np.any(heat_z)):
            c_a = np.maximum(zone_c_air[heat_z], 1.0e-6)
            t_sup_z = zone_t_sup[heat_z]
            gap_z = dec.t_water_k - t_sup_z
            q_cap_z = np.maximum(0.0, c_a * np.minimum(VAV_MAX_DISCHARGE_K - t_sup_z, gap_z))
            q_eff_z = np.minimum(q_rh_req[heat_z], 0.999 * q_cap_z)
            c_w_req = np.minimum(c_a, q_eff_z / np.maximum(gap_z, 1.0))
            v_w_req[heat_z] = c_w_req / CAP_WATER

        v_w_max = float(np.max(v_w_req))
        if v_w_max <= 1.0e-11:
            next_hws_on = False
        else:
            u_tgt = float(np.clip(cfg.u_valve_target, 0.5, 1.0))
            dp_raw = (v_w_max / (KV_MAX_M3S_PER_SQRT_BAR * u_tgt)) ** 2
            if HWS_MIN_DP_BAR <= dp_raw <= HWS_MAX_DP_BAR:
                hws_dp_bar = float(dp_raw)
                zone_reheat_valve = np.clip(u_tgt * (v_w_req / v_w_max), 0.0, 1.0)
            elif dp_raw < HWS_MIN_DP_BAR:
                hws_dp_bar = HWS_MIN_DP_BAR
                zone_reheat_valve = np.clip(
                    v_w_req / (KV_MAX_M3S_PER_SQRT_BAR * math.sqrt(HWS_MIN_DP_BAR)), 0.0, 1.0
                )
            else:
                hws_dp_bar = HWS_MAX_DP_BAR
                zone_reheat_valve = np.clip(
                    v_w_req / (KV_MAX_M3S_PER_SQRT_BAR * math.sqrt(HWS_MAX_DP_BAR)), 0.0, 1.0
                )
            zone_reheat_valve[~heat_z] = 0.0
            hws_run = 1

            kv_sum = float(np.sum(zone_reheat_valve))
            if kv_sum > 1.0e-12:
                v_w_z = zone_reheat_valve * (KV_MAX_M3S_PER_SQRT_BAR * math.sqrt(hws_dp_bar))
                c_w_z = CAP_WATER * v_w_z
                eps_raw = np.minimum(1.0, c_w_z / np.maximum(zone_c_air, 1.0e-9))
                gap = dec.t_water_k - zone_t_sup
                headroom = np.maximum(0.0, VAV_MAX_DISCHARGE_K - zone_t_sup)
                eps = np.where(
                    gap > 0.0,
                    np.minimum(eps_raw, headroom / np.maximum(gap, 1.0e-9)),
                    0.0,
                )
                zone_q_actual = np.where(gap > 0.0, eps * zone_c_air * gap, 0.0)
                q_coil_actual = float(np.sum(zone_q_actual))
            else:
                hws_run = 0
                hws_dp_bar = 0.0
                next_hws_on = False

    if fsm_state is not None:
        if next_hws_on == fsm_state.hws_is_on:
            fsm_state.hws_steps_in_state += 1
        else:
            fsm_state.hws_is_on = next_hws_on
            fsm_state.hws_steps_in_state = 1

    hws_dp_bar = float(
        np.clip(hws_dp_bar, idx.hws_press_range.min_native, idx.hws_press_range.max_native)
    )

    # Phase 2: Gas Trap Guard — keep burner completely OFF at 310 K when idle.
    fut_tot_src = costate.q_heat_fut_total_w
    fut_pk_src = costate.q_heat_fut_peak_w
    max_fut_heat = (
        float(np.max(fut_tot_src))
        if (fut_tot_src is not None and fut_tot_src.size > 0)
        else float(costate.q_heat_fut_max_3h_w)
    )
    if q_coil_actual <= cfg.hws_q_off_w and max_fut_heat <= cfg.hws_future_guard_w:
        return hws_run, hws_dp_bar, float(w_min), zone_reheat_valve, zone_q_actual

    blk_w = np.asarray(cfg.hydronic_block_sizes, dtype=np.int32)
    b_w = int(blk_w.size)
    h_w = int(np.sum(blk_w))
    q_coil_seq = np.zeros(h_w, dtype=np.float64)
    q_coil_peak_seq = np.zeros(h_w, dtype=np.float64)
    if fut_tot_src is not None and fut_tot_src.size > 0:
        n_av = min(h_w, int(fut_tot_src.size))
        q_coil_seq[:n_av] = fut_tot_src[:n_av]
    if fut_pk_src is not None and fut_pk_src.size > 0:
        n_pk = min(h_w, int(fut_pk_src.size))
        q_coil_peak_seq[:n_pk] = fut_pk_src[:n_pk]
    q_coil_seq[0] = q_coil_actual
    if q_coil_actual > 0.0:
        q_coil_peak_seq[0] = max(q_coil_peak_seq[0], float(np.max(zone_q_actual)))

    t_out_q10_seq = np.full(h_w, float(dec.t_out_mean_k), dtype=np.float64)
    n_out = min(h_w, int(fc.t_out_q10.size))
    t_out_q10_seq[:n_out] = fc.t_out_q10[:n_out]

    lam_gas_seq = np.full(h_w, float(lam_gas_0), dtype=np.float64)
    n_lg = min(h_w, int(fc.lambda_gas.size))
    lam_gas_seq[:n_lg] = fc.lambda_gas[:n_lg]

    t_ret_ref = float(np.clip(np.mean(t_air), 289.0, 297.0))
    t_sup_ref = np.minimum(295.0, AHU_MAX_RECIRC * t_ret_ref + (1.0 - AHU_MAX_RECIRC) * t_out_q10_seq)
    g_min_nom = CAP_AIR_HVAC * 0.2
    q_coil_peak_eff = q_coil_peak_seq + np.where(
        q_coil_peak_seq > 50.0,
        g_min_nom * np.maximum(0.0, t_ret_ref - t_sup_ref),
        0.0,
    )
    u_tgt = float(np.clip(cfg.u_valve_target, 0.5, 1.0))
    t_w_req_seq = np.clip(
        t_sup_ref + q_coil_peak_eff / (u_tgt * CAP_WATER_VAV_MAX) + 1.5,
        w_min,
        w_max,
    )

    active_ratio = float(
        np.clip(
            float(np.max(q_coil_seq)) / max(float(np.max(q_coil_peak_seq)), 500.0),
            1.0,
            float(max(v_zones, 1)),
        )
    )
    shortfall_weight = active_ratio * (0.6 / (5.0 * float(v_zones) * 1500.0)) + 2.0 * float(lam_elec_0)

    # 25 strategic trajectories: constant, steady pre-charge, front-loaded Arctic ramp, delayed ramp.
    cands = np.empty((25, b_w), dtype=np.float64)
    cands[:9, :] = np.linspace(w_min, w_max, 9)[:, None]
    ramp_prof = np.linspace(0.4, 1.0, b_w)
    cands[9:17, :] = np.clip(
        w_min + (np.linspace(w_min + 5.0, w_max, 8)[:, None] - w_min) * ramp_prof[None, :],
        w_min,
        w_max,
    )
    front_prof = np.asarray([1.0, 1.0, 0.9, 0.7, 0.4, 0.1], dtype=np.float64)[:b_w]
    if front_prof.size < b_w:
        front_prof = np.pad(front_prof, (0, b_w - front_prof.size), constant_values=0.1)
    cands[17:21, :] = np.clip(
        w_min + (np.linspace(w_min + 12.0, w_max, 4)[:, None] - w_min) * front_prof[None, :],
        w_min,
        w_max,
    )
    delay_prof = np.asarray([0.0, 0.2, 0.5, 0.8, 1.0, 1.0], dtype=np.float64)[:b_w]
    if delay_prof.size < b_w:
        delay_prof = np.pad(delay_prof, (0, b_w - delay_prof.size), constant_values=1.0)
    cands[21:25, :] = np.clip(
        w_min + (np.linspace(w_min + 12.0, w_max, 4)[:, None] - w_min) * delay_prof[None, :],
        w_min,
        w_max,
    )

    costs = _eval_boiler_ode_batch(
        cands, float(dec.t_water_k), q_coil_seq, q_coil_peak_seq, t_out_q10_seq,
        t_w_req_seq, lam_gas_seq, shortfall_weight, blk_w, w_min, w_max,
    )
    best_i = int(np.argmin(costs))
    best_blk = cands[best_i].copy()
    best_cost = float(costs[best_i])

    # Single vectorized symmetric finite-difference refinement pass.
    step_d = 1.5
    eye_bw = np.eye(b_w, dtype=np.float64) * step_d
    refine = np.vstack((np.clip(best_blk[None, :] + eye_bw, w_min, w_max), np.clip(best_blk[None, :] - eye_bw, w_min, w_max)))
    r_costs = _eval_boiler_ode_batch(
        refine, float(dec.t_water_k), q_coil_seq, q_coil_peak_seq, t_out_q10_seq,
        t_w_req_seq, lam_gas_seq, shortfall_weight, blk_w, w_min, w_max,
    )
    min_r = int(np.argmin(r_costs))
    if float(r_costs[min_r]) < best_cost:
        best_blk = refine[min_r]
        best_cost = float(r_costs[min_r])

    grad = (r_costs[:b_w] - r_costs[b_w:]) / (2.0 * step_d)
    g_norm = float(np.linalg.norm(grad))
    if g_norm > 1.0e-12:
        comb = np.clip(best_blk - 2.0 * (grad / g_norm), w_min, w_max)
        c_comb = float(
            _eval_boiler_ode_batch(
                comb[None, :], float(dec.t_water_k), q_coil_seq, q_coil_peak_seq, t_out_q10_seq,
                t_w_req_seq, lam_gas_seq, shortfall_weight, blk_w, w_min, w_max,
            )[0]
        )
        if c_comb < best_cost:
            best_blk = comb

    return hws_run, hws_dp_bar, float(np.clip(best_blk[0], w_min, w_max)), zone_reheat_valve, zone_q_actual


def solve_plant_closed_form_v3(
    dec: DecodedObs,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    fc: Forecast24hBundle,
    costate: CostateBundle,
    prev_plant: PlantDecision | None,
    idx: IndexMaps,
    cfg: PhysROMConfig,
    fsm_state: PlantFSMState | None = None,
) -> PlantDecision:
    """Exact closed-form bilinear plant & 3-hour hydronic optimizer."""
    k_ahus = idx.K
    v_zones = idx.V
    t_out_mean = float(dec.t_out_mean_k)
    lam_elec_0 = float(fc.lambda_elec[0])
    lam_gas_0 = float(fc.lambda_gas[0])
    w_min = max(WATER_TEMP_MIN_K, idx.hws_temp_range.min_native)

    if k_ahus == 0 or v_zones == 0:
        return PlantDecision(
            ahu_run=np.zeros(k_ahus, dtype=np.int32),
            ahu_t_sp_k=np.full(k_ahus, SUPPLY_AIR_MAX_K, dtype=np.float64),
            ahu_p_st_pa=np.full(k_ahus, AHU_MIN_SP_PA, dtype=np.float64),
            ahu_recirc=np.full(k_ahus, AHU_MAX_RECIRC, dtype=np.float64),
            zone_damper=np.full(v_zones, VAV_MIN_DAMPER, dtype=np.float64),
            zone_reheat_valve=np.zeros(v_zones, dtype=np.float64),
            zone_reheat_req_w=np.zeros(v_zones, dtype=np.float64),
            zone_t_sup_k=np.full(v_zones, t_out_mean, dtype=np.float64),
            zone_c_air=np.full(v_zones, CAP_AIR_HVAC * VAV_MIN_FLOW_FLOOR_M3S, dtype=np.float64),
            hws_run=0,
            hws_dp_bar=0.0,
            hws_water_sp_k=float(w_min),
        )

    # 1. Exact 5-node 1-step free-float temperature & rank-1 scalar stiffness d_z0.
    t_air = _air_temperature(est.x_state, geom)
    d_z0, inv_a2_h = _zone_sherman_morrison_operators(params, geom)

    n_occ_now = float(dec.num_occupants)
    occ_for_heat = n_occ_now if n_occ_now > 0.0 else max(0.0, float(fc.n_occ_hat[0]))
    q_int = (Q_INT_COMFORT_WM2 if dec.comfort_now else Q_INT_ECO_WM2) * geom.area_m2
    q_occ = OCC_SENSIBLE_HEAT_W * occ_for_heat / max(1, v_zones)
    q_exo = q_int + q_occ + est.d_occ + est.d_struct * geom.area_m2

    if v_zones > 1:
        if params.g_int_row_sum is not None:
            inter_core = params.g_int @ est.x_state[:, 0]
        else:
            g_int_z = params.g_int.copy()
            np.fill_diagonal(g_int_z, 0.0)
            inter_core = g_int_z @ est.x_state[:, 0]
    else:
        inter_core = 0.0

    rhs_0 = (
        np.einsum("vi,vi->v", params.c_prev_x[:, 0, :], est.x_state)
        + params.c_out[:, 0] * t_out_mean
        + inter_core
        + geom.frac_core * q_exo
    )
    rhs_1 = (
        np.einsum("vi,vi->v", params.c_prev_x[:, 1, :], est.x_state)
        + params.c_out[:, 1] * t_out_mean
        + geom.frac_perim * q_exo
    )
    t_free = inv_a2_h[:, 0] * rhs_0 + inv_a2_h[:, 1] * rhs_1

    # 2. Current-step comfort band & weight: always protect real present occupants
    #    (covers 18:55 end-of-day step and rare late arrivals after holiday latch).
    if n_occ_now > 0.0 and dec.comfort_now:
        if bool(fc.comfort_active[0]):
            low_0 = min(float(fc.comfort_band_low[0]), float(fc.comfort_band_high[0]))
            high_0 = max(float(fc.comfort_band_low[0]), float(fc.comfort_band_high[0]))
        else:
            b_lo, b_hi = idx.comfort_temp_window
            pad_e = min(0.5 * cfg.base_pad_k, 0.12 * max(b_hi - b_lo, 0.0))
            low_0 = float(b_lo + pad_e)
            high_0 = float(b_hi - pad_e)
        w_0 = 0.6 / float(v_zones)
    else:
        low_0 = min(float(fc.comfort_band_low[0]), float(fc.comfort_band_high[0]))
        high_0 = max(float(fc.comfort_band_low[0]), float(fc.comfort_band_high[0]))
        active_0 = bool(fc.comfort_active[0]) and float(fc.p_occ_nz[0]) > 0.0
        w_0 = (0.6 * float(fc.p_occ_nz[0]) / float(v_zones)) if active_0 else 0.0

    # 3. Analytical 1-D Reachable DCBF projection on supervisory target t_aim.
    l_reach = costate.l_reach_now
    u_reach = costate.u_reach_now
    t_aim_raw = costate.t_aim_next if costate.t_aim_next is not None else costate.t_star_next
    q_target_0 = (
        costate.q_target_0 if costate.q_target_0 is not None else np.zeros(v_zones, dtype=np.float64)
    )
    t_aim = _apply_reachable_dcbf(t_aim_raw, t_air, l_reach, u_reach, cfg.gamma_cbf)

    # Pin deadband-safe low-demand zones directly to t_free (eliminates over-actuation
    # between supervisory refreshes).
    no_plan_q = np.abs(q_target_0) < 150.0
    if w_0 > 0.0:
        t_aim = np.where(no_plan_q & (t_free >= low_0) & (t_free <= high_0), t_free, t_aim)
        # Ensure zones drifting outside [low_0, high_0] always aim back inside even
        # between supervisory updates (stride > 1).
        t_aim = np.where(t_free < low_0, np.maximum(t_aim, low_0), t_aim)
        t_aim = np.where(t_free > high_0, np.minimum(t_aim, high_0), t_aim)
    else:
        t_aim = np.where(no_plan_q & (t_free >= l_reach) & (t_free <= u_reach), t_free, t_aim)

    z_blk_fut = costate.z_blk_fut
    r_shift = costate.r_shift
    w_blk_fut = costate.w_blk_fut
    l_blk_fut = costate.l_blk_fut
    u_blk_fut = costate.u_blk_fut
    tau_sat_fut = costate.tau_sat_fut
    lam_energy = (
        costate.lambda_energy
        if costate.lambda_energy is not None
        else np.zeros(v_zones, dtype=np.float64)
    )
    has_fut = (
        z_blk_fut is not None
        and r_shift is not None
        and w_blk_fut is not None
        and l_blk_fut is not None
        and u_blk_fut is not None
        and tau_sat_fut is not None
        and z_blk_fut.shape[1] > 0
    )

    v_max_all = np.clip(
        np.where(dec.zone_max_flows >= 0.2, dec.zone_max_flows, VAV_MAX_FLOW_M3S),
        0.2,
        20.0,
    )
    is_unocc = (w_0 <= 0.0) and (n_occ_now <= 0.0)
    margin_on = max(0.0, float(cfg.ahu_hyst_reward)) / max(1, k_ahus)
    min_dwell = max(1, int(cfg.ahu_min_dwell))
    prev_hws = (
        bool(fsm_state.hws_is_on)
        if fsm_state is not None
        else bool(prev_plant is not None and prev_plant.hws_run > 0)
    )
    g_off_scalar = CAP_AIR_HVAC * VAV_MIN_FLOW_FLOOR_M3S
    u_tgt = float(np.clip(cfg.u_valve_target, 0.5, 1.0))
    inv_kv_u = 1.0 / (KV_MAX_M3S_PER_SQRT_BAR * u_tgt)

    ahu_run = np.zeros(k_ahus, dtype=np.int32)
    ahu_t_sp_k = np.full(k_ahus, SUPPLY_AIR_MAX_K, dtype=np.float64)
    ahu_p_st_pa = np.full(k_ahus, AHU_MIN_SP_PA, dtype=np.float64)
    ahu_recirc = np.full(k_ahus, AHU_MAX_RECIRC, dtype=np.float64)
    zone_damper = np.full(v_zones, VAV_MIN_DAMPER, dtype=np.float64)
    zone_reheat_req_w = np.zeros(v_zones, dtype=np.float64)
    zone_t_sup_k = np.full(v_zones, t_out_mean, dtype=np.float64)
    zone_c_air = np.full(v_zones, g_off_scalar, dtype=np.float64)

    for a_idx in range(k_ahus):
        z_slice = idx.ahu_zone_slices[a_idx]
        t_out_a = float(dec.ahu_oats_k[a_idx]) if a_idx < dec.ahu_oats_k.size else t_out_mean
        t_sp_min = max(SUPPLY_AIR_MIN_K, idx.ahu_temp_ranges[a_idx].min_native)
        t_sp_max = max(t_sp_min, min(SUPPLY_AIR_MAX_K, idx.ahu_temp_ranges[a_idx].max_native))
        p_min = max(AHU_MIN_SP_PA, idx.ahu_press_ranges[a_idx].min_native)
        p_max = max(p_min, min(AHU_MAX_SP_PA, idx.ahu_press_ranges[a_idx].max_native))

        if z_slice.size == 0:
            ahu_t_sp_k[a_idx] = t_sp_max
            continue

        if fsm_state is not None and a_idx < fsm_state.ahu_is_on.size:
            curr_on = bool(fsm_state.ahu_is_on[a_idx])
            steps_in = int(fsm_state.ahu_steps_in_state[a_idx])
            ahu_cap = (
                float(fsm_state.ahu_max_flows[a_idx])
                if a_idx < fsm_state.ahu_max_flows.size and fsm_state.ahu_max_flows[a_idx] > 0.1
                else AHU_MAX_FLOW_M3S
            )
        else:
            curr_on = bool(prev_plant is not None and prev_plant.ahu_run[a_idx] > 0)
            steps_in = min_dwell
            ahu_cap = AHU_MAX_FLOW_M3S

        t_air_a = t_air[z_slice]
        t_aim_a = t_aim[z_slice]
        t_free_a = t_free[z_slice]
        d_z0_a = d_z0[z_slice]
        v_max_a = v_max_all[z_slice]
        q_tgt_a = q_target_0[z_slice]
        l_reach_a = l_reach[z_slice]
        u_reach_a = u_reach[z_slice]
        lam_e_a = lam_energy[z_slice]
        l_guard_a = np.full(z_slice.size, low_0, dtype=np.float64) if w_0 > 0.0 else l_reach_a

        t_ret_init = float(np.mean(t_air_a))
        t_mix_off = AHU_MAX_RECIRC * t_ret_init + (1.0 - AHU_MAX_RECIRC) * t_out_a
        t_pred_off = (d_z0_a * t_free_a + g_off_scalar * t_mix_off) / (d_z0_a + g_off_scalar)
        dev_reach_off = np.maximum(0.0, np.maximum(l_reach_a - t_pred_off, t_pred_off - u_reach_a))
        dev_comf_off = (
            np.maximum(0.0, np.maximum(low_0 - t_pred_off, t_pred_off - high_0))
            if w_0 > 0.0
            else np.zeros_like(t_pred_off)
        )

        if has_fut:
            tau_w_a = tau_sat_fut[z_slice] * w_blk_fut[None, :]
            act_cols = np.flatnonzero(np.any(tau_w_a > 0.0, axis=0))
        else:
            tau_w_a = None
            act_cols = np.empty(0, dtype=np.intp)

        # Zero-load fast short-circuit: skip candidate grid completely on idle
        # nights, weekends, holidays, and deep-deadband shoulder steps.
        cold_outdoor = t_out_a < (t_ret_init - 5.0)
        free_econ_precool = (t_out_a < (t_ret_init - 1.5)) and bool(np.any(lam_e_a > 1.0e-5))
        idle_unocc = (
            is_unocc
            and bool(np.all(dev_reach_off <= 0.15))
            and bool(np.all(np.abs(q_tgt_a) < 50.0))
            and act_cols.size == 0
            and (not free_econ_precool)
        )
        idle_occ = (
            (not curr_on)
            and (w_0 > 0.0)
            and bool(np.all((t_pred_off >= low_0 + 0.03) & (t_pred_off <= high_0 - 0.03)))
            and bool(np.all(np.abs(q_tgt_a) < 50.0))
            and act_cols.size == 0
            and bool(np.all(np.abs(lam_e_a) < 1.0e-5))
        )
        if idle_unocc or idle_occ:
            if fsm_state is not None and a_idx < fsm_state.ahu_is_on.size:
                if not curr_on:
                    fsm_state.ahu_steps_in_state[a_idx] += 1
                else:
                    fsm_state.ahu_is_on[a_idx] = False
                    fsm_state.ahu_steps_in_state[a_idx] = 1
            ahu_t_sp_k[a_idx] = t_sp_max
            ahu_p_st_pa[a_idx] = p_min
            zone_t_sup_k[z_slice] = t_mix_off
            continue

        # Build candidate (T_sp, P_st) grid: 18 pts in winter cold-mix, 102 pts otherwise.
        cold_mix = (AHU_MAX_RECIRC * t_ret_init + (1.0 - AHU_MAX_RECIRC) * t_out_a) <= (t_sp_min + 0.05)
        n_base = _COLD_P_UNIT.size if cold_mix else _MESH_T_UNIT.size
        t_sp_cand = np.empty(n_base + 3, dtype=np.float64)
        p_st_cand = np.empty(n_base + 3, dtype=np.float64)
        if cold_mix:
            t_sp_cand[:n_base] = t_sp_max
            p_st_cand[:n_base] = p_min + _COLD_P_UNIT * (p_max - p_min)
        else:
            t_sp_cand[:n_base] = t_sp_min + _MESH_T_UNIT * (t_sp_max - t_sp_min)
            p_st_cand[:n_base] = p_min + _MESH_P_UNIT * (p_max - p_min)

        # 3 exact analytical P_st^worst rescue candidates (critical zone damper = 1.0,
        # hitting the exact global minimum of the cubic fan law).
        need_score = np.maximum(
            np.maximum(dev_comf_off, dev_reach_off),
            np.abs(t_aim_a - t_free_a),
        )
        top_k = min(3, z_slice.size)
        top_local = np.argsort(-need_score, kind="mergesort")[:top_k]
        t_dis_lim_a = min(max(float(dec.t_water_k), t_sp_min), VAV_MAX_DISCHARGE_K)
        for e_i in range(3):
            zl = int(top_local[min(e_i, top_k - 1)])
            if t_aim_a[zl] >= t_free_a[zl]:
                g_req = d_z0_a[zl] * max(0.0, t_aim_a[zl] - t_free_a[zl]) / max(
                    t_dis_lim_a - t_aim_a[zl], 2.0
                )
                t_sp_e = t_sp_max
            else:
                g_req = d_z0_a[zl] * max(0.0, t_free_a[zl] - t_aim_a[zl]) / max(
                    t_aim_a[zl] - t_sp_min, 2.0
                )
                t_sp_e = t_sp_max if cold_mix else t_sp_min
            v_req = g_req / CAP_AIR_HVAC
            p_worst = VAV_DESIGN_SP_PA * ((v_req / max(float(v_max_a[zl]), 0.2)) ** 2)
            t_sp_cand[n_base + e_i] = t_sp_e
            p_st_cand[n_base + e_i] = min(max(p_worst, p_min), p_max)

        # Pass 1 economizer & exact closed-form VAV zone inversion.
        r_1, t_mix_1, t_sup_1 = solve_economizer_exact(
            t_sp_cand, p_st_cand, t_ret_init, t_out_a, lam_elec_0, lam_gas_0
        )
        d_1, v_unres_1, v_min_1, v_max_1, g_min_1, g_max_1, _, q_rh_1 = _invert_zones_exact(
            t_sup_1, t_mix_1, p_st_cand, t_air_a, t_aim_a, t_free_a, d_z0_a, v_max_a, l_guard_a, dec.t_water_k
        )

        # Pass 2 flow-weighted return-air temperature refinement (matches simulator).
        if float(np.max(t_air_a) - np.min(t_air_a)) > 0.20:
            v_sum_1 = np.maximum(np.sum(v_unres_1, axis=1), 1.0e-9)
            t_ret_2 = (v_unres_1 @ t_air_a) / v_sum_1
            r_2, t_mix_2, t_sup_2 = solve_economizer_exact(
                t_sp_cand, p_st_cand, t_ret_2, t_out_a, lam_elec_0, lam_gas_0
            )
            if float(np.max(np.abs(t_sup_2 - t_sup_1))) > 1.0e-4:
                d_2, v_unres_2, v_min_2, v_max_2, _, _, _, q_rh_2 = _invert_zones_exact(
                    t_sup_2, t_mix_2, p_st_cand, t_air_a, t_aim_a, t_free_a, d_z0_a, v_max_a,
                    l_guard_a, dec.t_water_k,
                    precomp_flow=(v_min_1, v_max_1, g_min_1, g_max_1),
                )
            else:
                d_2, v_unres_2, v_min_2, v_max_2, q_rh_2 = d_1, v_unres_1, v_min_1, v_max_1, q_rh_1
        else:
            r_2, t_mix_2, t_sup_2 = r_1, t_mix_1, t_sup_1
            d_2, v_unres_2, v_min_2, v_max_2, q_rh_2 = d_1, v_unres_1, v_min_1, v_max_1, q_rh_1

        # Priority-ordered AHU flow-cap water-filling.
        dev_air_a = (
            np.maximum(0.0, np.maximum(low_0 - t_air_a, t_air_a - high_0))
            if w_0 > 0.0
            else np.zeros_like(t_air_a)
        )
        prio_a = w_0 * np.maximum(dev_air_a, dev_comf_off) + dev_reach_off + 1.0e-4 * np.abs(q_tgt_a) / 1000.0
        d_on, g_air_on, q_rh_on = _apply_flow_cap_water_filling(
            d_2, v_unres_2, v_min_2, v_max_2, q_rh_2, t_sup_2, dec.t_water_k, ahu_cap, prio_a
        )

        # Evaluate exact stage + future reward loss across all ON candidates.
        t_pred_on = (d_z0_a[None, :] * t_free_a[None, :] + g_air_on * t_sup_2[:, None] + q_rh_on) / np.maximum(
            d_z0_a[None, :] + g_air_on, 1.0e-9
        )
        comf_0_on = (
            w_0 * np.sum(_s_exact_vec(t_pred_on, low_0, high_0), axis=1)
            if w_0 > 0.0
            else np.zeros(t_pred_on.shape[0], dtype=np.float64)
        )
        comf_0_off = (
            float(w_0 * np.sum(_s_exact_vec(t_pred_off, low_0, high_0)))
            if w_0 > 0.0
            else 0.0
        )

        # One-sided saturated convex Bellman energy value: monotone in T along the
        # shadow-price direction, bounded so it never rewards over-cooling past the
        # opposite deadband edge or creates a false quadratic well around a stale t_aim.
        band_lo_e = np.full(z_slice.size, low_0, dtype=np.float64) if w_0 > 0.0 else l_reach_a
        band_hi_e = np.full(z_slice.size, high_0, dtype=np.float64) if w_0 > 0.0 else u_reach_a
        t_e_floor = np.maximum(band_lo_e + 0.35, t_aim_a - 0.60)
        t_e_ceil = np.minimum(band_hi_e - 0.35, t_aim_a + 0.60)
        t_eff_on = np.where(
            lam_e_a[None, :] > 0.0,
            np.maximum(t_pred_on, t_e_floor[None, :]),
            np.where(lam_e_a[None, :] < 0.0, np.minimum(t_pred_on, t_e_ceil[None, :]), t_pred_on),
        )
        t_eff_off = np.where(
            lam_e_a > 0.0,
            np.maximum(t_pred_off, t_e_floor),
            np.where(lam_e_a < 0.0, np.minimum(t_pred_off, t_e_ceil), t_pred_off),
        )
        delta_on = t_pred_on - t_aim_a[None, :]
        delta_off = t_pred_off - t_aim_a
        fut_on = (t_eff_on - t_aim_a[None, :]) @ lam_e_a
        fut_off = float((t_eff_off - t_aim_a) @ lam_e_a)

        if act_cols.size > 0 and tau_w_a is not None:
            z_act = z_blk_fut[z_slice][:, act_cols]
            r_act = r_shift[z_slice][:, act_cols]
            tw_act = tau_w_a[:, act_cols]
            l_act = l_blk_fut[z_slice][:, act_cols]
            u_act = u_blk_fut[z_slice][:, act_cols]
            fut_on = fut_on + np.sum(
                tw_act[None, :, :]
                * _s_exact_vec(z_act[None, :, :] + r_act[None, :, :] * delta_on[:, :, None], l_act[None, :, :], u_act[None, :, :]),
                axis=(1, 2),
            )
            fut_off += float(
                np.sum(tw_act * _s_exact_vec(z_act + r_act * delta_off[:, None], l_act, u_act))
            )

        v_ahu_on = np.sum(g_air_on, axis=1) / CAP_AIR_HVAC
        p_chill_on = CAP_AIR_HVAC * v_ahu_on * np.maximum(0.0, t_mix_2 - t_sup_2) / AHU_COOLING_COP
        p_fan_on = (2.0 - r_2) * v_ahu_on * p_st_cand / AHU_FAN_EFF
        q_rh_sum = np.sum(q_rh_on, axis=1)
        if float(np.max(q_rh_sum)) > 1.0 and dec.t_water_k > float(np.min(t_sup_2)) + 0.5:
            gap_m = np.maximum(dec.t_water_k - t_sup_2[:, None], 1.0)
            v_w_m = q_rh_on / (CAP_WATER * gap_m)
            dp_m = np.clip((np.max(v_w_m, axis=1) * inv_kv_u) ** 2, HWS_MIN_DP_BAR, HWS_MAX_DP_BAR)
            p_pump_on = np.where(q_rh_sum > 1.0, _PUMP_PA_OVER_EFF * np.sum(v_w_m, axis=1) * dp_m, 0.0)
        else:
            p_pump_on = 0.0

        q_boiler_start = (
            np.where(q_rh_sum > 1.0, BOILER_UA_LOSS_WK * max(0.0, 315.0 - t_out_a), 0.0)
            if not prev_hws
            else 0.0
        )
        loss_on = (
            comf_0_on
            + fut_on
            + lam_elec_0 * (p_chill_on + p_fan_on + p_pump_on)
            + lam_gas_0 * (q_rh_sum + q_boiler_start)
        )
        loss_off = comf_0_off + fut_off

        best_idx = int(np.argmin(loss_on))
        loss_best_on = float(loss_on[best_idx])

        want_on = curr_on
        if curr_on:
            if loss_off < loss_best_on - margin_on:
                want_on = False
        else:
            if loss_best_on < loss_off - margin_on:
                want_on = True

        # Night Cold-Air Lock & emergency hysteresis overrides.
        if is_unocc and cold_outdoor:
            emerg_on = bool(np.any(dev_reach_off > 0.15)) and (loss_best_on < loss_off)
            if not emerg_on and bool(np.all(dev_reach_off <= 0.15)):
                want_on = False
            emerg_off = not emerg_on
        else:
            improves = (float(comf_0_on[best_idx]) + 1.0e-12 < comf_0_off) or (loss_best_on < loss_off)
            emerg_on = (
                (w_0 > 0.0 and bool(np.any(dev_comf_off > 0.0)))
                or bool(np.any(dev_reach_off > 0.10))
            ) and improves
            margin_in_off = (
                np.minimum(t_pred_off - low_0, high_0 - t_pred_off)
                if w_0 > 0.0
                else np.minimum(t_pred_off - l_reach_a, u_reach_a - t_pred_off)
            )
            emerg_off = (
                (not emerg_on)
                and (n_occ_now <= 0.0)
                and bool(np.all(margin_in_off > 0.25))
                and bool(np.all(dev_reach_off <= 0.0))
                and bool(np.all(np.abs(q_tgt_a) < 50.0))
            )

        if emerg_on:
            next_on = True
        elif emerg_off:
            next_on = False
        elif steps_in < min_dwell:
            next_on = curr_on
        else:
            next_on = want_on

        if fsm_state is not None and a_idx < fsm_state.ahu_is_on.size:
            if next_on == curr_on:
                fsm_state.ahu_steps_in_state[a_idx] += 1
            else:
                fsm_state.ahu_is_on[a_idx] = next_on
                fsm_state.ahu_steps_in_state[a_idx] = 1

        if next_on:
            ahu_run[a_idx] = 1
            ahu_t_sp_k[a_idx] = float(np.clip(t_sp_cand[best_idx], t_sp_min, t_sp_max))
            ahu_p_st_pa[a_idx] = float(np.clip(p_st_cand[best_idx], p_min, p_max))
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
            ahu_t_sp_k[a_idx] = t_sp_max
            ahu_p_st_pa[a_idx] = p_min
            zone_t_sup_k[z_slice] = t_mix_off

    hws_run, hws_dp_bar, hws_water_sp_k, zone_reheat_valve, zone_q_actual = _solve_hydronic_v3(
        ahu_run=ahu_run,
        zone_t_sup=zone_t_sup_k,
        zone_c_air=zone_c_air,
        zone_reheat_req_w=zone_reheat_req_w,
        dec=dec,
        fc=fc,
        costate=costate,
        prev_hws_on=prev_hws,
        fsm_state=fsm_state,
        idx=idx,
        cfg=cfg,
        t_air=t_air,
        lam_elec_0=lam_elec_0,
        lam_gas_0=lam_gas_0,
    )

    return PlantDecision(
        ahu_run=ahu_run,
        ahu_t_sp_k=ahu_t_sp_k,
        ahu_p_st_pa=ahu_p_st_pa,
        ahu_recirc=ahu_recirc,
        zone_damper=zone_damper,
        zone_reheat_valve=zone_reheat_valve,
        zone_reheat_req_w=zone_q_actual,
        zone_t_sup_k=zone_t_sup_k,
        zone_c_air=zone_c_air,
        hws_run=int(hws_run),
        hws_dp_bar=float(hws_dp_bar),
        hws_water_sp_k=float(hws_water_sp_k),
    )
