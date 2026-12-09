"""Layer 4b: Fixed-Pressure Ventilation-Floor Heating Duty-Cycling (+ Legacy Precharge Shift).

Physics rationale:
    In cold weather (`outside < inside - 6 K`), turning an AHU ON forces at least 30%
    outdoor air (`MAX_RECIRCULATION = 0.70`). Heating that cold ventilation stream up to
    zone temperature `T_z` delivers zero net room heating while burning gas proportional
    to `(T_z - T_mix)`. The thermal delivery efficiency
        eta_heat(T_dis) = (T_dis - T_z) / (T_dis - T_mix)
    rises steeply toward `T_dis = 308.15 K`.

    Key insight (Fixed-Pressure Pulse):
    Instead of raising fan static pressure (which triggers cubic `fan^3` spikes and blasts
    cold supply air through `MIN_DAMPER = 10%` into interior zones), we keep the baseline
    `(pressure, setpoint, recirc, damper, conductance, supply)` FIXED and only open the
    reheat water valves on cold-drifting zones toward `MAX_DISCHARGE_K = 308.15 K` (capped
    by both coil capacity and a bounded HWS pump `dP` ratio).

    This gives:
      - Zero fan electricity increase (`Delta P_fan == 0 W`)
      - Zero extra outdoor-air ventilation tax (`Delta Q_vent == 0 W`)
      - Zero disturbance to interior zones
      - Closed-form O(V) evaluation (no extra AHU grid search calls)
    Coast horizon `H` is verified conservatively as `min(H_model_a_snapback, H_arx_iter)`.
"""

from __future__ import annotations

import math

import numpy as np

from .observer import storage_temperature_step
from .types import (
    CAP_WATER,
    HWS_MAX_DP_BAR,
    KV_MAX_M3S_PER_SQRT_BAR,
    MAX_DISCHARGE_K,
    PUMP_PA_OVER_EFF,
    WATER_VALVE_CAP_MAX,
    AHUChoice,
    BandDecision,
    HS348PhysARXConfig,
    HydronicContext,
    ObserverState,
)

_HP_INV_CAP_WATER = 1.0 / CAP_WATER
_HP_INV_KV_MAX = 1.0 / KV_MAX_M3S_PER_SQRT_BAR


def maybe_apply_heating_pulse(
    choice: AHUChoice,
    group: np.ndarray,
    t_g: np.ndarray,
    d_g: np.ndarray,
    lo_safe: np.ndarray,
    hi_safe: np.ndarray,
    response: np.ndarray,
    area_weights: np.ndarray,
    outside: float,
    water_temp_k: float,
    lam_elec: float,
    lam_gas: float,
    lam_gas_eff: float,
    band: BandDecision,
    hyd_ctx: HydronicContext,
    obs_state: ObserverState,
    cfg: HS348PhysARXConfig,
) -> AHUChoice:
    """Evaluate closed-form fixed-pressure heating pulses on part-load heating AHUs."""
    if not cfg.enable_heating_pulse or choice.run == 0 or not band.control_occupied:
        return choice
    if band.rem_to_end_hours <= 0.25 or choice.comfort_penalty > 0.02:
        return choice
    if choice.reheat_sum_w <= cfg.active_reheat_thresh_w or choice.chiller_power_w > 1.0:
        return choice
    if hyd_ctx.boiler_mode == "legacy_follower" and hyd_ctx.is_charge_step_if_heating:
        return choice

    inside = float(np.dot(area_weights, t_g))
    if not math.isfinite(outside) or outside >= inside - cfg.heating_pulse_min_oa_gap_k:
        return choice

    t_free_g = t_g + d_g
    if bool(np.any(t_free_g > hi_safe)):
        return choice

    is_precharge = bool(
        hyd_ctx.boiler_mode == "legacy_follower"
        and hyd_ctx.is_precharge_buffer_step
        and not hyd_ctx.is_charge_step_if_heating
    )
    air_cap = choice.conductance * np.maximum(MAX_DISCHARGE_K - choice.supply, 0.0)
    coil_cap_sum = float(np.sum(air_cap))
    coil_util = choice.reheat_sum_w / max(coil_cap_sum, 1.0)
    if coil_util >= cfg.heating_pulse_max_coil_util and not is_precharge:
        return choice

    cold_drift = d_g < -0.002
    warm_drift = d_g > 0.002
    non_warm = ~warm_drift
    non_cold = ~cold_drift
    needs_lift = cold_drift | (non_warm & (t_free_g < lo_safe + 0.06))
    rem_steps_int = max(1, int(math.floor(band.rem_to_end_hours * 12.0 + 1.0e-6)))
    if not bool(np.any(cold_drift)) or rem_steps_int < 2 or not cfg.heating_pulse_horizons:
        return choice

    max_h = min(max(cfg.heating_pulse_horizons), rem_steps_int)
    if max_h < 2:
        return choice

    # Coil & hydronic pump ceilings at fixed baseline airflow
    water_gap = np.maximum(water_temp_k - choice.supply, 1.0)
    water_cap = WATER_VALVE_CAP_MAX * np.maximum(water_temp_k - choice.supply, 0.0)
    reheat_max = np.minimum(air_cap, water_cap)
    if float(np.max(reheat_max[needs_lift] - choice.reheat[needs_lift])) <= 100.0:
        return choice

    v_w_base = (choice.reheat * _HP_INV_CAP_WATER) / water_gap
    dp_base = float(min((float(np.max(v_w_base)) * _HP_INV_KV_MAX) ** 2, HWS_MAX_DP_BAR))
    p_pump_base = PUMP_PA_OVER_EFF * float(np.sum(v_w_base)) * dp_base
    dp_cap = min(HWS_MAX_DP_BAR, max(cfg.heating_pulse_max_dp_ratio * dp_base, cfg.heating_pulse_max_dp_floor_bar))

    theta_1_g = obs_state.ref_theta[group, 1]
    theta_2_g = obs_state.ref_theta[group, 2]
    c2_g = 0.2 * theta_2_g
    inv_resp_kw = 1000.0 / response
    gain_g = response * 1.0e-3
    inv_denom_g = 1.0 / (1.0 + gain_g * choice.conductance)
    ua_g = (theta_1_g * 0.05) * inv_resp_kw
    snap = float(np.clip(cfg.heating_pulse_snapback, 0.25, 1.0))

    # Optional gated Storage-ARX rollout data for 2nd-order wall-snapback verification
    gated = obs_state.storage_gate[group]
    use_arx = bool(
        obs_state.arx_observed is not None
        and len(obs_state.history) > 0
        and np.any(gated)
    )
    if use_arx:
        last_entry = obs_state.history[-1]
        prev_cond_arx = last_entry.conductance[group][gated]
        prev_sup_arx = last_entry.supply[group][gated]
        prev_reh_arx = last_entry.reheat[group][gated]
        t_arx0 = t_g[gated]
        prev_delta_arx = t_arx0 - obs_state.arx_observed[group][gated]
        arx_theta_gated = obs_state.arx_theta[group][gated]
        arx_res_gated = obs_state.arx_residual[group][gated]
        lo_gated = lo_safe[gated]
        hi_gated = hi_safe[gated]
        zeros_gated = np.zeros(int(np.count_nonzero(gated)), dtype=np.float64)
        cond_gated = choice.conductance[gated]
        sup_gated = choice.supply[gated]
        exec_mode = band.exec_schedule_mode

    def _estimate_coast_steps(t_pred: np.ndarray, cand_reheat: np.ndarray) -> int:
        m_lo_all = t_pred - lo_safe
        m_hi_all = hi_safe - t_pred
        if (bool(np.any(non_warm)) and bool(np.any(m_lo_all[non_warm] < 0.04))) or (
            bool(np.any(non_cold)) and bool(np.any(m_hi_all[non_cold] < 0.04))
        ):
            return 1

        # 1. Conservative Model A coast horizon with snap-back discount & slab pull
        h_a = float(max_h)
        m_lo = snap * np.maximum(m_lo_all, 0.0)
        slab_lo = c2_g * np.maximum(t_pred - t_g, 0.0)
        eff_lo = np.maximum(-d_g + slab_lo, 0.008)
        h_a = min(h_a, float(np.min(1.0 + m_lo[cold_drift] / eff_lo[cold_drift])))
        if bool(np.any(warm_drift)):
            m_hi = snap * np.maximum(m_hi_all, 0.0)
            slab_hi = c2_g * np.maximum(t_g - t_pred, 0.0)
            eff_hi = np.maximum(d_g + slab_hi, 0.008)
            h_a = min(h_a, float(np.min(1.0 + m_hi[warm_drift] / eff_hi[warm_drift])))
        h_int = min(max(1, int(math.floor(h_a))), max_h)
        if h_int < 2 or not use_arx:
            return h_int

        # 2. Iterative Storage-ARX rollout on gated zones (captures pulse wall-snapback)
        c_reh = cand_reheat[gated]
        t_cur = storage_temperature_step(
            t_arx0,
            prev_delta_arx,
            prev_cond_arx,
            prev_sup_arx,
            prev_reh_arx,
            cond_gated,
            sup_gated,
            c_reh,
            outside,
            exec_mode,
            arx_theta_gated,
            arx_res_gated,
        )
        if (
            not bool(np.all(np.isfinite(t_cur)))
            or bool(np.any(t_cur < lo_gated + 0.04))
            or bool(np.any(t_cur > hi_gated - 0.04))
        ):
            return 1

        delta_prev = t_cur - t_arx0
        p_cond, p_sup, p_reh = cond_gated, sup_gated, c_reh
        for k in range(2, h_int + 1):
            t_next = storage_temperature_step(
                t_cur,
                delta_prev,
                p_cond,
                p_sup,
                p_reh,
                zeros_gated,
                t_cur,
                zeros_gated,
                outside,
                exec_mode,
                arx_theta_gated,
                arx_res_gated,
            )
            if (
                not bool(np.all(np.isfinite(t_next)))
                or bool(np.any(t_next < lo_gated + 0.04))
                or bool(np.any(t_next > hi_gated - 0.04))
            ):
                return k - 1
            delta_prev = t_next - t_cur
            t_cur = t_next
            p_cond = zeros_gated
            p_sup = t_cur
            p_reh = zeros_gated

        return h_int

    h_base = _estimate_coast_steps(choice.predicted, choice.reheat)
    j_base = lam_elec * choice.elec_power_w + lam_gas_eff * choice.reheat_sum_w
    base_amort = j_base / float(h_base)
    if base_amort <= 1.0e-12:
        return choice

    slab_comp = 1.0 + 0.5 * c2_g
    drift_mag = np.maximum(-d_g, 0.015)
    lo_cap = hi_safe - cfg.heating_pulse_band_guard_k

    best_reheat: np.ndarray | None = None
    best_pred: np.ndarray | None = None
    best_elec = choice.elec_power_w
    best_reheat_sum = choice.reheat_sum_w
    best_amort = cfg.heating_pulse_improvement_tol * base_amort
    best_h = 1

    for h_target in cfg.heating_pulse_horizons:
        if h_target < 2 or h_target > max_h:
            continue
        lift_req = np.where(
            cold_drift,
            np.minimum(
                0.06 + float(h_target - 1) * drift_mag * slab_comp / snap,
                cfg.heating_pulse_max_lift_k,
            ),
            np.where(needs_lift, 0.06, 0.0),
        )
        lo_p = np.maximum(lo_safe, np.minimum(lo_cap, lo_safe + lift_req))
        if float(np.max(lo_p - lo_safe)) <= 0.05:
            continue

        # Closed-form reheat inversion at fixed airflow/pressure (zero fan^3 bump)
        reheat_req = np.maximum(
            (lo_p - t_free_g) * inv_resp_kw + choice.conductance * (lo_p - choice.supply),
            0.0,
        )
        cand_reheat = np.where(
            needs_lift,
            np.minimum(np.maximum(choice.reheat, reheat_req), reheat_max),
            choice.reheat,
        )
        cand_reheat_sum = float(np.sum(cand_reheat))
        if cand_reheat_sum <= choice.reheat_sum_w + 50.0:
            continue

        v_w_cand = (cand_reheat * _HP_INV_CAP_WATER) / water_gap
        dp_cand = float(min((float(np.max(v_w_cand)) * _HP_INV_KV_MAX) ** 2, HWS_MAX_DP_BAR))
        if dp_cand > dp_cap + 1.0e-6:
            continue

        cand_pred = (
            t_free_g + gain_g * (choice.conductance * choice.supply + cand_reheat)
        ) * inv_denom_g
        if bool(np.any(cand_pred > hi_safe - 0.02)):
            continue

        h_int = _estimate_coast_steps(cand_pred, cand_reheat)
        if h_int < 2:
            continue

        p_pump_cand = PUMP_PA_OVER_EFF * float(np.sum(v_w_cand)) * dp_cand
        cand_elec = max(0.0, choice.elec_power_w - p_pump_base + p_pump_cand)
        j_cand = lam_elec * cand_elec + lam_gas_eff * cand_reheat_sum
        dt_pulse = np.maximum(cand_pred - choice.predicted, 0.0)
        env_extra = lam_gas_eff * float(np.sum(ua_g * 0.5 * dt_pulse)) * float(h_int - 1)
        bonus = (
            cfg.charge_shift_gas_efficiency
            * max(0.0, lam_gas - lam_gas_eff)
            * choice.reheat_sum_w
            if is_precharge
            else 0.0
        )
        amort = (j_cand + env_extra - bonus) / float(h_int)
        if amort < best_amort:
            best_amort = amort
            best_reheat = cand_reheat
            best_pred = cand_pred
            best_elec = cand_elec
            best_reheat_sum = cand_reheat_sum
            best_h = h_int

    if best_reheat is not None and best_pred is not None:
        choice.reheat = best_reheat
        choice.reheat_sum_w = best_reheat_sum
        choice.predicted = best_pred
        choice.elec_power_w = best_elec
        choice.heating_pulse_used = True
        choice.heating_pulse_horizon = best_h
    return choice
