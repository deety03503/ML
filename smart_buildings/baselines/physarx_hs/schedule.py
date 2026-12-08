"""Layer 3: Occupancy/Holiday/Vacancy FSM, Economic Pre-Cooling & Per-Zone Pre-Conditioning."""

from __future__ import annotations

import numpy as np

from .types import (
    AHU_MAX_FLOW_M3S,
    AIR_CAPACITY,
    MAX_DISCHARGE_K,
    MAX_RECIRCULATION,
    SUPPLY_AIR_MAX_K,
    WATER_VALVE_CAP_MAX,
    BandDecision,
    DecodedObs,
    IndexMaps,
    ObserverState,
    PhysARXHSConfig,
    ScheduleState,
)

_ARRIVAL_STAY_EMPTY_PROB = 35.0 / 36.0
_PRECOND_REF_WATER_K = 345.0


def init_schedule_state(cfg: PhysARXHSConfig) -> ScheduleState:
    """Initialize episode-local occupancy, holiday, and vacancy FSM state."""
    return ScheduleState(p_holiday=cfg.holiday_prior)


def _effective_max_flows(zone_max_flows: np.ndarray, idx: IndexMaps) -> np.ndarray:
    """Scale per-zone max flows conservatively only when an AHU group exceeds 20 m^3/s."""
    q_eff: np.ndarray | None = None
    for grp in idx.groups:
        if grp.size:
            total = float(np.sum(zone_max_flows[grp]))
            if total > AHU_MAX_FLOW_M3S:
                if q_eff is None:
                    q_eff = zone_max_flows.copy()
                q_eff[grp] *= AHU_MAX_FLOW_M3S / total
    return q_eff if q_eff is not None else zone_max_flows


def _estimate_precond_hours_per_zone(
    temperature: np.ndarray,
    free_drift: np.ndarray,
    dec: DecodedObs,
    obs_state: ObserverState,
    idx: IndexMaps,
    cfg: PhysARXHSConfig,
) -> np.ndarray:
    """Estimate per-zone slab-aware heating preconditioning lead times [hours]."""
    l_comf = idx.comfort_band[0]
    gain = np.maximum(obs_state.ref_theta[:, 5], 0.01) * 1.0e-3
    q_eff = _effective_max_flows(dec.zone_max_flows, idx)
    slow = obs_state.slow_temperature if obs_state.slow_temperature is not None else temperature

    t_mid_heat = 0.5 * (np.minimum(temperature, l_comf) + l_comf)
    d_mid_heat = (
        free_drift
        - obs_state.ref_theta[:, 1] * np.maximum(t_mid_heat - temperature, 0.0) * 0.05
        - obs_state.ref_theta[:, 2] * np.maximum(t_mid_heat - slow, 0.0) * 0.2
    )
    t_sup_heat = np.minimum(
        MAX_RECIRCULATION * t_mid_heat + (1.0 - MAX_RECIRCULATION) * dec.outside_zone,
        SUPPLY_AIR_MAX_K,
    )
    q_w_max = WATER_VALVE_CAP_MAX * np.maximum(_PRECOND_REF_WATER_K - t_sup_heat, 0.0)
    q_heat = np.minimum(
        q_eff,
        q_w_max / (AIR_CAPACITY * np.maximum(MAX_DISCHARGE_K - t_sup_heat, 0.5)),
    )
    g_heat = AIR_CAPACITY * q_heat
    h_heat = np.minimum(g_heat * np.maximum(MAX_DISCHARGE_K - t_sup_heat, 0.0), q_w_max)
    t_next_heat = (t_mid_heat + d_mid_heat + gain * (g_heat * t_sup_heat + h_heat)) / (
        1.0 + gain * g_heat
    )
    r_heat = np.maximum(t_next_heat - t_mid_heat, 0.04)
    h_air = 1.25 * (np.maximum(l_comf - temperature, 0.0) / r_heat) / 12.0

    slab_def = np.maximum(0.0, idx.eco_band[0] - slow)
    h_slab = np.where(slab_def > 2.5, 1.0 + 0.25 * slab_def, 0.0)
    return np.clip(np.maximum(h_air, h_slab), cfg.precond_min_hours, cfg.precond_max_heat_hours)


def _smoothstep(p: float) -> float:
    return p * p * (3.0 - 2.0 * p)


def compute_target_band(
    state: ScheduleState,
    dec: DecodedObs,
    temperature: np.ndarray,
    free_drift: np.ndarray,
    obs_state: ObserverState,
    idx: IndexMaps,
    cfg: PhysARXHSConfig,
) -> BandDecision:
    """Update occupancy/holiday FSM and emit per-zone target bands [low, high]."""
    hour = dec.hour_float
    wd = dec.weekday
    start_h = idx.start_hour
    end_h = idx.end_hour
    tol = cfg.clock_tolerance_hours

    # 1. Daily reset on weekday rollover or midnight wrap
    if state.last_weekday != -1 and (wd != state.last_weekday or hour < state.last_hour_float - 1.0):
        state.seen_occ_today = False
        state.p_holiday = cfg.holiday_prior
        state.holiday_confirmed = False
        state.afternoon_empty_locked = False
    state.last_weekday = wd
    state.last_hour_float = hour

    # Clock-tolerance-safe schedule elapsed & remaining hours
    raw_elapsed = hour - start_h
    elapsed_hours = 0.0 if abs(raw_elapsed) <= tol else (raw_elapsed % 24.0)
    raw_rem_start = start_h - hour
    rem_to_start_hours = 0.0 if abs(raw_rem_start) <= tol else (raw_rem_start % 24.0)
    raw_rem_end = end_h - hour
    rem_to_end_hours = 0.0 if abs(raw_rem_end) <= tol else (raw_rem_end % 24.0)
    scheduled_duration = (end_h - start_h) % 24.0

    # Upcoming workday detection (with exact comfort_soon truth inside the 1-hour pre-start window)
    upcoming_wd = wd if hour < start_h else (wd + 1) % 7
    if 0.0 < rem_to_start_hours <= 1.0 + tol and idx.comfort_soon_idx is not None:
        next_day_is_workday = bool(dec.comfort_soon)
    else:
        next_day_is_workday = upcoming_wd < 5

    # 2. Occupant tracking
    if dec.num_occupants_valid and dec.num_occupants > 0.0:
        state.seen_occ_today = True
        state.p_holiday = 0.0
        state.holiday_confirmed = False
        state.afternoon_empty_locked = False
        if dec.num_occupants > state.max_occ_seen:
            state.max_occ_seen = dec.num_occupants
        if 10.0 <= hour <= 15.0:
            state.midday_samples += 1
            alpha_ema = max(0.05, 1.0 / float(state.midday_samples))
            if state.midday_samples == 1:
                state.midday_occ_ema = dec.num_occupants
            else:
                state.midday_occ_ema = (
                    (1.0 - alpha_ema) * state.midday_occ_ema + alpha_ema * dec.num_occupants
                )

    # 3. Bayesian Holiday Confirmation (p_arr = 1/36 per 5-min step) + 30-min hard cap
    if (
        dec.comfort_now
        and dec.num_occupants_valid
        and dec.num_occupants == 0.0
        and not state.seen_occ_today
        and elapsed_hours < scheduled_duration
    ):
        n_pop = max(float(idx.V), state.midday_occ_ema, 0.5 * state.max_occ_seen)
        l_work = _ARRIVAL_STAY_EMPTY_PROB ** n_pop
        denom = state.p_holiday + (1.0 - state.p_holiday) * l_work
        if denom > 0.0:
            state.p_holiday = state.p_holiday / denom
        if (
            (state.p_holiday > cfg.holiday_bayes_prob and elapsed_hours >= cfg.holiday_min_hours - tol)
            or elapsed_hours >= cfg.holiday_max_hours - tol
        ):
            state.holiday_confirmed = True

    # 4. Afternoon-Empty Lockdown (after 13:00 no further arrivals can occur)
    if (
        dec.comfort_now
        and state.seen_occ_today
        and hour >= 13.0 - tol
        and dec.num_occupants_valid
        and dec.num_occupants == 0.0
    ):
        state.afternoon_empty_locked = True

    # 5. Physical Schedule Mode Invariant vs Control Occupancy
    physical_schedule_mode = bool(dec.comfort_now)
    if physical_schedule_mode and state.holiday_confirmed:
        state.empty_day_relaxed_steps += 1
    if physical_schedule_mode and state.afternoon_empty_locked:
        state.afternoon_locked_steps += 1
    control_occupied = (
        physical_schedule_mode and (not state.holiday_confirmed) and (not state.afternoon_empty_locked)
    )

    # Adaptive per-zone comfort margin (0.04 K for stable zones <= 0.01 K error, 0.08 K base)
    err = obs_state.ref_prefit_error
    err_finite = np.isfinite(err)
    eligible_stable = err_finite & (err >= 0.0) & (err <= cfg.stable_error_thresh_k)
    margin = np.where(
        eligible_stable,
        cfg.comfort_margin_k * cfg.stable_margin_fraction,
        cfg.comfort_margin_k,
    )

    recovery = max(1.0, cfg.recovery_steps)
    in_precond = False
    precond_heat_hours = 0.0

    # ------------------------------------------------------------------
    # Mode 1: Occupied comfort control + Economic TOU / Economizer Pre-Cooling
    # ------------------------------------------------------------------
    if control_occupied:
        low = np.full(idx.V, idx.comfort_band[0], dtype=np.float64)
        high = np.full(idx.V, idx.comfort_band[1], dtype=np.float64)
        if np.any(dec.zone_sp_valid):
            cand_lo = np.maximum(dec.zone_low_sp, idx.comfort_band[0])
            cand_hi = np.minimum(dec.zone_high_sp, idx.comfort_band[1])
            ok = dec.zone_sp_valid & (cand_hi > cand_lo)
            low = np.where(ok, cand_lo, low)
            high = np.where(ok, cand_hi, high)

        raw_span = np.maximum(high - low, 0.0)
        safe_err = np.where(err_finite, err, cfg.error_reserve_base_k)
        err_reserve = np.minimum(
            np.clip(
                cfg.error_reserve_gain * (safe_err - cfg.error_reserve_base_k),
                0.0,
                cfg.error_reserve_cap_k,
            ),
            0.25 * raw_span,
        )
        low = low + margin + err_reserve
        high = high - margin - err_reserve
        collapsed = low > high
        if np.any(collapsed):
            mid = 0.5 * (low + high)
            low = np.where(collapsed, mid, low)
            high = np.where(collapsed, mid, high)

        # Economic TOU & Free-Economizer Thermal-Mass Pre-Cooling (weekday mornings before 12:00 peak)
        if cfg.enable_tou_precool and wd < 5:
            # A. TOU Pre-Cooling (09:00-12:00 strictly on genuinely hot mechanical-cooling days
            # where morning OAT already exceeds comfort high + 1 K, never on mild/winter days)
            if cfg.tou_precool_start_hour - tol <= hour < cfg.tou_precool_end_hour - tol:
                oat_mean = float(np.mean(dec.outside_ahu)) if dec.outside_ahu.size else 290.0
                cooling_day = oat_mean > idx.comfort_band[1] + 1.0
                if cooling_day:
                    span_h = max(cfg.tou_precool_end_hour - cfg.tou_precool_start_hour, 0.25)
                    p_tou = float(np.clip((hour - cfg.tou_precool_start_hour) / span_h, 0.0, 1.0))
                    hot_scale = float(
                        np.clip((oat_mean - idx.comfort_band[1]) / 10.0, 0.35, 1.0)
                    )
                    drop_k = p_tou * hot_scale * cfg.tou_precool_max_depth_k
                    if drop_k > 0.02:
                        warm_safe = (free_drift > 0.02) & (temperature > low + 1.0)
                        if np.any(warm_safe):
                            high_pc = np.maximum(low + 1.0, high - drop_k)
                            high = np.where(warm_safe, np.minimum(high, high_pc), high)

            # B. Free-Economizer Pre-Cooling (08:00-12:00 only on warm mornings >= comfort_low - 2 K
            # when rooms are already trending warm near high band, never on cold winter mornings)
            if cfg.econ_precool_start_hour - tol <= hour < cfg.tou_precool_end_hour - tol:
                span_e = max(cfg.tou_precool_end_hour - cfg.econ_precool_start_hour, 0.25)
                p_econ = float(np.clip((hour - cfg.econ_precool_start_hour) / span_e, 0.0, 1.0))
                econ_drop = p_econ * cfg.econ_precool_depth_k
                if econ_drop > 0.05:
                    for a_i, grp in enumerate(idx.groups):
                        if grp.size == 0:
                            continue
                        oat_a = float(dec.outside_ahu[a_i])
                        t_grp = temperature[grp]
                        lo_grp = low[grp]
                        if (
                            idx.comfort_band[0] - 2.0 <= oat_a < float(np.min(t_grp)) - 1.5
                            and float(np.min(t_grp - lo_grp)) > 1.0
                            and float(np.mean(free_drift[grp])) > 0.04
                            and float(np.max(t_grp - high[grp])) > -0.8
                        ):
                            hi_grp = np.maximum(lo_grp + 1.0, high[grp] - econ_drop)
                            high[grp] = np.minimum(high[grp], hi_grp)

        if recovery > 1.0:
            low = np.minimum(low, temperature + np.maximum((low - temperature) / recovery, 0.0))
            high = np.maximum(high, temperature - np.maximum((temperature - high) / recovery, 0.0))

        state.adaptive_margin_zone_steps += int(np.count_nonzero(eligible_stable))

        return BandDecision(
            low=low,
            high=high,
            control_occupied=True,
            physical_schedule_mode=physical_schedule_mode,
            in_precond=False,
            precond_heat_hours=0.0,
            elapsed_hours=elapsed_hours,
            rem_to_start_hours=rem_to_start_hours,
            rem_to_end_hours=rem_to_end_hours,
            next_day_is_workday=next_day_is_workday,
        )

    # ------------------------------------------------------------------
    # Mode 2 & 3: Deep Standby [262, 307] K or Per-Zone Slab-Aware Pre-Conditioning
    # ------------------------------------------------------------------
    low = np.full(idx.V, cfg.standby_min_k, dtype=np.float64)
    high = np.full(idx.V, cfg.standby_max_k, dtype=np.float64)
    slow = obs_state.slow_temperature if obs_state.slow_temperature is not None else temperature
    frozen_mask = (temperature < idx.eco_band[0] - 2.0) | (slow < idx.eco_band[0] - 3.0)
    step_h = 1.0 / 12.0

    if dec.comfort_soon and 0.0 < rem_to_start_hours <= 1.0 + tol:
        # Exact 1-hour pre-start window (never fires on holidays/weekends).
        # 1-step-aligned Smoothstep so 05:55 lands T(06:00) cleanly inside band.
        in_precond = True
        precond_heat_hours = 1.0
        p = float(np.clip(1.0 - max(rem_to_start_hours - step_h, 0.0) / (1.0 - step_h), 0.0, 1.0))
        s = _smoothstep(p)
        target_low_comf = idx.comfort_band[0] + margin
        target_high_comf = idx.comfort_band[1] - margin

        low = idx.eco_band[0] + s * (target_low_comf - idx.eco_band[0])
        # Smooth Cooling Pre-Start anchored at per-zone slab temperature (eliminates 05:05 fan spike)
        start_hi = np.maximum(idx.eco_band[1], np.minimum(cfg.standby_max_k, slow))
        high = start_hi - s * (start_hi - target_high_comf)

        if bool(np.any(frozen_mask)):
            h_need = _estimate_precond_hours_per_zone(
                temperature, free_drift, dec, obs_state, idx, cfg
            )
            precond_heat_hours = max(1.0, float(np.max(h_need[frozen_mask])))
            ext_z = frozen_mask & (h_need > 1.0)
            if bool(np.any(ext_z)):
                p_arc = np.clip(
                    1.0 - max(rem_to_start_hours - step_h, 0.0) / np.maximum(h_need[ext_z] - step_h, step_h),
                    0.0,
                    1.0,
                )
                s_arc = np.where(
                    h_need[ext_z] > 1.5, np.power(p_arc, cfg.arctic_ramp_exponent), p_arc
                )
                start_t = np.minimum(idx.eco_band[0], np.maximum(cfg.standby_min_k, slow[ext_z]))
                low[ext_z] = np.maximum(low[ext_z], start_t + s_arc * (target_low_comf[ext_z] - start_t))
    elif (
        next_day_is_workday
        and 1.0 + tol < rem_to_start_hours <= cfg.precond_max_heat_hours + tol
        and bool(np.any(frozen_mask))
    ):
        # Per-zone slab-aware Arctic deep-freeze pre-heating (warm zones stay OFF until 05:00)
        h_need = _estimate_precond_hours_per_zone(
            temperature, free_drift, dec, obs_state, idx, cfg
        )
        precond_heat_hours = float(np.max(h_need[frozen_mask]))
        act = frozen_mask & (h_need > 1.0) & (rem_to_start_hours <= h_need + tol)
        if bool(np.any(act)):
            in_precond = True
            target_low_comf = idx.comfort_band[0] + margin
            p_arc = np.clip(
                1.0 - max(rem_to_start_hours - step_h, 0.0) / np.maximum(h_need[act] - step_h, step_h),
                0.0,
                1.0,
            )
            s_arc = np.where(
                h_need[act] > 1.5, np.power(p_arc, cfg.arctic_ramp_exponent), p_arc
            )
            start_t = np.minimum(idx.eco_band[0], np.maximum(cfg.standby_min_k, slow[act]))
            low[act] = np.maximum(low[act], start_t + s_arc * (target_low_comf[act] - start_t))

    if in_precond:
        if recovery > 1.0:
            low = np.minimum(low, temperature + np.maximum((low - temperature) / recovery, 0.0))
            high = np.maximum(high, temperature - np.maximum((temperature - high) / recovery, 0.0))
        state.adaptive_margin_zone_steps += int(np.count_nonzero(eligible_stable))

    return BandDecision(
        low=low,
        high=high,
        control_occupied=False,
        physical_schedule_mode=physical_schedule_mode,
        in_precond=in_precond,
        precond_heat_hours=precond_heat_hours,
        elapsed_hours=elapsed_hours,
        rem_to_start_hours=rem_to_start_hours,
        rem_to_end_hours=rem_to_end_hours,
        next_day_is_workday=next_day_is_workday,
    )
