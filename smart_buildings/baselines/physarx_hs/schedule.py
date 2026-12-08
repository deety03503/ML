"""Layer 3: Occupancy/Holiday/Vacancy FSM, Adaptive Margin & Physics-Adaptive Pre-Conditioning."""

from __future__ import annotations

import numpy as np

from .types import (
    AHU_MAX_FLOW_M3S,
    AIR_CAPACITY,
    MAX_DISCHARGE_K,
    MAX_RECIRCULATION,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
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


def _estimate_precond_hours(
    temperature: np.ndarray,
    free_drift: np.ndarray,
    dec: DecodedObs,
    obs_state: ObserverState,
    idx: IndexMaps,
    cfg: PhysARXHSConfig,
) -> tuple[float, float]:
    """Estimate physics-adaptive heating and cooling preconditioning durations [hours]."""
    l_comf, u_comf = idx.comfort_band
    gain = np.maximum(obs_state.ref_theta[:, 5], 0.01) / 1000.0
    q_eff = _effective_max_flows(dec.zone_max_flows, idx)

    # Conservative heating rate across [T -> L_comf] accounting for envelope + cold floor slab sink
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
    t_next_heat = (t_mid_heat + d_mid_heat + gain * (g_heat * t_sup_heat + h_heat)) / (1.0 + gain * g_heat)
    r_heat = np.maximum(t_next_heat - t_mid_heat, 0.04)
    n_heat = np.maximum(l_comf - temperature, 0.0) / r_heat
    h_air_heat = 1.25 * float(np.max(n_heat)) / 12.0
    slab_deficit = max(0.0, idx.eco_band[0] - float(np.min(slow)))
    h_slab_heat = (1.0 + 0.22 * slab_deficit) if slab_deficit > 2.0 else 0.0
    h_pre_heat = float(
        np.clip(
            max(h_air_heat, h_slab_heat),
            cfg.precond_min_hours,
            cfg.precond_max_heat_hours,
        )
    )
    cold_building = bool(
        np.any(temperature < idx.eco_band[0] + 1.0) or np.any(slow < l_comf)
    )
    if dec.comfort_soon and cold_building:
        h_pre_heat = max(h_pre_heat, 1.0)

    # Conservative cooling rate across the ramp [T -> U_comf] at T_sup = 285 K
    t_mid_cool = 0.5 * (np.maximum(temperature, u_comf) + u_comf)
    g_cool = AIR_CAPACITY * q_eff
    t_next_cool = (t_mid_cool + free_drift + gain * g_cool * SUPPLY_AIR_MIN_K) / (1.0 + gain * g_cool)
    r_cool = np.maximum(t_mid_cool - t_next_cool, 0.05)
    n_cool = np.maximum(temperature - u_comf, 0.0) / r_cool
    h_pre_cool = float(
        np.clip(
            1.25 * float(np.max(n_cool)) / 12.0,
            cfg.precond_min_hours,
            cfg.precond_max_cool_hours,
        )
    )
    return h_pre_heat, h_pre_cool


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
                state.midday_occ_ema = (1.0 - alpha_ema) * state.midday_occ_ema + alpha_ema * dec.num_occupants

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
    control_occupied = physical_schedule_mode and (not state.holiday_confirmed) and (not state.afternoon_empty_locked)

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
    # Mode 1: Occupied comfort control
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
    # Mode 2 & 3: Deep Standby [262, 307] K or Slab-Aware Pre-Conditioning
    # ------------------------------------------------------------------
    low = np.full(idx.V, cfg.standby_min_k, dtype=np.float64)
    high = np.full(idx.V, cfg.standby_max_k, dtype=np.float64)
    slow = obs_state.slow_temperature if obs_state.slow_temperature is not None else temperature
    deep_freeze = (float(np.min(temperature)) < idx.eco_band[0] - 2.0) or (
        float(np.min(slow)) < idx.eco_band[0] - 3.0
    )
    step_h = 1.0 / 12.0

    if dec.comfort_soon and 0.0 < rem_to_start_hours <= 1.0 + tol:
        # Inside simulator's exact 1-hour pre-start window (never fires on holidays/weekends).
        # Align Smoothstep by 1 step (5 min) so the 05:55 action lands T(06:00) cleanly inside band.
        in_precond = True
        precond_heat_hours = 1.0
        p = float(np.clip(1.0 - max(rem_to_start_hours - step_h, 0.0) / (1.0 - step_h), 0.0, 1.0))
        s = _smoothstep(p)
        target_low_comf = idx.comfort_band[0] + margin
        target_high_comf = idx.comfort_band[1] - margin
        low = idx.eco_band[0] + s * (target_low_comf - idx.eco_band[0])
        high = idx.eco_band[1] - s * (idx.eco_band[1] - target_high_comf)
        if deep_freeze:
            h_pre_heat, _ = _estimate_precond_hours(
                temperature, free_drift, dec, obs_state, idx, cfg
            )
            precond_heat_hours = max(1.0, h_pre_heat)
            if h_pre_heat > 1.0:
                p_arc = float(
                    np.clip(
                        1.0 - max(rem_to_start_hours - step_h, 0.0) / max(h_pre_heat - step_h, step_h),
                        0.0,
                        1.0,
                    )
                )
                start_t = min(idx.eco_band[0], max(cfg.standby_min_k, float(np.percentile(temperature, 10))))
                low = np.maximum(low, start_t + p_arc * (target_low_comf - start_t))
    elif (
        next_day_is_workday
        and 1.0 + tol < rem_to_start_hours <= cfg.precond_max_heat_hours + tol
        and deep_freeze
    ):
        # Slab-aware Arctic deep-freeze pre-heating (starts up to 3.5 h before 06:00)
        h_pre_heat, _ = _estimate_precond_hours(
            temperature, free_drift, dec, obs_state, idx, cfg
        )
        precond_heat_hours = h_pre_heat
        if h_pre_heat > 1.0 and rem_to_start_hours <= h_pre_heat + tol:
            target_low_comf = idx.comfort_band[0] + margin
            cold_z = temperature < target_low_comf
            if np.any(cold_z):
                in_precond = True
                p_arc = float(
                    np.clip(
                        1.0 - max(rem_to_start_hours - step_h, 0.0) / max(h_pre_heat - step_h, step_h),
                        0.0,
                        1.0,
                    )
                )
                start_t = min(idx.eco_band[0], max(cfg.standby_min_k, float(np.percentile(temperature, 10))))
                ramp_arc = start_t + p_arc * (target_low_comf - start_t)
                low[cold_z] = np.maximum(low[cold_z], ramp_arc[cold_z])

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
