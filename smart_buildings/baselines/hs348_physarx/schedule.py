"""Layer 3: Phase-Aligned Schedule, Deep Standby, Bayesian Holiday FSM & JIT Pre-Start.

Key improvements in HS348-PhysARX v2:
  - Exact 1-step schedule phase-alignment: the action returned for `obs(t)` executes on
    the simulator step `[t + 5 min, t + 10 min)`.
      * At `obs(05:55)`: enters Mode 1 (`control_occupied=True`, `exec_schedule_mode=True`)
        so `+theta[:, 4]` (5x internal gain jump) and ARX slab guards activate on time for
        `06:00:00` occupancy.
      * At `obs(18:55)`: exits to standby (`control_occupied=False`, `exec_schedule_mode=False`)
        so AHUs shut off cleanly for `19:00:00` when `total_occupancy == 0.0`.
  - Deep standby `[262, 307] K` with zero weekend/night standby heating or cooling waste.
  - Just-In-Time (JIT) back-loaded heating pre-start: stays OFF until `rem_eff <= h_need`,
    ramps with `p^1.6` for `<=1 h` leads (running coils near `308.15 K` for high thermal
    efficiency) and linear `p` up to `7.5 h` ONLY on deep-frozen slabs (`slow < 282 K`
    or `h_air > 1 h`, e.g. `-37 C` Monday recovery).
  - Slab-anchored smoothstep cooling pre-start landing cleanly at `obs(05:50)` with a
    `0.12 K` transition buffer on hot/cold slabs and full `0.08 K` morning guard margin
    during `05:55-06:20`.
  - Delay-safe Bayesian Holiday Confirmation + 30-min hard cap + afternoon-empty lockdown.
"""

from __future__ import annotations

import math

import numpy as np

from .types import (
    AIR_CAPACITY,
    MAX_DISCHARGE_K,
    MAX_RECIRCULATION,
    SUPPLY_AIR_MAX_K,
    WATER_VALVE_CAP_MAX,
    BandDecision,
    DecodedObs,
    HS348PhysARXConfig,
    IndexMaps,
    ObserverState,
    ScheduleState,
)

# Standard simulator arrival Bernoulli rate: 6h window (72 steps), halfway = 36 -> p = 1/36
_ARRIVAL_STAY_EMPTY_PROB = 35.0 / 36.0
_PRECOND_REF_WATER_K = 345.0
_STEP_HOURS = 1.0 / 12.0


def init_schedule_state(cfg: HS348PhysARXConfig) -> ScheduleState:
    """Initialize episode-local occupancy, Bayesian holiday, and vacancy FSM state."""
    return ScheduleState(p_holiday=cfg.holiday_prior)


def compute_exec_schedule_mode(
    dec: DecodedObs,
    idx: IndexMaps,
    cfg: HS348PhysARXConfig,
) -> tuple[bool, bool, bool, int, int]:
    """Compute exact 1-step-ahead execution schedule mode & clock for `t + 5 min`.

    Returns:
        (exec_schedule_mode, is_first_transition_step, is_last_occupied_step,
         exec_hour_int, exec_weekday)
    """
    hour = dec.hour_float
    tol = cfg.clock_tolerance_hours

    raw_rem_start = idx.start_hour - hour
    rem_to_start = 0.0 if abs(raw_rem_start) <= tol else (raw_rem_start % 24.0)
    raw_rem_end = idx.end_hour - hour
    rem_to_end = 0.0 if abs(raw_rem_end) <= tol else (raw_rem_end % 24.0)

    is_last_occupied = bool(dec.comfort_now and 0.0 < rem_to_end <= _STEP_HOURS + tol)
    is_first_transition = bool(
        (not dec.comfort_now) and dec.comfort_soon and 0.0 < rem_to_start <= _STEP_HOURS + tol
    )
    exec_mode = (bool(dec.comfort_now) and not is_last_occupied) or is_first_transition

    exec_hour_raw = hour + _STEP_HOURS
    exec_hour_float = exec_hour_raw % 24.0
    exec_hour_int = int(math.floor(exec_hour_float + 1.0e-6)) % 24
    exec_weekday = (dec.weekday + (1 if exec_hour_raw >= 24.0 - tol else 0)) % 7
    return exec_mode, is_first_transition, is_last_occupied, exec_hour_int, exec_weekday


def _effective_max_flows(zone_max_flows: np.ndarray, idx: IndexMaps) -> np.ndarray:
    """Conservatively scale per-zone max flows when an AHU group exceeds max_air_flow_rate."""
    cap = idx.ahu_max_flow_m3s
    q_eff: np.ndarray | None = None
    for grp in idx.groups:
        if grp.size:
            total = float(np.sum(zone_max_flows[grp]))
            if total > cap:
                if q_eff is None:
                    q_eff = zone_max_flows.copy()
                q_eff[grp] *= cap / total
    return q_eff if q_eff is not None else zone_max_flows


def _one_step_heat_rate(
    t_eval: np.ndarray,
    t_cur: np.ndarray,
    slow: np.ndarray,
    free_drift: np.ndarray,
    outside_zone: np.ndarray,
    q_eff: np.ndarray,
    gain: np.ndarray,
    theta_1: np.ndarray,
    theta_2: np.ndarray,
) -> np.ndarray:
    """Conservative 1-step heating rate [K/step] evaluated at `t_eval` under coil & air caps."""
    d_eval = (
        free_drift
        - theta_1 * np.maximum(t_eval - t_cur, 0.0) * 0.05
        - theta_2 * np.maximum(t_eval - slow, 0.0) * 0.2
    )
    t_sup = np.minimum(
        MAX_RECIRCULATION * t_eval + (1.0 - MAX_RECIRCULATION) * outside_zone,
        SUPPLY_AIR_MAX_K,
    )
    q_w_max = WATER_VALVE_CAP_MAX * np.maximum(_PRECOND_REF_WATER_K - t_sup, 0.0)
    q_heat = np.minimum(
        q_eff,
        q_w_max / (AIR_CAPACITY * np.maximum(MAX_DISCHARGE_K - t_sup, 0.5)),
    )
    g_heat = AIR_CAPACITY * q_heat
    h_heat = np.minimum(g_heat * np.maximum(MAX_DISCHARGE_K - t_sup, 0.0), q_w_max)
    t_next = (t_eval + d_eval + gain * (g_heat * t_sup + h_heat)) / (1.0 + gain * g_heat)
    return np.maximum(t_next - t_eval, 0.03)


def _estimate_precond_hours_per_zone(
    temperature: np.ndarray,
    free_drift: np.ndarray,
    dec: DecodedObs,
    obs_state: ObserverState,
    idx: IndexMaps,
    cfg: HS348PhysARXConfig,
) -> np.ndarray:
    """Estimate per-zone JIT & deep-freeze heating pre-start lead times [hours].

    Uses the harmonic mean of recovery rates at the midpoint and near the comfort floor
    so extreme cold scenarios account for rising envelope & cold-slab losses near 294 K,
    while mild winter slabs (`slow >= arctic_slab_thresh_k`) incur zero premature slab lead.
    """
    l_comf = idx.comfort_band[0]
    gain = np.maximum(obs_state.ref_theta[:, 5], 0.01) * 1.0e-3
    theta_1 = obs_state.ref_theta[:, 1]
    theta_2 = obs_state.ref_theta[:, 2]
    q_eff = _effective_max_flows(dec.zone_max_flows, idx)
    slow = obs_state.slow_temperature if obs_state.slow_temperature is not None else temperature

    t_low = np.minimum(temperature, l_comf)
    t_mid = 0.5 * (t_low + l_comf)
    t_near = np.maximum(t_low, l_comf - 1.0)

    r_mid = _one_step_heat_rate(
        t_mid, temperature, slow, free_drift, dec.outside_zone, q_eff, gain, theta_1, theta_2
    )
    r_near = _one_step_heat_rate(
        t_near, temperature, slow, free_drift, dec.outside_zone, q_eff, gain, theta_1, theta_2
    )
    r_eff = (2.0 * r_mid * r_near) / np.maximum(r_mid + r_near, 1.0e-6)
    h_air = cfg.precond_heat_safety * (np.maximum(l_comf - temperature, 0.0) / r_eff) / 12.0

    # Only genuinely cold slabs (< 282 K) add multi-hour slab warm-up lead
    slab_def = np.maximum(0.0, cfg.arctic_slab_thresh_k - slow)
    h_slab = np.where(slab_def > 0.0, 0.8 + 0.18 * slab_def, 0.0)
    return np.clip(
        np.maximum(h_air, h_slab),
        _STEP_HOURS,
        cfg.precond_max_heat_hours,
    )


def _smoothstep(p: float) -> float:
    return p * p * (3.0 - 2.0 * p)


def compute_target_band(
    state: ScheduleState,
    dec: DecodedObs,
    exec_schedule_mode: bool,
    temperature: np.ndarray,
    free_drift: np.ndarray,
    obs_state: ObserverState,
    idx: IndexMaps,
    cfg: HS348PhysARXConfig,
) -> BandDecision:
    """Update occupancy/holiday FSM and emit execution-aligned target bands [low, high]."""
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

    # Observation-step offsets (used for holiday/vacancy observation timing)
    raw_obs_elapsed = hour - start_h
    obs_elapsed_hours = 0.0 if abs(raw_obs_elapsed) <= tol else (raw_obs_elapsed % 24.0)
    raw_rem_start = start_h - hour
    rem_to_start_hours = 0.0 if abs(raw_rem_start) <= tol else (raw_rem_start % 24.0)
    scheduled_duration = (end_h - start_h) % 24.0

    # Execution-step offsets (at t + 5 min: 05:55 -> 06:00 elapsed=0; 18:55 -> 19:00 rem_end=0)
    exec_hour = (hour + _STEP_HOURS) % 24.0
    raw_exec_elapsed = exec_hour - start_h
    exec_elapsed_hours = 0.0 if abs(raw_exec_elapsed) <= tol else (raw_exec_elapsed % 24.0)
    raw_exec_rem_end = end_h - exec_hour
    exec_rem_to_end_hours = 0.0 if abs(raw_exec_rem_end) <= tol else (raw_exec_rem_end % 24.0)

    horizon = max(float(cfg.precondition_hours), 2.0 * _STEP_HOURS)
    upcoming_wd = wd if hour < start_h else (wd + 1) % 7
    if 0.0 < rem_to_start_hours <= horizon + tol and idx.comfort_soon_idx is not None:
        next_day_is_workday = bool(dec.comfort_soon)
    else:
        next_day_is_workday = upcoming_wd < 5

    # 2. Occupant tracking (immediate unlock whenever any occupant is present)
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

    # 3. Delay-safe Bayesian Holiday Confirmation + 30-min hard cap (strictly obs-time gated)
    if (
        dec.comfort_now
        and dec.num_occupants_valid
        and dec.num_occupants == 0.0
        and not state.seen_occ_today
        and obs_elapsed_hours < scheduled_duration
    ):
        if cfg.enable_bayesian_holiday and obs_elapsed_hours > tol:
            n_pop = max(float(idx.V), state.midday_occ_ema, 0.5 * state.max_occ_seen)
            l_work = _ARRIVAL_STAY_EMPTY_PROB ** n_pop
            denom = state.p_holiday + (1.0 - state.p_holiday) * l_work
            if denom > 0.0:
                state.p_holiday = state.p_holiday / denom

        bayes_ready = (
            cfg.enable_bayesian_holiday
            and state.p_holiday > cfg.holiday_bayes_prob
            and obs_elapsed_hours >= cfg.holiday_min_hours - tol
        )
        hard_cap_ready = obs_elapsed_hours >= cfg.empty_confirmation_hours - tol
        if bayes_ready or hard_cap_ready:
            state.holiday_confirmed = True
            if bayes_ready and not hard_cap_ready:
                state.bayesian_early_relaxed_steps += 1

    # 4. Afternoon-Empty Lockdown (past latest arrival hour 12:xx -> no further arrivals)
    if (
        dec.comfort_now
        and state.seen_occ_today
        and hour >= cfg.afternoon_departure_hour - tol
        and dec.num_occupants_valid
        and dec.num_occupants == 0.0
    ):
        state.afternoon_empty_locked = True

    # 5. Execution-Aligned Schedule Mode vs Control Occupancy
    if exec_schedule_mode and state.holiday_confirmed:
        state.empty_day_relaxed_steps += 1
    if exec_schedule_mode and state.afternoon_empty_locked:
        state.afternoon_locked_steps += 1
    control_occupied = (
        exec_schedule_mode
        and (not state.holiday_confirmed)
        and (not state.afternoon_empty_locked)
    )

    slow = obs_state.slow_temperature if obs_state.slow_temperature is not None else temperature
    err = obs_state.ref_prefit_error
    err_finite = np.isfinite(err)
    eligible_stable = err_finite & (err >= 0.0) & (err <= cfg.stable_error_thresh_k)
    margin = np.where(
        eligible_stable,
        cfg.comfort_margin_k * cfg.stable_margin_fraction,
        cfg.comfort_margin_k,
    )

    # ------------------------------------------------------------------
    # Mode 1: Occupied comfort control (includes obs 05:55 -> exec 06:00,
    #         excludes obs 18:55 -> exec 19:00)
    # ------------------------------------------------------------------
    if control_occupied:
        low = np.full(idx.V, idx.comfort_band[0], dtype=np.float64)
        high = np.full(idx.V, idx.comfort_band[1], dtype=np.float64)
        if bool(np.any(dec.zone_sp_valid)):
            cand_lo = np.maximum(dec.zone_low_sp, idx.comfort_band[0])
            cand_hi = np.minimum(dec.zone_high_sp, idx.comfort_band[1])
            ok = dec.zone_sp_valid & (cand_hi > cand_lo)
            low = np.where(ok, cand_lo, low)
            high = np.where(ok, cand_hi, high)

        # Keep full 0.08 K margin during 05:55-06:20 transition on zones with thermal slab lag
        if 0.0 <= exec_elapsed_hours <= cfg.morning_guard_margin_hours + tol:
            slab_lag = np.abs(slow - temperature) > 1.0
            if bool(np.any(slab_lag)):
                margin = np.where(slab_lag, np.maximum(margin, cfg.comfort_margin_k), margin)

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
        if bool(np.any(collapsed)):
            mid = 0.5 * (low + high)
            low = np.where(collapsed, mid, low)
            high = np.where(collapsed, mid, high)

        state.adaptive_margin_zone_steps += int(np.count_nonzero(eligible_stable))
        return BandDecision(
            low=low,
            high=high,
            control_occupied=True,
            exec_schedule_mode=exec_schedule_mode,
            in_precond=False,
            arctic_active=False,
            any_frozen=False,
            precond_heat_hours=0.0,
            elapsed_hours=exec_elapsed_hours,
            rem_to_start_hours=rem_to_start_hours,
            rem_to_end_hours=exec_rem_to_end_hours,
            next_day_is_workday=next_day_is_workday,
        )

    # ------------------------------------------------------------------
    # Mode 2 & 3: Deep Standby [262, 307] K or JIT Heating / Smoothstep Cooling Pre-Start
    # ------------------------------------------------------------------
    low = np.full(idx.V, cfg.standby_min_k, dtype=np.float64)
    high = np.full(idx.V, cfg.standby_max_k, dtype=np.float64)

    frozen_mask = (
        (temperature < idx.eco_band[0] - 2.0) | (slow < cfg.arctic_slab_thresh_k)
    )
    any_frozen = bool(np.any(frozen_mask))
    in_precond = False
    arctic_active = False
    precond_heat_hours = 0.0

    # Remaining pre-start heating time until obs(05:55) occupied takeover
    # (obs 05:50 -> rem_eff = 1/12 h = 1 final landing step; obs 05:00 -> rem_eff = 11/12 h)
    rem_eff = max(rem_to_start_hours - _STEP_HOURS, 0.0)
    in_std_window = bool(
        dec.comfort_soon and _STEP_HOURS + tol < rem_to_start_hours <= horizon + tol
    )

    h_need: np.ndarray | None = None
    if next_day_is_workday and (
        in_std_window
        or (
            any_frozen
            and _STEP_HOURS + tol < rem_to_start_hours <= cfg.precond_max_heat_hours + 1.5 + tol
        )
    ):
        h_need = _estimate_precond_hours_per_zone(
            temperature, free_drift, dec, obs_state, idx, cfg
        )
        if any_frozen:
            precond_heat_hours = float(np.max(h_need[frozen_mask]))
        elif in_std_window:
            precond_heat_hours = float(np.max(h_need))

    target_low_comf = (
        idx.comfort_band[0]
        + margin
        + np.where(slow < idx.comfort_band[0] - 1.0, cfg.heat_landing_buffer_k, 0.0)
    )
    target_high_comf = (
        idx.comfort_band[1]
        - margin
        - np.where(slow > idx.comfort_band[1] + 1.0, cfg.cool_landing_buffer_k, 0.0)
    )

    if in_std_window:
        # 1. Slab-anchored Smoothstep Cooling Pre-Start (lands at obs 05:50)
        in_precond = True
        span_c = max(horizon - 2.0 * _STEP_HOURS, _STEP_HOURS)
        p_cool = float(
            np.clip(1.0 - max(rem_to_start_hours - 2.0 * _STEP_HOURS, 0.0) / span_c, 0.0, 1.0)
        )
        s_cool = _smoothstep(p_cool)
        start_hi = np.maximum(idx.eco_band[1], np.minimum(cfg.standby_max_k, slow))
        high = start_hi - s_cool * (start_hi - target_high_comf)
        state.startup_shape_steps += 1

        # 2. Per-zone Just-In-Time (JIT) Back-Loaded Heating Pre-Start
        # Zones stay OFF (standby_min_k) until rem_eff <= h_need_i, then ramp at high T_dis.
        if h_need is not None:
            act_h = rem_eff <= h_need + tol
            if bool(np.any(act_h)):
                h_act = h_need[act_h]
                is_arc = h_act > horizon + tol
                if bool(np.any(is_arc)):
                    arctic_active = True
                p_h = np.clip(
                    1.0 - max(rem_eff - _STEP_HOURS, 0.0) / np.maximum(h_act, _STEP_HOURS),
                    0.0,
                    1.0,
                )
                s_h = np.where(
                    is_arc,
                    np.power(p_h, cfg.arctic_ramp_exponent),
                    np.power(p_h, cfg.jit_heat_ramp_exponent),
                )
                start_lo = np.where(
                    is_arc,
                    np.minimum(
                        temperature[act_h], np.maximum(cfg.standby_min_k, slow[act_h])
                    ),
                    np.clip(temperature[act_h], cfg.standby_min_k, target_low_comf[act_h]),
                )
                low[act_h] = np.maximum(
                    low[act_h], start_lo + s_h * (target_low_comf[act_h] - start_lo)
                )
    elif (
        h_need is not None
        and any_frozen
        and horizon + tol < rem_to_start_hours <= cfg.precond_max_heat_hours + tol
    ):
        # Extended deep-freeze Arctic recovery (only on genuinely frozen zones; warm zones stay OFF)
        act = frozen_mask & (h_need > horizon + tol) & (rem_eff <= h_need + tol)
        if bool(np.any(act)):
            in_precond = True
            arctic_active = True
            state.arctic_precond_steps += 1
            h_act = h_need[act]
            p_arc = np.clip(
                1.0 - max(rem_eff - _STEP_HOURS, 0.0) / np.maximum(h_act, _STEP_HOURS),
                0.0,
                1.0,
            )
            s_arc = np.power(p_arc, cfg.arctic_ramp_exponent)
            start_lo = np.minimum(temperature[act], np.maximum(cfg.standby_min_k, slow[act]))
            low[act] = np.maximum(
                low[act], start_lo + s_arc * (target_low_comf[act] - start_lo)
            )

    if in_precond:
        collapsed = low > high
        if bool(np.any(collapsed)):
            mid = 0.5 * (low + high)
            low = np.where(collapsed, mid, low)
            high = np.where(collapsed, mid, high)
        state.adaptive_margin_zone_steps += int(np.count_nonzero(eligible_stable))

    return BandDecision(
        low=low,
        high=high,
        control_occupied=False,
        exec_schedule_mode=exec_schedule_mode,
        in_precond=in_precond,
        arctic_active=arctic_active,
        any_frozen=any_frozen,
        precond_heat_hours=precond_heat_hours,
        elapsed_hours=exec_elapsed_hours,
        rem_to_start_hours=rem_to_start_hours,
        rem_to_end_hours=exec_rem_to_end_hours,
        next_day_is_workday=next_day_is_workday,
    )
