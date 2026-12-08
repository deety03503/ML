"""Layer 3: Adaptive Comfort Band, Delay-Safe Bayesian Holiday FSM & Pre-Conditioning.

Foundation from `hot-storage348`:
  - Base `0.08 K` comfort margin, halved to `0.04 K` for stable zones (`ref_err <= 0.01 K`).
  - Causal forecast error reserve `min(clip(0.5*(err - 0.08), 0, 0.25), 0.25*span)`.
  - Empty-day relaxation with `30 min` hard cap, `1e-6 h` clock tolerance, and strict
    preservation of `physical_schedule_mode` for observer drift & history.
  - Smoothstep 1-hour pre-start ramp and fast `recovery_steps = 1.0`.

Verified upgrades from `physarx_hs`:
  - Delay-safe Bayesian Holiday Confirmation (confirms after `15-25 min` on medium/large
    buildings while skipping `elapsed == 0` so a 1-step-delayed `05:55` reading is not
    over-counted; immediately unlocks whenever `num_occupants > 0`).
  - Afternoon-Empty Lockdown once `seen_occ_today` and `num_occupants == 0` after 13:00.
  - 1-step-aligned Smoothstep so `05:55` lands `T(06:00)` cleanly inside the comfort band.
  - Slab-anchored Smoothstep Cooling Pre-Start eliminating the `05:00` 9 K step fan^3 spike.
  - Per-zone slab-aware Arctic pre-heating using a conservative 2-point harmonic recovery
    rate (`r_mid`, `r_near_band`), activating ONLY on genuinely frozen zones while warm
    interior zones stay OFF until `05:00`.
  - Deliberately excludes negative-EV mechanical TOU pre-cooling (~3% discount < envelope loss).
"""

from __future__ import annotations

import numpy as np

from .types import (
    AIR_CAPACITY,
    MAX_DISCHARGE_K,
    MAX_RECIRCULATION,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
    WATER_VALVE_CAP_MAX,
    BandDecision,
    BuildingProfile,
    ClimateProfile,
    ClimateState,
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
    climate: ClimateProfile,
    building: BuildingProfile,
    cfg: HS348PhysARXConfig,
) -> np.ndarray:
    """Estimate per-zone slab-aware heating preconditioning lead times [hours].

    Uses the harmonic mean of recovery rates at the midpoint and near the comfort floor
    so extreme cold scenarios account for rising envelope & cold-slab losses near 294 K.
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
    # Harmonic mean captures the true integral int dT / r(T) when r(T) slows near l_comf
    r_eff = (2.0 * r_mid * r_near) / np.maximum(r_mid + r_near, 1.0e-6)
    scale = building.precond_safety_scale
    h_air = scale * cfg.arctic_safety_factor * (np.maximum(l_comf - temperature, 0.0) / r_eff) / 12.0

    slab_def = np.maximum(0.0, idx.eco_band[0] - slow)
    h_slab = np.where(slab_def > 2.5, scale * (1.0 + 0.25 * slab_def), 0.0)
    return np.clip(
        np.maximum(h_air, h_slab),
        cfg.precond_min_hours,
        climate.precond_max_heat_hours,
    )


def _estimate_precond_cool_hours_per_zone(
    temperature: np.ndarray,
    free_drift: np.ndarray,
    dec: DecodedObs,
    obs_state: ObserverState,
    idx: IndexMaps,
    climate: ClimateProfile,
    building: BuildingProfile,
    cfg: HS348PhysARXConfig,
) -> np.ndarray:
    """Estimate per-zone gentle low-fan^3 cooling preconditioning lead times [hours]."""
    h_comf = idx.comfort_band[1]
    gain = np.maximum(obs_state.ref_theta[:, 5], 0.01) * 1.0e-3
    theta_1 = obs_state.ref_theta[:, 1]
    theta_2 = obs_state.ref_theta[:, 2]
    q_gentle = cfg.extreme_heat_precond_flow_frac * _effective_max_flows(dec.zone_max_flows, idx)
    slow = obs_state.slow_temperature if obs_state.slow_temperature is not None else temperature

    t_mid = 0.5 * (np.maximum(temperature, h_comf) + h_comf)
    d_mid = (
        free_drift
        + theta_1 * np.maximum(temperature - t_mid, 0.0) * 0.05
        + theta_2 * np.maximum(slow - t_mid, 0.0) * 0.2
    )
    g_cool = AIR_CAPACITY * q_gentle
    t_next = (t_mid + d_mid + gain * g_cool * SUPPLY_AIR_MIN_K) / (1.0 + gain * g_cool)
    r_cool = np.maximum(t_mid - t_next, 0.06)
    scale = building.precond_safety_scale
    h_air = scale * 1.25 * (np.maximum(temperature - h_comf, 0.0) / r_cool) / 12.0
    slab_ex = np.maximum(0.0, slow - idx.eco_band[1])
    h_slab = np.where(slab_ex > 2.5, scale * (1.0 + 0.15 * slab_ex), 0.0)
    return np.clip(
        np.maximum(h_air, h_slab),
        cfg.precondition_hours,
        climate.precond_max_cool_hours,
    )


def _smoothstep(p: float) -> float:
    return p * p * (3.0 - 2.0 * p)


def compute_target_band(
    state: ScheduleState,
    climate_state: ClimateState,
    climate: ClimateProfile,
    building: BuildingProfile,
    dec: DecodedObs,
    temperature: np.ndarray,
    free_drift: np.ndarray,
    obs_state: ObserverState,
    idx: IndexMaps,
    cfg: HS348PhysARXConfig,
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

    # Clock-tolerance-safe schedule offsets (preserves VacancyBoundaryTolerancePolicy)
    raw_elapsed = hour - start_h
    elapsed_hours = 0.0 if abs(raw_elapsed) <= tol else (raw_elapsed % 24.0)
    raw_rem_start = start_h - hour
    rem_to_start_hours = 0.0 if abs(raw_rem_start) <= tol else (raw_rem_start % 24.0)
    raw_rem_end = end_h - hour
    rem_to_end_hours = 0.0 if abs(raw_rem_end) <= tol else (raw_rem_end % 24.0)
    scheduled_duration = (end_h - start_h) % 24.0

    horizon = max(float(cfg.precondition_hours), _STEP_HOURS)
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

    # 3. Delay-safe Bayesian Holiday Confirmation + hot-storage348 30-min hard cap
    if (
        dec.comfort_now
        and dec.num_occupants_valid
        and dec.num_occupants == 0.0
        and not state.seen_occ_today
        and elapsed_hours < scheduled_duration
    ):
        if cfg.enable_bayesian_holiday and elapsed_hours > tol:
            # Skip exact start_hour step so a potentially 1-step-delayed pre-start 0 is excluded
            n_pop = max(float(idx.V), state.midday_occ_ema, 0.5 * state.max_occ_seen)
            l_work = _ARRIVAL_STAY_EMPTY_PROB ** n_pop
            denom = state.p_holiday + (1.0 - state.p_holiday) * l_work
            if denom > 0.0:
                state.p_holiday = state.p_holiday / denom

        bayes_ready = (
            cfg.enable_bayesian_holiday
            and state.p_holiday > cfg.holiday_bayes_prob
            and elapsed_hours >= cfg.holiday_min_hours - tol
        )
        hard_cap_ready = elapsed_hours >= cfg.empty_confirmation_hours - tol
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

    # 5. Physical Schedule Mode Invariant vs Control Occupancy
    # Internal heat gains follow comfort_now, never num_occupants.
    physical_schedule_mode = bool(dec.comfort_now)
    if physical_schedule_mode and state.holiday_confirmed:
        state.empty_day_relaxed_steps += 1
    if physical_schedule_mode and state.afternoon_empty_locked:
        state.afternoon_locked_steps += 1
    control_occupied = (
        physical_schedule_mode
        and (not state.holiday_confirmed)
        and (not state.afternoon_empty_locked)
    )

    # Adaptive per-zone comfort margin (0.04 K stable; leaky facades get small non-stable guard)
    err = obs_state.ref_prefit_error
    err_finite = np.isfinite(err)
    eligible_stable = err_finite & (err >= 0.0) & (err <= cfg.stable_error_thresh_k)
    margin = np.where(
        eligible_stable,
        cfg.comfort_margin_k * cfg.stable_margin_fraction,
        cfg.comfort_margin_k + building.leaky_margin_boost_k,
    )
    recovery = max(1.0, float(cfg.recovery_steps))

    # ------------------------------------------------------------------
    # Mode 1: Occupied comfort control (exact lean boundary tracking)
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

        # High-DTR Zero-Chiller Free-Economizer Morning Flush (Denver / Phoenix warm mornings)
        # Strictly gated on verified hot afternoon ahead, large diurnal swing, cool OAT
        # (free cooling without chiller), and ample margin above heating floor (zero reheat).
        if (
            cfg.enable_free_econ_flush
            and wd < 5
            and climate.s_dtr >= cfg.econ_flush_min_s_dtr
            and climate.daily_max_est_k > idx.comfort_band[1] + cfg.econ_flush_hot_afternoon_margin_k
            and cfg.econ_flush_start_hour - tol <= hour < cfg.econ_flush_end_hour - tol
        ):
            span_e = max(cfg.econ_flush_end_hour - cfg.econ_flush_start_hour, 0.25)
            p_econ = float(np.clip((hour - cfg.econ_flush_start_hour) / span_e, 0.0, 1.0))
            econ_drop = (
                p_econ
                * climate.s_dtr
                * building.econ_flush_scale
                * cfg.econ_flush_max_depth_k
            )
            if econ_drop > 0.05:
                flushed_any = False
                for a_i, grp in enumerate(idx.groups):
                    if grp.size == 0:
                        continue
                    oat_a = float(dec.outside_ahu[a_i])
                    t_grp = temperature[grp]
                    lo_grp = low[grp]
                    if (
                        idx.comfort_band[0] - 2.0 <= oat_a < float(np.min(t_grp)) - 2.0
                        and float(np.min(t_grp - lo_grp)) > 1.2
                        and float(np.mean(free_drift[grp])) > 0.03
                        and float(np.max(t_grp - high[grp])) > -1.0
                    ):
                        hi_grp = np.maximum(lo_grp + 1.2, high[grp] - econ_drop)
                        high[grp] = np.minimum(high[grp], hi_grp)
                        flushed_any = True
                if flushed_any:
                    climate_state.econ_flush_steps += 1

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
            arctic_active=False,
            any_frozen=False,
            precond_heat_hours=0.0,
            elapsed_hours=elapsed_hours,
            rem_to_start_hours=rem_to_start_hours,
            rem_to_end_hours=rem_to_end_hours,
            next_day_is_workday=next_day_is_workday,
        )

    # ------------------------------------------------------------------
    # Mode 2 & 3: Climate-Adapted Standby or Smoothstep / Arctic / Desert Pre-Conditioning
    # ------------------------------------------------------------------
    standby_min_eff = float(
        np.clip(
            climate.standby_min_k + building.standby_min_shift_k,
            266.0,
            idx.eco_band[0] - 2.0,
        )
    )
    standby_max_eff = float(
        np.clip(
            climate.standby_max_k + building.standby_max_shift_k,
            idx.eco_band[1] + 2.0,
            cfg.standby_max_k,
        )
    )
    low = np.full(idx.V, standby_min_eff, dtype=np.float64)
    high = np.full(idx.V, standby_max_eff, dtype=np.float64)
    slow = obs_state.slow_temperature if obs_state.slow_temperature is not None else temperature
    frozen_mask = (
        (temperature < idx.eco_band[0] - cfg.arctic_zone_margin_k)
        | (slow < idx.eco_band[0] - cfg.arctic_slab_margin_k)
    )
    any_frozen = bool(np.any(frozen_mask))
    heat_soaked_mask = (
        (temperature > idx.eco_band[1] + cfg.extreme_heat_zone_margin_k)
        | (slow > idx.eco_band[1] + cfg.extreme_heat_zone_margin_k)
    )
    any_heat_soaked = bool(np.any(heat_soaked_mask))
    in_precond = False
    arctic_active = False
    precond_heat_hours = 0.0

    # Pre-compute Arctic lead time slightly early if needed for Layer 5 tank pre-warm
    h_need: np.ndarray | None = None
    if (
        cfg.enable_arctic_precond
        and next_day_is_workday
        and any_frozen
        and 0.0 < rem_to_start_hours <= climate.precond_max_heat_hours + 1.5 + tol
    ):
        h_need = _estimate_precond_hours_per_zone(
            temperature, free_drift, dec, obs_state, idx, climate, building, cfg
        )
        precond_heat_hours = max(horizon, float(np.max(h_need[frozen_mask])))

    # Pre-compute Desert/Extreme-Heat gentle cooling lead time for heat-soaked zones
    h_cool: np.ndarray | None = None
    if (
        cfg.enable_extreme_heat_precond
        and climate.s_hot > 0.25
        and climate.precond_max_cool_hours > horizon + tol
        and next_day_is_workday
        and any_heat_soaked
        and 0.0 < rem_to_start_hours <= climate.precond_max_cool_hours + tol
    ):
        h_cool = _estimate_precond_cool_hours_per_zone(
            temperature, free_drift, dec, obs_state, idx, climate, building, cfg
        )

    if dec.comfort_soon and 0.0 < rem_to_start_hours <= horizon + tol:
        # Standard 1-hour pre-start window (never fires on weekends/confirmed non-comfort days)
        in_precond = True
        precond_heat_hours = max(precond_heat_hours, horizon)
        if cfg.use_step_aligned_smoothstep and horizon > _STEP_HOURS + tol:
            p = float(
                np.clip(
                    1.0 - max(rem_to_start_hours - _STEP_HOURS, 0.0) / (horizon - _STEP_HOURS),
                    0.0,
                    1.0,
                )
            )
        else:
            p = float(np.clip(1.0 - rem_to_start_hours / horizon, 0.0, 1.0))
        s = _smoothstep(p)
        target_low_comf = idx.comfort_band[0] + margin
        target_high_comf = idx.comfort_band[1] - margin

        low = idx.eco_band[0] + s * (target_low_comf - idx.eco_band[0])
        if cfg.enable_smooth_cooling_prestart:
            # Anchor cooling ramp at slab temperature to eliminate the 05:00 fan^3 spike
            start_hi = np.maximum(idx.eco_band[1], np.minimum(standby_max_eff, slow))
            high = start_hi - s * (start_hi - target_high_comf)
        else:
            high = idx.eco_band[1] + p * (idx.comfort_band[1] - idx.eco_band[1]) - margin
        state.startup_shape_steps += 1

        if h_need is not None:
            ext_z = frozen_mask & (h_need > horizon)
            if bool(np.any(ext_z)):
                arctic_active = True
                p_arc = np.clip(
                    1.0
                    - max(rem_to_start_hours - _STEP_HOURS, 0.0)
                    / np.maximum(h_need[ext_z] - _STEP_HOURS, _STEP_HOURS),
                    0.0,
                    1.0,
                )
                s_arc = np.where(
                    h_need[ext_z] > 1.5,
                    np.power(p_arc, climate.arctic_ramp_exponent),
                    p_arc,
                )
                start_t = np.minimum(idx.eco_band[0], np.maximum(standby_min_eff, slow[ext_z]))
                low[ext_z] = np.maximum(
                    low[ext_z], start_t + s_arc * (target_low_comf[ext_z] - start_t)
                )

        if h_cool is not None:
            ext_c = heat_soaked_mask & (h_cool > horizon)
            if bool(np.any(ext_c)):
                p_c = np.clip(
                    1.0
                    - max(rem_to_start_hours - _STEP_HOURS, 0.0)
                    / np.maximum(h_cool[ext_c] - _STEP_HOURS, _STEP_HOURS),
                    0.0,
                    1.0,
                )
                s_c = p_c * p_c * (3.0 - 2.0 * p_c)
                start_hi_c = np.maximum(idx.eco_band[1], np.minimum(standby_max_eff, slow[ext_c]))
                high[ext_c] = np.minimum(
                    high[ext_c], start_hi_c - s_c * (start_hi_c - target_high_comf[ext_c])
                )
    else:
        if (
            h_need is not None
            and horizon + tol < rem_to_start_hours <= climate.precond_max_heat_hours + tol
        ):
            # Per-zone Arctic deep-freeze pre-heating (warm zones stay OFF until start_h - horizon)
            act = frozen_mask & (h_need > horizon) & (rem_to_start_hours <= h_need + tol)
            if bool(np.any(act)):
                in_precond = True
                arctic_active = True
                state.arctic_precond_steps += 1
                target_low_comf = idx.comfort_band[0] + margin
                p_arc = np.clip(
                    1.0
                    - max(rem_to_start_hours - _STEP_HOURS, 0.0)
                    / np.maximum(h_need[act] - _STEP_HOURS, _STEP_HOURS),
                    0.0,
                    1.0,
                )
                s_arc = np.where(
                    h_need[act] > 1.5,
                    np.power(p_arc, climate.arctic_ramp_exponent),
                    p_arc,
                )
                start_t = np.minimum(idx.eco_band[0], np.maximum(standby_min_eff, slow[act]))
                low[act] = np.maximum(
                    low[act], start_t + s_arc * (target_low_comf[act] - start_t)
                )

        if (
            h_cool is not None
            and horizon + tol < rem_to_start_hours <= climate.precond_max_cool_hours + tol
        ):
            # Per-zone Desert extreme-heat gentle pre-cooling (cool zones stay OFF until 05:00)
            act_c = heat_soaked_mask & (h_cool > horizon) & (rem_to_start_hours <= h_cool + tol)
            if bool(np.any(act_c)):
                in_precond = True
                climate_state.extreme_heat_precond_steps += 1
                target_high_comf = idx.comfort_band[1] - margin
                p_c = np.clip(
                    1.0
                    - max(rem_to_start_hours - _STEP_HOURS, 0.0)
                    / np.maximum(h_cool[act_c] - _STEP_HOURS, _STEP_HOURS),
                    0.0,
                    1.0,
                )
                s_c = p_c * p_c * (3.0 - 2.0 * p_c)
                start_hi_c = np.maximum(idx.eco_band[1], np.minimum(standby_max_eff, slow[act_c]))
                high[act_c] = np.minimum(
                    high[act_c], start_hi_c - s_c * (start_hi_c - target_high_comf[act_c])
                )

    if in_precond:
        collapsed = low > high
        if bool(np.any(collapsed)):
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
        control_occupied=False,
        physical_schedule_mode=physical_schedule_mode,
        in_precond=in_precond,
        arctic_active=arctic_active,
        any_frozen=any_frozen,
        precond_heat_hours=precond_heat_hours,
        elapsed_hours=elapsed_hours,
        rem_to_start_hours=rem_to_start_hours,
        rem_to_end_hours=rem_to_end_hours,
        next_day_is_workday=next_day_is_workday,
    )
