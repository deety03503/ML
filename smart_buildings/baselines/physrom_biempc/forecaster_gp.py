"""Periodic state-space weather prediction and phase-aligned occupancy forecasts."""

from __future__ import annotations

import math

import numpy as np

from .types import (
    DT_SEC,
    DecodedObs,
    Forecast24hBundle,
    GPWeatherState,
    IndexMaps,
    OccupancyBayesState,
    PhysROMConfig,
)

_ACI_HORIZONS = np.asarray([3, 6, 12, 24, 48, 96, 192, 288], dtype=np.int32)
_OBS_VEC = np.asarray([1.0, 1.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)
_ROLLOUT_CACHE: dict[
    tuple[int, float, float],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
] = {}


def _transition_matrix(dt: float, lengthscale: float) -> tuple[np.ndarray, np.ndarray]:
    decay = 1.0 / max(lengthscale, 1.0)
    scaled = decay * dt
    exponential = math.exp(-scaled)
    transition = np.zeros((6, 6), dtype=np.float64)
    transition[0, 0] = 1.0
    transition[1, 1] = exponential
    for offset, period in ((2, 86400.0), (4, 43200.0)):
        angle = 2.0 * math.pi * dt / period
        transition[offset : offset + 2, offset : offset + 2] = np.asarray(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
        )
    return transition, np.asarray([decay, scaled], dtype=np.float64)


def _process_noise_components(
    dt: float, lengthscale: float, amp: float
) -> tuple[np.ndarray, np.ndarray]:
    decay = 1.0 / max(lengthscale, 1.0)
    attenuation = math.exp(-2.0 * decay * dt)
    factor = max(1.0 - attenuation, 1.0e-8)
    q_inf = np.zeros((6, 6), dtype=np.float64)
    q_const = np.zeros((6, 6), dtype=np.float64)
    q_inf[0, 0] = 4.0e-4
    q_inf[1, 1] = 0.25 * amp * amp * factor
    q_inf[2, 2] = q_inf[3, 3] = 2.0e-4
    q_inf[4, 4] = q_inf[5, 5] = 3.0e-4
    return q_inf, q_const


def _process_noise(
    dt: float, lengthscale: float, amp: float, inflation: float
) -> np.ndarray:
    q_inf, q_const = _process_noise_components(dt, lengthscale, amp)
    return q_inf * inflation + q_const


def _observation_vector() -> np.ndarray:
    return _OBS_VEC.copy()


def _cached_rollout_operators(
    horizon: int, lengthscale: float, amp: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = (int(horizon), float(lengthscale), float(amp))
    cached = _ROLLOUT_CACHE.get(key)
    if cached is not None:
        return cached
    transition, _ = _transition_matrix(DT_SEC, lengthscale)
    q_inf, q_const = _process_noise_components(DT_SEC, lengthscale, amp)
    h_prev_list = np.empty((horizon, 6), dtype=np.float64)
    h_powers = np.empty((horizon, 6), dtype=np.float64)
    curr_h = _OBS_VEC.copy()
    for step in range(horizon):
        h_prev_list[step] = curr_h
        curr_h = transition.T @ curr_h
        h_powers[step] = curr_h
    step_inf = np.einsum("ki,ij,kj->k", h_prev_list, q_inf, h_prev_list)
    step_const = np.einsum("ki,ij,kj->k", h_prev_list, q_const, h_prev_list)
    v_inf_cumsum = np.cumsum(step_inf)
    v_const_cumsum = np.cumsum(step_const)
    result = (transition, q_inf, q_const, h_powers, v_inf_cumsum, v_const_cumsum)
    if len(_ROLLOUT_CACHE) > 16:
        _ROLLOUT_CACHE.clear()
    _ROLLOUT_CACHE[key] = result
    return result


def init_gp_weather_state(
    t_out_0: float, sec_of_day_0: float, cfg: PhysROMConfig
) -> GPWeatherState:
    angle_day = 2.0 * math.pi * (sec_of_day_0 / 86400.0 - cfg.gp_peak_hour / 24.0)
    angle_half = 2.0 * math.pi * (sec_of_day_0 / 43200.0 - cfg.gp_peak_hour / 12.0)
    day_amp = cfg.gp_prior_amp_k
    half_amp = 0.25 * cfg.gp_prior_amp_k
    day_pair = day_amp * np.asarray([math.cos(angle_day), math.sin(angle_day)])
    half_pair = half_amp * np.asarray([math.cos(angle_half), math.sin(angle_half)])
    level = float(t_out_0) - day_pair[0] - half_pair[0]
    state = np.asarray([level, 0.0, *day_pair, *half_pair], dtype=np.float64)
    covariance = np.diag([4.0, 9.0, 4.0, 4.0, 2.0, 2.0])
    return GPWeatherState(s_gp=state, P_gp=covariance)


def init_occupancy_bayes_state() -> OccupancyBayesState:
    return OccupancyBayesState()


def _update_aci_and_adaptive_q(
    step_count: int,
    observation: float,
    state: GPWeatherState,
    cfg: PhysROMConfig,
) -> float:
    remaining: list[tuple[int, float, float, float]] = []
    one_hour_errors: list[float] = []
    for target_step, prediction, sigma, knot in state.pred_fifo:
        if target_step > step_count:
            remaining.append((target_step, prediction, sigma, knot))
            continue
        error = abs(observation - prediction)
        horizon_index = int(knot)
        threshold = 1.2815515655 * max(sigma, 0.05) * state.aci_scale[horizon_index]
        covered = float(error <= threshold)
        state.aci_scale[horizon_index] = float(
            np.clip(
                state.aci_scale[horizon_index]
                + cfg.aci_gamma * ((1.0 - cfg.aci_target_alpha) - covered),
                0.5,
                4.0,
            )
        )
        if horizon_index == 2:
            one_hour_errors.append(error)
    state.pred_fifo = remaining
    if one_hour_errors:
        error = float(np.mean(one_hour_errors))
        state.err_1h_ema = 0.85 * state.err_1h_ema + 0.15 * error
        return error
    return state.err_1h_ema


def _update_occupancy(
    dec: DecodedObs,
    idx: IndexMaps,
    state: OccupancyBayesState,
    cfg: PhysROMConfig,
) -> tuple[bool, bool]:
    minute_of_day = dec.hour * 60 + dec.minute
    if (
        state.last_weekday < 0
        or dec.weekday != state.last_weekday
        or minute_of_day < state.last_minute_of_day
    ):
        state.last_weekday = dec.weekday
        state.last_minute_of_day = -1
        state.seen_occ_today = False
        state.zero_occ_steps_in_arrival = 0
        state.afternoon_empty_locked = False
        state.p_holiday = 0.04
        state.holiday_active_today = False
    if dec.num_occupants > 0.0:
        state.seen_occ_today = True
        state.max_occ_seen = max(state.max_occ_seen, dec.num_occupants)
        state.prev_n_occ = dec.num_occupants
        if 10 <= dec.hour <= 15:
            state.midday_occ_ema = (
                dec.num_occupants
                if state.midday_samples == 0
                else 0.9 * state.midday_occ_ema + 0.1 * dec.num_occupants
            )
            state.midday_samples += 1
        state.zero_occ_steps_in_arrival = 0
        if not state.holiday_active_today:
            state.p_holiday = 0.0
        occupancy_per_active_zone = dec.num_occupants / max(1.0, min(idx.V, dec.num_occupants))
        preferred = 0 if occupancy_per_active_zone <= 1.5 else 1
        likelihood = np.asarray([0.75, 0.25]) if preferred == 0 else np.asarray([0.25, 0.75])
        state.p_m_occ *= likelihood
        state.p_m_occ /= max(float(state.p_m_occ.sum()), 1.0e-12)
    elif (
        dec.weekday < 5
        and dec.hour >= idx.morning_start_hour
        and not state.seen_occ_today
    ):
        state.zero_occ_steps_in_arrival += 1
        n_max = max(float(idx.V), state.midday_occ_ema)
        likelihood_work = (35.0 / 36.0) ** n_max
        denominator = state.p_holiday + (1.0 - state.p_holiday) * likelihood_work
        state.p_holiday /= max(denominator, 1.0e-12)
        if state.p_holiday > 0.99:
            state.holiday_active_today = True
    else:
        state.zero_occ_steps_in_arrival = 0
        if (
            dec.num_occupants <= 0.0
            and dec.weekday < 5
            and dec.hour >= 13
            and state.seen_occ_today
        ):
            state.afternoon_empty_locked = True

    state.last_minute_of_day = minute_of_day
    holiday_active = state.holiday_active_today
    afternoon_locked = state.afternoon_empty_locked and dec.num_occupants <= 0.0
    return holiday_active, afternoon_locked


def step_forecaster_gp(
    step_count: int,
    dec: DecodedObs,
    idx: IndexMaps,
    wx_state: GPWeatherState,
    occ_state: OccupancyBayesState,
    cfg: PhysROMConfig,
) -> Forecast24hBundle:
    previous_error = _update_aci_and_adaptive_q(
        step_count, dec.t_out_mean_k, wx_state, cfg
    )
    horizon = int(cfg.horizon_steps)
    transition, q_inf, q_const, h_powers, v_inf_cumsum, v_const_cumsum = (
        _cached_rollout_operators(horizon, cfg.gp_lengthscale_sec, cfg.gp_prior_amp_k)
    )
    innovation_sigma = math.sqrt(max(float(wx_state.P_gp[0, 0] + wx_state.P_gp[1, 1]), 1.0e-6))
    ratio = previous_error / max(innovation_sigma, 1.0e-6)
    inflation = 1.0
    if ratio > cfg.gp_q_inflate_thresh:
        inflation += min(cfg.gp_q_inflate_max, 1.5 * (ratio - cfg.gp_q_inflate_thresh) ** 2)
    process_noise = q_inf * inflation + q_const

    x_prior = transition @ wx_state.s_gp
    p_prior = transition @ wx_state.P_gp @ transition.T + process_noise
    observation_var = 0.25
    innovation = float(dec.t_out_mean_k - (_OBS_VEC @ x_prior))
    innovation_var = float(_OBS_VEC @ p_prior @ _OBS_VEC + observation_var)
    gain = (p_prior @ _OBS_VEC) / max(innovation_var, 1.0e-12)
    s_post = x_prior + gain * innovation
    identity_minus_kh = np.eye(6) - np.outer(gain, _OBS_VEC)
    p_post = (
        identity_minus_kh @ p_prior @ identity_minus_kh.T
        + observation_var * np.outer(gain, gain)
    )
    p_post = 0.5 * (p_post + p_post.T)
    if np.all(np.isfinite(s_post)) and np.all(np.isfinite(p_post)):
        wx_state.s_gp = s_post
        wx_state.P_gp = p_post
    wx_state.n_samples += 1

    holiday_active, afternoon_locked = _update_occupancy(dec, idx, occ_state, cfg)

    means = h_powers @ wx_state.s_gp
    var_init = np.einsum("ki,ij,kj->k", h_powers, wx_state.P_gp, h_powers)
    sigmas = np.sqrt(
        np.maximum(var_init + inflation * v_inf_cumsum + v_const_cumsum, 1.0e-8)
    )

    for knot_index, offset_val in enumerate(_ACI_HORIZONS):
        offset_int = int(offset_val)
        if offset_int <= horizon:
            wx_state.pred_fifo.append(
                (
                    step_count + offset_int,
                    float(means[offset_int - 1]),
                    float(sigmas[offset_int - 1]),
                    float(knot_index),
                )
            )
    if len(wx_state.pred_fifo) > 8 * 32:
        wx_state.pred_fifo = wx_state.pred_fifo[-8 * 32 :]

    offsets = np.arange(1, horizon + 1, dtype=np.int32)
    scales = np.maximum(np.interp(offsets, _ACI_HORIZONS, wx_state.aci_scale), 0.0)
    quantile_radius = np.maximum(1.2815515655 * sigmas * scales, 0.0)
    q50 = means.copy()
    q10 = q50 - quantile_radius
    q90 = q50 + quantile_radius

    base_low, base_high = idx.comfort_temp_window
    t_mid = 0.5 * (base_low + base_high)
    s_wx = np.tanh((means - t_mid) / 3.0)
    weather_eff = means + cfg.kappa_wx * s_wx * sigmas

    future_seconds = dec.sec_of_day + offsets.astype(np.float64) * DT_SEC
    future_day = np.floor_divide(future_seconds, 86400.0).astype(np.int32)
    sec_day = np.mod(future_seconds, 86400.0)
    hour = np.floor_divide(sec_day, 3600.0).astype(np.int32) % 24
    future_weekday = (dec.weekday + future_day) % 7
    workday = future_weekday < 5

    scheduled_holiday_today = (
        bool(idx.metadata_holidays)
        and dec.weekday < 5
        and dec.num_occupants <= 0.0
        and idx.obs_comfort_now_idx is not None
        and idx.morning_start_hour <= dec.hour < idx.evening_start_hour
        and not dec.comfort_now
    )
    scheduled_holiday_soon = (
        bool(idx.metadata_holidays)
        and dec.weekday < 5
        and dec.num_occupants <= 0.0
        and idx.obs_comfort_soon_idx is not None
        and dec.hour == idx.morning_start_hour - 1
        and not dec.comfort_soon
    )
    comfort = (
        workday
        & (hour >= idx.morning_start_hour)
        & (hour < idx.evening_start_hour)
    )
    if (holiday_active and dec.num_occupants <= 0.0) or scheduled_holiday_today:
        comfort = comfort & (future_day != 0)
    elif scheduled_holiday_soon:
        comfort = comfort & ~((future_day == 0) & (offsets >= 12))
    if afternoon_locked:
        comfort = comfort & ~((future_day == 0) & (sec_day >= 13.0 * 3600.0))

    expected_count = max(
        dec.num_occupants,
        occ_state.midday_occ_ema,
        0.25 * occ_state.max_occ_seen,
        0.20 * idx.V,
    )
    people_per_active_zone = float(occ_state.p_m_occ @ np.asarray([1.0, 2.0]))
    steady_occ = min(
        float(4 * max(1, idx.V)),
        max(people_per_active_zone, expected_count),
    )
    occ_if_active = np.full(horizon, steady_occ, dtype=np.float64)
    if dec.num_occupants > 0.0:
        occ_if_active[: min(12, horizon)] = dec.num_occupants

    n_occ_hat = np.where(comfort, occ_if_active, 0.0)
    sigma_n_occ = np.where(
        comfort, np.maximum(1.0, np.sqrt(np.maximum(n_occ_hat, 1.0))), 0.0
    )
    p_occ_nz = np.where(
        comfort, 1.0 - np.exp(-np.maximum(n_occ_hat, 0.0)), 0.0
    )
    if dec.num_occupants > 0.0:
        today_near = comfort & (future_day == 0) & (offsets <= 12)
        p_occ_nz = np.where(today_near, 1.0, p_occ_nz)
    elif (
        dec.weekday < 5
        and not occ_state.seen_occ_today
        and dec.hour >= idx.morning_start_hour
    ):
        # Exact Bayesian arrival probability under uncertain unscheduled US holiday:
        # P(N_{t+k} > 0 | N_t = 0) = (1 - p_holiday) * (1 - (35/36)^(N_pop * k)).
        p_work_today = max(0.0, 1.0 - float(occ_state.p_holiday))
        n_pop_est = max(
            float(idx.V) * people_per_active_zone,
            occ_state.max_occ_seen,
            occ_state.midday_occ_ema,
            1.0,
        )
        log_stay = math.log(35.0 / 36.0)
        today_comf = comfort & (future_day == 0)
        today_arr = today_comf & (hour <= 12)
        p_arr_k = 1.0 - np.exp(log_stay * np.minimum(n_pop_est * offsets.astype(np.float64), 5000.0))
        p_occ_nz = np.where(
            today_arr,
            p_work_today * p_arr_k,
            np.where(today_comf, p_work_today * p_occ_nz, p_occ_nz),
        )

    # Directional ambient-stress comfort padding: tighter deadband margin on mild
    # shoulder days (maximize coasting), wider margin on the drift-exposed edge
    # during extreme heatwaves or Arctic cold.
    band_span = max(base_high - base_low, 0.0)
    max_pad = 0.12 * band_span
    stress_cold = np.clip((base_low - means) / 20.0, 0.0, 1.0)
    stress_hot = np.clip((means - base_high) / 16.0, 0.0, 1.0)
    sigma_pad = 0.04 * cfg.kappa_pad * sigmas
    pad_low = np.minimum((0.40 + 1.15 * stress_cold) * cfg.base_pad_k + sigma_pad, max_pad)
    pad_high = np.minimum((0.40 + 1.15 * stress_hot) * cfg.base_pad_k + sigma_pad, max_pad)
    low = np.where(comfort, base_low + pad_low, idx.eco_temp_window[0])
    high = np.where(comfort, base_high - pad_high, idx.eco_temp_window[1])

    comf_idx = np.flatnonzero(comfort)
    if comf_idx.size > 0:
        first_c = int(comf_idx[0])
        steps_to_next_comfort = first_c
        next_comfort_low = float(low[first_c])
        next_comfort_high = float(high[first_c])
    else:
        steps_to_next_comfort = horizon
        next_comfort_low = float(base_low + min(cfg.base_pad_k, max_pad))
        next_comfort_high = float(base_high - min(cfg.base_pad_k, max_pad))

    workday_int = workday.astype(np.int32)
    lambda_elec = idx.energy_lambda_elec_table[workday_int, hour]
    lambda_gas = idx.energy_lambda_gas_table[workday_int, hour]
    p_elec = idx.energy_p_elec_table[workday_int, hour]
    ef_elec = idx.energy_ef_elec_table[workday_int, hour]

    return Forecast24hBundle(
        t_out_q10=q10,
        t_out_q50=q50,
        t_out_q90=q90,
        t_out_eff=weather_eff,
        sigma_out=sigmas,
        n_occ_hat=n_occ_hat,
        sigma_n_occ=sigma_n_occ,
        p_occ_nz=p_occ_nz,
        comfort_band_low=low,
        comfort_band_high=high,
        comfort_active=comfort,
        p_elec=p_elec,
        ef_elec=ef_elec,
        lambda_elec=lambda_elec,
        lambda_gas=lambda_gas,
        occ_holiday_active=holiday_active,
        afternoon_empty_locked=afternoon_locked,
        steps_to_next_comfort=steps_to_next_comfort,
        next_comfort_low=next_comfort_low,
        next_comfort_high=next_comfort_high,
    )
