"""Causal exogenous forecasting (DiurnalHarmonicAR1, Bayesian Holiday, Absorbing Afternoon, Markov Occupancy)."""

from __future__ import annotations

import math

import numpy as np

from smart_buildings.baselines.pg_aempc.mapping import compute_marginal_energy_weights
from smart_buildings.baselines.pg_aempc.types import (
    DT_SEC,
    DecodedObs,
    ExogenousHorizon,
    IndexMaps,
    OccupancyState,
    PolicyConfig,
    WeatherForecastState,
)

_OMEGA = 2.0 * math.pi / 86400.0


def _harmonic_basis_scalar(sec_of_day: float) -> np.ndarray:
    ang = _OMEGA * sec_of_day
    ang2 = 2.0 * ang
    return np.array(
        [1.0, math.cos(ang), math.sin(ang), math.cos(ang2), math.sin(ang2)],
        dtype=np.float64,
    )


def _harmonic_basis_array(sec_arr: np.ndarray) -> np.ndarray:
    ang = _OMEGA * sec_arr
    ang2 = 2.0 * ang
    return np.column_stack(
        (
            np.ones_like(ang),
            np.cos(ang),
            np.sin(ang),
            np.cos(ang2),
            np.sin(ang2),
        )
    )


def _log_binom(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -1.0e9
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def init_weather_state(t_out_0: float) -> WeatherForecastState:
    """Initialize DiurnalHarmonicAR1 state from first outdoor air observation."""
    w = np.array([float(t_out_0), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    p = np.diag([10.0, 25.0, 25.0, 10.0, 10.0]).astype(np.float64)
    return WeatherForecastState(w_harm=w, P_harm=p, n_samples=0, last_t_out=float(t_out_0))


def init_occupancy_state() -> OccupancyState:
    """Initialize causal Bayesian holiday, afternoon absorbing, and intensity state."""
    return OccupancyState()


def step_forecaster(
    step_count: int,
    dec: DecodedObs,
    t_air_hat: np.ndarray,
    weather_state: WeatherForecastState,
    occ_state: OccupancyState,
    idx: IndexMaps,
    cfg: PolicyConfig,
) -> ExogenousHorizon:
    """Update online weather & occupancy models and build H-step exogenous horizon."""
    h_steps = cfg.horizon_steps
    v_zones = max(idx.V, 1)

    # 1. DiurnalHarmonicAR1 RLS update (k >= 1) and damped forecast
    if step_count >= 1:
        lambda_w = 0.9965
        r_w = 0.25
        psi = _harmonic_basis_scalar(dec.sec_of_day)
        err = float(dec.t_out_mean_k - float(psi @ weather_state.w_harm))
        p_psi = weather_state.P_harm @ psi
        denom = max(lambda_w * r_w + float(psi @ p_psi), 1e-9)
        k_gain = p_psi / denom
        w_new = weather_state.w_harm + k_gain * err
        p_new = (weather_state.P_harm - np.outer(k_gain, p_psi)) / lambda_w
        p_new = 0.5 * (p_new + p_new.T)
        diag_idx = np.arange(5)
        p_new[diag_idx, diag_idx] = np.clip(p_new[diag_idx, diag_idx], 1e-6, 100.0)
        if np.all(np.isfinite(w_new)) and np.all(np.isfinite(p_new)):
            weather_state.w_harm = w_new
            weather_state.P_harm = p_new
        weather_state.n_samples += 1
    weather_state.last_t_out = float(dec.t_out_mean_k)

    beta_blend = min(1.0, float(weather_state.n_samples) / 36.0)
    t_fut = dec.sec_of_day + DT_SEC * np.arange(h_steps, dtype=np.float64)
    t_harm_hat = _harmonic_basis_array(t_fut) @ weather_state.w_harm
    rho_pow = 0.985 ** np.arange(h_steps, dtype=np.float64)
    t_out_hat = np.clip(
        dec.t_out_mean_k
        + beta_blend
        * (t_harm_hat - t_harm_hat[0] + (rho_pow - 1.0) * (dec.t_out_mean_k - t_harm_hat[0])),
        210.0,
        335.0,
    )

    # 2. Causal Bayesian Holiday & Absorbing Afternoon Detector
    min_of_day = dec.hour * 60 + dec.minute
    if occ_state.last_weekday != -1 and (
        dec.weekday != occ_state.last_weekday or min_of_day < occ_state.last_minute_of_day
    ):
        occ_state.seen_occ_today = False
        occ_state.zero_occ_steps_in_arrival = 0
        occ_state.p_holiday = 0.0
        occ_state.afternoon_empty_locked = False

    if step_count >= 1:
        n_occ = float(dec.num_occupants)
        occ_state.max_occ_seen = max(occ_state.max_occ_seen, n_occ)

        prev_minute = (min_of_day - 5) % 1440
        prev_hour = prev_minute // 60
        prev_weekday = dec.weekday if min_of_day >= 5 else (dec.weekday - 1) % 7

        # Online learning of occupant intensity multiplier m_hat in {1, 2}
        if n_occ > float(idx.V) + 0.1:
            occ_state.p_m_occ = np.array([0.0, 1.0], dtype=np.float64)
        elif (
            occ_state.seen_occ_today
            and prev_weekday == dec.weekday
            and 11 <= prev_hour <= 13
            and occ_state.max_occ_seen <= float(idx.V) + 0.1
            and idx.V > 0
        ):
            occ_state.midday_samples += 1
            alpha_ema = 1.0 / min(occ_state.midday_samples, 20)
            occ_state.midday_occ_ema = (
                (1.0 - alpha_ema) * occ_state.midday_occ_ema + alpha_ema * n_occ
            )
            if 0.65 * float(idx.V) <= n_occ <= float(idx.V) + 0.1 and occ_state.p_m_occ[1] < 0.999:
                s_arr = min(
                    7 * 12,
                    max(1, (prev_minute - 60 * idx.morning_start_hour) // 5),
                )
                s_dep = max(0, (prev_minute - 13 * 60) // 5)
                p_t = float(
                    np.clip(
                        (1.0 - (35.0 / 36.0) ** s_arr) * ((35.0 / 36.0) ** s_dep),
                        0.30,
                        0.97,
                    )
                )
                k_int = int(min(idx.V, max(0, round(n_occ))))
                ll_1 = (
                    _log_binom(idx.V, k_int)
                    + k_int * math.log(p_t)
                    + (idx.V - k_int) * math.log(1.0 - p_t)
                )
                ll_2 = (
                    _log_binom(2 * idx.V, k_int)
                    + k_int * math.log(p_t)
                    + (2 * idx.V - k_int) * math.log(1.0 - p_t)
                )
                gamma_corr = 0.15
                lp = np.log(np.maximum(occ_state.p_m_occ, 1e-6)) + gamma_corr * np.array(
                    [ll_1, ll_2], dtype=np.float64
                )
                lp -= np.max(lp)
                probs = np.exp(lp)
                p1 = float(np.clip(probs[0] / max(float(np.sum(probs)), 1e-12), 0.05, 0.95))
                occ_state.p_m_occ = np.array([p1, 1.0 - p1], dtype=np.float64)

        # Strictly guard against midnight 00:00 wrap-around from prior day's 23:55
        if prev_weekday == dec.weekday and prev_weekday < 5:
            if n_occ > 0.0:
                occ_state.seen_occ_today = True
                occ_state.p_holiday = 0.0
            else:
                if (
                    not occ_state.seen_occ_today
                    and idx.morning_start_hour <= prev_hour <= 12
                ):
                    occ_state.zero_occ_steps_in_arrival += 1
                    s_steps = occ_state.zero_occ_steps_in_arrival
                    pi0 = 0.038
                    l_non_hol = occ_state.p_m_occ[0] * (
                        (35.0 / 36.0) ** (1.0 * v_zones * s_steps)
                    ) + occ_state.p_m_occ[1] * (
                        (35.0 / 36.0) ** (2.0 * v_zones * s_steps)
                    )
                    occ_state.p_holiday = float(
                        pi0 / max(pi0 + (1.0 - pi0) * l_non_hol, 1e-12)
                    )
                if 13 <= prev_hour < idx.evening_start_hour:
                    occ_state.afternoon_empty_locked = True

    occ_state.last_weekday = dec.weekday
    occ_state.last_minute_of_day = min_of_day

    m_hat = float(occ_state.p_m_occ[0] * 1.0 + occ_state.p_m_occ[1] * 2.0)
    holiday_eco_active = (dec.weekday < 5) and (occ_state.p_holiday >= cfg.theta_hol)
    eco_override = holiday_eco_active or occ_state.afternoon_empty_locked

    scheduled_holiday_today = False
    scheduled_holiday_soon = False
    if idx.metadata_holidays and dec.weekday < 5:
        if idx.morning_start_hour <= dec.hour < idx.evening_start_hour and not dec.comfort_now:
            scheduled_holiday_today = True
        elif dec.hour == idx.morning_start_hour - 1 and not dec.comfort_soon:
            scheduled_holiday_soon = True

    # 3. Markov occupancy propagation, comfort bands & marginal reward costs
    t_comf_lo, t_comf_hi = idx.comfort_temp_window
    t_eco_lo, t_eco_hi = idx.eco_temp_window
    pad_lo = t_comf_lo + cfg.delta_pad_k
    pad_hi = t_comf_hi - cfg.delta_pad_k
    if pad_lo > pad_hi:
        mid_comf = 0.5 * (t_comf_lo + t_comf_hi)
        pad_lo = mid_comf
        pad_hi = mid_comf

    if (
        eco_override
        or scheduled_holiday_today
        or dec.weekday >= 5
        or dec.hour < idx.morning_start_hour
        or dec.hour >= idx.evening_start_hour
    ):
        q = 0.0
    elif step_count == 0:
        q = 1.0 / 36.0
    else:
        q = float(np.clip(dec.num_occupants / max(m_hat * float(v_zones), 1.0), 0.0, 1.0))

    n_occ_tot_hat = np.zeros(h_steps, dtype=np.float64)
    comfort_band_low = np.empty(h_steps, dtype=np.float64)
    comfort_band_high = np.empty(h_steps, dtype=np.float64)
    comfort_active = np.zeros(h_steps, dtype=bool)
    c_heat_per_w = np.empty(h_steps, dtype=np.float64)
    c_cool_per_w = np.empty(h_steps, dtype=np.float64)

    t_ret_ref = (
        float(np.clip(np.mean(t_air_hat), t_comf_lo, t_comf_hi))
        if t_air_hat.size > 0
        else 0.5 * (t_comf_lo + t_comf_hi)
    )

    min_total_0 = min_of_day
    for j in range(h_steps):
        tot_min_j = min_total_0 + 5 * j
        day_offset_j = tot_min_j // 1440
        hour_j = (tot_min_j % 1440) // 60
        wd_j = (dec.weekday + day_offset_j) % 7

        today_hol_j = (day_offset_j == 0) and (
            holiday_eco_active or scheduled_holiday_today or (scheduled_holiday_soon and j >= 12)
        )
        today_eco_j = (day_offset_j == 0) and (
            eco_override or scheduled_holiday_today or (scheduled_holiday_soon and j >= 12)
        )
        is_work_hour_j = (wd_j < 5) and (idx.morning_start_hour <= hour_j < idx.evening_start_hour)
        comf_j = is_work_hour_j and (not today_eco_j)
        comfort_active[j] = comf_j

        if comf_j:
            comfort_band_low[j] = pad_lo
            comfort_band_high[j] = pad_hi
        else:
            comfort_band_low[j] = t_eco_lo
            comfort_band_high[j] = t_eco_hi

        if today_eco_j or not is_work_hour_j:
            q = 0.0

        q_eff = (
            q * (1.0 - occ_state.p_holiday)
            if (day_offset_j == 0 and 0.0 < occ_state.p_holiday < cfg.theta_hol)
            else q
        )
        n_occ_tot_hat[j] = m_hat * float(idx.V) * q_eff

        # Next occupancy transition
        if today_eco_j or wd_j >= 5:
            q = 0.0
        elif idx.morning_start_hour <= hour_j <= 12:
            q = q + (1.0 - q) / 36.0
        elif 13 <= hour_j < idx.evening_start_hour:
            q = q * (35.0 / 36.0)
        else:
            q = 0.0

        is_tariff_wd_j = (wd_j < 5) and (not today_hol_j)
        lambda_elec_j, lambda_gas_j = compute_marginal_energy_weights(
            idx.K, hour_j, is_tariff_wd_j
        )
        c_heat_per_w[j] = cfg.alpha_empc * (lambda_gas_j + 0.04 * lambda_elec_j)
        dt_econ_j = t_ret_ref - t_out_hat[j]
        s_econ_j = float(np.clip((dt_econ_j - 0.5) / 2.0, 0.0, 1.0))
        c_cool_per_w[j] = cfg.alpha_empc * lambda_elec_j * (
            (1.0 - s_econ_j) * (1.0 / 3.5 + 0.05) + s_econ_j * 0.08
        )

    # Scan forward up to 4 days (1152 steps) for steps_to_next_comfort (used by Terminal Shadow Cost)
    steps_to_next_comfort = 999
    for j in range(1152):
        tot_min_j = min_total_0 + 5 * j
        day_offset_j = tot_min_j // 1440
        hour_j = (tot_min_j % 1440) // 60
        wd_j = (dec.weekday + day_offset_j) % 7
        today_eco_j = (day_offset_j == 0) and (
            eco_override or scheduled_holiday_today or (scheduled_holiday_soon and j >= 12)
        )
        if (wd_j < 5) and (idx.morning_start_hour <= hour_j < idx.evening_start_hour) and (not today_eco_j):
            steps_to_next_comfort = j
            break

    regime_key = (
        int(comfort_active[0]) + 2 * int(np.any(comfort_active[:12])),
        holiday_eco_active or scheduled_holiday_today,
        occ_state.afternoon_empty_locked,
    )

    return ExogenousHorizon(
        t_out_hat=t_out_hat,
        n_occ_tot_hat=n_occ_tot_hat,
        comfort_band_low=comfort_band_low,
        comfort_band_high=comfort_band_high,
        comfort_active=comfort_active,
        c_heat_per_w=c_heat_per_w,
        c_cool_per_w=c_cool_per_w,
        next_comfort_low=pad_lo,
        next_comfort_high=pad_hi,
        steps_to_next_comfort=steps_to_next_comfort,
        regime_key=regime_key,
    )
