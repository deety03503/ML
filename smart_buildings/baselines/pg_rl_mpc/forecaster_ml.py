"""Zero-Leakage Probabilistic Weather Forecaster (ZLP-Forecaster + CQR + ACI), Exact Binomial Occupancy Bayes, and CC-ARC."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from .mapping import compute_marginal_energy_weights
from .types import (
    DT_SEC,
    ZLP_KNOTS,
    DecodedObs,
    ForecastBundle,
    IndexMaps,
    OccupancyBayesState,
    RCParams3Node,
    RLMPCConfig,
    WeatherMLState,
)

_OMEGA = 2.0 * math.pi / 86400.0
_TWO_Z80 = 2.0 * 1.2815515655446004
_HIST_LEN = 289
_PRED_RING = 193
_ZLP_REQUIRED_KEYS = (
    "fc/w1",
    "fc/b1",
    "fc/w2",
    "fc/b2",
    "fc/w_out",
    "fc/b_out",
    "fc/in_mean",
    "fc/in_std",
    "fc/cqr_q_lo",
    "fc/cqr_q_hi",
)


def _silu(x: np.ndarray) -> np.ndarray:
    x_safe = np.clip(x, -40.0, 40.0)
    return x * (1.0 / (1.0 + np.exp(-x_safe)))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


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


def init_weather_ml_state(t_out_0: float) -> WeatherMLState:
    """Initialize causal DiurnalHarmonicAR1, ring buffers, and Online ACI quantiles."""
    t0 = float(t_out_0)
    w = np.array([t0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    p = np.diag([10.0, 25.0, 25.0, 10.0, 10.0]).astype(np.float64)
    return WeatherMLState(
        w_harm=w,
        P_harm=p,
        n_samples=0,
        last_t_out=t0,
        t_out_hist=np.full(_HIST_LEN, t0, dtype=np.float64),
        hist_count=0,
        vol_ema_1h=0.25,
        aci_alphas=np.full(len(ZLP_KNOTS), 0.20, dtype=np.float64),
        pred_hist_q10=np.zeros((_PRED_RING, len(ZLP_KNOTS)), dtype=np.float64),
        pred_hist_q50=np.zeros((_PRED_RING, len(ZLP_KNOTS)), dtype=np.float64),
        pred_hist_q90=np.zeros((_PRED_RING, len(ZLP_KNOTS)), dtype=np.float64),
    )


def init_occupancy_bayes_state() -> OccupancyBayesState:
    """Initialize causal Bayesian holiday, afternoon empty lock, and occupancy multiplicity."""
    return OccupancyBayesState()


def extract_wx_features_30d(
    t_out_k: float,
    sec_of_day: float,
    weather_state: WeatherMLState,
) -> tuple[np.ndarray, float, float]:
    """Build strictly causal 30D feature vector z_wx plus (vol_1h, v_shock)."""
    n_hist = int(weather_state.hist_count)
    hist = weather_state.t_out_hist

    def _past(tau: int) -> float | None:
        if n_hist >= tau:
            return float(hist[(n_hist - tau) % _HIST_LEN])
        return None

    # Local 1-hour step volatility RMS(Delta_1 T over up to 12 intervals)
    m_diffs = min(n_hist, 12)
    if m_diffs >= 1:
        sq_sum = 0.0
        cur_val = float(t_out_k)
        for offset in range(1, m_diffs + 1):
            prev_val = float(hist[(n_hist - offset) % _HIST_LEN])
            diff = cur_val - prev_val
            sq_sum += diff * diff
            cur_val = prev_val
        vol_1h = math.sqrt(sq_sum / float(m_diffs))
    else:
        vol_1h = 0.0

    p12 = _past(12)
    diff_1h = abs(float(t_out_k) - p12) if p12 is not None else 0.0
    v_shock = float(np.clip(diff_1h / 3.0 + vol_1h / 0.35, 1.0, 3.0))

    ang = _OMEGA * float(sec_of_day)
    w = weather_state.w_harm
    psi0 = _harmonic_basis_scalar(sec_of_day)
    t_harm_now = float(psi0 @ w)

    z = np.zeros(30, dtype=np.float32)
    z[0] = (float(t_out_k) - 285.0) / 20.0
    z[1] = math.cos(ang)
    z[2] = math.sin(ang)
    z[3] = math.cos(2.0 * ang)
    z[4] = math.sin(2.0 * ang)

    diff_taus = (1, 3, 6, 12, 24, 48, 96, 144)
    for idx_t, tau in enumerate(diff_taus):
        pv = _past(tau)
        z[5 + idx_t] = ((float(t_out_k) - pv) / 10.0) if pv is not None else 0.0

    p288 = _past(288)
    z[13] = ((float(t_out_k) - p288) / 10.0) if p288 is not None else 0.0

    mask_taus = (3, 12, 48, 96, 144, 288)
    for idx_m, tau in enumerate(mask_taus):
        z[14 + idx_m] = 1.0 if n_hist >= tau else 0.0

    z[20] = vol_1h / 3.0
    z[21] = (v_shock - 1.0) / 2.0
    z[22] = (float(w[0]) - 285.0) / 20.0
    z[23] = float(w[1]) / 10.0
    z[24] = float(w[2]) / 10.0
    z[25] = float(w[3]) / 5.0
    z[26] = float(w[4]) / 5.0
    z[27] = (float(t_out_k) - t_harm_now) / 5.0
    z[28] = min(1.0, float(weather_state.n_samples) / 12.0)
    z[29] = min(1.0, float(weather_state.n_samples) / 72.0)
    return z, vol_1h, v_shock


class ZLPForecaster:
    """Zero-Leakage Probabilistic Quantile MLP (30 -> 64 -> 64 -> 36) + CQR fallback."""

    def __init__(self, weights: Mapping[str, np.ndarray] | None = None) -> None:
        self.knots = np.asarray(ZLP_KNOTS, dtype=np.int32)
        self.has_weights = weights is not None and all(k in weights for k in _ZLP_REQUIRED_KEYS)
        if self.has_weights and weights is not None:
            self.in_mean = np.asarray(weights["fc/in_mean"], dtype=np.float32).ravel()
            self.in_std = np.maximum(
                np.asarray(weights["fc/in_std"], dtype=np.float32).ravel(),
                np.float32(1e-4),
            )
            self.w1 = np.asarray(weights["fc/w1"], dtype=np.float32)
            self.b1 = np.asarray(weights["fc/b1"], dtype=np.float32).ravel()
            self.w2 = np.asarray(weights["fc/w2"], dtype=np.float32)
            self.b2 = np.asarray(weights["fc/b2"], dtype=np.float32).ravel()
            self.w_out = np.asarray(weights["fc/w_out"], dtype=np.float32)
            self.b_out = np.asarray(weights["fc/b_out"], dtype=np.float32).ravel()
            self.cqr_q_lo = np.asarray(weights["fc/cqr_q_lo"], dtype=np.float64).ravel()
            self.cqr_q_hi = np.asarray(weights["fc/cqr_q_hi"], dtype=np.float64).ravel()
            if "fc/knots" in weights:
                k_arr = np.asarray(weights["fc/knots"], dtype=np.int32).ravel()
                if k_arr.shape == self.knots.shape:
                    self.knots = k_arr
        else:
            self.in_mean = np.zeros(30, dtype=np.float32)
            self.in_std = np.ones(30, dtype=np.float32)
            self.w1 = np.empty((0, 0), dtype=np.float32)
            self.b1 = np.empty(0, dtype=np.float32)
            self.w2 = np.empty((0, 0), dtype=np.float32)
            self.b2 = np.empty(0, dtype=np.float32)
            self.w_out = np.empty((0, 0), dtype=np.float32)
            self.b_out = np.empty(0, dtype=np.float32)
            self.cqr_q_lo = np.zeros(len(ZLP_KNOTS), dtype=np.float64)
            self.cqr_q_hi = np.zeros(len(ZLP_KNOTS), dtype=np.float64)

    def predict_knots(
        self,
        t_out_k: float,
        sec_of_day: float,
        z_wx: np.ndarray,
        weather_state: WeatherMLState,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict raw knot median, lower half-width, and upper half-width before ACI."""
        if not self.has_weights:
            knots_f = self.knots.astype(np.float64)
            beta_blend = min(1.0, float(weather_state.n_samples) / 36.0)
            t_fut_k = float(sec_of_day) + DT_SEC * knots_f
            t_harm_0 = float(_harmonic_basis_scalar(sec_of_day) @ weather_state.w_harm)
            t_harm_k = _harmonic_basis_array(t_fut_k) @ weather_state.w_harm
            rho_pow = 0.985**knots_f
            t_med = float(t_out_k) + beta_blend * (
                t_harm_k - t_harm_0 + (rho_pow - 1.0) * (float(t_out_k) - t_harm_0)
            )
            half_w = 0.25 * np.sqrt(knots_f)
            return t_med, half_w, half_w.copy()

        z_norm = (z_wx - self.in_mean) / self.in_std
        h1 = _silu(z_norm @ self.w1 + self.b1)
        h2 = h1 + _silu(h1 @ self.w2 + self.b2)
        out = (h2 @ self.w_out + self.b_out).astype(np.float64)

        t_med = float(t_out_k) + out[:12]
        d_lo = _softplus(out[12:24])
        d_hi = _softplus(out[24:36])
        return t_med, d_lo, d_hi


def compute_steps_to_next_comfort_traj(
    min_of_day: int,
    weekday: int,
    holiday_eco_active: bool,
    scheduled_holiday_today: bool,
    scheduled_holiday_soon: bool,
    eco_override: bool,
    idx: IndexMaps,
    h_steps: int,
) -> tuple[int, np.ndarray]:
    """Vectorized forward scan for steps_to_next_comfort at j=0 and per-step traj (H,)."""
    del holiday_eco_active
    scan_len = h_steps + 1152
    j_arr = np.arange(scan_len, dtype=np.int32)
    tot_min = int(min_of_day) + 5 * j_arr
    day_offset = tot_min // 1440
    hour = (tot_min % 1440) // 60
    wd = (int(weekday) + day_offset) % 7
    today_eco = (day_offset == 0) & (
        bool(eco_override)
        | bool(scheduled_holiday_today)
        | (bool(scheduled_holiday_soon) & (j_arr >= 12))
    )
    comf_future = (
        (wd < 5)
        & (hour >= idx.morning_start_hour)
        & (hour < idx.evening_start_hour)
        & (~today_eco)
    )
    # Vectorized next-True index via reverse minimum accumulation
    idx_or_inf = np.where(comf_future, j_arr, scan_len + 999)
    next_true = np.minimum.accumulate(idx_or_inf[::-1])[::-1]
    steps_traj = np.minimum(999, next_true[:h_steps] - j_arr[:h_steps]).astype(np.int32)
    return int(steps_traj[0]), steps_traj


def step_forecaster_ml(
    step_count: int,
    dec: DecodedObs,
    t_air_hat: np.ndarray,
    sigma_t: np.ndarray,
    rc: RCParams3Node,
    lti_d_z0: np.ndarray,
    weather_state: WeatherMLState,
    occ_state: OccupancyBayesState,
    idx: IndexMaps,
    zlp_model: ZLPForecaster | None,
    cfg: RLMPCConfig,
    d_pad_heat_res: float = 0.0,
    d_pad_cool_res: float = 0.0,
) -> ForecastBundle:
    """Update ZLP-Forecaster + Online ACI, Binomial Occupancy Bayes, and build CC-ARC ForecastBundle."""
    h_steps = int(cfg.horizon_steps)
    v_zones = int(idx.V)
    v_safe = max(v_zones, 1)
    t_out_k = float(dec.t_out_mean_k)

    # 1. Check prior ACI intervals & 1h prediction error BEFORE pushing new obs or predictions
    knots = zlp_model.knots if zlp_model is not None else np.asarray(ZLP_KNOTS, dtype=np.int32)
    if step_count >= 1:
        for m_idx, tau in enumerate(knots):
            tau_i = int(tau)
            if step_count >= tau_i:
                past_slot = (step_count - tau_i) % _PRED_RING
                q10_p = float(weather_state.pred_hist_q10[past_slot, m_idx])
                q90_p = float(weather_state.pred_hist_q90[past_slot, m_idx])
                if q90_p >= q10_p > 150.0:
                    miss = 1.0 if (t_out_k < q10_p or t_out_k > q90_p) else 0.0
                    weather_state.aci_alphas[m_idx] = float(
                        np.clip(
                            weather_state.aci_alphas[m_idx]
                            + cfg.aci_gamma * (cfg.aci_target_alpha - miss),
                            0.02,
                            0.40,
                        )
                    )
        if step_count >= 12:
            past_1h = float(weather_state.pred_hist_q50[(step_count - 12) % _PRED_RING, 3])
            if past_1h > 150.0:
                err_1h = abs(t_out_k - past_1h)
                weather_state.vol_ema_1h = 0.85 * weather_state.vol_ema_1h + 0.15 * err_1h

        # Causal DiurnalHarmonicAR1 RLS update
        lambda_w = 0.9965
        r_w = 0.25
        psi = _harmonic_basis_scalar(dec.sec_of_day)
        err = t_out_k - float(psi @ weather_state.w_harm)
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

    # 2. Causal 30D features -> ZLP-Forecaster -> CQR + Volatility-Coupled Online ACI
    z_wx, _, v_shock = extract_wx_features_30d(t_out_k, dec.sec_of_day, weather_state)
    if zlp_model is not None:
        t_med_12, d_lo_12, d_hi_12 = zlp_model.predict_knots(
            t_out_k, dec.sec_of_day, z_wx, weather_state
        )
        cqr_lo = zlp_model.cqr_q_lo
        cqr_hi = zlp_model.cqr_q_hi
    else:
        knots_f = knots.astype(np.float64)
        beta_blend = min(1.0, float(weather_state.n_samples) / 36.0)
        t_fut_k = float(dec.sec_of_day) + DT_SEC * knots_f
        t_harm_0 = float(_harmonic_basis_scalar(dec.sec_of_day) @ weather_state.w_harm)
        t_harm_k = _harmonic_basis_array(t_fut_k) @ weather_state.w_harm
        t_med_12 = t_out_k + beta_blend * (
            t_harm_k - t_harm_0 + (0.985**knots_f - 1.0) * (t_out_k - t_harm_0)
        )
        d_lo_12 = 0.25 * np.sqrt(knots_f)
        d_hi_12 = d_lo_12.copy()
        cqr_lo = np.zeros(len(ZLP_KNOTS), dtype=np.float64)
        cqr_hi = np.zeros(len(ZLP_KNOTS), dtype=np.float64)

    err_1h_eff = weather_state.vol_ema_1h if step_count >= 12 else 0.25
    aci_scale = np.maximum(
        0.5,
        np.sqrt(cfg.aci_target_alpha / np.maximum(weather_state.aci_alphas, 0.02)),
    ) * v_shock
    margin_lo = np.maximum(0.0, d_lo_12 + cqr_lo) * aci_scale + 0.5 * err_1h_eff
    margin_hi = np.maximum(0.0, d_hi_12 + cqr_hi) * aci_scale + 0.5 * err_1h_eff

    t_16h_q50 = np.clip(t_med_12, 210.0, 335.0)
    t_16h_q10 = np.clip(t_16h_q50 - margin_lo, 210.0, t_16h_q50)
    t_16h_q90 = np.clip(t_16h_q50 + margin_hi, t_16h_q50, 335.0)

    # Save step predictions & current outdoor air temp into causal ring buffers
    cur_slot = step_count % _PRED_RING
    weather_state.pred_hist_q10[cur_slot] = t_16h_q10
    weather_state.pred_hist_q50[cur_slot] = t_16h_q50
    weather_state.pred_hist_q90[cur_slot] = t_16h_q90
    if step_count >= weather_state.hist_count:
        weather_state.t_out_hist[weather_state.hist_count % _HIST_LEN] = t_out_k
        weather_state.hist_count += 1
    weather_state.last_t_out = t_out_k

    # Piecewise linear interpolation from (0, t_out_k) + 12 knots onto H = 84 steps
    x_knots = np.concatenate(([0.0], knots.astype(np.float64)))
    y_q50 = np.concatenate(([t_out_k], t_16h_q50))
    y_q10 = np.concatenate(([t_out_k], t_16h_q10))
    y_q90 = np.concatenate(([t_out_k], t_16h_q90))
    j_grid = np.arange(h_steps, dtype=np.float64)

    t_out_q50 = np.clip(np.interp(j_grid, x_knots, y_q50), 210.0, 335.0)
    t_out_q10 = np.clip(np.interp(j_grid, x_knots, y_q10), 210.0, t_out_q50)
    t_out_q90 = np.clip(np.interp(j_grid, x_knots, y_q90), t_out_q50, 335.0)
    sigma_out = np.maximum((t_out_q90 - t_out_q10) / _TWO_Z80, 0.0)

    # 3. Causal Bayesian Holiday, Absorbing Afternoon, & Exact Binomial-Transition Occupancy Bayes
    min_of_day = dec.hour * 60 + dec.minute
    if occ_state.last_weekday != -1 and (
        dec.weekday != occ_state.last_weekday or min_of_day < occ_state.last_minute_of_day
    ):
        occ_state.seen_occ_today = False
        occ_state.zero_occ_steps_in_arrival = 0
        occ_state.p_holiday = 0.0
        occ_state.afternoon_empty_locked = False

    n_occ = float(dec.num_occupants)
    if step_count >= 1:
        occ_state.max_occ_seen = max(occ_state.max_occ_seen, n_occ)
        prev_minute = (min_of_day - 5) % 1440
        prev_hour = prev_minute // 60
        prev_weekday = dec.weekday if min_of_day >= 5 else (dec.weekday - 1) % 7

        if n_occ > float(v_zones) + 0.1:
            occ_state.p_m_occ = np.array([0.0, 1.0], dtype=np.float64)
        elif (
            prev_weekday == dec.weekday
            and prev_weekday < 5
            and v_zones > 0
            and occ_state.max_occ_seen <= float(v_zones) + 0.1
            and occ_state.p_m_occ[1] < 0.999
        ):
            # Morning arrival exact Binomial-Transition update on Delta N+ >= 0
            if (idx.morning_start_hour <= prev_hour <= 12) and (occ_state.prev_n_occ <= float(v_zones) + 0.1):
                prev_int = int(max(0, round(occ_state.prev_n_occ)))
                cur_int = int(max(0, round(n_occ)))
                delta_n = cur_int - prev_int
                if delta_n >= 0:
                    n1 = max(0, v_zones - prev_int)
                    n2 = max(0, 2 * v_zones - prev_int)
                    if delta_n > n1:
                        occ_state.p_m_occ = np.array([0.0, 1.0], dtype=np.float64)
                    elif n1 > 0:
                        ll_1 = (
                            _log_binom(n1, delta_n)
                            + delta_n * math.log(1.0 / 36.0)
                            + (n1 - delta_n) * math.log(35.0 / 36.0)
                        )
                        ll_2 = (
                            _log_binom(n2, delta_n)
                            + delta_n * math.log(1.0 / 36.0)
                            + (n2 - delta_n) * math.log(35.0 / 36.0)
                        )
                        gamma_arr = 0.35
                        lp = np.log(np.maximum(occ_state.p_m_occ, 1e-6)) + gamma_arr * np.array(
                            [ll_1, ll_2], dtype=np.float64
                        )
                        lp -= np.max(lp)
                        probs = np.exp(lp)
                        p1 = float(np.clip(probs[0] / max(float(np.sum(probs)), 1e-12), 0.01, 0.99))
                        occ_state.p_m_occ = np.array([p1, 1.0 - p1], dtype=np.float64)

            # Midday consistency cross-check
            if occ_state.seen_occ_today and 11 <= prev_hour <= 13:
                occ_state.midday_samples += 1
                alpha_ema = 1.0 / min(occ_state.midday_samples, 20)
                occ_state.midday_occ_ema = (
                    (1.0 - alpha_ema) * occ_state.midday_occ_ema + alpha_ema * n_occ
                )
                if 0.65 * float(v_zones) <= n_occ <= float(v_zones) + 0.1 and occ_state.p_m_occ[1] < 0.999:
                    s_arr = min(7 * 12, max(1, (prev_minute - 60 * idx.morning_start_hour) // 5))
                    s_dep = max(0, (prev_minute - 13 * 60) // 5)
                    p_t = float(np.clip((1.0 - (35.0 / 36.0) ** s_arr) * ((35.0 / 36.0) ** s_dep), 0.30, 0.97))
                    k_int = int(min(v_zones, max(0, round(n_occ))))
                    ll_1 = _log_binom(v_zones, k_int) + k_int * math.log(p_t) + (v_zones - k_int) * math.log(1.0 - p_t)
                    ll_2 = _log_binom(2 * v_zones, k_int) + k_int * math.log(p_t) + (2 * v_zones - k_int) * math.log(1.0 - p_t)
                    lp = np.log(np.maximum(occ_state.p_m_occ, 1e-6)) + 0.15 * np.array([ll_1, ll_2], dtype=np.float64)
                    lp -= np.max(lp)
                    probs = np.exp(lp)
                    p1 = float(np.clip(probs[0] / max(float(np.sum(probs)), 1e-12), 0.01, 0.99))
                    occ_state.p_m_occ = np.array([p1, 1.0 - p1], dtype=np.float64)

        if prev_weekday == dec.weekday and prev_weekday < 5:
            if n_occ > 0.0:
                occ_state.seen_occ_today = True
                occ_state.p_holiday = 0.0
            else:
                if not occ_state.seen_occ_today and idx.morning_start_hour <= prev_hour <= 12:
                    occ_state.zero_occ_steps_in_arrival += 1
                    s_steps = occ_state.zero_occ_steps_in_arrival
                    pi0 = 0.038
                    l_non_hol = occ_state.p_m_occ[0] * (
                        (35.0 / 36.0) ** (1.0 * v_safe * s_steps)
                    ) + occ_state.p_m_occ[1] * (
                        (35.0 / 36.0) ** (2.0 * v_safe * s_steps)
                    )
                    occ_state.p_holiday = float(pi0 / max(pi0 + (1.0 - pi0) * l_non_hol, 1e-12))
                if 13 <= prev_hour < idx.evening_start_hour:
                    occ_state.afternoon_empty_locked = True

    occ_state.prev_n_occ = n_occ
    occ_state.last_weekday = dec.weekday
    occ_state.last_minute_of_day = min_of_day

    m_hat = float(occ_state.p_m_occ[0] * 1.0 + occ_state.p_m_occ[1] * 2.0)
    var_m = float(occ_state.p_m_occ[0] * (1.0 - m_hat) ** 2 + occ_state.p_m_occ[1] * (2.0 - m_hat) ** 2)
    holiday_eco_active = (dec.weekday < 5) and (occ_state.p_holiday >= cfg.theta_hol)
    eco_override = holiday_eco_active or occ_state.afternoon_empty_locked

    scheduled_holiday_today = False
    scheduled_holiday_soon = False
    if idx.metadata_holidays and dec.weekday < 5:
        if idx.morning_start_hour <= dec.hour < idx.evening_start_hour and not dec.comfort_now:
            scheduled_holiday_today = True
        elif dec.hour == idx.morning_start_hour - 1 and not dec.comfort_soon:
            scheduled_holiday_soon = True

    t_comf_lo, t_comf_hi = idx.comfort_temp_window
    t_eco_lo, t_eco_hi = idx.eco_temp_window
    pad_lo_nom = t_comf_lo + cfg.delta_pad_k
    pad_hi_nom = t_comf_hi - cfg.delta_pad_k
    if pad_lo_nom > pad_hi_nom:
        mid_comf = 0.5 * (t_comf_lo + t_comf_hi)
        pad_lo_nom = mid_comf
        pad_hi_nom = mid_comf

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
        q = float(np.clip(n_occ / max(m_hat * float(v_safe), 1.0), 0.0, 1.0))

    # Vectorized horizon schedule, tariff/carbon weights, and Markov occupancy
    j_int = np.arange(h_steps, dtype=np.int32)
    tot_min_arr = min_of_day + 5 * j_int
    day_offset_arr = tot_min_arr // 1440
    hour_arr = (tot_min_arr % 1440) // 60
    wd_arr = (dec.weekday + day_offset_arr) % 7

    today_hol_arr = (day_offset_arr == 0) & (
        holiday_eco_active | scheduled_holiday_today | (scheduled_holiday_soon & (j_int >= 12))
    )
    today_eco_arr = (day_offset_arr == 0) & (
        eco_override | scheduled_holiday_today | (scheduled_holiday_soon & (j_int >= 12))
    )
    is_work_hour_arr = (wd_arr < 5) & (hour_arr >= idx.morning_start_hour) & (hour_arr < idx.evening_start_hour)
    comfort_active = is_work_hour_arr & (~today_eco_arr)

    comfort_band_low = np.where(comfort_active, pad_lo_nom, t_eco_lo)
    comfort_band_high = np.where(comfort_active, pad_hi_nom, t_eco_hi)

    # Exact scalar Markov occupancy rollout (tiny 84-step scalar loop -> ~0.03 ms)
    q_arr = np.empty(h_steps, dtype=np.float64)
    active_occ_mask = is_work_hour_arr & (~today_eco_arr)
    arr_mask = (wd_arr < 5) & (~today_eco_arr) & (hour_arr >= idx.morning_start_hour) & (hour_arr <= 12)
    dep_mask = (wd_arr < 5) & (~today_eco_arr) & (hour_arr >= 13) & (hour_arr < idx.evening_start_hour)
    q_cur = q
    inv_36 = 1.0 / 36.0
    r_35_36 = 35.0 / 36.0
    for j in range(h_steps):
        if not active_occ_mask[j]:
            q_cur = 0.0
        q_arr[j] = q_cur
        if arr_mask[j]:
            q_cur = q_cur + (1.0 - q_cur) * inv_36
        elif dep_mask[j]:
            q_cur = q_cur * r_35_36
        else:
            q_cur = 0.0

    hol_scale_arr = np.where(
        (day_offset_arr == 0) & (0.0 < occ_state.p_holiday < cfg.theta_hol),
        1.0 - occ_state.p_holiday,
        1.0,
    )
    q_eff_arr = q_arr * hol_scale_arr
    n_occ_tot_hat = m_hat * float(v_zones) * q_eff_arr
    sigma_n_occ = np.sqrt(
        np.maximum(
            m_hat * float(v_zones) * q_eff_arr * np.maximum(1.0 - q_eff_arr, 0.0)
            + var_m * ((float(v_zones) * q_eff_arr) ** 2),
            0.0,
        )
    )
    p_occ_nonzero = np.where(
        active_occ_mask & (v_zones > 0),
        1.0 - (1.0 - np.clip(q_eff_arr, 0.0, 1.0)) ** max(1.0, m_hat * float(v_zones)),
        0.0,
    )

    # Vectorized PG&E tariff & carbon weights across all H steps
    from .types import (
        CARBON_ELEC_KG_PER_J,
        EF_GAS_KG_PER_J,
        GAS_PRICE_USD_PER_J,
        P_ELEC_REF_PER_AHU,
        P_GAS_REF_PER_AHU,
        W_CARB,
        W_COST,
        WEEKDAY_ELEC_USD_PER_J,
        WEEKEND_ELEC_USD_PER_J,
    )

    is_tariff_wd_arr = (wd_arr < 5) & (~today_hol_arr)
    p_e_arr = np.where(is_tariff_wd_arr, WEEKDAY_ELEC_USD_PER_J[hour_arr], WEEKEND_ELEC_USD_PER_J)
    ef_e_arr = CARBON_ELEC_KG_PER_J[hour_arr]
    k_eff = max(1, int(idx.K))
    p_e_ref = P_ELEC_REF_PER_AHU * k_eff
    p_g_ref = P_GAS_REF_PER_AHU * k_eff
    cost_den = np.maximum(p_e_arr * p_e_ref + GAS_PRICE_USD_PER_J * p_g_ref, 1e-18)
    carb_den = np.maximum(ef_e_arr * p_e_ref + EF_GAS_KG_PER_J * p_g_ref, 1e-18)
    lam_e_arr = W_COST * (p_e_arr / cost_den) + W_CARB * (ef_e_arr / carb_den)
    lam_g_arr = W_COST * (GAS_PRICE_USD_PER_J / cost_den) + W_CARB * (EF_GAS_KG_PER_J / carb_den)

    p_elec_0 = float(p_e_arr[0])
    ef_elec_0 = float(ef_e_arr[0])
    lambda_elec_0 = float(lam_e_arr[0])
    lambda_gas_0 = float(lam_g_arr[0])

    t_ret_ref = (
        float(np.clip(np.mean(t_air_hat), t_comf_lo, t_comf_hi))
        if t_air_hat.size > 0
        else 0.5 * (t_comf_lo + t_comf_hi)
    )
    c_heat_per_w = cfg.alpha_empc * (lam_g_arr + 0.04 * lam_e_arr)
    dt_econ = t_ret_ref - t_out_q50
    s_econ = np.clip((dt_econ - 0.5) / 2.0, 0.0, 1.0)
    c_cool_per_w = cfg.alpha_empc * lam_e_arr * (
        (1.0 - s_econ) * (1.0 / 3.5 + 0.05) + s_econ * 0.08
    )

    steps_to_next_comfort, _ = compute_steps_to_next_comfort_traj(
        min_of_day=min_of_day,
        weekday=dec.weekday,
        holiday_eco_active=holiday_eco_active,
        scheduled_holiday_today=scheduled_holiday_today,
        scheduled_holiday_soon=scheduled_holiday_soon,
        eco_override=eco_override,
        idx=idx,
        h_steps=h_steps,
    )

    # 4. CC-ARC: risk-tilted t_out_eff and per-zone-per-block asymmetric uncertainty cushions (V, B)
    band_mid = 0.5 * (comfort_band_low + comfort_band_high)
    s_reg = np.where(
        t_out_q50 < band_mid,
        np.tanh((comfort_band_low + 1.0 - t_out_q50) / 3.0),
        -np.tanh((t_out_q50 - (comfort_band_high - 2.0)) / 3.0),
    )
    kappa_wx = float(cfg.cc_arc_wx_kappa_max) * np.minimum(1.0, j_grid / 12.0)
    t_out_eff = np.clip(
        t_out_q50
        - kappa_wx
        * (
            np.maximum(0.0, s_reg) * (t_out_q50 - t_out_q10)
            - np.maximum(0.0, -s_reg) * (t_out_q90 - t_out_q50)
        ),
        210.0,
        335.0,
    )

    block_sizes = np.asarray(cfg.block_sizes, dtype=np.int32)
    b_cnt = int(block_sizes.size)
    edges = np.concatenate(([0], np.cumsum(block_sizes)))
    sigma_out_blk = np.empty(b_cnt, dtype=np.float64)
    sigma_n_blk = np.empty(b_cnt, dtype=np.float64)
    for b_idx in range(b_cnt):
        s_b, e_b = int(edges[b_idx]), int(edges[b_idx + 1])
        sigma_out_blk[b_idx] = float(np.mean(sigma_out[s_b:e_b]))
        sigma_n_blk[b_idx] = float(np.mean(sigma_n_occ[s_b:e_b]))

    if v_zones > 0:
        d_safe = np.maximum(lti_d_z0, 1.0)
        sig_exo_zb = (rc.g_ext / d_safe)[:, None] * sigma_out_blk[None, :]
        sig_occ_zb = ((70.0 / d_safe) / math.sqrt(float(v_zones)))[:, None] * sigma_n_blk[None, :]
        sigma_tot = np.sqrt(
            sigma_t[:, None] ** 2 + sig_exo_zb**2 + sig_occ_zb**2
        )
        sigma_pad = np.sqrt(sigma_t[:, None] ** 2 + sig_occ_zb**2)
        max_sum = max(0.10, (t_comf_hi - t_comf_lo) - 0.40)
        delta_pad_lo = np.clip(
            cfg.delta_pad_k + float(d_pad_heat_res) + cfg.cc_arc_sigma_gain * sigma_pad,
            0.05,
            0.40,
        )
        delta_pad_hi = np.clip(
            cfg.delta_pad_k + float(d_pad_cool_res) + cfg.cc_arc_sigma_gain * sigma_pad,
            0.05,
            0.40,
        )
        excess = delta_pad_lo + delta_pad_hi - max_sum
        over = excess > 0.0
        if np.any(over):
            ratio = max_sum / np.maximum(delta_pad_lo + delta_pad_hi, 1e-6)
            delta_pad_lo = np.where(over, np.maximum(0.05, delta_pad_lo * ratio), delta_pad_lo)
            delta_pad_hi = np.where(over, np.maximum(0.05, delta_pad_hi * ratio), delta_pad_hi)
    else:
        sigma_tot = np.empty((0, b_cnt), dtype=np.float64)
        delta_pad_lo = np.empty((0, b_cnt), dtype=np.float64)
        delta_pad_hi = np.empty((0, b_cnt), dtype=np.float64)

    occ_holiday_active = holiday_eco_active or scheduled_holiday_today
    regime_key = (
        int(comfort_active[0]) + 2 * int(np.any(comfort_active[:12])),
        occ_holiday_active,
        occ_state.afternoon_empty_locked,
    )

    return ForecastBundle(
        t_out_q10=t_out_q10,
        t_out_q50=t_out_q50,
        t_out_q90=t_out_q90,
        t_out_eff=t_out_eff,
        sigma_out=sigma_out,
        t_out_16h_q50=t_16h_q50,
        n_occ_tot_hat=n_occ_tot_hat,
        sigma_n_occ=sigma_n_occ,
        p_occ_nonzero=p_occ_nonzero,
        m_occ_hat=m_hat,
        comfort_band_low=comfort_band_low,
        comfort_band_high=comfort_band_high,
        comfort_active=comfort_active,
        c_heat_per_w=c_heat_per_w,
        c_cool_per_w=c_cool_per_w,
        next_comfort_low=pad_lo_nom,
        next_comfort_high=pad_hi_nom,
        steps_to_next_comfort=steps_to_next_comfort,
        regime_key=regime_key,
        occ_holiday_active=occ_holiday_active,
        afternoon_empty_locked=occ_state.afternoon_empty_locked,
        p_elec_0=p_elec_0,
        ef_elec_0=ef_elec_0,
        lambda_elec_0=lambda_elec_0,
        lambda_gas_0=lambda_gas_0,
        delta_pad_lo=delta_pad_lo,
        delta_pad_hi=delta_pad_hi,
        sigma_tot=sigma_tot,
    )
