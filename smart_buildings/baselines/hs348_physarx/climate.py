"""Layer 3a: Causal Online Climate-Regime Tracker & Smooth Hyperparameter Adapter.

Infers local climate characteristics purely online from `outside_air_temperature_sensor`
(zero building IDs, station names, months, or future weather). Smoothly adapts
standby floors/ceilings, pre-conditioning horizons, slab-guard limits, EOD taper
margins, and high-DTR zero-chiller economizer flushing across all 6 climate archetypes:
  1. Subarctic / Extreme Cold (e.g., Fairbanks: -42 C, 36% SAT-inert)
  2. Cold Continental (e.g., Minneapolis: -24 C winter + 35 C summer)
  3. Cool-Dry High-DTR Semi-Arid (e.g., Denver: 15-19 K daily swing)
  4. Mixed-Humid Temperate (e.g., Atlanta: balanced heat/econ/cool)
  5. Hot-Dry Desert (e.g., Phoenix: 40-46 C peaks + 12-17 K daily swing)
  6. Hot-Humid Equatorial Tropical (e.g., Singapore: 25-34 C, 5.8 K DTR, 98% cooling)
"""

from __future__ import annotations

import math

import numpy as np

from .types import (
    ClimateProfile,
    ClimateState,
    DecodedObs,
    HS348PhysARXConfig,
    IndexMaps,
)

# Below -6.8 C (266.35 K), 70% recirculated 294 K air + 30% OAT is <= 285 K (SAT inert)
_SAT_INERT_OAT_K = 266.35
_ALPHA_24H = 1.0 / 288.0
_ALPHA_72H = 1.0 / 864.0
_ALPHA_DAY = 0.35


def init_climate_state() -> ClimateState:
    """Create fresh episode-local climate tracker state."""
    return ClimateState()


def _neutral_profile(oat_cur: float, cfg: HS348PhysARXConfig) -> ClimateProfile:
    """Static baseline profile when `cfg.enable_climate_adaptation` is False."""
    return ClimateProfile(
        s_cold=0.0,
        s_hot=0.0,
        s_dtr=0.0,
        oat_ema_24h=oat_cur,
        dtr_est_k=10.0,
        daily_max_est_k=oat_cur + 5.0,
        standby_min_k=cfg.standby_min_k,
        standby_max_k=cfg.standby_max_k,
        precond_max_heat_hours=cfg.precond_max_heat_hours,
        precond_max_cool_hours=cfg.precondition_hours,
        arctic_ramp_exponent=cfg.arctic_ramp_exponent,
        heat_guard_hours=cfg.guard_first_service_hours,
        cool_guard_hours=cfg.guard_first_service_hours,
        heat_guard_limit_k=cfg.heat_guard_limit_k,
        cool_guard_limit_k=cfg.cool_guard_limit_k,
        eod_taper_margin_k=cfg.eod_taper_margin_k,
    )


def update_climate_profile(
    state: ClimateState,
    dec: DecodedObs,
    idx: IndexMaps,
    cfg: HS348PhysARXConfig,
) -> ClimateProfile:
    """Update rolling OAT statistics causally and emit smooth climate-adapted parameters."""
    oat_cur = float(np.mean(dec.outside_ahu)) if dec.outside_ahu.size else 290.0
    if not math.isfinite(oat_cur):
        oat_cur = state.oat_ema_24h

    if not cfg.enable_climate_adaptation:
        return _neutral_profile(oat_cur, cfg)

    h_int = dec.hour_int % 24
    wd = dec.weekday
    h_float = dec.hour_float

    if not state.initialized:
        state.initialized = True
        state.oat_ema_24h = oat_cur
        state.oat_ema_72h = oat_cur
        state.day_min_k = oat_cur
        state.day_max_k = oat_cur
        state.day_steps = 1
        state.daily_min_ema_k = oat_cur - 4.0
        state.daily_max_ema_k = oat_cur + 4.0
        state.dtr_ema_k = 8.0
        state.hourly_min_ring[h_int] = oat_cur
        state.hourly_max_ring[h_int] = oat_cur
        state.frac_sat_inert = 1.0 if oat_cur < _SAT_INERT_OAT_K else 0.0
        state.frac_cooling = 1.0 if oat_cur > idx.comfort_band[1] else 0.0
        state.frac_heating = 1.0 if oat_cur < idx.comfort_band[0] - 8.0 else 0.0
        state.last_hour_int = h_int
        state.last_weekday = wd
        state.last_hour_float = h_float
    else:
        # 1. Daily rollover: commit completed day's min/max/DTR if >= 12 hours observed
        if wd != state.last_weekday or h_float < state.last_hour_float - 1.0:
            if state.day_steps >= 144 and state.day_max_k >= state.day_min_k:
                day_dtr = float(np.clip(state.day_max_k - state.day_min_k, 0.5, 35.0))
                state.dtr_ema_k = (1.0 - _ALPHA_DAY) * state.dtr_ema_k + _ALPHA_DAY * day_dtr
                state.daily_max_ema_k = (
                    (1.0 - _ALPHA_DAY) * state.daily_max_ema_k + _ALPHA_DAY * state.day_max_k
                )
                state.daily_min_ema_k = (
                    (1.0 - _ALPHA_DAY) * state.daily_min_ema_k + _ALPHA_DAY * state.day_min_k
                )
            state.day_min_k = oat_cur
            state.day_max_k = oat_cur
            state.day_steps = 1
        else:
            if oat_cur < state.day_min_k:
                state.day_min_k = oat_cur
            if oat_cur > state.day_max_k:
                state.day_max_k = oat_cur
            state.day_steps += 1

        # 2. 24-hour hourly ring buffer (resets slot on hour transition)
        if h_int != state.last_hour_int:
            state.hourly_min_ring[h_int] = oat_cur
            state.hourly_max_ring[h_int] = oat_cur
        else:
            prev_lo = state.hourly_min_ring[h_int]
            prev_hi = state.hourly_max_ring[h_int]
            state.hourly_min_ring[h_int] = (
                oat_cur if not math.isfinite(prev_lo) or oat_cur < prev_lo else prev_lo
            )
            state.hourly_max_ring[h_int] = (
                oat_cur if not math.isfinite(prev_hi) or oat_cur > prev_hi else prev_hi
            )

        # 3. Rolling EMAs
        state.oat_ema_24h = (1.0 - _ALPHA_24H) * state.oat_ema_24h + _ALPHA_24H * oat_cur
        state.oat_ema_72h = (1.0 - _ALPHA_72H) * state.oat_ema_72h + _ALPHA_72H * oat_cur
        state.frac_sat_inert = (1.0 - _ALPHA_24H) * state.frac_sat_inert + _ALPHA_24H * (
            1.0 if oat_cur < _SAT_INERT_OAT_K else 0.0
        )
        state.frac_cooling = (1.0 - _ALPHA_24H) * state.frac_cooling + _ALPHA_24H * (
            1.0 if oat_cur > idx.comfort_band[1] else 0.0
        )
        state.frac_heating = (1.0 - _ALPHA_24H) * state.frac_heating + _ALPHA_24H * (
            1.0 if oat_cur < idx.comfort_band[0] - 8.0 else 0.0
        )
        state.last_hour_int = h_int
        state.last_weekday = wd
        state.last_hour_float = h_float

    # Combine 24h ring buffer (fast day-1 signal) with multi-day EMA
    valid_ring = np.isfinite(state.hourly_min_ring) & np.isfinite(state.hourly_max_ring)
    n_hours = int(np.count_nonzero(valid_ring))
    if n_hours >= 12:
        ring_min = float(np.min(state.hourly_min_ring[valid_ring]))
        ring_max = float(np.max(state.hourly_max_ring[valid_ring]))
        ring_dtr = float(np.clip(ring_max - ring_min, 0.5, 35.0))
        dtr_est = 0.5 * state.dtr_ema_k + 0.5 * ring_dtr
        daily_max_est = max(0.5 * state.daily_max_ema_k + 0.5 * ring_max, state.day_max_k)
    else:
        dtr_est = state.dtr_ema_k
        daily_max_est = max(state.daily_max_ema_k, state.day_max_k)

    # Smooth severity indices in [0, 1] (zero discontinuous jumps)
    t_cold_ref = min(state.oat_ema_24h, 0.5 * (state.oat_ema_24h + oat_cur))
    s_cold = float(
        np.clip(
            (cfg.climate_cold_ref_k - t_cold_ref) / max(cfg.climate_cold_span_k, 1.0),
            0.0,
            1.0,
        )
    )
    t_hot_ref = max(state.oat_ema_24h, 0.5 * (state.oat_ema_24h + daily_max_est))
    s_hot = float(
        np.clip(
            (t_hot_ref - cfg.climate_hot_ref_k) / max(cfg.climate_hot_span_k, 1.0),
            0.0,
            1.0,
        )
    )
    s_dtr = float(
        np.clip(
            (dtr_est - cfg.econ_flush_dtr_onset_k) / max(cfg.econ_flush_dtr_span_k, 1.0),
            0.0,
            1.0,
        )
    )

    standby_min_eff = float(
        np.clip(
            cfg.standby_min_k + cfg.climate_standby_min_cold_boost_k * s_cold,
            cfg.standby_min_k,
            idx.eco_band[0] - 2.0,
        )
    )
    standby_max_eff = float(
        np.clip(
            cfg.standby_max_k - cfg.climate_standby_max_hot_drop_k * s_hot,
            idx.eco_band[1] + 2.0,
            cfg.standby_max_k,
        )
    )
    precond_max_heat_eff = float(
        cfg.precond_max_heat_hours + cfg.climate_precond_heat_cold_boost_h * s_cold
    )
    precond_max_cool_eff = float(
        cfg.precondition_hours
        + max(0.0, cfg.precond_max_cool_hours - cfg.precondition_hours) * s_hot
    )
    arctic_exp_eff = float(
        np.clip(cfg.arctic_ramp_exponent - cfg.climate_arctic_exp_cold_drop * s_cold, 0.45, 1.0)
    )
    heat_guard_h_eff = float(cfg.guard_first_service_hours + cfg.climate_guard_hours_boost * s_cold)
    cool_guard_h_eff = float(cfg.guard_first_service_hours + cfg.climate_guard_hours_boost * s_hot)
    heat_guard_lim_eff = float(cfg.heat_guard_limit_k + cfg.climate_guard_limit_boost_k * s_cold)
    cool_guard_lim_eff = float(cfg.cool_guard_limit_k + cfg.climate_guard_limit_boost_k * s_hot)
    eod_taper_margin_eff = float(
        cfg.eod_taper_margin_k + cfg.climate_eod_taper_cold_boost_k * s_cold
    )

    return ClimateProfile(
        s_cold=s_cold,
        s_hot=s_hot,
        s_dtr=s_dtr,
        oat_ema_24h=state.oat_ema_24h,
        dtr_est_k=dtr_est,
        daily_max_est_k=daily_max_est,
        standby_min_k=standby_min_eff,
        standby_max_k=standby_max_eff,
        precond_max_heat_hours=precond_max_heat_eff,
        precond_max_cool_hours=precond_max_cool_eff,
        arctic_ramp_exponent=arctic_exp_eff,
        heat_guard_hours=heat_guard_h_eff,
        cool_guard_hours=cool_guard_h_eff,
        heat_guard_limit_k=heat_guard_lim_eff,
        cool_guard_limit_k=cool_guard_lim_eff,
        eod_taper_margin_k=eod_taper_margin_eff,
    )
