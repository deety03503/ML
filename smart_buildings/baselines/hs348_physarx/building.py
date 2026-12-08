"""Layer 3b: Causal Online Building-Construction & Geometry Adapter.

Identifies the building's physical construction archetype purely online from
public geometry (`zone_map`/`floor_plan`) and learned per-zone RLS coefficients
(`ref_theta`, `arx_theta`) — with ZERO building IDs or hidden metadata:

  1. Thermal Mass / Fabric Inertia (`s_heavy`, `s_light`):
     - Inferred from `gain_ratio = median(ref_theta[:, 5] / ref_prior)`:
       heavy_masonry (`< 0.85`, slow response, long slab memory) vs
       medium_concrete (`~1.0`) vs light_steel_frame / curtain_wall (`> 1.25`, fast).
  2. Envelope Leakiness (`s_leaky`, `s_tight`):
     - Because `ref_theta[:, 1] = g_i * UA_actual_i * 0.020` and `ref_theta[:, 5] = g_i`,
       the ratio `(ref_theta[:, 1] / ref_theta[:, 5]) / (zone_ua_ext * 0.020)` cancels
       thermal capacitance and directly measures `U_actual / U_prior (1.30 W/m^2K)`:
       heavy_masonry (`~0.80`) vs medium_concrete (`~1.00`) vs
       light_steel_frame (`~1.22`) vs curtain_wall (`~1.60`).

Smoothly adapts `slow_tau_steps`, pre-conditioning safety/lead times, standby shifts,
High-DTR free-economizer flush gain (disabled on massless leaky curtain walls),
ARX slab-guard authority, and non-stable comfort margin protection.
"""

from __future__ import annotations

import math

import numpy as np

from .types import (
    BuildingProfile,
    BuildingState,
    ClimateProfile,
    GeometryPriors,
    HS348PhysARXConfig,
    IndexMaps,
    ObserverState,
)

_EMA_ALPHA = 1.0 / 48.0


def init_building_state(idx: IndexMaps, geom: GeometryPriors) -> BuildingState:
    """Extract static geometry fingerprints once at episode reset."""
    areas = np.maximum(geom.zone_area, 1.0)
    ua = np.maximum(geom.zone_ua_ext, 0.0)
    ext_mask = ua > 1.0
    max_grp = max((int(g.size) for g in idx.groups), default=0)
    return BuildingState(
        mean_area_m2=float(np.mean(areas)),
        perimeter_ratio=float(np.mean(ext_mask)),
        mean_exposure_w_per_m2k=float(np.mean(ua / areas)),
        door_coupling_ratio=float(np.mean(geom.has_neighbors)),
        max_group_size=max_grp,
        ext_zone_mask=ext_mask,
    )


def _neutral_building_profile(cfg: HS348PhysARXConfig) -> BuildingProfile:
    """Static baseline profile when `cfg.enable_building_adaptation` is False."""
    return BuildingProfile(
        s_heavy=0.0,
        s_light=0.0,
        s_leaky=0.0,
        s_tight=0.0,
        gain_ratio_ema=1.0,
        u_ratio_ema=1.0,
        confidence=0.0,
        slow_tau_steps=cfg.slow_tau_steps,
        precond_safety_scale=1.0,
        econ_flush_scale=1.0,
        guard_limit_scale=1.0,
        guard_hours_scale=1.0,
        standby_min_shift_k=0.0,
        standby_max_shift_k=0.0,
        leaky_margin_boost_k=0.0,
    )


def update_building_profile(
    state: BuildingState,
    obs_state: ObserverState,
    climate: ClimateProfile,
    step_count: int,
    geom: GeometryPriors,
    cfg: HS348PhysARXConfig,
) -> BuildingProfile:
    """Update online construction fingerprints from RLS state and emit BuildingProfile."""
    if not cfg.enable_building_adaptation:
        return _neutral_building_profile(cfg)

    # Smooth confidence ramp: 0 during initial warmup, 1 after building_full_conf_steps
    span = max(1.0, float(cfg.building_full_conf_steps - cfg.building_warmup_steps))
    conf = float(np.clip((step_count - cfg.building_warmup_steps) / span, 0.0, 1.0))
    state.confidence = conf

    if step_count >= cfg.building_warmup_steps:
        # 1. Thermal mass axis: learned HVAC gain relative to medium_concrete geometry prior
        prior_g = np.maximum(obs_state.ref_prior, 1.0e-4)
        cur_g = obs_state.ref_theta[:, 5]
        valid_g = np.isfinite(cur_g) & (cur_g > 1.0e-4)
        if bool(np.any(valid_g)):
            gain_ratio_now = float(np.clip(np.median(cur_g[valid_g] / prior_g[valid_g]), 0.35, 2.5))
            state.gain_ratio_ema = (1.0 - _EMA_ALPHA) * state.gain_ratio_ema + _EMA_ALPHA * gain_ratio_now

        # 2. Envelope U-value axis (capacitance-invariant):
        #    (theta_1 / theta_5) / (zone_ua_ext * 0.020) == U_actual / 1.30
        ext = state.ext_zone_mask & valid_g & np.isfinite(obs_state.ref_theta[:, 1])
        if bool(np.any(ext)):
            ua_prior_scaled = np.maximum(geom.zone_ua_ext[ext] * 20.0e-3, 1.0e-4)
            u_ratios = (obs_state.ref_theta[ext, 1] / cur_g[ext]) / ua_prior_scaled
            u_finite = u_ratios[np.isfinite(u_ratios) & (u_ratios > 0.0)]
            if u_finite.size:
                u_ratio_now = float(np.clip(np.median(u_finite), 0.40, 2.5))
                state.u_ratio_ema = (1.0 - _EMA_ALPHA) * state.u_ratio_ema + _EMA_ALPHA * u_ratio_now

        # 3. ARX slab retention signal when gated zones are active
        if obs_state.arx_updates >= cfg.min_gate_steps and bool(np.any(obs_state.storage_gate)):
            ret_vals = obs_state.arx_theta[obs_state.storage_gate, 2]
            ret_fin = ret_vals[np.isfinite(ret_vals)]
            if ret_fin.size:
                ret_now = float(np.clip(np.median(ret_fin), 0.0, 0.99))
                state.arx_ret_ema = (1.0 - _EMA_ALPHA) * state.arx_ret_ema + _EMA_ALPHA * ret_now

    # Smooth severity indices in [0, 1]
    g_ema = state.gain_ratio_ema
    u_ema = state.u_ratio_ema
    if not math.isfinite(g_ema):
        g_ema = 1.0
    if not math.isfinite(u_ema):
        u_ema = 1.0

    s_heavy = conf * float(np.clip((1.0 - g_ema) / 0.35, 0.0, 1.0))
    s_light = conf * float(np.clip((g_ema - 1.05) / 0.55, 0.0, 1.0))
    s_leaky = conf * float(np.clip((u_ema - 1.05) / 0.55, 0.0, 1.0))
    s_tight = conf * float(np.clip((0.95 - u_ema) / 0.25, 0.0, 1.0))

    # 1. Adaptive slow thermal mass time constant [steps]
    slow_tau = float(
        np.clip(
            cfg.slow_tau_steps
            * (
                1.0
                + cfg.building_slow_tau_heavy_boost * s_heavy
                - cfg.building_slow_tau_light_drop * s_light
            ),
            cfg.building_slow_tau_min_steps,
            cfg.building_slow_tau_max_steps,
        )
    )

    # 2. Pre-conditioning safety/lead-time scale (earlier for heavy masonry, leaner for light)
    precond_scale = float(
        np.clip(
            1.0
            + cfg.building_precond_heavy_boost * s_heavy
            - cfg.building_precond_light_drop * s_light,
            0.75,
            1.25,
        )
    )

    # 3. Free-economizer morning flush scale:
    #    Strong on heavy/medium thermal mass; smoothly turns OFF on massless leaky curtain walls
    econ_flush_scale = float(
        np.clip(1.0 + 0.30 * s_heavy - 0.65 * s_leaky - 0.35 * s_light, 0.0, 1.30)
    )

    # 4. ARX slab-guard authority & window scaling
    guard_limit_scale = float(
        np.clip(
            1.0
            + cfg.building_guard_limit_heavy_boost * s_heavy
            - cfg.building_guard_limit_light_drop * s_light,
            0.80,
            1.25,
        )
    )
    guard_hours_scale = float(
        np.clip(
            1.0
            + cfg.building_guard_hours_heavy_boost * s_heavy
            - cfg.building_guard_hours_light_drop * s_light,
            0.80,
            1.30,
        )
    )

    # 5. Standby shifts interacting with climate severity:
    #    - Heavy masonry in severe cold/heat: tighter standby to prevent unrecoverable slab soak
    #    - Leaky lightweight building in mild/moderate cold: slightly deeper night setback saves UA loss
    standby_min_shift = float(
        cfg.building_standby_min_heavy_cold_boost_k * s_heavy * climate.s_cold
        - cfg.building_standby_min_leaky_drop_k * s_leaky * s_light * (1.0 - climate.s_cold)
    )
    standby_max_shift = float(
        -cfg.building_standby_max_heavy_hot_drop_k * s_heavy * climate.s_hot
    )

    # 6. Extra margin protection for non-stable zones on leaky weather-tracking facades
    leaky_margin_boost = float(cfg.building_leaky_margin_boost_k * s_leaky)

    return BuildingProfile(
        s_heavy=s_heavy,
        s_light=s_light,
        s_leaky=s_leaky,
        s_tight=s_tight,
        gain_ratio_ema=g_ema,
        u_ratio_ema=u_ema,
        confidence=conf,
        slow_tau_steps=slow_tau,
        precond_safety_scale=precond_scale,
        econ_flush_scale=econ_flush_scale,
        guard_limit_scale=guard_limit_scale,
        guard_hours_scale=guard_hours_scale,
        standby_min_shift_k=standby_min_shift,
        standby_max_shift_k=standby_max_shift,
        leaky_margin_boost_k=leaky_margin_boost,
    )
