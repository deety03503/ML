"""Layer 4: Exact-reward band-targeting air-side optimizer and ARX cold-slab heat guard."""

from __future__ import annotations

import math

import numpy as np

from .observer import storage_temperature_step
from .types import (
    AHU_MAX_FLOW_M3S,
    AIR_CAPACITY,
    CAP_WATER,
    COOLING_COP,
    DESIGN_PRESSURE,
    FAN_EFF,
    HWS_MAX_DP_BAR,
    KV_MAX_M3S_PER_SQRT_BAR,
    MAX_DISCHARGE_K,
    MAX_RECIRCULATION,
    MIN_DAMPER,
    MIN_PRESSURE,
    PROD_DEV_REF_K,
    PUMP_PA_OVER_EFF,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
    WATER_TEMP_MAX_K,
    WATER_TEMP_MIN_K,
    WATER_VALVE_CAP_MAX,
    AHUChoice,
    AirSearchCache,
    BandDecision,
    GeometryPriors,
    HydronicContext,
    IndexMaps,
    ObserverState,
    PhysARXHSConfig,
)

_INV_PROD_DEV_REF = 1.0 / PROD_DEV_REF_K
_INV_KV_MAX = 1.0 / KV_MAX_M3S_PER_SQRT_BAR
_INV_FAN_EFF = 1.0 / FAN_EFF
_INV_COOLING_COP = 1.0 / COOLING_COP
_INV_DESIGN_PRESSURE = 1.0 / DESIGN_PRESSURE
_INV_AIR_CAPACITY = 1.0 / AIR_CAPACITY
_INV_CAP_WATER = 1.0 / CAP_WATER


def build_air_search_cache(cfg: PhysARXHSConfig) -> AirSearchCache:
    """Precompute static supply-air and economizer recirculation candidate arrays."""
    step = max(float(cfg.sat_grid_step_k), 0.05)
    sat_base = np.arange(SUPPLY_AIR_MIN_K, SUPPLY_AIR_MAX_K + 1.0e-6, step, dtype=np.float64)
    base_sp = np.empty(2 * (sat_base.size + 1), dtype=np.float64)
    base_sp[: 2 * sat_base.size] = np.repeat(sat_base, 2)
    base_sp[-2:] = SUPPLY_AIR_MAX_K

    raw_ratios = np.asarray(cfg.recirc_grid, dtype=np.float64) if cfg.recirc_grid else np.empty(0, dtype=np.float64)
    valid_ratios = raw_ratios[(raw_ratios >= 0.0) & (raw_ratios < MAX_RECIRCULATION)]
    return AirSearchCache(
        sat_base_targets=sat_base,
        base_setpoints_template=base_sp,
        recirc_grid_arr=valid_ratios,
        recirc_sp_arr=np.full(valid_ratios.size, SUPPLY_AIR_MAX_K, dtype=np.float64),
        warm_oa_sp=np.array([SUPPLY_AIR_MAX_K], dtype=np.float64),
        warm_oa_rc=np.array([0.0], dtype=np.float64),
    )


def _s_exact_dev(violation: np.ndarray) -> np.ndarray:
    """Exact two-piece linear-quadratic productivity shortfall s_exact(v)."""
    out = violation * _INV_PROD_DEV_REF
    if violation.size and float(np.max(violation)) > PROD_DEV_REF_K:
        ex = np.maximum(violation - PROD_DEV_REF_K, 0.0) * _INV_PROD_DEV_REF
        out = np.where(violation <= PROD_DEV_REF_K, out, 1.0 + ex * ex)
    return out


def _operating_points(
    inside: float,
    t_free: np.ndarray,
    lo_g: np.ndarray,
    hi_g: np.ndarray,
    outside: float,
    cache: AirSearchCache,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate ~92 (T_sp, recirc) candidates: 84 base + up to 7 econ + 1 warm-OA."""
    dyn_target = float(np.clip(float(np.min(hi_g)) - 1.5, SUPPLY_AIR_MIN_K, SUPPLY_AIR_MAX_K))
    n_base = cache.sat_base_targets.size
    n_sp = cache.base_setpoints_template.size

    setpoint = cache.base_setpoints_template.copy()
    setpoint[-2] = dyn_target
    setpoint[-1] = dyn_target
    recirc = np.full(n_sp, MAX_RECIRCULATION, dtype=np.float64)

    finite_air = math.isfinite(inside) and math.isfinite(outside)
    cool_econ = finite_air and (outside < inside - 0.5)
    if cool_econ:
        inv_span = 1.0 / max(inside - outside, 1.0e-6)
        recirc[1 : 2 * n_base : 2] = np.clip(
            (cache.sat_base_targets - outside) * inv_span, 0.0, MAX_RECIRCULATION
        )
        recirc[-1] = min(max((dyn_target - outside) * inv_span, 0.0), MAX_RECIRCULATION)

    extra_rc_econ: np.ndarray | None = None
    if cool_econ and cache.recirc_grid_arr.size:
        orig_mixed = recirc * inside + (1.0 - recirc) * outside
        orig_supply = np.minimum(orig_mixed, setpoint)
        ratios = cache.recirc_grid_arr
        mixed_extra = ratios * inside + (1.0 - ratios) * outside
        feasible = (
            (mixed_extra >= float(np.min(orig_supply)))
            & (mixed_extra <= float(np.max(orig_supply)))
            & (mixed_extra <= SUPPLY_AIR_MAX_K)
        )
        if bool(np.any(feasible)):
            extra_rc_econ = ratios[feasible]

    add_warm_oa = finite_air and (outside > inside + 0.5) and bool(np.any(t_free < lo_g))

    if extra_rc_econ is None and not add_warm_oa:
        return setpoint, recirc

    n_econ = extra_rc_econ.size if extra_rc_econ is not None else 0
    n_tot = n_sp + n_econ + (1 if add_warm_oa else 0)
    sp_all = np.empty(n_tot, dtype=np.float64)
    rc_all = np.empty(n_tot, dtype=np.float64)
    sp_all[:n_sp] = setpoint
    rc_all[:n_sp] = recirc
    pos = n_sp
    if extra_rc_econ is not None:
        sp_all[pos : pos + n_econ] = SUPPLY_AIR_MAX_K
        rc_all[pos : pos + n_econ] = extra_rc_econ
        pos += n_econ
    if add_warm_oa:
        sp_all[pos] = SUPPLY_AIR_MAX_K
        rc_all[pos] = 0.0
    return sp_all, rc_all


def _invert_band_airflow(
    supply: np.ndarray,
    hi_g: np.ndarray,
    cool_need: np.ndarray,
    heating_flow_base: np.ndarray,
    has_cool: bool,
    has_heat: bool,
    capacity: np.ndarray,
    inv_capacity: np.ndarray,
    water_temp_k: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analytically invert cooling/heating airflow, static pressure, and dampers."""
    sa = supply[:, None]
    water_gap = np.maximum(water_temp_k - sa, 0.0)
    max_water_heat = WATER_VALVE_CAP_MAX * water_gap

    if has_cool and has_heat:
        cooling_flow = (cool_need[None, :] * _INV_AIR_CAPACITY) / np.maximum(hi_g[None, :] - sa, 0.05)
        max_heating_flow = (max_water_heat * _INV_AIR_CAPACITY) / np.maximum(MAX_DISCHARGE_K - sa, 0.1)
        heating_flow = np.minimum(heating_flow_base[None, :], max_heating_flow)
        needed_flow = np.maximum(cooling_flow, heating_flow)
    elif has_cool:
        needed_flow = (cool_need[None, :] * _INV_AIR_CAPACITY) / np.maximum(hi_g[None, :] - sa, 0.05)
    elif has_heat:
        max_heating_flow = (max_water_heat * _INV_AIR_CAPACITY) / np.maximum(MAX_DISCHARGE_K - sa, 0.1)
        needed_flow = np.minimum(heating_flow_base[None, :], max_heating_flow)
    else:
        needed_flow = np.zeros((supply.size, capacity.size), dtype=np.float64)

    fraction = np.max(needed_flow * inv_capacity[None, :], axis=1)
    pressure = np.clip(DESIGN_PRESSURE * (fraction * fraction), MIN_PRESSURE, DESIGN_PRESSURE)
    pressure_ratio = np.sqrt(pressure * _INV_DESIGN_PRESSURE)
    v_max_cand = capacity[None, :] * pressure_ratio[:, None]
    dampers = np.clip(needed_flow / v_max_cand, MIN_DAMPER, 1.0)
    flow = dampers * v_max_cand
    return pressure, dampers, flow, v_max_cand, max_water_heat


def _apply_priority_flow_cap(
    dampers: np.ndarray,
    flow: np.ndarray,
    v_max_cand: np.ndarray,
    lo_g: np.ndarray,
    hi_g: np.ndarray,
    t_free: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce sum(flow) <= AHU_MAX_FLOW_M3S by curtailing lowest-priority zones first."""
    total_flow = np.sum(flow, axis=1)
    over_idx = np.flatnonzero(total_flow > AHU_MAX_FLOW_M3S + 1.0e-9)
    if over_idx.size == 0:
        return dampers, flow

    d_out = dampers.copy()
    f_out = flow.copy()
    v_min_cand = MIN_DAMPER * v_max_cand
    prio = np.maximum(np.maximum(lo_g - t_free, t_free - hi_g), 0.0)
    order = np.argsort(prio, kind="mergesort")

    for c_idx in over_idx:
        excess = float(total_flow[c_idx] - AHU_MAX_FLOW_M3S)
        for z_idx in order:
            if excess <= 1.0e-9:
                break
            headroom = float(f_out[c_idx, z_idx] - v_min_cand[c_idx, z_idx])
            if headroom > 0.0:
                cut = min(excess, headroom)
                f_out[c_idx, z_idx] -= cut
                d_out[c_idx, z_idx] = min(
                    max(f_out[c_idx, z_idx] / max(float(v_max_cand[c_idx, z_idx]), 1.0e-9), MIN_DAMPER),
                    1.0,
                )
                excess -= cut
        new_sum = float(np.sum(f_out[c_idx]))
        if new_sum > AHU_MAX_FLOW_M3S + 1.0e-9:
            f_out[c_idx] *= AHU_MAX_FLOW_M3S / new_sum

    return d_out, f_out


def _choose_ahu_plain(
    t_g: np.ndarray,
    d_g: np.ndarray,
    lo_g: np.ndarray,
    hi_g: np.ndarray,
    capacity: np.ndarray,
    response: np.ndarray,
    area_weights: np.ndarray,
    outside: float,
    water_temp_k: float,
    lam_elec: float,
    lam_gas: float,
    w_comf: float,
    cache: AirSearchCache,
    cfg: PhysARXHSConfig,
) -> AHUChoice:
    """Evaluate all (T_sp, recirc) candidates against the exact reward-aligned objective."""
    n_g = t_g.size
    t_free = t_g + d_g
    inside_init = float(np.dot(area_weights, t_g))

    # Exact zero-violation fast short-circuit: when every zone floats inside [lo_g, hi_g],
    # off_objective == 0.0 is strictly less than every ON candidate (since P_fan > 0).
    off_below = np.maximum(lo_g - t_free, 0.0)
    off_above = np.maximum(t_free - hi_g, 0.0)
    has_heat = float(np.max(off_below)) > 0.0
    has_cool = float(np.max(off_above)) > 0.0
    if not has_heat and not has_cool:
        mixed_off = MAX_RECIRCULATION * inside_init + (1.0 - MAX_RECIRCULATION) * outside
        return AHUChoice(
            run=0,
            pressure=0.0,
            setpoint=SUPPLY_AIR_MAX_K,
            recirc=MAX_RECIRCULATION,
            damper=np.full(n_g, MIN_DAMPER, dtype=np.float64),
            conductance=np.zeros(n_g, dtype=np.float64),
            supply=np.full(n_g, mixed_off, dtype=np.float64),
            reheat=np.zeros(n_g, dtype=np.float64),
            required_water_k=WATER_TEMP_MIN_K,
            reheat_sum_w=0.0,
            predicted=t_free.copy(),
            elec_power_w=0.0,
            chiller_power_w=0.0,
            comfort_penalty=0.0,
            heat_guard_used=False,
        )

    setpoint, recirc = _operating_points(inside_init, t_free, lo_g, hi_g, outside, cache)

    inv_resp_kw = 1000.0 / response
    inv_capacity = 1.0 / capacity
    cool_need = off_above * inv_resp_kw
    heat_need = off_below * inv_resp_kw
    heating_flow_base = (heat_need * _INV_AIR_CAPACITY) / np.maximum(MAX_DISCHARGE_K - lo_g, 0.5)

    # Pass 1: Area-weighted return air mixing
    mixed = recirc * inside_init + (1.0 - recirc) * outside
    supply = np.minimum(mixed, setpoint)
    pressure, dampers, flow, v_max_cand, max_water_heat = _invert_band_airflow(
        supply, hi_g, cool_need, heating_flow_base, has_cool, has_heat, capacity, inv_capacity, water_temp_k
    )

    # Pass 2: Flow-weighted return air refinement when zone spread exceeds threshold
    if float(np.ptp(t_g)) > cfg.pass2_spread_thresh_k:
        flow_sum = np.sum(flow, axis=1)
        inside_2 = (flow @ t_g) / np.maximum(flow_sum, 1.0e-12)
        mixed_2 = recirc * inside_2 + (1.0 - recirc) * outside
        supply_2 = np.minimum(mixed_2, setpoint)
        mixed = mixed_2
        if float(np.max(np.abs(supply_2 - supply))) > 1.0e-4:
            supply = supply_2
            pressure, dampers, flow, v_max_cand, max_water_heat = _invert_band_airflow(
                supply,
                hi_g,
                cool_need,
                heating_flow_base,
                has_cool,
                has_heat,
                capacity,
                inv_capacity,
                water_temp_k,
            )

    # Priority flow-cap water-filling enforcing sum(flow) <= AHU_MAX_FLOW_M3S
    dampers, flow = _apply_priority_flow_cap(dampers, flow, v_max_cand, lo_g, hi_g, t_free)

    # Post-curtailment conductance, reheat, and implicit thermal prediction
    sa = supply[:, None]
    conductance = flow * AIR_CAPACITY
    wanted_reheat = np.maximum(
        (lo_g[None, :] - t_free[None, :]) * inv_resp_kw[None, :]
        + conductance * (lo_g[None, :] - sa),
        0.0,
    )
    gain_row = response[None, :] * 1.0e-3
    any_reheat = float(np.max(wanted_reheat)) > 0.0
    if any_reheat:
        reheat_limit = np.minimum(
            conductance * np.maximum(MAX_DISCHARGE_K - sa, 0.0),
            max_water_heat,
        )
        reheat = np.minimum(wanted_reheat, reheat_limit)
        predicted = (t_free[None, :] + gain_row * (conductance * sa + reheat)) / (
            1.0 + gain_row * conductance
        )
    else:
        reheat = np.zeros_like(conductance)
        predicted = (t_free[None, :] + gain_row * (conductance * sa)) / (
            1.0 + gain_row * conductance
        )

    # Exact reward-aligned objective (reward-regret units)
    violation = np.maximum(lo_g[None, :] - predicted, 0.0) + np.maximum(
        predicted - hi_g[None, :], 0.0
    )
    thermal_penalty = np.sum(
        _s_exact_dev(violation) + cfg.quad_tiebreak * (violation * violation),
        axis=1,
    )

    total_flow = np.sum(flow, axis=1)
    p_fan = total_flow * pressure * (2.0 - recirc) * _INV_FAN_EFF
    p_chill = total_flow * AIR_CAPACITY * np.maximum(mixed - supply, 0.0) * _INV_COOLING_COP
    if any_reheat:
        v_w = (reheat * _INV_CAP_WATER) / np.maximum(water_temp_k - sa, 1.0)
        dp_est = np.clip((np.max(v_w, axis=1) * _INV_KV_MAX) ** 2, 0.0, HWS_MAX_DP_BAR)
        p_pump = PUMP_PA_OVER_EFF * np.sum(v_w, axis=1) * dp_est
        elec_power = p_fan + p_chill + p_pump
        q_gas = np.sum(reheat, axis=1)
        objective = lam_elec * elec_power + lam_gas * q_gas + w_comf * thermal_penalty
    else:
        elec_power = p_fan + p_chill
        objective = lam_elec * elec_power + w_comf * thermal_penalty

    # Direct ON vs OFF comparison (zero dwell lock)
    off_violation = off_below + off_above
    off_penalty = float(
        np.sum(_s_exact_dev(off_violation) + cfg.quad_tiebreak * (off_violation * off_violation))
    )
    off_objective = w_comf * off_penalty

    best = int(np.argmin(objective))
    if off_objective <= float(objective[best]):
        return AHUChoice(
            run=0,
            pressure=0.0,
            setpoint=SUPPLY_AIR_MAX_K,
            recirc=MAX_RECIRCULATION,
            damper=np.full(n_g, MIN_DAMPER, dtype=np.float64),
            conductance=np.zeros(n_g, dtype=np.float64),
            supply=np.full(n_g, float(mixed[best]), dtype=np.float64),
            reheat=np.zeros(n_g, dtype=np.float64),
            required_water_k=WATER_TEMP_MIN_K,
            reheat_sum_w=0.0,
            predicted=t_free.copy(),
            elec_power_w=0.0,
            chiller_power_w=0.0,
            comfort_penalty=off_penalty,
            heat_guard_used=False,
        )

    best_reheat = reheat[best].copy() if any_reheat else np.zeros(n_g, dtype=np.float64)
    return AHUChoice(
        run=1,
        pressure=float(pressure[best]),
        setpoint=float(setpoint[best]),
        recirc=float(recirc[best]),
        damper=dampers[best].copy(),
        conductance=conductance[best].copy(),
        supply=np.full(n_g, float(supply[best]), dtype=np.float64),
        reheat=best_reheat,
        required_water_k=WATER_TEMP_MIN_K,
        reheat_sum_w=float(np.sum(best_reheat)) if any_reheat else 0.0,
        predicted=predicted[best].copy(),
        elec_power_w=float(elec_power[best]),
        chiller_power_w=float(p_chill[best]),
        comfort_penalty=float(thermal_penalty[best]),
        heat_guard_used=False,
    )


def _heating_target_increment(
    shortfall: np.ndarray,
    reference_response: np.ndarray,
    forecast_response: np.ndarray,
    conductance: np.ndarray,
) -> np.ndarray:
    """Newton sensitivity target lift mapping ARX shortfall onto reference low target."""
    ref_gain = np.maximum(reference_response, 0.01) * 1.0e-3
    arx_gain = np.maximum(forecast_response, 0.01) * 1.0e-3
    sensitivity = (
        (arx_gain / ref_gain)
        * (1.0 + ref_gain * conductance)
        / (1.0 + arx_gain * conductance)
    )
    return shortfall / np.maximum(sensitivity, 0.1)


def _compute_required_water_k(
    t_g: np.ndarray,
    d_g: np.ndarray,
    lo_g: np.ndarray,
    capacity: np.ndarray,
    response: np.ndarray,
    choice: AHUChoice,
    cfg: PhysARXHSConfig,
) -> float:
    """Compute required water temperature from uncapped feasible reheat demand."""
    if choice.run == 0:
        return WATER_TEMP_MIN_K
    supply_g = choice.supply
    inv_resp_kw = 1000.0 / response
    deficit = lo_g - t_g - d_g
    heating_need = np.maximum(deficit, 0.0) * inv_resp_kw
    desired_flow = (heating_need * _INV_AIR_CAPACITY) / np.maximum(MAX_DISCHARGE_K - lo_g, 0.5)
    desired_conductance = np.maximum(
        choice.conductance,
        AIR_CAPACITY * np.minimum(desired_flow, capacity),
    )
    wanted_reheat = np.maximum(deficit * inv_resp_kw + desired_conductance * (lo_g - supply_g), 0.0)
    air_limit = desired_conductance * np.maximum(MAX_DISCHARGE_K - supply_g, 0.0)
    feasible_reheat = np.minimum(wanted_reheat, air_limit)
    active = feasible_reheat > 10.0
    if not bool(np.any(active)):
        return WATER_TEMP_MIN_K
    inv_max_water_cond = 1.0 / (WATER_VALVE_CAP_MAX * cfg.coil_capacity_headroom)
    targets = supply_g[active] + feasible_reheat[active] * inv_max_water_cond + cfg.water_target_headroom_k
    return float(np.clip(float(np.max(targets)), WATER_TEMP_MIN_K, WATER_TEMP_MAX_K))


def choose_ahu_action(
    ahu_index: int,
    group: np.ndarray,
    temperature: np.ndarray,
    free_drift: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    max_flow: np.ndarray,
    outside: float,
    water_temp_k: float,
    lam_elec: float,
    lam_gas: float,
    band: BandDecision,
    hyd_ctx: HydronicContext,
    obs_state: ObserverState,
    idx: IndexMaps,
    geom: GeometryPriors,
    cfg: PhysARXHSConfig,
    cache: AirSearchCache,
) -> AHUChoice:
    """Select optimal AHU operating point with ARX heat guard, load shifting, and water sizing."""
    if group.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return AHUChoice(
            run=0,
            pressure=0.0,
            setpoint=SUPPLY_AIR_MAX_K,
            recirc=MAX_RECIRCULATION,
            damper=empty,
            conductance=empty,
            supply=empty,
            reheat=empty,
            required_water_k=WATER_TEMP_MIN_K,
            reheat_sum_w=0.0,
            predicted=empty,
            elec_power_w=0.0,
            chiller_power_w=0.0,
            comfort_penalty=0.0,
            heat_guard_used=False,
            cool_guard_used=False,
            pulse_used=False,
            pulse_horizon=1,
            load_shift_used=False,
        )

    t_g = temperature[group]
    d_g = free_drift[group]
    lo_g = low[group]
    hi_g = high[group]
    capacity = np.maximum(max_flow[group], 1.0e-6)
    response = np.maximum(obs_state.ref_theta[group, 5], 1.0e-6)
    area_weights = geom.group_area_weights[ahu_index]
    w_comf = idx.w_comf_per_zone
    lam_gas_eff = lam_gas * hyd_ctx.effective_lam_gas_scale

    choice = _choose_ahu_plain(
        t_g,
        d_g,
        lo_g,
        hi_g,
        capacity,
        response,
        area_weights,
        outside,
        water_temp_k,
        lam_elec,
        lam_gas_eff,
        w_comf,
        cache,
        cfg,
    )

    if choice.run == 0:
        return choice

    lo_for_water = lo_g
    hi_safe = hi_g

    # Section 6.5: Symmetric ARX Slab Guards (Cold-Slab Heat Guard & Hot-Slab Cool Guard, first 2h)
    if (
        band.control_occupied
        and 0.0 <= band.elapsed_hours < cfg.heat_guard_hours
        and len(obs_state.history) > 0
        and obs_state.arx_observed is not None
        and cfg.heat_guard_passes > 0
    ):
        last_entry = obs_state.history[-1]
        prev_reheat_g = last_entry.reheat[group]
        prev_cond_g = last_entry.conductance[group]
        prev_sup_g = last_entry.supply[group]

        # 6.5a: Cold-Slab Heat Guard
        if bool(np.any(prev_reheat_g > cfg.heat_guard_prev_reheat_w)):
            arx_err_g = obs_state.arx_prefit_error[group]
            qualified = (
                obs_state.storage_gate[group]
                & np.isfinite(arx_err_g)
                & (arx_err_g < cfg.heat_guard_max_prior_error_k)
                & (prev_reheat_g > cfg.heat_guard_prev_reheat_w)
            )
            if bool(np.any(qualified)):
                prev_delta_g = t_g - obs_state.arx_observed[group]
                arx_theta_g = obs_state.arx_theta[group]
                arx_res_g = obs_state.arx_residual[group]
                phys_mode = band.physical_schedule_mode

                pred0 = storage_temperature_step(
                    t_g,
                    prev_delta_g,
                    prev_cond_g,
                    prev_sup_g,
                    prev_reheat_g,
                    choice.conductance,
                    choice.supply,
                    choice.reheat,
                    outside,
                    phys_mode,
                    arx_theta_g,
                    arx_res_g,
                )
                shortfall = np.maximum(lo_g - pred0, 0.0)
                eligible = (
                    qualified
                    & np.isfinite(pred0)
                    & (shortfall > cfg.heat_guard_min_disagreement_k)
                )
                if bool(np.any(eligible)):
                    best_choice = choice
                    best_loss = float(np.sum(shortfall[eligible]))
                    best_pred = pred0
                    cumulative = np.zeros(group.size, dtype=np.float64)
                    best_lift = cumulative.copy()
                    arx_denom = np.maximum(1.0 + arx_theta_g[:, 1] * 0.05, 0.1)
                    arx_resp_g = arx_theta_g[:, 5] / arx_denom
                    limit_k = float(cfg.heat_guard_limit_k)

                    for _ in range(cfg.heat_guard_passes):
                        gap = np.maximum(lo_g - best_pred, 0.0)
                        increment = _heating_target_increment(
                            gap, response, arx_resp_g, best_choice.conductance
                        )
                        cumulative = np.where(
                            eligible,
                            np.minimum(cumulative + np.clip(increment, 0.0, limit_k), limit_k),
                            0.0,
                        )
                        requested_lo_g = np.minimum(hi_g - 0.05, lo_g + cumulative)
                        candidate = _choose_ahu_plain(
                            t_g,
                            d_g,
                            requested_lo_g,
                            hi_g,
                            capacity,
                            response,
                            area_weights,
                            outside,
                            water_temp_k,
                            lam_elec,
                            lam_gas_eff,
                            w_comf,
                            cache,
                            cfg,
                        )
                        if candidate.run == 0:
                            break
                        revised = storage_temperature_step(
                            t_g,
                            prev_delta_g,
                            prev_cond_g,
                            prev_sup_g,
                            prev_reheat_g,
                            candidate.conductance,
                            candidate.supply,
                            candidate.reheat,
                            outside,
                            phys_mode,
                            arx_theta_g,
                            arx_res_g,
                        )
                        loss = float(np.sum(np.maximum(lo_g[eligible] - revised[eligible], 0.0)))
                        if not math.isfinite(loss) or loss >= best_loss - 1.0e-6:
                            break
                        best_choice = candidate
                        best_loss = loss
                        best_pred = revised
                        best_lift = cumulative.copy()

                    if best_choice is not choice:
                        choice = best_choice
                        choice.heat_guard_used = True
                        lo_for_water = np.minimum(hi_g - 0.05, lo_g + best_lift)

        # 6.5b: Symmetric Hot-Slab Cool Guard (eliminates 06:05-06:20 hot-slab overshoot)
        elif choice.reheat_sum_w <= 10.0 and bool(np.any((prev_cond_g > 10.0) & (prev_sup_g < t_g - 0.5))):
            arx_err_g = obs_state.arx_prefit_error[group]
            qualified = (
                obs_state.storage_gate[group]
                & np.isfinite(arx_err_g)
                & (arx_err_g < cfg.cool_guard_max_prior_error_k)
                & (prev_cond_g > 10.0)
                & (prev_sup_g < t_g - 0.5)
            )
            if bool(np.any(qualified)):
                prev_delta_g = t_g - obs_state.arx_observed[group]
                arx_theta_g = obs_state.arx_theta[group]
                arx_res_g = obs_state.arx_residual[group]
                phys_mode = band.physical_schedule_mode

                pred0 = storage_temperature_step(
                    t_g,
                    prev_delta_g,
                    prev_cond_g,
                    prev_sup_g,
                    prev_reheat_g,
                    choice.conductance,
                    choice.supply,
                    choice.reheat,
                    outside,
                    phys_mode,
                    arx_theta_g,
                    arx_res_g,
                )
                overshoot = np.maximum(pred0 - hi_g, 0.0)
                eligible = (
                    qualified
                    & np.isfinite(pred0)
                    & (overshoot > cfg.cool_guard_min_disagreement_k)
                )
                if bool(np.any(eligible)):
                    best_choice = choice
                    best_loss = float(np.sum(overshoot[eligible]))
                    best_pred = pred0
                    cumulative = np.zeros(group.size, dtype=np.float64)
                    best_drop = cumulative.copy()
                    arx_denom = np.maximum(1.0 + arx_theta_g[:, 1] * 0.05, 0.1)
                    arx_resp_g = arx_theta_g[:, 5] / arx_denom
                    limit_k = float(cfg.cool_guard_limit_k)

                    for _ in range(cfg.heat_guard_passes):
                        gap = np.maximum(best_pred - hi_g, 0.0)
                        increment = _heating_target_increment(
                            gap, response, arx_resp_g, best_choice.conductance
                        )
                        cumulative = np.where(
                            eligible,
                            np.minimum(cumulative + np.clip(increment, 0.0, limit_k), limit_k),
                            0.0,
                        )
                        requested_hi_g = np.maximum(lo_for_water + 0.05, hi_g - cumulative)
                        candidate = _choose_ahu_plain(
                            t_g,
                            d_g,
                            lo_for_water,
                            requested_hi_g,
                            capacity,
                            response,
                            area_weights,
                            outside,
                            water_temp_k,
                            lam_elec,
                            lam_gas_eff,
                            w_comf,
                            cache,
                            cfg,
                        )
                        if candidate.run == 0:
                            break
                        revised = storage_temperature_step(
                            t_g,
                            prev_delta_g,
                            prev_cond_g,
                            prev_sup_g,
                            prev_reheat_g,
                            candidate.conductance,
                            candidate.supply,
                            candidate.reheat,
                            outside,
                            phys_mode,
                            arx_theta_g,
                            arx_res_g,
                        )
                        loss = float(np.sum(np.maximum(revised[eligible] - hi_g[eligible], 0.0)))
                        if not math.isfinite(loss) or loss >= best_loss - 1.0e-6:
                            break
                        best_choice = candidate
                        best_loss = loss
                        best_pred = revised
                        best_drop = cumulative.copy()

                    if best_choice is not choice:
                        choice = best_choice
                        choice.cool_guard_used = True
                        hi_safe = np.maximum(lo_for_water + 0.05, hi_g - best_drop)

    # Section 6.6: Legacy Charge-Step Load Shifting (always active on legacy_follower buffer steps)
    # and optional Group-Coherent Pulse-Width Duty Cycling (opt-in via cfg.enable_pulse_cycling;
    # disabled by default under energy_balance=True where 1-step exact optimality dominates).
    legacy_buffer_shift = (
        hyd_ctx.boiler_mode == "legacy_follower" and hyd_ctx.is_precharge_buffer_step
    )
    if (
        (cfg.enable_pulse_cycling or legacy_buffer_shift)
        and choice.run == 1
        and band.control_occupied
        and band.rem_to_end_hours > 0.25
        and choice.comfort_penalty <= 0.02
    ):
        t_free_g = t_g + d_g
        is_heat_mode = (choice.reheat_sum_w > 10.0) and not bool(np.any(t_free_g > hi_safe))
        is_cool_mode = (
            cfg.enable_pulse_cycling
            and (choice.reheat_sum_w <= 10.0)
            and bool(np.any(t_free_g > hi_safe))
            and not bool(np.any(t_free_g < lo_for_water))
        )
        # Never pulse heating upward on a billed legacy_follower charge step
        if is_heat_mode and hyd_ctx.boiler_mode == "legacy_follower" and hyd_ctx.is_charge_step_if_heating:
            is_heat_mode = False
        if not cfg.enable_pulse_cycling and not legacy_buffer_shift:
            is_heat_mode = False

        # Ventilation Floor-Trap Gate: by Jensen's inequality, pulsing only beats steady-state
        # when the AHU is trapped near the minimum ventilation floor (<= 1.5x min flow)
        # or on a legacy_follower pre-charge buffer step.
        if is_heat_mode or is_cool_mode:
            base_flow_sum = float(np.sum(choice.conductance)) * _INV_AIR_CAPACITY
            min_flow_group = (
                float(np.sum(capacity)) * MIN_DAMPER * math.sqrt(MIN_PRESSURE * _INV_DESIGN_PRESSURE)
            )
            at_vent_floor = base_flow_sum <= 1.5 * max(min_flow_group, 1.0e-6)
            if not at_vent_floor and not (is_heat_mode and legacy_buffer_shift):
                is_heat_mode = False
                is_cool_mode = False

        if is_heat_mode or is_cool_mode:
            rem_steps_int = max(1, int(math.floor(band.rem_to_end_hours * 12.0)))
            theta_1_g = obs_state.ref_theta[group, 1]
            theta_2_g = obs_state.ref_theta[group, 2]
            c2_g = 0.2 * theta_2_g
            ua_g = (theta_1_g * 0.05) * (1000.0 / response)

            cold_drift = d_g < -0.002
            warm_drift = d_g > 0.002
            if is_heat_mode:
                drift_mask = cold_drift
                lam_fuel = lam_gas_eff
            else:
                drift_mask = warm_drift
                lam_fuel = lam_elec * _INV_COOLING_COP

            if bool(np.any(drift_mask)) and rem_steps_int >= 2:
                def _discrete_coast_steps(t_pred: np.ndarray) -> int:
                    # All-zone noise wake-up guard (0.04 K): if any zone sits right on a band
                    # boundary, normal 5-min disturbance will wake the AHU on the very next step.
                    m_lo_all = t_pred - lo_for_water
                    m_hi_all = hi_safe - t_pred
                    if is_heat_mode and bool(np.any(m_lo_all < 0.04)):
                        return 1
                    if is_cool_mode and bool(np.any(m_hi_all < 0.04)):
                        return 1
                    h_eff = float(rem_steps_int)
                    if bool(np.any(cold_drift)):
                        # 0.60x fast air-to-wall snap-back discount on sudden 5-min air jumps
                        m_lo = 0.60 * np.maximum(m_lo_all, 0.0)
                        slab_lo = c2_g * np.maximum(t_pred - t_g, 0.0)
                        eff_lo = np.maximum(-d_g + slab_lo, 0.008)
                        h_eff = min(h_eff, float(np.min(1.0 + m_lo[cold_drift] / eff_lo[cold_drift])))
                    if bool(np.any(warm_drift)):
                        m_hi = 0.60 * np.maximum(m_hi_all, 0.0)
                        slab_hi = c2_g * np.maximum(t_g - t_pred, 0.0)
                        eff_hi = np.maximum(d_g + slab_hi, 0.008)
                        h_eff = min(h_eff, float(np.min(1.0 + m_hi[warm_drift] / eff_hi[warm_drift])))
                    return min(max(1, int(math.floor(h_eff))), rem_steps_int)

                h_base = _discrete_coast_steps(choice.predicted)
                j_base_energy = lam_elec * choice.elec_power_w + lam_gas_eff * choice.reheat_sum_w
                base_amortized = j_base_energy / float(h_base)
                best_amortized = cfg.pulse_improvement_tol * base_amortized
                best_pulse = None
                best_h = h_base

                if not cfg.enable_pulse_cycling:
                    horizons = (2,)
                elif is_heat_mode and legacy_buffer_shift and 2 not in cfg.pulse_horizons:
                    horizons = (2,) + cfg.pulse_horizons
                else:
                    horizons = cfg.pulse_horizons
                legacy_shift_bonus_base = (
                    cfg.charge_shift_gas_efficiency
                    * max(0.0, lam_gas - lam_gas_eff)
                    * choice.reheat_sum_w
                    if (is_heat_mode and hyd_ctx.is_precharge_buffer_step)
                    else 0.0
                )

                for h_cand in horizons:
                    if h_cand > rem_steps_int:
                        continue
                    off_target = float(h_cand - 1)
                    slab_comp = 1.0 + 0.5 * c2_g * min(off_target, 4.0)
                    if is_heat_mode:
                        delta_req = np.clip(
                            0.05 + off_target * np.maximum(-d_g, 0.0) * slab_comp / 0.60, 0.0, 0.60
                        )
                        lo_p = np.maximum(
                            lo_for_water,
                            np.minimum(hi_safe - cfg.pulse_band_guard_k, lo_for_water + delta_req),
                        )
                        hi_p = hi_safe
                        if not bool(np.any(lo_p > lo_for_water + 0.02)):
                            continue
                    else:
                        delta_req = np.clip(
                            0.05 + off_target * np.maximum(d_g, 0.0) * slab_comp / 0.60, 0.0, 0.60
                        )
                        hi_p = np.minimum(
                            hi_safe,
                            np.maximum(lo_for_water + cfg.pulse_band_guard_k, hi_safe - delta_req),
                        )
                        lo_p = lo_for_water
                        if not bool(np.any(hi_p < hi_safe - 0.02)):
                            continue

                    cand = _choose_ahu_plain(
                        t_g,
                        d_g,
                        lo_p,
                        hi_p,
                        capacity,
                        response,
                        area_weights,
                        outside,
                        water_temp_k,
                        lam_elec,
                        lam_gas_eff,
                        w_comf,
                        cache,
                        cfg,
                    )
                    if cand.run == 0 or cand.comfort_penalty > choice.comfort_penalty + 1.0e-5:
                        if h_cand == horizons[0]:
                            break
                        continue
                    # Do not let a cooling pulse inadvertently wake up reheat
                    if is_cool_mode and cand.reheat_sum_w > 10.0:
                        continue

                    h_int = _discrete_coast_steps(cand.predicted)
                    if h_int < 2:
                        if h_cand == horizons[0]:
                            break
                        continue

                    j_cand_energy = lam_elec * cand.elec_power_w + lam_gas_eff * cand.reheat_sum_w
                    dt_pulse = (
                        np.maximum(cand.predicted - choice.predicted, 0.0)
                        if is_heat_mode
                        else np.maximum(choice.predicted - cand.predicted, 0.0)
                    )
                    env_extra = lam_fuel * float(np.sum(ua_g * 0.5 * dt_pulse)) * float(h_int - 1)
                    bonus = legacy_shift_bonus_base if h_int >= 2 else 0.0
                    amortized = (j_cand_energy + env_extra - bonus) / float(h_int)
                    if amortized < best_amortized:
                        best_amortized = amortized
                        best_pulse = cand
                        best_h = h_int

                if best_pulse is not None:
                    prev_hg = choice.heat_guard_used
                    prev_cg = choice.cool_guard_used
                    choice = best_pulse
                    choice.heat_guard_used = prev_hg
                    choice.cool_guard_used = prev_cg
                    choice.pulse_used = True
                    choice.pulse_horizon = best_h
                    if is_heat_mode and hyd_ctx.is_precharge_buffer_step:
                        choice.load_shift_used = True

    choice.required_water_k = _compute_required_water_k(
        t_g, d_g, lo_for_water, capacity, response, choice, cfg
    )
    choice.reheat_sum_w = float(np.sum(choice.reheat))
    return choice
