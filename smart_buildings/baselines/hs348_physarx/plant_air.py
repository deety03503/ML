"""Layer 4: Air-side operating-point optimizer, exact plant physics & symmetric ARX guards.

Foundation from `hot-storage348`:
  - Fine `0.5 K` SAT grid (`285..305 K`) + dynamic target (`min(hi) - 1.5 K`) paired with
    economizer recirculation + full native recirculation grid `(0.0..0.6)`.
  - Analytical implicit band inversion with saturated-coil maximum heating flow cap.
  - Direct ON vs OFF comparison (zero dwell lock).
  - 2-pass Newton-sensitivity ARX Cold-Slab Heat Guard (`0.25 K` cap, first 2 service hours).
  - Uncapped feasible coil duty estimator (`_compute_required_water_k`).

Verified upgrades from `physarx_hs` (plus targeted fixes):
  - Exact TOU + carbon marginal energy weights `(lam_elec, lam_gas)` with scale-invariant
    `w_comf = gamma_persist * 0.6 / V`, two-piece `_s_exact_dev(v)`, and inline hydronic
    pump power `p_pump` (toggleable back to legacy `0.30 / 65000` weights for ablation).
  - Non-blowing cooling guard: leaves an overheating zone at `MIN_DAMPER` instead of
    blasting `2000 Pa` hot air when a candidate has `supply >= hi - 0.05`.
  - Warm-OA free heating candidates `(0.0, 0.2, 0.4, 0.6)` with BOTH coil-assisted and
    zero-reheat free-warming airflow variants when `outside > inside + 0.5`.
  - Pass 2 airflow-weighted return air mixing refinement when `ptp(T_g) > 0.20 K`.
  - Priority flow-cap water-filling (`sum(flow) <= ahu_max_flow_m3s`) + post-cap return-air
    recomputation so curtailed flows keep `predicted` and `history.supply` exact.
  - Zero-violation fast short-circuit returning OFF immediately when all zones float in band.
  - Symmetric ARX Hot-Slab Cool Guard (`0.25 K` cap, zero unwanted reheat wake-up).
  - Optional `legacy_follower`-only 2-step load shift right before a billed recharge step.
"""

from __future__ import annotations

import math

import numpy as np

from .observer import storage_temperature_step
from .types import (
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
    BuildingProfile,
    ClimateProfile,
    GeometryPriors,
    HS348PhysARXConfig,
    HydronicContext,
    IndexMaps,
    ObserverState,
)

_INV_PROD_DEV_REF = 1.0 / PROD_DEV_REF_K
_INV_KV_MAX = 1.0 / KV_MAX_M3S_PER_SQRT_BAR
_INV_FAN_EFF = 1.0 / FAN_EFF
_INV_COOLING_COP = 1.0 / COOLING_COP
_INV_DESIGN_PRESSURE = 1.0 / DESIGN_PRESSURE
_INV_AIR_CAPACITY = 1.0 / AIR_CAPACITY
_INV_CAP_WATER = 1.0 / CAP_WATER


def build_air_search_cache(cfg: HS348PhysARXConfig) -> AirSearchCache:
    """Precompute static supply-air and recirculation candidate arrays once at init."""
    step = max(float(cfg.sat_grid_step_k), 0.05)
    sat_base = np.arange(SUPPLY_AIR_MIN_K, SUPPLY_AIR_MAX_K + 1.0e-6, step, dtype=np.float64)
    base_sp = np.empty(2 * (sat_base.size + 1), dtype=np.float64)
    base_sp[: 2 * sat_base.size] = np.repeat(sat_base, 2)
    base_sp[-2:] = SUPPLY_AIR_MAX_K

    raw_rc = (
        np.asarray(cfg.recirc_grid, dtype=np.float64)
        if cfg.recirc_grid
        else np.empty(0, dtype=np.float64)
    )
    valid_rc = raw_rc[(raw_rc >= 0.0) & (raw_rc < MAX_RECIRCULATION)]

    raw_warm_rc = (
        np.asarray(cfg.warm_oa_recirc_grid, dtype=np.float64)
        if cfg.warm_oa_recirc_grid
        else np.empty(0, dtype=np.float64)
    )
    valid_warm_rc = raw_warm_rc[(raw_warm_rc >= 0.0) & (raw_warm_rc < MAX_RECIRCULATION)]

    return AirSearchCache(
        sat_base_targets=sat_base,
        base_setpoints_template=base_sp,
        recirc_grid_arr=valid_rc,
        warm_oa_recirc_arr=valid_warm_rc,
    )


def _s_exact_dev(violation: np.ndarray) -> np.ndarray:
    """Exact two-piece linear-quadratic productivity shortfall from simulator reward."""
    out = violation * _INV_PROD_DEV_REF
    if violation.size and float(np.max(violation)) > PROD_DEV_REF_K:
        ex = np.maximum(violation - PROD_DEV_REF_K, 0.0) * _INV_PROD_DEV_REF
        out = np.where(violation <= PROD_DEV_REF_K, out, 1.0 + ex * ex)
    return out


def _operating_points(
    inside: float,
    has_heat: bool,
    lo_g: np.ndarray,
    hi_g: np.ndarray,
    outside: float,
    cache: AirSearchCache,
    cfg: HS348PhysARXConfig,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray | None]:
    """Generate (T_sp, recirc) candidates: 84 base + cool econ grid + warm-OA heating.

    Returns:
        (setpoint, recirc, warm_oa_start_idx, free_warm_indices_or_None)
    """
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

    warm_rc: np.ndarray | None = None
    warm_fw_rc: np.ndarray | None = None
    if (
        cfg.enable_warm_oa_free_heat
        and finite_air
        and has_heat
        and (outside > inside + 0.5)
        and cache.warm_oa_recirc_arr.size
    ):
        warm_rc = cache.warm_oa_recirc_arr
        mixed_w = np.minimum(warm_rc * inside + (1.0 - warm_rc) * outside, SUPPLY_AIR_MAX_K)
        min_lo = float(np.min(lo_g))
        can_free_warm = mixed_w > min_lo + 0.30
        if bool(np.any(can_free_warm)):
            warm_fw_rc = warm_rc[can_free_warm]

    if extra_rc_econ is None and warm_rc is None:
        return setpoint, recirc, n_sp, None

    n_econ = extra_rc_econ.size if extra_rc_econ is not None else 0
    n_warm = warm_rc.size if warm_rc is not None else 0
    n_fw = warm_fw_rc.size if warm_fw_rc is not None else 0
    n_tot = n_sp + n_econ + n_warm + n_fw

    sp_all = np.empty(n_tot, dtype=np.float64)
    rc_all = np.empty(n_tot, dtype=np.float64)
    sp_all[:n_sp] = setpoint
    rc_all[:n_sp] = recirc
    pos = n_sp
    if extra_rc_econ is not None:
        sp_all[pos : pos + n_econ] = SUPPLY_AIR_MAX_K
        rc_all[pos : pos + n_econ] = extra_rc_econ
        pos += n_econ

    warm_start = pos
    if warm_rc is not None:
        sp_all[pos : pos + n_warm] = SUPPLY_AIR_MAX_K
        rc_all[pos : pos + n_warm] = warm_rc
        pos += n_warm

    fw_indices: np.ndarray | None = None
    if warm_fw_rc is not None:
        sp_all[pos : pos + n_fw] = SUPPLY_AIR_MAX_K
        rc_all[pos : pos + n_fw] = warm_fw_rc
        fw_indices = np.arange(pos, pos + n_fw, dtype=np.int32)

    return sp_all, rc_all, warm_start, fw_indices


def _invert_band_airflow(
    supply: np.ndarray,
    lo_g: np.ndarray,
    hi_g: np.ndarray,
    cool_need: np.ndarray,
    heat_need: np.ndarray,
    heating_flow_base: np.ndarray,
    has_cool: bool,
    has_heat: bool,
    capacity: np.ndarray,
    inv_capacity: np.ndarray,
    water_temp_k: float,
    fw_indices: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analytically invert cooling/heating airflow, static pressure, and dampers."""
    sa = supply[:, None]
    water_gap = np.maximum(water_temp_k - sa, 0.0)
    max_water_heat = WATER_VALVE_CAP_MAX * water_gap

    if has_cool:
        # Non-blowing guard: never blast air warmer than hi_g into an overheating zone
        cool_gap = hi_g[None, :] - sa
        cooling_flow = np.where(
            cool_gap > 0.05,
            (cool_need[None, :] * _INV_AIR_CAPACITY) / np.maximum(cool_gap, 0.05),
            0.0,
        )
    if has_heat:
        max_heating_flow = (max_water_heat * _INV_AIR_CAPACITY) / np.maximum(
            MAX_DISCHARGE_K - sa, 0.1
        )
        heating_flow = np.minimum(heating_flow_base[None, :], max_heating_flow)
        if fw_indices is not None and fw_indices.size:
            # Zero-reheat outdoor-air warming rows when supply > lo_g + 0.30 K
            warm_gap = sa[fw_indices] - lo_g[None, :]
            fw_req = (heat_need[None, :] * _INV_AIR_CAPACITY) / np.maximum(warm_gap, 0.30)
            heating_flow[fw_indices] = np.where(
                warm_gap > 0.30,
                np.minimum(fw_req, capacity[None, :]),
                heating_flow[fw_indices],
            )

    if has_cool and has_heat:
        needed_flow = np.maximum(cooling_flow, heating_flow)
    elif has_cool:
        needed_flow = cooling_flow
    elif has_heat:
        needed_flow = heating_flow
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
    max_ahu_flow: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enforce sum(flow) <= max_ahu_flow by curtailing lowest-priority zones first."""
    total_flow = np.sum(flow, axis=1)
    over_idx = np.flatnonzero(total_flow > max_ahu_flow + 1.0e-9)
    if over_idx.size == 0:
        return dampers, flow, over_idx

    d_out = dampers.copy()
    f_out = flow.copy()
    v_min_cand = MIN_DAMPER * v_max_cand
    prio = np.maximum(np.maximum(lo_g - t_free, t_free - hi_g), 0.0)
    order = np.argsort(prio, kind="mergesort")

    for c_idx in over_idx:
        excess = float(total_flow[c_idx] - max_ahu_flow)
        for z_idx in order:
            if excess <= 1.0e-9:
                break
            headroom = float(f_out[c_idx, z_idx] - v_min_cand[c_idx, z_idx])
            if headroom > 0.0:
                cut = min(excess, headroom)
                f_out[c_idx, z_idx] -= cut
                d_out[c_idx, z_idx] = min(
                    max(
                        f_out[c_idx, z_idx] / max(float(v_max_cand[c_idx, z_idx]), 1.0e-9),
                        MIN_DAMPER,
                    ),
                    1.0,
                )
                excess -= cut
        new_sum = float(np.sum(f_out[c_idx]))
        if new_sum > max_ahu_flow + 1.0e-9:
            # Mirrors simulator_flexible_floor_plan.py proportional ratio cap
            f_out[c_idx] *= max_ahu_flow / new_sum

    return d_out, f_out, over_idx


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
    lam_gas_eff: float,
    w_comf: float,
    max_ahu_flow: float,
    cache: AirSearchCache,
    cfg: HS348PhysARXConfig,
) -> AHUChoice:
    """Evaluate all (T_sp, recirc) candidates against the configured objective."""
    n_g = t_g.size
    t_free = t_g + d_g
    inside_init = float(np.dot(area_weights, t_g))

    # Zero-violation fast short-circuit: when every zone floats in [lo_g, hi_g],
    # off_objective == 0 is strictly better than any ON candidate (P_fan > 0).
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
        )

    setpoint, recirc, warm_start, fw_indices = _operating_points(
        inside_init, has_heat, lo_g, hi_g, outside, cache, cfg
    )

    inv_resp_kw = 1000.0 / response
    inv_capacity = 1.0 / capacity
    cool_need = off_above * inv_resp_kw
    heat_need = off_below * inv_resp_kw
    heating_flow_base = (heat_need * _INV_AIR_CAPACITY) / np.maximum(MAX_DISCHARGE_K - lo_g, 0.5)

    # Pass 1: Area-weighted return air mixing
    mixed = recirc * inside_init + (1.0 - recirc) * outside
    supply = np.minimum(mixed, setpoint)
    pressure, dampers, flow, v_max_cand, max_water_heat = _invert_band_airflow(
        supply,
        lo_g,
        hi_g,
        cool_need,
        heat_need,
        heating_flow_base,
        has_cool,
        has_heat,
        capacity,
        inv_capacity,
        water_temp_k,
        fw_indices,
    )

    # Pass 2: Airflow-weighted return air mixing refinement (matches simulator exactly)
    if cfg.enable_pass2_return_air and float(np.ptp(t_g)) > cfg.pass2_spread_thresh_k:
        flow_sum = np.sum(flow, axis=1)
        inside_2 = (flow @ t_g) / np.maximum(flow_sum, 1.0e-12)
        mixed_2 = recirc * inside_2 + (1.0 - recirc) * outside
        supply_2 = np.minimum(mixed_2, setpoint)
        mixed = mixed_2
        if float(np.max(np.abs(supply_2 - supply))) > 1.0e-4:
            supply = supply_2
            pressure, dampers, flow, v_max_cand, max_water_heat = _invert_band_airflow(
                supply,
                lo_g,
                hi_g,
                cool_need,
                heat_need,
                heating_flow_base,
                has_cool,
                has_heat,
                capacity,
                inv_capacity,
                water_temp_k,
                fw_indices,
            )

    # Priority flow-cap water-filling enforcing sum(flow) <= max_ahu_flow
    capped_mask = np.zeros(setpoint.size, dtype=bool)
    if cfg.enable_priority_flow_cap:
        dampers, flow, over_idx = _apply_priority_flow_cap(
            dampers, flow, v_max_cand, lo_g, hi_g, t_free, max_ahu_flow
        )
        if over_idx.size:
            capped_mask[over_idx] = True
            # Keep return-air temperature & coil water gap exact after curtailment
            curt_sum = np.maximum(np.sum(flow[over_idx], axis=1), 1.0e-12)
            inside_curt = (flow[over_idx] @ t_g) / curt_sum
            mixed = mixed.copy()
            supply = supply.copy()
            mixed[over_idx] = recirc[over_idx] * inside_curt + (1.0 - recirc[over_idx]) * outside
            supply[over_idx] = np.minimum(mixed[over_idx], setpoint[over_idx])
            max_water_heat = WATER_VALVE_CAP_MAX * np.maximum(water_temp_k - supply[:, None], 0.0)

    # Conductance, reheat coil duty, and implicit 1-step zone temperature forecast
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

    violation = np.maximum(lo_g[None, :] - predicted, 0.0) + np.maximum(
        predicted - hi_g[None, :], 0.0
    )
    off_violation = off_below + off_above

    total_flow = np.sum(flow, axis=1)
    p_fan = total_flow * pressure * (2.0 - recirc) * _INV_FAN_EFF
    p_chill = total_flow * AIR_CAPACITY * np.maximum(mixed - supply, 0.0) * _INV_COOLING_COP
    if any_reheat and cfg.include_pump_power_in_air_obj:
        v_w = (reheat * _INV_CAP_WATER) / np.maximum(water_temp_k - sa, 1.0)
        dp_est = np.clip((np.max(v_w, axis=1) * _INV_KV_MAX) ** 2, 0.0, HWS_MAX_DP_BAR)
        p_pump = PUMP_PA_OVER_EFF * np.sum(v_w, axis=1) * dp_est
        elec_power = p_fan + p_chill + p_pump
    else:
        elec_power = p_fan + p_chill

    q_gas = np.sum(reheat, axis=1) if any_reheat else np.zeros(setpoint.size, dtype=np.float64)

    if cfg.use_exact_reward_weights:
        thermal_penalty = np.sum(
            _s_exact_dev(violation) + cfg.quad_tiebreak * (violation * violation),
            axis=1,
        )
        off_penalty = float(
            np.sum(
                _s_exact_dev(off_violation)
                + cfg.quad_tiebreak * (off_violation * off_violation)
            )
        )
        objective = lam_elec * elec_power + lam_gas_eff * q_gas + w_comf * thermal_penalty
        off_objective = w_comf * off_penalty
    else:
        # Exact hot-storage348 fallback objective for direct A/B ablation
        thermal_penalty = np.sum(violation + 2.0 * (violation * violation), axis=1)
        off_penalty = float(np.sum(off_violation + 2.0 * (off_violation * off_violation)))
        objective = (
            elec_power
            + cfg.fallback_gas_cost_ratio * q_gas
            + cfg.fallback_comfort_cost * thermal_penalty
        )
        off_objective = cfg.fallback_comfort_cost * off_penalty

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
            comfort_penalty=off_penalty,
        )

    best_reheat = reheat[best].copy() if any_reheat else np.zeros(n_g, dtype=np.float64)
    is_fw = bool(fw_indices is not None and fw_indices.size and best >= int(fw_indices[0]))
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
        warm_oa_used=best >= warm_start,
        free_warm_used=is_fw,
        flow_capped=bool(capped_mask[best]),
    )


def _target_increment(
    gap: np.ndarray,
    reference_response: np.ndarray,
    forecast_response: np.ndarray,
    conductance: np.ndarray,
) -> np.ndarray:
    """Newton sensitivity target increment mapping ARX gap onto reference boundary."""
    ref_gain = np.maximum(reference_response, 0.01) * 1.0e-3
    arx_gain = np.maximum(forecast_response, 0.01) * 1.0e-3
    sensitivity = (
        (arx_gain / ref_gain)
        * (1.0 + ref_gain * conductance)
        / (1.0 + arx_gain * conductance)
    )
    return gap / np.maximum(sensitivity, 0.1)


def _compute_required_water_k(
    t_g: np.ndarray,
    d_g: np.ndarray,
    lo_g: np.ndarray,
    capacity: np.ndarray,
    response: np.ndarray,
    choice: AHUChoice,
    cfg: HS348PhysARXConfig,
) -> float:
    """Recover required water temp from uncapped feasible coil duty (hot-storage348 law)."""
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
    active = feasible_reheat > cfg.active_reheat_thresh_w
    if not bool(np.any(active)):
        return WATER_TEMP_MIN_K
    inv_max_water_cond = 1.0 / (WATER_VALVE_CAP_MAX * cfg.coil_capacity_headroom)
    targets = (
        supply_g[active]
        + feasible_reheat[active] * inv_max_water_cond
        + cfg.water_target_headroom_k
    )
    return float(np.clip(float(np.max(targets)), WATER_TEMP_MIN_K, WATER_TEMP_MAX_K))


def _apply_legacy_charge_shift(
    choice: AHUChoice,
    t_g: np.ndarray,
    d_g: np.ndarray,
    lo_safe: np.ndarray,
    hi_safe: np.ndarray,
    capacity: np.ndarray,
    response: np.ndarray,
    theta_1_g: np.ndarray,
    theta_2_g: np.ndarray,
    area_weights: np.ndarray,
    outside: float,
    water_temp_k: float,
    lam_elec: float,
    lam_gas: float,
    lam_gas_eff: float,
    w_comf: float,
    max_ahu_flow: float,
    rem_to_end_hours: float,
    cache: AirSearchCache,
    cfg: HS348PhysARXConfig,
) -> AHUChoice:
    """Optional 2-step pre-heat on the final legacy_follower release step before recharge."""
    t_free_g = t_g + d_g
    if choice.reheat_sum_w <= cfg.active_reheat_thresh_w or bool(np.any(t_free_g > hi_safe)):
        return choice
    cold_drift = d_g < -0.002
    warm_drift = d_g > 0.002
    rem_steps_int = max(1, int(math.floor(rem_to_end_hours * 12.0)))
    if not bool(np.any(cold_drift)) or rem_steps_int < 2:
        return choice

    c2_g = 0.2 * theta_2_g
    ua_g = (theta_1_g * 0.05) * (1000.0 / response)

    def _coast_steps(t_pred: np.ndarray) -> int:
        m_lo_all = t_pred - lo_safe
        if bool(np.any(m_lo_all < 0.04)):
            return 1
        h_eff = float(rem_steps_int)
        # 0.60x fast air-to-wall snap-back discount on sudden 5-min air jumps
        m_lo = 0.60 * np.maximum(m_lo_all, 0.0)
        slab_lo = c2_g * np.maximum(t_pred - t_g, 0.0)
        eff_lo = np.maximum(-d_g + slab_lo, 0.008)
        h_eff = min(h_eff, float(np.min(1.0 + m_lo[cold_drift] / eff_lo[cold_drift])))
        if bool(np.any(warm_drift)):
            m_hi = 0.60 * np.maximum(hi_safe - t_pred, 0.0)
            slab_hi = c2_g * np.maximum(t_g - t_pred, 0.0)
            eff_hi = np.maximum(d_g + slab_hi, 0.008)
            h_eff = min(h_eff, float(np.min(1.0 + m_hi[warm_drift] / eff_hi[warm_drift])))
        return min(max(1, int(math.floor(h_eff))), rem_steps_int)

    h_base = _coast_steps(choice.predicted)
    j_base = lam_elec * choice.elec_power_w + lam_gas_eff * choice.reheat_sum_w
    base_amort = j_base / float(h_base)

    slab_comp = 1.0 + 0.5 * c2_g
    delta_req = np.clip(0.05 + np.maximum(-d_g, 0.0) * slab_comp / 0.60, 0.0, 0.60)
    lo_p = np.maximum(
        lo_safe,
        np.minimum(hi_safe - cfg.charge_shift_band_guard_k, lo_safe + delta_req),
    )
    if not bool(np.any(lo_p > lo_safe + 0.02)):
        return choice

    cand = _choose_ahu_plain(
        t_g,
        d_g,
        lo_p,
        hi_safe,
        capacity,
        response,
        area_weights,
        outside,
        water_temp_k,
        lam_elec,
        lam_gas_eff,
        w_comf,
        max_ahu_flow,
        cache,
        cfg,
    )
    if cand.run == 0 or cand.comfort_penalty > choice.comfort_penalty + 1.0e-5:
        return choice

    h_int = _coast_steps(cand.predicted)
    if h_int < 2:
        return choice

    j_cand = lam_elec * cand.elec_power_w + lam_gas_eff * cand.reheat_sum_w
    dt_pulse = np.maximum(cand.predicted - choice.predicted, 0.0)
    env_extra = lam_gas_eff * float(np.sum(ua_g * 0.5 * dt_pulse)) * float(h_int - 1)
    bonus = (
        cfg.charge_shift_gas_efficiency
        * max(0.0, lam_gas - lam_gas_eff)
        * choice.reheat_sum_w
    )
    amort = (j_cand + env_extra - bonus) / float(h_int)
    if amort < cfg.charge_shift_improvement_tol * base_amort:
        cand.heat_guard_used = choice.heat_guard_used
        cand.cool_guard_used = choice.cool_guard_used
        cand.guard_shortfall_reduced_k = choice.guard_shortfall_reduced_k
        cand.guard_target_shift_k = choice.guard_target_shift_k
        cand.load_shift_used = True
        return cand
    return choice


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
    climate: ClimateProfile,
    building: BuildingProfile,
    hyd_ctx: HydronicContext,
    obs_state: ObserverState,
    idx: IndexMaps,
    geom: GeometryPriors,
    cfg: HS348PhysARXConfig,
    cache: AirSearchCache,
) -> AHUChoice:
    """Select optimal AHU operating point with symmetric ARX guards and water sizing."""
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
        )

    t_g = temperature[group]
    d_g = free_drift[group]
    lo_g = low[group]
    hi_g = high[group]
    capacity = np.maximum(max_flow[group], 1.0e-6)
    response = np.maximum(obs_state.ref_theta[group, 5], 1.0e-6)
    area_weights = geom.group_area_weights[ahu_index]
    w_comf = idx.w_comf_per_zone
    max_ahu_flow = idx.ahu_max_flow_m3s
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
        max_ahu_flow,
        cache,
        cfg,
    )
    if choice.run == 0:
        return choice

    lo_for_water = lo_g
    hi_safe = hi_g

    # Symmetric ARX Slab Guards (climate- and building-adapted morning window & cap)
    heat_guard_h = climate.heat_guard_hours * building.guard_hours_scale
    cool_guard_h = climate.cool_guard_hours * building.guard_hours_scale
    max_guard_h = max(heat_guard_h, cool_guard_h)
    if (
        band.control_occupied
        and 0.0 <= band.elapsed_hours < max_guard_h
        and len(obs_state.history) > 0
        and obs_state.arx_observed is not None
        and cfg.guard_refinement_passes > 0
        and (cfg.enable_heat_guard or cfg.enable_cool_guard)
    ):
        last_entry = obs_state.history[-1]
        prev_reheat_g = last_entry.reheat[group]
        prev_cond_g = last_entry.conductance[group]
        prev_sup_g = last_entry.supply[group]

        # 1. Cold-Slab Heat Guard (hot-storage348 SmallRefinedForecastHeatPolicy + cold/mass boost)
        if (
            cfg.enable_heat_guard
            and band.elapsed_hours < heat_guard_h
            and bool(np.any(prev_reheat_g > cfg.heat_guard_prev_reheat_w))
        ):
            arx_err_g = obs_state.arx_prefit_error[group]
            qualified = (
                obs_state.storage_gate[group]
                & np.isfinite(arx_err_g)
                & (arx_err_g < cfg.guard_max_prior_error_k)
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
                    & (shortfall > cfg.guard_min_disagreement_k)
                )
                if bool(np.any(eligible)):
                    orig_loss = float(np.sum(shortfall[eligible]))
                    best_choice = choice
                    best_loss = orig_loss
                    best_pred = pred0
                    cumulative = np.zeros(group.size, dtype=np.float64)
                    best_lift = cumulative.copy()
                    arx_resp_g = arx_theta_g[:, 5] / np.maximum(
                        1.0 + arx_theta_g[:, 1] * 0.05, 0.1
                    )
                    limit_k = min(0.45, float(climate.heat_guard_limit_k * building.guard_limit_scale))

                    for _ in range(cfg.guard_refinement_passes):
                        gap = np.maximum(lo_g - best_pred, 0.0)
                        increment = _target_increment(
                            gap, response, arx_resp_g, best_choice.conductance
                        )
                        cumulative = np.where(
                            eligible,
                            np.minimum(cumulative + np.clip(increment, 0.0, limit_k), limit_k),
                            0.0,
                        )
                        req_lo = np.where(
                            eligible,
                            np.maximum(lo_g, np.minimum(hi_g - 0.05, lo_g + cumulative)),
                            lo_g,
                        )
                        candidate = _choose_ahu_plain(
                            t_g,
                            d_g,
                            req_lo,
                            hi_g,
                            capacity,
                            response,
                            area_weights,
                            outside,
                            water_temp_k,
                            lam_elec,
                            lam_gas_eff,
                            w_comf,
                            max_ahu_flow,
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
                        choice.guard_shortfall_reduced_k = orig_loss - best_loss
                        choice.guard_target_shift_k = float(np.sum(best_lift))
                        lo_for_water = np.where(
                            eligible,
                            np.maximum(lo_g, np.minimum(hi_g - 0.05, lo_g + best_lift)),
                            lo_g,
                        )

        # 2. Symmetric Hot-Slab Cool Guard (mutually exclusive; never wakes reheat)
        elif (
            cfg.enable_cool_guard
            and band.elapsed_hours < cool_guard_h
            and choice.reheat_sum_w <= cfg.active_reheat_thresh_w
            and bool(np.any((prev_cond_g > cfg.cool_guard_prev_cond_wk) & (prev_sup_g < t_g - 0.5)))
        ):
            arx_err_g = obs_state.arx_prefit_error[group]
            qualified = (
                obs_state.storage_gate[group]
                & np.isfinite(arx_err_g)
                & (arx_err_g < cfg.guard_max_prior_error_k)
                & (prev_cond_g > cfg.cool_guard_prev_cond_wk)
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
                    & (overshoot > cfg.guard_min_disagreement_k)
                )
                if bool(np.any(eligible)):
                    orig_loss = float(np.sum(overshoot[eligible]))
                    best_choice = choice
                    best_loss = orig_loss
                    best_pred = pred0
                    cumulative = np.zeros(group.size, dtype=np.float64)
                    best_drop = cumulative.copy()
                    arx_resp_g = arx_theta_g[:, 5] / np.maximum(
                        1.0 + arx_theta_g[:, 1] * 0.05, 0.1
                    )
                    limit_k = min(0.45, float(climate.cool_guard_limit_k * building.guard_limit_scale))

                    for _ in range(cfg.guard_refinement_passes):
                        gap = np.maximum(best_pred - hi_g, 0.0)
                        increment = _target_increment(
                            gap, response, arx_resp_g, best_choice.conductance
                        )
                        cumulative = np.where(
                            eligible,
                            np.minimum(cumulative + np.clip(increment, 0.0, limit_k), limit_k),
                            0.0,
                        )
                        req_hi = np.where(
                            eligible,
                            np.minimum(hi_g, np.maximum(lo_for_water + 0.05, hi_g - cumulative)),
                            hi_g,
                        )
                        candidate = _choose_ahu_plain(
                            t_g,
                            d_g,
                            lo_for_water,
                            req_hi,
                            capacity,
                            response,
                            area_weights,
                            outside,
                            water_temp_k,
                            lam_elec,
                            lam_gas_eff,
                            w_comf,
                            max_ahu_flow,
                            cache,
                            cfg,
                        )
                        if (
                            candidate.run == 0
                            or candidate.reheat_sum_w > cfg.active_reheat_thresh_w
                        ):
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
                        choice.guard_shortfall_reduced_k = orig_loss - best_loss
                        choice.guard_target_shift_k = float(np.sum(best_drop))
                        hi_safe = np.where(
                            eligible,
                            np.minimum(hi_g, np.maximum(lo_for_water + 0.05, hi_g - best_drop)),
                            hi_g,
                        )

    # Optional legacy_follower charge-step load shift (strictly inert on energy_balance)
    if (
        cfg.enable_legacy_charge_shift
        and hyd_ctx.boiler_mode == "legacy_follower"
        and hyd_ctx.is_precharge_buffer_step
        and not hyd_ctx.is_charge_step_if_heating
        and band.control_occupied
        and band.rem_to_end_hours > 0.25
        and choice.comfort_penalty <= 0.02
    ):
        choice = _apply_legacy_charge_shift(
            choice=choice,
            t_g=t_g,
            d_g=d_g,
            lo_safe=lo_for_water,
            hi_safe=hi_safe,
            capacity=capacity,
            response=response,
            theta_1_g=obs_state.ref_theta[group, 1],
            theta_2_g=obs_state.ref_theta[group, 2],
            area_weights=area_weights,
            outside=outside,
            water_temp_k=water_temp_k,
            lam_elec=lam_elec,
            lam_gas=lam_gas,
            lam_gas_eff=lam_gas_eff,
            w_comf=w_comf,
            max_ahu_flow=max_ahu_flow,
            rem_to_end_hours=band.rem_to_end_hours,
            cache=cache,
            cfg=cfg,
        )

    choice.required_water_k = _compute_required_water_k(
        t_g, d_g, lo_for_water, capacity, response, choice, cfg
    )
    choice.reheat_sum_w = float(np.sum(choice.reheat))
    return choice
