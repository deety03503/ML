"""Layer 5: Dual-Regime Hot-Storage348 FSM, Tank-Size-Invariant Boiler ID & Hydronics.

Foundation from `hot-storage348`:
  - Core `[348, 350] K` alternating recharge (`350 K`) / storage release (`310 K`) cycle
    during active coil heating (`reheat > 10 W`).
  - 72-hour demand-tracking reserve `[320, 350] K` + `ObservedWaterCoastPolicy` post-expiry
    coast on `legacy_follower` boilers.
  - Near-minimum pump pressure (`1.001 * dp_min`) with upward `float32` quantization for
    both `dP` and valves, flow-product verification (`8 * eps_f32`), safe `1.05x` fallback,
    and exact post-quantization delivered `actual_reheat` recorded into history.
  - Water sensor dropout guard (pauses storage oscillation on invalid sensor telemetry).

Verified upgrades from `physarx_hs` (with targeted bug fixes):
  - Tank-size-invariant Online Boiler Regime ID (`energy_balance` vs `legacy_follower` vs
    `instantaneous`), using idle-step drops + two-point load-ratio anchors + bidirectional
    safety flip so non-default tank volumes (`!= 1.5 m^3`) are never misclassified.
  - Float32-safe high stop (`349.95 K`), online learned `(dt_cool, dt_heat)` resonant
    1-charge-step floor (defaults to `347.75 K`, matching exact 5-release / 1-charge
    resonance), and coil capacity shortfall guard (`T_w < actual_req + 0.5 K`).
  - Under `energy_balance=True`: holds `350 K` during active heating (min pump electricity,
    zero heavy-load tank sag), runs End-of-Day Taper (`310 K` discharge before night/weekend),
    and performs lossless `310 K` passive coast when idle (zero overnight standing-loss burn).
  - Arctic-only tank pre-warm: wakes only before confirmed frozen-slab pre-conditioning
    (`band.any_frozen` and `water_obs < 345 K`), never on mild climates.
  - Credit-aware Saturated-Coil Loop Optimizer (`legacy_follower` ONLY): subtracts actual
    boiler tank cooling credit (`K_tank * dt_cool - loss`) per `boiler.py` before requesting
    extra pump flow, so pump electricity is never spent when billed gas is already zero.
"""

from __future__ import annotations

import math

import numpy as np

from .mapping import (
    decode_action_value,
    encode_action_upward_array,
    encode_action_upward_scalar,
    encode_native_scalar,
)
from .types import (
    BOILER_K_TANK_WK,
    BOILER_UA_LOSS_WK,
    CAP_WATER,
    FLOW_PRODUCT_TOLERANCE,
    HWS_MAX_DP_BAR,
    KV_MAX_M3S_PER_SQRT_BAR,
    MAX_DISCHARGE_K,
    PUMP_PA_OVER_EFF,
    WATER_TEMP_MAX_K,
    WATER_TEMP_MIN_K,
    WATER_VALVE_CAP_MAX,
    WATER_VALVE_CAPACITY,
    BandDecision,
    DecodedObs,
    HS348PhysARXConfig,
    HydronicContext,
    HydronicDecision,
    HydronicState,
    IndexMaps,
)


def init_hydronic_state() -> HydronicState:
    """Create fresh episode-local state for Layer 5 hydronics and hot storage."""
    return HydronicState()


def _update_boiler_mode_and_rates(
    state: HydronicState,
    water_obs_k: float,
    water_valid: bool,
    cfg: HS348PhysARXConfig,
) -> None:
    """Identify boiler regime online in a tank-capacity-robust manner and learn ramp rates."""
    if not cfg.enable_boiler_regime_id:
        state.boiler_mode = "legacy_follower"
        return
    if not water_valid or state.prev_water_sp_k is None or state.prev_water_obs_k is None:
        return

    prev_sp = state.prev_water_sp_k
    prev_w = state.prev_water_obs_k
    actual_delta = water_obs_k - prev_w

    # 1. Release / Coast transition (T_sp <= 310.5 K while tank held stored heat > 315 K)
    if prev_sp <= cfg.release_command_k + 0.5 and prev_w > 315.0:
        actual_drop = -actual_delta
        loss_w = BOILER_UA_LOSS_WK * max(0.0, prev_w - state.prev_outside_mean_k)
        total_draw_w = state.prev_reheat_sum_w + loss_w
        dt_eb_nom = total_draw_w / BOILER_K_TANK_WK

        # 1a. Instantaneous heat source (tankless / ASHP) jumps directly to setpoint
        # Guard against small-tank (0.5 m^3 = 0.33 * default) heavy-load drops
        tiny_tank_drop = total_draw_w / (0.33 * BOILER_K_TANK_WK)
        if actual_drop > max(5.0, 2.0 * tiny_tank_drop):
            state.boiler_mode = "instantaneous"
            return

        is_idle = state.prev_reheat_sum_w <= cfg.active_reheat_thresh_w
        unclamped = water_obs_k > prev_sp + 0.5

        if is_idle:
            # Tank-size-invariant idle probe:
            # energy_balance drops ~0.01-0.04 K (standing loss only);
            # legacy setpoint-follower drops by fixed cooling_rate * 5 min (~0.50 K).
            if actual_drop > max(0.15, 3.0 * dt_eb_nom):
                state.legacy_idle_votes += 1
                state.eb_idle_votes = 0
                if state.boiler_mode == "unknown":
                    state.legacy_votes += 1
                    state.eb_votes = 0
                elif state.boiler_mode == "energy_balance" and state.legacy_idle_votes >= 2:
                    state.boiler_mode = "legacy_follower"
            elif -0.02 <= actual_drop <= 0.10 and unclamped:
                state.eb_idle_votes += 1
                state.legacy_idle_votes = 0
                if state.boiler_mode == "unknown":
                    state.eb_votes += 1
                    state.legacy_votes = 0
                elif state.boiler_mode == "legacy_follower" and state.eb_idle_votes >= 2:
                    state.boiler_mode = "energy_balance"
            else:
                state.legacy_idle_votes = 0
                state.eb_idle_votes = 0
        elif state.boiler_mode == "unknown" and unclamped and actual_drop > 0.02:
            # Tank-size-invariant loaded release probe via two-point load-vs-drop anchors
            load_w = state.prev_reheat_sum_w
            if state.rel_min_load_w is None or load_w < state.rel_min_load_w:
                state.rel_min_load_w = load_w
                state.rel_min_load_drop_k = actual_drop
            if state.rel_max_load_w is None or load_w > state.rel_max_load_w:
                state.rel_max_load_w = load_w
                state.rel_max_load_drop_k = actual_drop

            if (
                state.rel_min_load_w is not None
                and state.rel_max_load_w is not None
                and state.rel_max_load_w >= 2.5 * max(state.rel_min_load_w, 1.0)
                and (state.rel_max_load_w - state.rel_min_load_w) >= 15_000.0
            ):
                load_ratio = (state.rel_max_load_w + loss_w) / max(
                    state.rel_min_load_w + loss_w, 1.0
                )
                drop_ratio = state.rel_max_load_drop_k / max(state.rel_min_load_drop_k, 1.0e-4)
                drop_diff = abs(state.rel_max_load_drop_k - state.rel_min_load_drop_k)
                if (
                    drop_diff <= 0.15 * max(state.rel_max_load_drop_k, 0.25)
                    and state.rel_min_load_drop_k >= 0.05
                ):
                    state.legacy_votes += 1
                    state.eb_votes = 0
                elif (
                    0.55 * load_ratio <= drop_ratio <= 1.85 * load_ratio
                    and state.rel_max_load_drop_k >= 0.20
                ):
                    state.eb_votes += 1
                    state.legacy_votes = 0
            elif dt_eb_nom > 1.2 and abs(actual_drop - dt_eb_nom) <= 0.15 * dt_eb_nom:
                # Tight match to nominal energy balance under heavy continuous load
                state.eb_votes += 1
                state.legacy_votes = 0

        if state.boiler_mode == "unknown":
            if state.legacy_votes >= 2:
                state.boiler_mode = "legacy_follower"
            elif state.eb_votes >= 2:
                state.boiler_mode = "energy_balance"

        # Learn per-step cooling rate (legacy_follower)
        if (
            (state.boiler_mode == "legacy_follower" or state.legacy_votes >= 1)
            and water_obs_k > prev_sp + 0.1
            and 0.05 <= actual_drop <= 3.0
        ):
            if state.dt_cool_samples == 0:
                state.learned_dt_cool_k = actual_drop
            else:
                state.learned_dt_cool_k = 0.7 * state.learned_dt_cool_k + 0.3 * actual_drop
            state.dt_cool_samples += 1

        # Learn effective tank heat capacity K_tank [W/K] (energy_balance)
        if (
            state.boiler_mode == "energy_balance"
            and unclamped
            and state.prev_reheat_sum_w >= 10_000.0
            and actual_drop >= 0.25
        ):
            k_sample = float(np.clip(total_draw_w / actual_drop, 4000.0, 120_000.0))
            if state.k_tank_samples == 0:
                state.learned_k_tank_wk = k_sample
            else:
                state.learned_k_tank_wk = 0.8 * state.learned_k_tank_wk + 0.2 * k_sample
            state.k_tank_samples += 1

    # 2. Charge transition (T_sp near 350 K while tank was strictly below setpoint)
    elif prev_sp >= cfg.hot_storage_high_k - 1.0 and prev_w < prev_sp - 0.1:
        if 0.25 <= actual_delta <= 5.0 and water_obs_k < prev_sp - 0.05:
            if state.dt_heat_samples == 0:
                state.learned_dt_heat_k = actual_delta
            else:
                state.learned_dt_heat_k = 0.7 * state.learned_dt_heat_k + 0.3 * actual_delta
            state.dt_heat_samples += 1


def _compute_eb_taper_hours(
    state: HydronicState,
    band: BandDecision,
    water_obs_k: float,
    req_k: float,
    cfg: HS348PhysARXConfig,
) -> float:
    """Compute energy_balance EOD taper window [hours].

    On weekdays, keeps fixed `eod_taper_hours` (tank retains ~96% heat overnight).
    On Friday afternoons (`not next_day_is_workday`), dynamically extends taper up to
    `eod_weekend_max_taper_hours` when stored tank energy above `req_k + margin` can
    sustain the estimated remaining heating load before the 60-hour weekend.
    """
    if band.next_day_is_workday:
        return cfg.eod_taper_hours
    base_h = cfg.eod_weekend_taper_hours
    max_h = max(base_h, cfg.eod_weekend_max_taper_hours)
    headroom_k = max(0.0, water_obs_k - (req_k + cfg.eod_weekend_taper_margin_k))
    if headroom_k <= 0.5:
        return base_h
    k_tank = float(np.clip(state.learned_k_tank_wk, 4000.0, 120_000.0))
    load_est_w = max(state.active_reheat_ema_w, state.prev_reheat_sum_w, 500.0)
    loss_w = BOILER_UA_LOSS_WK * max(0.0, water_obs_k - state.prev_outside_mean_k)
    coast_h = 0.85 * (k_tank * headroom_k / max(load_est_w + loss_w, 500.0)) / 12.0
    return float(np.clip(max(base_h, coast_h), base_h, max_h))


def prepare_hydronic_step(
    state: HydronicState,
    step_count: int,
    dec: DecodedObs,
    band: BandDecision,
    cfg: HS348PhysARXConfig,
) -> HydronicContext:
    """Run online boiler ID before Layer 4 and compute air-water coupling context."""
    if dec.water_valid:
        state.last_valid_water_k = float(dec.water_temp_k)
    else:
        state.invalid_water_observations += 1
    water_obs_k = float(np.clip(float(dec.water_temp_k), 150.0, 450.0))

    _update_boiler_mode_and_rates(state, water_obs_k, dec.water_valid, cfg)

    dt_cool = float(np.clip(state.learned_dt_cool_k, 0.05, 3.0))
    dt_heat = float(np.clip(state.learned_dt_heat_k, 0.25, 5.0))
    high_stop = cfg.hot_storage_high_k - cfg.hot_storage_high_tol_k

    if cfg.use_resonant_legacy_low:
        # Resonant 1-charge-step cycle lower bound with +0.5*dt_cool float32 jitter guard.
        # For default (dt_heat=2.5, dt_cool=0.5): n_rel=5 -> 347.75 K (matches hot-storage348!).
        n_rel = max(1, int(math.floor((dt_heat + 1.0e-6) / dt_cool)))
        low_thresh_k = float(
            np.clip(
                cfg.hot_storage_high_k - n_rel * dt_cool + 0.5 * dt_cool,
                WATER_TEMP_MIN_K,
                high_stop - 0.1,
            )
        )
    else:
        low_thresh_k = float(np.clip(cfg.hot_storage_low_k, WATER_TEMP_MIN_K, high_stop - 0.1))

    mode = state.boiler_mode
    if mode in ("energy_balance", "instantaneous"):
        taper_h = _compute_eb_taper_hours(
            state, band, water_obs_k, WATER_TEMP_MIN_K + 8.0, cfg
        )
        in_taper = (
            mode == "energy_balance"
            and dec.water_valid
            and band.control_occupied
            and band.rem_to_end_hours <= taper_h
            and water_obs_k > WATER_TEMP_MIN_K + 8.0
        )
        if in_taper:
            eff_gas_scale = (
                cfg.eb_weekday_taper_gas_scale
                if band.next_day_is_workday
                else cfg.eb_weekend_taper_gas_scale
            )
        else:
            eff_gas_scale = 1.0
        is_charge_step = not in_taper
        is_precharge_buf = False
    elif mode == "legacy_follower":
        if not dec.water_valid:
            eff_gas_scale = 1.0
            is_charge_step = True
            is_precharge_buf = False
        else:
            will_charge = (water_obs_k < low_thresh_k) or (
                state.charging and water_obs_k < high_stop
            )
            is_charge_step = will_charge
            if will_charge:
                eff_gas_scale = 1.0
                is_precharge_buf = False
            else:
                eff_gas_scale = cfg.legacy_release_gas_scale
                next_will_charge = (water_obs_k - dt_cool) < low_thresh_k
                recently_heated = state.ever_heated and (
                    (int(step_count) - state.last_heating_step) <= 3
                )
                is_precharge_buf = (
                    next_will_charge
                    and band.control_occupied
                    and recently_heated
                    and band.rem_to_end_hours > cfg.opportunistic_recharge_min_rem_hours
                )
    else:
        # Unknown startup probe (first 1-2 steps): neutral gas pricing, no load shift
        eff_gas_scale = 1.0
        is_charge_step = (water_obs_k < low_thresh_k) or (
            state.charging and water_obs_k < high_stop
        )
        is_precharge_buf = False

    return HydronicContext(
        water_obs_k=water_obs_k,
        water_valid=dec.water_valid,
        boiler_mode=mode,
        low_thresh_k=low_thresh_k,
        high_stop_k=high_stop,
        dt_cool_k=dt_cool,
        dt_heat_k=dt_heat,
        effective_lam_gas_scale=eff_gas_scale,
        is_charge_step_if_heating=is_charge_step,
        is_precharge_buffer_step=is_precharge_buf,
    )


def _legacy_reserve_target(
    state: HydronicState,
    step_count: int,
    water_obs_k: float,
    req_k: float,
    cfg: HS348PhysARXConfig,
) -> float:
    """hot-storage348 ObservedWaterCoastPolicy + DemandTrackingWaterPolicy idle target."""
    qualified = state.ever_heated and (
        (int(step_count) - state.last_heating_step) < cfg.legacy_hold_steps
    )
    if qualified:
        if state.initial_reserve_water_k is None:
            state.initial_reserve_water_k = water_obs_k
        value = float(
            np.clip(
                max(cfg.legacy_min_heating_target_k, water_obs_k, req_k),
                WATER_TEMP_MIN_K,
                WATER_TEMP_MAX_K,
            )
        )
        state.held_water_target = value
        state.legacy_hold_coast_steps += 1
        return value

    state.held_water_target = None
    if state.ever_heated:
        state.legacy_hold_coast_steps += 1
        return float(np.clip(water_obs_k, WATER_TEMP_MIN_K, WATER_TEMP_MAX_K))
    return WATER_TEMP_MIN_K


def solve_hydronics_and_hot_storage(
    state: HydronicState,
    hyd_ctx: HydronicContext,
    step_count: int,
    dec: DecodedObs,
    band: BandDecision,
    conductance: np.ndarray,
    supply: np.ndarray,
    reheat: np.ndarray,
    required_water_k: float,
    lam_elec: float,
    lam_gas: float,
    idx: IndexMaps,
    cfg: HS348PhysARXConfig,
) -> HydronicDecision:
    """Solve near-minimum pump pressure, float32-safe valves, and dual-regime water target."""
    water_obs_k = hyd_ctx.water_obs_k
    reheat_arr = np.asarray(reheat, dtype=np.float64)
    total_reheat = float(np.sum(reheat_arr))
    supply_arr = np.asarray(supply, dtype=np.float64)
    cond_arr = np.asarray(conductance, dtype=np.float64)
    water_gap = np.maximum(water_obs_k - supply_arr, 0.0)
    valve_rng = idx.valve_range
    press_rng = idx.hws_press_range
    valve_cap = min(1.0, valve_rng.max_native)
    if not math.isfinite(valve_cap) or valve_cap <= 0.0:
        valve_cap = 1.0
    max_dp_allowed = min(HWS_MAX_DP_BAR, press_rng.max_native)
    min_dp_allowed = max(0.0, press_rng.min_native)
    valves_dec = np.zeros(idx.V, dtype=np.float64)

    # 1. Near-minimum pump pressure (1.001x dp_min) + upward float32 quantization
    if total_reheat <= 1.0e-8:
        hws_run = 0
        dp_final = 0.0
        encoded_dp = idx.zero_dp_f32
        encoded_valves = idx.zero_valves_f32
        actual_reheat = np.zeros(idx.V, dtype=np.float64)
        actual_req_k = WATER_TEMP_MIN_K
    else:
        valve_need = reheat_arr / (WATER_VALVE_CAPACITY * np.maximum(water_obs_k - supply_arr, 1.0))
        max_vneed = float(np.max(valve_need)) if valve_need.size else 0.0
        dp_min = (max_vneed / valve_cap) ** 2
        dp_target = float(np.clip(cfg.pump_safety_factor * dp_min, min_dp_allowed, max_dp_allowed))

        if dp_target <= 1.0e-8:
            hws_run = 0
            dp_final = 0.0
            encoded_dp = idx.zero_dp_f32
            encoded_valves = idx.zero_valves_f32
            actual_reheat = np.zeros(idx.V, dtype=np.float64)
            actual_req_k = WATER_TEMP_MIN_K
        else:
            hws_run = 1
            flow_product = np.minimum(valve_need, valve_cap * math.sqrt(max(max_dp_allowed, 0.0)))
            encoded_dp = encode_action_upward_scalar(dp_target, press_rng)
            dp_dec = float(decode_action_value(encoded_dp, press_rng))

            quant_ok = False
            encoded_valves = idx.zero_valves_f32
            new_product = np.zeros(idx.V, dtype=np.float64)

            if math.isfinite(dp_dec) and 0.0 < dp_dec <= max_dp_allowed + 1.0e-9:
                sqrt_dp = math.sqrt(dp_dec)
                desired_valves = flow_product / sqrt_dp
                if not bool(np.any(desired_valves > valve_cap + FLOW_PRODUCT_TOLERANCE)):
                    clipped_valves = np.clip(desired_valves, 0.0, valve_cap)
                    encoded_valves = encode_action_upward_array(clipped_valves, valve_rng)
                    valves_dec = np.clip(
                        np.asarray(decode_action_value(encoded_valves, valve_rng), dtype=np.float64),
                        0.0,
                        valve_cap,
                    )
                    new_product = valves_dec * sqrt_dp
                    diff = new_product - flow_product
                    tol = FLOW_PRODUCT_TOLERANCE * np.maximum(1.0, flow_product)
                    quant_ok = (
                        bool(np.all(np.isfinite(new_product)))
                        and not bool(np.any(valves_dec > valve_cap + FLOW_PRODUCT_TOLERANCE))
                        and not bool(np.any(np.abs(diff) > tol))
                        and not bool(np.any(diff < -tol))
                    )

            if not quant_ok:
                state.hydraulic_quant_fallback_steps += 1
                dp_fb = float(
                    np.clip(
                        max(cfg.pump_fallback_safety_factor * dp_min, dp_target),
                        min_dp_allowed,
                        max_dp_allowed,
                    )
                )
                encoded_dp = encode_action_upward_scalar(dp_fb, press_rng)
                dp_dec = float(
                    np.clip(float(decode_action_value(encoded_dp, press_rng)), 0.0, max_dp_allowed)
                )
                if dp_dec > 1.0e-12:
                    sqrt_dp = math.sqrt(dp_dec)
                    desired_valves_fb = np.clip(flow_product / sqrt_dp, 0.0, valve_cap)
                    encoded_valves = encode_action_upward_array(desired_valves_fb, valve_rng)
                    valves_dec = np.clip(
                        np.asarray(decode_action_value(encoded_valves, valve_rng), dtype=np.float64),
                        0.0,
                        valve_cap,
                    )
                    new_product = valves_dec * sqrt_dp
                else:
                    hws_run = 0
                    dp_dec = 0.0
                    encoded_dp = idx.zero_dp_f32
                    encoded_valves = idx.zero_valves_f32
                    valves_dec.fill(0.0)
                    new_product = np.zeros(idx.V, dtype=np.float64)

            dp_final = dp_dec
            actual_reheat = np.minimum(
                WATER_VALVE_CAPACITY * new_product * water_gap,
                cond_arr * np.maximum(MAX_DISCHARGE_K - supply_arr, 0.0),
            )
            active_mask = reheat_arr > cfg.active_reheat_thresh_w
            if bool(np.any(active_mask)):
                actual_req_k = float(
                    np.clip(
                        float(
                            np.max(
                                supply_arr[active_mask]
                                + reheat_arr[active_mask] / WATER_VALVE_CAP_MAX
                            )
                        ),
                        WATER_TEMP_MIN_K,
                        WATER_TEMP_MAX_K,
                    )
                )
            else:
                actual_req_k = WATER_TEMP_MIN_K

    # 2. Dual-Regime Hot-Storage348 FSM
    req_k = (
        float(np.clip(required_water_k, WATER_TEMP_MIN_K, WATER_TEMP_MAX_K))
        if math.isfinite(required_water_k)
        else WATER_TEMP_MAX_K
    )
    oat_mean = float(np.mean(dec.outside_ahu)) if dec.outside_ahu.size else 290.0
    mode = hyd_ctx.boiler_mode
    is_active_heat = total_reheat > cfg.active_reheat_thresh_w

    if not hyd_ctx.water_valid:
        # Water sensor dropout protection (preserved from hot-storage348):
        # never oscillate release/charge blind on stale/invalid telemetry.
        state.sensor_fallback_steps += 1
        if is_active_heat:
            state.last_heating_step = int(step_count)
            state.ever_heated = True
            state.charging = True
            if mode in ("energy_balance", "instantaneous"):
                water_sp_k = cfg.hot_storage_high_k
            else:
                water_sp_k = _legacy_reserve_target(state, step_count, water_obs_k, req_k, cfg)
            state.held_water_target = water_sp_k
        elif mode in ("energy_balance", "instantaneous"):
            water_sp_k = WATER_TEMP_MIN_K
            state.charging = False
        else:
            water_sp_k = _legacy_reserve_target(state, step_count, water_obs_k, req_k, cfg)
    elif is_active_heat:
        # Mode A: ACTIVE_HEATING
        state.last_heating_step = int(step_count)
        state.ever_heated = True
        if state.initial_reserve_water_k is None:
            state.initial_reserve_water_k = water_obs_k

        if mode in ("energy_balance", "instantaneous"):
            # True energy-balance tank (or instantaneous ASHP): hold 350 K continuously for
            # minimum pump power & full coil capacity; taper before night/weekend on tanks.
            taper_h = _compute_eb_taper_hours(state, band, water_obs_k, req_k, cfg)
            taper_margin = (
                cfg.eod_taper_margin_k
                if band.next_day_is_workday
                else cfg.eod_weekend_taper_margin_k
            )
            if (
                mode == "energy_balance"
                and band.control_occupied
                and band.rem_to_end_hours <= taper_h
                and water_obs_k > req_k + taper_margin
            ):
                state.charging = False
                water_sp_k = cfg.release_command_k
                state.taper_steps += 1
            else:
                state.charging = True
                water_sp_k = cfg.hot_storage_high_k
                state.charge_steps += 1
            state.hot_storage_temp_sum_k += water_obs_k
            state.hot_storage_req_sum_k += actual_req_k
        else:
            # legacy_follower (or unknown startup probe): core hot-storage348 hysteresis band
            # upgraded with float32-safe high stop, resonant floor & capacity guard.
            if (
                band.control_occupied
                and (not band.next_day_is_workday)
                and band.rem_to_end_hours <= cfg.eod_taper_hours
                and water_obs_k > actual_req_k + cfg.eod_weekend_taper_margin_k
            ):
                state.charging = False
                water_sp_k = cfg.release_command_k
                state.taper_steps += 1
            else:
                capacity_short = water_obs_k < actual_req_k + cfg.capacity_short_margin_k
                if water_obs_k < hyd_ctx.low_thresh_k or capacity_short:
                    state.charging = True
                elif water_obs_k >= hyd_ctx.high_stop_k:
                    state.charging = False
                if state.charging:
                    water_sp_k = cfg.hot_storage_high_k
                    state.charge_steps += 1
                else:
                    water_sp_k = cfg.release_command_k
                    state.release_steps += 1
            state.hot_storage_temp_sum_k += water_obs_k
            state.hot_storage_req_sum_k += actual_req_k
        state.held_water_target = water_sp_k
    else:
        handled = False

        # Mode B1: Opportunistic Zero-Load Recharge (legacy_follower only)
        if (
            cfg.enable_legacy_opportunistic_recharge
            and mode == "legacy_follower"
            and band.control_occupied
            and state.ever_heated
            and (int(step_count) - state.last_heating_step)
            <= cfg.opportunistic_recharge_recent_steps
            and band.rem_to_end_hours > cfg.opportunistic_recharge_min_rem_hours
            and water_obs_k < hyd_ctx.low_thresh_k + 0.05
        ):
            state.charging = True
            water_sp_k = cfg.hot_storage_high_k
            state.opportunistic_charge_steps += 1
            state.held_water_target = water_sp_k
            handled = True

        # Mode B2: Arctic-Only Tank Pre-Warm (fires strictly when frozen zones exist)
        if (
            not handled
            and cfg.enable_arctic_tank_prewarm
            and mode in ("energy_balance", "legacy_follower")
            and not band.control_occupied
            and band.next_day_is_workday
            and band.any_frozen
            and band.precond_heat_hours > 0.0
            and water_obs_k < cfg.arctic_tank_prewarm_thresh_k
        ):
            steps_to_charge = math.ceil(
                max(0.0, cfg.hot_storage_high_k - water_obs_k) / max(hyd_ctx.dt_heat_k, 0.25)
            )
            h_tank_lead = (
                band.precond_heat_hours
                + (steps_to_charge + cfg.arctic_tank_prewarm_extra_steps) / 12.0
            )
            if 0.0 < band.rem_to_start_hours <= h_tank_lead:
                state.charging = True
                water_sp_k = cfg.hot_storage_high_k
                state.arctic_prewarm_steps += 1
                state.held_water_target = water_sp_k
                handled = True

        # Mode C: Idle Coast (regime-aware)
        if not handled:
            if mode == "legacy_follower":
                prev_hold_steps = state.legacy_hold_coast_steps
                water_sp_k = _legacy_reserve_target(state, step_count, water_obs_k, req_k, cfg)
                if state.legacy_hold_coast_steps == prev_hold_steps:
                    state.passive_coast_steps += 1
            else:
                # energy_balance, instantaneous, or initial 2-step unknown probe:
                # 310 K enables lossless passive coast with zero overnight burner firing.
                water_sp_k = WATER_TEMP_MIN_K
                state.charging = False
                state.passive_coast_steps += 1

    # 3. Credit-Aware Saturated-Coil Loop Optimizer (strictly legacy_follower ONLY)
    if (
        cfg.enable_legacy_loop_opt
        and mode == "legacy_follower"
        and hyd_ctx.water_valid
        and hws_run == 1
        and is_active_heat
        and cfg.loop_extra_flow_fraction > 0.0
    ):
        gap = water_obs_k - water_sp_k
        if gap > 1.0:
            coil_cap = cond_arr * np.maximum(MAX_DISCHARGE_K - supply_arr, 0.0)
            tol_w = cfg.loop_heat_abs_tol_w + cfg.loop_heat_rel_tol * actual_reheat
            saturated = (
                (actual_reheat > cfg.active_reheat_thresh_w)
                & (coil_cap > 0.0)
                & (np.abs(actual_reheat - coil_cap) <= tol_w)
            )
            sat_count = int(np.sum(saturated))
            if sat_count > 0:
                kv = KV_MAX_M3S_PER_SQRT_BAR
                flow_before = kv * math.sqrt(max(dp_final, 0.0)) * valves_dec
                total_heat = float(np.sum(actual_reheat))
                total_before = float(np.sum(flow_before))
                # Account for exact legacy tank cooling credit & dissipation (boiler.py L280-312)
                step_drop = min(hyd_ctx.dt_cool_k, gap)
                tank_credit_w = BOILER_K_TANK_WK * step_drop
                t_ret_before = water_obs_k - total_heat / max(CAP_WATER * total_before, 1.0e-12)
                t_sup_bill_before = max(water_sp_k, t_ret_before)
                flow_heat_before = CAP_WATER * total_before * max(
                    0.0, t_sup_bill_before - t_ret_before
                )
                loss_before = BOILER_UA_LOSS_WK * max(0.0, t_sup_bill_before - oat_mean)
                gas_before = max(0.0, flow_heat_before + loss_before - tank_credit_w)

                if gas_before > 1.0:
                    net_credit = max(0.0, tank_credit_w - loss_before)
                    zero_gas_flow = max(0.0, total_heat - net_credit) / (CAP_WATER * gap)
                    extra_req = cfg.loop_extra_flow_fraction * max(
                        0.0, zero_gas_flow - total_before
                    )
                    if extra_req > 1.0e-10:
                        unsat_flow = float(np.sum(flow_before[~saturated]))
                        target_p = (
                            (total_before + extra_req - unsat_flow)
                            / max(sat_count * kv * valve_cap, 1.0e-12)
                        ) ** 2
                        cand_p = min(max_dp_allowed, max(dp_final, target_p))
                        enc_p = encode_action_upward_scalar(cand_p, press_rng)
                        act_p = float(decode_action_value(enc_p, press_rng))
                        if math.isfinite(act_p) and 0.0 < act_p <= max_dp_allowed + 1.0e-9:
                            sqrt_act_p = math.sqrt(act_p)
                            max_fl = kv * sqrt_act_p * valve_cap
                            avail = np.where(
                                saturated, np.maximum(max_fl - flow_before, 0.0), 0.0
                            )
                            avail_sum = float(np.sum(avail))
                            if avail_sum > 1.0e-10:
                                frac = min(1.0, extra_req / avail_sum)
                                wanted_fl = flow_before + frac * avail
                                wanted_v = np.clip(wanted_fl / (kv * sqrt_act_p), 0.0, valve_cap)
                                enc_v = encode_action_upward_array(wanted_v, valve_rng)
                                act_v = np.clip(
                                    np.asarray(
                                        decode_action_value(enc_v, valve_rng), dtype=np.float64
                                    ),
                                    0.0,
                                    valve_cap,
                                )
                                flow_after = kv * sqrt_act_p * act_v
                                heat_after = np.minimum(
                                    CAP_WATER * flow_after * water_gap, coil_cap
                                )
                                diffs = np.abs(heat_after - actual_reheat)
                                if bool(np.all(np.isfinite(heat_after))) and not bool(
                                    np.any(diffs > tol_w)
                                ):
                                    total_after = float(np.sum(flow_after))
                                    total_heat_after = float(np.sum(heat_after))
                                    t_ret_after = water_obs_k - total_heat_after / max(
                                        CAP_WATER * total_after, 1.0e-12
                                    )
                                    t_sup_bill_after = max(water_sp_k, t_ret_after)
                                    flow_heat_after = CAP_WATER * total_after * max(
                                        0.0, t_sup_bill_after - t_ret_after
                                    )
                                    loss_after = BOILER_UA_LOSS_WK * max(
                                        0.0, t_sup_bill_after - oat_mean
                                    )
                                    gas_after = max(
                                        0.0, flow_heat_after + loss_after - tank_credit_w
                                    )
                                    pump_extra = (
                                        act_p * total_after - dp_final * total_before
                                    ) * PUMP_PA_OVER_EFF
                                    saving = lam_gas * (gas_before - gas_after) - lam_elec * pump_extra
                                    if math.isfinite(saving) and saving > 1.0e-9:
                                        dp_final = act_p
                                        encoded_dp = enc_p
                                        encoded_valves = enc_v
                                        actual_reheat = heat_after
                                        state.loop_adjusted_steps += 1
                                        state.loop_estimated_gas_saved_wsteps += (
                                            gas_before - gas_after
                                        )
                                        state.loop_pump_extra_wsteps += pump_extra

    # 4. Encode water setpoint to float32 and record previous-step state for boiler ID
    water_sp_k = float(
        np.clip(water_sp_k, idx.hws_temp_range.min_native, idx.hws_temp_range.max_native)
    )
    state.maximum_water_target_k = max(state.maximum_water_target_k, water_sp_k)
    encoded_water_sp = np.float32(encode_native_scalar(water_sp_k, idx.hws_temp_range))

    state.prev_water_sp_k = water_sp_k
    state.prev_water_obs_k = water_obs_k if hyd_ctx.water_valid else None
    actual_reheat_sum = float(np.sum(actual_reheat))
    state.prev_reheat_sum_w = actual_reheat_sum
    if actual_reheat_sum > cfg.active_reheat_thresh_w:
        if state.active_reheat_ema_w <= 0.0:
            state.active_reheat_ema_w = actual_reheat_sum
        else:
            state.active_reheat_ema_w = 0.85 * state.active_reheat_ema_w + 0.15 * actual_reheat_sum
    state.prev_outside_mean_k = oat_mean

    return HydronicDecision(
        hws_run=hws_run,
        hws_dp_bar=dp_final,
        hws_water_sp_k=water_sp_k,
        encoded_dp_f32=encoded_dp,
        encoded_valves_f32=encoded_valves,
        encoded_water_sp_f32=encoded_water_sp,
        actual_reheat=actual_reheat,
    )
