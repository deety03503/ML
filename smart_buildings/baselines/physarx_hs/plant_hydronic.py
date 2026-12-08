"""Layer 5: Dual-regime smart hot-storage FSM, online boiler ID, and float32-safe hydronics."""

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
    HydronicContext,
    HydronicDecision,
    HydronicState,
    IndexMaps,
    PhysARXHSConfig,
)


def init_hydronic_state() -> HydronicState:
    """Create fresh episode-local state for Layer 5 hydronics and hot storage."""
    return HydronicState()


def _update_boiler_mode_and_rates(
    state: HydronicState,
    water_obs_k: float,
    water_valid: bool,
    cfg: PhysARXHSConfig,
) -> None:
    """Identify boiler regime (energy_balance vs legacy_follower vs instantaneous) and rates online."""
    if not water_valid or state.prev_water_sp_k is None or state.prev_water_obs_k is None:
        return

    prev_sp = state.prev_water_sp_k
    prev_w = state.prev_water_obs_k
    actual_delta = water_obs_k - prev_w

    # 1. Release / Coast transition (T_sp <= 310.5 K while tank had stored heat > 315 K)
    if prev_sp <= WATER_TEMP_MIN_K + 0.5 and prev_w > 315.0:
        actual_drop = -actual_delta
        loss_w = BOILER_UA_LOSS_WK * max(0.0, prev_w - state.prev_outside_mean_k)
        dt_eb_cool = (state.prev_reheat_sum_w + loss_w) / BOILER_K_TANK_WK

        # Instantaneous heat source (e.g. tankless ASHP) jumps directly to setpoint
        if actual_drop > 5.0 and state.prev_reheat_sum_w < 50000.0:
            state.boiler_mode = "instantaneous"
            state.energy_balance_detected = True
            return

        if state.boiler_mode == "unknown":
            if dt_eb_cool < 0.10:
                # Idle step: energy_balance drops ~0.01-0.03 K; legacy drops ~0.50 K
                if actual_drop > max(0.15, 2.5 * dt_eb_cool):
                    state.legacy_votes += 1
                    state.eb_votes = 0
                elif actual_drop < 0.12 and abs(actual_drop - dt_eb_cool) < 0.08:
                    state.eb_votes += 1
                    state.legacy_votes = 0
            elif dt_eb_cool > 0.85:
                # Heavy heating release: energy_balance drops proportionally to Q_reheat
                if abs(actual_drop - dt_eb_cool) <= 0.25 * dt_eb_cool:
                    state.eb_votes += 1
                    state.legacy_votes = 0
                elif dt_eb_cool - actual_drop > max(0.25, 0.35 * dt_eb_cool) and actual_drop > 0.05:
                    state.legacy_votes += 1
                    state.eb_votes = 0
            else:
                # Medium load: only cast vote on clear disagreement with energy balance
                if abs(actual_drop - dt_eb_cool) > max(0.20, 0.40 * dt_eb_cool) and actual_drop > 0.05:
                    state.legacy_votes += 1
                    state.eb_votes = 0

            if state.legacy_votes >= 2:
                state.boiler_mode = "legacy_follower"
                state.energy_balance_detected = False
            elif state.eb_votes >= 2:
                state.boiler_mode = "energy_balance"
                state.energy_balance_detected = True
        elif state.boiler_mode == "energy_balance" and dt_eb_cool < 0.10:
            # Safety fallback if an idle drop later reveals a legacy setpoint-follower
            if actual_drop > max(0.15, 2.5 * dt_eb_cool):
                state.legacy_votes += 1
                if state.legacy_votes >= 2:
                    state.boiler_mode = "legacy_follower"
                    state.energy_balance_detected = False
            else:
                state.legacy_votes = 0

        # Learn per-step cooling rate in legacy_follower regime (unclamped above floor)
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

    # 2. Charge transition (T_sp near 350 K while tank was strictly below setpoint)
    elif prev_sp >= cfg.hot_storage_high_k - 1.0 and prev_w < prev_sp - 0.1:
        if 0.25 <= actual_delta <= 5.0 and water_obs_k < prev_sp - 0.05:
            if state.dt_heat_samples == 0:
                state.learned_dt_heat_k = actual_delta
            else:
                state.learned_dt_heat_k = 0.7 * state.learned_dt_heat_k + 0.3 * actual_delta
            state.dt_heat_samples += 1


def prepare_hydronic_step(
    state: HydronicState,
    step_count: int,
    dec: DecodedObs,
    band: BandDecision,
    cfg: PhysARXHSConfig,
) -> HydronicContext:
    """Run online boiler ID before Layer 4 and compute air-water coupling context."""
    if dec.water_valid:
        state.last_valid_water_k = float(dec.water_temp_k)
    water_obs_k = float(np.clip(float(dec.water_temp_k), 150.0, 450.0))

    _update_boiler_mode_and_rates(state, water_obs_k, dec.water_valid, cfg)

    dt_cool = float(np.clip(state.learned_dt_cool_k, 0.05, 3.0))
    dt_heat = float(np.clip(state.learned_dt_heat_k, 0.25, 5.0))
    high_stop = cfg.hot_storage_high_k - cfg.hot_storage_high_tol_k

    # Resonant 1-charge-step cycle lower bound with +/- 0.5*dt_cool float32 margin
    n_rel = max(1, int(math.floor((dt_heat + 1.0e-6) / dt_cool)))
    low_thresh_res = float(
        np.clip(
            cfg.hot_storage_high_k - n_rel * dt_cool + 0.5 * dt_cool,
            WATER_TEMP_MIN_K,
            high_stop - 0.1,
        )
    )

    mode = state.boiler_mode
    if mode in ("energy_balance", "instantaneous"):
        taper_h = cfg.eod_taper_hours if band.next_day_is_workday else cfg.eod_weekend_taper_hours
        in_taper = (
            mode == "energy_balance"
            and band.control_occupied
            and band.rem_to_end_hours <= taper_h
            and water_obs_k > WATER_TEMP_MIN_K + 8.0
        )
        eff_gas_scale = cfg.taper_gas_weight_scale if in_taper else 1.0
        is_charge_step = not in_taper
        is_precharge_buf = False
    elif mode == "legacy_follower":
        will_charge = (water_obs_k < low_thresh_res) or (state.charging and water_obs_k < high_stop)
        is_charge_step = will_charge
        if will_charge:
            eff_gas_scale = 1.0
            is_precharge_buf = False
        else:
            eff_gas_scale = cfg.release_gas_weight_scale
            next_step_will_charge = (water_obs_k - dt_cool) < low_thresh_res
            recently_heated = state.ever_heated and ((int(step_count) - state.last_heating_step) <= 3)
            is_precharge_buf = (
                next_step_will_charge
                and band.control_occupied
                and recently_heated
                and band.rem_to_end_hours > cfg.opportunistic_recharge_min_rem_hours
            )
    else:
        # Unknown mode (first 1-2 steps): keep neutral gas pricing and no load shift
        eff_gas_scale = 1.0
        is_charge_step = (water_obs_k < low_thresh_res) or (state.charging and water_obs_k < high_stop)
        is_precharge_buf = False

    return HydronicContext(
        water_obs_k=water_obs_k,
        boiler_mode=mode,
        low_thresh_resonant_k=low_thresh_res,
        high_stop_k=high_stop,
        dt_cool_k=dt_cool,
        dt_heat_k=dt_heat,
        effective_lam_gas_scale=eff_gas_scale,
        is_charge_step_if_heating=is_charge_step,
        is_precharge_buffer_step=is_precharge_buf,
    )


def solve_hydronics_and_hot_storage(
    state: HydronicState,
    hyd_ctx: HydronicContext,
    step_count: int,
    dec: DecodedObs,
    temperature: np.ndarray,
    band: BandDecision,
    conductance: np.ndarray,
    supply: np.ndarray,
    reheat: np.ndarray,
    required_water_k: float,
    lam_elec: float,
    lam_gas: float,
    idx: IndexMaps,
    cfg: PhysARXHSConfig,
) -> HydronicDecision:
    """Solve pump pressure, float32-safe valves, exact delivered reheat, and dual-regime FSM."""
    water_obs_k = hyd_ctx.water_obs_k

    # 1. Pump pressure & valve optimization with float32 upward quantization (Section 7.1)
    reheat_arr = np.asarray(reheat, dtype=np.float64)
    total_reheat = float(np.sum(reheat_arr))
    valves_dec = np.zeros(idx.V, dtype=np.float64)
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

    if total_reheat <= 1.0e-8:
        # Fast zero-reheat path (nights, weekends, cooling seasons)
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
                dp_fb = float(np.clip(max(1.05 * dp_min, dp_target), min_dp_allowed, max_dp_allowed))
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
                    new_product = np.zeros(idx.V, dtype=np.float64)

            dp_final = dp_dec
            actual_reheat = np.minimum(
                WATER_VALVE_CAPACITY * new_product * water_gap,
                cond_arr * np.maximum(MAX_DISCHARGE_K - supply_arr, 0.0),
            )
            active_mask = reheat_arr > 10.0
            if bool(np.any(active_mask)):
                actual_req_k = float(
                    np.clip(
                        float(np.max(supply_arr[active_mask] + reheat_arr[active_mask] / WATER_VALVE_CAP_MAX)),
                        WATER_TEMP_MIN_K,
                        WATER_TEMP_MAX_K,
                    )
                )
            else:
                actual_req_k = WATER_TEMP_MIN_K

    # 2. Dual-Regime Smart Hot-Storage FSM (Section 7.2)
    req_k = (
        float(np.clip(required_water_k, WATER_TEMP_MIN_K, WATER_TEMP_MAX_K))
        if math.isfinite(required_water_k)
        else WATER_TEMP_MAX_K
    )
    oat_mean = float(np.mean(dec.outside_ahu)) if dec.outside_ahu.size else 290.0
    mode = hyd_ctx.boiler_mode

    if total_reheat > 10.0:
        # Mode A: ACTIVE_HEATING
        state.last_heating_step = int(step_count)
        state.ever_heated = True

        if mode in ("energy_balance", "instantaneous"):
            # True energy-balance tank: hold 350 K continuously for min pump power,
            # discharging only during End-of-Day Taper (expanded before weekends)
            taper_h = cfg.eod_taper_hours if band.next_day_is_workday else cfg.eod_weekend_taper_hours
            taper_margin = (
                cfg.eod_taper_margin_k if band.next_day_is_workday else cfg.eod_weekend_taper_margin_k
            )
            if (
                mode == "energy_balance"
                and band.control_occupied
                and band.rem_to_end_hours <= taper_h
                and water_obs_k > req_k + taper_margin
            ):
                state.charging = False
                water_sp_k = WATER_TEMP_MIN_K
                state.taper_steps += 1
            else:
                state.charging = True
                water_sp_k = cfg.hot_storage_high_k
                state.charge_steps += 1
        else:
            # legacy_follower (or unknown startup probe): resonant 1-charge-step cycle
            # EOD Taper only before non-workdays so mid-week mornings avoid extra recharge
            if (
                band.control_occupied
                and (not band.next_day_is_workday)
                and band.rem_to_end_hours <= cfg.eod_taper_hours
                and water_obs_k > actual_req_k + cfg.eod_weekend_taper_margin_k
            ):
                state.charging = False
                water_sp_k = WATER_TEMP_MIN_K
                state.taper_steps += 1
            else:
                capacity_short = water_obs_k < actual_req_k + 0.5
                if water_obs_k < hyd_ctx.low_thresh_resonant_k or capacity_short:
                    state.charging = True
                elif water_obs_k >= hyd_ctx.high_stop_k:
                    state.charging = False
                if state.charging:
                    water_sp_k = cfg.hot_storage_high_k
                    state.charge_steps += 1
                else:
                    water_sp_k = WATER_TEMP_MIN_K
                    state.release_steps += 1
        state.held_water_target = water_sp_k
    else:
        precharge_triggered = False

        # Mode B1: Opportunistic Zero-Load Recharge (legacy_follower only)
        if (
            mode == "legacy_follower"
            and band.control_occupied
            and state.ever_heated
            and (int(step_count) - state.last_heating_step) <= cfg.opportunistic_recharge_recent_steps
            and band.rem_to_end_hours > cfg.opportunistic_recharge_min_rem_hours
            and water_obs_k < hyd_ctx.low_thresh_resonant_k + 0.05
        ):
            state.charging = True
            water_sp_k = cfg.hot_storage_high_k
            state.opportunistic_charge_steps += 1
            state.held_water_target = water_sp_k
            precharge_triggered = True

        # Mode B2: Optional Pre-Morning Cold Precharge (disabled by default to avoid
        # phantom pre-dawn tank burns on mild/mixed climates like Atlanta)
        if (
            cfg.enable_precharge
            and not precharge_triggered
            and mode != "instantaneous"
            and not band.control_occupied
            and band.next_day_is_workday
            and 0.0 < band.rem_to_start_hours <= cfg.precharge_window_hours
        ):
            min_zone_t = float(np.min(temperature)) if temperature.size else idx.comfort_band[0]
            recently_heated = state.ever_heated and (
                (int(step_count) - state.last_heating_step) < cfg.legacy_hold_steps
            )
            cold_morning = (
                recently_heated
                or (oat_mean < idx.comfort_band[0] - 4.0)
                or (min_zone_t < idx.comfort_band[0] - 1.5)
            )
            if cold_morning:
                steps_to_charge = math.ceil(
                    max(0.0, hyd_ctx.low_thresh_resonant_k - water_obs_k)
                    / max(hyd_ctx.dt_heat_k, 0.25)
                )
                h_boiler_lead = (
                    band.precond_heat_hours
                    + (steps_to_charge + cfg.precharge_lead_extra_steps) / 12.0
                )
                if band.rem_to_start_hours <= h_boiler_lead:
                    if water_obs_k < hyd_ctx.low_thresh_resonant_k:
                        state.charging = True
                    elif water_obs_k >= hyd_ctx.high_stop_k:
                        state.charging = False
                    if state.charging:
                        water_sp_k = cfg.hot_storage_high_k
                        state.precharge_steps += 1
                        state.held_water_target = water_sp_k
                        precharge_triggered = True

        # Mode C: IDLE_PASSIVE_COAST
        if not precharge_triggered:
            if mode != "legacy_follower":
                water_sp_k = WATER_TEMP_MIN_K
                state.charging = False
            else:
                qualified = state.ever_heated and (
                    (int(step_count) - state.last_heating_step) < cfg.legacy_hold_steps
                )
                if qualified:
                    water_sp_k = float(
                        np.clip(
                            max(cfg.legacy_min_heating_target_k, water_obs_k, req_k),
                            WATER_TEMP_MIN_K,
                            WATER_TEMP_MAX_K,
                        )
                    )
                    state.held_water_target = water_sp_k
                else:
                    water_sp_k = WATER_TEMP_MIN_K
                    state.held_water_target = None
            state.passive_coast_steps += 1

    # 2b. Dual-Regime Saturated-Coil Loop Optimizer (strictly legacy_follower ONLY;
    # disabled 100% under energy_balance = True to prevent wasted pump electricity)
    if (
        cfg.enable_legacy_loop_opt
        and mode == "legacy_follower"
        and hws_run == 1
        and total_reheat > 10.0
        and cfg.loop_extra_flow_fraction > 0.0
    ):
        gap = water_obs_k - water_sp_k
        if gap > 1.0:
            coil_cap = cond_arr * np.maximum(MAX_DISCHARGE_K - supply_arr, 0.0)
            tol_w = cfg.loop_heat_abs_tol_w + cfg.loop_heat_rel_tol * actual_reheat
            saturated = (
                (actual_reheat > 10.0)
                & (coil_cap > 0.0)
                & (np.abs(actual_reheat - coil_cap) <= tol_w)
            )
            sat_count = int(np.sum(saturated))
            if sat_count > 0:
                kv = KV_MAX_M3S_PER_SQRT_BAR
                flow_before = kv * math.sqrt(max(dp_final, 0.0)) * valves_dec
                total_heat = float(np.sum(actual_reheat))
                total_before = float(np.sum(flow_before))
                zero_flow_gas = total_heat / (CAP_WATER * gap)
                extra_req = cfg.loop_extra_flow_fraction * max(0.0, zero_flow_gas - total_before)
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
                        avail = np.where(saturated, np.maximum(max_fl - flow_before, 0.0), 0.0)
                        avail_sum = float(np.sum(avail))
                        if avail_sum > 1.0e-10:
                            frac = min(1.0, extra_req / avail_sum)
                            wanted_fl = flow_before + frac * avail
                            wanted_v = np.clip(wanted_fl / (kv * sqrt_act_p), 0.0, valve_cap)
                            enc_v = encode_action_upward_array(wanted_v, valve_rng)
                            act_v = np.clip(
                                np.asarray(decode_action_value(enc_v, valve_rng), dtype=np.float64),
                                0.0,
                                valve_cap,
                            )
                            flow_after = kv * sqrt_act_p * act_v
                            heat_after = np.minimum(CAP_WATER * flow_after * water_gap, coil_cap)
                            diffs = np.abs(heat_after - actual_reheat)
                            if bool(np.all(np.isfinite(heat_after))) and not bool(np.any(diffs > tol_w)):
                                total_after = float(np.sum(flow_after))
                                gas_before = max(0.0, total_heat - CAP_WATER * total_before * gap)
                                gas_after = max(
                                    0.0, float(np.sum(heat_after)) - CAP_WATER * total_after * gap
                                )
                                pump_extra = (act_p * total_after - dp_final * total_before) * PUMP_PA_OVER_EFF
                                saving = lam_gas * (gas_before - gas_after) - lam_elec * pump_extra
                                if math.isfinite(saving) and saving > 1.0e-9:
                                    dp_final = act_p
                                    encoded_dp = enc_p
                                    encoded_valves = enc_v
                                    actual_reheat = heat_after
                                    state.loop_adjusted_steps += 1
                                    state.loop_estimated_gas_saved_wsteps += gas_before - gas_after
                                    state.loop_pump_extra_wsteps += pump_extra

    # 3. Encode water setpoint to float32 and update previous-step state
    water_sp_k = float(
        np.clip(water_sp_k, idx.hws_temp_range.min_native, idx.hws_temp_range.max_native)
    )
    encoded_water_sp = np.float32(encode_native_scalar(water_sp_k, idx.hws_temp_range))

    state.prev_water_sp_k = water_sp_k
    state.prev_water_obs_k = water_obs_k if dec.water_valid else None
    state.prev_reheat_sum_w = float(np.sum(actual_reheat))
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
