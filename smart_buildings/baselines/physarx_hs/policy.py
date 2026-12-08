"""PhysARX-HS policy orchestration: Physics-Prior Dual-ARX Exact-Reward Hot-Storage Controller."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .geometry import build_geometry_priors
from .mapping import (
    build_index_maps,
    decode_observation,
    encode_native_array,
    encode_native_scalar,
)
from .observer import (
    advance_observer_after_action,
    compute_reference_free_drift,
    init_observer_state,
    learn_dual_observer,
    reconstruct_current_temperature,
)
from .plant_air import build_air_search_cache, choose_ahu_action
from .plant_hydronic import (
    init_hydronic_state,
    prepare_hydronic_step,
    solve_hydronics_and_hot_storage,
)
from .schedule import compute_target_band, init_schedule_state
from .types import (
    WATER_TEMP_MIN_K,
    HistoryEntry,
    HydronicState,
    ObserverState,
    PhysARXHSConfig,
    ScheduleState,
)


class PhysARXHSPolicy:
    """Five-layer pure-NumPy adaptive physics controller for Smart Buildings.

    Implements the official two-method competition API:
        policy = PhysARXHSPolicy(building_meta_data, action_spec)
        action = policy.get_action(obs)
    """

    name = "physarx_hs"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        config: PhysARXHSConfig | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.cfg = config if config is not None else PhysARXHSConfig()
        self.idx = build_index_maps(building_meta_data, action_spec, self.cfg)
        self.geom = build_geometry_priors(
            building_meta_data.get("floor_plan"),
            building_meta_data.get("zone_map"),
            self.idx,
        )
        self._air_cache = build_air_search_cache(self.cfg)
        self.n_discrete = self.idx.n_discrete
        self.n_continuous = self.idx.n_continuous
        self.num_ahus = self.idx.K
        self.reset()

    def reset(self) -> None:
        """Reset all episode-local adaptive states."""
        self.step_count = 0
        self.obs_state: ObserverState = init_observer_state(self.idx, self.geom, self.cfg)
        self.sched_state: ScheduleState = init_schedule_state(self.cfg)
        self.hyd_state: HydronicState = init_hydronic_state()
        self._last_valid_outside: np.ndarray | None = None
        self.last_action: dict[str, np.ndarray] | None = None
        self.heat_guard_activations = 0
        self.cool_guard_activations = 0
        self.pulse_activations = 0
        self.load_shift_activations = 0
        # Reusable per-step work arrays (mutated in-place, sliced/copied into history)
        self._continuous_buf = np.full(self.idx.n_continuous, -1.0, dtype=np.float32)
        self._discrete_buf = np.zeros(self.idx.n_discrete, dtype=np.int32)
        self._conductance_buf = np.zeros(self.idx.V, dtype=np.float64)
        self._supply_buf = np.empty(self.idx.V, dtype=np.float64)
        self._reheat_buf = np.zeros(self.idx.V, dtype=np.float64)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute hybrid HVAC action for the current 5-minute observation."""
        idx = self.idx
        cfg = self.cfg
        obs_state = self.obs_state

        # Layer 0: Safe physical-range observation decoding
        dec = decode_observation(
            obs,
            idx,
            self.step_count,
            obs_state.previous_observed,
            self.hyd_state.last_valid_water_k,
            self._last_valid_outside,
        )
        self._last_valid_outside = dec.outside_ahu

        # Layer 2a: Causal pre-fit learning & 1-step delay Smith Predictor
        learn_dual_observer(obs_state, dec.zone_temps_k, self.step_count, idx, self.geom, cfg)
        temperature = reconstruct_current_temperature(obs_state, dec.zone_temps_k, idx, self.geom)
        free_drift = compute_reference_free_drift(
            obs_state, temperature, dec.outside_zone, dec.comfort_now, idx, self.geom
        )

        # Layer 3: Occupancy/Holiday/Vacancy FSM, adaptive margin & physics-adaptive band
        band = compute_target_band(
            self.sched_state, dec, temperature, free_drift, obs_state, idx, cfg
        )

        # Layer 5a: Online boiler-regime ID & air-water coupling context (runs before Layer 4)
        hyd_ctx = prepare_hydronic_step(
            state=self.hyd_state,
            step_count=self.step_count,
            dec=dec,
            band=band,
            cfg=cfg,
        )

        # Lookup exact TOU + carbon marginal energy weights for current step
        wd_key = 1 if dec.weekday < 5 else 0
        lam_elec = float(idx.energy_lambda_elec_table[wd_key, dec.hour_int])
        lam_gas = float(idx.energy_lambda_gas_table[wd_key, dec.hour_int])

        # Prepare action & physical delivery buffers
        continuous = self._continuous_buf
        discrete = self._discrete_buf
        continuous.fill(np.float32(-1.0))
        discrete.fill(0)

        conductance = self._conductance_buf
        supply = self._supply_buf
        reheat = self._reheat_buf
        conductance.fill(0.0)
        np.copyto(supply, dec.outside_zone)
        reheat.fill(0.0)

        # Layer 4: Per-AHU exact-reward band-targeting air-side optimization
        required_water_k = WATER_TEMP_MIN_K
        for a_i, group in enumerate(idx.groups):
            if group.size == 0:
                continue
            choice = choose_ahu_action(
                ahu_index=a_i,
                group=group,
                temperature=temperature,
                free_drift=free_drift,
                low=band.low,
                high=band.high,
                max_flow=dec.zone_max_flows,
                outside=float(dec.outside_ahu[a_i]),
                water_temp_k=hyd_ctx.water_obs_k,
                lam_elec=lam_elec,
                lam_gas=lam_gas,
                band=band,
                hyd_ctx=hyd_ctx,
                obs_state=obs_state,
                idx=idx,
                geom=self.geom,
                cfg=cfg,
                cache=self._air_cache,
            )
            if choice.heat_guard_used:
                self.heat_guard_activations += 1
            if choice.cool_guard_used:
                self.cool_guard_activations += 1
            if choice.pulse_used:
                self.pulse_activations += 1
            if choice.load_shift_used:
                self.load_shift_activations += 1
            if choice.required_water_k > required_water_k:
                required_water_k = choice.required_water_k

            discrete[idx.ahu_disc_indices[a_i]] = choice.run
            continuous[idx.ahu_temp_indices[a_i]] = np.float32(
                encode_native_scalar(choice.setpoint, idx.ahu_temp_ranges[a_i])
            )
            continuous[idx.ahu_press_indices[a_i]] = np.float32(
                encode_native_scalar(choice.pressure, idx.ahu_press_ranges[a_i])
            )
            continuous[idx.ahu_recirc_indices[a_i]] = np.float32(
                encode_native_scalar(choice.recirc, idx.ahu_recirc_ranges[a_i])
            )
            if choice.run == 0:
                continuous[idx.damper_indices[group]] = idx.min_damper_f32
            else:
                continuous[idx.damper_indices[group]] = encode_native_array(
                    choice.damper, idx.damper_range
                ).astype(np.float32)

            conductance[group] = choice.conductance
            supply[group] = choice.supply
            reheat[group] = choice.reheat

        # Layer 5b: Float32-safe hydronics & dual-regime smart hot-storage FSM
        hyd = solve_hydronics_and_hot_storage(
            state=self.hyd_state,
            hyd_ctx=hyd_ctx,
            step_count=self.step_count,
            dec=dec,
            temperature=temperature,
            band=band,
            conductance=conductance,
            supply=supply,
            reheat=reheat,
            required_water_k=required_water_k,
            lam_elec=lam_elec,
            lam_gas=lam_gas,
            idx=idx,
            cfg=cfg,
        )

        discrete[idx.hws_disc_idx] = hyd.hws_run
        continuous[idx.valve_indices] = hyd.encoded_valves_f32
        if idx.hws_temp_idx is not None:
            continuous[idx.hws_temp_idx] = hyd.encoded_water_sp_f32
        if idx.hws_press_idx is not None:
            continuous[idx.hws_press_idx] = hyd.encoded_dp_f32

        # Layer 2b: Record exact post-quantization delivered quantities in history
        slow_snapshot = (
            obs_state.slow_temperature.copy()
            if obs_state.slow_temperature is not None
            else dec.zone_temps_k.copy()
        )
        entry = HistoryEntry(
            conductance=conductance.copy(),
            supply=supply.copy(),
            reheat=hyd.actual_reheat,
            outside=dec.outside_zone.copy(),
            mode=band.physical_schedule_mode,
            slow=slow_snapshot,
        )
        advance_observer_after_action(obs_state, dec.zone_temps_k, temperature, entry, cfg)
        self.step_count += 1

        # Safety invariant: finite float32 in [-1, 1] and int32 in {0, 1}
        if not bool(np.all(np.isfinite(continuous))):
            np.nan_to_num(continuous, copy=False, nan=-1.0, posinf=1.0, neginf=-1.0)
        np.clip(continuous, np.float32(-1.0), np.float32(1.0), out=continuous)
        cont_out = continuous.copy()
        disc_out = np.where(discrete > 0, 1, 0).astype(np.int32)
        action = {"continuous_action": cont_out, "discrete_action": disc_out}
        self.last_action = action
        return action

    def diagnostics(self) -> dict[str, Any]:
        """Return lightweight episode diagnostics for inspection."""
        return {
            "policy": self.name,
            "steps": self.step_count,
            "used_floor_plan": self.geom.used_floor_plan,
            "ref_prefit_error_mean_k": float(np.mean(self.obs_state.ref_prefit_error)),
            "arx_prefit_error_mean_k": float(np.mean(self.obs_state.arx_prefit_error)),
            "arx_updates": self.obs_state.arx_updates,
            "gated_zone_steps": self.obs_state.gated_zone_steps,
            "empty_day_relaxed_steps": self.sched_state.empty_day_relaxed_steps,
            "afternoon_locked_steps": self.sched_state.afternoon_locked_steps,
            "adaptive_margin_zone_steps": self.sched_state.adaptive_margin_zone_steps,
            "heat_guard_activations": self.heat_guard_activations,
            "cool_guard_activations": self.cool_guard_activations,
            "pulse_activations": self.pulse_activations,
            "load_shift_activations": self.load_shift_activations,
            "boiler_mode": self.hyd_state.boiler_mode,
            "energy_balance_detected": self.hyd_state.energy_balance_detected,
            "learned_dt_cool_k": self.hyd_state.learned_dt_cool_k,
            "learned_dt_heat_k": self.hyd_state.learned_dt_heat_k,
            "hot_storage_charge_steps": self.hyd_state.charge_steps,
            "hot_storage_release_steps": self.hyd_state.release_steps,
            "hot_storage_taper_steps": self.hyd_state.taper_steps,
            "hot_storage_precharge_steps": self.hyd_state.precharge_steps,
            "hot_storage_opportunistic_charge_steps": self.hyd_state.opportunistic_charge_steps,
            "hot_storage_passive_coast_steps": self.hyd_state.passive_coast_steps,
            "loop_adjusted_steps": self.hyd_state.loop_adjusted_steps,
            "loop_estimated_gas_saved_wsteps": self.hyd_state.loop_estimated_gas_saved_wsteps,
            "loop_pump_extra_wsteps": self.hyd_state.loop_pump_extra_wsteps,
        }
