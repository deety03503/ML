"""HS348-PhysARX policy orchestration.

Combines the proven `hot_storage348_nov14` foundation (`TightHotStorageReservePolicy`)
with verified pure-NumPy physics, geometry, reward-alignment, schedule, and dual-regime
boiler-identification improvements from `physarx_hs`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .building import init_building_state, update_building_profile
from .climate import init_climate_state, update_climate_profile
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
    BuildingState,
    ClimateState,
    HistoryEntry,
    HS348PhysARXConfig,
    HydronicState,
    ObserverState,
    ScheduleState,
)


class HS348PhysARXPolicy:
    """Adaptive physics-informed HVAC policy built on hot-storage348 + PhysARX upgrades.

    Implements the official competition two-method API (100% pure NumPy, episode-local):
        policy = HS348PhysARXPolicy(building_meta_data, action_spec)
        action = policy.get_action(obs)
    """

    name = "hs348_physarx"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        config: HS348PhysARXConfig | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        cfg = config if config is not None else HS348PhysARXConfig()
        if parameters:
            cfg = cfg.with_overrides(parameters)
        self.cfg = cfg

        self.idx = build_index_maps(building_meta_data, action_spec, self.cfg)
        self.geom = build_geometry_priors(
            building_meta_data.get("floor_plan"),
            building_meta_data.get("zone_map"),
            self.idx,
            self.cfg,
        )
        self._air_cache = build_air_search_cache(self.cfg)
        self.n_discrete = self.idx.n_discrete
        self.n_continuous = self.idx.n_continuous
        self.num_ahus = self.idx.K
        self.n_zones = self.idx.V
        self.reset()

    def reset(self) -> None:
        """Reset all episode-local adaptive state."""
        self.step_count = 0
        self.obs_state: ObserverState = init_observer_state(self.idx, self.geom, self.cfg)
        self.climate_state: ClimateState = init_climate_state()
        self.building_state: BuildingState = init_building_state(self.idx, self.geom)
        self.sched_state: ScheduleState = init_schedule_state(self.cfg)
        self.hyd_state: HydronicState = init_hydronic_state()
        self._last_climate_profile = None
        self._last_building_profile = None
        self._last_valid_outside: np.ndarray | None = None
        self.last_action: dict[str, np.ndarray] | None = None
        self.heat_guard_activations = 0
        self.cool_guard_activations = 0
        self.guard_shortfall_reduced_k = 0.0
        self.guard_target_shift_k = 0.0
        self.warm_oa_activations = 0
        self.free_warm_activations = 0
        self.flow_cap_activations = 0
        self.load_shift_activations = 0
        # Reusable per-step work buffers
        self._continuous_buf = np.full(self.idx.n_continuous, -1.0, dtype=np.float32)
        self._discrete_buf = np.zeros(self.idx.n_discrete, dtype=np.int32)
        self._conductance_buf = np.zeros(self.idx.V, dtype=np.float64)
        self._supply_buf = np.empty(self.idx.V, dtype=np.float64)
        self._reheat_buf = np.zeros(self.idx.V, dtype=np.float64)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute validated hybrid HVAC action for the current 5-minute observation."""
        idx = self.idx
        cfg = self.cfg
        obs_state = self.obs_state

        # Layer 0: Safe physical-range observation decoding
        dec = decode_observation(
            obs=obs,
            idx=idx,
            step_count=self.step_count,
            previous_zone_temps=obs_state.previous_observed,
            last_valid_water=self.hyd_state.last_valid_water_k,
            held_water_target=self.hyd_state.held_water_target,
            last_valid_outside=self._last_valid_outside,
        )
        self._last_valid_outside = dec.outside_ahu

        # Layer 2a: Split dual-observer pre-fit learning & 1-step Smith Predictor
        learn_dual_observer(obs_state, dec.zone_temps_k, self.step_count, idx, self.geom, cfg)
        temperature = reconstruct_current_temperature(
            obs_state, dec.zone_temps_k, idx, self.geom, cfg
        )
        # Always use true physical comfort_now for free drift (internal gain invariance)
        free_drift = compute_reference_free_drift(
            obs_state, temperature, dec.outside_zone, dec.comfort_now, idx, self.geom
        )

        # Layer 3a: Causal online climate-regime profile from OAT telemetry
        climate = update_climate_profile(self.climate_state, dec, idx, cfg)
        self._last_climate_profile = climate

        # Layer 3b: Causal online building-construction profile from geometry + RLS
        building = update_building_profile(
            self.building_state, obs_state, climate, self.step_count, self.geom, cfg
        )
        self._last_building_profile = building

        # Layer 3c: Adaptive comfort band, delay-safe Bayesian holiday FSM & pre-conditioning
        band = compute_target_band(
            self.sched_state,
            self.climate_state,
            climate,
            building,
            dec,
            temperature,
            free_drift,
            obs_state,
            idx,
            cfg,
        )

        # Layer 5a: Tank-size-invariant boiler regime ID & air-water coupling context
        hyd_ctx = prepare_hydronic_step(
            state=self.hyd_state,
            step_count=self.step_count,
            dec=dec,
            band=band,
            cfg=cfg,
        )

        # Lookup exact TOU + carbon marginal energy weights [reward-regret / W]
        wd_key = 1 if dec.weekday < 5 else 0
        lam_elec = float(idx.energy_lambda_elec_table[wd_key, dec.hour_int])
        lam_gas = float(idx.energy_lambda_gas_table[wd_key, dec.hour_int])

        # Prepare reusable work buffers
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

        # Layer 4: Per-AHU operating-point optimization + symmetric ARX slab guards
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
                climate=climate,
                building=building,
                hyd_ctx=hyd_ctx,
                obs_state=obs_state,
                idx=idx,
                geom=self.geom,
                cfg=cfg,
                cache=self._air_cache,
            )
            if choice.heat_guard_used:
                self.heat_guard_activations += 1
                self.guard_shortfall_reduced_k += choice.guard_shortfall_reduced_k
                self.guard_target_shift_k += choice.guard_target_shift_k
            if choice.cool_guard_used:
                self.cool_guard_activations += 1
                self.guard_shortfall_reduced_k += choice.guard_shortfall_reduced_k
                self.guard_target_shift_k += choice.guard_target_shift_k
            if choice.warm_oa_used:
                self.warm_oa_activations += 1
            if choice.free_warm_used:
                self.free_warm_activations += 1
            if choice.flow_capped:
                self.flow_cap_activations += 1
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

        # Layer 5b: Float32-safe near-minimum pump pressure & dual-regime hot-storage FSM
        hyd = solve_hydronics_and_hot_storage(
            state=self.hyd_state,
            hyd_ctx=hyd_ctx,
            step_count=self.step_count,
            dec=dec,
            band=band,
            climate=climate,
            conductance=conductance,
            supply=supply,
            reheat=reheat,
            required_water_k=required_water_k,
            lam_elec=lam_elec,
            lam_gas=lam_gas,
            idx=idx,
            cfg=cfg,
        )

        if idx.has_hws_disc:
            discrete[idx.hws_disc_idx] = hyd.hws_run
        continuous[idx.valve_indices] = hyd.encoded_valves_f32
        if idx.hws_temp_idx is not None:
            continuous[idx.hws_temp_idx] = hyd.encoded_water_sp_f32
        if idx.hws_press_idx is not None:
            continuous[idx.hws_press_idx] = hyd.encoded_dp_f32

        # Layer 2b: Record exact post-quantization delivered physical quantities into history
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
        advance_observer_after_action(
            obs_state,
            dec.zone_temps_k,
            temperature,
            entry,
            cfg,
            slow_tau_steps=building.slow_tau_steps,
        )
        self.step_count += 1

        # Output safety invariant: finite float32 in [-1, 1] and int32 in {0, 1}
        if not bool(np.all(np.isfinite(continuous))):
            np.nan_to_num(continuous, copy=False, nan=-1.0, posinf=1.0, neginf=-1.0)
        np.clip(continuous, np.float32(-1.0), np.float32(1.0), out=continuous)
        action = {
            "continuous_action": continuous.copy(),
            "discrete_action": np.where(discrete > 0, 1, 0).astype(np.int32),
        }
        self.last_action = action
        return action

    def diagnostics(self) -> dict[str, Any]:
        """Return lightweight episode diagnostics across all five layers."""
        hs_count = (
            self.hyd_state.charge_steps
            + self.hyd_state.release_steps
            + self.hyd_state.taper_steps
        )
        return {
            "policy": self.name,
            "steps": self.step_count,
            "used_zone_map": self.geom.used_zone_map,
            "used_floor_plan": self.geom.used_floor_plan,
            "ref_prefit_error_mean_k": float(np.mean(self.obs_state.ref_prefit_error)),
            "arx_prefit_error_mean_k": float(np.mean(self.obs_state.arx_prefit_error)),
            "arx_prefit_mae_k": self.obs_state.arx_error_sum
            / max(1, self.obs_state.arx_error_count),
            "arx_updates": self.obs_state.arx_updates,
            "gated_zone_steps": self.obs_state.gated_zone_steps,
            "gated_storage_mean_error_ratio": self.obs_state.storage_ref_ratio_sum
            / max(1, self.obs_state.gated_zone_steps),
            "empty_day_relaxed_steps": self.sched_state.empty_day_relaxed_steps,
            "bayesian_early_relaxed_steps": self.sched_state.bayesian_early_relaxed_steps,
            "afternoon_locked_steps": self.sched_state.afternoon_locked_steps,
            "adaptive_margin_zone_steps": self.sched_state.adaptive_margin_zone_steps,
            "startup_shape_steps": self.sched_state.startup_shape_steps,
            "arctic_precond_steps": self.sched_state.arctic_precond_steps,
            "extreme_heat_precond_steps": self.climate_state.extreme_heat_precond_steps,
            "econ_flush_steps": self.climate_state.econ_flush_steps,
            "climate_oat_ema_24h_k": self.climate_state.oat_ema_24h,
            "climate_dtr_ema_k": self.climate_state.dtr_ema_k,
            "climate_s_cold": self._last_climate_profile.s_cold
            if self._last_climate_profile is not None
            else 0.0,
            "climate_s_hot": self._last_climate_profile.s_hot
            if self._last_climate_profile is not None
            else 0.0,
            "climate_s_dtr": self._last_climate_profile.s_dtr
            if self._last_climate_profile is not None
            else 0.0,
            "climate_standby_min_k": self._last_climate_profile.standby_min_k
            if self._last_climate_profile is not None
            else self.cfg.standby_min_k,
            "climate_standby_max_k": self._last_climate_profile.standby_max_k
            if self._last_climate_profile is not None
            else self.cfg.standby_max_k,
            "building_gain_ratio_ema": self.building_state.gain_ratio_ema,
            "building_u_ratio_ema": self.building_state.u_ratio_ema,
            "building_confidence": self.building_state.confidence,
            "building_s_heavy": self._last_building_profile.s_heavy
            if self._last_building_profile is not None
            else 0.0,
            "building_s_light": self._last_building_profile.s_light
            if self._last_building_profile is not None
            else 0.0,
            "building_s_leaky": self._last_building_profile.s_leaky
            if self._last_building_profile is not None
            else 0.0,
            "building_slow_tau_steps": self._last_building_profile.slow_tau_steps
            if self._last_building_profile is not None
            else self.cfg.slow_tau_steps,
            "building_econ_flush_scale": self._last_building_profile.econ_flush_scale
            if self._last_building_profile is not None
            else 1.0,
            "heat_guard_activations": self.heat_guard_activations,
            "cool_guard_activations": self.cool_guard_activations,
            "guard_shortfall_reduced_k": self.guard_shortfall_reduced_k,
            "guard_target_shift_k": self.guard_target_shift_k,
            "warm_oa_activations": self.warm_oa_activations,
            "free_warm_activations": self.free_warm_activations,
            "flow_cap_activations": self.flow_cap_activations,
            "load_shift_activations": self.load_shift_activations,
            "boiler_mode": self.hyd_state.boiler_mode,
            "learned_dt_cool_k": self.hyd_state.learned_dt_cool_k,
            "learned_dt_heat_k": self.hyd_state.learned_dt_heat_k,
            "learned_k_tank_wk": self.hyd_state.learned_k_tank_wk,
            "initial_reserve_water_k": self.hyd_state.initial_reserve_water_k,
            "maximum_water_target_k": self.hyd_state.maximum_water_target_k,
            "held_water_target_k": self.hyd_state.held_water_target,
            "hot_storage_charge_steps": self.hyd_state.charge_steps,
            "hot_storage_release_steps": self.hyd_state.release_steps,
            "hot_storage_mean_water_k": self.hyd_state.hot_storage_temp_sum_k / max(1, hs_count),
            "hot_storage_mean_req_k": self.hyd_state.hot_storage_req_sum_k / max(1, hs_count),
            "hot_storage_taper_steps": self.hyd_state.taper_steps,
            "arctic_prewarm_steps": self.hyd_state.arctic_prewarm_steps,
            "opportunistic_charge_steps": self.hyd_state.opportunistic_charge_steps,
            "legacy_hold_coast_steps": self.hyd_state.legacy_hold_coast_steps,
            "passive_coast_steps": self.hyd_state.passive_coast_steps,
            "invalid_water_observations": self.hyd_state.invalid_water_observations,
            "sensor_fallback_steps": self.hyd_state.sensor_fallback_steps,
            "hydraulic_quant_fallback_steps": self.hyd_state.hydraulic_quant_fallback_steps,
            "loop_adjusted_steps": self.hyd_state.loop_adjusted_steps,
            "loop_estimated_gas_saved_wsteps": self.hyd_state.loop_estimated_gas_saved_wsteps,
            "loop_pump_extra_wsteps": self.hyd_state.loop_pump_extra_wsteps,
        }

    def experiment_diagnostics(self) -> dict[str, Any]:
        """Alias matching `hot-storage348` diagnostics interface."""
        return self.diagnostics()
