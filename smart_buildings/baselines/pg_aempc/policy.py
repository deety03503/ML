"""PG-AEMPC supervisory controller integrating physics priors, Kalman/DF-RLS, forecasting, ADMM-EMPC, and plant inversion."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from smart_buildings.baselines.pg_aempc.estimator import (
    init_observer_state,
    init_rls_state,
    step_estimator,
)
from smart_buildings.baselines.pg_aempc.forecaster import (
    init_occupancy_state,
    init_weather_state,
    step_forecaster,
)
from smart_buildings.baselines.pg_aempc.geometry import (
    extract_geometry_priors,
    init_rc_params,
)
from smart_buildings.baselines.pg_aempc.mapping import (
    build_index_maps,
    decode_observation,
    native_to_norm,
)
from smart_buildings.baselines.pg_aempc.mpc import MoveBlockedADMMPlanner
from smart_buildings.baselines.pg_aempc.plant_inversion import invert_plant
from smart_buildings.baselines.pg_aempc.types import (
    AHU_MAX_FLOW_M3S,
    ADMMState,
    AHUFSMState,
    HWSFSMState,
    IndexMaps,
    ObserverState,
    PlantDecision,
    PolicyConfig,
    WeatherForecastState,
)


def encode_action(plant: PlantDecision, idx: IndexMaps) -> dict[str, np.ndarray]:
    """Map native physical PlantDecision onto normalized [-1, 1] / {0, 1} action dict."""
    continuous = np.zeros(idx.n_continuous, dtype=np.float64)
    discrete = np.zeros(idx.n_discrete, dtype=np.int32)

    for a_idx in range(idx.K):
        d_i = int(idx.act_ahu_disc_idx[a_idx])
        if 0 <= d_i < idx.n_discrete:
            discrete[d_i] = 1 if plant.ahu_run[a_idx] > 0 else 0

        t_i = int(idx.act_ahu_temp_idx[a_idx])
        if 0 <= t_i < idx.n_continuous:
            continuous[t_i] = native_to_norm(
                float(plant.ahu_t_sp_k[a_idx]), idx.ahu_temp_ranges[a_idx]
            )

        p_i = int(idx.act_ahu_press_idx[a_idx])
        if 0 <= p_i < idx.n_continuous:
            continuous[p_i] = native_to_norm(
                float(plant.ahu_p_st_pa[a_idx]), idx.ahu_press_ranges[a_idx]
            )

        r_i = int(idx.act_ahu_recirc_idx[a_idx])
        if 0 <= r_i < idx.n_continuous:
            continuous[r_i] = native_to_norm(
                float(plant.ahu_recirc[a_idx]), idx.ahu_recirc_ranges[a_idx]
            )

    if 0 <= idx.act_hws_disc_idx < idx.n_discrete:
        discrete[idx.act_hws_disc_idx] = 1 if plant.hws_run > 0 else 0
    if idx.act_hws_temp_idx is not None and 0 <= idx.act_hws_temp_idx < idx.n_continuous:
        continuous[idx.act_hws_temp_idx] = native_to_norm(
            float(plant.hws_water_sp_k), idx.hws_temp_range
        )
    if idx.act_hws_press_idx is not None and 0 <= idx.act_hws_press_idx < idx.n_continuous:
        continuous[idx.act_hws_press_idx] = native_to_norm(
            float(plant.hws_dp_bar), idx.hws_press_range
        )

    for z_idx in range(idx.V):
        dz_i = int(idx.act_zone_damper_idx[z_idx])
        if 0 <= dz_i < idx.n_continuous:
            continuous[dz_i] = native_to_norm(
                float(plant.zone_damper[z_idx]), idx.zone_damper_range
            )
        rz_i = int(idx.act_zone_reheat_idx[z_idx])
        if 0 <= rz_i < idx.n_continuous:
            continuous[rz_i] = native_to_norm(
                float(plant.zone_reheat_valve[z_idx]), idx.zone_reheat_range
            )

    continuous_safe = np.clip(
        np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0),
        -1.0,
        1.0,
    ).astype(np.float32)
    discrete_safe = np.where(discrete > 0, 1, 0).astype(np.int32)
    return {
        "continuous_action": continuous_safe,
        "discrete_action": discrete_safe,
    }


class PGAEMPCPolicy:
    """Zero-shot Physics-Guided Adaptive Economic MPC supervisory HVAC policy."""

    name = "pg_aempc"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        config: PolicyConfig | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.cfg = config if config is not None else PolicyConfig()
        self.idx = build_index_maps(building_meta_data, action_spec)
        self.n_discrete = self.idx.n_discrete
        self.n_continuous = self.idx.n_continuous
        self.num_ahus = self.idx.K

        self.geom = extract_geometry_priors(
            floor_plan=building_meta_data.get("floor_plan"),
            zone_map=building_meta_data.get("zone_map"),
            room_nums=self.idx.room_nums,
            num_floors=int(building_meta_data.get("num_floors", 1)),
        )
        self.planner = MoveBlockedADMMPlanner(self.cfg)
        self.reset()

    def reset(self) -> None:
        """Reset all episode-specific estimation, forecasting, FSM, and ADMM state."""
        self.rc = init_rc_params(self.geom)
        self.obs_state: ObserverState | None = None
        self.rls_state = init_rls_state(self.idx.V)
        self.weather_state: WeatherForecastState | None = None
        self.occ_state = init_occupancy_state()
        self.ahu_fsm = AHUFSMState(
            is_on=np.zeros(self.idx.K, dtype=bool),
            steps_in_state=np.full(self.idx.K, self.cfg.ahu_min_dwell, dtype=np.int32),
        )
        self.hws_fsm = HWSFSMState(is_on=False, steps_in_state=self.cfg.ahu_min_dwell)
        self.admm_state = ADMMState()
        self.ahu_max_flows = np.full(self.idx.K, AHU_MAX_FLOW_M3S, dtype=np.float64)

        self.step_count = 0
        self.prev_obs_clean: np.ndarray | None = None
        self.prev_plant: PlantDecision | None = None
        self.prev_t_out: float = 293.15
        self.prev_t_w: float = 320.0
        self.prev_comfort_now: bool = False

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute bounded hybrid HVAC control action for the current 5-minute step."""
        dec, obs_clean = decode_observation(
            obs=obs,
            idx=self.idx,
            step_count=self.step_count,
            prev_obs_clean=self.prev_obs_clean,
        )
        self.prev_obs_clean = obs_clean

        if self.step_count == 0 or self.obs_state is None or self.weather_state is None:
            self.obs_state = init_observer_state(dec.zone_temps_k, self.idx.V)
            self.weather_state = init_weather_state(dec.t_out_mean_k)
        else:
            occ_m_hat = float(self.occ_state.p_m_occ[0] * 1.0 + self.occ_state.p_m_occ[1] * 2.0)
            step_estimator(
                step_count=self.step_count,
                dec=dec,
                prev_plant=self.prev_plant,
                prev_t_out=self.prev_t_out,
                prev_t_w=self.prev_t_w,
                prev_comfort_now=self.prev_comfort_now,
                idx=self.idx,
                rc=self.rc,
                obs_state=self.obs_state,
                rls_state=self.rls_state,
                ahu_max_flows=self.ahu_max_flows,
                area_m2=self.geom.area_m2,
                cfg=self.cfg,
                m_occ_hat=occ_m_hat,
            )

        exo = step_forecaster(
            step_count=self.step_count,
            dec=dec,
            t_air_hat=self.obs_state.t_air,
            weather_state=self.weather_state,
            occ_state=self.occ_state,
            idx=self.idx,
            cfg=self.cfg,
        )

        mpc_plan = self.planner.solve(
            step_count=self.step_count,
            dec=dec,
            t_air_hat=self.obs_state.t_air,
            t_mass_hat=self.obs_state.t_mass,
            d_hat=self.obs_state.d_hat,
            rc=self.rc,
            geom=self.geom,
            exo=exo,
            idx=self.idx,
            admm_state=self.admm_state,
        )

        assert self.admm_state.r_shift is not None
        plant = invert_plant(
            dec=dec,
            t_air_hat=self.obs_state.t_air,
            exo=exo,
            mpc_plan=mpc_plan,
            admm_r_shift=self.admm_state.r_shift,
            ahu_max_flows=self.ahu_max_flows,
            ahu_fsm=self.ahu_fsm,
            hws_fsm=self.hws_fsm,
            idx=self.idx,
            cfg=self.cfg,
            occ_holiday_active=bool(exo.regime_key[1]),
        )

        action = encode_action(plant, self.idx)
        self.prev_plant = plant
        self.prev_t_out = dec.t_out_mean_k
        self.prev_t_w = dec.t_water_k
        self.prev_comfort_now = dec.comfort_now
        self.step_count += 1
        return action
