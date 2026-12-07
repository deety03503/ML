"""PG-RL-MPC supervisory controller with read-only unified weight loading and Shield 3 safe action encoding."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .forecaster_ml import (
    ZLPForecaster,
    init_occupancy_bayes_state,
    init_weather_ml_state,
    step_forecaster_ml,
)
from .geometry_gnn import GeoParamNet, extract_geometry_v2, init_rc_params_3node
from .mapping import build_index_maps, decode_observation, native_to_norm
from .plant_shield import (
    compute_reachable_tube,
    compute_reachable_tube_blocks,
    invert_plant_and_diff_hydronic,
)
from .rl_value_mpc import MoveBlocked3NodeADMMPlanner, PIVGMPCAgent
from .types import (
    AHU_MAX_FLOW_M3S,
    ADMMState3Node,
    AHUFSMState,
    HWSFSMState,
    IndexMaps,
    LTIBlockOps,
    PlantDecision,
    RLCacheState,
    RLMPCConfig,
    WeatherMLState,
    WorldModelStateBundle,
)
from .world_model import (
    ResDynNet,
    build_lti_block_ops,
    init_world_model_state,
    step_world_model,
)

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "weights_unified.npz"


def load_unified_weights(weights_path: Path | str | None = None) -> dict[str, np.ndarray] | None:
    """Read-only loader for weights_unified.npz; returns None for Safe Physics Fallback if missing."""
    path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        return {k: np.array(data[k], copy=True) for k in data.files}


def _filter_weight_block(
    weights: Mapping[str, np.ndarray] | None,
    flag_key: str,
) -> Mapping[str, np.ndarray] | None:
    if weights is None:
        return None
    if flag_key in weights:
        flag_val = int(np.asarray(weights[flag_key]).ravel()[0])
        if flag_val == 0:
            return None
    return weights


def encode_action_safe(plant: PlantDecision, idx: IndexMaps) -> dict[str, np.ndarray]:
    """Shield 3: Lock reheat valve to -1.0 when AHU or HWS is OFF, sanitize NaN/Inf, clip [-1, 1] / {0, 1}."""
    continuous = np.zeros(idx.n_continuous, dtype=np.float64)
    discrete = np.zeros(idx.n_discrete, dtype=np.int32)

    ahu_on_flags = np.zeros(idx.K, dtype=bool)
    for a_idx in range(idx.K):
        is_on = bool(plant.ahu_run[a_idx] > 0)
        ahu_on_flags[a_idx] = is_on
        d_i = int(idx.act_ahu_disc_idx[a_idx])
        if 0 <= d_i < idx.n_discrete:
            discrete[d_i] = 1 if is_on else 0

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

    hws_on = bool(plant.hws_run > 0)
    if 0 <= idx.act_hws_disc_idx < idx.n_discrete:
        discrete[idx.act_hws_disc_idx] = 1 if hws_on else 0
    if idx.act_hws_temp_idx is not None and 0 <= idx.act_hws_temp_idx < idx.n_continuous:
        continuous[idx.act_hws_temp_idx] = native_to_norm(
            float(plant.hws_water_sp_k), idx.hws_temp_range
        )
    if idx.act_hws_press_idx is not None and 0 <= idx.act_hws_press_idx < idx.n_continuous:
        continuous[idx.act_hws_press_idx] = native_to_norm(
            float(plant.hws_dp_bar), idx.hws_press_range
        )

    if idx.V > 0:
        z2a = idx.zone_to_ahu
        ahu_is_on_z = np.where((z2a >= 0) & (z2a < idx.K), ahu_on_flags[np.clip(z2a, 0, max(idx.K - 1, 0))], False)

        dz_idx = idx.act_zone_damper_idx
        dz_ok = (dz_idx >= 0) & (dz_idx < idx.n_continuous)
        if np.any(dz_ok):
            d_rng = idx.zone_damper_range
            d_vals = np.where(ahu_is_on_z[dz_ok], plant.zone_damper[dz_ok], d_rng.min_native)
            d_span = d_rng.max_native - d_rng.min_native
            d_norm = np.zeros_like(d_vals) if d_span <= 1e-12 else 2.0 * (d_vals - d_rng.min_native) / d_span - 1.0
            continuous[dz_idx[dz_ok]] = np.minimum(np.maximum(d_norm, -1.0), 1.0)

        rz_idx = idx.act_zone_reheat_idx
        rz_ok = (rz_idx >= 0) & (rz_idx < idx.n_continuous)
        if np.any(rz_ok):
            r_rng = idx.zone_reheat_range
            # Hard Shield 3 lock: reheat valve MUST be 0.0 (encoded -1.0) whenever AHU or HWS is OFF
            r_vals = np.where(ahu_is_on_z[rz_ok] & hws_on, plant.zone_reheat_valve[rz_ok], r_rng.min_native)
            r_span = r_rng.max_native - r_rng.min_native
            r_norm = np.zeros_like(r_vals) if r_span <= 1e-12 else 2.0 * (r_vals - r_rng.min_native) / r_span - 1.0
            continuous[rz_idx[rz_ok]] = np.minimum(np.maximum(r_norm, -1.0), 1.0)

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


class PGRLMPCPolicy:
    """Physics-Guided Graph World-Model & Residual Value-Guided MPC supervisory HVAC policy."""

    name = "pg_rl_mpc"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        config: RLMPCConfig | None = None,
        weights_path: Path | str | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.cfg = config if config is not None else RLMPCConfig()
        self.idx = build_index_maps(building_meta_data, action_spec)
        self.n_discrete = self.idx.n_discrete
        self.n_continuous = self.idx.n_continuous
        self.num_ahus = self.idx.K

        weights = load_unified_weights(weights_path)
        wm_weights = _filter_weight_block(weights, "meta/has_wm")
        fc_weights = _filter_weight_block(weights, "meta/has_fc")
        rl_weights = _filter_weight_block(weights, "meta/has_rl")

        self.geom = extract_geometry_v2(
            floor_plan=building_meta_data.get("floor_plan"),
            zone_map=building_meta_data.get("zone_map"),
            room_nums=self.idx.room_nums,
            num_floors=int(building_meta_data.get("num_floors", 1)),
        )
        self.geo_net = GeoParamNet(wm_weights, kappa_max=self.cfg.geo_kappa_max)
        self.dyn_net = ResDynNet(wm_weights)
        self.zlp_model = ZLPForecaster(fc_weights)
        self.rl_agent = PIVGMPCAgent(rl_weights, self.cfg)
        self.planner = MoveBlocked3NodeADMMPlanner(self.cfg)
        self.reset()

    def reset(self) -> None:
        """Reset all episode-specific 3-Node world-model, forecaster, RL cache, FSM, and ADMM states."""
        self.rc = init_rc_params_3node(self.geom, gnn=self.geo_net, cfg=self.cfg)
        self.lti_ops: LTIBlockOps = build_lti_block_ops(
            self.rc, self.cfg, step_count=0, regime_key=None
        )
        self.wm_state: WorldModelStateBundle | None = None
        self.weather_state: WeatherMLState | None = None
        self.occ_state = init_occupancy_bayes_state()
        self.rl_cache = RLCacheState()
        self.admm_state = ADMMState3Node()
        self.ahu_fsm = AHUFSMState(
            is_on=np.zeros(self.idx.K, dtype=bool),
            steps_in_state=np.full(self.idx.K, self.cfg.ahu_min_dwell, dtype=np.int32),
        )
        self.hws_fsm = HWSFSMState(is_on=False, steps_in_state=self.cfg.ahu_min_dwell)

        self.step_count = 0
        self.prev_obs_clean: np.ndarray | None = None
        self.prev_plant: PlantDecision | None = None
        self.prev_t_out: float = 293.15
        self.prev_t_w: float = 320.0
        self.prev_comfort_now: bool = False
        self.prev_eco_empty: bool = False

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute bounded hybrid HVAC control action for the current 5-minute step."""
        dec, obs_clean = decode_observation(
            obs=obs,
            idx=self.idx,
            step_count=self.step_count,
            prev_obs_clean=self.prev_obs_clean,
        )
        self.prev_obs_clean = obs_clean

        if self.step_count == 0 or self.wm_state is None or self.weather_state is None:
            self.wm_state = init_world_model_state(
                t_obs_0=dec.zone_temps_k,
                t_out_0=dec.t_out_mean_k,
                sec_of_day_0=dec.sec_of_day,
                rc=self.rc,
                geom=self.geom,
                idx=self.idx,
                ahu_max_flows=np.full(self.idx.K, AHU_MAX_FLOW_M3S, dtype=np.float64),
                dyn_net=self.dyn_net,
                cfg=self.cfg,
            )
            self.weather_state = init_weather_ml_state(dec.t_out_mean_k)
        else:
            m_occ_hat = float(self.occ_state.p_m_occ[0] * 1.0 + self.occ_state.p_m_occ[1] * 2.0)
            step_world_model(
                step_count=self.step_count,
                dec=dec,
                prev_plant=self.prev_plant,
                prev_t_out=self.prev_t_out,
                prev_t_w=self.prev_t_w,
                prev_comfort_now=self.prev_comfort_now,
                idx=self.idx,
                rc=self.rc,
                geom=self.geom,
                wm_state=self.wm_state,
                dyn_net=self.dyn_net,
                cfg=self.cfg,
                m_occ_hat=m_occ_hat,
                eco_empty_now=self.prev_eco_empty,
            )

        d_pad_h = self.rl_cache.res_act.delta_pad_heat if self.rl_cache.res_act is not None else 0.0
        d_pad_c = self.rl_cache.res_act.delta_pad_cool if self.rl_cache.res_act is not None else 0.0

        fc = step_forecaster_ml(
            step_count=self.step_count,
            dec=dec,
            t_air_hat=self.wm_state.t_air,
            sigma_t=self.wm_state.sigma_t,
            rc=self.rc,
            lti_d_z0=self.lti_ops.d_z0_3,
            weather_state=self.weather_state,
            occ_state=self.occ_state,
            idx=self.idx,
            zlp_model=self.zlp_model,
            cfg=self.cfg,
            d_pad_heat_res=d_pad_h,
            d_pad_cool_res=d_pad_c,
        )

        self.lti_ops = self.planner.ensure_lti_ops(
            step_count=self.step_count,
            rc=self.rc,
            exo=fc,
            lti_ops=self.lti_ops,
            v_zones=self.idx.V,
        )

        r_heat_max, r_cool_max, l_reach, u_reach = compute_reachable_tube(
            t_air_hat=self.wm_state.t_air,
            t_mass_hat=self.wm_state.t_mass,
            t_wall_hat=self.wm_state.t_wall,
            rc=self.rc,
            ops=self.lti_ops,
            dec=dec,
            fc=fc,
            idx=self.idx,
            cfg=self.cfg,
        )
        l_reach_blk, u_reach_blk = compute_reachable_tube_blocks(
            r_heat_max=r_heat_max,
            r_cool_max=r_cool_max,
            fc=fc,
            cfg=self.cfg,
        )

        t_comf_lo, t_comf_hi = self.idx.comfort_temp_window
        pi_heat = t_comf_lo - self.wm_state.t_air
        pi_cool = self.wm_state.t_air - t_comf_hi
        t_free_h = (
            self.admm_state.z_traj[:, -1]
            if (self.admm_state.z_traj is not None and self.admm_state.z_traj.shape[0] == self.idx.V)
            else self.wm_state.t_air
        )
        ahu_on_prev = (
            self.prev_plant.ahu_run
            if self.prev_plant is not None
            else np.zeros(self.idx.K, dtype=np.int32)
        )
        ahu_p_prev = (
            self.prev_plant.ahu_p_st_pa
            if self.prev_plant is not None
            else np.zeros(self.idx.K, dtype=np.float64)
        )
        hws_on_prev = bool(self.prev_plant.hws_run > 0) if self.prev_plant is not None else False

        term_val, res_act = self.rl_agent.infer(
            dec=dec,
            wm_state=self.wm_state,
            rc=self.rc,
            geom=self.geom,
            exo=fc,
            r_heat_max=r_heat_max,
            r_cool_max=r_cool_max,
            l_reach_0=l_reach,
            u_reach_0=u_reach,
            pi_heat=pi_heat,
            pi_cool=pi_cool,
            t_free_h=t_free_h,
            ahu_on_prev=ahu_on_prev,
            ahu_p_prev=ahu_p_prev,
            hws_on_prev=hws_on_prev,
            idx=self.idx,
            step_count=self.step_count,
            cache=self.rl_cache,
        )

        mpc_plan = self.planner.solve(
            step_count=self.step_count,
            dec=dec,
            wm_state=self.wm_state,
            rc=self.rc,
            geom=self.geom,
            exo=fc,
            lti_ops=self.lti_ops,
            admm_state=self.admm_state,
            term_val=term_val,
            res_act=res_act,
            l_reach_blk=l_reach_blk,
            u_reach_blk=u_reach_blk,
        )

        plant = invert_plant_and_diff_hydronic(
            dec=dec,
            wm_state=self.wm_state,
            rc=self.rc,
            ops=self.lti_ops,
            fc=fc,
            mpc_plan=mpc_plan,
            term_val=term_val,
            res_act=res_act,
            r_heat_max=r_heat_max,
            r_cool_max=r_cool_max,
            l_reach=l_reach,
            u_reach=u_reach,
            ahu_fsm=self.ahu_fsm,
            hws_fsm=self.hws_fsm,
            idx=self.idx,
            cfg=self.cfg,
        )

        action = encode_action_safe(plant, self.idx)
        self.prev_plant = plant
        self.prev_t_out = dec.t_out_mean_k
        self.prev_t_w = dec.t_water_k
        self.prev_comfort_now = dec.comfort_now
        self.prev_eco_empty = bool(fc.occ_holiday_active or fc.afternoon_empty_locked)
        self.step_count += 1
        return action
