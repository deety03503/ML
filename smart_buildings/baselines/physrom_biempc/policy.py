"""PhysROM-BiEMPC policy integration and safe hybrid-action encoding."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from .estimator_id import init_estimator_state, step_estimator_and_id
from .forecaster_gp import (
    init_gp_weather_state,
    init_occupancy_bayes_state,
    step_forecaster_gp,
)
from .geometry_prom import build_prom_geometry
from .mapping import build_index_maps, decode_observation, native_to_norm
from .supervisory_empc import refresh_lti_ops_24h, solve_supervisory_24h_empc
from .plant_minlp import solve_exact_bilinear_plant_minlp
from .types import (
    AHU_MAX_FLOW_M3S,
    AHU_MAX_RECIRC,
    AHU_MAX_SP_PA,
    AHU_MIN_SP_PA,
    SUPPLY_AIR_MAX_K,
    WATER_TEMP_MAX_K,
    WATER_TEMP_MIN_K,
    ActionRange,
    CostateBundle,
    EstimatorState5Node,
    GPWeatherState,
    IndexMaps,
    LTIBlockOps24h,
    OccupancyBayesState,
    PhysROMConfig,
    PlantDecision,
    PlantFSMState,
    PROMGeometry5State,
    SupervisoryWarmState,
    ZoneLTI5StateParams,
)

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parent / "weights" / "calibration.json"
_CALIBRATION_BOUNDS = {
    "kappa_wx": (0.05, 0.50),
    "kappa_pad": (0.10, 1.00),
    "base_pad_k": (0.02, 0.30),
    "id_prior_scale": (0.40, 2.00),
    "id_forgetting": (0.985, 0.999),
    "costate_curv_scale": (0.25, 3.00),
    "ahu_hyst_reward": (0.0, 5e-4),
    "reachable_tube_alpha": (0.50, 0.95),
}


def load_calibration_config(
    calib_path: Path | str | None = None,
    base_cfg: PhysROMConfig | None = None,
) -> PhysROMConfig:
    cfg = base_cfg or PhysROMConfig()
    path = Path(calib_path) if calib_path is not None else DEFAULT_CALIBRATION_PATH
    if not path.is_file():
        return cfg
    try:
        with path.open("r", encoding="utf-8") as calibration_file:
            data = json.load(calibration_file)
    except (OSError, json.JSONDecodeError):
        return cfg
    if not isinstance(data, Mapping):
        return cfg
    updates: dict[str, float] = {}
    allowed = {item.name for item in fields(PhysROMConfig)}
    for key, (lower, upper) in _CALIBRATION_BOUNDS.items():
        if key not in allowed or key not in data:
            continue
        try:
            value = float(data[key])
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            updates[key] = float(np.clip(value, lower, upper))
    return replace(cfg, **updates) if updates else cfg


def _put_normalized(
    continuous: np.ndarray, index: int | None, value: float, action_range: ActionRange
) -> None:
    if index is not None and 0 <= int(index) < continuous.size:
        continuous[int(index)] = native_to_norm(float(value), action_range)


def encode_action_safe(plant: PlantDecision, idx: IndexMaps) -> dict[str, np.ndarray]:
    continuous = np.zeros(idx.n_continuous, dtype=np.float64)
    discrete = np.zeros(idx.n_discrete, dtype=np.int32)
    ahu_active = np.zeros(idx.K, dtype=bool)
    for ahu in range(idx.K):
        is_on = bool(plant.ahu_run[ahu] > 0)
        ahu_active[ahu] = is_on
        discrete_index = int(idx.act_ahu_disc_idx[ahu])
        if 0 <= discrete_index < discrete.size:
            discrete[discrete_index] = int(is_on)
        _put_normalized(
            continuous, int(idx.act_ahu_temp_idx[ahu]), plant.ahu_t_sp_k[ahu], idx.ahu_temp_ranges[ahu]
        )
        _put_normalized(
            continuous,
            int(idx.act_ahu_press_idx[ahu]),
            plant.ahu_p_st_pa[ahu] if is_on else AHU_MIN_SP_PA,
            idx.ahu_press_ranges[ahu],
        )
        _put_normalized(
            continuous,
            int(idx.act_ahu_recirc_idx[ahu]),
            plant.ahu_recirc[ahu] if is_on else AHU_MAX_RECIRC,
            idx.ahu_recirc_ranges[ahu],
        )

    hws_active = bool(plant.hws_run > 0)
    if 0 <= idx.act_hws_disc_idx < discrete.size:
        discrete[idx.act_hws_disc_idx] = int(hws_active)
    hws_temp_cmd = (
        float(np.clip(plant.hws_water_sp_k, WATER_TEMP_MIN_K, WATER_TEMP_MAX_K))
        if np.isfinite(plant.hws_water_sp_k)
        else WATER_TEMP_MIN_K
    )
    _put_normalized(
        continuous,
        idx.act_hws_temp_idx,
        hws_temp_cmd,
        idx.hws_temp_range,
    )
    hws_dp_cmd = (
        float(plant.hws_dp_bar)
        if (hws_active and np.isfinite(plant.hws_dp_bar))
        else 0.0
    )
    _put_normalized(
        continuous,
        idx.act_hws_press_idx,
        hws_dp_cmd,
        idx.hws_press_range,
    )

    if idx.V > 0:
        valid_ahu_idx = (idx.zone_to_ahu >= 0) & (idx.zone_to_ahu < idx.K)
        zone_ahu_on = np.zeros(idx.V, dtype=bool)
        if np.any(valid_ahu_idx):
            zone_ahu_on[valid_ahu_idx] = ahu_active[idx.zone_to_ahu[valid_ahu_idx]]

        d_rng = idx.zone_damper_range
        d_span = max(d_rng.max_native - d_rng.min_native, 1.0e-12)
        d_vals = np.where(zone_ahu_on, plant.zone_damper, d_rng.min_native)
        d_norm = np.clip(
            d_rng.min_norm + ((d_vals - d_rng.min_native) / d_span) * (d_rng.max_norm - d_rng.min_norm),
            d_rng.min_norm,
            d_rng.max_norm,
        )
        d_norm = np.where(zone_ahu_on, d_norm, -1.0)
        valid_d = (idx.act_zone_damper_idx >= 0) & (idx.act_zone_damper_idx < continuous.size)
        if np.any(valid_d):
            continuous[idx.act_zone_damper_idx[valid_d]] = d_norm[valid_d]

        r_rng = idx.zone_reheat_range
        r_span = max(r_rng.max_native - r_rng.min_native, 1.0e-12)
        reheat_allowed = zone_ahu_on & hws_active
        r_vals = np.where(reheat_allowed, plant.zone_reheat_valve, r_rng.min_native)
        r_norm = np.clip(
            r_rng.min_norm + ((r_vals - r_rng.min_native) / r_span) * (r_rng.max_norm - r_rng.min_norm),
            r_rng.min_norm,
            r_rng.max_norm,
        )
        r_norm = np.where(reheat_allowed, r_norm, -1.0)
        valid_r = (idx.act_zone_reheat_idx >= 0) & (idx.act_zone_reheat_idx < continuous.size)
        if np.any(valid_r):
            continuous[idx.act_zone_reheat_idx[valid_r]] = r_norm[valid_r]

    continuous_safe = np.clip(
        np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0
    ).astype(np.float32)
    discrete_safe = np.where(discrete > 0, 1, 0).astype(np.int32)
    return {"continuous_action": continuous_safe, "discrete_action": discrete_safe}


class PhysROMBiEMPCPolicy:
    """Four-layer physical model predictive controller for hybrid HVAC actions."""

    name = "physrom_biempc"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        config: PhysROMConfig | None = None,
        calib_path: Path | str | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.cfg = load_calibration_config(calib_path, config)
        self.idx: IndexMaps = build_index_maps(building_meta_data, action_spec)
        self.n_discrete = self.idx.n_discrete
        self.n_continuous = self.idx.n_continuous
        self.num_ahus = self.idx.K
        self.geom: PROMGeometry5State = build_prom_geometry(
            building_meta_data.get("floor_plan"),
            building_meta_data.get("zone_map"),
            self.idx.room_nums,
            int(building_meta_data.get("num_floors", 1)),
            self.cfg,
        )
        self.reset()

    def reset(self) -> None:
        self.est: EstimatorState5Node | None = None
        self.params: ZoneLTI5StateParams | None = None
        self.wx_state: GPWeatherState | None = None
        self.occ_state: OccupancyBayesState = init_occupancy_bayes_state()
        self.ops: LTIBlockOps24h | None = None
        self.costate: CostateBundle | None = None
        self.warm_state = SupervisoryWarmState(
            q_prev=np.zeros((self.idx.V, 18), dtype=np.float64),
            z_disc_prev=np.zeros((self.idx.K, 18), dtype=np.float64),
            t_hw_prev=np.full(19, 320.0, dtype=np.float64),
        )
        self.fsm_state = PlantFSMState(
            ahu_is_on=np.zeros(self.idx.K, dtype=bool),
            ahu_steps_in_state=np.full(self.idx.K, self.cfg.ahu_min_dwell, dtype=np.int32),
            hws_is_on=False,
            hws_steps_in_state=self.cfg.ahu_min_dwell,
            ahu_max_flows=np.full(self.idx.K, AHU_MAX_FLOW_M3S, dtype=np.float64),
        )
        self.step_count = 0
        self.prev_obs_clean: np.ndarray | None = None
        self.prev_plant: PlantDecision | None = None
        self.prev_t_out = 293.15
        self.prev_t_w = 320.0
        self.prev_comfort_now = False

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        dec, obs_clean = decode_observation(
            obs,
            self.idx,
            self.step_count,
            self.prev_obs_clean,
        )
        self.prev_obs_clean = obs_clean
        if self.est is None or self.wx_state is None:
            self.est, self.params = init_estimator_state(
                dec.zone_temps_k, dec.t_out_mean_k, self.geom, self.cfg
            )
            self.wx_state = init_gp_weather_state(
                dec.t_out_mean_k, dec.sec_of_day, self.cfg
            )
            self.occ_state = init_occupancy_bayes_state()

        fc = step_forecaster_gp(
            self.step_count,
            dec,
            self.idx,
            self.wx_state,
            self.occ_state,
            self.cfg,
        )
        if self.step_count > 0:
            self.params = step_estimator_and_id(
                self.step_count,
                dec,
                self.prev_plant,
                self.prev_t_out,
                self.prev_t_w,
                self.prev_comfort_now,
                fc.occ_holiday_active,
                fc.afternoon_empty_locked,
                self.idx,
                self.geom,
                self.est,
                self.params,
                self.cfg,
            )
        regime = (dec.weekday, dec.comfort_now, dec.hws_run_obs)
        precond_window = (not dec.comfort_now) and (0 < fc.steps_to_next_comfort <= 12)
        eff_stride = (
            1
            if precond_window
            else (min(2, self.cfg.supervisory_stride) if dec.comfort_now else self.cfg.supervisory_stride)
        )
        if (
            self.costate is None
            or self.step_count % eff_stride == 0
            or self.warm_state.last_regime_key != regime
        ):
            self.ops = refresh_lti_ops_24h(
                self.step_count,
                self.params,
                self.geom,
                self.cfg,
                self.ops,
            )
            self.costate = solve_supervisory_24h_empc(
                self.step_count,
                self.est,
                self.params,
                self.geom,
                dec,
                fc,
                self.ops,
                self.idx,
                self.warm_state,
                self.cfg,
            )
        plant = solve_exact_bilinear_plant_minlp(
            dec,
            self.est,
            self.params,
            self.geom,
            fc,
            self.costate,
            self.prev_plant,
            self.idx,
            self.cfg,
            fsm_state=self.fsm_state,
        )
        action = encode_action_safe(plant, self.idx)
        self.prev_plant = plant
        self.prev_t_out = dec.t_out_mean_k
        self.prev_t_w = dec.t_water_k
        self.prev_comfort_now = dec.comfort_now
        self.step_count += 1
        return action