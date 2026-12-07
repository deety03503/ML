"""Metadata-driven observation decoding and action-index mapping."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from .types import (
    AHU_MAX_SP_PA,
    CARBON_ELEC_KG_PER_J,
    EF_GAS_KG_PER_J,
    GAS_PRICE_USD_PER_J,
    HWS_MAX_DP_BAR,
    P_ELEC_REF_PER_AHU,
    P_GAS_REF_PER_AHU,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
    VAV_MAX_FLOW_M3S,
    W_CARB,
    W_COST,
    WATER_TEMP_MAX_K,
    WATER_TEMP_MIN_K,
    WEEKDAY_ELEC_USD_PER_J,
    WEEKEND_ELEC_USD_PER_J,
    ActionRange,
    DecodedObs,
    IndexMaps,
)

_NUM_RE = re.compile(r"(\d+)")


def _numeric_sort_key(label: str) -> tuple[int, str]:
    match = _NUM_RE.search(label)
    return (int(match.group(1)) if match else 10**9, label)


def _get_obs_norm(
    obs_norm_meta: Mapping[str, Any], measurement_name: str
) -> tuple[float, float]:
    entry = obs_norm_meta.get(measurement_name)
    if not isinstance(entry, Mapping):
        return 0.0, 1.0
    mean = float(entry.get("sample_mean", 0.0))
    std_raw = entry.get("sample_std")
    std = float(std_raw) if std_raw is not None else math.sqrt(
        max(float(entry.get("sample_variance", 1.0)), 0.0)
    )
    if not math.isfinite(mean):
        mean = 0.0
    if not math.isfinite(std) or std <= 0.0:
        std = 1.0
    return mean, std


def _get_act_range(
    act_norm_meta: Mapping[str, Any],
    key: str,
    default_min: float,
    default_max: float,
) -> ActionRange:
    entry = act_norm_meta.get(key)
    if not isinstance(entry, Mapping):
        return ActionRange(default_min, default_max)
    min_native = float(entry.get("min_native_value", default_min))
    max_native = float(entry.get("max_native_value", default_max))
    min_norm = float(entry.get("min_normalized_value", -1.0))
    max_norm = float(entry.get("max_normalized_value", 1.0))
    if not (math.isfinite(min_native) and math.isfinite(max_native)) or max_native <= min_native:
        min_native, max_native = default_min, default_max
    if not (math.isfinite(min_norm) and math.isfinite(max_norm)) or max_norm <= min_norm:
        min_norm, max_norm = -1.0, 1.0
    return ActionRange(min_native, max_native, min_norm, max_norm)


def native_to_norm(native_val: float, rng: ActionRange) -> float:
    ratio = (native_val - rng.min_native) / max(rng.max_native - rng.min_native, 1e-12)
    result = rng.min_norm + ratio * (rng.max_norm - rng.min_norm)
    return float(np.clip(result, rng.min_norm, rng.max_norm))


def norm_to_native(norm_val: float, rng: ActionRange) -> float:
    ratio = (norm_val - rng.min_norm) / max(rng.max_norm - rng.min_norm, 1e-12)
    return float(rng.min_native + ratio * (rng.max_native - rng.min_native))


def _action_shape(action_spec: Any, key: str, fallback: int) -> int:
    try:
        return int(action_spec[key].shape[0])
    except (KeyError, TypeError, AttributeError, IndexError):
        return fallback


def build_index_maps(
    building_meta_data: Mapping[str, Any], action_spec: Any
) -> IndexMaps:
    field_names = [str(value) for value in building_meta_data.get("observation_field_names", ())]
    field_idx = {name: index for index, name in enumerate(field_names)}
    spec_disc = _action_shape(
        action_spec, "discrete_action", int(building_meta_data.get("n_discrete_action", 2))
    )
    spec_cont = _action_shape(
        action_spec, "continuous_action", int(building_meta_data.get("n_continuous_action", 5))
    )
    n_discrete = int(building_meta_data.get("n_discrete_action", spec_disc))
    n_continuous = int(building_meta_data.get("n_continuous_action", spec_cont))

    raw_ahu_map = building_meta_data.get("ahu_zone_assignments", {}) or {}
    ahu_ids = tuple(sorted((str(key) for key in raw_ahu_map), key=_numeric_sort_key))
    temp_indices = [int(value) for value in building_meta_data.get("temp_indices", ())]
    pressure_indices = [int(value) for value in building_meta_data.get("pressure_indices", ())]
    recirc_indices = [int(value) for value in building_meta_data.get("recirculation_indices", ())]
    water_indices = [int(value) for value in building_meta_data.get("water_indices", ())]
    zone_action_indices = building_meta_data.get("zone_action_indices", {}) or {}
    if temp_indices:
        ahu_ids = ahu_ids[: min(len(ahu_ids), len(temp_indices))]
    k_ahus = len(ahu_ids) if ahu_ids else max(1, n_discrete - 1)
    if not ahu_ids:
        ahu_ids = tuple(f"ahu_{index + 1}" for index in range(k_ahus))

    zone_records: list[tuple[int, str, str, int]] = []
    next_room_number = 1
    for ahu_index, ahu_id in enumerate(ahu_ids):
        for room_raw in raw_ahu_map.get(ahu_id, ()):
            room_id = str(room_raw)
            match = _NUM_RE.search(room_id)
            room_number = int(match.group(1)) if match else next_room_number
            next_room_number = max(next_room_number + 1, room_number + 1)
            vav_id = room_id.replace("room_", "VAV_")
            zone_records.append((room_number, room_id, vav_id, ahu_index))
    zone_records.sort(key=lambda record: (record[0], record[1]))
    room_nums = np.asarray([record[0] for record in zone_records], dtype=np.int32)
    room_ids = tuple(record[1] for record in zone_records)
    vav_ids = tuple(record[2] for record in zone_records)
    zone_to_ahu = np.asarray([record[3] for record in zone_records], dtype=np.int32)
    v_zones = len(zone_records)
    ahu_zone_slices = tuple(
        np.flatnonzero(zone_to_ahu == ahu_index).astype(np.int32)
        for ahu_index in range(k_ahus)
    )

    obs_norm = building_meta_data.get("observation_normalization_metadata", {}) or {}
    act_norm = building_meta_data.get("action_normalization_metadata", {}) or {}
    zone_temp_mean, zone_temp_std = _get_obs_norm(obs_norm, "zone_air_temperature_sensor")
    damper_mean, damper_std = _get_obs_norm(obs_norm, "supply_air_damper_percentage_command")
    reheat_mean, reheat_std = _get_obs_norm(obs_norm, "reheat_valve_percentage_command")
    sw_mean, sw_std = _get_obs_norm(obs_norm, "supply_water_temperature_sensor")
    dp_mean, dp_std = _get_obs_norm(obs_norm, "differential_pressure_sensor")
    run_mean, run_std = _get_obs_norm(obs_norm, "run_status")
    if "hws_run_status" not in field_idx and "hws_supervisor_run_command" in field_idx:
        run_mean, run_std = _get_obs_norm(obs_norm, "supervisor_run_command")
    occ_mean, occ_std = _get_obs_norm(obs_norm, "num_occupants")

    obs_zone_temp_idx = np.full(v_zones, -1, dtype=np.int32)
    obs_zone_damper_idx = np.full(v_zones, -1, dtype=np.int32)
    obs_zone_reheat_idx = np.full(v_zones, -1, dtype=np.int32)
    obs_zone_flow_idx = np.full(v_zones, -1, dtype=np.int32)
    act_zone_damper_idx = np.full(v_zones, -1, dtype=np.int32)
    act_zone_reheat_idx = np.full(v_zones, -1, dtype=np.int32)
    for zone_index, vav_id in enumerate(vav_ids):
        obs_zone_temp_idx[zone_index] = field_idx.get(f"{vav_id}_zone_air_temperature_sensor", -1)
        obs_zone_damper_idx[zone_index] = field_idx.get(
            f"{vav_id}_supply_air_damper_percentage_command", -1
        )
        obs_zone_reheat_idx[zone_index] = field_idx.get(
            f"{vav_id}_reheat_valve_percentage_command", -1
        )
        obs_zone_flow_idx[zone_index] = field_idx.get(
            f"{vav_id}_supply_air_flowrate_setpoint", -1
        )
        zone_actions = zone_action_indices.get(vav_id, {}) or {}
        act_zone_damper_idx[zone_index] = int(
            zone_actions.get("supply_air_damper_percentage_command", -1)
        )
        act_zone_reheat_idx[zone_index] = int(
            zone_actions.get("reheat_valve_percentage_command", -1)
        )

    fallback_oat_name = next(
        (name for name in field_names if name.endswith("_outside_air_temperature_sensor")), None
    )
    obs_ahu_oat_idx = np.full(k_ahus, -1, dtype=np.int32)
    obs_ahu_oat_mean = np.zeros(k_ahus, dtype=np.float64)
    obs_ahu_oat_std = np.ones(k_ahus, dtype=np.float64)
    obs_ahu_flow_idx = np.full(k_ahus, -1, dtype=np.int32)
    obs_ahu_pressure_idx = np.full(k_ahus, -1, dtype=np.int32)
    obs_ahu_recirc_idx = np.full(k_ahus, -1, dtype=np.int32)
    obs_ahu_run_idx = np.full(k_ahus, -1, dtype=np.int32)
    for ahu_index, ahu_id in enumerate(ahu_ids):
        oat_name = f"ahs_{ahu_id}_outside_air_temperature_sensor"
        if oat_name in field_idx:
            obs_ahu_oat_idx[ahu_index] = field_idx[oat_name]
            oat_norm_key = f"{ahu_id}_outside_air_temperature_sensor"
        elif fallback_oat_name is not None and fallback_oat_name in field_idx:
            obs_ahu_oat_idx[ahu_index] = field_idx[fallback_oat_name]
            oat_norm_key = fallback_oat_name.removeprefix("ahs_")
        else:
            oat_norm_key = ""
        if oat_norm_key and oat_norm_key in obs_norm:
            oat_m, oat_s = _get_obs_norm(obs_norm, oat_norm_key)
        else:
            oat_m, oat_s = _get_obs_norm(obs_norm, "outside_air_temperature_sensor")
        obs_ahu_oat_mean[ahu_index] = oat_m
        obs_ahu_oat_std[ahu_index] = oat_s
        obs_ahu_flow_idx[ahu_index] = field_idx.get(
            f"ahs_{ahu_id}_supply_air_flowrate_sensor", -1
        )
        obs_ahu_pressure_idx[ahu_index] = field_idx.get(
            f"ahs_{ahu_id}_supply_air_static_pressure_sensor", -1
        )
        obs_ahu_recirc_idx[ahu_index] = field_idx.get(
            f"ahs_{ahu_id}_recirculation_percentage_command", -1
        )
        obs_ahu_run_idx[ahu_index] = field_idx.get(f"ahs_{ahu_id}_supervisor_run_command", -1)

    hws_run_idx = field_idx.get("hws_run_status")
    if hws_run_idx is None:
        hws_run_idx = field_idx.get("hws_supervisor_run_command")
    metadata_holidays = frozenset(int(day) for day in (building_meta_data.get("holidays") or ()))
    comfort_window = building_meta_data.get("comfort_temp_window", (294.0, 297.0))
    eco_window = building_meta_data.get("eco_temp_window", (289.0, 298.0))
    energy_lambda_elec_table = np.empty((2, 24), dtype=np.float64)
    energy_lambda_gas_table = np.empty((2, 24), dtype=np.float64)
    energy_p_elec_table = np.empty((2, 24), dtype=np.float64)
    energy_ef_elec_table = np.empty((2, 24), dtype=np.float64)
    for workday_idx, is_workday in enumerate((False, True)):
        for hour_idx in range(24):
            lam_e, lam_g, p_e, ef_e = compute_marginal_energy_weights(
                k_ahus, hour_idx, is_workday
            )
            energy_lambda_elec_table[workday_idx, hour_idx] = lam_e
            energy_lambda_gas_table[workday_idx, hour_idx] = lam_g
            energy_p_elec_table[workday_idx, hour_idx] = p_e
            energy_ef_elec_table[workday_idx, hour_idx] = ef_e

    return IndexMaps(
        K=k_ahus,
        V=v_zones,
        n_discrete=n_discrete,
        n_continuous=n_continuous,
        ahu_ids=ahu_ids,
        room_ids=room_ids,
        vav_ids=vav_ids,
        room_nums=room_nums,
        zone_to_ahu=zone_to_ahu,
        ahu_zone_slices=ahu_zone_slices,
        obs_zone_temp_idx=obs_zone_temp_idx,
        obs_zone_temp_mean=zone_temp_mean,
        obs_zone_temp_std=zone_temp_std,
        obs_zone_damper_idx=obs_zone_damper_idx,
        obs_zone_damper_mean=damper_mean,
        obs_zone_damper_std=damper_std,
        obs_zone_reheat_idx=obs_zone_reheat_idx,
        obs_zone_reheat_mean=reheat_mean,
        obs_zone_reheat_std=reheat_std,
        obs_zone_flow_sp_idx=obs_zone_flow_idx,
        obs_ahu_oat_idx=obs_ahu_oat_idx,
        obs_ahu_oat_mean=obs_ahu_oat_mean,
        obs_ahu_oat_std=obs_ahu_oat_std,
        obs_ahu_flow_idx=obs_ahu_flow_idx,
        obs_ahu_static_press_idx=obs_ahu_pressure_idx,
        obs_ahu_recirc_idx=obs_ahu_recirc_idx,
        obs_ahu_run_idx=obs_ahu_run_idx,
        obs_hws_supply_water_temp_idx=field_idx.get("hws_supply_water_temperature_sensor"),
        obs_hws_supply_water_mean=sw_mean,
        obs_hws_supply_water_std=sw_std,
        obs_hws_dp_idx=field_idx.get("hws_differential_pressure_sensor"),
        obs_hws_dp_mean=dp_mean,
        obs_hws_dp_std=dp_std,
        obs_hws_run_idx=hws_run_idx,
        obs_hws_run_mean=run_mean,
        obs_hws_run_std=run_std,
        obs_hod_sin_idx=field_idx.get("hod_sin_000"),
        obs_hod_cos_idx=field_idx.get("hod_cos_000"),
        obs_dow_sin_idx=field_idx.get("dow_sin_000"),
        obs_dow_cos_idx=field_idx.get("dow_cos_000"),
        obs_comfort_now_idx=field_idx.get("comfort_mode_now"),
        obs_comfort_soon_idx=field_idx.get("comfort_mode_soon"),
        obs_num_occupants_idx=field_idx.get("num_occupants"),
        obs_num_occupants_mean=occ_mean,
        obs_num_occupants_std=occ_std,
        act_ahu_temp_idx=np.asarray(
            [temp_indices[index] if index < len(temp_indices) else 3 * index for index in range(k_ahus)],
            dtype=np.int32,
        ),
        act_ahu_press_idx=np.asarray(
            [pressure_indices[index] if index < len(pressure_indices) else -1 for index in range(k_ahus)],
            dtype=np.int32,
        ),
        act_ahu_recirc_idx=np.asarray(
            [recirc_indices[index] if index < len(recirc_indices) else -1 for index in range(k_ahus)],
            dtype=np.int32,
        ),
        act_ahu_disc_idx=np.arange(k_ahus, dtype=np.int32),
        act_hws_temp_idx=water_indices[0] if water_indices else None,
        act_hws_press_idx=pressure_indices[-1] if len(pressure_indices) > k_ahus else None,
        act_hws_disc_idx=max(0, n_discrete - 1),
        act_zone_damper_idx=act_zone_damper_idx,
        act_zone_reheat_idx=act_zone_reheat_idx,
        ahu_temp_ranges=tuple(
            _get_act_range(
                act_norm,
                f"{ahu_id}_supply_air_temperature_setpoint",
                SUPPLY_AIR_MIN_K,
                SUPPLY_AIR_MAX_K,
            )
            for ahu_id in ahu_ids
        ),
        ahu_press_ranges=tuple(
            _get_act_range(
                act_norm, f"{ahu_id}_supply_air_static_pressure_setpoint", 0.0, AHU_MAX_SP_PA
            )
            for ahu_id in ahu_ids
        ),
        ahu_recirc_ranges=tuple(
            _get_act_range(act_norm, f"{ahu_id}_recirculation_percentage_command", 0.0, 1.0)
            for ahu_id in ahu_ids
        ),
        hws_temp_range=_get_act_range(
            act_norm, "supply_water_temperature_setpoint", WATER_TEMP_MIN_K, WATER_TEMP_MAX_K
        ),
        hws_press_range=_get_act_range(
            act_norm, "differential_pressure_setpoint", 0.0, HWS_MAX_DP_BAR
        ),
        zone_damper_range=_get_act_range(
            act_norm, "supply_air_damper_percentage_command", 0.0, 1.0
        ),
        zone_reheat_range=_get_act_range(
            act_norm, "reheat_valve_percentage_command", 0.0, 1.0
        ),
        morning_start_hour=int(building_meta_data.get("morning_start_hour", 6)),
        evening_start_hour=int(building_meta_data.get("evening_start_hour", 19)),
        comfort_temp_window=(float(comfort_window[0]), float(comfort_window[1])),
        eco_temp_window=(float(eco_window[0]), float(eco_window[1])),
        metadata_holidays=metadata_holidays,
        energy_lambda_elec_table=energy_lambda_elec_table,
        energy_lambda_gas_table=energy_lambda_gas_table,
        energy_p_elec_table=energy_p_elec_table,
        energy_ef_elec_table=energy_ef_elec_table,
    )


def decode_observation(
    obs: np.ndarray,
    idx: IndexMaps,
    step_count: int = 0,
    prev_obs_clean: np.ndarray | None = None,
) -> tuple[DecodedObs, np.ndarray]:
    raw = np.asarray(obs, dtype=np.float64).ravel()
    finite = np.isfinite(raw)
    if prev_obs_clean is not None and prev_obs_clean.shape == raw.shape:
        clean = np.where(finite, raw, prev_obs_clean)
    else:
        clean = np.where(finite, raw, 0.0)
    n_obs = clean.size

    def gather(indices: np.ndarray, default: float) -> np.ndarray:
        valid = (indices >= 0) & (indices < n_obs)
        result = np.full(indices.shape, default, dtype=np.float64)
        if np.any(valid):
            result[valid] = clean[indices[valid]]
        return result

    zone_temps = np.clip(
        gather(idx.obs_zone_temp_idx, 0.0) * idx.obs_zone_temp_std + idx.obs_zone_temp_mean,
        180.0,
        360.0,
    )
    zone_dampers = np.clip(
        gather(idx.obs_zone_damper_idx, -0.8) * idx.obs_zone_damper_std
        + idx.obs_zone_damper_mean,
        0.1,
        1.0,
    )
    zone_reheats = np.clip(
        gather(idx.obs_zone_reheat_idx, -1.0) * idx.obs_zone_reheat_std
        + idx.obs_zone_reheat_mean,
        0.0,
        1.0,
    )
    zone_flows = np.clip(gather(idx.obs_zone_flow_sp_idx, VAV_MAX_FLOW_M3S), 0.05, 20.0)
    ahu_oats_raw = gather(idx.obs_ahu_oat_idx, 293.15)
    valid_oat = (idx.obs_ahu_oat_idx >= 0) & (idx.obs_ahu_oat_idx < n_obs)
    ahu_oats = np.clip(
        np.where(
            valid_oat,
            ahu_oats_raw * idx.obs_ahu_oat_std + idx.obs_ahu_oat_mean,
            293.15,
        ),
        200.0,
        340.0,
    )
    ahu_flows = np.clip(gather(idx.obs_ahu_flow_idx, -1.0), -1.0, 200.0)
    ahu_pressures = np.clip(gather(idx.obs_ahu_static_press_idx, 0.0), 0.0, 5000.0)
    ahu_recirc = np.clip(gather(idx.obs_ahu_recirc_idx, 0.7), 0.0, 1.0)
    ahu_run = (gather(idx.obs_ahu_run_idx, 0.0) >= 0.5).astype(np.float64)

    if idx.obs_hws_supply_water_temp_idx is not None and idx.obs_hws_supply_water_temp_idx < n_obs:
        t_water = float(
            np.clip(
                clean[idx.obs_hws_supply_water_temp_idx] * idx.obs_hws_supply_water_std
                + idx.obs_hws_supply_water_mean,
                260.0,
                380.0,
            )
        )
    else:
        t_water = 320.0
    if idx.obs_hws_dp_idx is not None and idx.obs_hws_dp_idx < n_obs:
        hws_dp = float(np.clip(
            clean[idx.obs_hws_dp_idx] * idx.obs_hws_dp_std + idx.obs_hws_dp_mean, 0.0, 30.0
        ))
    else:
        hws_dp = 0.0
    if idx.obs_hws_run_idx is not None and idx.obs_hws_run_idx < n_obs:
        hws_run_value = clean[idx.obs_hws_run_idx] * idx.obs_hws_run_std + idx.obs_hws_run_mean
        hws_run = bool(hws_run_value >= 0.5)
    else:
        hws_run = False

    valid_time = all(
        index is not None and index < n_obs
        for index in (idx.obs_hod_sin_idx, idx.obs_hod_cos_idx)
    )
    if valid_time:
        angle = math.atan2(
            float(clean[idx.obs_hod_sin_idx]), float(clean[idx.obs_hod_cos_idx])
        ) % (2.0 * math.pi)
        sec_of_day = angle * (86400.0 / (2.0 * math.pi))
        minute_of_day = int(math.floor(sec_of_day / 60.0 + 1e-4)) % 1440
    else:
        minute_of_day = (6 * 60 + 5 * step_count) % 1440
        sec_of_day = float(minute_of_day * 60)
    hour, minute = divmod(minute_of_day, 60)

    valid_weekday = all(
        index is not None and index < n_obs
        for index in (idx.obs_dow_sin_idx, idx.obs_dow_cos_idx)
    )
    if valid_weekday:
        dow_angle = math.atan2(
            float(clean[idx.obs_dow_sin_idx]), float(clean[idx.obs_dow_cos_idx])
        ) % (2.0 * math.pi)
        weekday = int(round(7.0 * dow_angle / (2.0 * math.pi))) % 7
    else:
        weekday = ((6 * 60 + 5 * step_count) // 1440) % 7

    comfort_now = (
        bool(clean[idx.obs_comfort_now_idx] >= 0.5)
        if idx.obs_comfort_now_idx is not None and idx.obs_comfort_now_idx < n_obs
        else weekday < 5 and idx.morning_start_hour <= hour < idx.evening_start_hour
    )
    if idx.obs_comfort_soon_idx is not None and idx.obs_comfort_soon_idx < n_obs:
        comfort_soon = bool(clean[idx.obs_comfort_soon_idx] >= 0.5)
    else:
        soon_minute = minute_of_day + 60
        soon_hour = (soon_minute // 60) % 24
        soon_weekday = (weekday + soon_minute // 1440) % 7
        comfort_soon = (
            soon_weekday < 5
            and idx.morning_start_hour <= soon_hour < idx.evening_start_hour
        )
    if idx.obs_num_occupants_idx is not None and idx.obs_num_occupants_idx < n_obs:
        n_occ_raw = (
            clean[idx.obs_num_occupants_idx] * idx.obs_num_occupants_std
            + idx.obs_num_occupants_mean
        )
        num_occupants = float(np.clip(n_occ_raw, 0.0, 4.0 * max(1, idx.V)))
    else:
        num_occupants = 0.0

    decoded = DecodedObs(
        zone_temps_k=zone_temps,
        zone_dampers=zone_dampers,
        zone_reheats=zone_reheats,
        zone_max_flows=zone_flows,
        ahu_oats_k=ahu_oats,
        t_out_mean_k=float(np.mean(ahu_oats)) if ahu_oats.size else 293.15,
        ahu_flows_m3s=ahu_flows,
        ahu_static_press_pa=ahu_pressures,
        ahu_recirc=ahu_recirc,
        ahu_run_obs=ahu_run,
        t_water_k=t_water,
        hws_dp_bar_obs=hws_dp,
        hws_run_obs=hws_run,
        hour=hour,
        minute=minute,
        sec_of_day=sec_of_day,
        weekday=weekday,
        comfort_now=comfort_now,
        comfort_soon=comfort_soon,
        num_occupants=num_occupants,
    )
    return decoded, clean


def compute_marginal_energy_weights(
    num_ahus: int, hour: int, is_tariff_workday: bool
) -> tuple[float, float, float, float]:
    hour_of_day = int(hour) % 24
    ahu_count = max(1, int(num_ahus))
    p_elec = (
        float(WEEKDAY_ELEC_USD_PER_J[hour_of_day])
        if is_tariff_workday
        else WEEKEND_ELEC_USD_PER_J
    )
    ef_elec = float(CARBON_ELEC_KG_PER_J[hour_of_day])
    cost_denom = max(
        p_elec * P_ELEC_REF_PER_AHU * ahu_count
        + GAS_PRICE_USD_PER_J * P_GAS_REF_PER_AHU * ahu_count,
        1e-18,
    )
    carbon_denom = max(
        ef_elec * P_ELEC_REF_PER_AHU * ahu_count
        + EF_GAS_KG_PER_J * P_GAS_REF_PER_AHU * ahu_count,
        1e-18,
    )
    lambda_elec = W_COST * p_elec / cost_denom + W_CARB * ef_elec / carbon_denom
    lambda_gas = (
        W_COST * GAS_PRICE_USD_PER_J / cost_denom
        + W_CARB * EF_GAS_KG_PER_J / carbon_denom
    )
    return float(lambda_elec), float(lambda_gas), p_elec, ef_elec