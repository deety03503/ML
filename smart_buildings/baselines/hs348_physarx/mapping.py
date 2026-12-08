"""Layer 0: Metadata index mapping, safe physical-range decoding, and exact reward weights."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from .types import (
    CARBON_ELEC_KG_PER_J,
    DESIGN_PRESSURE,
    EF_GAS_KG_PER_J,
    GAS_PRICE_USD_PER_J,
    HWS_MAX_DP_BAR,
    MIN_DAMPER,
    P_ELEC_REF_PER_AHU,
    P_GAS_REF_PER_AHU,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
    W_CARB,
    W_COST,
    W_PROD,
    WATER_TEMP_MAX_K,
    WATER_TEMP_MIN_K,
    WEEKDAY_ELEC_USD_PER_J,
    WEEKEND_ELEC_USD_PER_J,
    ActionRange,
    DecodedObs,
    HS348PhysARXConfig,
    IndexMaps,
)

_SPLIT_NUM_RE = re.compile(r"(\d+)")


def natural_key(value: str) -> tuple[Any, ...]:
    """Natural alphanumeric sort key matching VAV_1, VAV_2, ..., VAV_10 order."""
    return tuple(int(part) if part.isdigit() else part for part in _SPLIT_NUM_RE.split(str(value)))


def _find_field(field_index: Mapping[str, int], *exact: str, suffix: str = "") -> int | None:
    for name in exact:
        idx = field_index.get(name)
        if idx is not None:
            return idx
    if suffix:
        for name, idx in field_index.items():
            if name.endswith(suffix):
                return idx
    return None


def _extract_obs_norm(
    obs_norm: Mapping[str, Any], key: str, default_mean: float, default_std: float
) -> tuple[float, float]:
    entry = obs_norm.get(key)
    if not isinstance(entry, Mapping):
        return default_mean, default_std
    mean = float(entry.get("sample_mean", default_mean))
    if "sample_std" in entry and entry["sample_std"] is not None:
        std = float(entry["sample_std"])
    else:
        std = math.sqrt(max(float(entry.get("sample_variance", default_std * default_std)), 0.0))
    if not math.isfinite(mean):
        mean = default_mean
    if not math.isfinite(std) or std <= 0.0:
        std = default_std
    return mean, std


def _extract_action_range(
    act_norm: Mapping[str, Any], key: str, default_low: float, default_high: float
) -> ActionRange:
    spec = act_norm.get(key)
    if spec is None:
        for k, v in act_norm.items():
            if str(k).endswith(key):
                spec = v
                break
    if isinstance(spec, Mapping):
        low = float(spec.get("min_native_value", default_low))
        high = float(spec.get("max_native_value", default_high))
        out_low = float(spec.get("min_normalized_value", -1.0))
        out_high = float(spec.get("max_normalized_value", 1.0))
        if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
            low, high = default_low, default_high
        if not (math.isfinite(out_low) and math.isfinite(out_high)) or out_high <= out_low:
            out_low, out_high = -1.0, 1.0
        return ActionRange(low, high, out_low, out_high)
    return ActionRange(default_low, default_high, -1.0, 1.0)


def compute_marginal_energy_weights(
    num_ahus: int, hour: int, is_workday: bool
) -> tuple[float, float]:
    """Return exact (lambda_elec, lambda_gas) in reward-regret per Watt."""
    h = int(hour) % 24
    k = max(1, int(num_ahus))
    p_elec = float(WEEKDAY_ELEC_USD_PER_J[h]) if is_workday else WEEKEND_ELEC_USD_PER_J
    ef_elec = float(CARBON_ELEC_KG_PER_J[h])
    cost_denom = max(
        p_elec * P_ELEC_REF_PER_AHU * k + GAS_PRICE_USD_PER_J * P_GAS_REF_PER_AHU * k,
        1.0e-18,
    )
    carb_denom = max(
        ef_elec * P_ELEC_REF_PER_AHU * k + EF_GAS_KG_PER_J * P_GAS_REF_PER_AHU * k,
        1.0e-18,
    )
    lam_elec = W_COST * p_elec / cost_denom + W_CARB * ef_elec / carb_denom
    lam_gas = W_COST * GAS_PRICE_USD_PER_J / cost_denom + W_CARB * EF_GAS_KG_PER_J / carb_denom
    return float(lam_elec), float(lam_gas)


def encode_native_scalar(value: float, rng: ActionRange) -> float:
    """Encode a scalar native physical setpoint into normalized [min_norm, max_norm]."""
    norm = rng.min_norm + (value - rng.min_native) * rng.native_to_norm_scale
    if norm < rng.min_norm:
        return rng.min_norm
    if norm > rng.max_norm:
        return rng.max_norm
    return float(norm)


def encode_native_array(values: np.ndarray, rng: ActionRange) -> np.ndarray:
    """Encode a NumPy array of native values into normalized [min_norm, max_norm]."""
    return np.clip(
        rng.min_norm + (values - rng.min_native) * rng.native_to_norm_scale,
        rng.min_norm,
        rng.max_norm,
    )


def decode_action_value(encoded: np.ndarray | float, rng: ActionRange) -> np.ndarray | float:
    """Decode normalized action value(s) back into native physical units."""
    return rng.min_native + (
        np.asarray(encoded, dtype=np.float64) - rng.min_norm
    ) * rng.norm_to_native_scale


def encode_action_upward_scalar(desired: float, rng: ActionRange) -> np.float32:
    """Encode scalar upward to float32 so quantization never under-delivers flow."""
    raw = encode_native_scalar(desired, rng)
    enc = np.float32(raw)
    dec = rng.min_native + (float(enc) - rng.min_norm) * rng.norm_to_native_scale
    if dec < desired:
        enc = np.nextafter(enc, np.float32(np.inf))
    lo_b = np.float32(max(-1.0, rng.min_norm))
    hi_b = np.float32(min(1.0, rng.max_norm))
    if enc < lo_b:
        return lo_b
    if enc > hi_b:
        return hi_b
    return enc


def encode_action_upward_array(desired: np.ndarray, rng: ActionRange) -> np.ndarray:
    """Encode vector upward to float32 so quantization never under-delivers flow."""
    enc = encode_native_array(desired, rng).astype(np.float32)
    dec = rng.min_native + (enc.astype(np.float64) - rng.min_norm) * rng.norm_to_native_scale
    enc = np.where(dec < desired, np.nextafter(enc, np.float32(np.inf)), enc).astype(np.float32)
    lo_b = np.float32(max(-1.0, rng.min_norm))
    hi_b = np.float32(min(1.0, rng.max_norm))
    return np.clip(enc, lo_b, hi_b)


def build_index_maps(
    building_meta_data: Mapping[str, Any],
    action_spec: Any,
    cfg: HS348PhysARXConfig,
) -> IndexMaps:
    """Parse building metadata once into flat indices, ranges, and reward tables."""
    del action_spec
    n_continuous = int(building_meta_data["n_continuous_action"])
    n_discrete = int(building_meta_data["n_discrete_action"])
    field_names = [str(x) for x in building_meta_data["observation_field_names"]]
    field_index = {name: i for i, name in enumerate(field_names)}

    obs_norm = building_meta_data.get("observation_normalization_metadata") or {}
    act_norm = building_meta_data.get("action_normalization_metadata") or {}

    temp_indices = [int(i) for i in building_meta_data["temp_indices"]]
    pressure_indices = [int(i) for i in building_meta_data["pressure_indices"]]
    recirc_indices = [int(i) for i in building_meta_data["recirculation_indices"]]
    water_indices = [int(i) for i in building_meta_data["water_indices"]]
    num_ahus = len(temp_indices)

    raw_max_flow = building_meta_data.get("ahu_max_air_flow_rate", cfg.ahu_max_flow_m3s)
    try:
        ahu_max_flow = float(raw_max_flow)
    except (TypeError, ValueError):
        ahu_max_flow = float(cfg.ahu_max_flow_m3s)
    if not math.isfinite(ahu_max_flow) or ahu_max_flow <= 0.0:
        ahu_max_flow = float(cfg.ahu_max_flow_m3s)

    zone_actions = building_meta_data["zone_action_indices"]
    zone_ids = tuple(sorted((str(z) for z in zone_actions), key=natural_key))
    n_zones = len(zone_ids)
    if n_zones == 0:
        raise ValueError("Building metadata contains no zone actuators")
    zone_number = {z: i for i, z in enumerate(zone_ids)}

    zone_temp_obs = np.array(
        [field_index.get(f"{z}_zone_air_temperature_sensor", -1) for z in zone_ids],
        dtype=np.int32,
    )
    if np.any(zone_temp_obs < 0):
        raise ValueError("A zone actuator has no matching temperature observation")
    zone_low_obs = np.array(
        [field_index.get(f"{z}_zone_air_heating_temperature_setpoint_sensor", -1) for z in zone_ids],
        dtype=np.int32,
    )
    zone_high_obs = np.array(
        [field_index.get(f"{z}_zone_air_cooling_temperature_setpoint_sensor", -1) for z in zone_ids],
        dtype=np.int32,
    )
    zone_flow_obs = np.array(
        [field_index.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in zone_ids],
        dtype=np.int32,
    )
    damper_indices = np.array(
        [int(zone_actions[z]["supply_air_damper_percentage_command"]) for z in zone_ids],
        dtype=np.int32,
    )
    valve_indices = np.array(
        [int(zone_actions[z]["reheat_valve_percentage_command"]) for z in zone_ids],
        dtype=np.int32,
    )

    assignments = building_meta_data.get(
        "ahu_zone_assignments", building_meta_data.get("aha_zone_assignments", {})
    )
    ahu_ids = tuple(sorted((str(a) for a in assignments), key=natural_key))
    if len(ahu_ids) != num_ahus:
        raise ValueError("AHU action indices and zone assignments disagree")

    groups_list: list[np.ndarray] = []
    zone_ahu = np.zeros(n_zones, dtype=np.int32)
    outside_obs_list: list[int | None] = []
    for a_idx, ahu in enumerate(ahu_ids):
        members: list[int] = []
        for room in assignments[ahu]:
            r_str = str(room)
            vav_key = r_str.replace("room_", "VAV_")
            if vav_key in zone_number:
                members.append(zone_number[vav_key])
            elif r_str in zone_number:
                members.append(zone_number[r_str])
        grp = np.array(members, dtype=np.int32)
        groups_list.append(grp)
        if grp.size:
            zone_ahu[grp] = a_idx
        outside_obs_list.append(
            _find_field(
                field_index,
                f"ahs_{ahu}_outside_air_temperature_sensor",
                f"{ahu}_outside_air_temperature_sensor",
                suffix="outside_air_temperature_sensor",
            )
        )

    comfort_raw = building_meta_data["comfort_temp_window"]
    eco_raw = building_meta_data["eco_temp_window"]
    comfort_band = (float(comfort_raw[0]), float(comfort_raw[1]))
    eco_band = (float(eco_raw[0]), float(eco_raw[1]))
    start_hour = float(building_meta_data.get("morning_start_hour", 6))
    end_hour = float(building_meta_data.get("evening_start_hour", 19))

    water_sensor = _find_field(field_index, suffix="supply_water_temperature_sensor")
    zone_temp_mean, zone_temp_std = _extract_obs_norm(
        obs_norm, "zone_air_temperature_sensor", 295.0, 5.0
    )
    zone_low_sp_has_norm = isinstance(
        obs_norm.get("zone_air_heating_temperature_setpoint_sensor"), Mapping
    )
    zone_high_sp_has_norm = isinstance(
        obs_norm.get("zone_air_cooling_temperature_setpoint_sensor"), Mapping
    )
    zone_low_sp_mean, zone_low_sp_std = _extract_obs_norm(
        obs_norm, "zone_air_heating_temperature_setpoint_sensor", comfort_band[0], 1.0
    )
    zone_high_sp_mean, zone_high_sp_std = _extract_obs_norm(
        obs_norm, "zone_air_cooling_temperature_setpoint_sensor", comfort_band[1], 1.0
    )
    outside_mean, outside_std = _extract_obs_norm(
        obs_norm, "outside_air_temperature_sensor", 290.0, 10.0
    )
    water_mean, water_std = _extract_obs_norm(
        obs_norm, "supply_water_temperature_sensor", 340.0, 1.0
    )

    ahu_temp_ranges = tuple(
        _extract_action_range(
            act_norm, f"{ahu}_supply_air_temperature_setpoint", SUPPLY_AIR_MIN_K, SUPPLY_AIR_MAX_K
        )
        for ahu in ahu_ids
    )
    ahu_press_ranges = tuple(
        _extract_action_range(
            act_norm, f"{ahu}_supply_air_static_pressure_setpoint", 0.0, DESIGN_PRESSURE
        )
        for ahu in ahu_ids
    )
    ahu_recirc_ranges = tuple(
        _extract_action_range(act_norm, f"{ahu}_recirculation_percentage_command", 0.0, 1.0)
        for ahu in ahu_ids
    )
    hws_temp_range = _extract_action_range(
        act_norm, "supply_water_temperature_setpoint", WATER_TEMP_MIN_K, WATER_TEMP_MAX_K
    )
    hws_press_range = _extract_action_range(
        act_norm, "differential_pressure_setpoint", 0.0, HWS_MAX_DP_BAR
    )
    damper_range = _extract_action_range(
        act_norm, "supply_air_damper_percentage_command", 0.0, 1.0
    )
    valve_range = _extract_action_range(
        act_norm, "reheat_valve_percentage_command", 0.0, 1.0
    )

    lam_elec_table = np.empty((2, 24), dtype=np.float64)
    lam_gas_table = np.empty((2, 24), dtype=np.float64)
    for wd_i, is_wd in enumerate((False, True)):
        for h_i in range(24):
            le, lg = compute_marginal_energy_weights(num_ahus, h_i, is_wd)
            lam_elec_table[wd_i, h_i] = le
            lam_gas_table[wd_i, h_i] = lg

    zone_sp_valid_pos = np.flatnonzero((zone_low_obs >= 0) & (zone_high_obs >= 0)).astype(np.int32)
    zone_low_obs_valid = zone_low_obs[zone_sp_valid_pos]
    zone_high_obs_valid = zone_high_obs[zone_sp_valid_pos]
    zone_flow_valid_pos = np.flatnonzero(zone_flow_obs >= 0).astype(np.int32)
    zone_flow_obs_valid = zone_flow_obs[zone_flow_valid_pos]
    zero_valves_f32 = np.full(
        n_zones, np.float32(encode_native_scalar(0.0, valve_range)), dtype=np.float32
    )
    zero_dp_f32 = np.float32(encode_native_scalar(0.0, hws_press_range))
    min_damper_f32 = np.float32(encode_native_scalar(MIN_DAMPER, damper_range))

    has_hws_disc = n_discrete > num_ahus
    hws_disc_idx = n_discrete - 1 if has_hws_disc else max(0, n_discrete - 1)

    return IndexMaps(
        K=num_ahus,
        V=n_zones,
        n_discrete=n_discrete,
        n_continuous=n_continuous,
        n_obs=len(field_names),
        ahu_max_flow_m3s=ahu_max_flow,
        ahu_ids=ahu_ids,
        zone_ids=zone_ids,
        groups=tuple(groups_list),
        zone_ahu=zone_ahu,
        zone_temp_obs=zone_temp_obs,
        zone_low_obs=zone_low_obs,
        zone_high_obs=zone_high_obs,
        zone_flow_obs=zone_flow_obs,
        outside_obs=tuple(outside_obs_list),
        water_sensor=water_sensor,
        hod_sin_idx=field_index.get("hod_sin_000"),
        hod_cos_idx=field_index.get("hod_cos_000"),
        dow_sin_idx=field_index.get("dow_sin_000"),
        dow_cos_idx=field_index.get("dow_cos_000"),
        comfort_now_idx=field_index.get("comfort_mode_now"),
        comfort_soon_idx=field_index.get("comfort_mode_soon"),
        occupancy_idx=field_index.get("num_occupants"),
        zone_temp_mean=zone_temp_mean,
        zone_temp_std=zone_temp_std,
        zone_low_sp_has_norm=zone_low_sp_has_norm,
        zone_low_sp_mean=zone_low_sp_mean,
        zone_low_sp_std=zone_low_sp_std,
        zone_high_sp_has_norm=zone_high_sp_has_norm,
        zone_high_sp_mean=zone_high_sp_mean,
        zone_high_sp_std=zone_high_sp_std,
        outside_mean=outside_mean,
        outside_std=outside_std,
        water_mean=water_mean,
        water_std=water_std,
        ahu_temp_indices=tuple(temp_indices),
        ahu_press_indices=tuple(pressure_indices[:num_ahus]),
        ahu_recirc_indices=tuple(recirc_indices[:num_ahus]),
        ahu_disc_indices=tuple(range(num_ahus)),
        hws_temp_idx=water_indices[0] if water_indices else None,
        hws_press_idx=pressure_indices[-1] if len(pressure_indices) > num_ahus else None,
        hws_disc_idx=hws_disc_idx,
        has_hws_disc=has_hws_disc,
        damper_indices=damper_indices,
        valve_indices=valve_indices,
        ahu_temp_ranges=ahu_temp_ranges,
        ahu_press_ranges=ahu_press_ranges,
        ahu_recirc_ranges=ahu_recirc_ranges,
        hws_temp_range=hws_temp_range,
        hws_press_range=hws_press_range,
        damper_range=damper_range,
        valve_range=valve_range,
        comfort_band=comfort_band,
        eco_band=eco_band,
        start_hour=start_hour,
        end_hour=end_hour,
        energy_lambda_elec_table=lam_elec_table,
        energy_lambda_gas_table=lam_gas_table,
        w_comf_per_zone=float(cfg.gamma_persist * W_PROD / max(1, n_zones)),
        zone_sp_valid_pos=zone_sp_valid_pos,
        zone_low_obs_valid=zone_low_obs_valid,
        zone_high_obs_valid=zone_high_obs_valid,
        zone_flow_valid_pos=zone_flow_valid_pos,
        zone_flow_obs_valid=zone_flow_obs_valid,
        zero_valves_f32=zero_valves_f32,
        zero_dp_f32=zero_dp_f32,
        min_damper_f32=min_damper_f32,
    )


def _decode_scalar_temp(
    obs: np.ndarray,
    index: int | None,
    mean: float,
    std: float,
    fallback: float,
) -> tuple[float, bool]:
    if index is None or index >= obs.size:
        return fallback, False
    raw = float(obs[index])
    if math.isfinite(raw) and 150.0 < raw < 450.0:
        return raw, True
    val = raw * std + mean
    if math.isfinite(val) and 150.0 < val < 450.0:
        return val, True
    return fallback, False


def decode_observation(
    obs: np.ndarray,
    idx: IndexMaps,
    step_count: int,
    previous_zone_temps: np.ndarray | None,
    last_valid_water: float | None,
    held_water_target: float | None,
    last_valid_outside: np.ndarray | None,
) -> DecodedObs:
    """Decode raw observation vector into validated physical quantities."""
    flat = np.asarray(obs, dtype=np.float64).reshape(-1)
    if flat.size != idx.n_obs:
        raise ValueError(f"Observation has {flat.size} fields; expected {idx.n_obs}")

    # Zone air temperatures (native detection + denorm + hot-storage348 [150, 400] guard)
    raw_z = flat[idx.zone_temp_obs]
    val_z = np.where(
        (raw_z > 150.0) & (raw_z < 450.0),
        raw_z,
        raw_z * idx.zone_temp_std + idx.zone_temp_mean,
    )
    z_fallback = (
        previous_zone_temps
        if previous_zone_temps is not None
        else 0.5 * (idx.comfort_band[0] + idx.comfort_band[1])
    )
    zone_temps = np.where(
        np.isfinite(val_z) & (val_z >= 150.0) & (val_z <= 400.0), val_z, z_fallback
    )

    # Zone setpoint sensors (native Kelvin preferred, denormalize if outside physical range)
    zone_low_sp = np.full(idx.V, idx.comfort_band[0], dtype=np.float64)
    zone_high_sp = np.full(idx.V, idx.comfort_band[1], dtype=np.float64)
    zone_sp_valid = np.zeros(idx.V, dtype=bool)
    if idx.zone_sp_valid_pos.size:
        raw_lo = flat[idx.zone_low_obs_valid]
        raw_hi = flat[idx.zone_high_obs_valid]
        s_lo = (
            np.where(
                (raw_lo > 150.0) & (raw_lo < 450.0),
                raw_lo,
                raw_lo * idx.zone_low_sp_std + idx.zone_low_sp_mean,
            )
            if idx.zone_low_sp_has_norm
            else raw_lo
        )
        s_hi = (
            np.where(
                (raw_hi > 150.0) & (raw_hi < 450.0),
                raw_hi,
                raw_hi * idx.zone_high_sp_std + idx.zone_high_sp_mean,
            )
            if idx.zone_high_sp_has_norm
            else raw_hi
        )
        good = (
            np.isfinite(s_lo)
            & np.isfinite(s_hi)
            & (s_lo > 150.0)
            & (s_hi < 450.0)
            & (s_hi > s_lo)
        )
        if bool(np.all(good)):
            pos = idx.zone_sp_valid_pos
            zone_low_sp[pos] = s_lo
            zone_high_sp[pos] = s_hi
            zone_sp_valid[pos] = True
        elif bool(np.any(good)):
            pos = idx.zone_sp_valid_pos[good]
            zone_low_sp[pos] = s_lo[good]
            zone_high_sp[pos] = s_hi[good]
            zone_sp_valid[pos] = True

    # Zone max airflow rates
    zone_max_flows = np.full(idx.V, 2.0, dtype=np.float64)
    if idx.zone_flow_valid_pos.size:
        f_raw = flat[idx.zone_flow_obs_valid]
        zone_max_flows[idx.zone_flow_valid_pos] = np.where(
            np.isfinite(f_raw) & (f_raw > 0.0), f_raw, 2.0
        )
    np.clip(zone_max_flows, 0.01, 100.0, out=zone_max_flows)

    # Per-AHU outside air temperatures
    outside_ahu = np.empty(idx.K, dtype=np.float64)
    for a_i, o_idx in enumerate(idx.outside_obs):
        fb = float(last_valid_outside[a_i]) if last_valid_outside is not None else 290.0
        oat_val, _ = _decode_scalar_temp(flat, o_idx, idx.outside_mean, idx.outside_std, fb)
        outside_ahu[a_i] = oat_val
    outside_zone = outside_ahu[idx.zone_ahu] if idx.K > 0 else np.full(idx.V, 290.0, dtype=np.float64)

    # Hot water tank temperature (matches hot-storage348 fallback hierarchy: last -> held -> 340 K)
    if last_valid_water is not None:
        w_fb = float(last_valid_water)
    elif held_water_target is not None:
        w_fb = float(held_water_target)
    else:
        w_fb = 340.0
    water_temp_k, water_valid = _decode_scalar_temp(
        flat, idx.water_sensor, idx.water_mean, idx.water_std, w_fb
    )

    # Time of day & day of week (integer weekday 0=Mon..6=Sun matches conversion_utils)
    if idx.hod_sin_idx is not None and idx.hod_cos_idx is not None:
        s_val = float(flat[idx.hod_sin_idx])
        c_val = float(flat[idx.hod_cos_idx])
        if math.isfinite(s_val) and math.isfinite(c_val):
            hour_float = (math.atan2(s_val, c_val) % (2.0 * math.pi)) * (12.0 / math.pi)
        else:
            hour_float = (idx.start_hour + step_count / 12.0) % 24.0
    else:
        hour_float = (idx.start_hour + step_count / 12.0) % 24.0
    hour_int = int(math.floor(hour_float + 1.0e-6)) % 24

    if idx.dow_sin_idx is not None and idx.dow_cos_idx is not None:
        ds = float(flat[idx.dow_sin_idx])
        dc = float(flat[idx.dow_cos_idx])
        if math.isfinite(ds) and math.isfinite(dc):
            dow_angle = math.atan2(ds, dc) % (2.0 * math.pi)
            weekday = int(round(7.0 * dow_angle / (2.0 * math.pi))) % 7
        else:
            weekday = int((idx.start_hour + step_count / 12.0) // 24.0) % 7
    else:
        weekday = int((idx.start_hour + step_count / 12.0) // 24.0) % 7

    # Comfort mode flags (zero-delay schedule truth)
    if idx.comfort_now_idx is not None and math.isfinite(float(flat[idx.comfort_now_idx])):
        comfort_now = bool(flat[idx.comfort_now_idx] > 0.5)
    else:
        comfort_now = (weekday < 5) and (idx.start_hour <= hour_float < idx.end_hour)

    if idx.comfort_soon_idx is not None and math.isfinite(float(flat[idx.comfort_soon_idx])):
        comfort_soon = bool(flat[idx.comfort_soon_idx] > 0.5)
    else:
        soon_h = (hour_float + 1.0) % 24.0
        soon_wd = (weekday + (1 if hour_float + 1.0 >= 24.0 else 0)) % 7
        comfort_soon = (soon_wd < 5) and (idx.start_hour <= soon_h < idx.end_hour)

    # Building occupant count (reject NaN/negative values)
    if idx.occupancy_idx is not None:
        occ_raw = float(flat[idx.occupancy_idx])
        if math.isfinite(occ_raw) and occ_raw >= 0.0:
            num_occupants = float(min(occ_raw, 4.0 * max(1, idx.V)))
            num_occupants_valid = True
        else:
            num_occupants = 0.0
            num_occupants_valid = False
    else:
        num_occupants = 0.0
        num_occupants_valid = False

    return DecodedObs(
        zone_temps_k=zone_temps,
        zone_low_sp=zone_low_sp,
        zone_high_sp=zone_high_sp,
        zone_sp_valid=zone_sp_valid,
        zone_max_flows=zone_max_flows,
        outside_ahu=outside_ahu,
        outside_zone=outside_zone,
        water_temp_k=water_temp_k,
        water_valid=water_valid,
        hour_float=hour_float,
        hour_int=hour_int,
        weekday=weekday,
        comfort_now=comfort_now,
        comfort_soon=comfort_soon,
        num_occupants=num_occupants,
        num_occupants_valid=num_occupants_valid,
    )
