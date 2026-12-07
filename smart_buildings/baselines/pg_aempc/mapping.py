"""Dynamic index mapping, exact normalization decoding, and tariff utilities."""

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


def _numeric_suffix(name: str) -> int:
    match = _NUM_RE.search(name)
    return int(match.group(1)) if match else 0


def _get_obs_norm(
    obs_norm_meta: Mapping[str, Any],
    exact_measurement_name: str,
) -> tuple[float, float]:
    """Exact-key match mirroring StandardScoreObservationNormalizer."""
    entry = obs_norm_meta.get(exact_measurement_name)
    if not isinstance(entry, Mapping):
        return 0.0, 1.0
    mean = float(entry.get("sample_mean", 0.0))
    std = entry.get("sample_std")
    if std is None:
        var = float(entry.get("sample_variance", 1.0))
        std_val = math.sqrt(max(var, 0.0))
    else:
        std_val = float(std)
    if not math.isfinite(std_val) or std_val <= 0.0:
        std_val = 1.0
    if not math.isfinite(mean):
        mean = 0.0
    return mean, std_val


def _get_act_range(
    act_norm_meta: Mapping[str, Any],
    key: str,
    default_min: float,
    default_max: float,
) -> ActionRange:
    entry = act_norm_meta.get(key)
    if not isinstance(entry, Mapping):
        return ActionRange(default_min, default_max, -1.0, 1.0)
    min_nat = float(entry.get("min_native_value", default_min))
    max_nat = float(entry.get("max_native_value", default_max))
    min_nrm = float(entry.get("min_normalized_value", -1.0))
    max_nrm = float(entry.get("max_normalized_value", 1.0))
    if max_nat <= min_nat:
        min_nat, max_nat = default_min, default_max
    if max_nrm <= min_nrm:
        min_nrm, max_nrm = -1.0, 1.0
    return ActionRange(min_nat, max_nat, min_nrm, max_nrm)


def native_to_norm(native_val: float, rng: ActionRange) -> float:
    ratio = (native_val - rng.min_native) / max(rng.max_native - rng.min_native, 1e-12)
    norm_val = rng.min_norm + ratio * (rng.max_norm - rng.min_norm)
    return float(min(max(norm_val, rng.min_norm), rng.max_norm))


def norm_to_native(norm_val: float, rng: ActionRange) -> float:
    ratio = (norm_val - rng.min_norm) / max(rng.max_norm - rng.min_norm, 1e-12)
    return float(rng.min_native + ratio * (rng.max_native - rng.min_native))


def build_index_maps(
    building_meta_data: Mapping[str, Any],
    action_spec: Any,
) -> IndexMaps:
    """Build deterministic, ASCII-order-bug-free index maps from building_meta_data."""
    field_names = [str(x) for x in building_meta_data.get("observation_field_names", ())]
    field_idx: dict[str, int] = {name: i for i, name in enumerate(field_names)}

    if action_spec is not None and "discrete_action" in action_spec:
        spec_disc = int(action_spec["discrete_action"].shape[0])
        spec_cont = int(action_spec["continuous_action"].shape[0])
    else:
        spec_disc = int(building_meta_data.get("n_discrete_action", 2))
        spec_cont = int(building_meta_data.get("n_continuous_action", 5))

    n_discrete = int(building_meta_data.get("n_discrete_action", spec_disc))
    n_continuous = int(building_meta_data.get("n_continuous_action", spec_cont))

    raw_ahu_map = building_meta_data.get("ahu_zone_assignments", {}) or {}
    sorted_ahu_ids = sorted((str(k) for k in raw_ahu_map.keys()), key=_numeric_suffix)

    temp_indices = [int(i) for i in building_meta_data.get("temp_indices", [])]
    pressure_indices = [int(i) for i in building_meta_data.get("pressure_indices", [])]
    recirc_indices = [int(i) for i in building_meta_data.get("recirculation_indices", [])]
    water_indices = [int(i) for i in building_meta_data.get("water_indices", [])]
    zone_action_indices = building_meta_data.get("zone_action_indices", {}) or {}

    if temp_indices and sorted_ahu_ids:
        k_ahus = min(len(temp_indices), len(sorted_ahu_ids))
    elif sorted_ahu_ids:
        k_ahus = len(sorted_ahu_ids)
    else:
        k_ahus = max(1, n_discrete - 1)
    ahu_ids = tuple(sorted_ahu_ids[:k_ahus]) if sorted_ahu_ids else tuple(f"ahu_{i + 1}" for i in range(k_ahus))

    # Collect zones and sort numerically by room_N so VAV_10 never precedes VAV_2.
    zone_records: list[tuple[int, str, str, int]] = []
    next_auto = 1
    for a_idx, ahu_id in enumerate(ahu_ids):
        for room_raw in raw_ahu_map.get(ahu_id, ()):
            room_name = str(room_raw)
            vav_id = room_name.replace("room_", "VAV_")
            match = _NUM_RE.search(room_name)
            if match:
                r_num = int(match.group(1))
            else:
                r_num = next_auto
                next_auto += 1
            zone_records.append((r_num, room_name, vav_id, a_idx))

    zone_records.sort(key=lambda rec: (rec[0], rec[1]))
    v_zones = len(zone_records)

    room_nums = np.array([rec[0] for rec in zone_records], dtype=np.int32)
    room_ids = tuple(rec[1] for rec in zone_records)
    vav_ids = tuple(rec[2] for rec in zone_records)
    zone_to_ahu = np.array([rec[3] for rec in zone_records], dtype=np.int32)

    ahu_zone_slices = tuple(
        np.flatnonzero(zone_to_ahu == a_idx).astype(np.int32)
        for a_idx in range(k_ahus)
    )

    obs_norm_meta = building_meta_data.get("observation_normalization_metadata", {}) or {}
    act_norm_meta = building_meta_data.get("action_normalization_metadata", {}) or {}

    zt_mean, zt_std = _get_obs_norm(obs_norm_meta, "zone_air_temperature_sensor")
    zd_mean, zd_std = _get_obs_norm(obs_norm_meta, "supply_air_damper_percentage_command")
    zr_mean, zr_std = _get_obs_norm(obs_norm_meta, "reheat_valve_percentage_command")
    sw_mean, sw_std = _get_obs_norm(obs_norm_meta, "supply_water_temperature_sensor")
    occ_mean, occ_std = _get_obs_norm(obs_norm_meta, "num_occupants")

    obs_zone_temp_idx = np.full(v_zones, -1, dtype=np.int32)
    obs_zone_damper_idx = np.full(v_zones, -1, dtype=np.int32)
    obs_zone_reheat_idx = np.full(v_zones, -1, dtype=np.int32)
    obs_zone_flow_sp_idx = np.full(v_zones, -1, dtype=np.int32)
    act_zone_damper_idx = np.full(v_zones, -1, dtype=np.int32)
    act_zone_reheat_idx = np.full(v_zones, -1, dtype=np.int32)

    for z_idx, vav_id in enumerate(vav_ids):
        # Deliberately NEVER read zone_air_{heating,cooling}_temperature_setpoint_sensor.
        obs_zone_temp_idx[z_idx] = field_idx.get(f"{vav_id}_zone_air_temperature_sensor", -1)
        obs_zone_damper_idx[z_idx] = field_idx.get(f"{vav_id}_supply_air_damper_percentage_command", -1)
        obs_zone_reheat_idx[z_idx] = field_idx.get(f"{vav_id}_reheat_valve_percentage_command", -1)
        obs_zone_flow_sp_idx[z_idx] = field_idx.get(f"{vav_id}_supply_air_flowrate_setpoint", -1)

        z_act = zone_action_indices.get(vav_id, {}) or {}
        act_zone_damper_idx[z_idx] = int(z_act.get("supply_air_damper_percentage_command", -1))
        act_zone_reheat_idx[z_idx] = int(z_act.get("reheat_valve_percentage_command", -1))

    # Optional fallback OAT field if an individual AHU field is absent
    fallback_oat_name = next((n for n in field_names if n.endswith("_outside_air_temperature_sensor")), None)
    obs_ahu_oat_idx = np.full(k_ahus, -1, dtype=np.int32)
    obs_ahu_oat_mean = np.zeros(k_ahus, dtype=np.float64)
    obs_ahu_oat_std = np.ones(k_ahus, dtype=np.float64)
    obs_ahu_flow_idx = np.full(k_ahus, -1, dtype=np.int32)

    for a_idx, ahu_id in enumerate(ahu_ids):
        oat_field = f"ahs_{ahu_id}_outside_air_temperature_sensor"
        if oat_field in field_idx:
            obs_ahu_oat_idx[a_idx] = field_idx[oat_field]
            m_name = f"{ahu_id}_outside_air_temperature_sensor"
        elif fallback_oat_name is not None:
            obs_ahu_oat_idx[a_idx] = field_idx[fallback_oat_name]
            m_name = fallback_oat_name.removeprefix("ahs_")
        else:
            m_name = ""
        if m_name:
            m, s = _get_obs_norm(obs_norm_meta, m_name)
            obs_ahu_oat_mean[a_idx] = m
            obs_ahu_oat_std[a_idx] = s

        flow_field = f"ahs_{ahu_id}_supply_air_flowrate_sensor"
        if flow_field in field_idx:
            obs_ahu_flow_idx[a_idx] = field_idx[flow_field]

    act_ahu_temp_idx = np.array(
        [temp_indices[i] if i < len(temp_indices) else 3 * i for i in range(k_ahus)],
        dtype=np.int32,
    )
    act_ahu_press_idx = np.array(
        [pressure_indices[i] if i < len(pressure_indices) else -1 for i in range(k_ahus)],
        dtype=np.int32,
    )
    act_ahu_recirc_idx = np.array(
        [recirc_indices[i] if i < len(recirc_indices) else -1 for i in range(k_ahus)],
        dtype=np.int32,
    )
    act_ahu_disc_idx = np.arange(k_ahus, dtype=np.int32)

    act_hws_temp_idx = water_indices[0] if water_indices else None
    act_hws_press_idx = pressure_indices[-1] if len(pressure_indices) > k_ahus else None
    act_hws_disc_idx = max(0, n_discrete - 1)

    ahu_temp_ranges = tuple(
        _get_act_range(act_norm_meta, f"{ahu_id}_supply_air_temperature_setpoint", SUPPLY_AIR_MIN_K, SUPPLY_AIR_MAX_K)
        for ahu_id in ahu_ids
    )
    ahu_press_ranges = tuple(
        _get_act_range(act_norm_meta, f"{ahu_id}_supply_air_static_pressure_setpoint", 0.0, AHU_MAX_SP_PA)
        for ahu_id in ahu_ids
    )
    ahu_recirc_ranges = tuple(
        _get_act_range(act_norm_meta, f"{ahu_id}_recirculation_percentage_command", 0.0, 1.0)
        for ahu_id in ahu_ids
    )
    hws_temp_range = _get_act_range(
        act_norm_meta, "supply_water_temperature_setpoint", WATER_TEMP_MIN_K, WATER_TEMP_MAX_K
    )
    hws_press_range = _get_act_range(
        act_norm_meta, "differential_pressure_setpoint", 0.0, HWS_MAX_DP_BAR
    )
    zone_damper_range = _get_act_range(
        act_norm_meta, "supply_air_damper_percentage_command", 0.0, 1.0
    )
    zone_reheat_range = _get_act_range(
        act_norm_meta, "reheat_valve_percentage_command", 0.0, 1.0
    )

    comf_win_raw = building_meta_data.get("comfort_temp_window", (294.0, 297.0))
    eco_win_raw = building_meta_data.get("eco_temp_window", (289.0, 298.0))
    raw_holidays = building_meta_data.get("holidays") or ()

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
        obs_zone_temp_mean=zt_mean,
        obs_zone_temp_std=zt_std,
        obs_zone_damper_idx=obs_zone_damper_idx,
        obs_zone_damper_mean=zd_mean,
        obs_zone_damper_std=zd_std,
        obs_zone_reheat_idx=obs_zone_reheat_idx,
        obs_zone_reheat_mean=zr_mean,
        obs_zone_reheat_std=zr_std,
        obs_zone_flow_sp_idx=obs_zone_flow_sp_idx,
        obs_ahu_oat_idx=obs_ahu_oat_idx,
        obs_ahu_oat_mean=obs_ahu_oat_mean,
        obs_ahu_oat_std=obs_ahu_oat_std,
        obs_ahu_flow_idx=obs_ahu_flow_idx,
        obs_hws_supply_water_temp_idx=field_idx.get("hws_supply_water_temperature_sensor"),
        obs_hws_supply_water_mean=sw_mean,
        obs_hws_supply_water_std=sw_std,
        obs_hod_sin_idx=field_idx.get("hod_sin_000"),
        obs_hod_cos_idx=field_idx.get("hod_cos_000"),
        obs_dow_sin_idx=field_idx.get("dow_sin_000"),
        obs_dow_cos_idx=field_idx.get("dow_cos_000"),
        obs_comfort_now_idx=field_idx.get("comfort_mode_now"),
        obs_comfort_soon_idx=field_idx.get("comfort_mode_soon"),
        obs_num_occupants_idx=field_idx.get("num_occupants"),
        obs_num_occupants_mean=occ_mean,
        obs_num_occupants_std=occ_std,
        act_ahu_temp_idx=act_ahu_temp_idx,
        act_ahu_press_idx=act_ahu_press_idx,
        act_ahu_recirc_idx=act_ahu_recirc_idx,
        act_ahu_disc_idx=act_ahu_disc_idx,
        act_hws_temp_idx=act_hws_temp_idx,
        act_hws_press_idx=act_hws_press_idx,
        act_hws_disc_idx=act_hws_disc_idx,
        act_zone_damper_idx=act_zone_damper_idx,
        act_zone_reheat_idx=act_zone_reheat_idx,
        ahu_temp_ranges=ahu_temp_ranges,
        ahu_press_ranges=ahu_press_ranges,
        ahu_recirc_ranges=ahu_recirc_ranges,
        hws_temp_range=hws_temp_range,
        hws_press_range=hws_press_range,
        zone_damper_range=zone_damper_range,
        zone_reheat_range=zone_reheat_range,
        morning_start_hour=int(building_meta_data.get("morning_start_hour", 6)),
        evening_start_hour=int(building_meta_data.get("evening_start_hour", 19)),
        comfort_temp_window=(float(comf_win_raw[0]), float(comf_win_raw[1])),
        eco_temp_window=(float(eco_win_raw[0]), float(eco_win_raw[1])),
        metadata_holidays=frozenset(int(h) for h in raw_holidays),
    )


def decode_observation(
    obs: np.ndarray,
    idx: IndexMaps,
    step_count: int = 0,
    prev_obs_clean: np.ndarray | None = None,
) -> tuple[DecodedObs, np.ndarray]:
    """Safely decode raw/normalized observation fields into SI units."""
    raw = np.asarray(obs, dtype=np.float64).ravel()
    finite_mask = np.isfinite(raw)
    if prev_obs_clean is not None and prev_obs_clean.shape == raw.shape:
        obs_clean = np.where(finite_mask, raw, prev_obs_clean)
    else:
        obs_clean = np.where(finite_mask, raw, 0.0)

    n_obs = obs_clean.size

    def _gather(indices: np.ndarray, default: float) -> np.ndarray:
        valid = (indices >= 0) & (indices < n_obs)
        out = np.full(indices.shape, default, dtype=np.float64)
        if np.any(valid):
            out[valid] = obs_clean[indices[valid]]
        return out

    zone_temps_k = np.clip(
        _gather(idx.obs_zone_temp_idx, 0.0) * idx.obs_zone_temp_std + idx.obs_zone_temp_mean,
        180.0,
        360.0,
    )
    zone_dampers = np.clip(
        _gather(idx.obs_zone_damper_idx, -0.8) * idx.obs_zone_damper_std + idx.obs_zone_damper_mean,
        0.1,
        1.0,
    )
    zone_reheats = np.clip(
        _gather(idx.obs_zone_reheat_idx, -1.0) * idx.obs_zone_reheat_std + idx.obs_zone_reheat_mean,
        0.0,
        1.0,
    )
    zone_max_flows = np.clip(
        _gather(idx.obs_zone_flow_sp_idx, VAV_MAX_FLOW_M3S),
        0.05,
        20.0,
    )

    ahu_oats_raw = _gather(idx.obs_ahu_oat_idx, 293.15)
    valid_oat = (idx.obs_ahu_oat_idx >= 0) & (idx.obs_ahu_oat_idx < n_obs)
    ahu_oats_k = np.where(
        valid_oat,
        ahu_oats_raw * idx.obs_ahu_oat_std + idx.obs_ahu_oat_mean,
        293.15,
    )
    ahu_oats_k = np.clip(ahu_oats_k, 200.0, 340.0)
    t_out_mean_k = float(np.mean(ahu_oats_k)) if ahu_oats_k.size > 0 else 293.15

    ahu_flows_m3s = np.clip(_gather(idx.obs_ahu_flow_idx, -1.0), -1.0, 200.0)

    if idx.obs_hws_supply_water_temp_idx is not None and idx.obs_hws_supply_water_temp_idx < n_obs:
        t_water_k = float(
            np.clip(
                obs_clean[idx.obs_hws_supply_water_temp_idx] * idx.obs_hws_supply_water_std
                + idx.obs_hws_supply_water_mean,
                260.0,
                380.0,
            )
        )
    else:
        t_water_k = 320.0

    # Time decoding (guarding float32 wrap-around at 00:00 and Monday midnight)
    if (
        idx.obs_hod_sin_idx is not None
        and idx.obs_hod_cos_idx is not None
        and idx.obs_hod_sin_idx < n_obs
        and idx.obs_hod_cos_idx < n_obs
    ):
        theta_hod = math.atan2(
            float(obs_clean[idx.obs_hod_sin_idx]),
            float(obs_clean[idx.obs_hod_cos_idx]),
        ) % (2.0 * math.pi)
        sec_of_day = theta_hod * (86400.0 / (2.0 * math.pi))
        min_of_day = int(math.floor(sec_of_day / 60.0 + 1e-4)) % 1440
    else:
        min_of_day = (6 * 60 + 5 * step_count) % 1440
        sec_of_day = float(min_of_day * 60)

    hour = min_of_day // 60
    minute = min_of_day % 60

    if (
        idx.obs_dow_sin_idx is not None
        and idx.obs_dow_cos_idx is not None
        and idx.obs_dow_sin_idx < n_obs
        and idx.obs_dow_cos_idx < n_obs
    ):
        theta_dow = math.atan2(
            float(obs_clean[idx.obs_dow_sin_idx]),
            float(obs_clean[idx.obs_dow_cos_idx]),
        ) % (2.0 * math.pi)
        weekday = int(round(7.0 * theta_dow / (2.0 * math.pi))) % 7
    else:
        weekday = ((6 * 60 + 5 * step_count) // 1440) % 7

    if idx.obs_comfort_now_idx is not None and idx.obs_comfort_now_idx < n_obs:
        comfort_now = bool(obs_clean[idx.obs_comfort_now_idx] >= 0.5)
    else:
        comfort_now = (weekday < 5) and (idx.morning_start_hour <= hour < idx.evening_start_hour)

    if idx.obs_comfort_soon_idx is not None and idx.obs_comfort_soon_idx < n_obs:
        comfort_soon = bool(obs_clean[idx.obs_comfort_soon_idx] >= 0.5)
    else:
        soon_total_min = min_of_day + 60
        soon_hour = (soon_total_min // 60) % 24
        soon_wd = (weekday + (soon_total_min // 1440)) % 7
        comfort_soon = (soon_wd < 5) and (idx.morning_start_hour <= soon_hour < idx.evening_start_hour)

    if idx.obs_num_occupants_idx is not None and idx.obs_num_occupants_idx < n_obs:
        n_occ_raw = obs_clean[idx.obs_num_occupants_idx] * idx.obs_num_occupants_std + idx.obs_num_occupants_mean
        num_occupants = float(np.clip(n_occ_raw, 0.0, 4.0 * max(1, idx.V)))
    else:
        num_occupants = 0.0

    return (
        DecodedObs(
            zone_temps_k=zone_temps_k,
            zone_dampers=zone_dampers,
            zone_reheats=zone_reheats,
            zone_max_flows=zone_max_flows,
            ahu_oats_k=ahu_oats_k,
            t_out_mean_k=t_out_mean_k,
            ahu_flows_m3s=ahu_flows_m3s,
            t_water_k=t_water_k,
            hour=hour,
            minute=minute,
            sec_of_day=sec_of_day,
            weekday=weekday,
            comfort_now=comfort_now,
            comfort_soon=comfort_soon,
            num_occupants=num_occupants,
        ),
        obs_clean,
    )


def compute_marginal_energy_weights(
    num_ahus: int,
    hour: int,
    is_tariff_workday: bool,
) -> tuple[float, float]:
    """Return (lambda_elec, lambda_gas) in reward-units per Watt."""
    h = int(hour) % 24
    k = max(1, int(num_ahus))
    p_elec = float(WEEKDAY_ELEC_USD_PER_J[h]) if is_tariff_workday else WEEKEND_ELEC_USD_PER_J
    ef_elec = float(CARBON_ELEC_KG_PER_J[h])

    p_elec_ref = P_ELEC_REF_PER_AHU * k
    p_gas_ref = P_GAS_REF_PER_AHU * k

    cost_denom = max(p_elec * p_elec_ref + GAS_PRICE_USD_PER_J * p_gas_ref, 1e-18)
    carb_denom = max(ef_elec * p_elec_ref + EF_GAS_KG_PER_J * p_gas_ref, 1e-18)

    lambda_elec = W_COST * (p_elec / cost_denom) + W_CARB * (ef_elec / carb_denom)
    lambda_gas = W_COST * (GAS_PRICE_USD_PER_J / cost_denom) + W_CARB * (EF_GAS_KG_PER_J / carb_denom)
    return float(lambda_elec), float(lambda_gas)
