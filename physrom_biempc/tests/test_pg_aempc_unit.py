"""Unit and protocol tests for all 5 tiers of PG-AEMPC."""

from __future__ import annotations

import os
import sys

import numpy as np
from gymnasium import spaces

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_KAGGLE_DIR = os.path.join(_REPO_ROOT, "kaggle_evaluation")
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _KAGGLE_DIR not in sys.path:
    sys.path.insert(0, _KAGGLE_DIR)

from remote_game_drivers.core.base_classes import find_non_action  # noqa: E402
from smart_buildings_inference_server import BUILDING_META_DATA, PolicyAgent  # noqa: E402

from smart_buildings.baselines.pg_aempc import PGAEMPCPolicy, PolicyConfig  # noqa: E402
from smart_buildings.baselines.pg_aempc.estimator import (  # noqa: E402
    init_observer_state,
    init_rls_state,
    step_estimator,
)
from smart_buildings.baselines.pg_aempc.forecaster import (  # noqa: E402
    init_occupancy_state,
    init_weather_state,
    step_forecaster,
)
from smart_buildings.baselines.pg_aempc.geometry import (  # noqa: E402
    extract_geometry_priors,
    init_rc_params,
)
from smart_buildings.baselines.pg_aempc.mapping import (  # noqa: E402
    build_index_maps,
    decode_observation,
    native_to_norm,
    norm_to_native,
)
from smart_buildings.baselines.pg_aempc.mpc import (  # noqa: E402
    MoveBlockedADMMPlanner,
    huber_hinge_deriv,
    prox_u,
    prox_z,
)
from smart_buildings.baselines.pg_aempc.plant_inversion import (  # noqa: E402
    invert_plant,
    solve_economizer,
)
from smart_buildings.baselines.pg_aempc.types import (  # noqa: E402
    ADMMState,
    AHUFSMState,
    HWSFSMState,
    MPCPlan,
    PlantDecision,
)
from smart_buildings.baselines.transfer_policy import TransferPolicy  # noqa: E402
from submission import SubmissionPolicy  # noqa: E402


def _make_synthetic_env_meta(
    k_ahus: int = 3,
    v_zones: int = 35,
    shuffle_ascii: bool = True,
    omit_optional: bool = False,
    holidays: tuple[int, ...] = (),
) -> tuple[dict, spaces.Dict]:
    """Construct realistic building_meta_data and action_spec."""
    ahu_ids = [f"ahu_{i}" for i in range(1, k_ahus + 1)]
    room_names = [f"room_{z}" for z in range(1, v_zones + 1)]
    ahu_zone_assignments = {ahu_id: [] for ahu_id in ahu_ids}
    for idx_z, rname in enumerate(room_names):
        ahu_zone_assignments[ahu_ids[idx_z % k_ahus]].append(rname)

    obs_names: list[str] = []
    # Deliberately add ASCII-sorted VAV_1, VAV_10, VAV_2 ordering plus setpoint sensors
    vav_names = [f"VAV_{z}" for z in range(1, v_zones + 1)]
    if shuffle_ascii:
        vav_names_iter = sorted(vav_names)
    else:
        vav_names_iter = list(vav_names)

    for vav in vav_names_iter:
        obs_names.extend(
            [
                f"{vav}_zone_air_temperature_sensor",
                f"{vav}_zone_air_heating_temperature_setpoint_sensor",
                f"{vav}_zone_air_cooling_temperature_setpoint_sensor",
                f"{vav}_supply_air_damper_percentage_command",
                f"{vav}_reheat_valve_percentage_command",
                f"{vav}_supply_air_flowrate_setpoint",
            ]
        )

    for ahu in ahu_ids:
        obs_names.extend(
            [
                f"ahs_{ahu}_outside_air_temperature_sensor",
                f"ahs_{ahu}_supply_air_flowrate_sensor",
            ]
        )

    if not omit_optional:
        obs_names.extend(
            [
                "hws_supply_water_temperature_sensor",
                "hod_sin_000",
                "hod_cos_000",
                "dow_sin_000",
                "dow_cos_000",
                "comfort_mode_now",
                "comfort_mode_soon",
                "num_occupants",
            ]
        )
    else:
        obs_names.extend(["hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000"])

    # Action indexing mirrors scenario_generator: [AHU_i (temp, press, recirc)], HWS (temp, press), VAVs
    temp_indices = [3 * i for i in range(k_ahus)]
    pressure_indices = [3 * i + 1 for i in range(k_ahus)] + [3 * k_ahus + 1]
    recirculation_indices = [3 * i + 2 for i in range(k_ahus)]
    water_indices = [3 * k_ahus]

    zone_action_indices = {}
    base = 3 * k_ahus + 2
    for idx_z, vav in enumerate(vav_names_iter):
        zone_action_indices[vav] = {
            "supply_air_damper_percentage_command": base + 2 * idx_z,
            "reheat_valve_percentage_command": base + 2 * idx_z + 1,
        }

    n_continuous = 3 * k_ahus + 2 + 2 * v_zones
    n_discrete = k_ahus + 1

    obs_norm_meta = {
        "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
        "supply_air_damper_percentage_command": {"sample_mean": 0.5, "sample_std": 0.5},
        "reheat_valve_percentage_command": {"sample_mean": 0.5, "sample_std": 0.5},
        # Mirror config.gin typo where water sensor key doesn't match 'supply_water_setpoint'
        "supply_water_setpoint": {"sample_mean": 330.0, "sample_std": 20.0},
    }

    act_norm_meta = {
        "supply_water_temperature_setpoint": {
            "min_native_value": 310.0,
            "max_native_value": 350.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
        "differential_pressure_setpoint": {
            "min_native_value": 0.0,
            "max_native_value": 20.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
        "supply_air_damper_percentage_command": {
            "min_native_value": 0.0,
            "max_native_value": 1.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
        "reheat_valve_percentage_command": {
            "min_native_value": 0.0,
            "max_native_value": 1.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
    }
    for ahu in ahu_ids:
        act_norm_meta[f"{ahu}_supply_air_temperature_setpoint"] = {
            "min_native_value": 285.0,
            "max_native_value": 305.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        }
        act_norm_meta[f"{ahu}_supply_air_static_pressure_setpoint"] = {
            "min_native_value": 0.0,
            "max_native_value": 2000.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        }
        act_norm_meta[f"{ahu}_recirculation_percentage_command"] = {
            "min_native_value": 0.0,
            "max_native_value": 1.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        }

    meta = {
        "n_continuous_action": n_continuous,
        "n_discrete_action": n_discrete,
        "observation_field_names": obs_names,
        "observation_normalization_metadata": obs_norm_meta,
        "action_normalization_metadata": act_norm_meta,
        "temp_indices": temp_indices,
        "pressure_indices": pressure_indices,
        "recirculation_indices": recirculation_indices,
        "water_indices": water_indices,
        "zone_action_indices": zone_action_indices,
        "ahu_zone_assignments": ahu_zone_assignments,
        "morning_start_hour": 6,
        "evening_start_hour": 19,
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (289.0, 298.0),
        "holidays": list(holidays),
    }

    action_spec = spaces.Dict(
        {
            "continuous_action": spaces.Box(low=-1.0, high=1.0, shape=(n_continuous,), dtype=np.float32),
            "discrete_action": spaces.Box(low=0, high=1, shape=(n_discrete,), dtype=np.int32),
        }
    )
    return meta, action_spec


def _build_obs(
    meta: dict,
    zone_temps_k: np.ndarray,
    t_out_k: float = 290.0,
    t_water_k: float = 315.0,
    hour: int = 8,
    minute: int = 0,
    weekday: int = 0,
    comfort_now: bool = True,
    comfort_soon: bool = True,
    num_occupants: float = 10.0,
    damper: float = 0.2,
    reheat: float = 0.0,
    hod_angle_eps: float = 0.0,
    dow_angle_eps: float = 0.0,
) -> np.ndarray:
    fields = meta["observation_field_names"]
    obs = np.zeros(len(fields), dtype=np.float32)
    fmap = {name: i for i, name in enumerate(fields)}

    for z_idx, t_k in enumerate(zone_temps_k):
        vav = f"VAV_{z_idx + 1}"
        obs[fmap[f"{vav}_zone_air_temperature_sensor"]] = (t_k - 295.0) / 5.0
        # Poison setpoint sensors on purpose to prove controller ignores them
        if f"{vav}_zone_air_heating_temperature_setpoint_sensor" in fmap:
            obs[fmap[f"{vav}_zone_air_heating_temperature_setpoint_sensor"]] = 999.0
        if f"{vav}_zone_air_cooling_temperature_setpoint_sensor" in fmap:
            obs[fmap[f"{vav}_zone_air_cooling_temperature_setpoint_sensor"]] = -999.0
        obs[fmap[f"{vav}_supply_air_damper_percentage_command"]] = (damper - 0.5) / 0.5
        obs[fmap[f"{vav}_reheat_valve_percentage_command"]] = (reheat - 0.5) / 0.5
        obs[fmap[f"{vav}_supply_air_flowrate_setpoint"]] = 2.0

    for ahu in meta["ahu_zone_assignments"]:
        obs[fmap[f"ahs_{ahu}_outside_air_temperature_sensor"]] = t_out_k
        obs[fmap[f"ahs_{ahu}_supply_air_flowrate_sensor"]] = 4.0

    if "hws_supply_water_temperature_sensor" in fmap:
        obs[fmap["hws_supply_water_temperature_sensor"]] = t_water_k
    if "comfort_mode_now" in fmap:
        obs[fmap["comfort_mode_now"]] = 1.0 if comfort_now else 0.0
    if "comfort_mode_soon" in fmap:
        obs[fmap["comfort_mode_soon"]] = 1.0 if comfort_soon else 0.0
    if "num_occupants" in fmap:
        obs[fmap["num_occupants"]] = num_occupants

    hod_angle = 2.0 * np.pi * ((hour * 60 + minute) * 60.0) / 86400.0 + hod_angle_eps
    dow_angle = 2.0 * np.pi * float(weekday) / 7.0 + dow_angle_eps
    obs[fmap["hod_sin_000"]] = np.float32(np.sin(hod_angle))
    obs[fmap["hod_cos_000"]] = np.float32(np.cos(hod_angle))
    obs[fmap["dow_sin_000"]] = np.float32(np.sin(dow_angle))
    obs[fmap["dow_cos_000"]] = np.float32(np.cos(dow_angle))
    return obs


def test_index_maps_and_decoding() -> None:
    meta, spec = _make_synthetic_env_meta(k_ahus=3, v_zones=35, shuffle_ascii=True)
    idx = build_index_maps(meta, spec)
    assert idx.K == 3 and idx.V == 35
    assert list(idx.room_nums) == list(range(1, 36))
    # Verify VAV_2 comes before VAV_10 (numeric order, not ASCII)
    assert idx.vav_ids[1] == "VAV_2" and idx.vav_ids[9] == "VAV_10"
    # Verify zone temperatures point to true temperature sensors, never setpoint sensors
    fmap = {n: i for i, n in enumerate(meta["observation_field_names"])}
    assert idx.obs_zone_temp_idx[1] == fmap["VAV_2_zone_air_temperature_sensor"]
    assert idx.obs_zone_temp_idx[9] == fmap["VAV_10_zone_air_temperature_sensor"]

    # Check normalization rules (zone temp Z-scored; ahs OAT, water, occupants RAW)
    temps = np.linspace(291.0, 299.0, 35)
    obs = _build_obs(
        meta, temps, t_out_k=282.5, t_water_k=333.3, hour=0, minute=0, weekday=0,
        hod_angle_eps=-8.74e-8, dow_angle_eps=-1e-6, num_occupants=22.0, damper=0.35, reheat=0.45
    )
    dec, clean = decode_observation(obs, idx, step_count=1)
    assert np.allclose(dec.zone_temps_k, temps, atol=1e-4)
    assert abs(dec.t_out_mean_k - 282.5) < 1e-4
    assert abs(dec.t_water_k - 333.3) < 1e-4
    assert abs(dec.num_occupants - 22.0) < 1e-4
    assert np.allclose(dec.zone_dampers, 0.35, atol=1e-4)
    assert np.allclose(dec.zone_reheats, 0.45, atol=1e-4)
    # Float32 negative epsilon wrap-around must NOT roll 00:00 Mon back to 23:59 Sun!
    assert dec.weekday == 0
    assert dec.hour == 0 and dec.minute == 0

    # Test NaN recovery from prev_obs_clean
    obs_nan = obs.copy()
    obs_nan[idx.obs_zone_temp_idx[0]] = np.nan
    obs_nan[idx.obs_ahu_oat_idx[0]] = np.inf
    dec2, _ = decode_observation(obs_nan, idx, step_count=2, prev_obs_clean=clean)
    assert np.isfinite(dec2.zone_temps_k).all()
    assert abs(dec2.zone_temps_k[0] - temps[0]) < 1e-4
    assert abs(dec2.ahu_oats_k[0] - 282.5) < 1e-4

    # Missing optional fields test
    meta_opt, spec_opt = _make_synthetic_env_meta(k_ahus=2, v_zones=12, omit_optional=True)
    idx_opt = build_index_maps(meta_opt, spec_opt)
    obs_opt = _build_obs(meta_opt, np.full(12, 294.0))
    dec_opt, _ = decode_observation(obs_opt, idx_opt, step_count=0)
    assert np.allclose(dec_opt.zone_temps_k, 294.0, atol=1e-4)


def test_geometry_real_and_fallback() -> None:
    b1_fp = os.path.join(_REPO_ROOT, "smart_buildings/training_scenarios/building_train_1/fairbanks_1/floor_plan.npy")
    b1_zm = os.path.join(_REPO_ROOT, "smart_buildings/training_scenarios/building_train_1/fairbanks_1/zone_map.npy")
    b2_fp = os.path.join(_REPO_ROOT, "smart_buildings/training_scenarios/building_train_2/phoenix_6/floor_plan.npy")
    b2_zm = os.path.join(_REPO_ROOT, "smart_buildings/training_scenarios/building_train_2/phoenix_6/zone_map.npy")

    geom1 = extract_geometry_priors(np.load(b1_fp), np.load(b1_zm), np.arange(1, 40))
    assert geom1.used_floor_plan is True
    assert geom1.n_tot.shape == (39,) and np.all(geom1.area_m2 > 5.0)
    rc1 = init_rc_params(geom1)
    assert np.allclose(rc1.g_int_0, rc1.g_int_0.T)
    assert np.allclose(np.diag(rc1.g_int_0), 0.0)
    assert np.any(rc1.g_int_0 > 0.0)

    geom2 = extract_geometry_priors(np.load(b2_fp), np.load(b2_zm), np.arange(1, 86))
    assert geom2.used_floor_plan is True and geom2.n_tot.shape == (85,)

    # Fallbacks
    fb_none = extract_geometry_priors(None, None, np.arange(1, 11))
    assert fb_none.used_floor_plan is False and fb_none.n_tot.shape == (10,)
    fb_mismatch = extract_geometry_priors(np.load(b1_fp), np.load(b1_zm), np.arange(1, 10))
    assert fb_mismatch.used_floor_plan is False and fb_mismatch.n_tot.shape == (9,)


def test_observer_and_rls_coldstart_and_invariance() -> None:
    meta, spec = _make_synthetic_env_meta(k_ahus=2, v_zones=10, shuffle_ascii=False)
    idx = build_index_maps(meta, spec)
    geom = extract_geometry_priors(None, None, idx.room_nums)
    rc = init_rc_params(geom)
    cfg = PolicyConfig()

    t0 = np.full(10, 292.0)
    obs0 = _build_obs(meta, t0, t_out_k=280.0, t_water_k=330.0, hour=7, num_occupants=0.0)
    dec0, _ = decode_observation(obs0, idx, step_count=0)
    obs_state = init_observer_state(dec0.zone_temps_k, idx.V)
    rls_state = init_rls_state(idx.V)
    assert obs_state.pending is None and rls_state.n_updates == 0

    plant0 = PlantDecision(
        ahu_run=np.ones(2, dtype=np.int32),
        ahu_t_sp_k=np.full(2, 295.0),
        ahu_p_st_pa=np.full(2, 1000.0),
        ahu_recirc=np.full(2, 0.7),
        zone_damper=np.full(10, 0.4),
        zone_reheat_req_w=np.full(10, 2000.0),
        zone_t_sup_k=np.full(10, 290.5),
        zone_c_air=np.full(10, 600.0),
        hws_run=1,
        hws_dp_bar=5.0,
        hws_water_sp_k=330.0,
        zone_reheat_valve=np.full(10, 0.4),
    )
    ahu_max_flows = np.full(2, 20.0)

    # k=1: obs_1 STILL reports t0! RLS must stay un-updated, pending is populated.
    obs1 = _build_obs(meta, t0, t_out_k=280.5, t_water_k=330.0, hour=7, minute=5, num_occupants=3.0, damper=0.4, reheat=0.4)
    dec1, _ = decode_observation(obs1, idx, step_count=1)
    step_estimator(
        step_count=1, dec=dec1, prev_plant=plant0, prev_t_out=280.0, prev_t_w=330.0,
        prev_comfort_now=True, idx=idx, rc=rc, obs_state=obs_state, rls_state=rls_state,
        ahu_max_flows=ahu_max_flows, area_m2=geom.area_m2, cfg=cfg,
    )
    assert obs_state.pending is not None
    assert rls_state.n_updates == 0

    # k=2: obs_2 reveals true T(t_1), closing [t_0, t_1) -> RLS updates cleanly and R remains SPD.
    t1_actual = obs_state.t_air + 0.3
    obs2 = _build_obs(meta, t1_actual, t_out_k=281.0, t_water_k=330.0, hour=7, minute=10, num_occupants=5.0, damper=0.4, reheat=0.4)
    dec2, _ = decode_observation(obs2, idx, step_count=2)
    step_estimator(
        step_count=2, dec=dec2, prev_plant=plant0, prev_t_out=280.5, prev_t_w=330.0,
        prev_comfort_now=True, idx=idx, rc=rc, obs_state=obs_state, rls_state=rls_state,
        ahu_max_flows=ahu_max_flows, area_m2=geom.area_m2, cfg=cfg,
    )
    assert rls_state.n_updates == 1
    eigs = np.linalg.eigvalsh(rls_state.R_glob)
    assert np.all(eigs > 0.0)
    probs_mmae = np.exp(obs_state.mmae_log_probs)
    assert abs(float(np.sum(probs_mmae)) - 1.0) < 1e-6


def test_forecaster_midnight_and_holiday_traps() -> None:
    meta, spec = _make_synthetic_env_meta(k_ahus=1, v_zones=30, holidays=(1,))
    idx = build_index_maps(meta, spec)
    cfg = PolicyConfig()
    occ_state = init_occupancy_state()
    w_state = init_weather_state(290.0)
    t_hat = np.full(30, 295.0)

    # Monday 23:55 with 0 occupants
    obs_mon = _build_obs(meta, t_hat, hour=23, minute=55, weekday=0, comfort_now=False, comfort_soon=False, num_occupants=0.0)
    dec_mon, _ = decode_observation(obs_mon, idx, step_count=10)
    step_forecaster(10, dec_mon, t_hat, w_state, occ_state, idx, cfg)

    # Tuesday 00:00 -> MUST NOT lock afternoon_empty_locked!
    obs_tue0 = _build_obs(meta, t_hat, hour=0, minute=0, weekday=1, comfort_now=False, comfort_soon=False, num_occupants=0.0)
    dec_tue0, _ = decode_observation(obs_tue0, idx, step_count=11)
    step_forecaster(11, dec_tue0, t_hat, w_state, occ_state, idx, cfg)
    assert occ_state.afternoon_empty_locked is False
    assert occ_state.p_holiday == 0.0

    # Normal workday 18:30 with comfort_soon == False (because 19:30 is evening!) -> today MUST stay in comfort!
    occ_state_2 = init_occupancy_state()
    obs_1830 = _build_obs(meta, t_hat, hour=18, minute=30, weekday=2, comfort_now=True, comfort_soon=False, num_occupants=15.0)
    dec_1830, _ = decode_observation(obs_1830, idx, step_count=100)
    exo_1830 = step_forecaster(100, dec_1830, t_hat, w_state, occ_state_2, idx, cfg)
    assert exo_1830.comfort_active[0]

    # 05:30 with scheduled holiday (comfort_soon == False at hour == morning_start - 1) -> step 12 MUST be eco!
    occ_state_3 = init_occupancy_state()
    obs_0530 = _build_obs(meta, t_hat, hour=5, minute=30, weekday=2, comfort_now=False, comfort_soon=False, num_occupants=0.0)
    dec_0530, _ = decode_observation(obs_0530, idx, step_count=10)
    exo_0530 = step_forecaster(10, dec_0530, t_hat, w_state, occ_state_3, idx, cfg)
    assert not exo_0530.comfort_active[12]


def test_prox_operators_kkt_and_continuity() -> None:
    alpha_c = np.array([0.8])
    l_b = np.array([294.2])
    u_b = np.array([296.8])
    rho = 0.05
    h_d, w_r = 0.05, 5.0

    # Verify C0 continuity across breakpoints d1, d2 of prox_z
    d1 = h_d + alpha_c[0] / (rho * w_r)
    d2 = w_r + alpha_c[0] / (rho * w_r)
    eps = 1e-7
    for bp in (0.0, d1, d2):
        z_left = prox_z(np.array([l_b[0] - max(0.0, bp - eps)]), alpha_c, l_b, u_b, rho)
        z_right = prox_z(np.array([l_b[0] - (bp + eps)]), alpha_c, l_b, u_b, rho)
        assert abs(float(z_left[0] - z_right[0])) < 1e-5

    # Verify exact KKT condition on all 4 branches (both below L and above U)
    dv_samples = [0.0, 0.5 * d1, 0.5 * (d1 + d2), d2 + 2.0]
    for dv in dv_samples:
        for sign_val, v_val in ((-1.0, l_b[0] - dv), (1.0, u_b[0] + dv)):
            if dv == 0.0:
                v_val = 295.5
            z_star = float(prox_z(np.array([v_val]), alpha_c, l_b, u_b, rho)[0])
            dist_z = max(0.0, l_b[0] - z_star, z_star - u_b[0])
            subgrad = alpha_c[0] * float(huber_hinge_deriv(np.array([dist_z]))[0]) * (
                -1.0 if z_star < l_b[0] else (1.0 if z_star > u_b[0] else 0.0)
            )
            kkt_res = rho * (z_star - v_val) + subgrad
            assert abs(kkt_res) < 1e-10

    # Verify Terminal Shadow Cost merge on block B-1
    v_2d = np.array([[295.0, 291.0]])
    alpha_2d = np.array([[0.1, 0.0]])  # zero eco weight inside [289, 298], gamma pulls to 294.2
    l_2d = np.array([[294.2, 289.0]])
    u_2d = np.array([[296.8, 298.0]])
    gamma = 0.20
    z_merged = prox_z(v_2d, alpha_2d, l_2d, u_2d, rho, gamma_term=gamma, l_next=294.2, u_next=296.8)
    expected = (rho * 291.0 + gamma * 294.2) / (rho + gamma)
    assert abs(float(z_merged[0, 1]) - expected) < 1e-10

    # Verify prox_u asymmetric deadband & box clip
    u_test = prox_u(
        v_u=np.array([-10.0, 0.01, 2.0, 100.0]),
        c_heat_tilde=np.array([0.05, 0.05, 0.05, 0.05]),
        c_cool_tilde=np.array([0.02, 0.02, 0.02, 0.02]),
        rho_admm=0.5,
        eps_u_tilde=np.array([1e-6] * 4),
        u_min=np.array([-5.0] * 4),
        u_max=np.array([10.0] * 4),
    )
    assert u_test[0] == -5.0 and u_test[1] == 0.0 and 1.8 < u_test[2] < 2.0 and u_test[3] == 10.0


def test_economizer_hydronic_and_boiler_guard() -> None:
    # Economizer break-even threshold
    t_sp = np.array([290.0])
    p_st = np.array([1000.0])
    t_ret = 296.0
    # dt_be_cool = 3.22141 K -> t_out = 292.0 < 292.778 -> uses outdoor free cooling (f > 0.30)
    r_free, _, _, f_free = solve_economizer(t_sp, p_st, t_ret, 292.0)
    assert float(f_free[0]) > 0.35
    # t_out = 294.0 > 292.778 -> fan penalty dominates, lock to minimum fresh air 0.30 (r = 0.70)
    r_min, _, _, f_min = solve_economizer(t_sp, p_st, t_ret, 294.0)
    assert abs(float(f_min[0]) - 0.30) < 1e-8 and abs(float(r_min[0]) - 0.70) < 1e-8

    # Hydronic Phase 1 (u_target = 0.96) and Boiler Gas Trap Guard
    meta, spec = _make_synthetic_env_meta(k_ahus=1, v_zones=4, shuffle_ascii=False)
    idx = build_index_maps(meta, spec)
    cfg = PolicyConfig()
    geom = extract_geometry_priors(None, None, idx.room_nums)
    rc = init_rc_params(geom)
    t_cold = np.full(4, 289.0)
    obs = _build_obs(meta, t_cold, t_out_k=275.0, t_water_k=335.0, hour=7, comfort_now=True, num_occupants=2.0)
    dec, _ = decode_observation(obs, idx, step_count=1)
    w_state = init_weather_state(275.0)
    occ_state = init_occupancy_state()
    exo = step_forecaster(1, dec, t_cold, w_state, occ_state, idx, cfg)
    planner = MoveBlockedADMMPlanner(cfg)
    admm_state = ADMMState()
    mpc_plan = planner.solve(1, dec, t_cold, t_cold, np.zeros(4), rc, geom, exo, idx, admm_state)
    ahu_fsm = AHUFSMState(is_on=np.zeros(1, dtype=bool), steps_in_state=np.array([2], dtype=np.int32))
    hws_fsm = HWSFSMState(is_on=False, steps_in_state=2)
    assert admm_state.r_shift is not None
    plant_heat = invert_plant(
        dec=dec, t_air_hat=t_cold, exo=exo, mpc_plan=mpc_plan,
        admm_r_shift=admm_state.r_shift, ahu_max_flows=np.array([20.0]),
        ahu_fsm=ahu_fsm, hws_fsm=hws_fsm, idx=idx, cfg=cfg,
    )
    assert plant_heat.hws_run == 1
    assert 0.95 <= float(np.max(plant_heat.zone_reheat_valve)) <= 0.961
    assert 0.05 <= plant_heat.hws_dp_bar <= 20.0

    # Zero heating demand must engage Boiler Gas Trap Guard (water_sp = 310.0 K -> norm -1.0)
    t_warm = np.full(4, 297.5)
    obs_warm = _build_obs(meta, t_warm, t_out_k=302.0, t_water_k=340.0, hour=14, comfort_now=True, num_occupants=3.0)
    dec_warm, _ = decode_observation(obs_warm, idx, step_count=2)
    exo_warm = step_forecaster(2, dec_warm, t_warm, w_state, occ_state, idx, cfg)
    mpc_warm = planner.solve(2, dec_warm, t_warm, t_warm, np.zeros(4), rc, geom, exo_warm, idx, admm_state)
    plant_cool = invert_plant(
        dec=dec_warm, t_air_hat=t_warm, exo=exo_warm, mpc_plan=mpc_warm,
        admm_r_shift=admm_state.r_shift, ahu_max_flows=np.array([20.0]),
        ahu_fsm=ahu_fsm, hws_fsm=hws_fsm, idx=idx, cfg=cfg,
    )
    assert plant_cool.hws_run == 0
    assert abs(plant_cool.hws_water_sp_k - 310.0) < 1e-6
    assert abs(native_to_norm(plant_cool.hws_water_sp_k, idx.hws_temp_range) - (-1.0)) < 1e-6
    assert abs(norm_to_native(-1.0, idx.hws_temp_range) - 310.0) < 1e-6


def test_8641_steps_nan_sanitization_and_policy_agent_protocol() -> None:
    meta, spec = _make_synthetic_env_meta(k_ahus=2, v_zones=10)
    policy = PGAEMPCPolicy(meta, spec)
    transfer = TransferPolicy(meta, spec)
    assert transfer.name == "transfer"

    base_temps = np.full(10, 294.5)
    for step in range(8641):
        minute_tot = (step * 5) % 1440
        hour = minute_tot // 60
        minute = minute_tot % 60
        wd = ((step * 5) // 1440) % 7
        comf = (wd < 5) and (6 <= hour < 19)
        obs = _build_obs(
            meta, base_temps, t_out_k=285.0 + 5.0 * np.sin(2.0 * np.pi * step / 288.0),
            t_water_k=320.0, hour=hour, minute=minute, weekday=wd,
            comfort_now=comf, comfort_soon=comf, num_occupants=5.0 if comf else 0.0,
        )
        if step in (1, 17, 500, 8640):
            obs[0] = np.nan
            obs[1] = np.inf
            obs[2] = -np.inf
        act = policy.get_action(obs)
        assert find_non_action(act) is None
        c = act["continuous_action"]
        d = act["discrete_action"]
        assert c.dtype == np.float32 and c.shape == (meta["n_continuous_action"],)
        assert np.all((c >= -1.0) & (c <= 1.0))
        assert d.dtype == np.int32 and d.shape == (meta["n_discrete_action"],)
        assert np.all((d == 0) | (d == 1))

    # Multi-scenario isolation via Kaggle PolicyAgent(SubmissionPolicy)
    agent = PolicyAgent(SubmissionPolicy)
    for k_ahus, v_zones in ((2, 10), (4, 25)):
        m_s, sp_s = _make_synthetic_env_meta(k_ahus=k_ahus, v_zones=v_zones)
        obs_init = _build_obs(m_s, np.full(v_zones, 293.0))
        act_first = agent.choose_action(sp_s, obs_init, info={BUILDING_META_DATA: m_s})
        assert find_non_action(act_first) is None
        assert act_first["continuous_action"].shape == (m_s["n_continuous_action"],)
        assert act_first["discrete_action"].shape == (m_s["n_discrete_action"],)
        for t in range(1, 5):
            obs_t = _build_obs(m_s, np.full(v_zones, 293.0 + 0.1 * t), minute=5 * t)
            act_t = agent.choose_action(sp_s, obs_t, info={})
            assert find_non_action(act_t) is None


if __name__ == "__main__":
    test_index_maps_and_decoding()
    test_geometry_real_and_fallback()
    test_observer_and_rls_coldstart_and_invariance()
    test_forecaster_midnight_and_holiday_traps()
    test_prox_operators_kkt_and_continuity()
    test_economizer_hydronic_and_boiler_guard()
    test_8641_steps_nan_sanitization_and_policy_agent_protocol()
    print("ALL UNIT & PROTOCOL TESTS PASSED!")
