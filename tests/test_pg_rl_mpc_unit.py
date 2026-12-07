"""Comprehensive unit tests for smart_buildings.baselines.pg_rl_mpc (SPEC.MD §5.2)."""

from __future__ import annotations

import ast
import math
import os
import sys
import time
import unittest
from pathlib import Path

import numpy as np
from gymnasium import spaces

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from smart_buildings.baselines.pg_rl_mpc import PGRLMPCPolicy, RLMPCConfig
from smart_buildings.baselines.pg_rl_mpc.forecaster_ml import (
    ZLPForecaster,
    init_occupancy_bayes_state,
    init_weather_ml_state,
    step_forecaster_ml,
)
from smart_buildings.baselines.pg_rl_mpc.geometry_gnn import (
    GeoParamNet,
    extract_geometry_v2,
    init_rc_params_3node,
)
from smart_buildings.baselines.pg_rl_mpc.mapping import build_index_maps, decode_observation
from smart_buildings.baselines.pg_rl_mpc.plant_shield import (
    apply_reachable_dcbf,
    compute_reachable_tube,
    compute_reachable_tube_blocks,
    invert_plant_and_diff_hydronic,
    solve_diff_hydronic,
)
from smart_buildings.baselines.pg_rl_mpc.policy import encode_action_safe
from smart_buildings.baselines.pg_rl_mpc.rl_value_mpc import (
    MoveBlocked3NodeADMMPlanner,
    PIVGMPCAgent,
    _huber_hinge_deriv_signed,
    kkt_prox_z_8segment,
)
from smart_buildings.baselines.pg_rl_mpc.types import (
    AHU_MAX_FLOW_M3S,
    WATER_TEMP_MIN_K,
    ADMMState3Node,
    AHUFSMState,
    HWSFSMState,
    MPCPlan3Node,
    PlantDecision,
    ResidualActionBundle,
    RLCacheState,
    TerminalValueParams,
)
from smart_buildings.baselines.pg_rl_mpc.world_model import (
    ResDynNet,
    build_lti_block_ops,
    compute_3node_schur,
    evaluate_lti_blas,
    init_world_model_state,
    orthogonal_project_tikhonov,
    propagate_3node_step,
    step_world_model,
)


def _make_synthetic_meta(
    k_ahus: int = 3,
    v_zones: int = 15,
    shuffle_ascii: bool = True,
    floor_plan: np.ndarray | None = None,
    zone_map: np.ndarray | None = None,
) -> tuple[dict, spaces.Dict]:
    ahu_ids = [f"ahu_{i}" for i in range(1, k_ahus + 1)]
    room_names = [f"room_{z}" for z in range(1, v_zones + 1)]
    ahu_zone_assignments = {ahu_id: [] for ahu_id in ahu_ids}
    for idx_z, rname in enumerate(room_names):
        ahu_zone_assignments[ahu_ids[idx_z % k_ahus]].append(rname)

    vav_names = [f"VAV_{z}" for z in range(1, v_zones + 1)]
    vav_iter = sorted(vav_names) if shuffle_ascii else list(vav_names)

    obs_names: list[str] = []
    for vav in vav_iter:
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
                f"ahs_{ahu}_supply_air_static_pressure_sensor",
                f"ahs_{ahu}_recirculation_percentage_command",
                f"ahs_{ahu}_supervisor_run_command",
            ]
        )
    obs_names.extend(
        [
            "hws_supply_water_temperature_sensor",
            "hws_differential_pressure_sensor",
            "hws_run_status",
            "hod_sin_000",
            "hod_cos_000",
            "dow_sin_000",
            "dow_cos_000",
            "comfort_mode_now",
            "comfort_mode_soon",
            "num_occupants",
        ]
    )

    # Action layout: 3*K AHU + 2 HWS + 2*V VAV
    temp_indices = [3 * i for i in range(k_ahus)]
    pressure_indices = [3 * i + 1 for i in range(k_ahus)] + [3 * k_ahus + 1]
    recirc_indices = [3 * i + 2 for i in range(k_ahus)]
    water_indices = [3 * k_ahus]
    zone_action_indices = {}
    base_z = 3 * k_ahus + 2
    for z_idx, vav in enumerate(vav_iter):
        zone_action_indices[vav] = {
            "supply_air_damper_percentage_command": base_z + 2 * z_idx,
            "reheat_valve_percentage_command": base_z + 2 * z_idx + 1,
        }
    n_cont = base_z + 2 * v_zones
    n_disc = k_ahus + 1

    obs_norm = {
        "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
        "supply_air_damper_percentage_command": {"sample_mean": 0.5, "sample_std": 0.5},
        "reheat_valve_percentage_command": {"sample_mean": 0.5, "sample_std": 0.5},
        "run_status": {"sample_mean": 0.5, "sample_std": 0.5},
    }
    act_norm = {
        "supply_water_temperature_setpoint": {"min_native_value": 310.0, "max_native_value": 350.0},
        "differential_pressure_setpoint": {"min_native_value": 0.0, "max_native_value": 20.0},
        "supply_air_damper_percentage_command": {"min_native_value": 0.0, "max_native_value": 1.0},
        "reheat_valve_percentage_command": {"min_native_value": 0.0, "max_native_value": 1.0},
    }
    for ahu in ahu_ids:
        act_norm[f"{ahu}_supply_air_temperature_setpoint"] = {"min_native_value": 285.0, "max_native_value": 305.0}
        act_norm[f"{ahu}_supply_air_static_pressure_setpoint"] = {"min_native_value": 0.0, "max_native_value": 2000.0}
        act_norm[f"{ahu}_recirculation_percentage_command"] = {"min_native_value": 0.0, "max_native_value": 1.0}

    meta = {
        "observation_field_names": obs_names,
        "observation_normalization_metadata": obs_norm,
        "action_normalization_metadata": act_norm,
        "ahu_zone_assignments": ahu_zone_assignments,
        "temp_indices": temp_indices,
        "pressure_indices": pressure_indices,
        "recirculation_indices": recirc_indices,
        "water_indices": water_indices,
        "zone_action_indices": zone_action_indices,
        "n_discrete_action": n_disc,
        "n_continuous_action": n_cont,
        "morning_start_hour": 6,
        "evening_start_hour": 19,
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (289.0, 298.0),
        "floor_plan": floor_plan,
        "zone_map": zone_map,
        "num_floors": 1,
    }
    action_spec = spaces.Dict(
        {
            "discrete_action": spaces.MultiBinary(n_disc),
            "continuous_action": spaces.Box(low=-1.0, high=1.0, shape=(n_cont,), dtype=np.float32),
        }
    )
    return meta, action_spec


def _make_obs(
    meta: dict,
    zone_temps_k: np.ndarray | float = 295.0,
    t_out_k: float = 290.0,
    t_water_k: float = 325.0,
    hour: int = 9,
    minute: int = 0,
    weekday: int = 1,
    comfort_now: bool = True,
    comfort_soon: bool = True,
    num_occupants: float = 10.0,
    corrupt_setpoints: bool = False,
) -> np.ndarray:
    names = meta["observation_field_names"]
    obs = np.zeros(len(names), dtype=np.float32)
    fidx = {n: i for i, n in enumerate(names)}

    v_cnt = sum(1 for n in names if n.endswith("_zone_air_temperature_sensor"))
    if np.ndim(zone_temps_k) == 0:
        zt = np.full(v_cnt, float(zone_temps_k), dtype=np.float64)
    else:
        zt = np.asarray(zone_temps_k, dtype=np.float64)

    for z in range(1, v_cnt + 1):
        vav = f"VAV_{z}"
        obs[fidx[f"{vav}_zone_air_temperature_sensor"]] = (zt[z - 1] - 295.0) / 5.0
        if corrupt_setpoints:
            obs[fidx[f"{vav}_zone_air_heating_temperature_setpoint_sensor"]] = np.nan
            obs[fidx[f"{vav}_zone_air_cooling_temperature_setpoint_sensor"]] = 1.0e9
        else:
            obs[fidx[f"{vav}_zone_air_heating_temperature_setpoint_sensor"]] = 0.0
            obs[fidx[f"{vav}_zone_air_cooling_temperature_setpoint_sensor"]] = 0.0
        obs[fidx[f"{vav}_supply_air_damper_percentage_command"]] = -0.8
        obs[fidx[f"{vav}_reheat_valve_percentage_command"]] = -1.0
        obs[fidx[f"{vav}_supply_air_flowrate_setpoint"]] = 2.0

    for n in names:
        if n.endswith("_outside_air_temperature_sensor"):
            obs[fidx[n]] = float(t_out_k)
        elif n.endswith("_supply_air_flowrate_sensor"):
            obs[fidx[n]] = 0.0
        elif n.endswith("_supply_air_static_pressure_sensor"):
            obs[fidx[n]] = 0.0
        elif n.endswith("_recirculation_percentage_command"):
            obs[fidx[n]] = 0.7
        elif n.endswith("_supervisor_run_command"):
            obs[fidx[n]] = 0.0

    obs[fidx["hws_supply_water_temperature_sensor"]] = float(t_water_k)
    obs[fidx["hws_differential_pressure_sensor"]] = 0.0
    obs[fidx["hws_run_status"]] = -1.0

    sec = (hour * 60 + minute) * 60.0
    th_hod = 2.0 * math.pi * sec / 86400.0
    th_dow = 2.0 * math.pi * (weekday / 7.0)
    obs[fidx["hod_sin_000"]] = math.sin(th_hod)
    obs[fidx["hod_cos_000"]] = math.cos(th_hod)
    obs[fidx["dow_sin_000"]] = math.sin(th_dow)
    obs[fidx["dow_cos_000"]] = math.cos(th_dow)
    obs[fidx["comfort_mode_now"]] = 1.0 if comfort_now else 0.0
    obs[fidx["comfort_mode_soon"]] = 1.0 if comfort_soon else 0.0
    obs[fidx["num_occupants"]] = float(num_occupants)
    return obs


def _make_synthetic_rl_weights(seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def _w(shape: tuple[int, ...], scale: float = 0.1) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    w: dict[str, np.ndarray] = {
        "meta/version": np.array(1, dtype=np.int32),
        "meta/has_wm": np.array(1, dtype=np.int32),
        "meta/has_fc": np.array(1, dtype=np.int32),
        "meta/has_rl": np.array(1, dtype=np.int32),
        "meta/ood_mean_16": np.zeros(16, dtype=np.float32),
        "meta/ood_prec_16": np.eye(16, dtype=np.float32),
        "meta/tau_ens": np.array(0.50, dtype=np.float32),
        "meta/s_ens": np.array(0.35, dtype=np.float32),
        "rl/x_rl_mean": np.zeros(14, dtype=np.float32),
        "rl/x_rl_std": np.ones(14, dtype=np.float32),
        "rl/x_ahu_mean": np.zeros(8, dtype=np.float32),
        "rl/x_ahu_std": np.ones(8, dtype=np.float32),
        "rl/x_glob_mean": np.zeros(20, dtype=np.float32),
        "rl/x_glob_std": np.ones(20, dtype=np.float32),
        "rl/w_zh": _w((32, 32)),
        "rl/w_ze": _w((16, 32)),
        "rl/w_zx": _w((14, 32)),
        "rl/b_z": np.zeros(32, dtype=np.float32),
        "rl/ahu_pool_q": _w((32,)),
        "rl/ahu_w1": _w((136, 64)),
        "rl/ahu_b1": np.zeros(64, dtype=np.float32),
        "rl/ahu_w2": _w((64, 32)),
        "rl/ahu_b2": np.zeros(32, dtype=np.float32),
        "rl/ahu_ln_g": np.ones(32, dtype=np.float32),
        "rl/ahu_ln_b": np.zeros(32, dtype=np.float32),
        "rl/bldg_sa_wq": _w((32, 32)),
        "rl/bldg_sa_bq": np.zeros(32, dtype=np.float32),
        "rl/bldg_sa_wk": _w((32, 32)),
        "rl/bldg_sa_bk": np.zeros(32, dtype=np.float32),
        "rl/bldg_sa_wv": _w((32, 32)),
        "rl/bldg_sa_bv": np.zeros(32, dtype=np.float32),
        "rl/bldg_sa_wo": _w((32, 32)),
        "rl/bldg_sa_bo": np.zeros(32, dtype=np.float32),
        "rl/bldg_sa_ln_g": np.ones(32, dtype=np.float32),
        "rl/bldg_sa_ln_b": np.zeros(32, dtype=np.float32),
        "rl/bldg_pma_seeds": _w((2, 32)),
        "rl/bldg_pma_wk": _w((32, 32)),
        "rl/bldg_pma_bk": np.zeros(32, dtype=np.float32),
        "rl/bldg_pma_wv": _w((32, 32)),
        "rl/bldg_pma_bv": np.zeros(32, dtype=np.float32),
        "rl/bldg_pma_wo": _w((32, 32)),
        "rl/bldg_pma_bo": np.zeros(32, dtype=np.float32),
        "rl/bldg_w1": _w((84, 64)),
        "rl/bldg_b1": np.zeros(64, dtype=np.float32),
        "rl/bldg_w2": _w((64, 48)),
        "rl/bldg_b2": np.zeros(48, dtype=np.float32),
        "rl/bldg_ln_g": np.ones(48, dtype=np.float32),
        "rl/bldg_ln_b": np.zeros(48, dtype=np.float32),
    }
    for m in range(3):
        w[f"rl/h{m}_zone_w1"] = _w((112, 32))
        w[f"rl/h{m}_zone_b1"] = np.zeros(32, dtype=np.float32)
        w[f"rl/h{m}_zone_w2"] = _w((32, 8), scale=0.2)
        w[f"rl/h{m}_zone_b2"] = np.full(8, 0.1, dtype=np.float32)
        w[f"rl/h{m}_ahu_w1"] = _w((80, 32))
        w[f"rl/h{m}_ahu_b1"] = np.zeros(32, dtype=np.float32)
        w[f"rl/h{m}_ahu_w2"] = _w((32, 3), scale=0.2)
        w[f"rl/h{m}_ahu_b2"] = np.full(3, 0.1, dtype=np.float32)
        w[f"rl/h{m}_glob_w1"] = _w((48, 32))
        w[f"rl/h{m}_glob_b1"] = np.zeros(32, dtype=np.float32)
        w[f"rl/h{m}_glob_w2"] = _w((32, 10), scale=0.2)
        w[f"rl/h{m}_glob_b2"] = np.full(10, 0.1, dtype=np.float32)
    return w


class TestPGRLMPCUnit(unittest.TestCase):
    """Unit test suite verifying all mathematical, physical, and safety invariants of PG-RL-MPC."""

    def test_1_isolation_and_no_setpoint_sensor_read(self) -> None:
        pkg_dir = _REPO_ROOT / "smart_buildings" / "baselines" / "pg_rl_mpc"
        forbidden_roots = ("torch", "onnxruntime")
        for py_file in sorted(pkg_dir.glob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in forbidden_roots:
                            self.assertFalse(
                                alias.name == bad or alias.name.startswith(bad + "."),
                                f"Forbidden import {alias.name} in {py_file.name}",
                            )
                        self.assertFalse(
                            alias.name.startswith("smart_buildings.smart_control"),
                            f"Forbidden smart_control import in {py_file.name}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for bad in forbidden_roots:
                        self.assertFalse(
                            mod == bad or mod.startswith(bad + "."),
                            f"Forbidden from-import {mod} in {py_file.name}",
                        )
                    self.assertFalse(
                        mod.startswith("smart_buildings.smart_control"),
                        f"Forbidden smart_control from-import in {py_file.name}",
                    )
            self.assertNotIn(
                "zone_air_heating_temperature_setpoint_sensor",
                src,
                f"Setpoint sensor string found in {py_file.name}",
            )
            self.assertNotIn(
                "zone_air_cooling_temperature_setpoint_sensor",
                src,
                f"Setpoint sensor string found in {py_file.name}",
            )

        # Verify corrupting setpoint sensors in obs has zero effect
        meta, spec = _make_synthetic_meta(k_ahus=2, v_zones=12)
        pol_clean = PGRLMPCPolicy(meta, spec)
        pol_corrupt = PGRLMPCPolicy(meta, spec)
        obs_clean = _make_obs(meta, corrupt_setpoints=False)
        obs_corrupt = _make_obs(meta, corrupt_setpoints=True)
        act_clean = pol_clean.get_action(obs_clean)
        act_corrupt = pol_corrupt.get_action(obs_corrupt)
        np.testing.assert_allclose(act_clean["continuous_action"], act_corrupt["continuous_action"], atol=0.0)
        np.testing.assert_array_equal(act_clean["discrete_action"], act_corrupt["discrete_action"])

    def test_2_geo_extract_v2_synthetic_real_and_fallback(self) -> None:
        # Synthetic 2-room floor plan with exterior air (2), exterior wall (1), 2 rooms (0), 1 wall + door
        h, w = 24, 43
        fp = np.full((h, w), 2, dtype=np.int32)
        zm = np.full((h, w), 2, dtype=np.int32)
        fp[1:-1, 1:-1] = 1
        zm[1:-1, 1:-1] = 1
        fp[2:-2, 2:21] = 0
        zm[2:-2, 2:21] = 0
        fp[2:-2, 22:-2] = 0
        zm[2:-2, 22:-2] = 0
        # Door between rooms at col 21
        fp[10:14, 21] = 0
        zm[10:14, 21] = 1

        geom = extract_geometry_v2(fp, zm, np.array([1, 2], dtype=np.int32))
        self.assertTrue(geom.used_floor_plan)
        self.assertEqual(geom.g_z.shape, (2, 18))
        self.assertEqual(geom.e_raw.shape, (2, 6))
        self.assertTrue(np.all(geom.n_ext_aug > 0.0))
        np.testing.assert_allclose(geom.n_ext_aug + geom.n_mass, geom.n_tot, atol=1e-9)
        self.assertGreater(geom.l_door_mat[0, 1], 0.0)
        self.assertGreater(geom.l_int_wall_mat[0, 1], 0.0)
        np.testing.assert_allclose(geom.boundary_exposure, geom.g_z[:, [1, 5, 2, 15]], atol=1e-7)

        # Real building_train_1 floor_plan & zone_map
        b1_dir = _REPO_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
        fp_path = b1_dir / "floor_plan.npy"
        zm_path = b1_dir / "zone_map.npy"
        if fp_path.is_file() and zm_path.is_file():
            fp_real = np.load(fp_path)
            zm_real = np.load(zm_path)
            from scipy import ndimage

            _, n_rooms = ndimage.label(zm_real == 0, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
            geom_real = extract_geometry_v2(fp_real, zm_real, np.arange(1, n_rooms + 1, dtype=np.int32))
            self.assertTrue(geom_real.used_floor_plan)
            frac_removed_total = float(np.sum(geom_real.n_ext_aug) / np.sum(geom_real.n_tot))
            frac_removed_per_zone = geom_real.n_ext_aug / geom_real.n_tot
            self.assertGreater(frac_removed_total, 0.03)
            self.assertGreater(float(np.max(frac_removed_per_zone)), 0.11)
            self.assertLess(float(np.max(frac_removed_per_zone)), 0.35)
            self.assertEqual(geom_real.g_z.shape, (n_rooms, 18))
            self.assertTrue(np.all(np.isfinite(geom_real.g_z)))

        # Fallback when floor_plan is None
        geom_fb = extract_geometry_v2(None, None, np.arange(1, 5, dtype=np.int32))
        self.assertFalse(geom_fb.used_floor_plan)
        np.testing.assert_allclose(geom_fb.n_tot, 3000.0)
        np.testing.assert_allclose(geom_fb.n_ext_aug, 100.0)
        np.testing.assert_allclose(geom_fb.n_mass, 2900.0)
        rc_fb = init_rc_params_3node(geom_fb, GeoParamNet(None))
        np.testing.assert_allclose(rc_fb.psi_ca, 1.0)
        np.testing.assert_allclose(rc_fb.eta_w, 0.50)
        np.testing.assert_allclose(rc_fb.e_stat, 0.0)

    def test_3_3node_spd_and_2node_degeneration(self) -> None:
        # 3 rooms: room 0 & 2 exterior, room 1 completely interior (N_ext_aug = 0)
        h, w = 24, 64
        fp = np.full((h, w), 2, dtype=np.int32)
        zm = np.full((h, w), 2, dtype=np.int32)
        fp[1:-1, 1:-1] = 1
        zm[1:-1, 1:-1] = 1
        # Room 1 (left), Room 2 (center, surrounded by walls inside), Room 3 (right)
        fp[2:-2, 2:20] = 0
        zm[2:-2, 2:20] = 0
        fp[6:-6, 21:43] = 0
        zm[6:-6, 21:43] = 0
        fp[2:-2, 44:-2] = 0
        zm[2:-2, 44:-2] = 0

        geom = extract_geometry_v2(fp, zm, np.array([1, 2, 3], dtype=np.int32))
        self.assertTrue(geom.used_floor_plan)
        # Row-major label order: Room 1 (top-left)=0, Room 3 (top-right)=1, Room 2 (interior)=2
        int_idx = 2
        self.assertEqual(float(geom.n_ext_aug[int_idx]), 0.0)
        rc = init_rc_params_3node(geom)
        d_z0, m_coup, w_mem, w_amb, _, alpha_w, beta_w, gamma_w, has_ext = compute_3node_schur(rc)

        # SPD check on A = diag(d_z0) - g_int
        a_mat = -rc.g_int.copy()
        np.fill_diagonal(a_mat, d_z0)
        eigvals = np.linalg.eigvalsh(a_mat)
        self.assertTrue(np.all(eigvals > 0.0))

        # Exact 2-Node degeneration on interior zone
        self.assertFalse(bool(has_ext[int_idx]))
        self.assertEqual(float(alpha_w[int_idx]), 0.0)
        self.assertEqual(float(beta_w[int_idx]), 0.0)
        self.assertEqual(float(gamma_w[int_idx]), 0.0)
        self.assertEqual(float(w_mem[int_idx]), 0.0)
        self.assertAlmostEqual(
            float(d_z0[int_idx]),
            float(rc.c_eff[int_idx] / 300.0 + m_coup[int_idx] + np.sum(rc.g_int[int_idx, :])),
            places=10,
        )

    def test_4_lti_block_ops_matches_direct_84step_rollout(self) -> None:
        rng = np.random.default_rng(42)
        cfg = RLMPCConfig()
        v_zones = 6
        geom = extract_geometry_v2(None, None, np.arange(1, v_zones + 1, dtype=np.int32))
        rc = init_rc_params_3node(geom)
        # Vary zone params slightly
        rc.c_w = rc.c_w * rng.uniform(0.6, 1.5, size=v_zones)
        rc.g_ext = rc.g_ext * rng.uniform(0.7, 1.4, size=v_zones)
        rc.g_w_in = rc.g_ext / rc.eta_w
        rc.g_w_out = rc.g_ext / (1.0 - rc.eta_w)
        ops = build_lti_block_ops(rc, cfg)

        x0 = rng.uniform(288.0, 298.0, size=(v_zones, 3))
        q_exo = rng.uniform(-500.0, 1500.0, size=(v_zones, cfg.horizon_steps))
        t_out_eff = rng.uniform(270.0, 305.0, size=(cfg.horizon_steps,))
        u_blk = rng.uniform(-2000.0, 2000.0, size=(v_zones, len(cfg.block_sizes)))

        # Direct 84-step rollout
        u_steps = np.repeat(u_blk, np.asarray(cfg.block_sizes, dtype=np.int32), axis=1)
        x_cur = x0.copy()
        t_air_traj = np.empty((v_zones, cfg.horizon_steps), dtype=np.float64)
        for t in range(cfg.horizon_steps):
            x_cur = (
                np.einsum("vij,vj->vi", ops.M_mat_3, x_cur)
                + ops.g_u_3 * (q_exo[:, t] + u_steps[:, t])[:, None]
                + ops.g_out_3 * t_out_eff[t]
            )
            t_air_traj[:, t] = x_cur[:, 0]
        t_m_end_direct = x_cur[:, 1]

        # Block means from direct rollout
        edges = np.concatenate(([0], np.cumsum(cfg.block_sizes)))
        t_blk_direct = np.column_stack(
            [np.mean(t_air_traj[:, edges[b] : edges[b + 1]], axis=1) for b in range(len(cfg.block_sizes))]
        )

        # BLAS H_cum evaluation
        t_free_blk, t_free_next, t_m_free_end = evaluate_lti_blas(x0, q_exo, t_out_eff, ops)
        t_blk_blas = t_free_blk + np.matmul(ops.S_blk, u_blk[:, :, None])[:, :, 0]
        t_m_end_blas = t_m_free_end + np.einsum("vb,vb->v", ops.s_m_end, u_blk)
        t_next_blas = t_free_next + ops.g_u_3[:, 0] * u_steps[:, 0]

        self.assertLess(float(np.max(np.abs(t_blk_blas - t_blk_direct))), 1e-10)
        self.assertLess(float(np.max(np.abs(t_next_blas - t_air_traj[:, 0]))), 1e-10)
        self.assertLess(float(np.max(np.abs(t_m_end_blas - t_m_end_direct))), 1e-10)

    def test_5_kkt_prox_8segment_all_regimes(self) -> None:
        rng = np.random.default_rng(123)
        n = 200
        l_b = rng.uniform(292.0, 295.0, size=n)
        u_b = l_b + rng.uniform(0.5, 4.0, size=n)
        # 4 regimes: T_ref < L-w_r, T_ref in [L,U], T_ref > U+w_r, degenerate L==U==T_ref
        t_ref = np.empty(n, dtype=np.float64)
        t_ref[:50] = l_b[:50] - 7.5
        t_ref[50:100] = 0.5 * (l_b[50:100] + u_b[50:100])
        t_ref[100:150] = u_b[100:150] + 7.5
        u_b[150:] = l_b[150:]
        t_ref[150:] = l_b[150:]

        v_z = rng.uniform(280.0, 310.0, size=n)
        alpha = rng.uniform(0.0, 2.0, size=n)
        gp = rng.uniform(0.0, 1.5, size=n)
        gn = rng.uniform(0.0, 1.5, size=n)
        beta = rng.uniform(-1.0, 1.0, size=n)
        rho = 0.35

        z_star = kkt_prox_z_8segment(
            v_z=v_z,
            alpha_comf=alpha,
            l_bound=l_b,
            u_bound=u_b,
            rho_admm=rho,
            gamma_pos=gp,
            gamma_neg=gn,
            beta_air=beta,
            t_ref=t_ref,
            huber_delta_k=0.05,
            w_ref=5.0,
        )

        # Verify exact KKT optimality condition: rho*(z* - v) + g(z*) == 0
        sh_p, _ = _huber_hinge_deriv_signed(z_star, l_b, u_b, 0.05, 5.0)
        phi_p = np.where(z_star > t_ref, gp * (z_star - t_ref), -gn * (t_ref - z_star)) + beta
        kkt_res = np.abs(rho * (z_star - v_z) + alpha * sh_p + phi_p)
        self.assertLess(float(np.max(kkt_res)), 1e-12)

    def test_6_world_model_1step_lag_rls_docc_and_tikhonov(self) -> None:
        meta, spec = _make_synthetic_meta(k_ahus=2, v_zones=10)
        idx = build_index_maps(meta, spec)
        cfg = RLMPCConfig()
        geom = extract_geometry_v2(None, None, idx.room_nums)
        rc = init_rc_params_3node(geom)
        dyn_net = ResDynNet(None)

        obs0 = _make_obs(meta, zone_temps_k=294.0, t_out_k=280.0, num_occupants=0.0)
        dec0, _ = decode_observation(obs0, idx, step_count=0)
        wm = init_world_model_state(
            dec0.zone_temps_k,
            dec0.t_out_mean_k,
            dec0.sec_of_day,
            rc,
            geom,
            idx,
            np.full(idx.K, AHU_MAX_FLOW_M3S),
            dyn_net=dyn_net,
            cfg=cfg,
        )
        self.assertEqual(wm.rls_updates, 0)
        self.assertEqual(wm.nl_updates, 0)
        np.testing.assert_allclose(wm.gamma_trust_wm, 0.0)

        dummy_plant = PlantDecision(
            ahu_run=np.ones(idx.K, dtype=np.int32),
            ahu_t_sp_k=np.full(idx.K, 290.0),
            ahu_p_st_pa=np.full(idx.K, 800.0),
            ahu_recirc=np.full(idx.K, 0.7),
            zone_damper=np.full(idx.V, 0.4),
            zone_reheat_req_w=np.full(idx.V, 500.0),
            zone_t_sup_k=np.full(idx.V, 290.0),
            zone_c_air=np.full(idx.V, 300.0),
            hws_run=1,
            hws_dp_bar=2.0,
            hws_water_sp_k=330.0,
            zone_reheat_valve=np.full(idx.V, 0.5),
            t_aim_safe_k=np.full(idx.V, 295.0),
            r_heat_max_k=np.full(idx.V, 0.5),
            r_cool_max_k=np.full(idx.V, 0.5),
            l_reach_k=np.full(idx.V, 290.0),
            u_reach_k=np.full(idx.V, 299.0),
        )

        # k = 1: obs_1 still reports T(t_0) -> must skip Kalman, RLS, NL
        obs1 = _make_obs(meta, zone_temps_k=294.0, t_out_k=280.0, num_occupants=0.0)
        dec1, _ = decode_observation(obs1, idx, step_count=1)
        step_world_model(1, dec1, dummy_plant, 280.0, 325.0, True, idx, rc, geom, wm, dyn_net, cfg, m_occ_hat=1.5)
        self.assertEqual(wm.rls_updates, 0)
        self.assertEqual(wm.nl_updates, 0)
        np.testing.assert_allclose(wm.gamma_trust_wm, 0.0)
        np.testing.assert_allclose(wm.d_occ, 0.0)

        # k = 2 with partial occupancy (5 of 10): unlocks RLS and zero-sum d_occ
        zt_2 = np.linspace(293.0, 296.0, idx.V)
        obs2 = _make_obs(meta, zone_temps_k=zt_2, t_out_k=280.0, num_occupants=5.0)
        dec2, _ = decode_observation(obs2, idx, step_count=2)
        wm.pending.flux.n_occ_tot = 5.0
        step_world_model(2, dec2, dummy_plant, 280.0, 325.0, True, idx, rc, geom, wm, dyn_net, cfg, m_occ_hat=1.5)
        self.assertGreaterEqual(wm.rls_updates, 1)
        self.assertLess(abs(float(np.sum(wm.d_occ))), 1e-9)

        # k = 3 with N_occ == 0: d_occ must clear immediately to 0
        obs3 = _make_obs(meta, zone_temps_k=zt_2, t_out_k=280.0, num_occupants=0.0)
        dec3, _ = decode_observation(obs3, idx, step_count=3)
        step_world_model(3, dec3, dummy_plant, 280.0, 325.0, True, idx, rc, geom, wm, dyn_net, cfg, m_occ_hat=1.5)
        np.testing.assert_allclose(wm.d_occ, 0.0, atol=1e-12)

        # Tikhonov projection rank-loss safety when column 4 (g_int) is identically 0
        rng = np.random.default_rng(9)
        phi_rank_def = rng.standard_normal((12, 5))
        phi_rank_def[:, 4] = 0.0
        vec = rng.standard_normal(12)
        proj = orthogonal_project_tikhonov(vec, phi_rank_def, eps=1e-3)
        self.assertTrue(np.all(np.isfinite(proj)))
        # Active columns nearly orthogonal to proj (up to ridge eps=1e-3)
        for c in range(4):
            cos_sim = abs(float(np.dot(proj, phi_rank_def[:, c]))) / (
                np.linalg.norm(proj) * np.linalg.norm(phi_rank_def[:, c]) + 1e-12
            )
            self.assertLess(cos_sim, 1e-2)

    def test_7_forecaster_zlp_aci_holiday_and_binomial_m_occ(self) -> None:
        meta, spec = _make_synthetic_meta(k_ahus=2, v_zones=10)
        idx = build_index_maps(meta, spec)
        cfg = RLMPCConfig()
        geom = extract_geometry_v2(None, None, idx.room_nums)
        rc = init_rc_params_3node(geom)
        ops = build_lti_block_ops(rc, cfg)
        t_air = np.full(idx.V, 295.0)
        sig_t = np.full(idx.V, 0.1)

        # Test ZLPForecaster with synthetic weights for strict q10 <= q50 <= q90
        rng = np.random.default_rng(11)
        fc_w = {
            "fc/in_mean": np.zeros(30, dtype=np.float32),
            "fc/in_std": np.ones(30, dtype=np.float32),
            "fc/w1": (rng.standard_normal((30, 64)) * 0.2).astype(np.float32),
            "fc/b1": np.zeros(64, dtype=np.float32),
            "fc/w2": (rng.standard_normal((64, 64)) * 0.2).astype(np.float32),
            "fc/b2": np.zeros(64, dtype=np.float32),
            "fc/w_out": (rng.standard_normal((64, 36)) * 0.5).astype(np.float32),
            "fc/b_out": np.zeros(36, dtype=np.float32),
            "fc/cqr_q_lo": np.full(12, 0.2, dtype=np.float32),
            "fc/cqr_q_hi": np.full(12, 0.2, dtype=np.float32),
        }
        zlp = ZLPForecaster(fc_w)
        ws = init_weather_ml_state(290.0)
        os_hol = init_occupancy_bayes_state()

        # Run 30 steps with a sudden weather shock and 0 occupants during weekday morning -> ACI widens + Holiday triggers
        alpha0 = ws.aci_alphas[0]
        fc_last = None
        for k in range(30):
            t_out_k = 290.0 if k < 5 else 290.0 + 12.0 * ((k % 2) * 2 - 1)
            tot_min = 7 * 60 + 5 * k
            obs_k = _make_obs(
                meta,
                t_out_k=t_out_k,
                hour=tot_min // 60,
                minute=tot_min % 60,
                weekday=1,
                num_occupants=0.0,
            )
            dec_k, _ = decode_observation(obs_k, idx, step_count=k)
            fc_last = step_forecaster_ml(k, dec_k, t_air, sig_t, rc, ops.d_z0_3, ws, os_hol, idx, zlp, cfg)
            self.assertTrue(np.all(fc_last.t_out_q10 <= fc_last.t_out_q50 + 1e-9))
            self.assertTrue(np.all(fc_last.t_out_q50 <= fc_last.t_out_q90 + 1e-9))
        self.assertLess(ws.aci_alphas[0], alpha0)
        assert fc_last is not None
        self.assertTrue(fc_last.occ_holiday_active)

        # Binomial-Transition m_occ = 2 detection when n_occ > V
        os_m2 = init_occupancy_bayes_state()
        ws2 = init_weather_ml_state(290.0)
        for k, n_occ in enumerate((0.0, 2.0, 5.0, 14.0)):
            obs_k = _make_obs(meta, hour=8, minute=5 * k, weekday=2, num_occupants=n_occ)
            dec_k, _ = decode_observation(obs_k, idx, step_count=k)
            fc_m2 = step_forecaster_ml(k, dec_k, t_air, sig_t, rc, ops.d_z0_3, ws2, os_m2, idx, None, cfg)
        self.assertGreater(fc_m2.m_occ_hat, 1.99)

    def test_8_shields_ascii_invariance_and_latency(self) -> None:
        # 1. ASCII invariance: VAV_10 vs VAV_2
        meta, spec = _make_synthetic_meta(k_ahus=2, v_zones=12, shuffle_ascii=True)
        idx = build_index_maps(meta, spec)
        self.assertEqual(idx.vav_ids[:3], ("VAV_1", "VAV_2", "VAV_3"))
        self.assertEqual(idx.vav_ids[9], "VAV_10")
        temps_true = 290.0 + np.arange(12, dtype=np.float64) * 0.5
        obs = _make_obs(meta, zone_temps_k=temps_true)
        dec, _ = decode_observation(obs, idx)
        np.testing.assert_allclose(dec.zone_temps_k, temps_true, atol=1e-4)

        # 2. Shield 1: OOD Mahalanobis gating collapses lambda_trust_global on OOD macro features
        cfg = RLMPCConfig()
        geom = extract_geometry_v2(None, None, idx.room_nums)
        rc = init_rc_params_3node(geom)
        ops = build_lti_block_ops(rc, cfg)
        ws = init_weather_ml_state(290.0)
        occ = init_occupancy_bayes_state()
        wm = init_world_model_state(dec.zone_temps_k, 290.0, dec.sec_of_day, rc, geom, idx, np.full(idx.K, 20.0))
        wm.gamma_trust_wm = np.ones(idx.V, dtype=np.float64)
        fc = step_forecaster_ml(0, dec, wm.t_air, wm.sigma_t, rc, ops.d_z0_3, ws, occ, idx, None, cfg)

        rl_agent = PIVGMPCAgent(_make_synthetic_rl_weights(), cfg)
        cache = RLCacheState()
        r_h, r_c, l_r, u_r = compute_reachable_tube(wm.t_air, wm.t_mass, wm.t_wall, rc, ops, dec, fc, idx, cfg)
        tv_id, ra_id = rl_agent.infer(
            dec, wm, rc, geom, fc, r_h, r_c, l_r, u_r,
            294.0 - wm.t_air, wm.t_air - 297.0, wm.t_air,
            np.zeros(idx.K, dtype=np.int32), np.zeros(idx.K), False, idx, step_count=20, cache=cache,
        )
        self.assertGreater(ra_id.lambda_trust_global, 0.1)
        # Inject extreme OOD macro feature vector directly into gate_with_shield1
        _, ra_ood = rl_agent.gate_with_shield1(
            cache.raw_ens_outputs, np.full(16, 10.0, dtype=np.float32), wm, fc, geom, idx, step_count=20
        )
        self.assertLess(ra_ood.lambda_trust_global, 1e-4)

        # Missing weights fallback -> lambda_trust_global == 0.0
        rl_none = PIVGMPCAgent(None, cfg)
        _, ra_none = rl_none.infer(
            dec, wm, rc, geom, fc, r_h, r_c, l_r, u_r,
            294.0 - wm.t_air, wm.t_air - 297.0, wm.t_air,
            np.zeros(idx.K, dtype=np.int32), np.zeros(idx.K), False, idx, step_count=20, cache=RLCacheState(),
        )
        self.assertEqual(ra_none.lambda_trust_global, 0.0)

        # 3. Shield 2: Reachable DCBF & Night Cold-Air Lock at -38 C (235.15 K)
        t_safe = apply_reachable_dcbf(
            t_aim_nom=np.array([270.0, 315.0]),
            t_air_hat=np.array([290.0, 295.0]),
            l_reach=np.array([288.0, 288.0]),
            u_reach=np.array([299.0, 299.0]),
            gamma_cbf=0.25,
        )
        self.assertGreaterEqual(float(t_safe[0]), 288.0)
        self.assertLessEqual(float(t_safe[1]), 299.0)

        pol = PGRLMPCPolicy(meta, spec)
        obs_cold_night = _make_obs(
            meta,
            zone_temps_k=293.0,
            t_out_k=235.15,  # -38 C
            t_water_k=320.0,
            hour=1,
            minute=0,
            weekday=2,
            comfort_now=False,
            comfort_soon=False,
            num_occupants=0.0,
        )
        act_cold = pol.get_action(obs_cold_night)
        # Night Cold-Air Lock keeps AHUs OFF when safe inside reachable tube
        self.assertTrue(np.all(act_cold["discrete_action"][: idx.K] == 0))
        # Shield 3: reheat valves MUST be -1.0 when AHUs are OFF
        for rz_i in idx.act_zone_reheat_idx:
            self.assertAlmostEqual(float(act_cold["continuous_action"][rz_i]), -1.0, places=5)

        # 4. Boiler Gas Trap Guard -> 310.0 K when no heat needed for 3h
        zero_plan = MPCPlan3Node(
            q_hvac_target_w=np.zeros(idx.V),
            t_aim_next_k=np.full(idx.V, 295.0),
            t_free_next_k=np.full(idx.V, 295.0),
            t_free_h_k=np.full(idx.V, 295.0),
            t_m_free_h_k=np.full(idx.V, 295.0),
            d_z0_stiffness=np.full(idx.V, 500.0),
            u_blocks_w=np.zeros((idx.V, 8)),
            z_blocks_k=np.full((idx.V, 8), 295.0),
            w_risk_blocks=np.zeros((idx.V, 8)),
            l_blocks=np.full((idx.V, 8), 290.0),
            u_lim_blocks=np.full((idx.V, 8), 298.0),
            q_heat_fut_total_w=np.zeros(84),
            q_heat_fut_peak_w=np.zeros(84),
        )
        _, _, tw_sp, _ = solve_diff_hydronic(
            ahu_run=np.zeros(idx.K, dtype=np.int32),
            zone_t_sup=np.full(idx.V, 290.0),
            zone_c_air=np.full(idx.V, 10.0),
            zone_reheat_req_w=np.zeros(idx.V),
            dec=dec,
            fc=fc,
            mpc_plan=zero_plan,
            term_val=tv_id,
            res_act=ra_none,
            hws_fsm=HWSFSMState(),
            idx=idx,
            cfg=cfg,
            t_air_hat=wm.t_air,
            lambda_elec_0=1e-7,
            lambda_gas_0=1e-7,
        )
        self.assertAlmostEqual(tw_sp, WATER_TEMP_MIN_K, places=6)

        # 5. Shield 3: NaN / +-Inf immunity + forced reheat -1.0 when AHU OFF
        obs_bad = obs_cold_night.copy()
        obs_bad[0] = np.nan
        obs_bad[1] = np.inf
        obs_bad[2] = -np.inf
        act_bad = pol.get_action(obs_bad)
        self.assertEqual(act_bad["continuous_action"].dtype, np.float32)
        self.assertEqual(act_bad["discrete_action"].dtype, np.int32)
        self.assertTrue(np.all(np.isfinite(act_bad["continuous_action"])))
        self.assertTrue(np.all(act_bad["continuous_action"] >= -1.0))
        self.assertTrue(np.all(act_bad["continuous_action"] <= 1.0))
        self.assertTrue(np.all(np.isin(act_bad["discrete_action"], [0, 1])))

        # 6. Latency benchmark on V=85, K=9 (faster than or comparable to PG-AEMPC on same CPU)
        from smart_buildings.baselines.pg_aempc import PGAEMPCPolicy

        meta_big, spec_big = _make_synthetic_meta(k_ahus=9, v_zones=85, shuffle_ascii=True)
        obs_big = _make_obs(meta_big, zone_temps_k=294.5, t_out_k=285.0, hour=10, num_occupants=60.0)

        pol_aempc = PGAEMPCPolicy(meta_big, spec_big)
        for _ in range(5):
            pol_aempc.get_action(obs_big)
        n_bench = 40
        t0 = time.perf_counter()
        for _ in range(n_bench):
            pol_aempc.get_action(obs_big)
        aempc_ms = (time.perf_counter() - t0) * 1000.0 / n_bench

        pol_big = PGRLMPCPolicy(meta_big, spec_big)
        for _ in range(5):
            pol_big.get_action(obs_big)
        t0 = time.perf_counter()
        for _ in range(n_bench):
            pol_big.get_action(obs_big)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_bench
        print(f"[Latency V=85, K=9] PG-RL-MPC: {elapsed_ms:.3f} ms/step | PG-AEMPC: {aempc_ms:.3f} ms/step")
        self.assertLess(elapsed_ms, max(20.0, 1.25 * aempc_ms))

    def test_9_lti_partition_of_unity_under_stale_ops(self) -> None:
        """Regression test for Root Cause #1: uniform steady-state preserved (< 1e-12 K) despite rc.theta_glob[4] shift."""
        from smart_buildings.baselines.pg_rl_mpc.world_model import compute_free_response_blas, refresh_rc_derived_3node

        # 2-room floor plan with strong inter-zone coupling
        h, w = 24, 43
        fp = np.full((h, w), 2, dtype=np.int32)
        zm = np.full((h, w), 2, dtype=np.int32)
        fp[1:-1, 1:-1] = 1
        zm[1:-1, 1:-1] = 1
        fp[2:-2, 2:21] = 0
        zm[2:-2, 2:21] = 0
        fp[2:-2, 22:-2] = 0
        zm[2:-2, 22:-2] = 0
        fp[10:14, 21] = 0
        zm[10:14, 21] = 1

        geom = extract_geometry_v2(fp, zm, np.array([1, 2], dtype=np.int32))
        rc = init_rc_params_3node(geom)
        cfg = RLMPCConfig()
        ops = build_lti_block_ops(rc, cfg)

        # Mutate rc.theta_glob[4] (inter-zone conductance) WITHOUT refreshing ops
        rc.theta_glob[4] = 1.45
        refresh_rc_derived_3node(rc)

        # Zero internal/occupancy/disturbance heat; uniform 295.0 K everywhere -> must remain 295.0 K
        from dataclasses import replace

        geom_zero_area = replace(geom, area_m2=np.zeros_like(geom.area_m2))
        t_u = np.full(2, 295.0, dtype=np.float64)
        zeros_2 = np.zeros(2, dtype=np.float64)
        t_out_u = np.full(cfg.horizon_steps, 295.0, dtype=np.float64)
        comf_off = np.zeros(cfg.horizon_steps, dtype=bool)
        occ_zero = np.zeros(cfg.horizon_steps, dtype=np.float64)
        t_free_blk, t_free_next, t_m_free_end = compute_free_response_blas(
            t_air_hat=t_u,
            t_mass_hat=t_u,
            t_wall_hat=t_u,
            d_struct=zeros_2,
            d_occ=zeros_2,
            rc=rc,
            geom=geom_zero_area,
            comfort_active=comf_off,
            n_occ_tot_hat=occ_zero,
            t_out_eff=t_out_u,
            ops=ops,
            block_sizes=np.asarray(cfg.block_sizes, dtype=np.int32),
            d_struct_decay=cfg.d_struct_decay,
            d_occ_decay=cfg.d_occ_decay,
            z_full_prev=None,
        )
        self.assertLess(float(np.max(np.abs(t_free_blk - 295.0))), 1e-12)
        self.assertLess(float(np.max(np.abs(t_free_next - 295.0))), 1e-12)
        self.assertLess(float(np.max(np.abs(t_m_free_end - 295.0))), 1e-12)

    def test_10_one_sided_dcbf_recovery_no_throttle(self) -> None:
        """Regression test for Root Cause #3: one-sided DCBF passes cold/hot recovery unchanged while blocking excursions."""
        l_r = np.array([294.0, 294.0, 294.0, 294.0])
        u_r = np.array([297.0, 297.0, 297.0, 297.0])
        t_air = np.array([291.0, 299.0, 295.5, 295.5])
        t_aim_nom = np.array([294.1, 296.5, 290.0, 301.0])
        t_safe = apply_reachable_dcbf(t_aim_nom, t_air, l_r, u_r, gamma_cbf=0.25)

        # Cold recovery (291 -> 294.1) and hot recovery (299 -> 296.5) must NOT be throttled
        self.assertAlmostEqual(float(t_safe[0]), 294.1, places=10)
        self.assertAlmostEqual(float(t_safe[1]), 296.5, places=10)
        # Excursions from inside [294, 297] must be clamped to [294, 297]
        self.assertAlmostEqual(float(t_safe[2]), 294.0, places=10)
        self.assertAlmostEqual(float(t_safe[3]), 297.0, places=10)

    def test_11_pivgmpc_real_weights_trust_active(self) -> None:
        """Regression test for Root Cause #2: real weights_unified.npz yields ens_std < 2.0 and lambda_trust > 0.1."""
        from smart_buildings.baselines.pg_rl_mpc.policy import DEFAULT_WEIGHTS_PATH, load_unified_weights

        if not DEFAULT_WEIGHTS_PATH.is_file():
            self.skipTest("weights_unified.npz not present")
        weights = load_unified_weights(DEFAULT_WEIGHTS_PATH)
        assert weights is not None

        meta, spec = _make_synthetic_meta(k_ahus=3, v_zones=18, shuffle_ascii=True)
        idx = build_index_maps(meta, spec)
        cfg = RLMPCConfig()
        geom = extract_geometry_v2(None, None, idx.room_nums)
        rc = init_rc_params_3node(geom, GeoParamNet(weights), cfg=cfg)
        ops = build_lti_block_ops(rc, cfg)
        obs = _make_obs(meta, zone_temps_k=294.5, t_out_k=285.0, t_water_k=328.0, hour=10, weekday=2, num_occupants=12.0)
        dec, _ = decode_observation(obs, idx, step_count=30)
        wm = init_world_model_state(dec.zone_temps_k, dec.t_out_mean_k, dec.sec_of_day, rc, geom, idx, np.full(idx.K, 20.0), ResDynNet(weights), cfg)
        wm.gamma_trust_wm = np.full(idx.V, 0.9, dtype=np.float64)
        wm.kalman_innov_bar = 0.08
        ws = init_weather_ml_state(dec.t_out_mean_k)
        occ = init_occupancy_bayes_state()
        fc = step_forecaster_ml(30, dec, wm.t_air, wm.sigma_t, rc, ops.d_z0_3, ws, occ, idx, ZLPForecaster(weights), cfg)
        r_h, r_c, l_r, u_r = compute_reachable_tube(wm.t_air, wm.t_mass, wm.t_wall, rc, ops, dec, fc, idx, cfg)

        rl_agent = PIVGMPCAgent(weights, cfg)
        cache = RLCacheState()
        _, res_act = rl_agent.infer(
            dec, wm, rc, geom, fc, r_h, r_c, l_r, u_r,
            294.0 - wm.t_air, wm.t_air - 297.0, wm.t_air,
            np.ones(idx.K, dtype=np.int32), np.full(idx.K, 600.0), True, idx, step_count=30, cache=cache,
        )
        self.assertTrue(math.isfinite(res_act.ens_std))
        self.assertLess(res_act.ens_std, 2.0)
        self.assertGreater(res_act.lambda_trust_global, 0.1)


if __name__ == "__main__":
    unittest.main()
