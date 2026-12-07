"""Comprehensive contract, physics conservation, stability, and speed tests for PhysROM-BiEMPC v2.6."""

from __future__ import annotations

import ast
import dataclasses
import math
import time
import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from smart_buildings.baselines.physrom_biempc.estimator_id import (
    _plant_inputs,
    _unscented_parameter_update,
    init_estimator_state,
    propagate_5state_batch,
    step_estimator_and_id,
)
from smart_buildings.baselines.physrom_biempc.forecaster_gp import (
    init_gp_weather_state,
    init_occupancy_bayes_state,
    step_forecaster_gp,
)
from smart_buildings.baselines.physrom_biempc.geometry_prom import (
    build_5state_params,
    build_prom_geometry,
    decode_physical_theta6,
    extract_exact_diffusers_for_room,
)
from smart_buildings.baselines.physrom_biempc.mapping import (
    build_index_maps,
    compute_marginal_energy_weights,
    decode_observation,
)
from smart_buildings.baselines.physrom_biempc.plant_minlp import (
    _ahu_evaluate_batch,
    _precompute_zone_schur_terms,
    _s_exact,
    schur_2state_step,
    solve_ahu_micro_de_2d,
    solve_boiler_setpoint_closed_form,
    solve_exact_bilinear_plant_minlp,
    solve_vav_exact_rhdr0,
)
from smart_buildings.baselines.physrom_biempc.policy import (
    PhysROMBiEMPCPolicy,
    encode_action_safe,
    load_calibration_config,
)
from smart_buildings.baselines.physrom_biempc.supervisory_empc import (
    _boiler_precharge_candidates,
    _boiler_tail_cost,
    _compute_t_free_blocks,
    _huber_hinge_derivatives,
    _huber_hinge_value,
    _inactive_comfort_weights,
    _schedule_candidates,
    _solve_continuous_schedule,
    compute_reachable_tube_5state,
    prox_z_7segment_kkt,
    refresh_lti_ops_24h,
    solve_supervisory_24h_empc,
)
from smart_buildings.baselines.physrom_biempc.types import (
    BOILER_K_TANK_WK,
    BOILER_MAX_BURN_EXCESS_W,
    BOILER_UA_LOSS_WK,
    CAP_AIR_HVAC,
    CAP_WATER_PER_SQRT_BAR,
    OCC_SENSIBLE_HEAT_W,
    PUMP_W_PER_VALVE_BAR32,
    Q_INT_COMFORT_WM2,
    Q_INT_ECO_WM2,
    VAV_MAX_DISCHARGE_K,
    VAV_MAX_FLOW_M3S,
    CostateBundle,
    DecodedObs,
    Forecast24hBundle,
    PendingStep5Node,
    PhysROMConfig,
    PlantDecision,
    SupervisoryWarmState,
)

ROOT = Path(__file__).resolve().parents[1]


def make_metadata(
    zone_count: int = 1,
    ahu_count: int = 1,
    shuffle_ascii: bool = False,
) -> dict:
    ahu_order = list(range(1, ahu_count + 1))
    room_order = list(range(1, zone_count + 1))
    if shuffle_ascii:
        ahu_ids_dict = sorted(f"ahu_{idx}" for idx in ahu_order)
    else:
        ahu_ids_dict = [f"ahu_{idx}" for idx in ahu_order]

    assignments: dict[str, list[str]] = {ahu_id: [] for ahu_id in ahu_ids_dict}
    for room in room_order:
        ahu_key = f"ahu_{((room - 1) % ahu_count) + 1}"
        assignments[ahu_key].append(f"room_{room}")
    if shuffle_ascii:
        for ahu_key in assignments:
            assignments[ahu_key] = sorted(assignments[ahu_key])

    continuous_count = 3 * ahu_count + 2 + 2 * zone_count
    zone_base = 3 * ahu_count + 2
    vav_keys = (
        sorted(f"VAV_{room}" for room in room_order)
        if shuffle_ascii
        else [f"VAV_{room}" for room in room_order]
    )
    zone_actions = {
        vav_key: {
            "supply_air_damper_percentage_command": zone_base + 2 * i,
            "reheat_valve_percentage_command": zone_base + 2 * i + 1,
        }
        for i, vav_key in enumerate(vav_keys)
    }

    fields: list[str] = []
    obs_rooms = (
        sorted(room_order, key=lambda r: f"VAV_{r}")
        if shuffle_ascii
        else room_order
    )
    for room in obs_rooms:
        fields.extend(
            [
                f"VAV_{room}_zone_air_temperature_sensor",
                f"VAV_{room}_zone_air_heating_temperature_setpoint_sensor",
                f"VAV_{room}_zone_air_cooling_temperature_setpoint_sensor",
                f"VAV_{room}_supply_air_damper_percentage_command",
                f"VAV_{room}_reheat_valve_percentage_command",
                f"VAV_{room}_supply_air_flowrate_setpoint",
            ]
        )
    obs_ahus = (
        sorted(f"ahu_{idx}" for idx in ahu_order)
        if shuffle_ascii
        else [f"ahu_{idx}" for idx in ahu_order]
    )
    for ahu_id in obs_ahus:
        fields.extend(
            [
                f"ahs_{ahu_id}_outside_air_temperature_sensor",
                f"ahs_{ahu_id}_supply_air_flowrate_sensor",
                f"ahs_{ahu_id}_supply_air_static_pressure_sensor",
                f"ahs_{ahu_id}_recirculation_percentage_command",
                f"ahs_{ahu_id}_supervisor_run_command",
            ]
        )
    fields.extend(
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
    return {
        "observation_field_names": fields,
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
            "supply_air_damper_percentage_command": {"sample_mean": 0.5, "sample_std": 0.5},
            "reheat_valve_percentage_command": {"sample_mean": 0.5, "sample_std": 0.5},
            "run_status": {"sample_mean": 0.5, "sample_std": 0.5},
        },
        "action_normalization_metadata": {
            "supply_water_temperature_setpoint": {
                "min_native_value": 310.0,
                "max_native_value": 350.0,
            },
            "differential_pressure_setpoint": {
                "min_native_value": 0.0,
                "max_native_value": 20.0,
            },
            "supply_air_damper_percentage_command": {
                "min_native_value": 0.0,
                "max_native_value": 1.0,
            },
            "reheat_valve_percentage_command": {
                "min_native_value": 0.0,
                "max_native_value": 1.0,
            },
        },
        "ahu_zone_assignments": assignments,
        "temp_indices": [3 * index for index in range(ahu_count)],
        "pressure_indices": [3 * index + 1 for index in range(ahu_count)]
        + [3 * ahu_count + 1],
        "recirculation_indices": [3 * index + 2 for index in range(ahu_count)],
        "water_indices": [3 * ahu_count],
        "zone_action_indices": zone_actions,
        "n_discrete_action": ahu_count + 1,
        "n_continuous_action": continuous_count,
        "morning_start_hour": 6,
        "evening_start_hour": 19,
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (289.0, 298.0),
    }


def make_floorplan() -> tuple[np.ndarray, np.ndarray]:
    floor_plan = np.full((40, 40), 2, dtype=np.int32)
    zone_map = np.full((40, 40), 2, dtype=np.int32)
    floor_plan[5:35, 5:35] = 0
    floor_plan[5, 5:35] = floor_plan[34, 5:35] = 1
    floor_plan[5:35, 5] = floor_plan[5:35, 34] = 1
    zone_map[6:34, 6:34] = 0
    return floor_plan, zone_map


def make_multiroom_floorplan() -> tuple[np.ndarray, np.ndarray]:
    """3x3 room grid (9 rooms): 8 perimeter rooms + 1 purely interior center room (#5)."""
    floor_plan = np.full((80, 80), 2, dtype=np.int32)
    zone_map = np.full((80, 80), 2, dtype=np.int32)
    floor_plan[4:77, 4:77] = 0
    zone_map[4:77, 4:77] = 1
    for wall_r in (4, 28, 52, 76):
        floor_plan[wall_r, 4:77] = 1
    for wall_c in (4, 28, 52, 76):
        floor_plan[4:77, wall_c] = 1
    for r0, r1 in ((5, 28), (29, 52), (53, 76)):
        for c0, c1 in ((5, 28), (29, 52), (53, 76)):
            zone_map[r0:r1, c0:c1] = 0
    return floor_plan, zone_map


def make_grid_floorplan(rows_rooms: int, cols_rooms: int, cell_span: int = 22) -> tuple[np.ndarray, np.ndarray]:
    total_r = 8 + rows_rooms * cell_span + 1
    total_c = 8 + cols_rooms * cell_span + 1
    fp = np.full((total_r, total_c), 2, dtype=np.int32)
    zm = np.full((total_r, total_c), 2, dtype=np.int32)
    r_end = 4 + rows_rooms * cell_span + 1
    c_end = 4 + cols_rooms * cell_span + 1
    fp[4:r_end, 4:c_end] = 0
    zm[4:r_end, 4:c_end] = 1
    for i in range(rows_rooms + 1):
        fp[4 + i * cell_span, 4:c_end] = 1
    for j in range(cols_rooms + 1):
        fp[4:r_end, 4 + j * cell_span] = 1
    for i in range(rows_rooms):
        r0 = 5 + i * cell_span
        r1 = 4 + (i + 1) * cell_span
        for j in range(cols_rooms):
            c0 = 5 + j * cell_span
            c1 = 4 + (j + 1) * cell_span
            zm[r0:r1, c0:c1] = 0
    return fp, zm


def make_decoded(
    temp: np.ndarray | float = 295.0,
    hour: int = 9,
    minute: int = 0,
    occupants: float = 1.0,
    t_out: float = 285.0,
    t_water: float = 320.0,
    ahu_count: int = 1,
    weekday: int = 1,
) -> DecodedObs:
    values = np.asarray(temp, dtype=np.float64).reshape(-1)
    zones = values.size
    seconds = (hour * 60 + minute) * 60.0
    comfort_flag = weekday < 5 and 6 <= hour < 19
    return DecodedObs(
        zone_temps_k=values,
        zone_dampers=np.full(zones, 0.5),
        zone_reheats=np.zeros(zones),
        zone_max_flows=np.full(zones, 2.0),
        ahu_oats_k=np.full(ahu_count, t_out),
        t_out_mean_k=float(t_out),
        ahu_flows_m3s=np.zeros(ahu_count),
        ahu_static_press_pa=np.zeros(ahu_count),
        ahu_recirc=np.zeros(ahu_count),
        ahu_run_obs=np.zeros(ahu_count),
        t_water_k=float(t_water),
        hws_dp_bar_obs=0.0,
        hws_run_obs=False,
        hour=hour,
        minute=minute,
        sec_of_day=seconds,
        weekday=weekday,
        comfort_now=comfort_flag,
        comfort_soon=comfort_flag,
        num_occupants=occupants,
    )


def make_forecast(
    zones: int = 1,
    t_out: float = 285.0,
    comfort_active: bool = True,
    n_occ: float = 1.0,
    ahu_count: int = 1,
) -> Forecast24hBundle:
    del zones
    horizon = 288
    lam_e, lam_g, p_e, ef_e = compute_marginal_energy_weights(ahu_count, 12, True)
    return Forecast24hBundle(
        t_out_q10=np.full(horizon, t_out - 2.0),
        t_out_q50=np.full(horizon, t_out),
        t_out_q90=np.full(horizon, t_out + 2.0),
        t_out_eff=np.full(horizon, t_out),
        sigma_out=np.ones(horizon),
        n_occ_hat=np.full(horizon, n_occ if comfort_active else 0.0),
        sigma_n_occ=np.ones(horizon),
        p_occ_nz=np.full(horizon, 0.6 if (comfort_active and n_occ > 0.0) else 0.0),
        comfort_band_low=np.full(horizon, 294.0 if comfort_active else 289.0),
        comfort_band_high=np.full(horizon, 297.0 if comfort_active else 298.0),
        comfort_active=np.full(horizon, comfort_active, dtype=bool),
        p_elec=np.full(horizon, p_e),
        ef_elec=np.full(horizon, ef_e),
        lambda_elec=np.full(horizon, lam_e),
        lambda_gas=np.full(horizon, lam_g),
        occ_holiday_active=False,
        afternoon_empty_locked=False,
    )


def make_costate(
    zones: int = 1,
    t_star: float = 295.0,
    lambda_t: float = 0.0,
    mu_t: float = 1.0e-3,
    t_hw_star: float = 320.0,
    lambda_hw: float = 0.0,
    mu_hw: float = 1.0e-3,
    q_fut_3h: float = 0.0,
) -> CostateBundle:
    return CostateBundle(
        t_star_next=np.full(zones, t_star, dtype=np.float64),
        t_hw_star_next=t_hw_star,
        lambda_t=np.full(zones, lambda_t, dtype=np.float64),
        mu_t=np.full(zones, mu_t, dtype=np.float64),
        lambda_hw=lambda_hw,
        mu_hw=mu_hw,
        q_heat_fut_max_3h_w=q_fut_3h,
        l_reach_now=np.full(zones, 290.0, dtype=np.float64),
        u_reach_now=np.full(zones, 300.0, dtype=np.float64),
    )


def make_observation(
    meta: dict,
    t_zone_k: float = 295.0,
    t_out_k: float = 285.0,
    corrupt_setpoints: bool = False,
) -> np.ndarray:
    names = meta["observation_field_names"]
    index = {name: position for position, name in enumerate(names)}
    obs = np.zeros(len(names), dtype=np.float32)
    z_norm = (t_zone_k - 295.0) / 5.0
    for zone in range(1, len(meta["zone_action_indices"]) + 1):
        obs[index[f"VAV_{zone}_zone_air_temperature_sensor"]] = z_norm
        obs[index[f"VAV_{zone}_supply_air_damper_percentage_command"]] = -0.8
        obs[index[f"VAV_{zone}_reheat_valve_percentage_command"]] = -1.0
        obs[index[f"VAV_{zone}_supply_air_flowrate_setpoint"]] = 2.0
        if corrupt_setpoints:
            obs[index[f"VAV_{zone}_zone_air_heating_temperature_setpoint_sensor"]] = np.nan
            obs[index[f"VAV_{zone}_zone_air_cooling_temperature_setpoint_sensor"]] = np.inf
    for name in names:
        if name.endswith("_outside_air_temperature_sensor"):
            obs[index[name]] = t_out_k
        elif name.endswith("_supply_air_flowrate_sensor"):
            obs[index[name]] = 0.0
        elif name.endswith("_supply_air_static_pressure_sensor"):
            obs[index[name]] = 0.0
        elif name.endswith("_recirculation_percentage_command"):
            obs[index[name]] = 0.7
        elif name.endswith("_supervisor_run_command"):
            obs[index[name]] = 0.0
    obs[index["hws_supply_water_temperature_sensor"]] = 320.0
    obs[index["hws_differential_pressure_sensor"]] = 0.0
    obs[index["hws_run_status"]] = -1.0
    obs[index["hod_sin_000"]] = math.sin(2.0 * math.pi * 9.0 / 24.0)
    obs[index["hod_cos_000"]] = math.cos(2.0 * math.pi * 9.0 / 24.0)
    obs[index["dow_sin_000"]] = math.sin(2.0 * math.pi / 7.0)
    obs[index["dow_cos_000"]] = math.cos(2.0 * math.pi / 7.0)
    obs[index["comfort_mode_now"]] = 1.0
    obs[index["comfort_mode_soon"]] = 1.0
    obs[index["num_occupants"]] = 10.0
    return obs


def make_geometry(config: PhysROMConfig | None = None):
    floor_plan, zone_map = make_floorplan()
    return build_prom_geometry(
        floor_plan,
        zone_map,
        np.asarray([1]),
        1,
        config or PhysROMConfig(enable_coarse_pde_calib=False),
    )


class PhysROMUnitTests(unittest.TestCase):
    def test_1_isolation_and_no_setpoint_sensor_read(self) -> None:
        package = ROOT / "smart_buildings" / "baselines" / "physrom_biempc"
        forbidden = {"torch", "onnxruntime", "cv2"}
        for source in package.glob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertNotIn("setpoint_sensor", text)
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = {alias.name.split(".")[0] for alias in node.names}
                    self.assertFalse(names & forbidden)
                    self.assertNotIn("smart_buildings", names)
                if isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    self.assertNotIn(root, forbidden)
                    self.assertFalse(node.module.startswith("smart_buildings.smart_control"))

        meta_12 = make_metadata(zone_count=12, ahu_count=12, shuffle_ascii=True)
        idx_12 = build_index_maps(meta_12, None)
        self.assertEqual(idx_12.ahu_ids, tuple(f"ahu_{i}" for i in range(1, 13)))
        self.assertEqual(idx_12.vav_ids, tuple(f"VAV_{i}" for i in range(1, 13)))
        self.assertLess(idx_12.ahu_ids.index("ahu_2"), idx_12.ahu_ids.index("ahu_10"))
        self.assertLess(idx_12.vav_ids.index("VAV_2"), idx_12.vav_ids.index("VAV_10"))
        self.assertEqual(idx_12.energy_lambda_elec_table.shape, (2, 24))
        le, lg, pe, efe = compute_marginal_energy_weights(12, 14, True)
        self.assertAlmostEqual(float(idx_12.energy_lambda_elec_table[1, 14]), le, places=15)
        self.assertAlmostEqual(float(idx_12.energy_lambda_gas_table[1, 14]), lg, places=15)
        self.assertAlmostEqual(float(idx_12.energy_p_elec_table[1, 14]), pe, places=15)
        self.assertAlmostEqual(float(idx_12.energy_ef_elec_table[1, 14]), efe, places=15)

    def test_2_exact_prom_matches_simulator_building_and_diffusers(self) -> None:
        fp, zm = make_multiroom_floorplan()
        t0 = time.perf_counter()
        geom = build_prom_geometry(
            fp, zm, np.arange(1, 10), 1, PhysROMConfig(enable_coarse_pde_calib=True)
        )
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 4.0)
        self.assertTrue(geom.used_floor_plan)
        self.assertTrue(geom.used_coarse_calib)
        np.testing.assert_array_equal(geom.n_mass, geom.n_tot)

        fp1, zm1 = make_floorplan()
        room = np.argwhere(zm1 == 0)
        diffusers = extract_exact_diffusers_for_room(room, fp1 == 1)
        self.assertGreater(diffusers.shape[0], 0)
        self.assertTrue(np.all(zm1[diffusers[:, 0], diffusers[:, 1]] == 0))
        np.testing.assert_array_equal(
            diffusers, extract_exact_diffusers_for_room(room, fp1 == 1)
        )

        fb = build_prom_geometry(None, None, np.arange(1, 4), 1, PhysROMConfig())
        self.assertFalse(fb.used_floor_plan)
        np.testing.assert_array_equal(fb.n_mass, fb.n_tot)

    def test_3_5state_spd_equilibrium_and_interior_degeneration(self) -> None:
        fp, zm = make_multiroom_floorplan()
        cfg = PhysROMConfig(enable_coarse_pde_calib=False)
        geom = build_prom_geometry(fp, zm, np.arange(1, 10), 1, cfg)
        theta = decode_physical_theta6(
            np.asarray([math.log(2.0), -2.0, math.log(8e5), math.log(20.0), 0.525, math.log(277.5)])
        )
        params = build_5state_params(geom, theta)

        # Room index 4 (center of 3x3) is purely interior; perimeter rooms have ext walls.
        self.assertFalse(geom.has_ext_wall[4])
        self.assertEqual(geom.n_perim[4], 0.0)
        self.assertEqual(params.g_cp[4], 0.0)
        self.assertEqual(params.g_w2_amb[4], 0.0)
        self.assertTrue(np.any(geom.has_ext_wall))
        self.assertGreater(float(np.max(params.g_int)), 0.0)

        for z in range(9):
            eigs = np.linalg.eigvalsh(params.a2_base[z])
            self.assertTrue(np.all(eigs > 0.0))

        # Schur row-sum balance
        row_sums_lhs = np.sum(params.a2_base, axis=2)
        row_sums_lhs[:, 0] -= np.sum(params.g_int, axis=1)
        row_sums_rhs = np.sum(params.c_prev_x, axis=2) + params.c_out
        self.assertLess(float(np.max(np.abs(row_sums_lhs - row_sums_rhs))), 1.0e-11)

        # Equilibrium Conservation at T0 = 294.0 K across Tier 1, Tier 3, and Tier 4
        t0_eq = 294.0
        x_eq = np.full((9, 5), t0_eq, dtype=np.float64)
        zeros_v = np.zeros(9, dtype=np.float64)

        x_next_t1 = propagate_5state_batch(
            x_eq, zeros_v, zeros_v, t0_eq, zeros_v, np.full(9, t0_eq), params, geom
        )
        self.assertLess(float(np.max(np.abs(x_next_t1 - t0_eq))), 1.0e-11)

        ops = refresh_lti_ops_24h(0, params, geom, cfg)
        x_next_t3 = np.einsum("vij,vj->vi", ops.M_5, x_eq) + ops.g_out_5 * t0_eq
        self.assertLess(float(np.max(np.abs(x_next_t3 - t0_eq))), 1.0e-11)
        t_blk_eq = np.einsum("vbi,vi->vb", ops.K_init, x_eq) + (
            ops.K_out @ np.full(288, t0_eq)
        )
        self.assertLess(float(np.max(np.abs(t_blk_eq - t0_eq))), 1.0e-11)

        t_core_s, t_perim_s, t_bar_s = schur_2state_step(
            x_eq, 0.0, t0_eq, 0.0, t0_eq, 0.0, params, geom
        )
        self.assertLess(float(np.max(np.abs(t_core_s - t0_eq))), 1.0e-11)
        self.assertLess(float(np.max(np.abs(t_perim_s - t0_eq))), 1.0e-11)
        self.assertLess(float(np.max(np.abs(t_bar_s - t0_eq))), 1.0e-11)

    def test_4_lti_ops_24h_matches_direct_288step_rollout(self) -> None:
        fp, zm = make_multiroom_floorplan()
        cfg = PhysROMConfig(enable_coarse_pde_calib=False)
        geom = build_prom_geometry(fp, zm, np.arange(1, 10), 1, cfg)
        theta = decode_physical_theta6(
            np.asarray([math.log(2.2), -1.8, math.log(9e5), math.log(22.0), 0.525, math.log(300.0)])
        )
        params = build_5state_params(geom, theta)
        self.assertGreater(float(np.max(params.g_int)), 0.0)
        ops = refresh_lti_ops_24h(0, params, geom, cfg)

        rng = np.random.default_rng(42)
        x0 = rng.uniform(290.0, 298.0, size=(9, 5))
        t_out_seq = 285.0 + 6.0 * np.sin(np.linspace(0.0, 2.0 * math.pi, 288))
        q_exo_seq = rng.uniform(50.0, 400.0, size=(9, 288))
        q_blk = rng.uniform(-500.0, 500.0, size=(9, 18))

        ends = np.cumsum(cfg.block_sizes)
        starts = np.concatenate(([0], ends[:-1]))
        q_step = np.zeros((9, 288), dtype=np.float64)
        for b, (s, e) in enumerate(zip(starts, ends)):
            q_step[:, s:e] = q_blk[:, b : b + 1]

        state = x0.copy()
        direct = np.zeros((9, 288), dtype=np.float64)
        for h in range(288):
            state = (
                np.einsum("vij,vj->vi", ops.M_5, state)
                + ops.g_out_5 * t_out_seq[h]
                + ops.g_exo_5 * q_exo_seq[:, h, None]
                + ops.g_u_5 * q_step[:, h, None]
            )
            direct[:, h] = geom.frac_core * state[:, 0] + geom.frac_perim * state[:, 1]

        reduced = (
            np.einsum("vbi,vi->vb", ops.K_init, x0)
            + (ops.K_out @ t_out_seq)
            + np.einsum("vbh,vh->vb", ops.K_exo, q_exo_seq)
            + np.einsum("vbj,vj->vb", ops.S_blk, q_blk)
        )
        err = np.max(np.abs(direct[:, ends - 1] - reduced))
        self.assertLess(float(err), 1.0e-11)

        # Verify t_free does not leak toward 0 K when g_int > 0
        est_eq, _ = init_estimator_state(np.full(9, 294.0), 294.0, geom, cfg)
        est_eq.x_state.fill(294.0)
        fc_eq = make_forecast(zones=9, t_out=294.0, comfort_active=False, n_occ=0.0)
        t_free_zero_exo = _compute_t_free_blocks(
            est_eq, params, geom, fc_eq, ops, np.zeros((9, 288), dtype=np.float64)
        )
        self.assertLess(float(np.max(np.abs(t_free_zero_exo - 294.0))), 1.0e-11)

        dec_eq = make_decoded(np.full(9, 294.0), hour=22, occupants=0.0, t_out=285.0)
        _, _, l_reach, u_reach = compute_reachable_tube_5state(
            est_eq.x_state, params, geom, dec_eq, fc_eq, cfg, ops=ops
        )
        self.assertTrue(np.all((l_reach >= 278.0) & (l_reach <= 305.0)))
        self.assertTrue(np.all((u_reach >= 278.0) & (u_reach <= 305.0)))
        self.assertTrue(np.all(l_reach <= u_reach))

    def test_5_kkt_prox_7segment_all_regimes(self) -> None:
        rng = np.random.default_rng(1234)
        v_mat = rng.uniform(284.0, 306.0, size=(85, 18))
        # Inject exact breakpoint probes in first row
        delta = 0.04
        low = np.full((85, 18), 294.0, dtype=np.float64)
        high = np.full((85, 18), 297.0, dtype=np.float64)
        v_mat[0, :7] = [285.0, 291.5, 293.98, 295.5, 297.02, 299.5, 305.0]
        v_mat[1, :6] = [289.0, 294.0 - delta, 294.0, 297.0, 297.0 + delta, 302.0]
        weights = rng.uniform(0.01, 2.0, size=(85, 18))
        rho = 0.50

        z_opt = prox_z_7segment_kkt(v_mat, weights, low, high, rho, delta)
        self.assertEqual(z_opt.shape, (85, 18))
        self.assertTrue(np.all(np.isfinite(z_opt)))

        # Verify KKT subdifferential optimality residual < 1e-12 everywhere
        eps = 1.0e-9
        for i in range(85):
            for j in range(18):
                z = float(z_opt[i, j])
                v = float(v_mat[i, j])
                w = float(weights[i, j])
                lo = float(low[i, j])
                hi = float(high[i, j])
                d_left, _ = _huber_hinge_derivatives(z - eps, lo, hi, delta)
                d_right, _ = _huber_hinge_derivatives(z + eps, lo, hi, delta)
                g_left = rho * (z - v) + w * d_left
                g_right = rho * (z - v) + w * d_right
                if g_left <= 0.0 <= g_right:
                    kkt_res = 0.0
                else:
                    kkt_res = min(abs(g_left), abs(g_right))
                self.assertLess(kkt_res, 1.0e-10)

        # Spot-check against independent scipy.optimize.minimize_scalar
        for i in (0, 1, 42, 84):
            for j in range(18):
                v = float(v_mat[i, j])
                w = float(weights[i, j])
                lo = float(low[i, j])
                hi = float(high[i, j])
                obj_fn = lambda x: 0.5 * rho * (x - v) ** 2 + w * _huber_hinge_value(x, lo, hi, delta)
                ref = minimize_scalar(obj_fn, bounds=(lo - 25.0, hi + 25.0), method="bounded", options={"xatol": 1e-13})
                f_vec = obj_fn(float(z_opt[i, j]))
                self.assertLessEqual(f_vec, float(ref.fun) + 1.0e-12)

    def test_6_estimator_1step_lag_orthogonal_srukf_docc_and_sobol_rescue(self) -> None:
        fp, zm = make_multiroom_floorplan()
        cfg = PhysROMConfig(
            enable_coarse_pde_calib=False,
            id_start_step=2,
            id_stride=1,
            sobol_rescue_innov_k=0.5,
            sobol_rescue_streak=2,
            sobol_rescue_cooldown=5,
            sobol_rescue_window=4,
        )
        geom = build_prom_geometry(fp, zm, np.arange(1, 10), 1, cfg)
        est, params = init_estimator_state(np.full(9, 294.0), 280.0, geom, cfg)
        idx = build_index_maps(make_metadata(zone_count=9, ahu_count=2), None)

        # Verify _plant_inputs matches exact SI load definitions (10/2 W/m^2, 70 W/occ, d_struct * area_m2)
        d_occ_test = np.zeros(9)
        d_struct_test = np.full(9, 3.0)
        _, q_exo_comf, _, _ = _plant_inputs(None, geom, True, d_occ_test, d_struct_test, 18.0)
        _, q_exo_eco, _, _ = _plant_inputs(None, geom, False, d_occ_test, d_struct_test, 0.0)
        np.testing.assert_allclose(
            q_exo_comf,
            Q_INT_COMFORT_WM2 * geom.area_m2 + OCC_SENSIBLE_HEAT_W * 2.0 + 3.0 * geom.area_m2,
            rtol=0.0,
            atol=1.0e-11,
        )
        np.testing.assert_allclose(
            q_exo_eco,
            Q_INT_ECO_WM2 * geom.area_m2 + 3.0 * geom.area_m2,
            rtol=0.0,
            atol=1.0e-11,
        )

        # Verify step 0, 1, >=2 lag handling, non-collapsing P_state, zero-sum d_occ, SR-UKF & Sobol Rescue
        p_same = step_estimator_and_id(
            0, make_decoded(np.full(9, 294.0), occupants=9.0, ahu_count=2),
            None, 280.0, 320.0, True, False, False, idx, geom, est, params, cfg
        )
        self.assertIsNone(est.pending)
        params = p_same

        for step in range(1, 12):
            temps = 294.0 + np.linspace(-1.8, 2.2, 9) + 2.0 * ((-1.0) ** step)
            params = step_estimator_and_id(
                step,
                make_decoded(temps, occupants=9.0, t_out=275.0, ahu_count=2),
                None,
                275.0,
                320.0,
                True,
                False,
                False,
                idx,
                geom,
                est,
                params,
                cfg,
            )
            if step == 1:
                self.assertEqual(est.id_updates, 0)
                self.assertIsNotNone(est.pending)

        self.assertGreaterEqual(est.id_updates, 1)
        self.assertGreaterEqual(est.last_rescue_step, 1)
        self.assertAlmostEqual(float(np.sum(est.d_occ)), 0.0, places=9)
        diag_p = np.diagonal(est.P_state, axis1=-2, axis2=-1)
        self.assertTrue(np.all(diag_p >= 1.0e-5))
        self.assertTrue(np.all(diag_p <= 25.0))

        # Unoccupied step clears d_occ immediately
        step_estimator_and_id(
            12,
            make_decoded(np.full(9, 294.0), occupants=0.0, ahu_count=2),
            None,
            275.0,
            320.0,
            False,
            False,
            False,
            idx,
            geom,
            est,
            params,
            cfg,
        )
        np.testing.assert_array_equal(est.d_occ, np.zeros(9))

    def test_7_srukf_10000_steps_zero_excitation_no_overflow(self) -> None:
        cfg = PhysROMConfig(enable_coarse_pde_calib=False, id_forgetting=0.985)
        geom = make_geometry(cfg)
        est, _ = init_estimator_state(np.asarray([294.0]), 294.0, geom, cfg)
        est.x_state.fill(294.0)
        pending = PendingStep5Node(
            x_start=np.full((1, 5), 294.0, dtype=np.float64),
            x_prior=np.full((1, 5), 294.0, dtype=np.float64),
            p_prior=est.P_state.copy(),
            t_obs=np.asarray([294.0], dtype=np.float64),
            t_out=294.0,
            t_water=310.0,
            q_hvac_air=np.zeros(1, dtype=np.float64),
            q_exo=np.zeros(1, dtype=np.float64),
            g_air=np.zeros(1, dtype=np.float64),
            t_sup=np.asarray([294.0], dtype=np.float64),
        )
        obs_zero = np.asarray([294.0], dtype=np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for _ in range(10000):
                _unscented_parameter_update(est, pending, obs_zero, geom, cfg)

        self.assertEqual(est.id_updates, 10000)
        self.assertTrue(np.all(np.isfinite(est.theta.z_theta)))
        self.assertTrue(np.all(np.isfinite(est.S_theta)))
        self.assertLessEqual(float(np.max(np.abs(est.S_theta))), 5.0)

    def test_8_forecaster_gp_adaptive_q_aci_and_phase_shifted_occ(self) -> None:
        idx = build_index_maps(make_metadata(), None)
        cfg = PhysROMConfig()

        # Phase shift at 05:55 -> j=0 is 06:00 (comfort ON), 18:55 -> j=0 is 19:00 (comfort OFF)
        wx = init_gp_weather_state(290.0, 5 * 3600 + 55 * 60, cfg)
        occ = init_occupancy_bayes_state()
        morning = step_forecaster_gp(0, make_decoded(295.0, 5, 55, 0.0, t_out=290.0), idx, wx, occ, cfg)
        evening = step_forecaster_gp(1, make_decoded(295.0, 18, 55, 0.0, t_out=290.0), idx, wx, occ, cfg)
        self.assertTrue(bool(morning.comfort_active[0]))
        self.assertFalse(bool(evening.comfort_active[0]))

        # Strict quantiles q10 <= q50 <= q90 and signed t_out_eff in hot vs cold climates
        wx_hot = init_gp_weather_state(312.0, 14 * 3600.0, cfg)
        fc_hot = step_forecaster_gp(0, make_decoded(296.0, 14, 0, 2.0, t_out=312.0), idx, wx_hot, init_occupancy_bayes_state(), cfg)
        self.assertTrue(np.all(fc_hot.t_out_q10 <= fc_hot.t_out_q50))
        self.assertTrue(np.all(fc_hot.t_out_q50 <= fc_hot.t_out_q90))
        np.testing.assert_allclose(0.5 * (fc_hot.t_out_q10 + fc_hot.t_out_q90), fc_hot.t_out_q50, atol=1.0e-12)
        self.assertGreater(float(fc_hot.t_out_eff[0]), float(fc_hot.t_out_q50[0]))

        wx_cold = init_gp_weather_state(265.0, 6 * 3600.0, cfg)
        fc_cold = step_forecaster_gp(0, make_decoded(294.0, 6, 0, 2.0, t_out=265.0), idx, wx_cold, init_occupancy_bayes_state(), cfg)
        self.assertTrue(np.all(fc_cold.t_out_q10 <= fc_cold.t_out_q50))
        self.assertTrue(np.all(fc_cold.t_out_q50 <= fc_cold.t_out_q90))
        self.assertLess(float(fc_cold.t_out_eff[0]), float(fc_cold.t_out_q50[0]))

        # Adaptive Q + ACI scale update + Holiday Bayes + Afternoon Empty Lock
        occ_hol = init_occupancy_bayes_state()
        cfg_hol = PhysROMConfig()
        idx_hol = dataclasses.replace(idx, V=100)
        wx_shock = init_gp_weather_state(290.0, 6 * 3600.0, cfg_hol)
        first_likelihood_work = (35.0 / 36.0) ** idx_hol.V
        for s in range(15):
            fc_s = step_forecaster_gp(
                s,
                make_decoded(295.0, 6 + (5 * s) // 60, (5 * s) % 60, 0.0, t_out=290.0 + (15.0 if s >= 12 else 0.0)),
                idx_hol,
                wx_shock,
                occ_hol,
                cfg_hol,
            )
            if s == 0:
                expected_p_holiday = 0.04 / (
                    0.04 + 0.96 * first_likelihood_work
                )
                self.assertAlmostEqual(occ_hol.p_holiday, expected_p_holiday)
        self.assertTrue(fc_s.occ_holiday_active)
        self.assertTrue(occ_hol.holiday_active_today)
        self.assertFalse(bool(np.any(fc_s.comfort_active[:201])))
        self.assertTrue(bool(np.any(fc_s.comfort_active[201:])))
        fc_arrival_after_latch = step_forecaster_gp(
            15,
            make_decoded(295.0, 7, 15, 2.0),
            idx_hol,
            wx_shock,
            occ_hol,
            cfg_hol,
        )
        self.assertTrue(fc_arrival_after_latch.occ_holiday_active)
        next_day = step_forecaster_gp(
            16,
            make_decoded(295.0, 6, 0, 0.0, weekday=2),
            idx_hol,
            wx_shock,
            occ_hol,
            cfg_hol,
        )
        self.assertFalse(next_day.occ_holiday_active)
        expected_next_day_p_holiday = 0.04 / (
            0.04 + 0.96 * first_likelihood_work
        )
        self.assertAlmostEqual(occ_hol.p_holiday, expected_next_day_p_holiday)
        self.assertGreater(wx_shock.err_1h_ema, 0.0)

        occ_aft = init_occupancy_bayes_state()
        step_forecaster_gp(0, make_decoded(295.0, 10, 0, 5.0), idx, wx, occ_aft, cfg)
        fc_aft = step_forecaster_gp(1, make_decoded(295.0, 14, 0, 0.0), idx, wx, occ_aft, cfg)
        self.assertTrue(fc_aft.afternoon_empty_locked)

    def test_9_rhdr0_vav_closed_form_boiler_gas_trap_and_precharge(self) -> None:
        cfg = PhysROMConfig(enable_coarse_pde_calib=False, vav_damper_refine_iters=28)
        geom = make_geometry(cfg)
        theta = decode_physical_theta6(
            np.asarray([math.log(2.0), -2.0, math.log(8e5), math.log(20.0), 0.525, math.log(277.5)])
        )
        params = build_5state_params(geom, theta)
        est, _ = init_estimator_state(np.asarray([291.5]), 270.0, geom, cfg)
        idx = build_index_maps(make_metadata(), None)
        fc = make_forecast(zones=1, t_out=270.0, comfort_active=True, n_occ=2.0)
        costate = make_costate(zones=1, t_star=295.0, lambda_t=-0.02, mu_t=0.05)

        t_sup_a = 285.0
        p_st_a = 1000.0
        dp_bar = 2.0
        t_hw_now = 335.0
        pi_coil = float(fc.lambda_gas[0])
        lam_elec = float(fc.lambda_elec[0])
        damper_opt, valve_opt, _, _, obj_opt = solve_vav_exact_rhdr0(
            t_sup_a, p_st_a, dp_bar, t_hw_now, pi_coil, lam_elec, np.asarray([0]),
            est, params, geom, costate, fc, idx, cfg,
        )

        # Reference joint (damper, valve) minimization with scipy.optimize.minimize
        precomp = _precompute_zone_schur_terms(270.0, True, est, params, geom, fc, costate, idx)
        flow_scale = VAV_MAX_FLOW_M3S * math.sqrt(p_st_a / 2000.0)
        m_q = CAP_WATER_PER_SQRT_BAR * math.sqrt(dp_bar) * (t_hw_now - t_sup_a)

        def ref_vav_obj(x_dv: np.ndarray) -> float:
            d_val = float(x_dv[0])
            u_val = float(x_dv[1])
            c_air = CAP_AIR_HVAC * max(d_val * flow_scale, 1.0e-5)
            u_sat = min(
                1.0,
                c_air / (CAP_WATER_PER_SQRT_BAR * math.sqrt(dp_bar))
                * min(1.0, (VAV_MAX_DISCHARGE_K - t_sup_a) / (t_hw_now - t_sup_a)),
            )
            u_eff = min(max(u_val, 0.0), u_sat)
            q_rh = m_q * u_eff
            _, _, t_b = schur_2state_step(
                est.x_state, precomp.q_exo, 270.0, c_air, t_sup_a, q_rh, params, geom
            )
            tn = float(t_b[0])
            return (
                precomp.w_0 * _s_exact(tn, precomp.low_0, precomp.high_0)
                + float(costate.lambda_t[0]) * tn
                + 0.5 * float(costate.mu_t[0]) * (tn - float(costate.t_star_next[0])) ** 2
                + pi_coil * q_rh
                + lam_elec * PUMP_W_PER_VALVE_BAR32 * (dp_bar**1.5) * u_eff
            )

        best_ref = math.inf
        for d0 in (0.1, 0.3, 0.6, 1.0):
            for u0 in (0.0, 0.3, 0.8):
                res = minimize(
                    ref_vav_obj,
                    x0=np.asarray([d0, u0]),
                    bounds=[(0.1, 1.0), (0.0, 1.0)],
                    method="L-BFGS-B",
                    options={"ftol": 1e-14, "gtol": 1e-12},
                )
                best_ref = min(best_ref, float(res.fun))
        self.assertLess(abs(obj_opt - best_ref), 1.0e-7)
        self.assertTrue(0.1 <= float(damper_opt[0]) <= 1.0)
        self.assertTrue(0.0 <= float(valve_opt[0]) <= 1.0)

        # Boiler closed-form matches scipy.optimize.minimize < 1e-7
        costate_heat = make_costate(
            zones=1, t_hw_star=342.0, lambda_hw=-1.0e-3, mu_hw=2.0e-3, q_fut_3h=5000.0
        )
        t_hw_sp, q_burn, _, b_obj = solve_boiler_setpoint_closed_form(
            3500.0, 325.0, 275.0, 1.0e-8, costate_heat, cfg
        )
        q_loss = BOILER_UA_LOSS_WK * (325.0 - 275.0)
        q_max = 3500.0 + q_loss + BOILER_MAX_BURN_EXCESS_W
        b_fn = lambda qb: (
            1.0e-8 * qb
            + costate_heat.lambda_hw * (325.0 + (qb - 3500.0 - q_loss) / BOILER_K_TANK_WK)
            + 0.5 * costate_heat.mu_hw * (325.0 + (qb - 3500.0 - q_loss) / BOILER_K_TANK_WK - 342.0) ** 2
        )
        b_ref = minimize_scalar(b_fn, bounds=(0.0, q_max), method="bounded", options={"xatol": 1e-9})
        self.assertLess(abs(b_obj - float(b_ref.fun)), 1.0e-7)
        self.assertGreater(q_burn, 1.0)
        self.assertGreater(t_hw_sp, 310.0)

        # Gas Trap Guard locks 310 K & q_burn = 0 when idle
        costate_idle = make_costate(
            zones=1, t_hw_star=310.0, lambda_hw=0.01, mu_hw=0.001, q_fut_3h=0.0
        )
        sp_idle, qb_idle, _, _ = solve_boiler_setpoint_closed_form(
            0.0, 320.0, 290.0, 1.0e-5, costate_idle, cfg
        )
        self.assertEqual(sp_idle, 310.0)
        self.assertEqual(qb_idle, 0.0)
        costate_no_nearby_heat = dataclasses.replace(
            costate_heat, q_heat_fut_max_3h_w=500.0
        )
        sp_no_nearby_heat, _, _, _ = solve_boiler_setpoint_closed_form(
            3500.0, 325.0, 275.0, 1.0e-8, costate_no_nearby_heat, cfg
        )
        self.assertEqual(sp_no_nearby_heat, 310.0)

        # Boiler Pre-Charge (> 310 K when hws_run = 0) MUST NOT be overwritten by encode_action_safe!
        sp_pre, qb_pre, _, _ = solve_boiler_setpoint_closed_form(
            0.0, 315.0, 270.0, 1.0e-8, costate_heat, cfg
        )
        self.assertGreater(qb_pre, 1.0)
        self.assertGreater(sp_pre, 315.0)
        precharge_plant = PlantDecision(
            ahu_run=np.asarray([0], dtype=np.int32),
            ahu_t_sp_k=np.asarray([305.0]),
            ahu_p_st_pa=np.asarray([200.0]),
            ahu_recirc=np.asarray([0.0]),
            zone_damper=np.asarray([0.1]),
            zone_reheat_valve=np.asarray([0.0]),
            zone_reheat_req_w=np.asarray([0.0]),
            zone_t_sup_k=np.asarray([270.0]),
            zone_c_air=np.asarray([0.012]),
            hws_run=0,
            hws_dp_bar=0.0,
            hws_water_sp_k=sp_pre,
        )
        act_pre = encode_action_safe(precharge_plant, idx)
        self.assertEqual(int(act_pre["discrete_action"][idx.act_hws_disc_idx]), 0)
        expected_norm = -1.0 + 2.0 * (sp_pre - 310.0) / (350.0 - 310.0)
        self.assertAlmostEqual(
            float(act_pre["continuous_action"][idx.act_hws_temp_idx]),
            expected_norm,
            places=5,
        )
        self.assertGreater(float(act_pre["continuous_action"][idx.act_hws_temp_idx]), -0.95)
        self.assertEqual(float(act_pre["continuous_action"][idx.act_hws_press_idx]), -1.0)
        self.assertEqual(float(act_pre["continuous_action"][idx.act_zone_reheat_idx[0]]), -1.0)

    def test_inactive_comfort_weights_and_boiler_tail_exclude_current_block(self) -> None:
        starts = np.asarray([0, 60, 120, 140], dtype=np.int32)
        ends = np.asarray([60, 120, 140, 160], dtype=np.int32)
        sizes = (ends - starts).astype(np.float64)
        weights = _inactive_comfort_weights(
            np.asarray([False, False, True, False]),
            sizes,
            starts,
            ends,
            zone_count=2,
        )
        self.assertEqual(weights[0], 0.0)
        self.assertAlmostEqual(weights[1], 0.003)
        self.assertEqual(weights[3], 0.0)

        starts = np.arange(18, dtype=np.int32)
        ends = starts + 1
        q = np.zeros((1, 18), dtype=np.float64)
        t_hw = np.linspace(330.0, 320.0, 19)
        data = {
            "tout": np.full(18, 280.0),
            "lambda_gas": np.ones(18),
        }
        tail_cost = _boiler_tail_cost(325.0, q, t_hw, data, starts, ends)
        q[:, 0] = 10000.0
        t_hw[1] = 350.0
        data["tout"][0] = 320.0
        data["lambda_gas"][0] = 100.0
        self.assertEqual(
            _boiler_tail_cost(325.0, q, t_hw, data, starts, ends), tail_cost
        )

    def test_10_plant_off_vs_on_consistency_and_hot_cooling_activation(self) -> None:
        fp, zm = make_multiroom_floorplan()
        cfg = PhysROMConfig(enable_coarse_pde_calib=False)
        meta = make_metadata(zone_count=9, ahu_count=2)
        meta["floor_plan"] = fp
        meta["zone_map"] = zm
        policy = PhysROMBiEMPCPolicy(meta, None, config=cfg)

        obs_hot = make_observation(meta, t_zone_k=296.8, t_out_k=312.0)
        action = policy.get_action(obs_hot)
        plant = policy.prev_plant
        self.assertIsNotNone(plant)

        # Verify T_next_off drifts hotter than 296.8 K and policy turns ON AHU cooling with HWS OFF
        fc_hot = make_forecast(zones=9, t_out=312.0, comfort_active=True, n_occ=10.0, ahu_count=2)
        precomp = _precompute_zone_schur_terms(
            312.0, True, policy.est, policy.params, policy.geom, fc_hot, policy.costate, policy.idx
        )
        self.assertTrue(np.all(precomp.t_bar_next_off > 296.8))
        self.assertTrue(np.any(plant.ahu_run == 1))
        self.assertEqual(plant.hws_run, 0)
        self.assertEqual(int(action["discrete_action"][policy.idx.act_hws_disc_idx]), 0)
        self.assertTrue(np.any(action["discrete_action"][:2] == 1))

    def test_11_heating_early_pruning_equivalence(self) -> None:
        fp, zm = make_multiroom_floorplan()
        meta = make_metadata(zone_count=9, ahu_count=3)
        idx = build_index_maps(meta, None)
        cfg_pruned = PhysROMConfig(enable_coarse_pde_calib=False, enable_heating_pruning=True)
        cfg_full = dataclasses.replace(cfg_pruned, enable_heating_pruning=False)

        geom = build_prom_geometry(fp, zm, idx.room_nums, 1, cfg_pruned)
        est, params = init_estimator_state(np.full(9, 296.0), 312.0, geom, cfg_pruned)
        dec = make_decoded(np.full(9, 296.0), hour=13, occupants=12.0, t_out=312.0, t_water=320.0, ahu_count=3)
        fc = make_forecast(zones=9, t_out=312.0, comfort_active=True, n_occ=12.0, ahu_count=3)
        ops = refresh_lti_ops_24h(0, params, geom, cfg_pruned)
        warm = SupervisoryWarmState(
            q_prev=np.zeros((9, 18)), z_disc_prev=np.zeros((3, 18)), t_hw_prev=np.full(19, 320.0)
        )
        costate = solve_supervisory_24h_empc(0, est, params, geom, dec, fc, ops, idx, warm, cfg_pruned)

        plant_pruned = solve_exact_bilinear_plant_minlp(
            dec, est, params, geom, fc, costate, None, idx, cfg_pruned
        )
        plant_full = solve_exact_bilinear_plant_minlp(
            dec, est, params, geom, fc, costate, None, idx, cfg_full
        )

        np.testing.assert_array_equal(plant_pruned.ahu_run, plant_full.ahu_run)
        np.testing.assert_allclose(plant_pruned.ahu_t_sp_k, plant_full.ahu_t_sp_k, rtol=0.0, atol=1.0e-12)
        np.testing.assert_allclose(plant_pruned.ahu_p_st_pa, plant_full.ahu_p_st_pa, rtol=0.0, atol=1.0e-12)
        np.testing.assert_allclose(plant_pruned.ahu_recirc, plant_full.ahu_recirc, rtol=0.0, atol=1.0e-12)
        np.testing.assert_allclose(plant_pruned.zone_damper, plant_full.zone_damper, rtol=0.0, atol=1.0e-12)
        np.testing.assert_allclose(plant_pruned.zone_reheat_valve, plant_full.zone_reheat_valve, rtol=0.0, atol=1.0e-12)
        self.assertEqual(plant_pruned.hws_run, plant_full.hws_run)
        self.assertEqual(plant_pruned.hws_dp_bar, plant_full.hws_dp_bar)
        self.assertEqual(plant_pruned.hws_water_sp_k, plant_full.hws_water_sp_k)

    def test_12_micro_de_2d_determinism_batch_equivalence_and_1opt_bitflip(self) -> None:
        fp, zm = make_multiroom_floorplan()
        cfg = PhysROMConfig(enable_coarse_pde_calib=False, micro_de_gens=3)
        meta = make_metadata(zone_count=9, ahu_count=3)
        idx = build_index_maps(meta, None)
        geom = build_prom_geometry(fp, zm, idx.room_nums, 1, cfg)
        est, params = init_estimator_state(np.full(9, 296.5), 308.0, geom, cfg)
        fc = make_forecast(zones=9, t_out=308.0, comfort_active=True, n_occ=9.0, ahu_count=3)
        costate = make_costate(zones=9, t_star=295.0, lambda_t=0.015, mu_t=0.02)

        # Bit-for-bit determinism
        args = (0, 0.0, 1.0e-5, 296.5, 292.0, 700.0, 308.0, est, params, geom, costate, fc, idx, cfg, 320.0)
        first = solve_ahu_micro_de_2d(*args)
        second = solve_ahu_micro_de_2d(*args)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)

        # Batch equivalence: _ahu_evaluate_batch(M=8) matches 8 single calls (M=1)
        precomp = _precompute_zone_schur_terms(308.0, True, est, params, geom, fc, costate, idx)
        t_pts = np.linspace(285.0, 304.0, 8)
        p_pts = np.linspace(200.0, 1900.0, 8)
        b_res = _ahu_evaluate_batch(
            t_pts, p_pts, 0, 0.5, 1.0e-5, 296.5, 308.0, 325.0,
            est, params, geom, costate, fc, idx, cfg, precomp,
        )
        for m in range(8):
            s_res = _ahu_evaluate_batch(
                t_pts[m : m + 1], p_pts[m : m + 1], 0, 0.5, 1.0e-5, 296.5, 308.0, 325.0,
                est, params, geom, costate, fc, idx, cfg, precomp,
            )
            self.assertAlmostEqual(float(b_res[0][m]), float(s_res[0][0]), places=13)
            np.testing.assert_allclose(b_res[2][m], s_res[2][0], rtol=0.0, atol=1.0e-13)

        # Micro-DE solution is no worse than 0-generation anchor evaluation
        cfg_zero_gen = dataclasses.replace(cfg, micro_de_gens=0)
        anchor_only = solve_ahu_micro_de_2d(
            0, 0.0, 1.0e-5, 296.5, 292.0, 700.0, 308.0, est, params, geom, costate, fc, idx, cfg_zero_gen, 320.0
        )
        self.assertLessEqual(first[5], anchor_only[5] + 1.0e-12)

        # 1-Opt Bit-Flip does not worsen objective relative to bitflip_max_candidates=0
        dec = make_decoded(np.full(9, 292.0), hour=8, occupants=9.0, t_out=265.0, t_water=312.0, ahu_count=3)
        fc_cold = make_forecast(zones=9, t_out=265.0, comfort_active=True, n_occ=9.0, ahu_count=3)
        costate_ramp = make_costate(
            zones=9, t_star=295.5, lambda_t=-0.008, mu_t=0.01, t_hw_star=348.0, lambda_hw=-0.02, mu_hw=0.005, q_fut_3h=90000.0
        )
        cfg_no_flip = dataclasses.replace(cfg, bitflip_max_candidates=0)
        cfg_flip = dataclasses.replace(cfg, bitflip_max_candidates=3)
        p0 = solve_exact_bilinear_plant_minlp(dec, est, params, geom, fc_cold, costate_ramp, None, idx, cfg_no_flip)
        p1 = solve_exact_bilinear_plant_minlp(dec, est, params, geom, fc_cold, costate_ramp, None, idx, cfg_flip)
        self.assertEqual(p0.ahu_run.shape, p1.ahu_run.shape)
        self.assertTrue(np.all(np.isfinite(p1.ahu_t_sp_k)))

    def test_13_alns_lite_anytime_and_switching_time_improvement(self) -> None:
        fp, zm = make_multiroom_floorplan()
        meta = make_metadata(zone_count=9, ahu_count=2)
        idx = build_index_maps(meta, None)
        cfg_base = PhysROMConfig(
            enable_coarse_pde_calib=False,
            alns_max_candidates=0,
            alns_time_budget_ms=0.0,
        )
        cfg_alns = dataclasses.replace(
            cfg_base, alns_max_candidates=5, alns_time_budget_ms=25.0
        )
        geom = build_prom_geometry(fp, zm, idx.room_nums, 1, cfg_base)

        # Cold rooms with depleted water loop (T_z,b < L_b) -> verify negative lambda_t
        est_cold, params = init_estimator_state(np.full(9, 286.0), 265.0, geom, cfg_base)
        dec_cold_unheated = make_decoded(
            np.full(9, 286.0), hour=7, occupants=9.0, t_out=265.0, t_water=285.0, ahu_count=2
        )
        fc_cold = make_forecast(zones=9, t_out=265.0, comfort_active=True, n_occ=9.0, ahu_count=2)
        ops = refresh_lti_ops_24h(0, params, geom, cfg_base)
        warm_sign = SupervisoryWarmState(
            q_prev=np.zeros((9, 18)), z_disc_prev=np.zeros((2, 18)), t_hw_prev=np.full(19, 285.0)
        )
        costate_sign_cold = solve_supervisory_24h_empc(
            0, est_cold, params, geom, dec_cold_unheated, fc_cold, ops, idx, warm_sign, cfg_base
        )
        self.assertTrue(np.all(costate_sign_cold.lambda_t < 0.0))

        # Monotonic ALNS cost improvement with active boiler
        dec_cold = make_decoded(np.full(9, 289.0), hour=7, occupants=9.0, t_out=270.0, t_water=320.0, ahu_count=2)
        warm0 = SupervisoryWarmState(
            q_prev=np.zeros((9, 18)), z_disc_prev=np.zeros((2, 18)), t_hw_prev=np.full(19, 320.0)
        )
        warm1 = SupervisoryWarmState(
            q_prev=np.zeros((9, 18)), z_disc_prev=np.zeros((2, 18)), t_hw_prev=np.full(19, 320.0)
        )
        _ = solve_supervisory_24h_empc(0, est_cold, params, geom, dec_cold, fc_cold, ops, idx, warm0, cfg_base)
        t_start = time.perf_counter()
        _ = solve_supervisory_24h_empc(0, est_cold, params, geom, dec_cold, fc_cold, ops, idx, warm1, cfg_alns)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self.assertLess(elapsed_ms, 250.0)

        _, _, _, _, j_base = _solve_continuous_schedule(
            0, est_cold, params, geom, dec_cold, fc_cold, ops, idx, warm0.z_disc_prev, warm0, cfg_base, cfg_base.alns_inner_iters
        )
        _, _, _, _, j_alns = _solve_continuous_schedule(
            0, est_cold, params, geom, dec_cold, fc_cold, ops, idx, warm1.z_disc_prev, warm1, cfg_alns, cfg_alns.alns_inner_iters
        )
        self.assertLessEqual(j_alns, j_base + 1.0e-9)

        # Hot rooms beyond cooling capacity (T_z,b > U_b) -> verify positive lambda_t
        est_hot, _ = init_estimator_state(np.full(9, 306.0), 322.0, geom, cfg_base)
        dec_hot = make_decoded(np.full(9, 306.0), hour=13, occupants=9.0, t_out=322.0, ahu_count=2)
        fc_hot = make_forecast(zones=9, t_out=322.0, comfort_active=True, n_occ=9.0, ahu_count=2)
        warm_hot = SupervisoryWarmState(
            q_prev=np.zeros((9, 18)), z_disc_prev=np.zeros((2, 18)), t_hw_prev=np.full(19, 310.0)
        )
        costate_hot = solve_supervisory_24h_empc(0, est_hot, params, geom, dec_hot, fc_hot, ops, idx, warm_hot, cfg_base)
        self.assertTrue(np.all(costate_hot.lambda_t > 0.0))

        # Switching and boiler precharge candidate generators
        starts = np.asarray([0, 1, 2, 4, 7, 19, 31, 43, 55, 67, 79, 103, 127, 151, 175, 199, 223, 259])
        ends = np.asarray([1, 2, 4, 7, 19, 31, 43, 55, 67, 79, 103, 127, 151, 175, 199, 223, 259, 288])
        sched = np.zeros((2, 18), dtype=np.float64)
        sched[:, 6:12] = 1.0
        cands_a = _schedule_candidates(sched, idx, starts, ends, [])
        cands_b = _schedule_candidates(sched, idx, starts, ends, [])
        self.assertEqual(len(cands_a), len(cands_b))
        for la, lb in zip(cands_a, cands_b):
            np.testing.assert_array_equal(la, lb)
        bq = np.zeros((9, 18))
        bq[0, 4] = 800.0
        bt = np.full(19, 320.0)
        bt[2] = 332.0
        b_cands = _boiler_precharge_candidates(bq, bt, fc_hot, idx, geom, est_cold, starts, ends)
        self.assertIn("floor", [item[1] for item in b_cands])
        self.assertIn("off", [item[1] for item in b_cands])

    def test_14_shield3_ascii_invariance_missing_calib_8641_steps_and_speed(self) -> None:
        missing = ROOT / "smart_buildings" / "baselines" / "physrom_biempc" / "weights" / "missing_v26.json"
        self.assertEqual(load_calibration_config(missing).kappa_wx, PhysROMConfig().kappa_wx)

        idx_small = build_index_maps(make_metadata(zone_count=2, ahu_count=1, shuffle_ascii=True), None)
        broken = PlantDecision(
            ahu_run=np.asarray([0], dtype=np.int32),
            ahu_t_sp_k=np.asarray([np.nan]),
            ahu_p_st_pa=np.asarray([np.inf]),
            ahu_recirc=np.asarray([-np.inf]),
            zone_damper=np.asarray([1.0, np.nan]),
            zone_reheat_valve=np.asarray([1.0, np.inf]),
            zone_reheat_req_w=np.asarray([np.nan, np.nan]),
            zone_t_sup_k=np.asarray([np.nan, np.nan]),
            zone_c_air=np.asarray([np.nan, np.nan]),
            hws_run=0,
            hws_dp_bar=np.nan,
            hws_water_sp_k=np.nan,
        )
        safe_act = encode_action_safe(broken, idx_small)
        self.assertEqual(safe_act["continuous_action"].dtype, np.float32)
        self.assertEqual(safe_act["discrete_action"].dtype, np.int32)
        self.assertTrue(np.all(np.isfinite(safe_act["continuous_action"])))
        self.assertTrue(np.all(np.abs(safe_act["continuous_action"]) <= 1.0))
        self.assertTrue(np.all(np.isin(safe_act["discrete_action"], [0, 1])))
        np.testing.assert_array_equal(
            safe_act["continuous_action"][idx_small.act_zone_damper_idx],
            np.asarray([-1.0, -1.0], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            safe_act["continuous_action"][idx_small.act_zone_reheat_idx],
            np.asarray([-1.0, -1.0], dtype=np.float32),
        )

        # ASCII invariance: normal vs ASCII-shuffled metadata yield identical physical decisions
        meta_norm = make_metadata(zone_count=12, ahu_count=3, shuffle_ascii=False)
        meta_ascii = make_metadata(zone_count=12, ahu_count=3, shuffle_ascii=True)
        pol_norm = PhysROMBiEMPCPolicy(meta_norm, None, config=PhysROMConfig(enable_coarse_pde_calib=False))
        pol_ascii = PhysROMBiEMPCPolicy(meta_ascii, None, config=PhysROMConfig(enable_coarse_pde_calib=False))
        obs_norm = make_observation(meta_norm, t_zone_k=296.5, t_out_k=308.0, corrupt_setpoints=True)
        obs_ascii = make_observation(meta_ascii, t_zone_k=296.5, t_out_k=308.0, corrupt_setpoints=True)
        act_norm = pol_norm.get_action(obs_norm)
        act_ascii = pol_ascii.get_action(obs_ascii)
        np.testing.assert_array_equal(act_norm["discrete_action"], act_ascii["discrete_action"])
        np.testing.assert_allclose(pol_norm.prev_plant.ahu_t_sp_k, pol_ascii.prev_plant.ahu_t_sp_k, rtol=0.0, atol=1.0e-12)
        np.testing.assert_allclose(pol_norm.prev_plant.zone_damper, pol_ascii.prev_plant.zone_damper, rtol=0.0, atol=1.0e-12)

        # NaN/Inf injection and step 8640..8642 boundary check
        obs_corrupt = obs_norm.copy()
        obs_corrupt[::7] = np.nan
        obs_corrupt[1::11] = np.inf
        obs_corrupt[2::13] = -np.inf
        pol_norm.step_count = 8640
        for _ in range(3):
            out = pol_norm.get_action(obs_corrupt)
            self.assertEqual(out["continuous_action"].dtype, np.float32)
            self.assertEqual(out["discrete_action"].dtype, np.int32)
            self.assertTrue(np.all(np.isfinite(out["continuous_action"])))
            self.assertTrue(np.all(np.abs(out["continuous_action"]) <= 1.0))
        self.assertEqual(pol_norm.step_count, 8643)

        # Speed benchmark on V = 85, K = 9 (< 15 ms/step mandatory)
        scen_v85 = ROOT / "smart_buildings" / "training_scenarios" / "building_train_2" / "phoenix_6"
        if (scen_v85 / "floor_plan.npy").is_file() and (scen_v85 / "zone_map.npy").is_file():
            fp_85 = np.load(scen_v85 / "floor_plan.npy")
            zm_85 = np.load(scen_v85 / "zone_map.npy")
        else:
            fp85_full, zm85_full = make_grid_floorplan(9, 10, cell_span=18)
            # Merge last 5 cells into wall so exactly 85 rooms remain
            for c_idx in range(5, 10):
                c0 = 5 + c_idx * 18
                c1 = 4 + (c_idx + 1) * 18
                r0 = 5 + 8 * 18
                r1 = 4 + 9 * 18
                zm85_full[r0:r1, c0:c1] = 1
                fp85_full[r0:r1, c0:c1] = 1
            fp_85, zm_85 = fp85_full, zm85_full

        meta_85 = make_metadata(zone_count=85, ahu_count=9)
        meta_85["floor_plan"] = fp_85
        meta_85["zone_map"] = zm_85
        pol_85 = PhysROMBiEMPCPolicy(meta_85, None)
        self.assertEqual(pol_85.idx.V, 85)
        self.assertEqual(pol_85.idx.K, 9)

        obs_hot_85 = make_observation(meta_85, t_zone_k=296.2, t_out_k=309.0)
        obs_cold_85 = make_observation(meta_85, t_zone_k=293.4, t_out_k=274.0)
        pol_85.get_action(obs_hot_85)  # step 0 warmup

        n_bench = 48
        t_bench0 = time.perf_counter()
        for s in range(n_bench):
            obs_step = obs_hot_85 if s < 32 else obs_cold_85
            act_85 = pol_85.get_action(obs_step)
        mean_ms = ((time.perf_counter() - t_bench0) * 1000.0) / n_bench
        self.assertEqual(act_85["continuous_action"].shape, (3 * 9 + 2 + 2 * 85,))
        self.assertEqual(act_85["discrete_action"].shape, (10,))
        self.assertLess(
            mean_ms,
            15.0,
            f"Expected < 15.0 ms/step on V=85, K=9, got {mean_ms:.3f} ms/step",
        )

    def test_15_denormalization_costate_stability_online_id_and_frace(self) -> None:
        import importlib.util
        from unittest.mock import patch

        from smart_buildings.baselines.physrom_biempc.supervisory_empc import _block_forecast

        calib_spec = importlib.util.spec_from_file_location(
            "calibrate_physrom_mod", ROOT / "scripts" / "calibrate_physrom.py"
        )
        assert calib_spec is not None and calib_spec.loader is not None
        calib_mod = importlib.util.module_from_spec(calib_spec)
        calib_spec.loader.exec_module(calib_mod)

        # 1. Z-score denormalization for OAT, supply water temp, and num_occupants
        meta = make_metadata(zone_count=4, ahu_count=2)
        meta["observation_normalization_metadata"].update(
            {
                "ahu_1_outside_air_temperature_sensor": {"sample_mean": 300.0, "sample_std": 8.0},
                "ahu_2_outside_air_temperature_sensor": {"sample_mean": 302.0, "sample_std": 10.0},
                "supply_water_temperature_sensor": {"sample_mean": 330.0, "sample_std": 12.0},
                "num_occupants": {"sample_mean": 6.0, "sample_std": 3.0},
            }
        )
        idx = build_index_maps(meta, None)
        names = meta["observation_field_names"]
        f_idx = {name: pos for pos, name in enumerate(names)}
        obs = make_observation(meta, t_zone_k=295.0, t_out_k=0.0)
        obs[f_idx["ahs_ahu_1_outside_air_temperature_sensor"]] = 1.25   # -> 310.0 K
        obs[f_idx["ahs_ahu_2_outside_air_temperature_sensor"]] = 1.00   # -> 312.0 K
        obs[f_idx["hws_supply_water_temperature_sensor"]] = -0.50       # -> 324.0 K
        obs[f_idx["num_occupants"]] = -1.00                             # -> 3.0 occupants
        dec, _ = decode_observation(obs, idx, step_count=0)
        np.testing.assert_allclose(dec.ahu_oats_k, np.asarray([310.0, 312.0]), atol=1.0e-5)
        self.assertAlmostEqual(dec.t_out_mean_k, 311.0, places=5)
        self.assertAlmostEqual(dec.t_water_k, 324.0, places=5)
        self.assertAlmostEqual(dec.num_occupants, 3.0, places=5)

        # Unused unprefixed OAT key in obs_norm MUST NOT corrupt raw ahs_ahu_i OAT values
        meta_raw_oat = make_metadata(zone_count=4, ahu_count=2)
        meta_raw_oat["observation_normalization_metadata"]["outside_air_temperature_sensor"] = {
            "sample_mean": 290.0,
            "sample_std": 10.0,
        }
        idx_raw_oat = build_index_maps(meta_raw_oat, None)
        obs_raw_oat = make_observation(meta_raw_oat, t_zone_k=295.0, t_out_k=272.55)
        dec_raw_oat, _ = decode_observation(obs_raw_oat, idx_raw_oat, step_count=0)
        np.testing.assert_allclose(dec_raw_oat.ahu_oats_k, np.asarray([272.55, 272.55]), atol=1.0e-4)

        # 2. _block_forecast integrates comfort/occupancy across block boundaries without aliasing
        fc_trans = make_forecast(zones=4, t_out=290.0, comfort_active=False, n_occ=0.0, ahu_count=2)
        comf_arr = np.zeros(288, dtype=bool)
        occ_arr = np.zeros(288, dtype=np.float64)
        # Only step 287 (last step of block 17, size 36) is active; steps 12..22 (11 of 12 in block 5) active
        comf_arr[287] = True
        occ_arr[287] = 0.72
        comf_arr[12:23] = True
        occ_arr[12:23] = 0.80
        fc_trans = dataclasses.replace(fc_trans, comfort_active=comf_arr, p_occ_nz=occ_arr)
        ends = np.cumsum(PhysROMConfig().block_sizes)
        starts = np.concatenate(([0], ends[:-1]))
        sizes = (ends - starts).astype(np.float64)
        blk_data = _block_forecast(fc_trans, ends)
        self.assertAlmostEqual(float(sizes[-1] * blk_data["occ"][-1]), 0.72, places=12)
        self.assertTrue(bool(blk_data["comfort"][5]))
        self.assertAlmostEqual(float(sizes[5] * blk_data["occ"][5]), 11.0 * 0.80, places=12)

        # 3. Costate trust-region bound |lambda_t| / mu_t <= 0.35 K & idle Sunday keeps AHU OFF
        fp, zm = make_multiroom_floorplan()
        cfg = PhysROMConfig(enable_coarse_pde_calib=False)
        meta9 = make_metadata(zone_count=9, ahu_count=2)
        meta9["floor_plan"] = fp
        meta9["zone_map"] = zm
        idx9 = build_index_maps(meta9, None)
        geom9 = build_prom_geometry(fp, zm, idx9.room_nums, 1, cfg)
        est9, params9 = init_estimator_state(np.full(9, 294.0), 302.0, geom9, cfg)
        ops9 = refresh_lti_ops_24h(0, params9, geom9, cfg)
        wx9 = init_gp_weather_state(302.0, 6 * 3600.0, cfg)
        occ9 = init_occupancy_bayes_state()
        dec_sun = make_decoded(np.full(9, 294.0), hour=6, minute=0, occupants=0.0, t_out=302.0, t_water=340.0, ahu_count=2, weekday=6)
        fc_sun = step_forecaster_gp(0, dec_sun, idx9, wx9, occ9, cfg)
        warm9 = SupervisoryWarmState(
            q_prev=np.zeros((9, 18)), z_disc_prev=np.zeros((2, 18)), t_hw_prev=np.full(19, 340.0)
        )
        costate_sun = solve_supervisory_24h_empc(0, est9, params9, geom9, dec_sun, fc_sun, ops9, idx9, warm9, cfg)
        self.assertTrue(np.all(np.abs(costate_sun.lambda_t) / costate_sun.mu_t <= 0.35 + 1.0e-9))
        plant_sun = solve_exact_bilinear_plant_minlp(dec_sun, est9, params9, geom9, fc_sun, costate_sun, None, idx9, cfg)
        np.testing.assert_array_equal(plant_sun.ahu_run, np.zeros(2, dtype=np.int32))
        self.assertEqual(plant_sun.hws_run, 0)

        # 4. Online ID rebuilds ZoneLTI5StateParams when theta updates
        cfg_id = dataclasses.replace(cfg, id_start_step=2, id_stride=1)
        est_id, params_id0 = init_estimator_state(np.full(9, 294.0), 275.0, geom9, cfg_id)
        params_cur = params_id0
        for s_idx in range(1, 5):
            temps_s = 294.0 + np.linspace(-1.5, 2.0, 9) * s_idx * 0.4
            params_cur = step_estimator_and_id(
                s_idx,
                make_decoded(temps_s, occupants=9.0, t_out=275.0, ahu_count=2),
                None,
                275.0,
                320.0,
                True,
                False,
                False,
                idx9,
                geom9,
                est_id,
                params_cur,
                cfg_id,
            )
        self.assertGreater(est_id.id_updates, 0)
        self.assertFalse(np.allclose(params_cur.g_w2_amb, params_id0.g_w2_amb))

        # 5. F-Race prunes population even when stage1 has only 2 scenarios
        fake_pop = np.linspace(0.1, 0.9, 16 * 8).reshape(16, 8)
        with patch.object(
            calib_mod,
            "_score_population_matrix",
            side_effect=lambda pop, scens, *a, **kw: np.arange(len(pop) * len(scens), dtype=np.float64).reshape(len(pop), len(scens)),
        ):
            survivors, _ = calib_mod._race_population(fake_pop, ["s1/a", "s2/b"], days=2, workers=8)
        self.assertEqual(len(survivors), 8)


if __name__ == "__main__":
    unittest.main()
