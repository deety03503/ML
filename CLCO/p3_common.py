from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PROJECT_ROOT.parent
SMART_BUILDINGS_ROOT = REPOSITORY_ROOT / "smart_buildings"
DEFAULT_NOTEBOOK = PROJECT_ROOT / "ml-clco-t.ipynb"


def load_policy_namespace(notebook_path: Path | str = DEFAULT_NOTEBOOK) -> dict[str, Any]:
    notebook_path = Path(notebook_path)
    if str(REPOSITORY_ROOT) not in sys.path:
        sys.path.insert(0, str(REPOSITORY_ROOT))
    with notebook_path.open("r", encoding="utf-8") as handle:
        notebook = json.load(handle)

    namespace: dict[str, Any] = {"__name__": "clco_p3_notebook"}
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if "SmartBuildingsInferenceServer(Submission).run(" in source:
            continue
        exec(compile(source, str(notebook_path), "exec"), namespace)
    if "clco_lean" not in namespace:
        raise RuntimeError(f"Could not load clco_lean from {notebook_path}")
    return namespace


def prior_from_json(data: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        "W": np.asarray(data["W"], dtype=float),
        "b": np.asarray(data["b"], dtype=float),
    }


def prior_to_json(prior: dict[str, np.ndarray]) -> dict[str, list[list[float]] | list[float]]:
    return {
        "W": np.asarray(prior["W"], dtype=float).tolist(),
        "b": np.asarray(prior["b"], dtype=float).tolist(),
    }


def validate_action(action: dict[str, np.ndarray], action_spec) -> tuple[np.ndarray, np.ndarray]:
    continuous = np.asarray(action["continuous_action"], dtype=np.float32)
    discrete = np.asarray(action["discrete_action"], dtype=np.int32)
    expected_continuous = tuple(action_spec["continuous_action"].shape)
    expected_discrete = tuple(action_spec["discrete_action"].shape)
    if continuous.shape != expected_continuous or discrete.shape != expected_discrete:
        raise ValueError(
            f"Unexpected action shapes: continuous={continuous.shape}, discrete={discrete.shape}"
        )
    if not np.all(np.isfinite(continuous)):
        raise ValueError("Continuous action contains NaN/Inf")
    if np.any(continuous < -1.0) or np.any(continuous > 1.0):
        raise ValueError("Continuous action outside [-1, 1]")
    if np.any((discrete != 0) & (discrete != 1)):
        raise ValueError("Discrete action contains values outside {0, 1}")
    return continuous, discrete


def _load_hybrid_environment(config_path: Path):
    import gin
    from smart_buildings.smart_control.environment import hybrid_action_environment
    from smart_buildings.smart_control.reward import electricity_energy_cost  # noqa: F401
    from smart_buildings.smart_control.reward import natural_gas_energy_cost  # noqa: F401
    from smart_buildings.smart_control.reward import setpoint_energy_carbon_regret  # noqa: F401
    from smart_buildings.smart_control.simulator import air_handler  # noqa: F401
    from smart_buildings.smart_control.simulator import boiler  # noqa: F401
    from smart_buildings.smart_control.simulator import building  # noqa: F401
    from smart_buildings.smart_control.simulator import hot_water_system  # noqa: F401
    from smart_buildings.smart_control.simulator import hvac_floorplan_based  # noqa: F401
    from smart_buildings.smart_control.simulator import pump  # noqa: F401
    from smart_buildings.smart_control.simulator import randomized_arrival_departure_occupancy  # noqa: F401
    from smart_buildings.smart_control.simulator import setpoint_schedule  # noqa: F401
    from smart_buildings.smart_control.simulator import simulator_building  # noqa: F401
    from smart_buildings.smart_control.simulator import simulator_flexible_floor_plan  # noqa: F401
    from smart_buildings.smart_control.simulator import stochastic_convection_simulator  # noqa: F401
    from smart_buildings.smart_control.simulator import weather_controller  # noqa: F401
    from smart_buildings.smart_control.utils import bounded_action_normalizer  # noqa: F401
    from smart_buildings.smart_control.utils import environment_utils  # noqa: F401
    from smart_buildings.smart_control.utils import observation_normalizer  # noqa: F401

    previous_cwd = Path.cwd()
    try:
        os.chdir(REPOSITORY_ROOT)
        gin.clear_config()
        with gin.unlock_config():
            gin.parse_config_file(str(config_path))
        return hybrid_action_environment.HybridActionEnvironment()
    finally:
        os.chdir(previous_cwd)


def _create_building_meta_data(env, output_dir: Path) -> dict[str, Any]:
    action_spec = env.action_spec()
    continuous_indices: dict[str, list[int]] = {
        "temp_indices": [],
        "pressure_indices": [],
        "water_indices": [],
        "recirculation_indices": [],
    }
    zone_action_indices: dict[str, dict[str, int]] = {}
    continuous_index = 0
    for device, action_name in env._device_action_tuples:
        if "run_command" in action_name:
            continue
        if "supply_air_temperature" in action_name:
            continuous_indices["temp_indices"].append(continuous_index)
        elif "supply_water_temperature_setpoint" in action_name:
            continuous_indices["water_indices"].append(continuous_index)
        elif action_name in {
            "supply_air_damper_percentage_command",
            "reheat_valve_percentage_command",
        }:
            zone_action_indices.setdefault(device, {})[action_name] = continuous_index
        elif "recirculation" in action_name:
            continuous_indices["recirculation_indices"].append(continuous_index)
        elif "pressure" in action_name:
            continuous_indices["pressure_indices"].append(continuous_index)
        else:
            continuous_indices["pressure_indices"].append(continuous_index)
        continuous_index += 1

    ahu_zone_assignments = {
        ahu.device_id(): list(rooms)
        for ahu, rooms in env.building.simulator._hvac.air_handler.ahu_zones_map.items()
    }
    zone_map_path = output_dir / "zone_map.npy"
    if not zone_map_path.exists():
        raise FileNotFoundError(zone_map_path)
    schedule = env.building.simulator._hvac.schedule
    return {
        "n_discrete_action": int(action_spec["discrete_action"].shape[0]),
        "n_continuous_action": int(action_spec["continuous_action"].shape[0]),
        **continuous_indices,
        "zone_action_indices": zone_action_indices,
        "observation_field_names": list(env.field_names),
        "zone_map": np.load(zone_map_path),
        "ahu_zone_assignments": ahu_zone_assignments,
        "morning_start_hour": schedule.morning_start_hour,
        "evening_start_hour": schedule.evening_start_hour,
        "comfort_temp_window": schedule.comfort_temp_window,
        "observation_normalization_metadata": {
            key: {
                "sample_mean": value.sample_mean,
                "sample_variance": value.sample_variance,
                "sample_std": float(np.sqrt(value.sample_variance)),
            }
            for key, value in env.observation_normalizer._normalization_constants.items()
        },
        "action_normalization_metadata": {
            str(name): {
                "min_native_value": float(normalizer.min_native_value),
                "max_native_value": float(normalizer.max_native_value),
                "min_normalized_value": float(normalizer.min_normalized_value),
                "max_normalized_value": float(normalizer.max_normalized_value),
            }
            for name, normalizer in env.action_normalizers.items()
        },
    }


def run_scenario(
    config_path: Path | str,
    namespace: dict[str, Any],
    prior: dict[str, np.ndarray] | None,
    *,
    online_id: bool,
    primal_dual: bool,
    num_steps: int,
    collect_components: bool = False,
    collect_timings: bool = False,
    policy_instance: Any | None = None,
) -> dict[str, Any]:
    config_path = Path(config_path)
    namespace["P3_ENABLE_ONLINE_ID"] = bool(online_id)
    namespace["P3_ENABLE_PRIMAL_DUAL"] = bool(primal_dual)
    env = _load_hybrid_environment(config_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = _create_building_meta_data(env, config_path.parent)
    action_spec = env.action_spec()
    policy = policy_instance or namespace["clco_lean"](meta, action_spec)
    if policy_instance is not None:
        policy.reset()
    if prior is not None:
        policy._p3_prior_override = {
            "W": np.asarray(prior["W"], dtype=float).copy(),
            "b": np.asarray(prior["b"], dtype=float).copy(),
        }

    obs, _ = env.reset()
    rewards: list[float] = []
    components: list[dict[str, float]] = []
    timings_ms: list[float] = []
    for _ in range(num_steps):
        started = time.perf_counter_ns() if collect_timings else 0
        action = policy.get_action(np.asarray(obs))
        if collect_timings:
            timings_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
        continuous, discrete = validate_action(action, action_spec)
        obs, reward, terminated, truncated, _ = env.step(
            {
                "continuous_action": continuous,
                "discrete_action": discrete,
            }
        )
        reward_value = float(reward)
        if not np.isfinite(reward_value):
            raise ValueError(f"Non-finite reward in {config_path}")
        rewards.append(reward_value)
        if collect_components:
            _, response = env.get_reward_info_and_response()
            components.append(
                {
                    "normalized_productivity_regret": float(response.normalized_productivity_regret),
                    "normalized_energy_cost": float(response.normalized_energy_cost),
                    "normalized_carbon_emission": float(response.normalized_carbon_emission),
                }
            )
        if terminated or truncated:
            break

    if not rewards:
        raise RuntimeError(f"No reward recorded for {config_path}")
    return {
        "rewards": rewards,
        "components": components,
        "timings_ms": timings_ms,
        "num_steps": len(rewards),
        "policy": policy,
    }


def scenario_config_paths(scenarios_json: Path | str, project_root: Path = PROJECT_ROOT) -> list[Path]:
    scenarios_json = Path(scenarios_json)
    if not scenarios_json.is_absolute():
        candidates = (
            scenarios_json,
            project_root / scenarios_json,
            REPOSITORY_ROOT / scenarios_json,
        )
        scenarios_json = next(
            (path for path in candidates if path.is_file()),
            candidates[0],
        )
    if not scenarios_json.is_file():
        raise FileNotFoundError(scenarios_json)

    with scenarios_json.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    entries = data.get("scenarios", data) if isinstance(data, dict) else data
    paths = []
    for entry in entries:
        candidate = Path(entry["config"] if isinstance(entry, dict) else entry)
        if not candidate.is_absolute():
            candidates = (
                candidate,
                project_root / candidate,
                REPOSITORY_ROOT / candidate,
            )
            resolved = next((path for path in candidates if path.is_file()), None)
            if resolved is None and candidate.parts[:2] == ("baseline", "smart_buildings"):
                resolved = REPOSITORY_ROOT.joinpath(*candidate.parts[1:])
            candidate = resolved if resolved is not None else candidates[0]
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        paths.append(candidate.resolve())
    return paths
