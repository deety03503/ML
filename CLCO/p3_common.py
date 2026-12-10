from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
BASELINE_ROOT = PROJECT_ROOT / "baseline"
DEFAULT_NOTEBOOK = PROJECT_ROOT / "ml-clco-t.ipynb"


def load_policy_namespace(notebook_path: Path | str = DEFAULT_NOTEBOOK) -> dict[str, Any]:
    notebook_path = Path(notebook_path)
    if str(BASELINE_ROOT) not in sys.path:
        sys.path.insert(0, str(BASELINE_ROOT))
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
    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
    )

    config_path = Path(config_path)
    namespace["P3_ENABLE_ONLINE_ID"] = bool(online_id)
    namespace["P3_ENABLE_PRIMAL_DUAL"] = bool(primal_dual)
    env = load_hybrid_environment(config_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, config_path.parent)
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
    with scenarios_json.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    entries = data.get("scenarios", data) if isinstance(data, dict) else data
    paths = []
    for entry in entries:
        candidate = Path(entry["config"] if isinstance(entry, dict) else entry)
        if not candidate.is_absolute():
            candidate = project_root / candidate
        if not candidate.exists():
            raise FileNotFoundError(candidate)
        paths.append(candidate)
    return paths
