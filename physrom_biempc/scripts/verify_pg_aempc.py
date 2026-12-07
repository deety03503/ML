"""Protocol verification and latency benchmark on real simulator scenarios."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
from gymnasium import spaces

_REPO_ROOT = Path(__file__).resolve().parents[1]
_KAGGLE_DIR = _REPO_ROOT / "kaggle_evaluation"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_KAGGLE_DIR) not in sys.path:
    sys.path.insert(0, str(_KAGGLE_DIR))

from remote_game_drivers.core.base_classes import find_non_action  # noqa: E402
from smart_buildings_inference_server import BUILDING_META_DATA, PolicyAgent  # noqa: E402

from smart_buildings import evaluate  # noqa: E402
from submission import SubmissionPolicy  # noqa: E402


def run_protocol_and_latency(
    scenario_rel: str = "building_train_2/phoenix_6",
    second_scenario_rel: str = "building_train_1/fairbanks_1",
    steps_main: int = 500,
    steps_second: int = 40,
) -> dict[str, float]:
    """Run PolicyAgent protocol and measure __init__ + get_action latency."""
    scenarios_root = _REPO_ROOT / "smart_buildings" / "training_scenarios"
    dir1 = scenarios_root / scenario_rel
    dir2 = scenarios_root / second_scenario_rel

    agent = PolicyAgent(SubmissionPolicy)

    def _run_one(scenario_dir: Path, n_steps: int) -> tuple[float, np.ndarray, float, int, int]:
        orig_cwd = os.getcwd()
        try:
            os.chdir(_REPO_ROOT)
            env = evaluate.load_hybrid_environment(scenario_dir / "config.gin")
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta = evaluate.create_building_meta_data(env, scenario_dir)
            obs, _ = env.reset()
        finally:
            os.chdir(orig_cwd)

        k_ahus = len(meta["temp_indices"])
        v_zones = len(meta["zone_action_indices"])
        raw_spec = env.action_spec()
        action_space = spaces.Dict(
            {
                "continuous_action": spaces.Box(
                    -1.0,
                    1.0,
                    shape=tuple(raw_spec["continuous_action"].shape),
                    dtype=np.float32,
                ),
                "discrete_action": spaces.Box(
                    0,
                    1,
                    shape=tuple(raw_spec["discrete_action"].shape),
                    dtype=np.int32,
                ),
            }
        )

        t_init0 = time.perf_counter()
        act0 = agent.choose_action(action_space, obs, info={BUILDING_META_DATA: meta})
        t_init_ms = (time.perf_counter() - t_init0) * 1000.0
        bad0 = find_non_action(act0)
        if bad0 is not None:
            raise AssertionError(f"Invalid action at step 0 in {scenario_dir}: {bad0}")

        step_times_ms: list[float] = []
        rewards: list[float] = []
        obs, reward, terminated, truncated, _ = env.step(act0)
        rewards.append(float(reward))

        for k in range(1, n_steps):
            if terminated or truncated:
                break
            t0 = time.perf_counter()
            act = agent.choose_action(action_space, obs, info={})
            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_times_ms.append(dt_ms)

            bad = find_non_action(act)
            if bad is not None:
                raise AssertionError(f"Invalid action at step {k} in {scenario_dir}: {bad}")
            obs, reward, terminated, truncated, _ = env.step(act)
            rewards.append(float(reward))

        env.close()
        times_arr = np.asarray(step_times_ms, dtype=np.float64)
        mean_rew = float(np.mean(rewards))
        return t_init_ms, times_arr, mean_rew, k_ahus, v_zones

    init_ms_1, times_1, rew_1, k1, v1 = _run_one(dir1, steps_main)
    init_ms_2, times_2, rew_2, k2, v2 = _run_one(dir2, steps_second)

    stats = {
        "scenario_1": scenario_rel,
        "K_1": k1,
        "V_1": v1,
        "init_and_step0_ms_1": round(init_ms_1, 3),
        "mean_step_ms_1": round(float(np.mean(times_1)), 4),
        "p95_step_ms_1": round(float(np.percentile(times_1, 95)), 4),
        "p99_step_ms_1": round(float(np.percentile(times_1, 99)), 4),
        "max_step_ms_1": round(float(np.max(times_1)), 4),
        "mean_reward_1": round(rew_1, 6),
        "scenario_2": second_scenario_rel,
        "K_2": k2,
        "V_2": v2,
        "init_and_step0_ms_2": round(init_ms_2, 3),
        "mean_step_ms_2": round(float(np.mean(times_2)), 4),
        "mean_reward_2": round(rew_2, 6),
    }
    print("=== PG-AEMPC Protocol & Latency Report ===")
    for key, val in stats.items():
        print(f"  {key}: {val}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario1", default="building_train_2/phoenix_6")
    parser.add_argument("--scenario2", default="building_train_1/fairbanks_1")
    parser.add_argument("--steps1", type=int, default=500)
    parser.add_argument("--steps2", type=int, default=40)
    args = parser.parse_args()
    run_protocol_and_latency(
        scenario_rel=args.scenario1,
        second_scenario_rel=args.scenario2,
        steps_main=args.steps1,
        steps_second=args.steps2,
    )
