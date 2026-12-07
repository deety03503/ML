#!/usr/bin/env python3
"""Protocol, per-layer latency profiling, and baseline comparison for PhysROM-BiEMPC."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = PROJECT_ROOT / "kaggle_evaluation"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(KAGGLE_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_DIR))

DEFAULT_SCENARIOS = (
    "building_train_1/fairbanks_1",
    "building_train_2/phoenix_6",
    "building_train_2/denver_7",
    "building_train_2/singapore_8",
    "building_train_1/atlanta_2",
)


def profile_physrom_layers(scenario: str, n_steps: int) -> dict[str, float]:
    from smart_buildings import evaluate
    from smart_buildings.baselines.physrom_biempc import PhysROMBiEMPCPolicy
    from smart_buildings.baselines.physrom_biempc.estimator_id import (
        init_estimator_state,
        step_estimator_and_id,
    )
    from smart_buildings.baselines.physrom_biempc.forecaster_gp import (
        init_gp_weather_state,
        init_occupancy_bayes_state,
        step_forecaster_gp,
    )
    from smart_buildings.baselines.physrom_biempc.mapping import decode_observation
    from smart_buildings.baselines.physrom_biempc.plant_minlp import (
        solve_exact_bilinear_plant_minlp,
    )
    from smart_buildings.baselines.physrom_biempc.policy import encode_action_safe
    from smart_buildings.baselines.physrom_biempc.supervisory_empc import (
        refresh_lti_ops_24h,
        solve_supervisory_24h_empc,
    )

    scenario_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / scenario
    original_cwd = os.getcwd()
    try:
        os.chdir(PROJECT_ROOT)
        env = evaluate.load_hybrid_environment(scenario_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        metadata = evaluate.create_building_meta_data(env, scenario_dir)
        action_spec = env.action_spec()
        obs, _ = env.reset()

        t_init0 = time.perf_counter()
        pol = PhysROMBiEMPCPolicy(metadata, action_spec)
        turn0_ms = (time.perf_counter() - t_init0) * 1000.0

        t_tier1: list[float] = []
        t_tier2: list[float] = []
        t_tier3: list[float] = []
        t_tier4: list[float] = []
        t_total: list[float] = []

        for step in range(n_steps):
            t0 = time.perf_counter()
            dec, obs_clean = decode_observation(
                obs, pol.idx, pol.step_count, pol.prev_obs_clean
            )
            pol.prev_obs_clean = obs_clean
            if pol.est is None or pol.wx_state is None:
                pol.est, pol.params = init_estimator_state(
                    dec.zone_temps_k, dec.t_out_mean_k, pol.geom, pol.cfg
                )
                pol.wx_state = init_gp_weather_state(
                    dec.t_out_mean_k, dec.sec_of_day, pol.cfg
                )
                pol.occ_state = init_occupancy_bayes_state()

            t2_0 = time.perf_counter()
            fc = step_forecaster_gp(
                pol.step_count, dec, pol.idx, pol.wx_state, pol.occ_state, pol.cfg
            )
            dt2 = (time.perf_counter() - t2_0) * 1000.0

            t1_0 = time.perf_counter()
            if pol.step_count > 0:
                pol.params = step_estimator_and_id(
                    pol.step_count,
                    dec,
                    pol.prev_plant,
                    pol.prev_t_out,
                    pol.prev_t_w,
                    pol.prev_comfort_now,
                    fc.occ_holiday_active,
                    fc.afternoon_empty_locked,
                    pol.idx,
                    pol.geom,
                    pol.est,
                    pol.params,
                    pol.cfg,
                )
            dt1 = (time.perf_counter() - t1_0) * 1000.0

            t3_0 = time.perf_counter()
            pol.ops = refresh_lti_ops_24h(
                pol.step_count, pol.params, pol.geom, pol.cfg, pol.ops
            )
            regime = (dec.weekday, dec.comfort_now, dec.hws_run_obs)
            if (
                pol.costate is None
                or pol.step_count % pol.cfg.supervisory_stride == 0
                or pol.warm_state.last_regime_key != regime
            ):
                pol.costate = solve_supervisory_24h_empc(
                    pol.step_count,
                    pol.est,
                    pol.params,
                    pol.geom,
                    dec,
                    fc,
                    pol.ops,
                    pol.idx,
                    pol.warm_state,
                    pol.cfg,
                )
            dt3 = (time.perf_counter() - t3_0) * 1000.0

            t4_0 = time.perf_counter()
            plant = solve_exact_bilinear_plant_minlp(
                dec,
                pol.est,
                pol.params,
                pol.geom,
                fc,
                pol.costate,
                pol.prev_plant,
                pol.idx,
                pol.cfg,
            )
            action = encode_action_safe(plant, pol.idx)
            dt4 = (time.perf_counter() - t4_0) * 1000.0

            pol.prev_plant = plant
            pol.prev_t_out = dec.t_out_mean_k
            pol.prev_t_w = dec.t_water_k
            pol.prev_comfort_now = dec.comfort_now
            pol.step_count += 1
            dt_tot = (time.perf_counter() - t0) * 1000.0

            if step > 0:
                t_tier1.append(dt1)
                t_tier2.append(dt2)
                t_tier3.append(dt3)
                t_tier4.append(dt4)
                t_total.append(dt_tot)

            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        env.close()
    finally:
        os.chdir(original_cwd)

    summary = {
        "V": int(pol.idx.V),
        "K": int(pol.idx.K),
        "turn0_init_ms": turn0_ms,
        "tier1_ms": float(np.mean(t_tier1)) if t_tier1 else 0.0,
        "tier2_ms": float(np.mean(t_tier2)) if t_tier2 else 0.0,
        "tier3_amortized_ms": float(np.mean(t_tier3)) if t_tier3 else 0.0,
        "tier4_ms": float(np.mean(t_tier4)) if t_tier4 else 0.0,
        "total_step_ms": float(np.mean(t_total)) if t_total else 0.0,
    }
    print(
        f"[profile] {scenario} (V={summary['V']}, K={summary['K']}) "
        f"turn0={summary['turn0_init_ms']:.1f}ms | "
        f"T1={summary['tier1_ms']:.3f}ms T2={summary['tier2_ms']:.3f}ms "
        f"T3={summary['tier3_amortized_ms']:.3f}ms T4={summary['tier4_ms']:.3f}ms "
        f"=> total={summary['total_step_ms']:.3f}ms/step",
        flush=True,
    )
    return summary


def _run_policy(
    scenario_dir: Path,
    policy_name: str,
    policy_class: type[Any],
    n_steps: int,
    use_agent_protocol: bool,
) -> dict[str, float | int | str]:
    from remote_game_drivers.core.base_classes import find_non_action
    from smart_buildings_inference_server import BUILDING_META_DATA, PolicyAgent
    from smart_buildings import evaluate
    from smart_buildings.baselines.physrom_biempc.mapping import build_index_maps

    env = evaluate.load_hybrid_environment(scenario_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    metadata = evaluate.create_building_meta_data(env, scenario_dir)
    action_spec = env.action_spec()
    idx = build_index_maps(metadata, action_spec)
    obs, _ = env.reset()
    if use_agent_protocol:
        controller: Any = PolicyAgent(policy_class)
        controller_kind = "agent"
    else:
        controller = policy_class(metadata, action_spec)
        controller_kind = "direct"

    actions: list[float] = []
    rewards: list[float] = []
    prod_regret = 0.0
    energy_cost = 0.0
    carbon = 0.0
    ahu_on_actions = 0
    total_ahu_actions = 0
    holiday_steps = 0
    init_ms = 0.0
    for step in range(n_steps):
        start = time.perf_counter()
        if controller_kind == "agent":
            info = {BUILDING_META_DATA: metadata} if step == 0 else {}
            action = controller.choose_action(action_spec, obs, info=info)
        else:
            action = controller.get_action(obs)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if step == 0:
            init_ms = elapsed_ms
        else:
            actions.append(elapsed_ms)
        invalid = find_non_action(action)
        if invalid is not None:
            raise AssertionError(f"Invalid action in {scenario_dir}, {policy_name}, step {step}: {invalid}")
        continuous = np.asarray(action["continuous_action"])
        discrete = np.asarray(action["discrete_action"])
        if continuous.dtype != np.float32 or discrete.dtype != np.int32:
            raise AssertionError(f"Wrong action dtypes from {policy_name}: {continuous.dtype}, {discrete.dtype}")
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        reward_response = env.reward_function.compute_reward(env.building.reward_info)
        reward_weight = max(
            reward_response.productivity_weight
            + reward_response.energy_cost_weight
            + reward_response.carbon_emission_weight,
            1.0e-12,
        )
        prod_regret += float(
            reward_response.normalized_productivity_regret
            * reward_response.productivity_weight
            / reward_weight
        )
        energy_cost -= float(
            reward_response.normalized_energy_cost
            * reward_response.energy_cost_weight
            / reward_weight
        )
        carbon -= float(
            reward_response.normalized_carbon_emission
            * reward_response.carbon_emission_weight
            / reward_weight
        )
        ahu_discrete = np.delete(discrete, idx.act_hws_disc_idx)
        ahu_on_actions += int(np.count_nonzero(ahu_discrete))
        total_ahu_actions += int(ahu_discrete.size)
        if use_agent_protocol:
            physrom = controller._policy._controller
            holiday_steps += int(physrom.occ_state.holiday_active_today)
        if terminated or truncated:
            break
    env.close()
    step_ms = np.asarray(actions, dtype=np.float64)
    return {
        "policy": policy_name,
        "steps": len(rewards),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "prod_regret": prod_regret,
        "energy_cost": energy_cost,
        "carbon": carbon,
        "ahu_on_pct": (
            100.0 * ahu_on_actions / total_ahu_actions if total_ahu_actions else 0.0
        ),
        "holiday_steps": holiday_steps,
        "init_and_step0_ms": init_ms,
        "mean_step_ms": float(np.mean(step_ms)) if step_ms.size else 0.0,
        "p95_step_ms": float(np.percentile(step_ms, 95)) if step_ms.size else 0.0,
        "p99_step_ms": float(np.percentile(step_ms, 99)) if step_ms.size else 0.0,
        "max_step_ms": float(np.max(step_ms)) if step_ms.size else 0.0,
    }


def verify_scenario(scenario: str, n_steps: int) -> list[dict[str, float | int | str]]:
    from smart_buildings.baselines.pg_aempc import PGAEMPCPolicy
    from smart_buildings.baselines.pg_rl_mpc import PGRLMPCPolicy
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from submission import SubmissionPolicy

    baselines: dict[str, type[Any]] = {
        "physrom_biempc": SubmissionPolicy,
        "pg_rl_mpc": PGRLMPCPolicy,
        "pg_aempc": PGAEMPCPolicy,
        "pid_water": PIDWaterResetPolicy,
    }
    scenario_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / scenario
    if not (scenario_dir / "config.gin").is_file():
        raise FileNotFoundError(f"Missing generated scenario config: {scenario_dir / 'config.gin'}")
    rows = []
    for key, policy_class in baselines.items():
        original_cwd = os.getcwd()
        try:
            os.chdir(PROJECT_ROOT)
            result = _run_policy(
                scenario_dir,
                key,
                policy_class,
                n_steps,
                use_agent_protocol=(key == "physrom_biempc"),
            )
        finally:
            os.chdir(original_cwd)
        rows.append(result)
        print(
            f"{scenario:38s} {key:16s} steps={result['steps']:4d} "
            f"mean_reward={result['mean_reward']:+.6f} init={result['init_and_step0_ms']:.2f}ms "
            f"prod_regret={result['prod_regret']:+.4f} "
            f"energy_cost={result['energy_cost']:.4f} carbon={result['carbon']:.4f} "
            f"ahu_on_pct={result['ahu_on_pct']:.1f}% holiday_steps={result['holiday_steps']} "
            f"mean={result['mean_step_ms']:.3f}ms p95={result['p95_step_ms']:.3f}ms "
            f"p99={result['p99_step_ms']:.3f}ms max={result['max_step_ms']:.3f}ms",
            flush=True,
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PhysROM-BiEMPC protocol and compare baselines.")
    parser.add_argument("--scenario", action="append", dest="scenarios", help="Scenario path relative to training_scenarios; repeatable.")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--profile-only", action="store_true", help="Run per-layer latency profiling for PhysROM-BiEMPC only.")
    args = parser.parse_args()
    requested_scenarios = args.scenarios or list(DEFAULT_SCENARIOS)
    scenarios = [
        scenario
        for scenario in requested_scenarios
        if (
            PROJECT_ROOT
            / "smart_buildings"
            / "training_scenarios"
            / scenario
            / "config.gin"
        ).is_file()
    ]
    missing_scenarios = sorted(set(requested_scenarios) - set(scenarios))
    for scenario in missing_scenarios:
        print(f"[skip] Missing scenario config: {scenario}", flush=True)
    if not scenarios:
        raise FileNotFoundError("No requested scenarios have a generated config.gin.")
    for scenario in scenarios:
        profile_physrom_layers(scenario, args.steps)
        if not args.profile_only:
            verify_scenario(scenario, args.steps)
    print("PhysROM-BiEMPC verification completed.", flush=True)


if __name__ == "__main__":
    main()
