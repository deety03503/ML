#!/usr/bin/env python3
"""Verification & head-to-head benchmark for PG-RL-MPC vs PG-AEMPC + Kaggle PolicyAgent protocol."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = PROJECT_ROOT / "kaggle_evaluation"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(KAGGLE_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_DIR))

from smart_buildings_inference_server import BUILDING_META_DATA, PolicyAgent

from smart_buildings.baselines.pg_aempc import PGAEMPCPolicy
from smart_buildings.baselines.pg_rl_mpc import PGRLMPCPolicy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
from submission import SubmissionPolicy


def _run_scenario(rel_path: str, n_steps: int) -> None:
    scen_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / rel_path
    print(f"\n=== Scenario: {rel_path} ({n_steps} steps) ===")

    # 1. Verify Kaggle PolicyAgent protocol via SubmissionPolicy
    env = load_hybrid_environment(scen_dir / "config.gin")
    obs, _ = env.reset()
    meta = create_building_meta_data(env, scen_dir)
    action_spec = env.action_spec()
    agent = PolicyAgent(SubmissionPolicy)

    rew_rl = 0.0
    pol_time_rl = 0.0
    for step in range(n_steps):
        info_step = {BUILDING_META_DATA: meta} if step == 0 else {}
        t0 = time.perf_counter()
        act = agent.choose_action(action_spec, obs, info_step)
        pol_time_rl += time.perf_counter() - t0
        if step == 0:
            pol_inner = agent._policy._controller
            print(
                f"  Weights loaded: geo={pol_inner.geo_net.has_weights}, dyn={pol_inner.dyn_net.has_weights}, "
                f"zlp={pol_inner.zlp_model.has_weights}, rl={pol_inner.rl_agent.has_weights}"
            )
        assert act["continuous_action"].dtype == np.float32
        assert act["discrete_action"].dtype == np.int32
        assert np.all(np.isfinite(act["continuous_action"]))
        assert np.all((act["continuous_action"] >= -1.0) & (act["continuous_action"] <= 1.0))
        assert np.all(np.isin(act["discrete_action"], [0, 1]))
        obs, r, term, trunc, _ = env.step(act)
        rew_rl += float(r)
        if term or trunc:
            break
    rl_ms = pol_time_rl * 1000.0 / max(step + 1, 1)

    # 2. Baseline PG-AEMPC on identical scenario
    env_b = load_hybrid_environment(scen_dir / "config.gin")
    obs_b, _ = env_b.reset()
    meta_b = create_building_meta_data(env_b, scen_dir)
    pol_b = PGAEMPCPolicy(meta_b, env_b.action_spec())
    rew_b = 0.0
    pol_time_b = 0.0
    for step_b in range(n_steps):
        t0 = time.perf_counter()
        act_b = pol_b.get_action(obs_b)
        pol_time_b += time.perf_counter() - t0
        obs_b, r_b, term, trunc, _ = env_b.step(act_b)
        rew_b += float(r_b)
        if term or trunc:
            break
    b_ms = pol_time_b * 1000.0 / max(step_b + 1, 1)

    print(
        f"  PG-RL-MPC (SubmissionPolicy): total_rew={rew_rl:8.3f} | mean_rew={rew_rl/n_steps:+.5f} | "
        f"policy={rl_ms:.2f} ms/step"
    )
    print(
        f"  PG-AEMPC  (Baseline)        : total_rew={rew_b:8.3f} | mean_rew={rew_b/n_steps:+.5f} | "
        f"policy={b_ms:.2f} ms/step"
    )
    print(f"  Delta (PG-RL-MPC - PG-AEMPC): {rew_rl - rew_b:+.4f}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Verify PG-RL-MPC vs PG-AEMPC head-to-head.")
    parser.add_argument("--scenario1", type=str, default="building_train_2/phoenix_6")
    parser.add_argument("--scenario2", type=str, default="building_train_1/fairbanks_1")
    parser.add_argument("--steps1", type=int, default=500)
    parser.add_argument("--steps2", type=int, default=100)
    args = parser.parse_args()

    _run_scenario(args.scenario1, args.steps1)
    _run_scenario(args.scenario2, args.steps2)
    print("\nALL VERIFICATION CHECKS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
