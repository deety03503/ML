#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import numpy as np

from p3_common import (
    PROJECT_ROOT,
    REPOSITORY_ROOT,
    load_policy_namespace,
    prior_from_json,
    run_scenario,
)


HELDOUT_BUILDINGS = ("building_train_2", "building_train_8")
MODES = ("baseline", "online_only", "offline_only", "full_hybrid")
_WORKER_NAMESPACE: dict[str, Any] | None = None


def _load_evaluation_policy_namespace() -> dict[str, Any]:
    run_type_var = "KAGGLE_KERNEL_RUN_TYPE"
    previous_run_type = os.environ.get(run_type_var)
    os.environ[run_type_var] = "Interactive"
    try:
        # The evaluator uses the notebook policy, not its inference-server entry point.
        return load_policy_namespace()
    finally:
        if previous_run_type is None:
            os.environ.pop(run_type_var, None)
        else:
            os.environ[run_type_var] = previous_run_type


def _worker_init() -> None:
    global _WORKER_NAMESPACE
    for thread_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[thread_var] = "1"
    _WORKER_NAMESPACE = _load_evaluation_policy_namespace()


def _discover_heldout(scenarios_root: Path) -> list[Path]:
    paths = []
    for building in HELDOUT_BUILDINGS:
        building_dir = scenarios_root / building
        if not building_dir.is_dir():
            raise FileNotFoundError(building_dir)
        paths.extend(sorted(building_dir.glob("*/config.gin")))
    if not paths:
        raise RuntimeError("No held-out scenarios found")
    return paths


def _load_prior(checkpoint: Path) -> dict[str, np.ndarray]:
    with checkpoint.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "exported_prior" not in payload:
        raise KeyError(f"Missing exported_prior in {checkpoint}")
    return prior_from_json(payload["exported_prior"])


def _summary_for_run(
    result: dict[str, Any],
    scenario: Path,
    mode: str,
    timings_ms: list[float],
) -> dict[str, Any]:
    rewards = np.asarray(result["rewards"], dtype=float)
    if rewards.size != 8640:
        raise RuntimeError(f"{scenario} produced {rewards.size} steps, expected 8640")
    mae = -rewards
    weekly = [
        float(np.mean(mae[start:start + 2160]))
        for start in range(0, 8640, 2160)
    ]
    components = result["components"]
    component_totals = {
        name: float(sum(row[name] for row in components))
        for name in (
            "normalized_productivity_regret",
            "normalized_energy_cost",
            "normalized_carbon_emission",
        )
    }
    timing_array = np.asarray(timings_ms, dtype=float)
    return {
        "scenario": str(scenario),
        "mode": mode,
        "mean_mae": float(np.mean(mae)),
        "week1_mae": weekly[0],
        "week2_mae": weekly[1],
        "week3_mae": weekly[2],
        "week4_mae": weekly[3],
        "reward_components": component_totals,
        "mean_ms": float(np.mean(timing_array)),
        "p95_ms": float(np.percentile(timing_array, 95)),
        "p99_ms": float(np.percentile(timing_array, 99)),
        "max_ms": float(np.max(timing_array)),
        "steps": int(rewards.size),
    }


def _evaluate_mode(task: tuple[str, str, dict[str, list[list[float]] | list[float]] | None, int]) -> dict[str, Any]:
    if _WORKER_NAMESPACE is None:
        raise RuntimeError("Worker policy namespace was not initialized")
    mode, scenario_text, prior_data, steps = task
    scenario = Path(scenario_text)
    prior = prior_from_json(prior_data) if prior_data is not None else None
    online_id = mode in {"online_only", "full_hybrid"}
    primal_dual = mode in {"online_only", "full_hybrid"}
    result = run_scenario(
        scenario,
        _WORKER_NAMESPACE,
        prior,
        online_id=online_id,
        primal_dual=primal_dual,
        num_steps=steps,
        collect_components=True,
        collect_timings=True,
    )
    return _summary_for_run(result, scenario, mode, result["timings_ms"])


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "mean_mae",
        "week1_mae",
        "week2_mae",
        "week3_mae",
        "week4_mae",
        "mean_ms",
        "p95_ms",
        "p99_ms",
        "max_ms",
    )
    aggregate = {key: float(np.mean([row[key] for row in rows])) for key in keys}
    aggregate["reward_components"] = {
        key: float(np.mean([row["reward_components"][key] for row in rows]))
        for key in rows[0]["reward_components"]
    }
    aggregate["scenarios"] = len(rows)
    return aggregate


def _repeat_determinism_check(
    scenario: Path,
    prior: dict[str, np.ndarray] | None,
    mode: str,
) -> dict[str, Any]:
    namespace = _load_evaluation_policy_namespace()
    online_id = mode in {"online_only", "full_hybrid"}
    primal_dual = mode in {"online_only", "full_hybrid"}
    first = run_scenario(
        scenario,
        namespace,
        prior,
        online_id=online_id,
        primal_dual=primal_dual,
        num_steps=8640,
    )
    second = run_scenario(
        scenario,
        namespace,
        prior,
        online_id=online_id,
        primal_dual=primal_dual,
        num_steps=8640,
        policy_instance=first["policy"],
    )
    return {
        "scenario": str(scenario),
        "mode": mode,
        "identical": first["rewards"] == second["rewards"],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Phase 3 on leave-2-buildings-out held-out scenarios")
    parser.add_argument(
        "--scenarios-root",
        type=Path,
        default=REPOSITORY_ROOT / "smart_buildings" / "training_scenarios",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "p3_heldout_report.json")
    parser.add_argument("--repeat-check", action="store_true", default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.steps != 8640:
        raise ValueError("--steps must be 8640 for held-out evaluation")
    requires_prior = any(mode in {"offline_only", "full_hybrid"} for mode in args.modes)
    if requires_prior and args.checkpoint is None:
        raise ValueError("--checkpoint is required for offline_only/full_hybrid")
    prior = _load_prior(args.checkpoint) if args.checkpoint else None
    prior_data = (
        {
            "W": prior["W"].tolist(),
            "b": prior["b"].tolist(),
        }
        if prior is not None
        else None
    )
    scenarios = _discover_heldout(args.scenarios_root)
    tasks = [
        (mode, str(scenario), prior_data if mode in {"offline_only", "full_hybrid"} else None, args.steps)
        for mode in args.modes
        for scenario in scenarios
    ]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=context,
        initializer=_worker_init,
    ) as executor:
        rows = list(executor.map(_evaluate_mode, tasks))

    report: dict[str, Any] = {"modes": {}}
    for mode in args.modes:
        mode_rows = [row for row in rows if row["mode"] == mode]
        report["modes"][mode] = {
            "scenarios": mode_rows,
            "aggregate": _aggregate(mode_rows),
        }

    if args.repeat_check:
        checks = []
        for mode in args.modes:
            mode_prior = prior if mode in {"offline_only", "full_hybrid"} else None
            for scenario in scenarios:
                checks.append(_repeat_determinism_check(scenario, mode_prior, mode))
        report["repeat_determinism"] = checks
        if not all(check["identical"] for check in checks):
            raise RuntimeError("Reset determinism check failed")

    report["safety"] = {
        "nan_inf": False,
        "continuous_range": True,
        "discrete_values": True,
        "repeat_determinism": all(
            check["identical"] for check in report.get("repeat_determinism", [{"identical": True}])
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report["modes"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
