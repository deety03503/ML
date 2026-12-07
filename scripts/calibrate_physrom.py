#!/usr/bin/env python3
"""Multi-fidelity CMA-ES calibration for the eight invariant PhysROM parameters."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings.baselines.physrom_biempc import PhysROMBiEMPCPolicy, PhysROMConfig

PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    "kappa_wx": (0.05, 0.50),
    "kappa_pad": (0.10, 1.00),
    "base_pad_k": (0.02, 0.30),
    "id_prior_scale": (0.40, 2.00),
    "id_forgetting": (0.985, 0.999),
    "costate_curv_scale": (0.25, 3.00),
    "ahu_hyst_reward": (0.0, 1e-4),
    "reachable_tube_alpha": (0.50, 0.95),
}
PARAMETER_NAMES = tuple(PARAMETER_BOUNDS)
STAGE1_SCENARIOS = (
    "building_train_1/fairbanks_1",
    "building_train_2/phoenix_6",
    "building_train_2/denver_7",
)
BUILDING_SCALE_WEIGHTS: dict[str, int] = {
    "building_train_2": 85,
    "building_train_5": 79,
    "building_train_4": 54,
    "building_train_1": 39,
    "building_train_7": 36,
    "building_train_8": 30,
}
_SCENARIO_WEIGHT_CACHE: dict[str, float] = {}


def _scenario_paths() -> list[str]:
    root = PROJECT_ROOT / "smart_buildings" / "training_scenarios"
    return sorted(
        f"{item.parent.parent.name}/{item.parent.name}"
        for item in root.glob("*/**/config.gin")
    )


def _scenario_weight(scenario: str) -> float:
    cached = _SCENARIO_WEIGHT_CACHE.get(scenario)
    if cached is not None:
        return cached
    building_name = scenario.split("/", 1)[0]
    if building_name in BUILDING_SCALE_WEIGHTS:
        weight = float(BUILDING_SCALE_WEIGHTS[building_name])
        _SCENARIO_WEIGHT_CACHE[scenario] = weight
        return weight
    zone_map_path = (
        PROJECT_ROOT / "smart_buildings" / "training_scenarios" / scenario / "zone_map.npy"
    )
    if zone_map_path.is_file():
        try:
            zm = np.load(zone_map_path)
            try:
                from scipy import ndimage

                _, num_rooms = ndimage.label(zm == 0)
                weight = float(max(1, num_rooms))
            except ImportError:
                weight = float(np.count_nonzero(zm == 0)) / 3000.0
            _SCENARIO_WEIGHT_CACHE[scenario] = weight
            return weight
        except OSError:
            pass
    _SCENARIO_WEIGHT_CACHE[scenario] = 50.0
    return 50.0


def _unit_to_params(unit_vec: np.ndarray) -> dict[str, float]:
    lower = np.asarray([PARAMETER_BOUNDS[name][0] for name in PARAMETER_NAMES], dtype=np.float64)
    upper = np.asarray([PARAMETER_BOUNDS[name][1] for name in PARAMETER_NAMES], dtype=np.float64)
    physical = lower + np.clip(np.asarray(unit_vec, dtype=np.float64), 0.0, 1.0) * (upper - lower)
    return {name: float(val) for name, val in zip(PARAMETER_NAMES, physical)}


def _format_params_inline(params: Mapping[str, float]) -> str:
    return " ".join(f"{k}={v:.5g}" for k, v in params.items())


def _score_scenario(task: tuple[str, dict[str, float], int]) -> tuple[str, float, int]:
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    scenario, parameters, days = task
    scenario_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / scenario
    config_path = scenario_dir / "config.gin"
    if not config_path.is_file():
        raise FileNotFoundError(f"Scenario config is unavailable: {config_path}")
    original_cwd = os.getcwd()
    try:
        os.chdir(PROJECT_ROOT)
        env = load_hybrid_environment(config_path)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        metadata = create_building_meta_data(env, scenario_dir)
        observation, _ = env.reset()
        policy = PhysROMBiEMPCPolicy(
            metadata,
            env.action_spec(),
            config=PhysROMConfig(**parameters),
        )
        rewards: list[float] = []
        for _ in range(max(1, days) * 288):
            action = policy.get_action(observation)
            observation, reward, terminated, truncated, _ = env.step(action)
            rewards.append(float(reward))
            if terminated or truncated:
                break
        env.close()
    finally:
        os.chdir(original_cwd)
    mean_reward = float(np.mean(rewards)) if rewards else 0.0
    return scenario, abs(mean_reward), len(rewards)


def _score_pair_task(
    task: tuple[int, int, str, dict[str, float], int]
) -> tuple[int, int, str, float, int, float]:
    cand_idx, scen_idx, scenario, parameters, days = task
    t0 = time.perf_counter()
    _, mae_score, steps = _score_scenario((scenario, parameters, days))
    elapsed = time.perf_counter() - t0
    return cand_idx, scen_idx, scenario, mae_score, steps, elapsed


def _build_lptf_tasks(
    population: np.ndarray,
    scenarios: list[str],
    days: int,
) -> list[tuple[int, int, str, dict[str, float], int]]:
    param_dicts = [_unit_to_params(vec) for vec in population]
    raw_tasks = [
        (cand_idx, scen_idx, scenario, param_dicts[cand_idx], days)
        for cand_idx in range(len(population))
        for scen_idx, scenario in enumerate(scenarios)
    ]
    raw_tasks.sort(
        key=lambda item: (-_scenario_weight(item[2]), item[0], item[1])
    )
    return raw_tasks


def _score_population_matrix(
    population: np.ndarray,
    scenarios: list[str],
    days: int,
    workers: int,
    executor: ProcessPoolExecutor | None = None,
    stage_label: str = "eval",
) -> np.ndarray:
    n_pop = len(population)
    n_scen = len(scenarios)
    if n_pop == 0 or n_scen == 0:
        return np.zeros((n_pop, n_scen), dtype=np.float64)

    tasks = _build_lptf_tasks(population, scenarios, days)
    total_tasks = len(tasks)
    matrix = np.zeros((n_pop, n_scen), dtype=np.float64)
    start_t = time.perf_counter()

    if workers <= 1:
        for done_idx, task in enumerate(tasks, start=1):
            cand_i, scen_i, _, mae_val, _, _ = _score_pair_task(task)
            matrix[cand_i, scen_i] = mae_val
            if done_idx == total_tasks or done_idx % max(1, total_tasks // 4) == 0:
                print(
                    f"[{stage_label}] tasks={done_idx}/{total_tasks} "
                    f"days={days} elapsed_s={time.perf_counter() - start_t:.2f}",
                    flush=True,
                )
    elif executor is not None:
        futures = [executor.submit(_score_pair_task, task) for task in tasks]
        done_count = 0
        for fut in as_completed(futures):
            cand_i, scen_i, _, mae_val, _, _ = fut.result()
            matrix[cand_i, scen_i] = mae_val
            done_count += 1
            if done_count == total_tasks or done_count % max(1, total_tasks // 4) == 0:
                print(
                    f"[{stage_label}] tasks={done_count}/{total_tasks} "
                    f"days={days} elapsed_s={time.perf_counter() - start_t:.2f}",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=workers) as local_pool:
            futures = [local_pool.submit(_score_pair_task, task) for task in tasks]
            done_count = 0
            for fut in as_completed(futures):
                cand_i, scen_i, _, mae_val, _, _ = fut.result()
                matrix[cand_i, scen_i] = mae_val
                done_count += 1
                if done_count == total_tasks or done_count % max(1, total_tasks // 4) == 0:
                    print(
                        f"[{stage_label}] tasks={done_count}/{total_tasks} "
                        f"days={days} elapsed_s={time.perf_counter() - start_t:.2f}",
                        flush=True,
                    )
    return matrix


def _score_population(
    population: np.ndarray,
    scenarios: list[str],
    days: int,
    workers: int,
    executor: ProcessPoolExecutor | None = None,
    stage_label: str = "eval",
) -> np.ndarray:
    matrix = _score_population_matrix(
        population, scenarios, days, workers, executor=executor, stage_label=stage_label
    )
    return np.mean(matrix, axis=1) if matrix.size else np.zeros(len(population), dtype=np.float64)


def _race_population(
    population: np.ndarray,
    scenarios: list[str],
    days: int,
    workers: int,
    executor: ProcessPoolExecutor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    active = population.copy()
    if len(scenarios) == 0 or len(active) == 0:
        return active, np.zeros(len(active), dtype=np.float64)

    ordered_scenarios = sorted(
        scenarios, key=lambda s: (-_scenario_weight(s), s)
    )
    cumulative = np.zeros(len(active), dtype=np.float64)
    evaluated = 0
    round_idx = 1

    while evaluated < len(ordered_scenarios):
        remaining = len(ordered_scenarios) - evaluated
        if evaluated == 0:
            batch_size = 1 if len(ordered_scenarios) <= 2 else min(2, remaining)
        elif len(active) < workers:
            needed = int(math.ceil(workers / max(1, len(active))))
            batch_size = min(remaining, max(1, needed))
        else:
            batch_size = 1

        batch_scenarios = ordered_scenarios[evaluated : evaluated + batch_size]
        batch_mat = _score_population_matrix(
            active,
            batch_scenarios,
            days,
            workers,
            executor=executor,
            stage_label=f"stage1_r{round_idx}",
        )
        cumulative += np.sum(batch_mat, axis=1)
        evaluated += batch_size
        round_idx += 1

        if len(active) > 2 and evaluated < len(ordered_scenarios):
            keep = max(2, int(math.ceil(len(active) / 2.0)))
            order = np.argsort(cumulative / evaluated, kind="stable")[:keep]
            active = active[order]
            cumulative = cumulative[order]

    final_scores = cumulative / max(evaluated, 1)
    return active, final_scores


def _lobo_loco_scores(
    population: np.ndarray,
    scenarios: list[str],
    days: int,
    workers: int,
    executor: ProcessPoolExecutor | None = None,
) -> np.ndarray:
    unique_scenarios = list(dict.fromkeys(scenarios))
    if not unique_scenarios:
        return np.zeros(len(population), dtype=np.float64)

    matrix = _score_population_matrix(
        population,
        unique_scenarios,
        days,
        workers,
        executor=executor,
        stage_label="stage2_lobo_loco",
    )
    scen_to_col = {scen: idx for idx, scen in enumerate(unique_scenarios)}

    folds: list[list[int]] = []
    building_groups = sorted({scenario.split("/", 1)[0] for scenario in unique_scenarios})
    climate_groups = sorted(
        {scenario.split("/", 1)[1].split("_", 1)[0] for scenario in unique_scenarios}
    )
    for building in building_groups:
        cols = [
            scen_to_col[scenario]
            for scenario in unique_scenarios
            if scenario.split("/", 1)[0] == building
        ]
        if cols:
            folds.append(cols)
    for climate in climate_groups:
        cols = [
            scen_to_col[scenario]
            for scenario in unique_scenarios
            if scenario.split("/", 1)[1].split("_", 1)[0] == climate
        ]
        if cols:
            folds.append(cols)

    if not folds:
        return np.mean(matrix, axis=1)
    fold_means = [np.mean(matrix[:, cols], axis=1) for cols in folds]
    return np.mean(np.stack(fold_means, axis=0), axis=0)


def _save_checkpoint_atomic(ckpt_path: Path, payload: Mapping[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_name(f"{ckpt_path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, ckpt_path)


def _load_checkpoint(ckpt_path: Path) -> dict[str, Any]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
    with ckpt_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid checkpoint payload in {ckpt_path}")
    return data


def _cma_es(
    population_size: int,
    generations: int,
    stage1_scenarios: list[str],
    stage2_scenarios: list[str],
    workers: int,
    quick: bool,
    cross_validate: bool,
    ckpt_path: Path | None = None,
    resume_path: Path | None = None,
) -> tuple[np.ndarray, float]:
    dimension = len(PARAMETER_NAMES)
    rng = np.random.default_rng(20261206)
    mean = np.full(dimension, 0.5, dtype=np.float64)
    covariance = np.eye(dimension, dtype=np.float64)
    sigma = 0.24
    best_u = mean.copy()
    best_score = math.inf
    start_generation = 0

    if resume_path is not None:
        ckpt = _load_checkpoint(resume_path)
        start_generation = int(ckpt.get("generation", 0))
        mean = np.asarray(ckpt["mean"], dtype=np.float64)
        covariance = np.asarray(ckpt["covariance"], dtype=np.float64)
        sigma = float(ckpt["sigma"])
        best_u = np.asarray(ckpt["best_u"], dtype=np.float64)
        best_score = float(ckpt["best_score"])
        if "rng_state" in ckpt:
            rng.bit_generator.state = ckpt["rng_state"]
        print(
            f"[resume] Loaded checkpoint from {resume_path} at generation={start_generation}/{generations} "
            f"best_mae={best_score:.7f} sigma={sigma:.4f}",
            flush=True,
        )

    run_start = time.perf_counter()
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for generation in range(start_generation, generations):
            gen_start = time.perf_counter()
            try:
                root = np.linalg.cholesky(covariance + np.eye(dimension) * 1.0e-8)
            except np.linalg.LinAlgError:
                covariance = np.eye(dimension, dtype=np.float64)
                root = covariance.copy()

            samples = np.clip(
                mean + sigma * (rng.standard_normal((population_size, dimension)) @ root.T),
                0.0,
                1.0,
            )
            raced, stage1_scores = _race_population(
                samples, stage1_scenarios, 2, workers, executor=pool
            )
            s1_best_idx = int(np.argmin(stage1_scores))
            print(
                f"[gen {generation + 1}/{generations} stage1] "
                f"survivors={len(raced)}/{population_size} "
                f"stage1_best_mae={float(stage1_scores[s1_best_idx]):.7f} "
                f"elapsed_s={time.perf_counter() - gen_start:.2f} "
                f"params=({_format_params_inline(_unit_to_params(raced[s1_best_idx]))})",
                flush=True,
            )

            if quick or not stage2_scenarios:
                scores = stage1_scores
            elif cross_validate:
                scores = _lobo_loco_scores(
                    raced, stage2_scenarios, 7, workers, executor=pool
                )
            else:
                scores = _score_population(
                    raced,
                    stage2_scenarios,
                    7,
                    workers,
                    executor=pool,
                    stage_label=f"gen{generation + 1}_stage2",
                )

            order = np.argsort(scores, kind="stable")
            elite = raced[order[: max(2, population_size // 2)]]
            elite_scores = scores[order[: elite.shape[0]]]
            generation_best = int(np.argmin(elite_scores))
            if float(elite_scores[generation_best]) < best_score:
                best_score = float(elite_scores[generation_best])
                best_u = elite[generation_best].copy()

            old_mean = mean.copy()
            mean = np.mean(elite, axis=0)
            centered = elite - old_mean
            rank_mu = centered.T @ centered / max(1.0, elite.shape[0] * sigma * sigma)
            covariance = 0.8 * covariance + 0.2 * rank_mu
            covariance = 0.5 * (covariance + covariance.T) + np.eye(dimension) * 1.0e-6
            sigma = float(
                np.clip(sigma * (0.95 if generation_best == 0 else 1.02), 0.05, 0.5)
            )

            best_params = _unit_to_params(best_u)
            if ckpt_path is not None:
                _save_checkpoint_atomic(
                    ckpt_path,
                    {
                        "generation": generation + 1,
                        "mean": mean.tolist(),
                        "covariance": covariance.tolist(),
                        "sigma": sigma,
                        "best_u": best_u.tolist(),
                        "best_score": best_score,
                        "best_params": best_params,
                        "rng_state": rng.bit_generator.state,
                    },
                )

            print(
                f"generation={generation + 1}/{generations} "
                f"best_mae={best_score:.7f} sigma={sigma:.4f} "
                f"survivors={len(raced)} gen_s={time.perf_counter() - gen_start:.2f} "
                f"total_s={time.perf_counter() - run_start:.2f} "
                f"best_params=({_format_params_inline(best_params)})",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    lower = np.asarray([PARAMETER_BOUNDS[name][0] for name in PARAMETER_NAMES], dtype=np.float64)
    upper = np.asarray([PARAMETER_BOUNDS[name][1] for name in PARAMETER_NAMES], dtype=np.float64)
    return lower + best_u * (upper - lower), best_score


def _holdout_scenarios(
    all_scenarios: list[str], building: str | None, weather: str | None
) -> list[str]:
    if not building and not weather:
        return []
    result = []
    for scenario in all_scenarios:
        building_name, weather_name = scenario.split("/", 1)
        if building and building not in building_name:
            continue
        if weather and weather not in weather_name:
            continue
        result.append(scenario)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate PhysROM-BiEMPC without PyTorch.")
    parser.add_argument("--quick", action="store_true", help="One small two-day F-Race generation.")
    parser.add_argument("--full", action="store_true", help="Use the full population and six generations.")
    parser.add_argument("--lobo-eval", action="store_true", help="Use available building/climate folds for stage 2.")
    parser.add_argument("--holdout-building")
    parser.add_argument("--holdout-weather")
    parser.add_argument(
        "--output-calib",
        type=Path,
        default=PROJECT_ROOT / "smart_buildings" / "baselines" / "physrom_biempc" / "weights" / "calibration.json",
    )
    parser.add_argument(
        "--ckpt-path",
        type=Path,
        default=None,
        help="Path for atomic per-generation checkpoint JSON (defaults next to --output-calib).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume calibration from an existing calibration_ckpt.json file.",
    )
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    available = _scenario_paths()
    if not available:
        raise FileNotFoundError("No generated config.gin files found under smart_buildings/training_scenarios")
    holdout = _holdout_scenarios(available, args.holdout_building, args.holdout_weather)
    training_scenarios = [scenario for scenario in available if scenario not in holdout]
    if not training_scenarios:
        raise ValueError("Holdout filters exclude every available training scenario")
    stage1 = [scenario for scenario in STAGE1_SCENARIOS if scenario in training_scenarios]
    if not stage1:
        stage1 = training_scenarios[:3]
    if args.lobo_eval:
        stage2 = [scenario for scenario in training_scenarios if scenario not in stage1]
    else:
        stage2 = [scenario for scenario in training_scenarios if scenario not in stage1][:3] or stage1

    population_size = 8 if args.quick or not args.full else 16
    generations = 1 if args.quick else 6
    workers = max(1, int(args.num_workers))
    ckpt_path = args.ckpt_path or (args.output_calib.parent / "calibration_ckpt.json")

    print(
        f"[start] PhysROM-BiEMPC v2.6 calibration: pop={population_size} gens={generations} "
        f"workers={workers} stage1={len(stage1)} stage2={len(stage2)} holdout={len(holdout)} "
        f"ckpt={ckpt_path}",
        flush=True,
    )
    candidate, stage2_score = _cma_es(
        population_size,
        generations,
        stage1,
        stage2,
        workers,
        args.quick,
        args.lobo_eval,
        ckpt_path=ckpt_path,
        resume_path=args.resume,
    )
    parameters = {name: float(value) for name, value in zip(PARAMETER_NAMES, candidate)}

    holdout_scores: dict[str, float] = {}
    if holdout:
        ordered_holdout = sorted(holdout, key=lambda s: (-_scenario_weight(s), s))
        tasks = [(0, idx, scen, parameters, 30) for idx, scen in enumerate(ordered_holdout)]
        if workers <= 1:
            for task in tasks:
                _, _, scen, score, steps, elapsed = _score_pair_task(task)
                holdout_scores[scen] = score
                print(
                    f"holdout={scen} mean_reward_mae={score:.7f} steps={steps} elapsed_s={elapsed:.2f}",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_score_pair_task, task) for task in tasks]
                for fut in as_completed(futures):
                    _, _, scen, score, steps, elapsed = fut.result()
                    holdout_scores[scen] = score
                    print(
                        f"holdout={scen} mean_reward_mae={score:.7f} steps={steps} elapsed_s={elapsed:.2f}",
                        flush=True,
                    )

    output = {
        "parameters": parameters,
        "stage2_mean_reward_mae": float(stage2_score),
        "holdout_mean_reward_mae": dict(sorted(holdout_scores.items())),
        "method": "deterministic CMA-ES with LPTF multi-fidelity F-Race and atomic checkpoints",
    }
    args.output_calib.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.output_calib.with_name(f"{args.output_calib.name}.tmp")
    with tmp_out.open("w", encoding="utf-8") as calibration_file:
        json.dump(parameters, calibration_file, indent=2, sort_keys=True)
        calibration_file.flush()
        os.fsync(calibration_file.fileno())
    os.replace(tmp_out, args.output_calib)
    print(f"Calibration written to {args.output_calib}", flush=True)
    print(json.dumps(output, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
