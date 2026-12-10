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
    load_policy_namespace,
    prior_from_json,
    prior_to_json,
    scenario_config_paths,
)


N_DIM = 28
HELDOUT_BUILDINGS = {"building_train_2", "building_train_8"}

_WORKER_NAMESPACE: dict[str, Any] | None = None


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
    _WORKER_NAMESPACE = load_policy_namespace()


def _evaluate_candidate(task: tuple[list[str], list[float], int]) -> tuple[float, list[float]]:
    from p3_common import run_scenario

    if _WORKER_NAMESPACE is None:
        raise RuntimeError("Worker policy namespace was not initialized")
    scenario_paths, vector, steps = task
    prior = prior_from_json(
        {
            "W": np.asarray(vector[:24], dtype=float).reshape(4, 6).tolist(),
            "b": np.asarray(vector[24:], dtype=float).tolist(),
        }
    )
    losses = []
    for scenario_path in scenario_paths:
        result = run_scenario(
            scenario_path,
            _WORKER_NAMESPACE,
            prior,
            online_id=True,
            primal_dual=True,
            num_steps=steps,
        )
        losses.append(-float(np.mean(result["rewards"])))
    return float(np.mean(losses)), losses


def _available_memory_bytes() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("avail_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong),
                ("avail_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.avail_phys)
    except (AttributeError, OSError):
        pass
    return 8 * 1024**3


def _auto_workers(requested: int) -> int:
    if requested > 0:
        return requested
    cpu_count = max(1, os.cpu_count() or 1)
    memory_workers = max(1, int(_available_memory_bytes() / (1.4 * 1024**3)))
    return max(1, min(cpu_count, memory_workers))


def _initial_prior(namespace: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    prior = namespace["P3_ADAPT_PRIOR"]
    w = np.asarray(prior["W"], dtype=float)
    b = np.asarray(prior["b"], dtype=float)
    return w, b


def _objective(
    mean_loss: float,
    losses: list[float],
    vector: np.ndarray,
    b0: np.ndarray,
) -> float:
    worst_two = float(np.mean(np.sort(np.asarray(losses))[-2:]))
    w = vector[:24].reshape(4, 6)
    b = vector[24:]
    return (
        mean_loss
        + 0.20 * worst_two
        + 1e-5 * float(np.sum(w * w))
        + 5e-6 * float(np.sum((b - b0) ** 2))
    )


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _checkpoint_payload(
    generation: int,
    mean: np.ndarray,
    covariance: np.ndarray,
    sigma: float,
    best_x: np.ndarray,
    best_loss: float,
    history: list[dict[str, Any]],
    prior: dict[str, np.ndarray],
) -> dict[str, Any]:
    return {
        "generation": generation,
        "mean": mean.tolist(),
        "covariance": covariance.tolist(),
        "sigma": sigma,
        "best_x": best_x.tolist(),
        "best_loss": best_loss,
        "history": history,
        "exported_prior": prior_to_json(prior),
    }


def _load_resume(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _cmaes(
    executor: ProcessPoolExecutor,
    scenario_paths: list[Path],
    args: argparse.Namespace,
    namespace: dict[str, Any],
    resume: dict[str, Any] | None,
) -> dict[str, Any]:
    w0, b0 = _initial_prior(namespace)
    del w0
    n = N_DIM
    popsize = args.popsize
    top_k = args.top_k
    mu = top_k
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=float))
    weights /= np.sum(weights)
    mu_eff = 1.0 / float(np.sum(weights * weights))
    c_sigma = (mu_eff + 2.0) / (n + mu_eff + 5.0)
    d_sigma = 1.0 + 2.0 * max(0.0, (mu_eff - 1.0) / (n + 1.0)) + c_sigma
    c_c = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
    c1 = 2.0 / ((n + 1.3) ** 2 + mu_eff)
    c_mu = min(1 - c1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff))
    chi_n = np.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

    if resume:
        mean = np.asarray(resume["mean"], dtype=float)
        covariance = np.asarray(resume["covariance"], dtype=float)
        sigma = float(resume["sigma"])
        best_x = np.asarray(resume["best_x"], dtype=float)
        best_loss = float(resume["best_loss"])
        history = list(resume.get("history", []))
        start_generation = int(resume.get("generation", 0)) + 1
        p_sigma = np.zeros(n)
        p_c = np.zeros(n)
    else:
        mean = np.zeros(n)
        covariance = np.eye(n)
        sigma = args.sigma
        best_x = mean.copy()
        best_loss = float("inf")
        history = []
        start_generation = 0
        p_sigma = np.zeros(n)
        p_c = np.zeros(n)

    scenario_strings = [str(path) for path in scenario_paths]
    for generation in range(start_generation, args.gens):
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = np.maximum(eigenvalues, 1e-12)
        transform = eigenvectors * np.sqrt(eigenvalues)
        rng = np.random.default_rng(20261210 + generation)
        z_samples = rng.standard_normal((popsize, n))
        population = mean + sigma * (z_samples @ transform.T)

        stage1_tasks = [
            (scenario_strings, vector.tolist(), args.stage1_days * 288)
            for vector in population
        ]
        stage1_results = list(executor.map(_evaluate_candidate, stage1_tasks))
        stage1_losses = np.asarray([result[0] for result in stage1_results])
        stage1_scenario_losses = [result[1] for result in stage1_results]
        stage1_objectives = np.asarray(
            [
                _objective(loss, losses, vector, b0)
                for loss, losses, vector in zip(stage1_losses, stage1_scenario_losses, population)
            ]
        )
        stage1_order = np.argsort(stage1_objectives)

        stage2_indices = list(stage1_order[:top_k])
        stage2_vectors = [population[index].copy() for index in stage2_indices]
        if not any(np.array_equal(vector, best_x) for vector in stage2_vectors):
            stage2_vectors.append(best_x.copy())
        stage2_tasks = [
            (scenario_strings, vector.tolist(), args.stage2_days * 288)
            for vector in stage2_vectors
        ]
        stage2_results = list(executor.map(_evaluate_candidate, stage2_tasks))
        stage2_objectives = np.asarray(
            [
                _objective(loss, losses, vector, b0)
                for vector, (loss, losses) in zip(stage2_vectors, stage2_results)
            ]
        )
        stage2_by_index = dict(zip(stage2_indices, stage2_objectives[:len(stage2_indices)]))
        incumbent_x = best_x.copy()
        incumbent_objective = float(stage2_objectives[-1])
        if len(stage2_vectors) == len(stage2_indices):
            incumbent_objective = stage2_by_index[stage2_indices[np.argmin(
                [np.sum((population[index] - best_x) ** 2) for index in stage2_indices]
            )]]

        if best_loss == float("inf") or min(stage2_by_index.values()) < best_loss:
            best_index = min(stage2_by_index, key=stage2_by_index.get)
            best_x = population[best_index].copy()
            best_loss = float(stage2_by_index[best_index])
        if incumbent_objective < best_loss:
            best_x = incumbent_x
            best_loss = incumbent_objective

        ranked = []
        min_non_stage2 = float(np.min([
            objective
            for index, objective in enumerate(stage1_objectives)
            if index not in stage2_by_index
        ]))
        for index, objective in enumerate(stage1_objectives):
            if index in stage2_by_index:
                ranked.append((float(stage2_by_index[index]), index))
            else:
                rank_value = objective + (max(stage2_objectives) - min_non_stage2) + 1e-4
                ranked.append((float(rank_value), index))
        ranked.sort()
        selected = np.asarray([population[index] for _, index in ranked[:mu]])
        selected_y = (selected - mean) / sigma
        y_w = np.sum(weights[:, None] * selected_y, axis=0)
        invsqrt_c = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
        p_sigma = (1 - c_sigma) * p_sigma + np.sqrt(c_sigma * (2 - c_sigma) * mu_eff) * invsqrt_c @ y_w
        p_c = (1 - c_c) * p_c + np.sqrt(c_c * (2 - c_c) * mu_eff) * y_w
        mean += sigma * y_w
        covariance = (
            (1 - c1 - c_mu) * covariance
            + c1 * np.outer(p_c, p_c)
            + c_mu * np.sum(weights[:, None, None] * selected_y[:, :, None] * selected_y[:, None, :], axis=0)
        )
        covariance = (covariance + covariance.T) / 2
        sigma *= np.exp((c_sigma / d_sigma) * (np.linalg.norm(p_sigma) / chi_n - 1.0))

        prior = {
            "W": best_x[:24].reshape(4, 6),
            "b": best_x[24:].copy(),
        }
        history.append(
            {
                "generation": generation,
                "best_loss": best_loss,
                "stage1_best": float(np.min(stage1_objectives)),
                "stage2_best": float(np.min(stage2_objectives)),
                "sigma": float(sigma),
            }
        )
        payload = _checkpoint_payload(
            generation,
            mean,
            covariance,
            sigma,
            best_x,
            best_loss,
            history,
            prior,
        )
        _atomic_json(args.ckpt, payload)
        print(json.dumps(history[-1], sort_keys=True), flush=True)

    return _checkpoint_payload(
        args.gens - 1,
        mean,
        covariance,
        sigma,
        best_x,
        best_loss,
        history,
        {"W": best_x[:24].reshape(4, 6), "b": best_x[24:].copy()},
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-fidelity CMA-ES for clco_lean Phase 3")
    parser.add_argument("--scenarios-json", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--popsize", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--gens", type=int, default=15)
    parser.add_argument("--sigma", type=float, default=0.25)
    parser.add_argument("--stage1-days", type=int, default=5)
    parser.add_argument("--stage2-days", type=int, default=14)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.popsize < 2 or args.top_k < 1 or args.top_k >= args.popsize:
        raise ValueError("Require popsize >= 2 and 1 <= top-k < popsize")
    scenario_paths = scenario_config_paths(args.scenarios_json, PROJECT_ROOT)
    for path in scenario_paths:
        if path.parent.parent.name in HELDOUT_BUILDINGS:
            raise ValueError(f"Held-out scenario is forbidden in training: {path}")
    if len(scenario_paths) < 6:
        raise ValueError("Training requires at least 6 scenarios")

    workers = _auto_workers(args.workers)
    namespace = load_policy_namespace()
    resume = _load_resume(args.ckpt) if args.resume else None
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_worker_init,
    ) as executor:
        result = _cmaes(executor, scenario_paths, args, namespace, resume)
    _atomic_json(args.ckpt, result)
    print(f"Saved checkpoint and exported prior to {args.ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
