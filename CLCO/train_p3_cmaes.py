#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import queue
import time
from collections import OrderedDict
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
    prior_to_json,
    run_scenario,
    scenario_config_paths,
)


N_DIM = 28
HELDOUT_BUILDINGS = {"building_train_2", "building_train_8"}


def _set_single_thread_env() -> None:
    for thread_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[thread_var] = "1"


def _load_env_and_meta(scenario_path: str) -> tuple[Any, dict[str, Any]] | None:
    """Try loading a reusable simulator env via standard competition helpers."""
    try:
        import p3_common as _p3c
        for fn_name in ("load_scenario_env", "make_scenario_env", "build_scenario_env"):
            fn = getattr(_p3c, fn_name, None)
            if callable(fn):
                env = fn(scenario_path)
                from smart_buildings.evaluate import create_building_meta_data
                if hasattr(env, "metrics_path"):
                    env.metrics_path = None
                env.reset()
                meta = create_building_meta_data(env, output_dir=None)
                return env, meta
    except Exception:
        pass

    try:
        from smart_buildings.evaluate import create_building_meta_data, load_scenario_env
        env = load_scenario_env(scenario_path)
        if hasattr(env, "metrics_path"):
            env.metrics_path = None
        env.reset()
        meta = create_building_meta_data(env, output_dir=None)
        return env, meta
    except Exception:
        return None


def _run_cached_episode(
    env: Any,
    policy: Any,
    prior: dict[str, np.ndarray],
    num_steps: int,
    online_id: bool = True,
    primal_dual: bool = True,
) -> float:
    obs_out = env.reset()
    obs = obs_out[0] if isinstance(obs_out, tuple) else obs_out

    policy._p3_prior_override = prior
    policy.reset()

    action_spec = env.action_space
    c_lo, c_hi = action_spec["continuous_action"].low, action_spec["continuous_action"].high
    d_lo, d_hi = action_spec["discrete_action"].low, action_spec["discrete_action"].high

    rew_sum = 0.0
    steps_done = 0
    for _ in range(num_steps):
        act = policy.get_action(np.asarray(obs))
        clipped = {
            "continuous_action": np.clip(act["continuous_action"], c_lo, c_hi).astype(np.float32),
            "discrete_action": np.clip(act["discrete_action"], d_lo, d_hi).astype(np.int32),
        }
        step_out = env.step(clipped)
        if len(step_out) == 5:
            obs, reward, terminated, truncated, _ = step_out
            done = bool(terminated or truncated)
        else:
            obs, reward, done, _ = step_out
        rew_sum += float(reward)
        steps_done += 1
        if done:
            break
    return -(rew_sum / max(steps_done, 1))


def _verify_env_reuse(scenario_path: str, namespace: dict[str, Any], check_steps: int = 24) -> bool:
    """Verify that env.reset() + policy.reset() matches p3_common.run_scenario bit-for-bit."""
    loaded = _load_env_and_meta(scenario_path)
    if loaded is None:
        return False
    env, meta = loaded
    vec0 = np.zeros(N_DIM, dtype=float)
    prior = namespace["p3_vec_to_prior"](vec0)

    try:
        ref = run_scenario(
            scenario_path,
            namespace,
            prior,
            online_id=True,
            primal_dual=True,
            num_steps=check_steps,
        )
        ref_loss = -float(np.mean(ref["rewards"]))

        policy = namespace["clco_lean"](meta, env.action_space)
        loss1 = _run_cached_episode(env, policy, prior, check_steps)
        loss2 = _run_cached_episode(env, policy, prior, check_steps)
        ok = (abs(loss1 - ref_loss) < 1e-10) and (abs(loss2 - ref_loss) < 1e-10)
        return ok
    except Exception:
        return False


def _affinity_worker_loop(
    worker_id: int,
    home_scen_idx: int,
    scen_queues: list[Any],
    result_queue: Any,
    stop_event: Any,
    use_env_cache: bool,
    env_cache_size: int,
) -> None:
    _set_single_thread_env()
    namespace = load_policy_namespace()
    vec_to_prior = namespace["p3_vec_to_prior"]
    policy_cls = namespace["clco_lean"]
    n_scens = len(scen_queues)
    env_cache: OrderedDict[str, tuple[Any, Any]] = OrderedDict()

    # Probe order: home scenario first, then cyclic steal across remaining queues
    probe_order = [home_scen_idx] + [
        (home_scen_idx + offset) % n_scens for offset in range(1, n_scens)
    ]

    while not stop_event.is_set():
        task = None
        for q_idx in probe_order:
            try:
                task = scen_queues[q_idx].get_nowait()
                break
            except queue.Empty:
                continue

        if task is None:
            # Wait briefly on home queue to avoid busy-spinning
            try:
                task = scen_queues[home_scen_idx].get(timeout=0.05)
            except queue.Empty:
                continue

        if task is None:
            break

        cand_idx, scen_idx, scenario_path, vector, steps = task
        t0 = time.perf_counter()
        prior = vec_to_prior(vector)
        reused = False

        if use_env_cache:
            cached = env_cache.get(scenario_path)
            if cached is not None:
                env_cache.move_to_end(scenario_path)
                env, policy = cached
                reused = True
            else:
                loaded = _load_env_and_meta(scenario_path)
                if loaded is not None:
                    env, meta = loaded
                    policy = policy_cls(meta, env.action_space)
                    if env_cache_size > 0:
                        while len(env_cache) >= env_cache_size:
                            env_cache.popitem(last=False)
                        env_cache[scenario_path] = (env, policy)
                else:
                    env, policy = None, None

            if env is not None:
                loss = _run_cached_episode(env, policy, prior, steps)
            else:
                res = run_scenario(
                    scenario_path, namespace, prior, online_id=True, primal_dual=True, num_steps=steps
                )
                loss = -float(np.mean(res["rewards"]))
        else:
            res = run_scenario(
                scenario_path, namespace, prior, online_id=True, primal_dual=True, num_steps=steps
            )
            loss = -float(np.mean(res["rewards"]))

        elapsed = time.perf_counter() - t0
        result_queue.put((cand_idx, scen_idx, loss, elapsed, reused))


class AffinityWorkerPool:
    """Scenario-affinity multiprocessing pool with work-stealing and bounded env cache."""

    def __init__(
        self,
        n_workers: int,
        n_scens: int,
        use_env_cache: bool,
        env_cache_size: int = 1,
    ) -> None:
        self.ctx = multiprocessing.get_context("spawn")
        self.scen_queues = [self.ctx.Queue() for _ in range(n_scens)]
        self.result_queue = self.ctx.Queue()
        self.stop_event = self.ctx.Event()
        self.n_scens = n_scens
        self.scen_cost_ema = np.ones(n_scens, dtype=float)
        self.workers = []

        for wid in range(n_workers):
            home = wid % n_scens
            proc = self.ctx.Process(
                target=_affinity_worker_loop,
                args=(
                    wid,
                    home,
                    self.scen_queues,
                    self.result_queue,
                    self.stop_event,
                    use_env_cache,
                    env_cache_size,
                ),
            )
            proc.start()
            self.workers.append(proc)

    def evaluate_batch(
        self,
        scenario_strings: list[str],
        vectors: list[np.ndarray],
        steps: int,
        memo: dict[tuple[tuple[float, ...], int], tuple[float, list[float]]],
    ) -> tuple[list[tuple[float, list[float]]], dict[str, Any]]:
        n_cands = len(vectors)
        n_scens = len(scenario_strings)
        results: list[tuple[float, list[float]] | None] = [None] * n_cands
        pending_cands: list[int] = []
        cand_keys: dict[int, tuple[tuple[float, ...], int]] = {}
        memo_hits = 0

        for cid, vec in enumerate(vectors):
            key = (tuple(np.round(vec, 12).tolist()), steps)
            if key in memo:
                results[cid] = memo[key]
                memo_hits += 1
            else:
                cand_keys[cid] = key
                pending_cands.append(cid)

        if not pending_cands:
            return [r for r in results if r is not None], {
                "memo_hits": memo_hits,
                "env_reuses": 0,
                "tasks": 0,
            }

        # LPTF ordering: enqueue slowest scenarios first so heavy buildings never stall batch tail
        scen_order = np.argsort(-self.scen_cost_ema).tolist()
        total_tasks = len(pending_cands) * n_scens
        for scen_idx in scen_order:
            scen_path = scenario_strings[scen_idx]
            q = self.scen_queues[scen_idx]
            for cid in pending_cands:
                q.put((cid, scen_idx, scen_path, vectors[cid].tolist(), steps))

        matrix = np.empty((n_cands, n_scens), dtype=float)
        scen_time_sum = np.zeros(n_scens, dtype=float)
        scen_time_cnt = np.zeros(n_scens, dtype=int)
        env_reuses = 0

        for _ in range(total_tasks):
            cid, scen_idx, loss, elapsed, reused = self.result_queue.get()
            matrix[cid, scen_idx] = loss
            scen_time_sum[scen_idx] += elapsed
            scen_time_cnt[scen_idx] += 1
            if reused:
                env_reuses += 1

        for scen_idx in range(n_scens):
            if scen_time_cnt[scen_idx] > 0:
                avg_s = scen_time_sum[scen_idx] / scen_time_cnt[scen_idx]
                self.scen_cost_ema[scen_idx] = 0.7 * self.scen_cost_ema[scen_idx] + 0.3 * avg_s

        for cid in pending_cands:
            row_losses = matrix[cid].tolist()
            entry = (float(np.mean(matrix[cid])), row_losses)
            results[cid] = entry
            memo[cand_keys[cid]] = entry

        return [r for r in results if r is not None], {
            "memo_hits": memo_hits,
            "env_reuses": env_reuses,
            "tasks": total_tasks,
        }

    def close(self) -> None:
        self.stop_event.set()
        for q in self.scen_queues:
            for _ in self.workers:
                try:
                    q.put_nowait(None)
                except Exception:
                    break
        for proc in self.workers:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()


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


def _auto_workers(requested: int, env_cache_size: int) -> int:
    if requested > 0:
        return requested
    cpu_count = max(1, os.cpu_count() or 1)
    gb_per_worker = 1.4 * max(1, env_cache_size)
    memory_workers = max(1, int(_available_memory_bytes() / (gb_per_worker * 1024**3)))
    return max(1, min(cpu_count, memory_workers))


def _objective(mean_loss: float, losses: list[float], vector: np.ndarray) -> float:
    worst_two = float(np.mean(np.sort(np.asarray(losses, dtype=float))[-min(2, len(losses)):]))
    w_eff = 0.5 * vector[:24]
    db_eff = 0.5 * vector[24:]
    return (
        mean_loss
        + 0.20 * worst_two
        + 1e-5 * float(np.sum(w_eff * w_eff))
        + 5e-6 * float(np.sum(db_eff * db_eff))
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
    p_sigma: np.ndarray,
    p_c: np.ndarray,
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
        "p_sigma": p_sigma.tolist(),
        "p_c": p_c.tolist(),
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
    pool: AffinityWorkerPool,
    scenario_paths: list[Path],
    args: argparse.Namespace,
    namespace: dict[str, Any],
    resume: dict[str, Any] | None,
) -> dict[str, Any]:
    vec_to_prior = namespace["p3_vec_to_prior"]
    n = N_DIM
    popsize = args.popsize
    top_k = args.top_k
    mu = max(top_k, popsize // 2)
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=float))
    weights /= np.sum(weights)
    mu_eff = 1.0 / float(np.sum(weights * weights))
    c_sigma = (mu_eff + 2.0) / (n + mu_eff + 5.0)
    d_sigma = 1.0 + 2.0 * max(0.0, np.sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + c_sigma
    c_c = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
    c1 = 2.0 / ((n + 1.3) ** 2 + mu_eff)
    c_mu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) ** 2 + mu_eff))
    chi_n = np.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

    if resume:
        mean = np.asarray(resume["mean"], dtype=float)
        covariance = np.asarray(resume["covariance"], dtype=float)
        sigma = float(resume["sigma"])
        p_sigma = np.asarray(resume.get("p_sigma", np.zeros(n)), dtype=float)
        p_c = np.asarray(resume.get("p_c", np.zeros(n)), dtype=float)
        best_x = np.asarray(resume["best_x"], dtype=float)
        best_loss = float(resume["best_loss"])
        history = list(resume.get("history", []))
        start_generation = int(resume.get("generation", 0)) + 1
    else:
        mean = np.zeros(n, dtype=float)
        covariance = np.eye(n, dtype=float)
        sigma = float(args.sigma)
        p_sigma = np.zeros(n, dtype=float)
        p_c = np.zeros(n, dtype=float)
        best_x = mean.copy()
        best_loss = float("inf")
        history = []
        start_generation = 0

    scenario_strings = [str(path) for path in scenario_paths]
    memo: dict[tuple[tuple[float, ...], int], tuple[float, list[float]]] = {}
    last_gen = start_generation - 1

    for generation in range(start_generation, args.gens):
        t_gen = time.perf_counter()
        eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (covariance + covariance.T))
        eigenvalues = np.maximum(eigenvalues, 1e-12)
        transform = eigenvectors * np.sqrt(eigenvalues)
        rng = np.random.default_rng(20261210 + generation)
        z_samples = rng.standard_normal((popsize, n))
        population = np.clip(mean + sigma * (z_samples @ transform.T), -4.0, 4.0)
        if generation == 0:
            population[0] = mean.copy()

        t_s1 = time.perf_counter()
        stage1_results, s1_stats = pool.evaluate_batch(
            scenario_strings, list(population), args.stage1_days * 288, memo
        )
        s1_sec = time.perf_counter() - t_s1

        stage1_objectives = np.asarray(
            [
                _objective(mean_loss, scen_losses, vector)
                for (mean_loss, scen_losses), vector in zip(stage1_results, population)
            ],
            dtype=float,
        )
        stage1_order = np.argsort(stage1_objectives)

        stage2_indices = list(stage1_order[:top_k])
        stage2_vectors = [population[index].copy() for index in stage2_indices]
        probe_vec = mean.copy()
        if not any(np.allclose(vector, probe_vec, atol=1e-12) for vector in stage2_vectors):
            stage2_vectors.append(probe_vec)

        t_s2 = time.perf_counter()
        stage2_results, s2_stats = pool.evaluate_batch(
            scenario_strings, stage2_vectors, args.stage2_days * 288, memo
        )
        s2_sec = time.perf_counter() - t_s2

        stage2_objectives = np.asarray(
            [
                _objective(mean_loss, scen_losses, vector)
                for (mean_loss, scen_losses), vector in zip(stage2_results, stage2_vectors)
            ],
            dtype=float,
        )
        stage2_by_index = dict(zip(stage2_indices, stage2_objectives[:len(stage2_indices)]))
        for idx_s2, vec_s2 in enumerate(stage2_vectors):
            obj_s2 = float(stage2_objectives[idx_s2])
            if obj_s2 < best_loss:
                best_loss = obj_s2
                best_x = vec_s2.copy()

        non_s2_objs = [
            float(obj) for idx, obj in enumerate(stage1_objectives) if idx not in stage2_by_index
        ]
        max_s2 = float(np.max(stage2_objectives[: len(stage2_indices)]))
        min_non_s2 = min(non_s2_objs) if non_s2_objs else max_s2
        offset = (max_s2 - min_non_s2) + 1e-4

        ranked = [
            (float(stage2_by_index[idx]) if idx in stage2_by_index else float(obj + offset), idx)
            for idx, obj in enumerate(stage1_objectives)
        ]
        ranked.sort()
        selected = np.asarray([population[idx] for _, idx in ranked[:mu]], dtype=float)
        selected_y = (selected - mean) / max(sigma, 1e-12)
        y_w = np.sum(weights[:, None] * selected_y, axis=0)
        invsqrt_c = (eigenvectors * (1.0 / np.sqrt(eigenvalues))[None, :]) @ eigenvectors.T

        p_sigma = (1.0 - c_sigma) * p_sigma + np.sqrt(c_sigma * (2.0 - c_sigma) * mu_eff) * (invsqrt_c @ y_w)
        hsig = float(
            np.linalg.norm(p_sigma) / np.sqrt(1.0 - (1.0 - c_sigma) ** (2 * (generation + 1)))
            < (1.4 + 2.0 / (n + 1.0)) * chi_n
        )
        p_c = (1.0 - c_c) * p_c + hsig * np.sqrt(c_c * (2.0 - c_c) * mu_eff) * y_w
        mean = np.clip(mean + sigma * y_w, -4.0, 4.0)

        c1a = c1 * (1.0 - (1.0 - hsig) * c_c * (2.0 - c_c))
        covariance = (
            (1.0 - c1a - c_mu) * covariance
            + c1 * np.outer(p_c, p_c)
            + c_mu * np.sum(weights[:, None, None] * selected_y[:, :, None] * selected_y[:, None, :], axis=0)
        )
        covariance = 0.5 * (covariance + covariance.T)
        sigma = float(np.clip(sigma * np.exp((c_sigma / d_sigma) * (np.linalg.norm(p_sigma) / chi_n - 1.0)), 0.02, 1.0))

        prior = vec_to_prior(best_x)
        rec = {
            "generation": generation,
            "best_loss": best_loss,
            "stage1_best": float(np.min(stage1_objectives)),
            "stage2_best": float(np.min(stage2_objectives)),
            "sigma": sigma,
            "elapsed_s": round(time.perf_counter() - t_gen, 1),
            "stage1_s": round(s1_sec, 1),
            "stage2_s": round(s2_sec, 1),
            "env_reuses": s1_stats["env_reuses"] + s2_stats["env_reuses"],
            "memo_hits": s1_stats["memo_hits"] + s2_stats["memo_hits"],
        }
        history.append(rec)
        payload = _checkpoint_payload(
            generation, mean, covariance, sigma, p_sigma, p_c, best_x, best_loss, history, prior
        )
        _atomic_json(args.ckpt, payload)
        print(json.dumps(rec, sort_keys=True), flush=True)
        last_gen = generation

    return _checkpoint_payload(
        max(0, last_gen), mean, covariance, sigma, p_sigma, p_c, best_x, best_loss, history, vec_to_prior(best_x)
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optimized Multi-fidelity CMA-ES for clco_lean Phase 3")
    parser.add_argument("--scenarios-json", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--popsize", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--gens", type=int, default=15)
    parser.add_argument("--sigma", type=float, default=0.25)
    parser.add_argument("--stage1-days", type=int, default=5)
    parser.add_argument("--stage2-days", type=int, default=14)
    parser.add_argument("--env-cache-size", type=int, default=1, help="Max cached envs per worker (0 disables cache)")
    parser.add_argument("--no-env-cache", action="store_true")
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

    namespace = load_policy_namespace()
    use_env_cache = (not args.no_env_cache) and (args.env_cache_size > 0)
    if use_env_cache:
        use_env_cache = _verify_env_reuse(str(scenario_paths[0]), namespace)
        print(f"[init] env_cache_verified={use_env_cache} cache_size={args.env_cache_size}", flush=True)

    workers = _auto_workers(args.workers, args.env_cache_size if use_env_cache else 1)
    resume = _load_resume(args.ckpt) if args.resume else None
    print(f"[init] workers={workers} scenarios={len(scenario_paths)}", flush=True)

    pool = AffinityWorkerPool(
        n_workers=workers,
        n_scens=len(scenario_paths),
        use_env_cache=use_env_cache,
        env_cache_size=args.env_cache_size,
    )
    try:
        result = _cmaes(pool, scenario_paths, args, namespace, resume)
    finally:
        pool.close()

    _atomic_json(args.ckpt, result)
    print(f"Saved checkpoint and exported prior to {args.ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())