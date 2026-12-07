#!/usr/bin/env python3
"""CPU-Only Offline-to-Dyna Training Pipeline for PG-RL-MPC (SPEC.MD §4).

Stages:
  0. --collect-bank : Parallel multi-policy PDE rollout bank (artifacts/pde_bank.npz) with 1-step lag alignment.
  1. ZLP-Forecaster : Causal 30D Quantile MLP + CQR on weather CSVs (LOCO validation on minneapolis + full deploy).
  2. PIGR-WM        : GeoParamNet + ResDynNet (SNGP <= 0.95) on causal 5x5 DF-RLS residuals (LOBO on building_train_4 + full).
  3-4. Joint RL     : Simultaneous Multi-Task Offline IQL (tau=0.75) + Differentiable 3-Node DPC + Zero-Residual Anchor.
  5. OOD & Export   : 16D Mahalanobis calibration + allow_pickle=False weights_unified.npz export.
"""

from __future__ import annotations

import argparse
import copy
import concurrent.futures
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings.baselines.pg_rl_mpc.forecaster_ml import (
    ZLPForecaster,
    extract_wx_features_30d,
    init_weather_ml_state,
)
from smart_buildings.baselines.pg_rl_mpc.geometry_gnn import (
    GeoParamNet,
    extract_geometry_v2,
    init_rc_params_3node,
)
from smart_buildings.baselines.pg_rl_mpc.mapping import (
    build_index_maps,
    compute_marginal_energy_weights,
    decode_observation,
)
from smart_buildings.baselines.pg_rl_mpc.plant_shield import (
    compute_reachable_tube,
    compute_reachable_tube_blocks,
)
from smart_buildings.baselines.pg_rl_mpc.rl_value_mpc import PIVGMPCAgent
from smart_buildings.baselines.pg_rl_mpc.types import (
    AHU_MAX_FLOW_M3S,
    BOILER_C_TANK_JK,
    BOILER_MAX_BURN_EXCESS_W,
    BOILER_UA_LOSS_WK,
    CAP_AIR_HVAC,
    DT_SEC,
    GAS_PRICE_USD_PER_J,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
    VAV_MAX_DISCHARGE_K,
    VAV_MAX_FLOW_M3S,
    WATER_TEMP_MAX_K,
    ZLP_KNOTS,
    RLMPCConfig,
)
from smart_buildings.baselines.pg_rl_mpc.world_model import (
    ResDynNet,
    _build_phi_lin_5,
    _update_5x5_df_rls,
    build_lti_block_ops,
    compute_3node_schur,
    init_world_model_state,
    orthogonal_project_tikhonov,
    propagate_3node_step,
    refresh_rc_derived_3node,
)

DEFAULT_BANK_PATH = PROJECT_ROOT / "artifacts" / "pde_bank.npz"
DEFAULT_WEIGHTS_PATH = (
    PROJECT_ROOT / "smart_buildings" / "baselines" / "pg_rl_mpc" / "weights" / "weights_unified.npz"
)


# ---------------------------------------------------------------------------
# Stage 0: Parallel Multi-Policy PDE Rollout Collection (Exact 1-Step Lag)
# ---------------------------------------------------------------------------
def _collect_single_episode(task: tuple[str, str, int, int]) -> dict[str, Any]:
    """Worker collecting one episode of (n_steps) transitions with exact 1-step lag alignment."""
    scenario_dir_str, policy_kind, n_steps, seed = task
    scenario_dir = Path(scenario_dir_str)
    bldg_name = scenario_dir.parent.name
    weather_name = scenario_dir.name

    # Local imports inside worker so multiprocessing on Windows stays clean
    from smart_buildings.baselines.bang_bang import BangBangPolicy
    from smart_buildings.baselines.pg_aempc import PGAEMPCPolicy, PolicyConfig
    from smart_buildings.baselines.pg_rl_mpc import PGRLMPCPolicy
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    env = load_hybrid_environment(scenario_dir / "config.gin")
    obs, _ = env.reset()
    meta = create_building_meta_data(env, scenario_dir)
    action_spec = env.action_spec()

    if policy_kind == "pg_rl_mpc":
        pol = PGRLMPCPolicy(meta, action_spec)
    elif policy_kind == "pg_rl_mpc_perturbed":
        rng_p = np.random.default_rng(seed)
        cfg_rl = RLMPCConfig(
            delta_pad_k=float(rng_p.uniform(0.10, 0.35)),
            alpha_empc=float(rng_p.uniform(0.7, 1.4)),
            tau_smooth=float(rng_p.uniform(0.78, 0.92)),
        )
        pol = PGRLMPCPolicy(meta, action_spec, config=cfg_rl)
    elif policy_kind == "pg_aempc":
        pol = PGAEMPCPolicy(meta, action_spec)
    elif policy_kind == "pg_aempc_perturbed":
        rng_p = np.random.default_rng(seed)
        cfg_p = PolicyConfig(
            delta_pad_k=float(rng_p.uniform(0.10, 0.45)),
            alpha_empc=float(rng_p.uniform(0.6, 1.6)),
            tau_smooth=float(rng_p.uniform(0.75, 0.94)),
        )
        pol = PGAEMPCPolicy(meta, action_spec, config=cfg_p)
    elif policy_kind == "pid_water":
        pol = PIDWaterResetPolicy(meta, action_spec)
    else:
        pol = BangBangPolicy(meta, action_spec)

    idx = build_index_maps(meta, action_spec)
    geom = extract_geometry_v2(
        floor_plan=meta.get("floor_plan"),
        zone_map=meta.get("zone_map"),
        room_nums=idx.room_nums,
        num_floors=int(meta.get("num_floors", 1)),
    )

    v_zones = idx.V
    k_ahus = idx.K

    # Run n_steps + 2 observations so obs_{t+1} gives T(t) and obs_{t+2} gives T(t+1)
    obs_list: list[np.ndarray] = [np.asarray(obs, dtype=np.float32).copy()]
    dec_list = []
    d0, prev_clean = decode_observation(obs, idx, step_count=0)
    dec_list.append(d0)
    rewards = np.zeros(n_steps + 1, dtype=np.float32)

    for t in range(n_steps + 1):
        act = pol.get_action(obs_list[-1])
        obs_next, rew, terminated, truncated, _ = env.step(act)
        rewards[t] = float(rew)
        obs_list.append(np.asarray(obs_next, dtype=np.float32).copy())
        d_next, prev_clean = decode_observation(obs_next, idx, step_count=t + 1, prev_obs_clean=prev_clean)
        dec_list.append(d_next)
        if terminated or truncated:
            break

    actual_n = min(n_steps, len(dec_list) - 2)
    z_t_air = np.zeros((actual_n, v_zones), dtype=np.float32)
    z_t_air_next = np.zeros((actual_n, v_zones), dtype=np.float32)
    z_damper = np.zeros((actual_n, v_zones), dtype=np.float32)
    z_reheat = np.zeros((actual_n, v_zones), dtype=np.float32)
    z_v_max = np.zeros((actual_n, v_zones), dtype=np.float32)

    step_t_out = np.zeros(actual_n, dtype=np.float32)
    step_t_w = np.zeros(actual_n, dtype=np.float32)
    step_t_w_next = np.zeros(actual_n, dtype=np.float32)
    step_hws_dp = np.zeros(actual_n, dtype=np.float32)
    step_hws_run = np.zeros(actual_n, dtype=np.int8)
    step_sec = np.zeros(actual_n, dtype=np.float32)
    step_wd = np.zeros(actual_n, dtype=np.int8)
    step_comf_now = np.zeros(actual_n, dtype=np.int8)
    step_comf_soon = np.zeros(actual_n, dtype=np.int8)
    step_n_occ = np.zeros(actual_n, dtype=np.float32)
    step_rew = rewards[:actual_n].copy()

    ahu_run = np.zeros((actual_n, k_ahus), dtype=np.int8)
    ahu_flow = np.zeros((actual_n, k_ahus), dtype=np.float32)
    ahu_p_st = np.zeros((actual_n, k_ahus), dtype=np.float32)
    ahu_recirc = np.zeros((actual_n, k_ahus), dtype=np.float32)
    ahu_oat = np.zeros((actual_n, k_ahus), dtype=np.float32)

    for t in range(actual_n):
        d_t = dec_list[t]
        d_tp1 = dec_list[t + 1]
        d_tp2 = dec_list[t + 2]
        # Exact 1-step lag alignment: obs_{t+1} reports T(t), obs_{t+2} reports T(t+1)
        z_t_air[t] = d_tp1.zone_temps_k.astype(np.float32)
        z_t_air_next[t] = d_tp2.zone_temps_k.astype(np.float32)
        z_damper[t] = d_tp1.zone_dampers.astype(np.float32)
        z_reheat[t] = d_tp1.zone_reheats.astype(np.float32)
        z_v_max[t] = d_tp1.zone_max_flows.astype(np.float32)

        step_t_out[t] = float(d_t.t_out_mean_k)
        step_t_w[t] = float(d_t.t_water_k)
        step_t_w_next[t] = float(d_tp1.t_water_k)
        step_hws_dp[t] = float(d_tp1.hws_dp_bar_obs)
        step_hws_run[t] = 1 if d_tp1.hws_run_obs else 0
        step_sec[t] = float(d_t.sec_of_day)
        step_wd[t] = int(d_t.weekday)
        step_comf_now[t] = 1 if d_t.comfort_now else 0
        step_comf_soon[t] = 1 if d_t.comfort_soon else 0
        step_n_occ[t] = float(d_tp1.num_occupants)

        ahu_run[t] = (d_tp1.ahu_run_obs >= 0.5).astype(np.int8)
        ahu_flow[t] = d_tp1.ahu_flows_m3s.astype(np.float32)
        ahu_p_st[t] = d_tp1.ahu_static_press_pa.astype(np.float32)
        ahu_recirc[t] = d_tp1.ahu_recirc.astype(np.float32)
        ahu_oat[t] = d_t.ahu_oats_k.astype(np.float32)

    return {
        "building": bldg_name,
        "weather": weather_name,
        "policy": policy_kind,
        "V": v_zones,
        "K": k_ahus,
        "n_steps": actual_n,
        "g_z": geom.g_z.astype(np.float32),
        "e_raw": geom.e_raw.astype(np.float32),
        "edge_src": geom.edge_src.astype(np.int32),
        "edge_dst": geom.edge_dst.astype(np.int32),
        "l_int_wall": geom.l_int_wall_mat[geom.edge_src, geom.edge_dst].astype(np.float32)
        if geom.edge_src.size > 0
        else np.zeros(0, dtype=np.float32),
        "l_door": geom.l_door_mat[geom.edge_src, geom.edge_dst].astype(np.float32)
        if geom.edge_src.size > 0
        else np.zeros(0, dtype=np.float32),
        "zone_to_ahu": idx.zone_to_ahu.astype(np.int32),
        "n_tot": geom.n_tot.astype(np.float32),
        "n_mass": geom.n_mass.astype(np.float32),
        "n_ext_aug": geom.n_ext_aug.astype(np.float32),
        "n_ext_faces": geom.n_ext_faces.astype(np.float32),
        "n_int_faces": geom.n_int_faces.astype(np.float32),
        "l_ext_m": geom.l_ext_m.astype(np.float32),
        "comfort_win": np.array(idx.comfort_temp_window, dtype=np.float32),
        "eco_win": np.array(idx.eco_temp_window, dtype=np.float32),
        "z_t_air": z_t_air,
        "z_t_air_next": z_t_air_next,
        "z_damper": z_damper,
        "z_reheat": z_reheat,
        "z_v_max": z_v_max,
        "step_t_out": step_t_out,
        "step_t_w": step_t_w,
        "step_t_w_next": step_t_w_next,
        "step_hws_dp": step_hws_dp,
        "step_hws_run": step_hws_run,
        "step_sec": step_sec,
        "step_wd": step_wd,
        "step_comf_now": step_comf_now,
        "step_comf_soon": step_comf_soon,
        "step_n_occ": step_n_occ,
        "step_rew": step_rew,
        "ahu_run": ahu_run,
        "ahu_flow": ahu_flow,
        "ahu_p_st": ahu_p_st,
        "ahu_recirc": ahu_recirc,
        "ahu_oat": ahu_oat,
    }


def collect_pde_bank(
    bank_path: Path,
    n_steps: int = 8640,
    num_workers: int = 6,
    all_scenarios: bool = False,
) -> None:
    """Collect diverse episodes covering training buildings & climates in parallel (12 curated or all 30 + DAgger)."""
    t0 = time.perf_counter()
    scen_root = PROJECT_ROOT / "smart_buildings" / "training_scenarios"
    if all_scenarios:
        # All 30 training scenarios (6 buildings x 5 climates) with balanced DAgger/Dyna-RLPD + expert + off-policy mix
        plan = [
            # building_train_1
            ("building_train_1/atlanta_2", "pg_rl_mpc"),
            ("building_train_1/denver_7", "pg_rl_mpc"),
            ("building_train_1/fairbanks_1", "pg_rl_mpc"),
            ("building_train_1/phoenix_5", "pg_rl_mpc_perturbed"),
            ("building_train_1/singapore_8", "pg_aempc"),
            # building_train_2
            ("building_train_2/atlanta_3", "pid_water"),
            ("building_train_2/denver_8", "pg_aempc_perturbed"),
            ("building_train_2/fairbanks_2", "pg_aempc"),
            ("building_train_2/phoenix_6", "pg_rl_mpc"),
            ("building_train_2/singapore_1", "pg_rl_mpc_perturbed"),
            # building_train_4
            ("building_train_4/atlanta_5", "pg_aempc"),
            ("building_train_4/denver_2", "pid_water"),
            ("building_train_4/fairbanks_4", "pg_rl_mpc"),
            ("building_train_4/phoenix_8", "pg_rl_mpc"),
            ("building_train_4/singapore_3", "pg_aempc_perturbed"),
            # building_train_5
            ("building_train_5/atlanta_6", "pg_rl_mpc_perturbed"),
            ("building_train_5/denver_3", "pg_aempc"),
            ("building_train_5/fairbanks_5", "pid_water"),
            ("building_train_5/phoenix_1", "pg_aempc"),
            ("building_train_5/singapore_4", "bang_bang"),
            # building_train_7
            ("building_train_7/atlanta_8", "pg_aempc_perturbed"),
            ("building_train_7/denver_5", "pg_rl_mpc"),
            ("building_train_7/fairbanks_7", "pg_aempc"),
            ("building_train_7/phoenix_3", "pid_water"),
            ("building_train_7/singapore_6", "bang_bang"),
            # building_train_8
            ("building_train_8/atlanta_1", "pid_water"),
            ("building_train_8/denver_6", "pg_aempc_perturbed"),
            ("building_train_8/fairbanks_8", "pg_rl_mpc"),
            ("building_train_8/phoenix_4", "pg_rl_mpc_perturbed"),
            ("building_train_8/singapore_7", "pg_aempc"),
        ]
    else:
        # 12 curated episodes spanning all 6 training buildings, all 5 generated climates, and 4 policies
        plan = [
            ("building_train_1/fairbanks_1", "pg_aempc"),
            ("building_train_1/phoenix_5", "pg_aempc_perturbed"),
            ("building_train_2/phoenix_6", "pg_aempc"),
            ("building_train_2/atlanta_3", "pid_water"),
            ("building_train_4/fairbanks_4", "pg_aempc"),
            ("building_train_4/singapore_3", "pg_aempc_perturbed"),
            ("building_train_5/denver_3", "pg_aempc"),
            ("building_train_5/fairbanks_5", "pid_water"),
            ("building_train_7/phoenix_3", "pg_aempc"),
            ("building_train_7/singapore_6", "bang_bang"),
            ("building_train_8/fairbanks_8", "pg_aempc"),
            ("building_train_8/denver_6", "pg_aempc_perturbed"),
        ]
    tasks = []
    for i, (rel, pol_k) in enumerate(plan):
        sdir = scen_root / rel
        if (sdir / "config.gin").is_file():
            tasks.append((str(sdir), pol_k, int(n_steps), 100 + i))
    print(f"[Stage 0] Collecting {len(tasks)} episodes x {n_steps} steps using {num_workers} workers...")

    episodes: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as pool:
        for res in pool.map(_collect_single_episode, tasks):
            episodes.append(res)
            print(
                f"  collected {res['building']}/{res['weather']} ({res['policy']}): "
                f"V={res['V']}, K={res['K']}, steps={res['n_steps']}, mean_rew={float(np.mean(res['step_rew'])):.4f}"
            )

    # Pack ragged compressed .npz
    e_cnt = len(episodes)
    ep_V = np.array([e["V"] for e in episodes], dtype=np.int32)
    ep_K = np.array([e["K"] for e in episodes], dtype=np.int32)
    ep_n_steps = np.array([e["n_steps"] for e in episodes], dtype=np.int32)
    ep_step_ptr = np.concatenate(([0], np.cumsum(ep_n_steps))).astype(np.int64)
    ep_zone_step_ptr = np.concatenate(([0], np.cumsum(ep_n_steps * ep_V))).astype(np.int64)
    ep_ahu_step_ptr = np.concatenate(([0], np.cumsum(ep_n_steps * ep_K))).astype(np.int64)
    ep_zone_ptr = np.concatenate(([0], np.cumsum(ep_V))).astype(np.int64)
    ep_edge_ptr = np.concatenate(([0], np.cumsum([e["edge_src"].size for e in episodes]))).astype(np.int64)

    bank_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        bank_path,
        ep_building=np.array([e["building"] for e in episodes]),
        ep_weather=np.array([e["weather"] for e in episodes]),
        ep_policy=np.array([e["policy"] for e in episodes]),
        ep_V=ep_V,
        ep_K=ep_K,
        ep_n_steps=ep_n_steps,
        ep_step_ptr=ep_step_ptr,
        ep_zone_step_ptr=ep_zone_step_ptr,
        ep_ahu_step_ptr=ep_ahu_step_ptr,
        ep_zone_ptr=ep_zone_ptr,
        ep_edge_ptr=ep_edge_ptr,
        bldg_g_z=np.concatenate([e["g_z"] for e in episodes], axis=0),
        bldg_e_raw=np.concatenate([e["e_raw"] for e in episodes], axis=0)
        if ep_edge_ptr[-1] > 0
        else np.zeros((0, 6), dtype=np.float32),
        bldg_edge_src=np.concatenate([e["edge_src"] for e in episodes], axis=0),
        bldg_edge_dst=np.concatenate([e["edge_dst"] for e in episodes], axis=0),
        bldg_l_int_wall=np.concatenate([e["l_int_wall"] for e in episodes], axis=0),
        bldg_l_door=np.concatenate([e["l_door"] for e in episodes], axis=0),
        bldg_zone_to_ahu=np.concatenate([e["zone_to_ahu"] for e in episodes], axis=0),
        bldg_n_tot=np.concatenate([e["n_tot"] for e in episodes], axis=0),
        bldg_n_mass=np.concatenate([e["n_mass"] for e in episodes], axis=0),
        bldg_n_ext_aug=np.concatenate([e["n_ext_aug"] for e in episodes], axis=0),
        bldg_n_ext_faces=np.concatenate([e["n_ext_faces"] for e in episodes], axis=0),
        bldg_n_int_faces=np.concatenate([e["n_int_faces"] for e in episodes], axis=0),
        bldg_l_ext_m=np.concatenate([e["l_ext_m"] for e in episodes], axis=0),
        bldg_comfort_win=np.stack([e["comfort_win"] for e in episodes], axis=0),
        bldg_eco_win=np.stack([e["eco_win"] for e in episodes], axis=0),
        step_t_out=np.concatenate([e["step_t_out"] for e in episodes], axis=0),
        step_t_w=np.concatenate([e["step_t_w"] for e in episodes], axis=0),
        step_t_w_next=np.concatenate([e["step_t_w_next"] for e in episodes], axis=0),
        step_hws_dp_bar=np.concatenate([e["step_hws_dp"] for e in episodes], axis=0),
        step_hws_run=np.concatenate([e["step_hws_run"] for e in episodes], axis=0),
        step_sec_of_day=np.concatenate([e["step_sec"] for e in episodes], axis=0),
        step_weekday=np.concatenate([e["step_wd"] for e in episodes], axis=0),
        step_comfort_now=np.concatenate([e["step_comf_now"] for e in episodes], axis=0),
        step_comfort_soon=np.concatenate([e["step_comf_soon"] for e in episodes], axis=0),
        step_n_occ=np.concatenate([e["step_n_occ"] for e in episodes], axis=0),
        step_reward=np.concatenate([e["step_rew"] for e in episodes], axis=0),
        z_t_air=np.concatenate([e["z_t_air"].ravel() for e in episodes], axis=0),
        z_t_air_next=np.concatenate([e["z_t_air_next"].ravel() for e in episodes], axis=0),
        z_damper_eff=np.concatenate([e["z_damper"].ravel() for e in episodes], axis=0),
        z_reheat_eff=np.concatenate([e["z_reheat"].ravel() for e in episodes], axis=0),
        z_v_max=np.concatenate([e["z_v_max"].ravel() for e in episodes], axis=0),
        ahu_run=np.concatenate([e["ahu_run"].ravel() for e in episodes], axis=0),
        ahu_flow=np.concatenate([e["ahu_flow"].ravel() for e in episodes], axis=0),
        ahu_p_st=np.concatenate([e["ahu_p_st"].ravel() for e in episodes], axis=0),
        ahu_recirc=np.concatenate([e["ahu_recirc"].ravel() for e in episodes], axis=0),
        ahu_oat=np.concatenate([e["ahu_oat"].ravel() for e in episodes], axis=0),
    )
    mb = bank_path.stat().st_size / (1024 * 1024)
    print(f"[Stage 0] Saved {bank_path} ({mb:.2f} MB) in {time.perf_counter() - t0:.1f}s")


def _load_linear_t(mod: nn.Linear, w: dict[str, np.ndarray], wk: str, bk: str | None = None) -> None:
    if wk in w:
        with torch.no_grad():
            mod.weight.copy_(torch.from_numpy(np.asarray(w[wk], dtype=np.float32).T))
    if bk is not None and mod.bias is not None and bk in w:
        with torch.no_grad():
            mod.bias.copy_(torch.from_numpy(np.asarray(w[bk], dtype=np.float32).ravel()))


def _load_ln(mod: nn.LayerNorm, w: dict[str, np.ndarray], gk: str, bk: str) -> None:
    if gk in w and bk in w:
        with torch.no_grad():
            mod.weight.copy_(torch.from_numpy(np.asarray(w[gk], dtype=np.float32).ravel()))
            mod.bias.copy_(torch.from_numpy(np.asarray(w[bk], dtype=np.float32).ravel()))


# ---------------------------------------------------------------------------
# Stage 1: ZLP-Forecaster + CQR (Zero-Leakage Weather CSVs)
# ---------------------------------------------------------------------------
class _TorchZLPNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(30, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc_out = nn.Linear(64, 36)

    def load_weights(self, w: dict[str, np.ndarray]) -> bool:
        if "fc/w1" not in w:
            return False
        _load_linear_t(self.fc1, w, "fc/w1", "fc/b1")
        _load_linear_t(self.fc2, w, "fc/w2", "fc/b2")
        _load_linear_t(self.fc_out, w, "fc/w_out", "fc/b_out")
        return True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = F.silu(self.fc1(x))
        h2 = h1 + F.silu(self.fc2(h1))
        out = self.fc_out(h2)
        d_med = out[:, :12]
        d_lo = F.softplus(out[:, 12:24])
        d_hi = F.softplus(out[:, 24:36])
        return d_med, d_lo, d_hi


# Per-file weather dataset cache: each CSV is processed independently (fresh RLS state per file),
# so results can be cached across LOCO/FULL fits and computed in parallel worker processes.
_WX_BASE_STRIDE = 12
_WX_CACHE: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _build_weather_file(csv_p: str | Path, stride: int = _WX_BASE_STRIDE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (x, y, ar1) arrays for a single weather CSV (picklable top-level worker)."""
    knots = np.asarray(ZLP_KNOTS, dtype=np.int32)
    max_k = int(knots[-1])
    x_list, y_list, ar1_list = [], [], []

    for csv_p in (Path(csv_p),):
        df = pd.read_csv(csv_p)
        temp_c = pd.to_numeric(df["TempC"], errors="coerce").interpolate().bfill().ffill().to_numpy(dtype=np.float64)
        temp_k_hr = temp_c + 273.15
        # Linearly interpolate hourly -> 5-minute (12 steps/hour)
        n_hr = temp_k_hr.size
        t_hr = np.arange(n_hr, dtype=np.float64)
        t_5m = np.arange(0.0, float(n_hr - 1), 1.0 / 12.0, dtype=np.float64)
        temp_5m = np.interp(t_5m, t_hr, temp_k_hr)
        n_5m = temp_5m.size

        ws = init_weather_ml_state(float(temp_5m[0]))
        omega = 2.0 * math.pi / 86400.0
        for step in range(n_5m - max_k):
            t_cur = float(temp_5m[step])
            sec = float((step * 300) % 86400)
            if step >= 1:
                ang = omega * sec
                psi = np.array([1.0, math.cos(ang), math.sin(ang), math.cos(2 * ang), math.sin(2 * ang)])
                err = t_cur - float(psi @ ws.w_harm)
                p_psi = ws.P_harm @ psi
                denom = max(0.9965 * 0.25 + float(psi @ p_psi), 1e-9)
                k_g = p_psi / denom
                ws.w_harm = ws.w_harm + k_g * err
                p_new = (ws.P_harm - np.outer(k_g, p_psi)) / 0.9965
                ws.P_harm = 0.5 * (p_new + p_new.T)
                ws.n_samples += 1

            if step % stride == 0:
                z_wx, _, _ = extract_wx_features_30d(t_cur, sec, ws)
                y_delta = temp_5m[step + knots] - t_cur
                # Baseline DiurnalHarmonicAR1 prediction for comparison
                beta_b = min(1.0, float(ws.n_samples) / 36.0)
                t_fut = sec + DT_SEC * knots.astype(np.float64)
                ang0 = omega * sec
                th0 = float(np.array([1.0, math.cos(ang0), math.sin(ang0), math.cos(2 * ang0), math.sin(2 * ang0)]) @ ws.w_harm)
                angf = omega * t_fut
                thf = (
                    ws.w_harm[0]
                    + ws.w_harm[1] * np.cos(angf)
                    + ws.w_harm[2] * np.sin(angf)
                    + ws.w_harm[3] * np.cos(2 * angf)
                    + ws.w_harm[4] * np.sin(2 * angf)
                )
                ar1_delta = beta_b * (thf - th0 + (0.985 ** knots.astype(np.float64) - 1.0) * (t_cur - th0))
                x_list.append(z_wx)
                y_list.append(y_delta.astype(np.float32))
                ar1_list.append(ar1_delta.astype(np.float32))

            ws.t_out_hist[ws.hist_count % 289] = t_cur
            ws.hist_count += 1
            ws.last_t_out = t_cur

    if not x_list:
        return (
            np.zeros((0, 30), dtype=np.float32),
            np.zeros((0, knots.size), dtype=np.float32),
            np.zeros((0, knots.size), dtype=np.float32),
        )
    return np.stack(x_list, axis=0), np.stack(y_list, axis=0), np.stack(ar1_list, axis=0)


def _prefetch_weather(csv_files: list[Path], num_workers: int = 6) -> None:
    """Fill the per-file cache at the base stride (serial on Windows to avoid torch spawn overhead)."""
    todo = [str(p) for p in csv_files if (str(p), _WX_BASE_STRIDE) not in _WX_CACHE]
    if not todo:
        return
    # On Windows ('spawn'), each worker re-imports torch+pandas (~3-4s each), slower than 6 serial CSVs.
    n_w = 1 if os.name == "nt" else max(1, min(int(num_workers), len(todo), os.cpu_count() or 1))
    if n_w == 1:
        for p in todo:
            _WX_CACHE[(p, _WX_BASE_STRIDE)] = _build_weather_file(p, _WX_BASE_STRIDE)
        return
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
            for p, res in zip(todo, ex.map(_build_weather_file, todo, [_WX_BASE_STRIDE] * len(todo))):
                _WX_CACHE[(p, _WX_BASE_STRIDE)] = res
    except Exception as exc:  # pragma: no cover - fall back to serial on pool failure
        print(f"[Stage 1] Parallel weather prefetch failed ({exc!r}); falling back to serial.")
        for p in todo:
            if (p, _WX_BASE_STRIDE) not in _WX_CACHE:
                _WX_CACHE[(p, _WX_BASE_STRIDE)] = _build_weather_file(p, _WX_BASE_STRIDE)


def _build_weather_dataset(csv_files: list[Path], stride: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build causal 30D features (N, 30), knot delta targets (N, 12), and AR1 baseline delta preds (N, 12).

    Strides that are multiples of the base stride reuse the cached base-stride samples
    (samples at step % (m*12) == 0 are exactly every m-th base sample, starting at step 0).
    """
    xs, ys, ars = [], [], []
    for csv_p in csv_files:
        key_p = str(csv_p)
        if stride % _WX_BASE_STRIDE == 0:
            if (key_p, _WX_BASE_STRIDE) not in _WX_CACHE:
                _WX_CACHE[(key_p, _WX_BASE_STRIDE)] = _build_weather_file(key_p, _WX_BASE_STRIDE)
            x, y, a = _WX_CACHE[(key_p, _WX_BASE_STRIDE)]
            step = stride // _WX_BASE_STRIDE
            x, y, a = x[::step], y[::step], a[::step]
        else:
            if (key_p, stride) not in _WX_CACHE:
                _WX_CACHE[(key_p, stride)] = _build_weather_file(key_p, stride)
            x, y, a = _WX_CACHE[(key_p, stride)]
        xs.append(x)
        ys.append(y)
        ars.append(a)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(ars, axis=0)


def _pinball_loss(y: torch.Tensor, y_hat: torch.Tensor, q: float) -> torch.Tensor:
    err = y - y_hat
    return torch.mean(torch.maximum(q * err, (q - 1.0) * err))


def train_stage1_zlp(
    holdout_weather: str | None = "minneapolis",
    epochs: int = 35,
    resume_w: dict[str, np.ndarray] | None = None,
    num_workers: int = 6,
) -> dict[str, np.ndarray]:
    """Train ZLP-Forecaster + CQR with LOCO validation and return deploy weights."""
    t0 = time.perf_counter()
    csv_dir = PROJECT_ROOT / "smart_buildings" / "weather" / "csv"
    all_csvs = sorted(csv_dir.glob("*.csv"))
    if not all_csvs:
        raise FileNotFoundError(f"No weather CSVs in {csv_dir}")
    # Each CSV is featurized exactly once (in parallel) and reused by LOCO, FULL and validation.
    _prefetch_weather(all_csvs, num_workers=num_workers)
    print(f"[Stage 1] Weather features ready in {time.perf_counter() - t0:.1f}s")

    def _fit_one(
        train_csvs: list[Path],
        val_csvs: list[Path],
        label: str,
        init_w: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        x_tr, y_tr, _ = _build_weather_dataset(train_csvs, stride=12)
        if init_w is not None and "fc/in_mean" in init_w and "fc/in_std" in init_w:
            in_mean = np.asarray(init_w["fc/in_mean"], dtype=np.float32).ravel()
            in_std = np.maximum(np.asarray(init_w["fc/in_std"], dtype=np.float32).ravel(), 1e-3)
        else:
            in_mean = np.mean(x_tr, axis=0).astype(np.float32)
            in_std = np.maximum(np.std(x_tr, axis=0), 1e-3).astype(np.float32)
        x_tr_n = (x_tr - in_mean[None, :]) / in_std[None, :]

        # Split 85% train / 15% CQR calibration
        n_tot = x_tr_n.shape[0]
        rng = np.random.default_rng(42)
        perm = rng.permutation(n_tot)
        n_cal = max(256, int(0.15 * n_tot))
        cal_idx, tr_idx = perm[:n_cal], perm[n_cal:]

        model = _TorchZLPNet()
        resumed = (init_w is not None) and model.load_weights(init_w)
        lr_zlp = 8.0e-4 if resumed else 2.5e-3
        if resumed:
            print(f"[Stage 1 {label}] Resumed ZLP weights from checkpoint (lr={lr_zlp:.1e})")
        opt = torch.optim.AdamW(model.parameters(), lr=lr_zlp, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

        xt = torch.from_numpy(x_tr_n[tr_idx])
        yt = torch.from_numpy(y_tr[tr_idx])
        batch_sz = 512

        for _ in range(epochs):
            model.train()
            p_ep = torch.randperm(xt.shape[0])
            for s in range(0, xt.shape[0], batch_sz):
                b = p_ep[s : s + batch_sz]
                d_med, d_lo, d_hi = model(xt[b])
                loss = (
                    _pinball_loss(yt[b], d_med, 0.50)
                    + _pinball_loss(yt[b], d_med - d_lo, 0.10)
                    + _pinball_loss(yt[b], d_med + d_hi, 0.90)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            d_med_c, d_lo_c, d_hi_c = model(torch.from_numpy(x_tr_n[cal_idx]))
            q10_c = (d_med_c - d_lo_c).numpy()
            q90_c = (d_med_c + d_hi_c).numpy()
            y_c = y_tr[cal_idx]
            cqr_lo = np.quantile(q10_c - y_c, 0.90, axis=0).astype(np.float32)
            cqr_hi = np.quantile(y_c - q90_c, 0.90, axis=0).astype(np.float32)
            cqr_lo = np.clip(cqr_lo, -2.0, 5.0)
            cqr_hi = np.clip(cqr_hi, -2.0, 5.0)

            if val_csvs:
                x_v, y_v, ar1_v = _build_weather_dataset(val_csvs, stride=24)
                x_vn = (x_v - in_mean[None, :]) / in_std[None, :]
                dm_v, dl_v, dh_v = model(torch.from_numpy(x_vn))
                mae_zlp = float(np.mean(np.abs(dm_v.numpy() - y_v)))
                mae_ar1 = float(np.mean(np.abs(ar1_v - y_v)))
                cov = float(
                    np.mean(
                        (y_v >= dm_v.numpy() - dl_v.numpy() - cqr_lo[None, :])
                        & (y_v <= dm_v.numpy() + dh_v.numpy() + cqr_hi[None, :])
                    )
                )
                print(
                    f"[Stage 1 {label}] LOCO MAE ZLP={mae_zlp:.3f} K vs AR1={mae_ar1:.3f} K | "
                    f"80% CQR coverage={cov*100:.1f}%"
                )

        return {
            "fc/knots": np.asarray(ZLP_KNOTS, dtype=np.int32),
            "fc/in_mean": in_mean,
            "fc/in_std": in_std,
            "fc/w1": model.fc1.weight.detach().numpy().T.astype(np.float32),
            "fc/b1": model.fc1.bias.detach().numpy().astype(np.float32),
            "fc/w2": model.fc2.weight.detach().numpy().T.astype(np.float32),
            "fc/b2": model.fc2.bias.detach().numpy().astype(np.float32),
            "fc/w_out": model.fc_out.weight.detach().numpy().T.astype(np.float32),
            "fc/b_out": model.fc_out.bias.detach().numpy().astype(np.float32),
            "fc/cqr_q_lo": cqr_lo,
            "fc/cqr_q_hi": cqr_hi,
        }

    if holdout_weather and resume_w is None:
        tr_c = [p for p in all_csvs if p.stem != holdout_weather]
        va_c = [p for p in all_csvs if p.stem == holdout_weather]
        if tr_c and va_c:
            _fit_one(tr_c, va_c, f"LOCO-holdout={holdout_weather}", init_w=None)

    deploy_w = _fit_one(all_csvs, [], "FULL-6-climates", init_w=resume_w)
    print(f"[Stage 1] Completed in {time.perf_counter() - t0:.1f}s")
    return deploy_w


# ---------------------------------------------------------------------------
# Stage 2: GeoParamNet + ResDynNet (SNGP <= 0.95) on Causal 5x5 DF-RLS
# ---------------------------------------------------------------------------
def _apply_spectral_bound(linear: nn.Linear, max_norm: float = 0.95) -> None:
    with torch.no_grad():
        s = float(torch.linalg.matrix_norm(linear.weight, ord=2).item())
        if s > max_norm:
            linear.weight.mul_(max_norm / s)


class _TorchGeoParamNet(nn.Module):
    def __init__(self, kappa_max: float = 0.45) -> None:
        super().__init__()
        self.kappa_max = kappa_max
        self.node_in = nn.Linear(18, 32)
        self.node_in_ln = nn.LayerNorm(32)
        self.edge_in = nn.Linear(6, 32)
        self.edge_in_ln = nn.LayerNorm(32)

        self.mp_edge_w1 = nn.ModuleList([nn.Linear(96, 32), nn.Linear(96, 32)])
        self.mp_edge_w2 = nn.ModuleList([nn.Linear(32, 32), nn.Linear(32, 32)])
        self.mp_edge_ln = nn.ModuleList([nn.LayerNorm(32), nn.LayerNorm(32)])
        self.mp_node_w1 = nn.ModuleList([nn.Linear(64, 32), nn.Linear(64, 32)])
        self.mp_node_w2 = nn.ModuleList([nn.Linear(32, 32), nn.Linear(32, 32)])
        self.mp_node_ln = nn.ModuleList([nn.LayerNorm(32), nn.LayerNorm(32)])

        self.out_node = nn.Linear(32, 5)
        self.out_edge = nn.Linear(32, 1)
        self.stat_proj = nn.Linear(32, 16)
        nn.init.zeros_(self.out_node.weight)
        nn.init.zeros_(self.out_node.bias)
        nn.init.zeros_(self.out_edge.weight)
        nn.init.zeros_(self.out_edge.bias)

    def forward(
        self,
        g_z: torch.Tensor,
        e_raw: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v_cnt = g_z.shape[0]
        h_v = F.silu(self.node_in_ln(self.node_in(g_z)))
        if edge_src.numel() > 0:
            h_e = F.silu(self.edge_in_ln(self.edge_in(e_raw)))
            deg = torch.bincount(edge_src, minlength=v_cnt).float().clamp(min=1.0).unsqueeze(1)
            for l_i in range(2):
                e_in = torch.cat((h_v[edge_src], h_v[edge_dst], h_e), dim=1)
                m_e = self.mp_edge_w2[l_i](F.silu(self.mp_edge_w1[l_i](e_in)))
                h_e = self.mp_edge_ln[l_i](h_e + m_e)
                agg = torch.zeros_like(h_v)
                agg.index_add_(0, edge_src, h_e)
                agg = agg / torch.sqrt(deg)
                n_in = torch.cat((h_v, agg), dim=1)
                m_n = self.mp_node_w2[l_i](F.silu(self.mp_node_w1[l_i](n_in)))
                h_v = self.mp_node_ln[l_i](h_v + m_n)
            raw_e = self.out_edge(h_e).squeeze(-1)
        else:
            for l_i in range(2):
                n_in = torch.cat((h_v, torch.zeros_like(h_v)), dim=1)
                m_n = self.mp_node_w2[l_i](F.silu(self.mp_node_w1[l_i](n_in)))
                h_v = self.mp_node_ln[l_i](h_v + m_n)
            raw_e = torch.zeros(0, dtype=g_z.dtype)
        out_n = self.out_node(h_v)
        e_stat = torch.tanh(self.stat_proj(h_v))
        return out_n, raw_e, e_stat

    def export_weights(self) -> dict[str, np.ndarray]:
        w: dict[str, np.ndarray] = {
            "wm/geo_node_in_w": self.node_in.weight.detach().numpy().T.astype(np.float32),
            "wm/geo_node_in_b": self.node_in.bias.detach().numpy().astype(np.float32),
            "wm/geo_node_in_ln_g": self.node_in_ln.weight.detach().numpy().astype(np.float32),
            "wm/geo_node_in_ln_b": self.node_in_ln.bias.detach().numpy().astype(np.float32),
            "wm/geo_edge_in_w": self.edge_in.weight.detach().numpy().T.astype(np.float32),
            "wm/geo_edge_in_b": self.edge_in.bias.detach().numpy().astype(np.float32),
            "wm/geo_edge_in_ln_g": self.edge_in_ln.weight.detach().numpy().astype(np.float32),
            "wm/geo_edge_in_ln_b": self.edge_in_ln.bias.detach().numpy().astype(np.float32),
            "wm/geo_out_node_w": self.out_node.weight.detach().numpy().T.astype(np.float32),
            "wm/geo_out_node_b": self.out_node.bias.detach().numpy().astype(np.float32),
            "wm/geo_out_edge_w": self.out_edge.weight.detach().numpy().T.astype(np.float32),
            "wm/geo_out_edge_b": self.out_edge.bias.detach().numpy().astype(np.float32),
            "wm/geo_stat_w": self.stat_proj.weight.detach().numpy().T.astype(np.float32),
            "wm/geo_stat_b": self.stat_proj.bias.detach().numpy().astype(np.float32),
        }
        for l_i in range(2):
            p = f"wm/geo_mp{l_i}"
            w[f"{p}_edge_w1"] = self.mp_edge_w1[l_i].weight.detach().numpy().T.astype(np.float32)
            w[f"{p}_edge_b1"] = self.mp_edge_w1[l_i].bias.detach().numpy().astype(np.float32)
            w[f"{p}_edge_w2"] = self.mp_edge_w2[l_i].weight.detach().numpy().T.astype(np.float32)
            w[f"{p}_edge_b2"] = self.mp_edge_w2[l_i].bias.detach().numpy().astype(np.float32)
            w[f"{p}_edge_ln_g"] = self.mp_edge_ln[l_i].weight.detach().numpy().astype(np.float32)
            w[f"{p}_edge_ln_b"] = self.mp_edge_ln[l_i].bias.detach().numpy().astype(np.float32)
            w[f"{p}_node_w1"] = self.mp_node_w1[l_i].weight.detach().numpy().T.astype(np.float32)
            w[f"{p}_node_b1"] = self.mp_node_w1[l_i].bias.detach().numpy().astype(np.float32)
            w[f"{p}_node_w2"] = self.mp_node_w2[l_i].weight.detach().numpy().T.astype(np.float32)
            w[f"{p}_node_b2"] = self.mp_node_w2[l_i].bias.detach().numpy().astype(np.float32)
            w[f"{p}_node_ln_g"] = self.mp_node_ln[l_i].weight.detach().numpy().astype(np.float32)
            w[f"{p}_node_ln_b"] = self.mp_node_ln[l_i].bias.detach().numpy().astype(np.float32)
        return w

    def load_weights(self, w: dict[str, np.ndarray]) -> bool:
        if "wm/geo_node_in_w" not in w:
            return False
        _load_linear_t(self.node_in, w, "wm/geo_node_in_w", "wm/geo_node_in_b")
        _load_ln(self.node_in_ln, w, "wm/geo_node_in_ln_g", "wm/geo_node_in_ln_b")
        _load_linear_t(self.edge_in, w, "wm/geo_edge_in_w", "wm/geo_edge_in_b")
        _load_ln(self.edge_in_ln, w, "wm/geo_edge_in_ln_g", "wm/geo_edge_in_ln_b")
        _load_linear_t(self.out_node, w, "wm/geo_out_node_w", "wm/geo_out_node_b")
        _load_linear_t(self.out_edge, w, "wm/geo_out_edge_w", "wm/geo_out_edge_b")
        _load_linear_t(self.stat_proj, w, "wm/geo_stat_w", "wm/geo_stat_b")
        for l_i in range(2):
            p = f"wm/geo_mp{l_i}"
            _load_linear_t(self.mp_edge_w1[l_i], w, f"{p}_edge_w1", f"{p}_edge_b1")
            _load_linear_t(self.mp_edge_w2[l_i], w, f"{p}_edge_w2", f"{p}_edge_b2")
            _load_ln(self.mp_edge_ln[l_i], w, f"{p}_edge_ln_g", f"{p}_edge_ln_b")
            _load_linear_t(self.mp_node_w1[l_i], w, f"{p}_node_w1", f"{p}_node_b1")
            _load_linear_t(self.mp_node_w2[l_i], w, f"{p}_node_w2", f"{p}_node_b2")
            _load_ln(self.mp_node_ln[l_i], w, f"{p}_node_ln_g", f"{p}_node_ln_b")
        return True


class _TorchResDynNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stat_proj = nn.Linear(16, 8)
        self.dyn_in = nn.Linear(32, 32)
        self.dyn_gd = nn.Linear(32, 32)
        self.attn_q = nn.Linear(32, 16)
        self.attn_k = nn.Linear(32, 16)
        self.attn_v = nn.Linear(32, 32)
        self.attn_o = nn.Linear(32, 32)
        self.dyn_ds = nn.Linear(32, 32)
        self.dyn_up = nn.Linear(96, 32)
        self.dyn_ln = nn.LayerNorm(32)
        self.dyn_phi = nn.Linear(32, 12)
        self.dyn_aleo = nn.Linear(32, 1)
        self.beta_prior = nn.Parameter(torch.zeros(13))
        nn.init.zeros_(self.dyn_aleo.weight)
        nn.init.constant_(self.dyn_aleo.bias, 1.0)

    def enforce_sngp(self) -> None:
        for mod in (self.dyn_in, self.dyn_gd, self.dyn_ds, self.dyn_up, self.attn_q, self.attn_k, self.attn_v, self.attn_o):
            _apply_spectral_bound(mod, 0.95)

    def forward(
        self,
        e_stat: torch.Tensor,
        x_norm: torch.Tensor,
        w_adj: torch.Tensor,
        ahu_slices: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Accepts x_norm (V, 24) or a batch of time samples (B, V, 24) of the same building.
        single = x_norm.dim() == 2
        if single:
            x_norm = x_norm.unsqueeze(0)
        b_cnt, v_cnt = x_norm.shape[0], x_norm.shape[1]
        e_p = F.silu(self.stat_proj(e_stat))
        h1 = F.silu(self.dyn_in(torch.cat((e_p.unsqueeze(0).expand(b_cnt, -1, -1), x_norm), dim=-1)))
        h_gd = h1 + F.silu(self.dyn_gd(torch.matmul(w_adj, h1) - h1))

        # Intra-AHU 2-head SetAttn
        h_attn = torch.zeros_like(h_gd)
        for z_s in ahu_slices:
            if z_s.numel() == 0:
                continue
            ha = h_gd[:, z_s]  # (B, Va, 32)
            va = ha.shape[1]
            q = self.attn_q(ha).view(b_cnt, va, 2, 8).transpose(1, 2)
            k = self.attn_k(ha).view(b_cnt, va, 2, 8).transpose(1, 2)
            v = self.attn_v(ha).view(b_cnt, va, 2, 16).transpose(1, 2)
            sc = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(8.0)
            aw = torch.softmax(sc, dim=-1)
            ctx = torch.matmul(aw, v).transpose(1, 2).contiguous().view(b_cnt, va, 32)
            h_attn[:, z_s] = self.attn_o(ctx)

        h_bld = F.silu(self.dyn_ds(h_attn.mean(dim=1, keepdim=True)))
        h_up = h1 + F.silu(self.dyn_up(torch.cat((h1, h_gd, h_attn + h_bld), dim=-1)))
        h_wm = self.dyn_ln(h_up)
        phi_12 = torch.tanh(self.dyn_phi(h_wm))
        phi = torch.cat((phi_12, torch.ones((b_cnt, v_cnt, 1), dtype=phi_12.dtype)), dim=-1)
        log_var = torch.clamp(self.dyn_aleo(h_wm).squeeze(-1), -6.0, 4.0)
        if single:
            return h_wm[0], phi[0], log_var[0]
        return h_wm, phi, log_var

    def export_weights(self, x_mean: np.ndarray, x_std: np.ndarray) -> dict[str, np.ndarray]:
        self.enforce_sngp()
        return {
            "wm/dyn_stat_proj_w": self.stat_proj.weight.detach().numpy().T.astype(np.float32),
            "wm/dyn_stat_proj_b": self.stat_proj.bias.detach().numpy().astype(np.float32),
            "wm/dyn_x_mean": x_mean.astype(np.float32),
            "wm/dyn_x_std": x_std.astype(np.float32),
            "wm/dyn_in_w": self.dyn_in.weight.detach().numpy().T.astype(np.float32),
            "wm/dyn_in_b": self.dyn_in.bias.detach().numpy().astype(np.float32),
            "wm/dyn_gd_w": self.dyn_gd.weight.detach().numpy().T.astype(np.float32),
            "wm/dyn_gd_b": self.dyn_gd.bias.detach().numpy().astype(np.float32),
            "wm/dyn_attn_wq": self.attn_q.weight.detach().numpy().T.astype(np.float32),
            "wm/dyn_attn_bq": self.attn_q.bias.detach().numpy().astype(np.float32),
            "wm/dyn_attn_wk": self.attn_k.weight.detach().numpy().T.astype(np.float32),
            "wm/dyn_attn_bk": self.attn_k.bias.detach().numpy().astype(np.float32),
            "wm/dyn_attn_wv": self.attn_v.weight.detach().numpy().T.astype(np.float32),
            "wm/dyn_attn_bv": self.attn_v.bias.detach().numpy().astype(np.float32),
            "wm/dyn_attn_wo": self.attn_o.weight.detach().numpy().T.astype(np.float32),
            "wm/dyn_attn_bo": self.attn_o.bias.detach().numpy().astype(np.float32),
            "wm/dyn_ds_w": self.dyn_ds.weight.detach().numpy().T.astype(np.float32),
            "wm/dyn_ds_b": self.dyn_ds.bias.detach().numpy().astype(np.float32),
            "wm/dyn_up_w": self.dyn_up.weight.detach().numpy().T.astype(np.float32),
            "wm/dyn_up_b": self.dyn_up.bias.detach().numpy().astype(np.float32),
            "wm/dyn_ln_g": self.dyn_ln.weight.detach().numpy().astype(np.float32),
            "wm/dyn_ln_b": self.dyn_ln.bias.detach().numpy().astype(np.float32),
            "wm/dyn_phi_w": self.dyn_phi.weight.detach().numpy().T.astype(np.float32),
            "wm/dyn_phi_b": self.dyn_phi.bias.detach().numpy().astype(np.float32),
            "wm/dyn_aleo_w": self.dyn_aleo.weight.detach().numpy().T.astype(np.float32),
            "wm/dyn_aleo_b": self.dyn_aleo.bias.detach().numpy().astype(np.float32),
            "wm/dyn_beta_prior": self.beta_prior.detach().numpy().astype(np.float32),
        }

    def load_weights(self, w: dict[str, np.ndarray]) -> bool:
        if "wm/dyn_in_w" not in w:
            return False
        _load_linear_t(self.stat_proj, w, "wm/dyn_stat_proj_w", "wm/dyn_stat_proj_b")
        _load_linear_t(self.dyn_in, w, "wm/dyn_in_w", "wm/dyn_in_b")
        _load_linear_t(self.dyn_gd, w, "wm/dyn_gd_w", "wm/dyn_gd_b")
        _load_linear_t(self.attn_q, w, "wm/dyn_attn_wq", "wm/dyn_attn_bq")
        _load_linear_t(self.attn_k, w, "wm/dyn_attn_wk", "wm/dyn_attn_bk")
        _load_linear_t(self.attn_v, w, "wm/dyn_attn_wv", "wm/dyn_attn_bv")
        _load_linear_t(self.attn_o, w, "wm/dyn_attn_wo", "wm/dyn_attn_bo")
        _load_linear_t(self.dyn_ds, w, "wm/dyn_ds_w", "wm/dyn_ds_b")
        _load_linear_t(self.dyn_up, w, "wm/dyn_up_w", "wm/dyn_up_b")
        _load_ln(self.dyn_ln, w, "wm/dyn_ln_g", "wm/dyn_ln_b")
        _load_linear_t(self.dyn_phi, w, "wm/dyn_phi_w", "wm/dyn_phi_b")
        _load_linear_t(self.dyn_aleo, w, "wm/dyn_aleo_w", "wm/dyn_aleo_b")
        if "wm/dyn_beta_prior" in w:
            with torch.no_grad():
                self.beta_prior.copy_(torch.from_numpy(np.asarray(w["wm/dyn_beta_prior"], dtype=np.float32).ravel()))
        return True


def _unpack_bank_episodes(bank: Any) -> list[dict[str, Any]]:
    # NpzFile re-reads & decompresses an array on EVERY key access; materialize each key once.
    if hasattr(bank, "files"):
        bank = {k: bank[k] for k in bank.files}
    e_cnt = int(bank["ep_V"].size)
    eps = []
    for e_i in range(e_cnt):
        v = int(bank["ep_V"][e_i])
        k = int(bank["ep_K"][e_i])
        ns = int(bank["ep_n_steps"][e_i])
        s0, s1 = int(bank["ep_step_ptr"][e_i]), int(bank["ep_step_ptr"][e_i + 1])
        zs0, zs1 = int(bank["ep_zone_step_ptr"][e_i]), int(bank["ep_zone_step_ptr"][e_i + 1])
        as0, as1 = int(bank["ep_ahu_step_ptr"][e_i]), int(bank["ep_ahu_step_ptr"][e_i + 1])
        z0, z1 = int(bank["ep_zone_ptr"][e_i]), int(bank["ep_zone_ptr"][e_i + 1])
        e0, e1 = int(bank["ep_edge_ptr"][e_i]), int(bank["ep_edge_ptr"][e_i + 1])

        esrc = bank["bldg_edge_src"][e0:e1].astype(np.int32)
        edst = bank["bldg_edge_dst"][e0:e1].astype(np.int32)
        lw = bank["bldg_l_int_wall"][e0:e1].astype(np.float64)
        ld = bank["bldg_l_door"][e0:e1].astype(np.float64)
        l_int_mat = np.zeros((v, v), dtype=np.float64)
        l_door_mat = np.zeros((v, v), dtype=np.float64)
        if esrc.size > 0:
            l_int_mat[esrc, edst] = lw
            l_door_mat[esrc, edst] = ld
        coup = l_int_mat + 5.0 * l_door_mat
        rsum = np.sum(coup, axis=1, keepdims=True)
        w_adj = np.where(rsum > 1e-8, coup / np.maximum(rsum, 1e-8), 0.0).astype(np.float32)

        n_tot = bank["bldg_n_tot"][z0:z1].astype(np.float64)
        n_mass = bank["bldg_n_mass"][z0:z1].astype(np.float64)
        n_ext_aug = bank["bldg_n_ext_aug"][z0:z1].astype(np.float64)
        g_z = bank["bldg_g_z"][z0:z1].astype(np.float32)

        from smart_buildings.baselines.pg_rl_mpc.types import CV_AREA_M2, ZoneGeometry3Node

        geom = ZoneGeometry3Node(
            used_floor_plan=True,
            n_tot=n_tot,
            n_ext_aug=n_ext_aug,
            n_mass=n_mass,
            area_m2=CV_AREA_M2 * n_tot,
            area_mass_m2=CV_AREA_M2 * n_mass,
            l_ext_m=bank["bldg_l_ext_m"][z0:z1].astype(np.float64),
            n_ext_faces=bank["bldg_n_ext_faces"][z0:z1].astype(np.float64),
            n_int_faces=bank["bldg_n_int_faces"][z0:z1].astype(np.float64),
            l_int_wall_mat=l_int_mat,
            l_door_mat=l_door_mat,
            g_z=g_z,
            e_raw=bank["bldg_e_raw"][e0:e1].astype(np.float32),
            edge_src=esrc,
            edge_dst=edst,
            w_adj=w_adj,
            boundary_exposure=g_z[:, [1, 5, 2, 15]].copy(),
        )
        z2a = bank["bldg_zone_to_ahu"][z0:z1].astype(np.int32)
        ahu_slices = [np.flatnonzero(z2a == a).astype(np.int64) for a in range(k)]

        eps.append(
            {
                "building": str(bank["ep_building"][e_i]),
                "weather": str(bank["ep_weather"][e_i]),
                "policy": str(bank["ep_policy"][e_i]),
                "V": v,
                "K": k,
                "n_steps": ns,
                "geom": geom,
                "zone_to_ahu": z2a,
                "ahu_slices": ahu_slices,
                "comfort_win": bank["bldg_comfort_win"][e_i].astype(np.float64),
                "z_t_air": bank["z_t_air"][zs0:zs1].reshape(ns, v).astype(np.float64),
                "z_t_air_next": bank["z_t_air_next"][zs0:zs1].reshape(ns, v).astype(np.float64),
                "z_damper": bank["z_damper_eff"][zs0:zs1].reshape(ns, v).astype(np.float64),
                "z_reheat": bank["z_reheat_eff"][zs0:zs1].reshape(ns, v).astype(np.float64),
                "z_v_max": bank["z_v_max"][zs0:zs1].reshape(ns, v).astype(np.float64),
                "step_t_out": bank["step_t_out"][s0:s1].astype(np.float64),
                "step_t_w": bank["step_t_w"][s0:s1].astype(np.float64),
                "step_t_w_next": bank["step_t_w_next"][s0:s1].astype(np.float64),
                "step_hws_dp": bank["step_hws_dp_bar"][s0:s1].astype(np.float64),
                "step_hws_run": bank["step_hws_run"][s0:s1].astype(np.int32),
                "step_sec": bank["step_sec_of_day"][s0:s1].astype(np.float64),
                "step_wd": bank["step_weekday"][s0:s1].astype(np.int32),
                "step_comf_now": bank["step_comfort_now"][s0:s1].astype(bool),
                "step_n_occ": bank["step_n_occ"][s0:s1].astype(np.float64),
                "step_rew": bank["step_reward"][s0:s1].astype(np.float64),
                "ahu_run": bank["ahu_run"][as0:as1].reshape(ns, k).astype(np.int32),
                "ahu_flow": bank["ahu_flow"][as0:as1].reshape(ns, k).astype(np.float64),
                "ahu_p_st": bank["ahu_p_st"][as0:as1].reshape(ns, k).astype(np.float64),
                "ahu_recirc": bank["ahu_recirc"][as0:as1].reshape(ns, k).astype(np.float64),
                "ahu_oat": bank["ahu_oat"][as0:as1].reshape(ns, k).astype(np.float64),
            }
        )
    return eps


def _prepare_wm_episode_samples(ep: dict[str, Any], stride: int = 4) -> dict[str, Any]:
    """Run causal 3-Node physics forward pass on an episode to extract exact (x_dyn_24, e_perp, t_air, etc.)."""
    geom = ep["geom"]
    rc = init_rc_params_3node(geom)
    v = ep["V"]
    ns = ep["n_steps"]
    area = np.maximum(geom.area_m2, 1.0)
    z2a = ep["zone_to_ahu"]

    has_ext = (rc.c_wall_0 > 0.0) & (rc.g_ext_0 > 0.0)
    d_z0_3, _, _, _, alpha_m, alpha_w, beta_w, gamma_w, _ = compute_3node_schur(rc)

    # ---------------- Vectorized over time (all non-recursive per-step quantities) ----------------
    z_ta = ep["z_t_air"][:ns]
    z_ta_next = ep["z_t_air_next"][:ns]
    t_out_a = ep["step_t_out"][:ns]
    t_hw_a = ep["step_t_w"][:ns]
    comf_a = ep["step_comf_now"][:ns].astype(bool)
    n_occ_a = ep["step_n_occ"][:ns]

    p_st_z = np.maximum(ep["ahu_p_st"][:ns][:, z2a], 200.0)
    ahu_on_z = ep["ahu_run"][:ns][:, z2a] > 0
    v_dot = np.where(
        ahu_on_z,
        np.maximum(ep["z_damper"][:ns], 0.1) * ep["z_v_max"][:ns] * np.sqrt(p_st_z / 2000.0),
        1e-5,
    )
    g_air_a = CAP_AIR_HVAC * v_dot
    k_cnt = len(ep["ahu_slices"])
    t_ret_all = np.empty((ns, k_cnt), dtype=np.float64)
    for a_i, s in enumerate(ep["ahu_slices"]):
        t_ret_all[:, a_i] = np.mean(z_ta[:, s], axis=1) if s.size > 0 else t_out_a
    r_all = np.clip(ep["ahu_recirc"][:ns], 0.0, 0.7)
    t_sup_z_a = (r_all * t_ret_all + (1.0 - r_all) * ep["ahu_oat"][:ns])[:, z2a]

    rh_on = (ep["step_hws_run"][:ns] > 0) & (ep["step_hws_dp"][:ns] > 0.0)
    u_rh = np.clip(ep["z_reheat"][:ns], 0.0, 1.0)
    c_w = 125.4 * u_rh * np.sqrt(np.maximum(ep["step_hws_dp"][:ns], 0.0))[:, None]
    eps_rh = np.minimum(1.0, c_w / np.maximum(g_air_a, 1e-6))
    gap = np.maximum(0.0, t_hw_a[:, None] - t_sup_z_a)
    eps_rh = np.minimum(eps_rh, np.maximum(0.0, 308.15 - t_sup_z_a) / np.maximum(gap, 1e-6))
    q_rh_a = np.where(rh_on[:, None], eps_rh * g_air_a * gap, 0.0)

    q_int_a = np.where(comf_a, 10.0, 2.0)[:, None] * area[None, :]
    q_occ_a = np.repeat((70.0 * n_occ_a / max(v, 1))[:, None], v, axis=1)

    # ---------------- Cheap linear recursions (mass / wall node states) ----------------
    t_m_a = np.empty((ns + 1, v), dtype=np.float64)
    t_w_a = np.empty((ns + 1, v), dtype=np.float64)
    t_m_a[0] = ep["z_t_air"][0]
    t_w_a[0] = np.where(has_ext, rc.eta_w * ep["step_t_out"][0] + (1.0 - rc.eta_w) * ep["z_t_air"][0], ep["z_t_air"][0])
    for t in range(ns):
        t_m_a[t + 1] = alpha_m * t_m_a[t] + (1.0 - alpha_m) * z_ta_next[t]
        t_w_a[t + 1] = np.where(has_ext, alpha_w * t_w_a[t] + beta_w * z_ta_next[t] + gamma_w * t_out_a[t], z_ta_next[t])

    t_idx = np.arange(2, ns)
    rec_idx = t_idx[t_idx % stride == 0]
    if t_idx.size == 0 or rec_idx.size == 0:
        raise ValueError(f"Episode too short for WM samples (n_steps={ns}, stride={stride})")

    # Physics residual for all t >= 2 (batched _build_phi_lin_5 + theta_glob projection)
    ta_n = z_ta_next[t_idx]
    ta_c = z_ta[t_idx]
    tw_n = t_w_a[t_idx + 1]
    tw_c = t_w_a[t_idx]
    tm_n = t_m_a[t_idx + 1]
    t_out_t = t_out_a[t_idx][:, None]
    g_air_t = g_air_a[t_idx]
    y_clean = (
        g_air_t * (t_sup_z_a[t_idx] - ta_n) + q_rh_a[t_idx] + q_int_a[t_idx] + q_occ_a[t_idx] + rc.g_m * (tm_n - ta_n)
    ) / area
    area_p = np.maximum(area, 1e-6)
    dt_air = ta_n - ta_c
    dt_wall = tw_n - tw_c
    phi0 = (rc.psi_ca * rc.c_air_0 / (DT_SEC * area_p)) * dt_air
    phi1 = (rc.c_int_w_fast_0 / (DT_SEC * area_p)) * dt_air
    phi2 = np.where(has_ext, (rc.psi_cw * rc.c_wall_0 / (DT_SEC * area_p)) * dt_wall, 0.0)
    phi3 = np.where(
        has_ext,
        (rc.psi_gext * rc.g_ext_0 / (np.maximum(1.0 - rc.eta_w, 1e-6) * area_p)) * (tw_n - t_out_t),
        (rc.psi_gext * rc.g_ext_0 / area_p) * (ta_n - t_out_t),
    )
    g_int_tilde = 0.5 * (rc.psi_gint * rc.g_int_0 + (rc.psi_gint * rc.g_int_0).T)
    np.fill_diagonal(g_int_tilde, 0.0)
    phi4 = (np.sum(g_int_tilde, axis=1) * ta_n - ta_n @ g_int_tilde.T) / area_p
    phi_lin_all = np.stack((phi0, phi1, phi2, phi3, phi4), axis=-1)  # (T, V, 5)
    e_phys_all = y_clean - phi_lin_all @ rc.theta_glob
    step_innov_all = np.mean(np.abs(e_phys_all * area / np.maximum(d_z0_3 + g_air_t, 1.0)), axis=1)

    # EMA recursions (sequential, O(T*V) trivial cost)
    rec_pos = {int(t): j for j, t in enumerate(rec_idx)}
    n_rec = rec_idx.size
    d_struct_rec = np.empty((n_rec, v), dtype=np.float64)
    innov_rec = np.empty(n_rec, dtype=np.float32)
    d_struct_ema = np.zeros(v, dtype=np.float64)
    innov_ema = 0.05
    area_e = 0.15 * area
    for j, t in enumerate(t_idx):
        innov_ema = 0.7 * innov_ema + 0.3 * min(float(step_innov_all[j]), 2.0)
        d_struct_ema = np.clip(0.94 * d_struct_ema + area_e * e_phys_all[j], -250.0, 250.0)
        r = rec_pos.get(int(t))
        if r is not None:
            d_struct_rec[r] = d_struct_ema
            innov_rec[r] = innov_ema

    # Batched column-normalized Tikhonov orthogonal projection (== orthogonal_project_tikhonov per step)
    sel = rec_idx - 2
    phi_r = phi_lin_all[sel]  # (R, V, 5)
    e_r = e_phys_all[sel]  # (R, V)
    col_n = np.linalg.norm(phi_r, axis=1)  # (R, 5)
    active = col_n > 1e-8
    phi_tilde = np.where(active[:, None, :], phi_r / np.where(active, col_n, 1.0)[:, None, :], 0.0)
    gram = np.einsum("rvi,rvj->rij", phi_tilde, phi_tilde) + 1e-3 * np.eye(5)[None]
    rhs = np.einsum("rvi,rv->ri", phi_tilde, e_r)
    coeff = np.linalg.solve(gram, rhs[..., None])[..., 0]
    e_perp_rec = np.clip(e_r - np.einsum("rvi,ri->rv", phi_tilde, coeff), -30.0, 30.0).astype(np.float32)

    # Batched 24D dynamics features (== ResDynNet.extract_dyn_features_24d per step)
    ta_r = z_ta[rec_idx]
    tm_r = t_m_a[rec_idx]
    tw_r = t_w_a[rec_idx]
    tout_r = t_out_a[rec_idx][:, None]
    g_r = g_air_a[rec_idx]
    area_f = np.maximum(geom.area_m2, 1.0)
    ang = (2.0 * math.pi / 86400.0) * ep["step_sec"][rec_idx].astype(np.float64)
    x_dyn = np.empty((n_rec, v, 24), dtype=np.float32)
    x_dyn[..., 0] = (ta_r - 295.0) / 5.0
    x_dyn[..., 1] = (tm_r - 295.0) / 5.0
    x_dyn[..., 2] = (tw_r - ta_r) / 10.0
    x_dyn[..., 3] = (ta_r - tout_r) / 20.0
    x_dyn[..., 4] = (tout_r - 285.0) / 20.0
    x_dyn[..., 5] = np.clip(ta_r - z_ta[rec_idx - 1], -5.0, 5.0)
    x_dyn[..., 6] = (g_r / area_f) / 20.0
    x_dyn[..., 7] = (g_r * (t_sup_z_a[rec_idx] - ta_r) / area_f) / 50.0
    x_dyn[..., 8] = (q_rh_a[rec_idx] / area_f) / 50.0
    x_dyn[..., 9] = (q_int_a[rec_idx] / area_f) / 10.0
    x_dyn[..., 10] = (q_occ_a[rec_idx] / area_f) / 10.0
    x_dyn[..., 11] = d_struct_rec / (10.0 * area_f)
    x_dyn[..., 12] = 0.0
    x_dyn[..., 13:17] = geom.boundary_exposure[None]
    x_dyn[..., 17] = np.log(area_f / 100.0)
    x_dyn[..., 18] = (float(rc.rho_m_hat) - 20.0) / 10.0
    x_dyn[..., 19] = float(rc.theta_glob[0]) - 1.0
    x_dyn[..., 20] = float(rc.theta_glob[2]) - 1.0
    x_dyn[..., 21] = rc.theta_zone_ext - 1.0
    x_dyn[..., 22] = np.sin(ang)[:, None]
    x_dyn[..., 23] = np.cos(ang)[:, None]

    return {
        "building": ep["building"],
        "V": v,
        "K": ep["K"],
        "g_z": torch.from_numpy(geom.g_z),
        "e_raw": torch.from_numpy(geom.e_raw),
        "edge_src": torch.from_numpy(geom.edge_src.astype(np.int64)),
        "edge_dst": torch.from_numpy(geom.edge_dst.astype(np.int64)),
        "w_adj": torch.from_numpy(geom.w_adj),
        "ahu_slices": [torch.from_numpy(s) for s in ep["ahu_slices"]],
        "x_dyn": x_dyn,  # (T_s, V, 24)
        "e_perp": e_perp_rec,  # (T_s, V)
        "phi_lin": phi_r.astype(np.float32),  # (T_s, V, 5)
        "t_air": ta_r.astype(np.float32),
        "t_mass": tm_r.astype(np.float32),
        "t_wall": tw_r.astype(np.float32),
        "d_struct": d_struct_rec.astype(np.float32),
        "innov_bar": innov_rec,
    }


def train_stage2_wm(
    episodes: list[dict[str, Any]],
    holdout_building: str | None = "building_train_4",
    epochs: int = 25,
    resume_w: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Train GeoParamNet + ResDynNet with APHYNITY orthogonality & SNGP <= 0.95."""
    t0 = time.perf_counter()
    prepped = [_prepare_wm_episode_samples(ep, stride=4) for ep in episodes]

    def _fit_wm(
        train_p: list[dict[str, Any]],
        val_p: list[dict[str, Any]],
        label: str,
        init_w: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        all_x = np.concatenate([p["x_dyn"].reshape(-1, 24) for p in train_p], axis=0)
        if init_w is not None and "wm/dyn_x_mean" in init_w and "wm/dyn_x_std" in init_w:
            x_mean = np.asarray(init_w["wm/dyn_x_mean"], dtype=np.float32).ravel()
            x_std = np.maximum(np.asarray(init_w["wm/dyn_x_std"], dtype=np.float32).ravel(), 1e-3)
        else:
            x_mean = np.mean(all_x, axis=0).astype(np.float32)
            x_std = np.maximum(np.std(all_x, axis=0), 1e-3).astype(np.float32)

        geo_net = _TorchGeoParamNet()
        dyn_net = _TorchResDynNet()
        resumed = False
        if init_w is not None:
            r_g = geo_net.load_weights(init_w)
            r_d = dyn_net.load_weights(init_w)
            resumed = r_g and r_d
        lr_wm = 6.0e-4 if resumed else 2.0e-3
        if resumed:
            print(f"[Stage 2 {label}] Resumed GeoParamNet + ResDynNet weights (lr={lr_wm:.1e})")
        params = list(geo_net.parameters()) + list(dyn_net.parameters())
        opt = torch.optim.AdamW(params, lr=lr_wm, weight_decay=1e-4)

        x_mean_t = torch.from_numpy(x_mean)
        x_std_t = torch.from_numpy(x_std)

        # Precompute normalized tensors once per episode (avoid per-epoch numpy->torch & normalization).
        tr_cache = []
        for p in train_p:
            x_n = (torch.from_numpy(p["x_dyn"]) - x_mean_t) / x_std_t
            e_p = torch.from_numpy(p["e_perp"])
            phi_l = torch.from_numpy(p["phi_lin"])
            col_n = torch.linalg.norm(phi_l, dim=1, keepdim=True).clamp(min=1e-4)
            phi_n = phi_l / col_n  # (T_s, V, 5)
            tr_cache.append((p, x_n, e_p, phi_n))

        for _ in range(epochs):
            geo_net.train()
            dyn_net.train()
            for p, x_n_all, e_p_all, phi_n_all in tr_cache:
                out_n, raw_e, e_stat = geo_net(p["g_z"], p["e_raw"], p["edge_src"], p["edge_dst"])
                t_cnt = x_n_all.shape[0]
                idx_b = np.random.choice(t_cnt, size=min(12, t_cnt), replace=False)
                idx_t = torch.from_numpy(idx_b.astype(np.int64))
                _, phi, log_var = dyn_net(e_stat, x_n_all[idx_t], p["w_adj"], p["ahu_slices"])
                r_pred = phi @ dyn_net.beta_prior  # (B, V)
                target = e_p_all[idx_t]
                var = torch.exp(log_var) + 0.5
                nll = 0.5 * torch.mean(((target - r_pred) ** 2) / var + torch.log(var))
                # APHYNITY orthogonality penalty against Phi_lin
                proj = torch.einsum("bvk,bv->bk", phi_n_all[idx_t], r_pred)
                orth_pen = torch.mean(proj**2) / float(p["V"])
                loss_geo = 0.05 * torch.mean(out_n**2) + (0.05 * torch.mean(raw_e**2) if raw_e.numel() > 0 else 0.0)
                total_loss = nll + 0.05 * orth_pen + loss_geo
                opt.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                dyn_net.enforce_sngp()

        if val_p:
            geo_net.eval()
            dyn_net.eval()
            sq_base, sq_res, cnt = 0.0, 0.0, 0
            with torch.no_grad():
                for p in val_p:
                    _, _, e_stat = geo_net(p["g_z"], p["e_raw"], p["edge_src"], p["edge_dst"])
                    x_val = (torch.from_numpy(p["x_dyn"][::4]) - x_mean_t) / x_std_t
                    _, phi, _ = dyn_net(e_stat, x_val, p["w_adj"], p["ahu_slices"])
                    r_pred = (phi @ dyn_net.beta_prior).numpy()
                    tgt = p["e_perp"][::4]
                    sq_base += float(np.sum(tgt**2))
                    sq_res += float(np.sum((tgt - r_pred) ** 2))
                    cnt += int(tgt.size)
            print(
                f"[Stage 2 {label}] LOBO Residual RMSE: base={math.sqrt(sq_base/max(cnt,1)):.3f} W/m2 -> "
                f"PIGR-WM={math.sqrt(sq_res/max(cnt,1)):.3f} W/m2"
            )

        out = geo_net.export_weights()
        out.update(dyn_net.export_weights(x_mean, x_std))
        return out

    if holdout_building and resume_w is None:
        tr_p = [p for p in prepped if p["building"] != holdout_building]
        va_p = [p for p in prepped if p["building"] == holdout_building]
        if tr_p and va_p:
            _fit_wm(tr_p, va_p, f"LOBO-holdout={holdout_building}", init_w=None)

    deploy_wm = _fit_wm(prepped, [], "FULL-6-buildings", init_w=resume_w)
    print(f"[Stage 2] Completed in {time.perf_counter() - t0:.1f}s")
    return deploy_wm, prepped


# ---------------------------------------------------------------------------
# Stage 3 & 4: action-conditioned offline RL + DPC + 16D OOD
# ---------------------------------------------------------------------------
def _applied_action_features(ep: dict[str, Any], t: int) -> np.ndarray:
    """Return a fixed-size, causal summary of the HVAC action actually applied.

    The number of zones and AHUs changes between buildings, so an offline critic
    cannot consume the raw action vector directly.  These twelve statistics keep
    the quantities that determine the dominant thermal and energy response while
    remaining permutation invariant.  They are deliberately computed from the
    applied (post-normalizer) action/actuator state, never from a future state.
    """
    damper = np.clip(ep["z_damper"][t], 0.0, 1.0)
    reheat = np.clip(ep["z_reheat"][t], 0.0, 1.0)
    ahu_run = np.clip(ep["ahu_run"][t], 0.0, 1.0)
    ahu_press = np.clip(ep["ahu_p_st"][t] / 2000.0, 0.0, 1.5)
    ahu_recirc = np.clip(ep["ahu_recirc"][t] / 0.70, 0.0, 1.0)
    ahu_flow = np.clip(ep["ahu_flow"][t] / AHU_MAX_FLOW_M3S, 0.0, 1.0)
    return np.asarray(
        (
            np.mean(damper), np.quantile(damper, 0.90),
            np.mean(reheat), np.quantile(reheat, 0.90),
            np.mean(ahu_run), np.mean(ahu_press), np.max(ahu_press),
            np.mean(ahu_recirc), np.mean(ahu_flow),
            float(np.clip(ep["step_hws_run"][t], 0.0, 1.0)),
            float(np.clip(ep["step_hws_dp"][t] / 20.0, 0.0, 1.0)),
            float(np.clip((ep["step_t_w"][t] - 310.0) / 40.0, 0.0, 1.0)),
        ),
        dtype=np.float32,
    )


def _is_holdout_episode(ep: dict[str, Any], holdout_building: str | None, holdout_weather: str | None) -> bool:
    """Strict group split: a building OR a climate match is validation-only."""
    building_match = bool(holdout_building) and ep["building"] == holdout_building
    weather_prefix = ep["weather"].split("_", 1)[0]
    weather_match = bool(holdout_weather) and weather_prefix == holdout_weather
    return bool(building_match or weather_match)


class _TorchPIVGMPCAgent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w_zh = nn.Linear(32, 32, bias=False)
        self.w_ze = nn.Linear(16, 32, bias=False)
        self.w_zx = nn.Linear(14, 32, bias=True)

        self.ahu_pool_q = nn.Parameter(torch.randn(32) * 0.1)
        self.ahu_w1 = nn.Linear(136, 64)
        self.ahu_w2 = nn.Linear(64, 32)
        self.ahu_ln = nn.LayerNorm(32)

        self.sa_q = nn.Linear(32, 32)
        self.sa_k = nn.Linear(32, 32)
        self.sa_v = nn.Linear(32, 32)
        self.sa_o = nn.Linear(32, 32)
        self.sa_ln = nn.LayerNorm(32)

        self.pma_seeds = nn.Parameter(torch.randn(2, 32) * 0.1)
        self.pma_k = nn.Linear(32, 32)
        self.pma_v = nn.Linear(32, 32)
        self.pma_o = nn.Linear(32, 32)

        self.bldg_w1 = nn.Linear(84, 64)
        self.bldg_w2 = nn.Linear(64, 48)
        self.bldg_ln = nn.LayerNorm(48)

        self.h_zone_1 = nn.ModuleList([nn.Linear(112, 32) for _ in range(3)])
        self.h_zone_2 = nn.ModuleList([nn.Linear(32, 8) for _ in range(3)])
        self.h_ahu_1 = nn.ModuleList([nn.Linear(80, 32) for _ in range(3)])
        self.h_ahu_2 = nn.ModuleList([nn.Linear(32, 3) for _ in range(3)])
        self.h_glob_1 = nn.ModuleList([nn.Linear(48, 32) for _ in range(3)])
        self.h_glob_2 = nn.ModuleList([nn.Linear(32, 10) for _ in range(3)])

        # Training-only conservative critics.  Runtime exports only the policy
        # heads above, so the Kaggle inference contract and latency stay intact.
        self.q_1 = nn.ModuleList([nn.Linear(60, 64) for _ in range(3)])
        self.q_2 = nn.ModuleList([nn.Linear(64, 1) for _ in range(3)])

        # Zero-init final head layers so untrained/initial policy is exact Zero-Residual physics
        for m in range(3):
            for head in (self.h_zone_2[m], self.h_ahu_2[m], self.h_glob_2[m]):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def forward(
        self,
        h_wm: torch.Tensor,
        e_stat: torch.Tensor,
        x_rl_n: torch.Tensor,
        x_ahu_n: torch.Tensor,
        x_glob_n: torch.Tensor,
        z2a: torch.Tensor,
        ahu_slices: list[torch.Tensor],
        ahu_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        return_embedding: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        single = x_rl_n.dim() == 2
        if single:
            h_wm = h_wm.unsqueeze(0)
            x_rl_n = x_rl_n.unsqueeze(0)
            x_ahu_n = x_ahu_n.unsqueeze(0)
            x_glob_n = x_glob_n.unsqueeze(0)
        b_cnt, v_cnt = x_rl_n.shape[0], x_rl_n.shape[1]
        k_cnt = x_ahu_n.shape[1]

        ze = self.w_ze(e_stat)
        if ze.dim() == 2:
            ze = ze.unsqueeze(0)
        h_rl = F.silu(self.w_zh(h_wm) + ze + self.w_zx(x_rl_n))  # (B, V, 32)

        inv_sqrt_32 = 1.0 / math.sqrt(32.0)
        if ahu_pack is not None:
            ahu_idx, not_m4, m_f4, not_m3, m_f3, ahu_cnt, ahu_has_z = ahu_pack
            hz = h_rl[:, ahu_idx]  # (B, K, M, 32)
            pm = (hz * m_f4).sum(dim=2) / ahu_cnt
            px = hz.masked_fill(not_m4, -1e9).amax(dim=2) * ahu_has_z
            pn = hz.masked_fill(not_m4, 1e9).amin(dim=2) * ahu_has_z
            sc = (torch.matmul(hz, self.ahu_pool_q) * inv_sqrt_32).masked_fill(not_m3, -1e9)
            aw = torch.softmax(sc, dim=2) * m_f3
            pa = torch.matmul(aw.unsqueeze(2), hz).squeeze(2)
            ahu_in = torch.cat((pm, px, pn, pa, x_ahu_n), dim=-1)  # (B, K, 136)
        else:
            ahu_pools = []
            for z_s in ahu_slices:
                if z_s.numel() > 0:
                    hz = h_rl[:, z_s]  # (B, Va, 32)
                    pm = hz.mean(dim=1)
                    px = hz.amax(dim=1)
                    pn = hz.amin(dim=1)
                    aw = torch.softmax(torch.matmul(hz, self.ahu_pool_q) * inv_sqrt_32, dim=1)
                    pa = torch.bmm(aw.unsqueeze(1), hz).squeeze(1)
                    ahu_pools.append(torch.cat((pm, px, pn, pa), dim=-1))
                else:
                    ahu_pools.append(torch.zeros((b_cnt, 128), dtype=h_rl.dtype))
            ahu_in = torch.cat((torch.stack(ahu_pools, dim=1), x_ahu_n), dim=-1)  # (B, K, 136)
        e_ahu = self.ahu_ln(F.silu(self.ahu_w2(F.silu(self.ahu_w1(ahu_in)))))  # (B, K, 32)

        # 2-head Self-Attention across K AHUs
        q = self.sa_q(e_ahu).view(b_cnt, k_cnt, 2, 16).transpose(1, 2)  # (B, 2, K, 16)
        k = self.sa_k(e_ahu).view(b_cnt, k_cnt, 2, 16).transpose(1, 2)
        v = self.sa_v(e_ahu).view(b_cnt, k_cnt, 2, 16).transpose(1, 2)
        aw_sa = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * 0.25, dim=-1)
        ctx_sa = torch.matmul(aw_sa, v).transpose(1, 2).contiguous().view(b_cnt, k_cnt, 32)
        e_ahu_sa = self.sa_ln(e_ahu + self.sa_o(ctx_sa))

        # PMA S=2 seeds
        kp = self.pma_k(e_ahu_sa).view(b_cnt, k_cnt, 2, 16).transpose(1, 2)  # (B, 2, K, 16)
        vp = self.pma_v(e_ahu_sa).view(b_cnt, k_cnt, 2, 16).transpose(1, 2)
        qp = self.pma_seeds.view(2, 2, 16).transpose(0, 1).unsqueeze(0)  # (1, 2, 2, 16)
        aw_p = torch.softmax(torch.matmul(qp, kp.transpose(-1, -2)) * 0.25, dim=-1)
        ctx_p = torch.matmul(aw_p, vp).transpose(1, 2).contiguous().view(b_cnt, 2, 32)
        pma_out = self.pma_o(ctx_p).reshape(b_cnt, 64)

        e_bldg = self.bldg_ln(F.silu(self.bldg_w2(F.silu(self.bldg_w1(torch.cat((pma_out, x_glob_n), dim=-1))))))

        z_in = torch.cat((h_rl, e_ahu[:, z2a], e_bldg.unsqueeze(1).expand(-1, v_cnt, -1)), dim=-1)  # (B, V, 112)
        a_in = torch.cat((e_ahu, e_bldg.unsqueeze(1).expand(-1, k_cnt, -1)), dim=-1)  # (B, K, 80)

        # Fused M=3 ensemble heads (single GEMM + bmm per head type)
        zw1 = torch.cat([m.weight for m in self.h_zone_1], dim=0)
        zb1 = torch.cat([m.bias for m in self.h_zone_1], dim=0)
        zh = F.silu(F.linear(z_in, zw1, zb1)).view(b_cnt * v_cnt, 3, 32).transpose(0, 1)
        zw2 = torch.stack([m.weight for m in self.h_zone_2], dim=0)
        zb2 = torch.stack([m.bias for m in self.h_zone_2], dim=0)
        zs = (torch.bmm(zh, zw2.transpose(1, 2)) + zb2.unsqueeze(1)).view(3, b_cnt, v_cnt, 8).transpose(0, 1)

        aw1 = torch.cat([m.weight for m in self.h_ahu_1], dim=0)
        ab1 = torch.cat([m.bias for m in self.h_ahu_1], dim=0)
        ah = F.silu(F.linear(a_in, aw1, ab1)).view(b_cnt * k_cnt, 3, 32).transpose(0, 1)
        aw2 = torch.stack([m.weight for m in self.h_ahu_2], dim=0)
        ab2 = torch.stack([m.bias for m in self.h_ahu_2], dim=0)
        as_ = (torch.bmm(ah, aw2.transpose(1, 2)) + ab2.unsqueeze(1)).view(3, b_cnt, k_cnt, 3).transpose(0, 1)

        gw1 = torch.cat([m.weight for m in self.h_glob_1], dim=0)
        gb1 = torch.cat([m.bias for m in self.h_glob_1], dim=0)
        gh = F.silu(F.linear(e_bldg, gw1, gb1)).view(b_cnt, 3, 32).transpose(0, 1)
        gw2 = torch.stack([m.weight for m in self.h_glob_2], dim=0)
        gb2 = torch.stack([m.bias for m in self.h_glob_2], dim=0)
        gs = (torch.bmm(gh, gw2.transpose(1, 2)) + gb2.unsqueeze(1)).transpose(0, 1)

        if single:
            if return_embedding:
                return zs[0], as_[0], gs[0], e_bldg[0]
            return zs[0], as_[0], gs[0]
        if return_embedding:
            return zs, as_, gs, e_bldg
        return zs, as_, gs

    def q_values(self, building_embedding: torch.Tensor, action_n: torch.Tensor) -> torch.Tensor:
        """Ensemble Q(s,a) for normalized, applied HVAC action summaries."""
        q_in = torch.cat((building_embedding, action_n), dim=-1)
        return torch.cat(
            [self.q_2[m](F.silu(self.q_1[m](q_in))) for m in range(3)], dim=-1
        )

    def export_weights(
        self,
        xr_m: np.ndarray,
        xr_s: np.ndarray,
        xa_m: np.ndarray,
        xa_s: np.ndarray,
        xg_m: np.ndarray,
        xg_s: np.ndarray,
    ) -> dict[str, np.ndarray]:
        w: dict[str, np.ndarray] = {
            "rl/x_rl_mean": xr_m.astype(np.float32),
            "rl/x_rl_std": xr_s.astype(np.float32),
            "rl/x_ahu_mean": xa_m.astype(np.float32),
            "rl/x_ahu_std": xa_s.astype(np.float32),
            "rl/x_glob_mean": xg_m.astype(np.float32),
            "rl/x_glob_std": xg_s.astype(np.float32),
            "rl/w_zh": self.w_zh.weight.detach().numpy().T.astype(np.float32),
            "rl/w_ze": self.w_ze.weight.detach().numpy().T.astype(np.float32),
            "rl/w_zx": self.w_zx.weight.detach().numpy().T.astype(np.float32),
            "rl/b_z": self.w_zx.bias.detach().numpy().astype(np.float32),
            "rl/ahu_pool_q": self.ahu_pool_q.detach().numpy().astype(np.float32),
            "rl/ahu_w1": self.ahu_w1.weight.detach().numpy().T.astype(np.float32),
            "rl/ahu_b1": self.ahu_w1.bias.detach().numpy().astype(np.float32),
            "rl/ahu_w2": self.ahu_w2.weight.detach().numpy().T.astype(np.float32),
            "rl/ahu_b2": self.ahu_w2.bias.detach().numpy().astype(np.float32),
            "rl/ahu_ln_g": self.ahu_ln.weight.detach().numpy().astype(np.float32),
            "rl/ahu_ln_b": self.ahu_ln.bias.detach().numpy().astype(np.float32),
            "rl/bldg_sa_wq": self.sa_q.weight.detach().numpy().T.astype(np.float32),
            "rl/bldg_sa_bq": self.sa_q.bias.detach().numpy().astype(np.float32),
            "rl/bldg_sa_wk": self.sa_k.weight.detach().numpy().T.astype(np.float32),
            "rl/bldg_sa_bk": self.sa_k.bias.detach().numpy().astype(np.float32),
            "rl/bldg_sa_wv": self.sa_v.weight.detach().numpy().T.astype(np.float32),
            "rl/bldg_sa_bv": self.sa_v.bias.detach().numpy().astype(np.float32),
            "rl/bldg_sa_wo": self.sa_o.weight.detach().numpy().T.astype(np.float32),
            "rl/bldg_sa_bo": self.sa_o.bias.detach().numpy().astype(np.float32),
            "rl/bldg_sa_ln_g": self.sa_ln.weight.detach().numpy().astype(np.float32),
            "rl/bldg_sa_ln_b": self.sa_ln.bias.detach().numpy().astype(np.float32),
            "rl/bldg_pma_seeds": self.pma_seeds.detach().numpy().astype(np.float32),
            "rl/bldg_pma_wk": self.pma_k.weight.detach().numpy().T.astype(np.float32),
            "rl/bldg_pma_bk": self.pma_k.bias.detach().numpy().astype(np.float32),
            "rl/bldg_pma_wv": self.pma_v.weight.detach().numpy().T.astype(np.float32),
            "rl/bldg_pma_bv": self.pma_v.bias.detach().numpy().astype(np.float32),
            "rl/bldg_pma_wo": self.pma_o.weight.detach().numpy().T.astype(np.float32),
            "rl/bldg_pma_bo": self.pma_o.bias.detach().numpy().astype(np.float32),
            "rl/bldg_w1": self.bldg_w1.weight.detach().numpy().T.astype(np.float32),
            "rl/bldg_b1": self.bldg_w1.bias.detach().numpy().astype(np.float32),
            "rl/bldg_w2": self.bldg_w2.weight.detach().numpy().T.astype(np.float32),
            "rl/bldg_b2": self.bldg_w2.bias.detach().numpy().astype(np.float32),
            "rl/bldg_ln_g": self.bldg_ln.weight.detach().numpy().astype(np.float32),
            "rl/bldg_ln_b": self.bldg_ln.bias.detach().numpy().astype(np.float32),
        }
        for m in range(3):
            w[f"rl/h{m}_zone_w1"] = self.h_zone_1[m].weight.detach().numpy().T.astype(np.float32)
            w[f"rl/h{m}_zone_b1"] = self.h_zone_1[m].bias.detach().numpy().astype(np.float32)
            w[f"rl/h{m}_zone_w2"] = self.h_zone_2[m].weight.detach().numpy().T.astype(np.float32)
            w[f"rl/h{m}_zone_b2"] = self.h_zone_2[m].bias.detach().numpy().astype(np.float32)
            w[f"rl/h{m}_ahu_w1"] = self.h_ahu_1[m].weight.detach().numpy().T.astype(np.float32)
            w[f"rl/h{m}_ahu_b1"] = self.h_ahu_1[m].bias.detach().numpy().astype(np.float32)
            w[f"rl/h{m}_ahu_w2"] = self.h_ahu_2[m].weight.detach().numpy().T.astype(np.float32)
            w[f"rl/h{m}_ahu_b2"] = self.h_ahu_2[m].bias.detach().numpy().astype(np.float32)
            w[f"rl/h{m}_glob_w1"] = self.h_glob_1[m].weight.detach().numpy().T.astype(np.float32)
            w[f"rl/h{m}_glob_b1"] = self.h_glob_1[m].bias.detach().numpy().astype(np.float32)
            w[f"rl/h{m}_glob_w2"] = self.h_glob_2[m].weight.detach().numpy().T.astype(np.float32)
            w[f"rl/h{m}_glob_b2"] = self.h_glob_2[m].bias.detach().numpy().astype(np.float32)
        return w

    def load_weights(self, w: dict[str, np.ndarray]) -> bool:
        if "rl/w_zh" not in w:
            return False
        _load_linear_t(self.w_zh, w, "rl/w_zh")
        _load_linear_t(self.w_ze, w, "rl/w_ze")
        _load_linear_t(self.w_zx, w, "rl/w_zx", "rl/b_z")
        if "rl/ahu_pool_q" in w:
            with torch.no_grad():
                self.ahu_pool_q.copy_(torch.from_numpy(np.asarray(w["rl/ahu_pool_q"], dtype=np.float32).ravel()))
        _load_linear_t(self.ahu_w1, w, "rl/ahu_w1", "rl/ahu_b1")
        _load_linear_t(self.ahu_w2, w, "rl/ahu_w2", "rl/ahu_b2")
        _load_ln(self.ahu_ln, w, "rl/ahu_ln_g", "rl/ahu_ln_b")
        _load_linear_t(self.sa_q, w, "rl/bldg_sa_wq", "rl/bldg_sa_bq")
        _load_linear_t(self.sa_k, w, "rl/bldg_sa_wk", "rl/bldg_sa_bk")
        _load_linear_t(self.sa_v, w, "rl/bldg_sa_wv", "rl/bldg_sa_bv")
        _load_linear_t(self.sa_o, w, "rl/bldg_sa_wo", "rl/bldg_sa_bo")
        _load_ln(self.sa_ln, w, "rl/bldg_sa_ln_g", "rl/bldg_sa_ln_b")
        if "rl/bldg_pma_seeds" in w:
            with torch.no_grad():
                self.pma_seeds.copy_(torch.from_numpy(np.asarray(w["rl/bldg_pma_seeds"], dtype=np.float32)))
        _load_linear_t(self.pma_k, w, "rl/bldg_pma_wk", "rl/bldg_pma_bk")
        _load_linear_t(self.pma_v, w, "rl/bldg_pma_wv", "rl/bldg_pma_bv")
        _load_linear_t(self.pma_o, w, "rl/bldg_pma_wo", "rl/bldg_pma_bo")
        _load_linear_t(self.bldg_w1, w, "rl/bldg_w1", "rl/bldg_b1")
        _load_linear_t(self.bldg_w2, w, "rl/bldg_w2", "rl/bldg_b2")
        _load_ln(self.bldg_ln, w, "rl/bldg_ln_g", "rl/bldg_ln_b")
        for m in range(3):
            _load_linear_t(self.h_zone_1[m], w, f"rl/h{m}_zone_w1", f"rl/h{m}_zone_b1")
            _load_linear_t(self.h_zone_2[m], w, f"rl/h{m}_zone_w2", f"rl/h{m}_zone_b2")
            _load_linear_t(self.h_ahu_1[m], w, f"rl/h{m}_ahu_w1", f"rl/h{m}_ahu_b1")
            _load_linear_t(self.h_ahu_2[m], w, f"rl/h{m}_ahu_w2", f"rl/h{m}_ahu_b2")
            _load_linear_t(self.h_glob_1[m], w, f"rl/h{m}_glob_w1", f"rl/h{m}_glob_b1")
            _load_linear_t(self.h_glob_2[m], w, f"rl/h{m}_glob_w2", f"rl/h{m}_glob_b2")
        return True


def train_stage3_4_rl_and_ood(
    episodes: list[dict[str, Any]],
    prepped_wm: list[dict[str, Any]],
    wm_weights: dict[str, np.ndarray],
    epochs_iql: int = 20,
    epochs_dpc: int = 15,
    resume_w: dict[str, np.ndarray] | None = None,
    epochs_rl: int = 0,
    holdout_building: str | None = None,
    holdout_weather: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Train action-aware conservative critics and residual MPC heads.

    Episodes belonging to either requested held-out building or climate are
    validation-only.  This is intentionally a group split rather than a random
    transition split, which would leak a building's thermal dynamics into the
    validation metric.
    """
    t0 = time.perf_counter()
    geo_np = GeoParamNet(wm_weights)
    cfg = RLMPCConfig()

    # Use batched Torch ResDynNet (exact same weights) for fast h_wm extraction across all samples per episode
    dyn_t = _TorchResDynNet()
    has_dyn_t = dyn_t.load_weights(wm_weights)
    dyn_t.eval()
    dyn_xm = torch.from_numpy(np.asarray(wm_weights.get("wm/dyn_x_mean", np.zeros(24)), dtype=np.float32).ravel())
    dyn_xs = torch.from_numpy(
        np.maximum(np.asarray(wm_weights.get("wm/dyn_x_std", np.ones(24)), dtype=np.float32).ravel(), 1e-3)
    )

    # Build exact RL feature samples + 36-step discounted returns G_t^(36) (gamma=0.995)
    # Group samples by shared building topology (V, K, e_stat, z2a, ahu_slices) for batched forward/backward.
    raw_groups: list[dict[str, Any]] = []
    group_lookup: dict[tuple[Any, ...], int] = {}
    sample_gid_list: list[int] = []
    sample_lidx_list: list[int] = []
    xr_all, xa_all, xg_all, act_all, sample_is_train = [], [], [], [], []
    gamma_n = 0.995
    gam_pows = gamma_n ** np.arange(36, dtype=np.float64)

    for ep, pm in zip(episodes, prepped_wm):
        geom = ep["geom"]
        rc = init_rc_params_3node(geom, gnn=geo_np, cfg=cfg)
        v, k, ns = ep["V"], ep["K"], ep["n_steps"]
        t_lo, t_hi = float(ep["comfort_win"][0]), float(ep["comfort_win"][1])
        t_mid = 0.5 * (t_lo + t_hi)
        rew = ep["step_rew"]
        t_s_cnt = pm["x_dyn"].shape[0]

        d_z0_ep, _, w_mem_ep, w_amb_ep, _, _, _, _, _ = compute_3node_schur(rc)
        area_ep = np.maximum(geom.area_m2, 1.0)
        comf_arr_ep = ep["step_comf_now"]
        next_comf_steps = np.full(ns, 144, dtype=np.int32)
        nxt = ns + 144
        for idx_s in range(ns - 1, -1, -1):
            if comf_arr_ep[idx_s]:
                nxt = idx_s
            next_comf_steps[idx_s] = min(144, max(0, nxt - idx_s))

        ti_stride = 4 if len(episodes) >= 20 else 3
        sel_tis = [ti for ti in range(0, t_s_cnt, ti_stride) if min(ns - 37, (ti + 1) * 4) >= 2]
        if not sel_tis:
            continue

        e_stat_t = torch.from_numpy(rc.e_stat)
        if has_dyn_t:
            with torch.no_grad():
                x_dyn_sel = (torch.from_numpy(pm["x_dyn"][sel_tis]) - dyn_xm) / dyn_xs
                h_wm_ep, _, _ = dyn_t(e_stat_t, x_dyn_sel, pm["w_adj"], pm["ahu_slices"])
        else:
            h_wm_ep = torch.zeros((len(sel_tis), v, 32), dtype=torch.float32)

        g_key = (ep["building"], v, k, t_lo, t_hi, ep["zone_to_ahu"].tobytes())
        g_id = group_lookup.get(g_key)
        if g_id is None or not torch.allclose(raw_groups[g_id]["e_stat"], e_stat_t, atol=1e-6):
            g_id = len(raw_groups)
            group_lookup[g_key] = g_id
            raw_groups.append(
                {
                    "e_stat": e_stat_t,
                    "z2a": torch.from_numpy(ep["zone_to_ahu"].astype(np.int64)),
                    "ahu_slices": pm["ahu_slices"],
                    "t_lo": t_lo,
                    "t_hi": t_hi,
                    "t_mid": t_mid,
                    "h_wm": [],
                    "x_rl": [],
                    "x_ahu": [],
                    "x_glob": [],
                    "action": [],
                    "g_ret": [],
                    "ta_end": [],
                    "tm_end": [],
                    "tw_end": [],
                }
            )
        grp = raw_groups[g_id]

        for j_ti, ti in enumerate(sel_tis):
            raw_t = min(ns - 37, (ti + 1) * 4)
            ta = pm["t_air"][ti].astype(np.float64)
            tm = pm["t_mass"][ti].astype(np.float64)
            tw = pm["t_wall"][ti].astype(np.float64)
            d_str = pm["d_struct"][ti].astype(np.float64)
            pi_h = t_lo - ta
            pi_c = ta - t_hi

            t_out_now = float(ep["step_t_out"][raw_t])
            t_hw_now = float(ep["step_t_w"][raw_t])
            steps_rem = int(next_comf_steps[raw_t])

            # Exact 3-Node reachable tube rates & bounds matching compute_reachable_tube
            v_max_eff = np.clip(ep["z_v_max"][raw_t], 0.05, VAV_MAX_FLOW_M3S)
            g_max_eff = CAP_AIR_HVAC * v_max_eff
            denom_r = np.maximum(d_z0_ep + g_max_eff, 1.0)
            q_sink_h = (
                w_mem_ep * np.maximum(0.0, t_lo - tw)
                + w_amb_ep * np.maximum(0.0, t_lo - t_out_now)
                + rc.g_m * np.maximum(0.0, t_lo - tm)
            )
            t_w_avail = min(WATER_TEMP_MAX_K, t_hw_now + 2.5 * min(steps_rem, 16))
            t_dis_cap = min(max(t_w_avail, SUPPLY_AIR_MAX_K), VAV_MAX_DISCHARGE_K)
            q_h_cap = np.minimum(60000.0, g_max_eff * np.maximum(0.0, t_dis_cap - t_lo))
            r_heat_max = np.clip(np.maximum(0.0, q_h_cap - q_sink_h) / denom_r, 0.02, 2.5)

            q_sink_c = (
                w_mem_ep * np.maximum(0.0, tw - t_hi)
                + w_amb_ep * np.maximum(0.0, t_out_now - t_hi)
                + rc.g_m * np.maximum(0.0, tm - t_hi)
            )
            q_c_cap = np.minimum(60000.0, g_max_eff * np.maximum(0.0, t_hi - min(SUPPLY_AIR_MIN_K, t_out_now)))
            r_cool_max = np.clip(np.maximum(0.0, q_c_cap - q_sink_c) / denom_r, 0.02, 2.5)

            dk0 = float(max(0, steps_rem - 1)) if not bool(comf_arr_ep[raw_t]) else 0.0
            l_reach_0 = np.maximum(278.0, (t_lo + cfg.delta_pad_k) - cfg.reachable_alpha_tube * r_heat_max * dk0)
            u_reach_0 = np.minimum(303.0, (t_hi - cfg.delta_pad_k) + cfg.reachable_alpha_tube * r_cool_max * dk0)

            x_rl = np.empty((v, 14), dtype=np.float32)
            x_rl[:, 0] = (ta - 294.0) / 5.0
            x_rl[:, 1] = (tm - ta) / 3.0
            x_rl[:, 2] = (tw - ta) / 5.0
            x_rl[:, 3] = (ta - 294.0) / 5.0
            x_rl[:, 4] = (l_reach_0 - ta) / 3.0
            x_rl[:, 5] = (u_reach_0 - ta) / 3.0
            x_rl[:, 6] = np.clip(pi_h / 5.0, -2.0, 2.0)
            x_rl[:, 7] = np.clip(pi_c / 5.0, -2.0, 2.0)
            x_rl[:, 8] = np.clip(r_heat_max * 12.0 / 5.0, 0.0, 3.0)
            x_rl[:, 9] = np.clip(r_cool_max * 12.0 / 5.0, 0.0, 3.0)
            x_rl[:, 10] = np.clip(d_str / (50.0 * area_ep), -2.0, 2.0)
            x_rl[:, 11] = geom.boundary_exposure[:, 0]
            x_rl[:, 12] = np.clip(10.0 * geom.boundary_exposure[:, 1], 0.0, 3.0)
            x_rl[:, 13] = np.clip((t_lo - ta) / 5.0, -2.0, 2.0)

            x_ahu = np.zeros((k, 8), dtype=np.float32)
            for a_i in range(k):
                zs = ep["ahu_slices"][a_i]
                x_ahu[a_i, 0] = (float(ep["ahu_oat"][raw_t, a_i]) - 285.0) / 20.0
                if zs.size > 0:
                    x_ahu[a_i, 1] = (float(np.mean(ta[zs])) - 294.0) / 5.0
                    x_ahu[a_i, 2] = (float(np.min(ta[zs])) - 294.0) / 5.0
                    x_ahu[a_i, 3] = (float(np.max(ta[zs])) - 294.0) / 5.0
                    x_ahu[a_i, 7] = float(np.clip(np.mean(pi_h[zs]) / 5.0, -2.0, 2.0))
                x_ahu[a_i, 4] = float(ep["ahu_run"][raw_t, a_i])
                x_ahu[a_i, 5] = float(ep["ahu_p_st"][raw_t, a_i]) / 2000.0
                x_ahu[a_i, 6] = min(1.0, float(zs.size) / 10.0)

            sec_now = float(ep["step_sec"][raw_t])
            hour_now = int(sec_now // 3600) % 24
            is_wd_now = int(ep["step_wd"][raw_t]) < 5
            _, _, p_elec_0, _ = compute_marginal_energy_weights(k, hour_now, is_wd_now)
            ang = 2.0 * math.pi * sec_now / 86400.0
            t_out_1h = float(np.mean(ep["step_t_out"][raw_t : raw_t + 12]))
            t_out_6h = float(np.mean(ep["step_t_out"][raw_t : min(ns, raw_t + 72)]))
            win_past = ep["step_t_out"][max(0, raw_t - 12) : raw_t + 1]
            sigma_out_est = 0.6 + 0.8 * float(np.std(win_past))

            x_glob = np.zeros(20, dtype=np.float32)
            x_glob[0] = (t_out_now - 285.0) / 20.0
            x_glob[1] = (t_out_1h - t_out_now) / 5.0
            x_glob[2] = (t_out_6h - t_out_now) / 10.0
            x_glob[3] = (float(np.mean(ta)) - 294.0) / 5.0
            x_glob[4] = (float(np.min(ta)) - 294.0) / 5.0
            x_glob[5] = (float(np.max(ta)) - 294.0) / 5.0
            x_glob[6] = (float(np.mean(tm)) - float(np.mean(ta))) / 3.0
            x_glob[7] = (float(np.mean(tw)) - float(np.mean(ta))) / 5.0
            x_glob[8] = (t_hw_now - 330.0) / 20.0
            x_glob[9] = 1.0 if ep["step_comf_now"][raw_t] else 0.0
            x_glob[10] = min(1.0, float(steps_rem) / 144.0)
            x_glob[11] = float(ep["step_n_occ"][raw_t]) / max(float(v), 1.0)
            x_glob[12] = math.sin(ang)
            x_glob[13] = math.cos(ang)
            x_glob[14] = (p_elec_0 / max(p_elec_0 + GAS_PRICE_USD_PER_J, 1e-18)) - 0.5
            x_glob[15] = float(np.clip(np.max(pi_h) / 5.0, -2.0, 2.0))
            x_glob[16] = float(np.clip(np.max(pi_c) / 5.0, -2.0, 2.0))
            x_glob[17] = float(ep["step_hws_run"][raw_t])
            x_glob[18] = sigma_out_est / 5.0
            x_glob[19] = float(pm["innov_bar"][ti])

            g_ret = float(np.dot(gam_pows, rew[raw_t : raw_t + 36]))
            ta_end = ep["z_t_air"][raw_t + 36].astype(np.float32)
            tm_end = pm["t_mass"][min(t_s_cnt - 1, ti + 9)].astype(np.float32)
            tw_end = float(ep["step_t_w"][raw_t + 36])

            l_idx = len(grp["x_rl"])
            grp["h_wm"].append(h_wm_ep[j_ti])
            grp["x_rl"].append(x_rl)
            grp["x_ahu"].append(x_ahu)
            grp["x_glob"].append(x_glob)
            grp["action"].append(_applied_action_features(ep, raw_t))
            grp["g_ret"].append(g_ret)
            grp["ta_end"].append(ta_end)
            grp["tm_end"].append(tm_end)
            grp["tw_end"].append(tw_end)
            sample_gid_list.append(g_id)
            sample_lidx_list.append(l_idx)
            xr_all.append(x_rl)
            xa_all.append(x_ahu)
            xg_all.append(x_glob)
            act_all.append(grp["action"][-1])
            sample_is_train.append(not _is_holdout_episode(ep, holdout_building, holdout_weather))

    n_samples = len(sample_gid_list)
    if n_samples == 0:
        raise ValueError("No RL samples were created; collect episodes with at least 37 steps.")
    sample_gid = np.asarray(sample_gid_list, dtype=np.int32)
    sample_lidx = np.asarray(sample_lidx_list, dtype=np.int64)
    is_train = np.asarray(sample_is_train, dtype=bool)
    if not np.any(is_train):
        raise ValueError("LOBO/LOCO split removed every RL sample; change the holdout group or collect more scenarios.")

    xr_cat = np.concatenate(xr_all, axis=0)
    xa_cat = np.concatenate(xa_all, axis=0)
    xg_cat = np.stack(xg_all, axis=0)
    act_cat = np.stack(act_all, axis=0)
    # Zone/AHU tensors flatten to a different number of rows per transition;
    # expand the transition-level group mask before fitting their normalizers.
    xr_is_train = np.concatenate(
        [np.full(x.shape[0], flag, dtype=bool) for x, flag in zip(xr_all, is_train)]
    )
    xa_is_train = np.concatenate(
        [np.full(x.shape[0], flag, dtype=bool) for x, flag in zip(xa_all, is_train)]
    )
    if (
        resume_w is not None
        and "rl/x_rl_mean" in resume_w
        and "rl/x_ahu_mean" in resume_w
        and "rl/x_glob_mean" in resume_w
    ):
        xr_m = np.asarray(resume_w["rl/x_rl_mean"], dtype=np.float32).ravel()
        xr_s = np.maximum(np.asarray(resume_w["rl/x_rl_std"], dtype=np.float32).ravel(), 0.10)
        xa_m = np.asarray(resume_w["rl/x_ahu_mean"], dtype=np.float32).ravel()
        xa_s = np.maximum(np.asarray(resume_w["rl/x_ahu_std"], dtype=np.float32).ravel(), 0.10)
        xg_m = np.asarray(resume_w["rl/x_glob_mean"], dtype=np.float32).ravel()
        xg_s = np.maximum(np.asarray(resume_w["rl/x_glob_std"], dtype=np.float32).ravel(), 0.10)
    else:
        # Fit every normalizer on train groups only.  The old all-sample fit
        # leaked the held-out building/climate distribution into the policy.
        xr_m, xr_s = np.mean(xr_cat[xr_is_train], axis=0), np.maximum(np.std(xr_cat[xr_is_train], axis=0), 0.10)
        xa_m, xa_s = np.mean(xa_cat[xa_is_train], axis=0), np.maximum(np.std(xa_cat[xa_is_train], axis=0), 0.10)
        xg_m, xg_s = np.mean(xg_cat[is_train], axis=0), np.maximum(np.std(xg_cat[is_train], axis=0), 0.10)
    act_m = np.mean(act_cat[is_train], axis=0)
    act_s = np.maximum(np.std(act_cat[is_train], axis=0), 0.05)

    # Pre-normalize and pack per-group tensors once before the epoch loop
    groups: list[dict[str, Any]] = []
    for grp in raw_groups:
        xr_arr = (np.stack(grp["x_rl"], axis=0) - xr_m) / xr_s
        xa_arr = (np.stack(grp["x_ahu"], axis=0) - xa_m) / xa_s
        xg_arr = (np.stack(grp["x_glob"], axis=0) - xg_m) / xg_s
        act_arr = (np.stack(grp["action"], axis=0) - act_m) / act_s
        sl_list = grp["ahu_slices"]
        k_g = len(sl_list)
        m_slot = max((int(s.numel()) for s in sl_list), default=1)
        m_slot = max(m_slot, 1)
        ahu_idx = torch.zeros((k_g, m_slot), dtype=torch.long)
        ahu_mask = torch.zeros((k_g, m_slot), dtype=torch.bool)
        for a_i, z_s in enumerate(sl_list):
            n_a = int(z_s.numel())
            if n_a > 0:
                ahu_idx[a_i, :n_a] = z_s
                ahu_mask[a_i, :n_a] = True
        ahu_cnt = ahu_mask.sum(dim=1, keepdim=True).clamp(min=1).float().unsqueeze(0)  # (1, K, 1)
        ahu_has_z = (ahu_mask.sum(dim=1, keepdim=True) > 0).float().unsqueeze(0)  # (1, K, 1)
        m_f3 = ahu_mask.unsqueeze(0).float()
        not_m3 = ~ahu_mask.unsqueeze(0)
        m_f4 = m_f3.unsqueeze(-1)
        not_m4 = not_m3.unsqueeze(-1)
        groups.append(
            {
                "e_stat": grp["e_stat"],
                "z2a": grp["z2a"],
                "ahu_slices": sl_list,
                "ahu_pack": (ahu_idx, not_m4, m_f4, not_m3, m_f3, ahu_cnt, ahu_has_z),
                "t_lo": grp["t_lo"],
                "t_hi": grp["t_hi"],
                "t_mid": grp["t_mid"],
                "h_wm": torch.stack(grp["h_wm"], dim=0),
                "x_rl_n": torch.from_numpy(xr_arr),
                "x_ahu_n": torch.from_numpy(xa_arr),
                "x_glob_n": torch.from_numpy(xg_arr),
                "action_n": torch.from_numpy(act_arr),
                "g_ret": torch.tensor(grp["g_ret"], dtype=torch.float32),
                "ta_end": torch.from_numpy(np.stack(grp["ta_end"], axis=0)),
                "tm_end": torch.from_numpy(np.stack(grp["tm_end"], axis=0)),
                "tw_end": torch.tensor(grp["tw_end"], dtype=torch.float32),
            }
        )

    # Calibrate OOD strictly on training macro features, never held-out groups.
    f16 = xg_cat[is_train, :16].astype(np.float64)
    ood_mean_16 = np.mean(f16, axis=0).astype(np.float32)
    cov_16 = np.cov(f16, rowvar=False) + 0.15 * np.eye(16, dtype=np.float64)
    ood_prec_16 = np.linalg.inv(cov_16).astype(np.float32)

    agent = _TorchPIVGMPCAgent()
    resumed_rl = (resume_w is not None) and agent.load_weights(resume_w)
    n_epochs_rl = int(epochs_rl) if epochs_rl > 0 else max(int(epochs_iql), int(epochs_dpc), 1)
    lr_rl = 5.0e-4 if resumed_rl else 1.5e-3
    if resumed_rl:
        print(f"[Stage 3-4] Resumed PI-VGMPC weights (lr={lr_rl:.1e}, epochs={n_epochs_rl})")
    agent_params = list(agent.parameters())
    opt = torch.optim.AdamW(agent_params, lr=lr_rl, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs_rl, 1), eta_min=lr_rl * 0.1)

    # Joint Stage 3+4: conservative Q(s,a) on real actions + differentiable MPC.
    # The terminal potential is retained as an auxiliary MPC shaping loss; it is
    # no longer mislabeled as an action-independent IQL critic.
    tau_iql = 0.75
    rng = np.random.default_rng(7)
    train_ids = np.flatnonzero(is_train)
    valid_ids = np.flatnonzero(~is_train)
    best_state: dict[str, torch.Tensor] | None = None
    best_val_q = float("inf")
    for ep_i in range(n_epochs_rl):
        agent.train()
        order = rng.permutation(train_ids)
        tot_acc = 0.0
        iql_acc = 0.0
        q_acc = 0.0
        dpc_acc = 0.0
        n_b = 0
        # Warm up Critic-guided value bootstrap for Actor when training from scratch
        w_boot = 1.0 if resumed_rl else min(1.0, float(ep_i) / 3.0)

        for s_idx in range(0, order.size, 16):
            batch_ids = order[s_idx : s_idx + 16]
            inv_bs = 1.0 / float(len(batch_ids))
            # Bucket samples within the minibatch by building topology -> exact same loss, batched forward/backward
            buckets: dict[int, list[int]] = {}
            for bi in batch_ids:
                g_id = int(sample_gid[bi])
                buckets.setdefault(g_id, []).append(int(sample_lidx[bi]))

            loss_b = torch.tensor(0.0)
            iql_b = 0.0
            dpc_b = 0.0

            for g_id, l_idxs in buckets.items():
                g = groups[g_id]
                idx_t = torch.tensor(l_idxs, dtype=torch.long)
                w_g = float(len(l_idxs)) * inv_bs
                zs, as_, gs, e_bldg = agent(
                    g["h_wm"][idx_t],
                    g["e_stat"],
                    g["x_rl_n"][idx_t],
                    g["x_ahu_n"][idx_t],
                    g["x_glob_n"][idx_t],
                    g["z2a"],
                    g["ahu_slices"],
                    g["ahu_pack"],
                    return_embedding=True,
                )  # zs: (B, 3, V, 8), as_: (B, 3, K, 3), gs: (B, 3, 10)

                # 1. Conservative action-value branch on behavior transitions.
                # G_36 is a causal 36-step return from the actual environment.
                q_beh = agent.q_values(e_bldg, g["action_n"][idx_t])
                g_target = g["g_ret"][idx_t].unsqueeze(1)
                loss_q = F.huber_loss(q_beh, g_target.expand_as(q_beh), delta=1.0)
                # CQL penalty: sampled normalized actions must not be valued above
                # the logged action.  This prevents unsupported HVAC commands from
                # receiving optimistic values under distribution shift.
                q_rand = []
                for _ in range(4):
                    a_rand = torch.empty_like(g["action_n"][idx_t]).uniform_(-2.5, 2.5)
                    q_rand.append(agent.q_values(e_bldg, a_rand))
                q_rand_cat = torch.stack(q_rand, dim=0)
                # Keep CQL from dominating the Bellman regression when Q scales
                # drift early in joint training. A non-negative gap also avoids
                # rewarding the critic for pushing logged-action values upward.
                cql_gap = torch.logsumexp(q_rand_cat, dim=0) - q_beh
                loss_cql = 0.005 * torch.mean(F.relu(cql_gap))

                # 2. Auxiliary terminal potential for MPC terminal shaping.
                ta_e = g["ta_end"][idx_t].unsqueeze(1)  # (B, 1, V)
                tm_e = g["tm_end"][idx_t].unsqueeze(1)  # (B, 1, V)
                t_ref = g["t_mid"] + 4.0 * torch.tanh(zs[..., 4])  # (B, 3, V)
                gp = 0.05 * F.softplus(zs[..., 0])
                gn = 0.05 * F.softplus(zs[..., 1])
                beta = 0.25 * torch.tanh(zs[..., 2])
                gm = 0.05 * F.softplus(zs[..., 3])
                diff = ta_e - t_ref
                diff_m = tm_e - t_ref
                phi_z = (
                    0.5 * gp * F.relu(diff) ** 2
                    + 0.5 * gn * F.relu(-diff) ** 2
                    + beta * diff
                    + 0.5 * gm * (diff_m**2)
                ).mean(dim=2)  # (B, 3)

                t_w_ref = 330.0 + 18.0 * torch.tanh(gs[..., 9])  # (B, 3)
                dw = g["tw_end"][idx_t].unsqueeze(1) - t_w_ref
                phi_tk = (
                    0.5 * 0.01 * F.softplus(gs[..., 6]) * F.relu(dw) ** 2
                    + 0.5 * 0.01 * F.softplus(gs[..., 7]) * F.relu(-dw) ** 2
                    + 0.10 * torch.tanh(gs[..., 8]) * dw
                )
                v_pred = -(phi_z + phi_tk)  # (B, 3)
                u = g["g_ret"][idx_t].unsqueeze(1) - v_pred
                w_exp = torch.where(u >= 0.0, tau_iql, 1.0 - tau_iql)
                loss_iql = torch.mean(w_exp * (u**2))

                # 3. Actor branch: Differentiable comfort + energy surrogate + detached terminal shaping + anchor
                dt_aim = 1.2 * torch.tanh(zs[..., 5])  # (B, 3, V)
                ta_sim = ta_e + 0.25 * dt_aim
                dev = F.relu(g["t_lo"] - ta_sim) + F.relu(ta_sim - g["t_hi"])
                comf_cost = torch.mean(dev / 5.0 + (F.relu(dev - 5.0) / 5.0) ** 2)
                energy_pen = 0.02 * torch.mean(dt_aim**2)

                # Stop-gradient Critic potential delta: guides Actor toward t_ref without corrupting Critic
                gp_d, gn_d, beta_d, tref_d = gp.detach(), gn.detach(), beta.detach(), t_ref.detach()
                diff_sim = ta_sim - tref_d
                diff_0 = ta_e - tref_d
                phi_sim = 0.5 * gp_d * F.relu(diff_sim) ** 2 + 0.5 * gn_d * F.relu(-diff_sim) ** 2 + beta_d * diff_sim
                phi_0 = 0.5 * gp_d * F.relu(diff_0) ** 2 + 0.5 * gn_d * F.relu(-diff_0) ** 2 + beta_d * diff_0
                val_delta = torch.mean(phi_sim - phi_0)

                # Per-head Zero-Residual anchor across all M=3 ensemble members keeps ens_std calibrated
                anchor_pen = 0.08 * (
                    torch.mean(zs[..., 5:] ** 2) + torch.mean(as_**2) + torch.mean(gs[..., :6] ** 2)
                )
                loss_dpc = 0.6 * comf_cost + energy_pen + (0.15 * w_boot) * val_delta + anchor_pen

                loss_b = loss_b + w_g * (loss_q + loss_cql + 0.25 * loss_iql + loss_dpc)
                iql_b += float(loss_iql.item()) * w_g
                q_acc += float((loss_q + loss_cql).item()) * w_g
                dpc_b += float(loss_dpc.item()) * w_g

            opt.zero_grad(set_to_none=True)
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_(agent_params, 3.0)
            opt.step()
            tot_acc += float(loss_b.item())
            iql_acc += iql_b
            dpc_acc += dpc_b
            n_b += 1
        sched.step()
        # Model selection is done on a building/climate group unseen during this
        # fit.  This metric is intentionally offline-only; it never changes the
        # deployed safety layer and is cheap enough for CPU training.
        val_q = float("nan")
        if valid_ids.size:
            agent.eval()
            sq_err, cnt = 0.0, 0
            with torch.no_grad():
                for g_id in np.unique(sample_gid[valid_ids]):
                    mask = valid_ids[sample_gid[valid_ids] == g_id]
                    l_idxs = sample_lidx[mask]
                    g = groups[int(g_id)]
                    idx_t = torch.from_numpy(l_idxs.astype(np.int64))
                    _, _, _, e_bldg = agent(
                        g["h_wm"][idx_t], g["e_stat"], g["x_rl_n"][idx_t],
                        g["x_ahu_n"][idx_t], g["x_glob_n"][idx_t], g["z2a"],
                        g["ahu_slices"], g["ahu_pack"], return_embedding=True,
                    )
                    q_pred = agent.q_values(e_bldg, g["action_n"][idx_t]).mean(dim=1)
                    err = q_pred - g["g_ret"][idx_t]
                    sq_err += float(torch.sum(err * err).item())
                    cnt += int(err.numel())
            val_q = math.sqrt(sq_err / max(cnt, 1))
            if val_q < best_val_q:
                best_val_q = val_q
                best_state = copy.deepcopy(agent.state_dict())
        if (ep_i + 1) in (1, n_epochs_rl) or valid_ids.size:
            denom = max(n_b, 1)
            print(
                f"[Stage 3-4 Joint] epoch {ep_i+1}/{n_epochs_rl} "
                f"total={tot_acc/denom:.4f} (q={q_acc/denom:.4f}, aux={iql_acc/denom:.4f}, "
                f"dpc={dpc_acc/denom:.4f}, val_q_rmse={val_q:.4f})"
            )

    if best_state is not None:
        agent.load_state_dict(best_state)
        print(f"[Stage 3-4] Restored best LOBO/LOCO checkpoint (validation Q RMSE={best_val_q:.4f}).")

    # Calibrate ensemble disagreement stats tau_ens, s_ens on training samples
    agent.eval()
    ens_stds = []
    cal_n = min(200, train_ids.size)
    cal_buckets: dict[int, list[int]] = {}
    for ci in train_ids[:cal_n]:
        cal_buckets.setdefault(int(sample_gid[ci]), []).append(int(sample_lidx[ci]))
    with torch.no_grad():
        for g_id, l_idxs in cal_buckets.items():
            g = groups[g_id]
            idx_t = torch.tensor(l_idxs, dtype=torch.long)
            zs, as_, gs = agent(
                g["h_wm"][idx_t],
                g["e_stat"],
                g["x_rl_n"][idx_t],
                g["x_ahu_n"][idx_t],
                g["x_glob_n"][idx_t],
                g["z2a"],
                g["ahu_slices"],
                g["ahu_pack"],
            )
            v_bar = (
                zs.var(dim=1, unbiased=False).mean(dim=(1, 2))
                + as_.var(dim=1, unbiased=False).mean(dim=(1, 2))
                + gs.var(dim=1, unbiased=False).mean(dim=1)
            ) / 3.0
            ens_stds.extend(torch.sqrt(v_bar.clamp(min=0.0)).tolist())
    tau_ens = float(max(0.25, np.percentile(ens_stds, 90)))
    s_ens = float(max(0.20, np.std(ens_stds) * 2.0))

    rl_w = agent.export_weights(xr_m, xr_s, xa_m, xa_s, xg_m, xg_s)
    meta_w = {
        "meta/version": np.array(1, dtype=np.int32),
        "meta/has_wm": np.array(1, dtype=np.int32),
        "meta/has_fc": np.array(1, dtype=np.int32),
        "meta/has_rl": np.array(1, dtype=np.int32),
        "meta/ood_mean_16": ood_mean_16,
        "meta/ood_prec_16": ood_prec_16,
        "meta/tau_ens": np.array(tau_ens, dtype=np.float32),
        "meta/s_ens": np.array(s_ens, dtype=np.float32),
        "meta/tau_trust": np.array(cfg.tau_trust_wm2, dtype=np.float32),
        "meta/lambda0_nl": np.array(cfg.lambda0_nl, dtype=np.float32),
    }
    print(
        f"[Stage 3-4] Completed in {time.perf_counter() - t0:.1f}s | "
        f"tau_ens={tau_ens:.3f}, s_ens={s_ens:.3f}"
    )
    return rl_w, meta_w


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PG-RL-MPC unified weights on CPU.")
    parser.add_argument("--collect-bank", action="store_true", help="Collect PDE rollout bank first.")
    parser.add_argument(
        "--all-scenarios",
        action="store_true",
        help="Collect all 30 training scenarios including on-policy PG-RL-MPC DAgger rollouts.",
    )
    parser.add_argument("--quick", action="store_true", help="Fast smoke training run.")
    parser.add_argument("--full", action="store_true", help="Full CPU training run.")
    parser.add_argument("--n-steps", type=int, default=0, help="Override rollout length per episode (0=auto).")
    parser.add_argument("--epochs-zlp", type=int, default=0, help="Override Stage 1 ZLP epochs (0=auto).")
    parser.add_argument("--epochs-wm", type=int, default=0, help="Override Stage 2 WM epochs (0=auto).")
    parser.add_argument("--epochs-rl", type=int, default=0, help="Override joint Stage 3-4 RL epochs (0=auto).")
    parser.add_argument("--epochs-iql", type=int, default=0, help="Legacy override for joint RL epochs (0=auto).")
    parser.add_argument("--epochs-dpc", type=int, default=0, help="Legacy override for joint RL epochs (0=auto).")
    parser.add_argument("--bank-path", type=Path, default=DEFAULT_BANK_PATH)
    parser.add_argument("--output-weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument(
        "--resume-weights",
        type=Path,
        default=None,
        help="Path to existing weights_unified.npz to resume/fine-tune from.",
    )
    parser.add_argument(
        "--skip-zlp",
        action="store_true",
        help="Reuse fc/* weights from --resume-weights and skip Stage 1 weather retraining.",
    )
    parser.add_argument(
        "--skip-wm",
        action="store_true",
        help="Reuse wm/* weights from --resume-weights and skip Stage 2 world-model retraining.",
    )
    parser.add_argument("--holdout-building", type=str, default="building_train_4")
    parser.add_argument("--holdout-weather", type=str, default="minneapolis")
    parser.add_argument(
        "--rl-holdout-weather",
        type=str,
        default="phoenix",
        help="Climate prefix excluded from Stage 3/4 training (e.g. phoenix, denver).",
    )
    parser.add_argument(
        "--no-rl-refit",
        action="store_true",
        help="Keep the LOBO/LOCO checkpoint instead of refitting it on every training scenario.",
    )
    parser.add_argument("--num-workers", type=int, default=6)
    args = parser.parse_args()

    # Single-thread CPU avoids OpenMP barrier overhead on small per-building tensors (benchmarked faster than 2/4).
    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)

    resume_w: dict[str, np.ndarray] | None = None
    if args.resume_weights is not None:
        if not args.resume_weights.is_file():
            raise FileNotFoundError(f"--resume-weights not found: {args.resume_weights}")
        with np.load(args.resume_weights, allow_pickle=False) as rw:
            resume_w = {k: np.array(rw[k], copy=True) for k in rw.files}
        print(f"[Resume] Loaded {len(resume_w)} weight arrays from {args.resume_weights}")

    n_steps = int(args.n_steps) if args.n_steps > 0 else (288 if args.quick else 8640)
    if args.collect_bank or (not args.bank_path.is_file()):
        collect_pde_bank(
            args.bank_path,
            n_steps=n_steps,
            num_workers=args.num_workers,
            all_scenarios=args.all_scenarios,
        )

    ep_zlp = int(args.epochs_zlp) if args.epochs_zlp > 0 else (15 if args.quick else 35)
    ep_wm = int(args.epochs_wm) if args.epochs_wm > 0 else (10 if args.quick else 25)
    ep_iql = int(args.epochs_iql) if args.epochs_iql > 0 else (10 if args.quick else 20)
    ep_dpc = int(args.epochs_dpc) if args.epochs_dpc > 0 else (8 if args.quick else 15)

    # Stage 1: ZLP-Forecaster
    if args.skip_zlp and resume_w is not None and "fc/w1" in resume_w:
        fc_w = {k: v for k, v in resume_w.items() if k.startswith("fc/")}
        print(f"[Stage 1] Skipped retraining; reused {len(fc_w)} fc/* arrays from --resume-weights.")
    else:
        fc_w = train_stage1_zlp(
            holdout_weather=args.holdout_weather,
            epochs=ep_zlp,
            resume_w=resume_w,
            num_workers=args.num_workers,
        )

    # Load PDE bank
    with np.load(args.bank_path, allow_pickle=False) as bank_data:
        episodes = _unpack_bank_episodes(bank_data)

    # Stage 2: GeoParamNet + ResDynNet
    if args.skip_wm and resume_w is not None and "wm/dyn_in_w" in resume_w and "wm/geo_node_in_w" in resume_w:
        wm_w = {k: v for k, v in resume_w.items() if k.startswith("wm/")}
        prepped_wm = [_prepare_wm_episode_samples(ep, stride=4) for ep in episodes]
        print(f"[Stage 2] Skipped retraining; reused {len(wm_w)} wm/* arrays from --resume-weights.")
    else:
        wm_w, prepped_wm = train_stage2_wm(
            episodes,
            holdout_building=args.holdout_building,
            epochs=ep_wm,
            resume_w=resume_w,
        )

    # Stage 3 & 4: Joint PI-VGMPC IQL + DPC + 16D OOD
    rl_w, meta_w = train_stage3_4_rl_and_ood(
        episodes,
        prepped_wm,
        wm_w,
        epochs_iql=ep_iql,
        epochs_dpc=ep_dpc,
        resume_w=resume_w,
        epochs_rl=int(args.epochs_rl),
        holdout_building=args.holdout_building,
        holdout_weather=args.rl_holdout_weather,
    )

    # Cross-validation is used for checkpoint selection, not as an excuse to
    # discard data for the submitted policy.  Refit the selected policy on all
    # training groups, with fresh full-data feature/OOD statistics, unless the
    # caller explicitly requests the diagnostic validation-only artifact.
    if not args.no_rl_refit and (args.holdout_building or args.rl_holdout_weather):
        refit_w = dict(resume_w or {})
        refit_w.update(rl_w)
        for norm_key in (
            "rl/x_rl_mean", "rl/x_rl_std", "rl/x_ahu_mean", "rl/x_ahu_std",
            "rl/x_glob_mean", "rl/x_glob_std",
        ):
            refit_w.pop(norm_key, None)
        print("[Stage 3-4] Refit selected policy on all training building/climate groups.")
        rl_w, meta_w = train_stage3_4_rl_and_ood(
            episodes,
            prepped_wm,
            wm_w,
            epochs_iql=ep_iql,
            epochs_dpc=ep_dpc,
            resume_w=refit_w,
            epochs_rl=int(args.epochs_rl),
            holdout_building=None,
            holdout_weather=None,
        )

    # Merge, sanitize, verify zero NaN/Inf, and save allow_pickle=False
    unified: dict[str, np.ndarray] = {}
    unified.update(meta_w)
    unified.update(fc_w)
    unified.update(wm_w)
    unified.update(rl_w)

    for k, arr in unified.items():
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in exported weight key '{k}'")

    args.output_weights.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_weights, **unified)
    kb = args.output_weights.stat().st_size / 1024.0
    print(f"[Export] Wrote {args.output_weights} ({kb:.1f} KB, {len(unified)} keys, all finite).")


if __name__ == "__main__":
    main()
