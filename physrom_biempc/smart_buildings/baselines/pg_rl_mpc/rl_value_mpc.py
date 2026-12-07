"""PI-VGMPC Permutation-Invariant Graph RL Agent, Shield 1 OOD Gating, Sherman-Morrison Rank-1 & 8-Segment Branch-Free KKT ADMM-EMPC."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from .types import (
    DT_SEC,
    GAS_PRICE_USD_PER_J,
    VAV_MAX_DISCHARGE_K,
    ADMMState3Node,
    DecodedObs,
    ForecastBundle,
    IndexMaps,
    LTIBlockOps,
    MPCPlan3Node,
    RCParams3Node,
    ResidualActionBundle,
    RLCacheState,
    RLMPCConfig,
    TerminalValueParams,
    WorldModelStateBundle,
    ZoneGeometry3Node,
)
from .world_model import build_lti_block_ops, compute_free_response_blas

_TWO_PI_DAY = 2.0 * math.pi / 86400.0
_RL_REQUIRED_KEYS = (
    "rl/x_rl_mean",
    "rl/x_rl_std",
    "rl/x_ahu_mean",
    "rl/x_ahu_std",
    "rl/x_glob_mean",
    "rl/x_glob_std",
    "rl/w_zh",
    "rl/w_ze",
    "rl/w_zx",
    "rl/b_z",
    "rl/ahu_pool_q",
    "rl/ahu_w1",
    "rl/ahu_b1",
    "rl/ahu_w2",
    "rl/ahu_b2",
    "rl/ahu_ln_g",
    "rl/ahu_ln_b",
    "rl/bldg_sa_wq",
    "rl/bldg_sa_wo",
    "rl/bldg_sa_ln_g",
    "rl/bldg_pma_seeds",
    "rl/bldg_pma_wo",
    "rl/bldg_w1",
    "rl/bldg_w2",
    "rl/bldg_ln_g",
    "rl/h0_zone_w1",
    "rl/h0_zone_w2",
    "rl/h0_ahu_w1",
    "rl/h0_ahu_w2",
    "rl/h0_glob_w1",
    "rl/h0_glob_w2",
)


def _silu_f32(x: np.ndarray) -> np.ndarray:
    x_safe = np.clip(x, -40.0, 40.0)
    return x * (1.0 / (1.0 + np.exp(-x_safe)))


def _layer_norm_f32(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def _softplus_f64(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _softmax_rows_f32(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), np.float32(1e-12))


class PIVGMPCAgent:
    """Permutation-invariant hierarchical RL agent (V -> K -> 1) + Unified Shield 1 OOD gating."""

    def __init__(self, weights: Mapping[str, np.ndarray] | None, cfg: RLMPCConfig) -> None:
        self.cfg = cfg
        self.has_weights = weights is not None and all(k in weights for k in _RL_REQUIRED_KEYS)
        if self.has_weights and weights is not None:
            self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items() if k.startswith("rl/")}
            self.x_rl_mean = self.w["rl/x_rl_mean"].ravel()
            self.x_rl_std = np.maximum(self.w["rl/x_rl_std"].ravel(), np.float32(0.05))
            self.x_ahu_mean = self.w["rl/x_ahu_mean"].ravel()
            self.x_ahu_std = np.maximum(self.w["rl/x_ahu_std"].ravel(), np.float32(0.05))
            self.x_glob_mean = self.w["rl/x_glob_mean"].ravel()
            self.x_glob_std = np.maximum(self.w["rl/x_glob_std"].ravel(), np.float32(0.05))

            self.ood_mean_16 = np.asarray(
                weights.get("meta/ood_mean_16", np.zeros(16, dtype=np.float64)),
                dtype=np.float64,
            ).ravel()
            self.ood_prec_16 = np.asarray(
                weights.get("meta/ood_prec_16", np.eye(16, dtype=np.float64)),
                dtype=np.float64,
            )
            self.tau_ens = float(np.asarray(weights.get("meta/tau_ens", 0.50), dtype=np.float64).ravel()[0])
            self.s_ens = max(
                float(np.asarray(weights.get("meta/s_ens", 0.35), dtype=np.float64).ravel()[0]),
                1e-4,
            )
        else:
            self.w = {}
            self.x_rl_mean = np.zeros(14, dtype=np.float32)
            self.x_rl_std = np.ones(14, dtype=np.float32)
            self.x_ahu_mean = np.zeros(8, dtype=np.float32)
            self.x_ahu_std = np.ones(8, dtype=np.float32)
            self.x_glob_mean = np.zeros(20, dtype=np.float32)
            self.x_glob_std = np.ones(20, dtype=np.float32)
            self.ood_mean_16 = np.zeros(16, dtype=np.float64)
            self.ood_prec_16 = np.eye(16, dtype=np.float64)
            self.tau_ens = 0.50
            self.s_ens = 0.35

    def should_refresh(
        self,
        step_count: int,
        cache: RLCacheState,
        regime_key: tuple[int, bool, bool],
        mean_kalman_innov: float,
    ) -> bool:
        """Decide whether to evaluate the neural ensemble on this step (stride=3 or trigger)."""
        if not self.has_weights:
            return cache.raw_ens_outputs is None
        if cache.raw_ens_outputs is None or cache.last_regime_key != regime_key:
            return True
        if (step_count - cache.last_eval_step) >= int(self.cfg.rl_stride):
            return True
        if float(mean_kalman_innov) > float(self.cfg.rl_innov_trigger_k):
            return True
        return False

    @staticmethod
    def build_features(
        dec: DecodedObs,
        wm_state: WorldModelStateBundle,
        rc: RCParams3Node,
        geom: ZoneGeometry3Node,
        exo: ForecastBundle,
        r_heat_max: np.ndarray,
        r_cool_max: np.ndarray,
        l_reach_0: np.ndarray,
        u_reach_0: np.ndarray,
        pi_heat: np.ndarray,
        pi_cool: np.ndarray,
        t_free_h: np.ndarray,
        ahu_on_prev: np.ndarray,
        ahu_p_prev: np.ndarray,
        hws_on_prev: bool,
        idx: IndexMaps,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract exact (x_rl (V,14), x_ahu (K,8), x_glob (20,)) where x_glob[:16] is OOD 16D."""
        v_zones = idx.V
        k_ahus = idx.K
        t_comf_lo, _ = idx.comfort_temp_window
        area = np.maximum(geom.area_m2, 1.0)

        if v_zones > 0:
            x_rl = np.empty((v_zones, 14), dtype=np.float32)
            x_rl[:, 0] = (wm_state.t_air - 294.0) / 5.0
            x_rl[:, 1] = (wm_state.t_mass - wm_state.t_air) / 3.0
            x_rl[:, 2] = (wm_state.t_wall - wm_state.t_air) / 5.0
            x_rl[:, 3] = (t_free_h - 294.0) / 5.0
            x_rl[:, 4] = (l_reach_0 - wm_state.t_air) / 3.0
            x_rl[:, 5] = (u_reach_0 - wm_state.t_air) / 3.0
            x_rl[:, 6] = np.clip(pi_heat / 5.0, -2.0, 2.0)
            x_rl[:, 7] = np.clip(pi_cool / 5.0, -2.0, 2.0)
            x_rl[:, 8] = np.clip(r_heat_max * 12.0 / 5.0, 0.0, 3.0)
            x_rl[:, 9] = np.clip(r_cool_max * 12.0 / 5.0, 0.0, 3.0)
            x_rl[:, 10] = np.clip(wm_state.d_struct / (50.0 * area), -2.0, 2.0)
            x_rl[:, 11] = geom.boundary_exposure[:, 0]
            x_rl[:, 12] = np.clip(10.0 * geom.boundary_exposure[:, 1], 0.0, 3.0)
            x_rl[:, 13] = np.clip((t_comf_lo - wm_state.t_air) / 5.0, -2.0, 2.0)
        else:
            x_rl = np.zeros((0, 14), dtype=np.float32)

        x_ahu = np.zeros((k_ahus, 8), dtype=np.float32)
        for a_idx in range(k_ahus):
            z_s = idx.ahu_zone_slices[a_idx]
            x_ahu[a_idx, 0] = (float(dec.ahu_oats_k[a_idx]) - 285.0) / 20.0
            if z_s.size > 0:
                ta_s = wm_state.t_air[z_s]
                x_ahu[a_idx, 1] = (float(np.mean(ta_s)) - 294.0) / 5.0
                x_ahu[a_idx, 2] = (float(np.min(ta_s)) - 294.0) / 5.0
                x_ahu[a_idx, 3] = (float(np.max(ta_s)) - 294.0) / 5.0
                x_ahu[a_idx, 7] = float(np.clip(np.mean(pi_heat[z_s]) / 5.0, -2.0, 2.0))
            x_ahu[a_idx, 4] = 1.0 if ahu_on_prev[a_idx] > 0 else 0.0
            x_ahu[a_idx, 5] = float(ahu_p_prev[a_idx]) / 2000.0
            x_ahu[a_idx, 6] = min(1.0, float(z_s.size) / 10.0)

        t_mean = float(np.mean(wm_state.t_air)) if v_zones > 0 else 294.0
        t_min = float(np.min(wm_state.t_air)) if v_zones > 0 else 294.0
        t_max = float(np.max(wm_state.t_air)) if v_zones > 0 else 294.0
        tm_mean = float(np.mean(wm_state.t_mass)) if v_zones > 0 else t_mean
        tw_mean = float(np.mean(wm_state.t_wall)) if v_zones > 0 else t_mean
        ang = _TWO_PI_DAY * float(dec.sec_of_day)
        pi_h_max = float(np.clip(np.max(pi_heat) / 5.0, -2.0, 2.0)) if v_zones > 0 else 0.0
        pi_c_max = float(np.clip(np.max(pi_cool) / 5.0, -2.0, 2.0)) if v_zones > 0 else 0.0

        x_glob = np.zeros(20, dtype=np.float32)
        x_glob[0] = (float(dec.t_out_mean_k) - 285.0) / 20.0
        x_glob[1] = (float(np.mean(exo.t_out_q50[:12])) - float(dec.t_out_mean_k)) / 5.0
        x_glob[2] = (float(np.mean(exo.t_out_16h_q50[:6])) - float(dec.t_out_mean_k)) / 10.0
        x_glob[3] = (t_mean - 294.0) / 5.0
        x_glob[4] = (t_min - 294.0) / 5.0
        x_glob[5] = (t_max - 294.0) / 5.0
        x_glob[6] = (tm_mean - t_mean) / 3.0
        x_glob[7] = (tw_mean - t_mean) / 5.0
        x_glob[8] = (float(dec.t_water_k) - 330.0) / 20.0
        x_glob[9] = 1.0 if exo.comfort_active[0] else 0.0
        x_glob[10] = min(1.0, float(exo.steps_to_next_comfort) / 144.0)
        x_glob[11] = float(exo.n_occ_tot_hat[0]) / max(float(v_zones), 1.0)
        x_glob[12] = math.sin(ang)
        x_glob[13] = math.cos(ang)
        x_glob[14] = (exo.p_elec_0 / max(exo.p_elec_0 + GAS_PRICE_USD_PER_J, 1e-18)) - 0.5
        x_glob[15] = pi_h_max
        x_glob[16] = pi_c_max
        x_glob[17] = 1.0 if hws_on_prev else 0.0
        x_glob[18] = float(np.mean(exo.sigma_out)) / 5.0
        x_glob[19] = float(wm_state.kalman_innov_bar)

        return x_rl, x_ahu, x_glob

    def _forward_raw_ensemble(
        self,
        h_wm_shared: np.ndarray,
        e_stat: np.ndarray,
        x_rl: np.ndarray,
        x_ahu: np.ndarray,
        x_glob: np.ndarray,
        idx: IndexMaps,
    ) -> dict[str, np.ndarray]:
        """Run V -> K -> 1 encoder and M=3 ensemble heads without Shield 1 scaling."""
        v_zones = idx.V
        k_ahus = idx.K
        w = self.w

        x_rl_n = np.clip((x_rl - self.x_rl_mean[None, :]) / self.x_rl_std[None, :], -8.0, 8.0)
        x_ahu_n = np.clip((x_ahu - self.x_ahu_mean[None, :]) / self.x_ahu_std[None, :], -8.0, 8.0)
        x_glob_n = np.clip((x_glob - self.x_glob_mean) / self.x_glob_std, -8.0, 8.0)

        # 1. Zone projection (V, 32)
        h_rl = _silu_f32(
            h_wm_shared @ w["rl/w_zh"]
            + e_stat @ w["rl/w_ze"]
            + x_rl_n @ w["rl/w_zx"]
            + w["rl/b_z"]
        )

        # 2. AHU 4-Pooling: [Mean, Max, Min, SoftmaxAttn] (K, 128) + x_ahu_n (K, 8) -> (K, 32)
        pool_q = w["rl/ahu_pool_q"].ravel()
        ahu_feats = np.zeros((k_ahus, 128), dtype=np.float32)
        for a_idx in range(k_ahus):
            z_s = idx.ahu_zone_slices[a_idx]
            if z_s.size > 0:
                hz = h_rl[z_s]
                p_mean = np.mean(hz, axis=0)
                p_max = np.max(hz, axis=0)
                p_min = np.min(hz, axis=0)
                logits = (hz @ pool_q) / math.sqrt(32.0)
                attn_w = _softmax_rows_f32(logits[None, :])[0]
                p_attn = attn_w @ hz
                ahu_feats[a_idx, :32] = p_mean
                ahu_feats[a_idx, 32:64] = p_max
                ahu_feats[a_idx, 64:96] = p_min
                ahu_feats[a_idx, 96:128] = p_attn

        ahu_in = np.concatenate((ahu_feats, x_ahu_n), axis=1)
        e_ahu = _silu_f32(ahu_in @ w["rl/ahu_w1"] + w["rl/ahu_b1"])
        e_ahu = _layer_norm_f32(
            _silu_f32(e_ahu @ w["rl/ahu_w2"] + w["rl/ahu_b2"]),
            w["rl/ahu_ln_g"],
            w["rl/ahu_ln_b"],
        )

        # 3. Building Self-Attention + PMA (2 seeds) + x_glob_n (20) -> e_bldg (48,)
        if k_ahus > 0:
            q_sa = (e_ahu @ w["rl/bldg_sa_wq"] + w["rl/bldg_sa_bq"]).reshape(k_ahus, 2, 16).transpose(1, 0, 2)
            k_sa = (e_ahu @ w["rl/bldg_sa_wk"] + w["rl/bldg_sa_bk"]).reshape(k_ahus, 2, 16).transpose(1, 0, 2)
            v_sa = (e_ahu @ w["rl/bldg_sa_wv"] + w["rl/bldg_sa_bv"]).reshape(k_ahus, 2, 16).transpose(1, 0, 2)
            sc_sa = np.matmul(q_sa, k_sa.swapaxes(-1, -2)) * np.float32(1.0 / math.sqrt(16.0))
            aw_sa = _softmax_rows_f32(sc_sa)
            ctx_sa = np.matmul(aw_sa, v_sa).transpose(1, 0, 2).reshape(k_ahus, 32)
            e_ahu_sa = _layer_norm_f32(
                e_ahu + (ctx_sa @ w["rl/bldg_sa_wo"] + w["rl/bldg_sa_bo"]),
                w["rl/bldg_sa_ln_g"],
                w["rl/bldg_sa_ln_b"],
            )

            seeds = w["rl/bldg_pma_seeds"]  # (2, 32)
            k_pma = (e_ahu_sa @ w["rl/bldg_pma_wk"] + w["rl/bldg_pma_bk"]).reshape(k_ahus, 2, 16).transpose(1, 0, 2)
            v_pma = (e_ahu_sa @ w["rl/bldg_pma_wv"] + w["rl/bldg_pma_bv"]).reshape(k_ahus, 2, 16).transpose(1, 0, 2)
            q_pma = seeds.reshape(2, 2, 16).transpose(1, 0, 2)  # (2_heads, 2_seeds, 16)
            sc_pma = np.matmul(q_pma, k_pma.swapaxes(-1, -2)) * np.float32(1.0 / math.sqrt(16.0))
            aw_pma = _softmax_rows_f32(sc_pma)
            ctx_pma = np.matmul(aw_pma, v_pma).transpose(1, 0, 2).reshape(2, 32)
            pma_out = (ctx_pma @ w["rl/bldg_pma_wo"] + w["rl/bldg_pma_bo"]).reshape(64)
        else:
            pma_out = np.zeros(64, dtype=np.float32)

        bldg_in = np.concatenate((pma_out, x_glob_n), axis=0)
        b_h1 = _silu_f32(bldg_in @ w["rl/bldg_w1"] + w["rl/bldg_b1"])
        e_bldg = _layer_norm_f32(
            _silu_f32(b_h1 @ w["rl/bldg_w2"] + w["rl/bldg_b2"]),
            w["rl/bldg_ln_g"],
            w["rl/bldg_ln_b"],
        )  # (48,)

        e_bldg_v = np.broadcast_to(e_bldg[None, :], (v_zones, 48))
        e_ahu_z = e_ahu[idx.zone_to_ahu] if v_zones > 0 else np.zeros((0, 32), dtype=np.float32)
        zone_in = np.concatenate((h_rl, e_ahu_z, e_bldg_v), axis=1) if v_zones > 0 else np.zeros((0, 112), dtype=np.float32)

        e_bldg_k = np.broadcast_to(e_bldg[None, :], (k_ahus, 48))
        ahu_head_in = np.concatenate((e_ahu, e_bldg_k), axis=1) if k_ahus > 0 else np.zeros((0, 80), dtype=np.float32)

        zone_heads = []
        ahu_heads = []
        glob_heads = []
        for m_idx in range(3):
            p_z = f"rl/h{m_idx}_zone"
            hz = _silu_f32(zone_in @ w[f"{p_z}_w1"] + w[f"{p_z}_b1"])
            zone_heads.append((hz @ w[f"{p_z}_w2"] + w[f"{p_z}_b2"]).astype(np.float64))

            p_a = f"rl/h{m_idx}_ahu"
            ha = _silu_f32(ahu_head_in @ w[f"{p_a}_w1"] + w[f"{p_a}_b1"])
            ahu_heads.append((ha @ w[f"{p_a}_w2"] + w[f"{p_a}_b2"]).astype(np.float64))

            p_g = f"rl/h{m_idx}_glob"
            hg = _silu_f32(e_bldg @ w[f"{p_g}_w1"] + w[f"{p_g}_b1"])
            glob_heads.append((hg @ w[f"{p_g}_w2"] + w[f"{p_g}_b2"]).astype(np.float64))

        z_stack = np.stack(zone_heads, axis=0)  # (3, V, 8)
        a_stack = np.stack(ahu_heads, axis=0)   # (3, K, 3)
        g_stack = np.stack(glob_heads, axis=0)  # (3, 10)

        var_parts = [float(np.mean(np.var(g_stack, axis=0)))]
        if v_zones > 0:
            var_parts.append(float(np.mean(np.var(z_stack, axis=0))))
        if k_ahus > 0:
            var_parts.append(float(np.mean(np.var(a_stack, axis=0))))
        ens_std = math.sqrt(max(float(np.mean(var_parts)), 0.0))

        return {
            "zone": np.mean(z_stack, axis=0),
            "ahu": np.mean(a_stack, axis=0),
            "glob": np.mean(g_stack, axis=0),
            "ens_std": np.array([ens_std], dtype=np.float64),
        }

    def gate_with_shield1(
        self,
        raw_outputs: dict[str, np.ndarray] | None,
        f_macro_16: np.ndarray,
        wm_state: WorldModelStateBundle,
        exo: ForecastBundle,
        geom: ZoneGeometry3Node,
        idx: IndexMaps,
        step_count: int,
    ) -> tuple[TerminalValueParams, ResidualActionBundle]:
        """Compute fresh Shield 1 trust lambda_trust_global at every step and gate RL outputs."""
        v_zones = idx.V
        k_ahus = idx.K
        mid_comf = 0.5 * (exo.next_comfort_low + exo.next_comfort_high)

        if (not self.has_weights) or raw_outputs is None or step_count <= 0:
            zeros_v = np.zeros(v_zones, dtype=np.float64)
            zeros_k = np.zeros(k_ahus, dtype=np.float64)
            return (
                TerminalValueParams(
                    gamma_pos=zeros_v,
                    gamma_neg=zeros_v,
                    beta=zeros_v,
                    gamma_m=zeros_v,
                    t_ref=np.full(v_zones, mid_comf, dtype=np.float64),
                    t_m_ref=np.full(v_zones, mid_comf, dtype=np.float64),
                    tank_gamma_pos=0.0,
                    tank_gamma_neg=0.0,
                    tank_beta=0.0,
                    tank_t_ref=330.0,
                    v_ens_mean=0.0,
                    v_ens_std=0.0,
                ),
                ResidualActionBundle(
                    delta_pad_heat=0.0,
                    delta_pad_cool=0.0,
                    alpha_empc_mult=0.0,
                    tau_smooth_delta=0.0,
                    delta_t_hw_boost=0.0,
                    kappa_night_mult=0.0,
                    delta_t_aim_res=zeros_v,
                    m_prio=np.ones(v_zones, dtype=np.float64),
                    delta_q_bias=zeros_v,
                    delta_on_ahu=zeros_k,
                    delta_p_floor_ahu=zeros_k,
                    delta_t_sp_bias_ahu=zeros_k,
                    lambda_trust_global=0.0,
                    d_mahal=0.0,
                    ens_std=0.0,
                ),
            )

        diff = f_macro_16.astype(np.float64) - self.ood_mean_16
        d_mahal = math.sqrt(max(float(diff @ self.ood_prec_16 @ diff), 0.0))
        ens_std = float(raw_outputs["ens_std"][0])
        wm_trust = float(np.mean(wm_state.gamma_trust_wm)) if wm_state.gamma_trust_wm.size > 0 else 0.0

        p_dm = 0.5 * ((max(d_mahal - self.cfg.ood_dm_thresh, 0.0) / max(self.cfg.ood_dm_scale, 1e-4)) ** 2)
        p_ens = 0.5 * ((max(ens_std - self.tau_ens, 0.0) / self.s_ens) ** 2)
        p_inn = 0.5 * ((max(float(wm_state.kalman_innov_bar) - self.cfg.ood_innov_thresh, 0.0) / max(self.cfg.ood_innov_scale, 1e-4)) ** 2)
        warmup = min(1.0, float(step_count) / max(self.cfg.ood_warmup_steps, 1.0))
        lam = float(np.clip(wm_trust * math.exp(-(p_dm + p_ens + p_inn)) * warmup, 0.0, 1.0))

        g_out = raw_outputs["glob"]
        z_out = raw_outputs["zone"]
        a_out = raw_outputs["ahu"]
        inv_v = 1.0 / float(max(v_zones, 1))

        # Terminal value parameters (smooth convex curvatures, V-invariant)
        gamma_pos = lam * inv_v * (0.05 * _softplus_f64(z_out[:, 0]))
        gamma_neg = lam * inv_v * (0.05 * _softplus_f64(z_out[:, 1]))
        beta_air = lam * inv_v * (0.25 * np.tanh(z_out[:, 2]))
        gamma_m = lam * inv_v * (0.05 * _softplus_f64(z_out[:, 3]))
        t_ref = np.clip(mid_comf + 4.0 * np.tanh(z_out[:, 4]), 280.0, 310.0)
        t_m_ref = np.clip(mid_comf + 4.0 * np.tanh(z_out[:, 4]), 280.0, 310.0)

        tank_gamma_pos = lam * (0.01 * float(_softplus_f64(np.array([g_out[6]]))[0]))
        tank_gamma_neg = lam * (0.01 * float(_softplus_f64(np.array([g_out[7]]))[0]))
        tank_beta = lam * (0.10 * math.tanh(float(g_out[8])))
        tank_t_ref = float(np.clip(330.0 + 18.0 * math.tanh(float(g_out[9])), 310.0, 350.0))

        area = np.maximum(geom.area_m2, 1.0)
        res_act = ResidualActionBundle(
            delta_pad_heat=lam * 0.25 * math.tanh(float(g_out[0])),
            delta_pad_cool=lam * 0.25 * math.tanh(float(g_out[1])),
            alpha_empc_mult=lam * 0.40 * math.tanh(float(g_out[2])),
            tau_smooth_delta=lam * 0.08 * math.tanh(float(g_out[3])),
            delta_t_hw_boost=lam * 6.0 * math.tanh(float(g_out[4])),
            kappa_night_mult=lam * 0.50 * math.tanh(float(g_out[5])),
            delta_t_aim_res=lam * 1.2 * np.tanh(z_out[:, 5]),
            m_prio=np.exp(lam * math.log(3.0) * np.tanh(z_out[:, 6])),
            delta_q_bias=lam * 20.0 * area * np.tanh(z_out[:, 7]),
            delta_on_ahu=lam * 1e-4 * np.tanh(a_out[:, 0]),
            delta_p_floor_ahu=lam * 400.0 * np.tanh(a_out[:, 1]),
            delta_t_sp_bias_ahu=lam * 2.0 * np.tanh(a_out[:, 2]),
            lambda_trust_global=lam,
            d_mahal=d_mahal,
            ens_std=ens_std,
        )
        term_val = TerminalValueParams(
            gamma_pos=gamma_pos,
            gamma_neg=gamma_neg,
            beta=beta_air,
            gamma_m=gamma_m,
            t_ref=t_ref,
            t_m_ref=t_m_ref,
            tank_gamma_pos=tank_gamma_pos,
            tank_gamma_neg=tank_gamma_neg,
            tank_beta=tank_beta,
            tank_t_ref=tank_t_ref,
            v_ens_mean=0.0,
            v_ens_std=ens_std,
        )
        return term_val, res_act

    def infer(
        self,
        dec: DecodedObs,
        wm_state: WorldModelStateBundle,
        rc: RCParams3Node,
        geom: ZoneGeometry3Node,
        exo: ForecastBundle,
        r_heat_max: np.ndarray,
        r_cool_max: np.ndarray,
        l_reach_0: np.ndarray,
        u_reach_0: np.ndarray,
        pi_heat: np.ndarray,
        pi_cool: np.ndarray,
        t_free_h: np.ndarray,
        ahu_on_prev: np.ndarray,
        ahu_p_prev: np.ndarray,
        hws_on_prev: bool,
        idx: IndexMaps,
        step_count: int,
        cache: RLCacheState,
    ) -> tuple[TerminalValueParams, ResidualActionBundle]:
        """Run V->K->1 ensemble on stride/trigger and apply fresh Shield 1 OOD gating every step."""
        x_rl, x_ahu, x_glob = self.build_features(
            dec=dec,
            wm_state=wm_state,
            rc=rc,
            geom=geom,
            exo=exo,
            r_heat_max=r_heat_max,
            r_cool_max=r_cool_max,
            l_reach_0=l_reach_0,
            u_reach_0=u_reach_0,
            pi_heat=pi_heat,
            pi_cool=pi_cool,
            t_free_h=t_free_h,
            ahu_on_prev=ahu_on_prev,
            ahu_p_prev=ahu_p_prev,
            hws_on_prev=hws_on_prev,
            idx=idx,
        )

        if self.has_weights and self.should_refresh(
            step_count, cache, exo.regime_key, wm_state.kalman_innov_bar
        ):
            raw_out = self._forward_raw_ensemble(
                wm_state.h_wm_shared, rc.e_stat, x_rl, x_ahu, x_glob, idx
            )
            cache.raw_ens_outputs = raw_out
            cache.last_eval_step = step_count
            cache.last_regime_key = exo.regime_key

        term_val, res_act = self.gate_with_shield1(
            raw_outputs=cache.raw_ens_outputs,
            f_macro_16=x_glob[:16],
            wm_state=wm_state,
            exo=exo,
            geom=geom,
            idx=idx,
            step_count=step_count,
        )
        cache.term_val = term_val
        cache.res_act = res_act
        return term_val, res_act


def _huber_hinge_deriv_signed(
    z: np.ndarray,
    l_b: np.ndarray,
    u_b: np.ndarray,
    h_d: float,
    w_r: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact derivative ds_HH/dz and piecewise second derivative d^2 s_HH/dz^2."""
    below = z < l_b
    above = z > u_b
    d = np.where(below, l_b - z, np.where(above, z - u_b, 0.0))
    sign = np.where(below, -1.0, np.where(above, 1.0, 0.0))

    d_prime = np.where(
        d <= h_d,
        d / (w_r * h_d),
        np.where(d <= w_r, 1.0 / w_r, (1.0 / w_r) + 2.0 * (d - w_r) / (w_r * w_r)),
    )
    d_second = np.where(
        ~(below | above),
        0.0,
        np.where(
            d <= h_d,
            1.0 / (w_r * h_d),
            np.where(d <= w_r, 0.0, 2.0 / (w_r * w_r)),
        ),
    )
    return sign * d_prime, d_second


def precompute_kkt_prox_8segment(
    alpha_comf: np.ndarray,
    l_bound: np.ndarray,
    u_bound: np.ndarray,
    rho_admm: float,
    gamma_pos: np.ndarray,
    gamma_neg: np.ndarray,
    beta_air: np.ndarray,
    t_ref: np.ndarray,
    gamma_term: float = 0.0,
    l_next: np.ndarray | float = 294.0,
    u_next: np.ndarray | float = 297.0,
    huber_delta_k: float = 0.05,
    w_ref: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute Generic Sorted 7-Knot (or 9-Knot w/ morning shadow) KKT Prox tables outside ADMM."""
    alpha_arr = np.asarray(alpha_comf, dtype=np.float64)
    l_arr = np.asarray(l_bound, dtype=np.float64)
    u_arr = np.maximum(np.asarray(u_bound, dtype=np.float64), l_arr)
    gp = np.maximum(np.asarray(gamma_pos, dtype=np.float64), 0.0)
    gn = np.maximum(np.asarray(gamma_neg, dtype=np.float64), 0.0)
    b_air = np.asarray(beta_air, dtype=np.float64)
    t_r = np.asarray(t_ref, dtype=np.float64)
    rho = float(rho_admm)
    h_d = float(huber_delta_k)
    w_r = float(w_ref)
    g_t = max(float(gamma_term), 0.0)

    if g_t > 0.0:
        ln_arr = np.broadcast_to(np.asarray(l_next, dtype=np.float64), l_arr.shape)
        un_arr = np.maximum(np.broadcast_to(np.asarray(u_next, dtype=np.float64), u_arr.shape), ln_arr)
        raw_knots = np.stack(
            (l_arr - w_r, l_arr - h_d, l_arr, u_arr, u_arr + h_d, u_arr + w_r, t_r, ln_arr, un_arr),
            axis=-1,
        )
    else:
        ln_arr = l_arr
        un_arr = u_arr
        raw_knots = np.stack(
            (l_arr - w_r, l_arr - h_d, l_arr, u_arr, u_arr + h_d, u_arr + w_r, t_r),
            axis=-1,
        )

    knots = np.sort(raw_knots, axis=-1)  # (V, N_k)

    def _f_prime_and_curv(z_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sh_p, sh_pp = _huber_hinge_deriv_signed(
            z_in, l_arr[..., None], u_arr[..., None], h_d, w_r
        )
        above_ref = z_in > t_r[..., None]
        phi_p = np.where(
            above_ref,
            gp[..., None] * (z_in - t_r[..., None]),
            -gn[..., None] * (t_r[..., None] - z_in),
        ) + b_air[..., None]
        phi_pp = np.where(above_ref, gp[..., None], gn[..., None])

        fp = alpha_arr[..., None] * sh_p + phi_p
        fpp = alpha_arr[..., None] * sh_pp + phi_pp

        if g_t > 0.0:
            below_ln = z_in < ln_arr[..., None]
            above_un = z_in > un_arr[..., None]
            morn_p = np.where(
                below_ln,
                -g_t * (ln_arr[..., None] - z_in),
                np.where(above_un, g_t * (z_in - un_arr[..., None]), 0.0),
            )
            morn_pp = np.where(below_ln | above_un, g_t, 0.0)
            fp = fp + morn_p
            fpp = fpp + morn_pp
        return fp, fpp

    fp_knots, _ = _f_prime_and_curv(knots)
    base_g = rho * knots + fp_knots  # (V, N_k)

    # Probe points strictly interior to every positive-length segment (immune to duplicate knots)
    mids = np.empty(knots.shape[:-1] + (knots.shape[-1] + 1,), dtype=np.float64)
    mids[..., 0] = knots[..., 0] - 1.0
    mids[..., 1:-1] = 0.5 * (knots[..., :-1] + knots[..., 1:])
    mids[..., -1] = knots[..., -1] + 1.0

    fp_mids, a_seg = _f_prime_and_curv(mids)
    b_seg = fp_mids - a_seg * mids
    inv_d = 1.0 / np.maximum(rho + a_seg, 1e-18)
    shift = -b_seg * inv_d
    return base_g, inv_d, shift


def eval_kkt_prox_piecewise(
    v_last: np.ndarray,
    rho_admm: float,
    base_g: np.ndarray,
    inv_d: np.ndarray,
    shift: np.ndarray,
) -> np.ndarray:
    """Branch-free vectorized KKT prox lookup (2 vector ops per zone inside ADMM)."""
    rv = float(rho_admm) * v_last
    m_star = np.sum(base_g <= rv[..., None], axis=-1)
    if v_last.ndim == 0:
        return rv * inv_d[m_star] + shift[m_star]
    row_idx = np.arange(v_last.shape[0])
    return rv * inv_d[row_idx, m_star] + shift[row_idx, m_star]


def kkt_prox_z_8segment(
    v_z: np.ndarray,
    alpha_comf: np.ndarray,
    l_bound: np.ndarray,
    u_bound: np.ndarray,
    rho_admm: float,
    gamma_pos: np.ndarray,
    gamma_neg: np.ndarray,
    beta_air: np.ndarray,
    t_ref: np.ndarray,
    gamma_term: float = 0.0,
    l_next: np.ndarray | float = 294.0,
    u_next: np.ndarray | float = 297.0,
    huber_delta_k: float = 0.05,
    w_ref: float = 5.0,
) -> np.ndarray:
    """Exact standalone Generic Sorted 7-Knot (or 9-Knot) KKT proximal operator without clamping T_ref."""
    base_g, inv_d, shift = precompute_kkt_prox_8segment(
        alpha_comf=alpha_comf,
        l_bound=l_bound,
        u_bound=u_bound,
        rho_admm=rho_admm,
        gamma_pos=gamma_pos,
        gamma_neg=gamma_neg,
        beta_air=beta_air,
        t_ref=t_ref,
        gamma_term=gamma_term,
        l_next=l_next,
        u_next=u_next,
        huber_delta_k=huber_delta_k,
        w_ref=w_ref,
    )
    return eval_kkt_prox_piecewise(np.asarray(v_z, dtype=np.float64), rho_admm, base_g, inv_d, shift)


def _prox_u_box(
    v_u: np.ndarray,
    c_heat_tilde: np.ndarray,
    c_cool_tilde: np.ndarray,
    rho_admm: float,
    inv_denom: np.ndarray,
    u_min: np.ndarray,
    u_max: np.ndarray,
) -> np.ndarray:
    rho_v = rho_admm * v_u
    u_raw = np.where(
        rho_v > c_heat_tilde,
        (rho_v - c_heat_tilde) * inv_denom,
        np.where(rho_v < -c_cool_tilde, (rho_v + c_cool_tilde) * inv_denom, 0.0),
    )
    return np.minimum(np.maximum(u_raw, u_min), u_max)


def _prox_z_inner_blocks(
    v_z: np.ndarray,
    alpha_comf: np.ndarray,
    l_bound: np.ndarray,
    u_bound: np.ndarray,
    rho_admm: float,
    huber_delta_k: float = 0.05,
    w_ref: float = 5.0,
) -> np.ndarray:
    """Closed-form 4-branch C1 Huber-Hinge prox for interior move blocks b = 0..B-2."""
    h_d = float(huber_delta_k)
    w_r = float(w_ref)
    inv_rw = alpha_comf / (max(float(rho_admm), 1e-12) * w_r)

    d_v = np.maximum(0.0, np.maximum(l_bound - v_z, v_z - u_bound))
    d1 = h_d + inv_rw
    d2 = w_r + inv_rw

    b2 = (float(rho_admm) * d_v) / np.maximum(float(rho_admm) + alpha_comf / (w_r * h_d), 1e-12)
    b3 = d_v - inv_rw
    b4 = w_r + (float(rho_admm) * (d_v - w_r) - alpha_comf / w_r) / np.maximum(
        float(rho_admm) + 2.0 * alpha_comf / (w_r * w_r), 1e-12
    )
    d_star = np.where(
        d_v <= 0.0,
        0.0,
        np.where(d_v <= d1, b2, np.where(d_v <= d2, b3, b4)),
    )
    return np.where(v_z < l_bound, l_bound - d_star, np.where(v_z > u_bound, u_bound + d_star, v_z))


class MoveBlocked3NodeADMMPlanner:
    """3-Node BLAS ADMM-EMPC planner with night Reachable Set barrier, Sherman-Morrison T_m,H, & 8-Seg KKT."""

    def __init__(self, cfg: RLMPCConfig) -> None:
        self.cfg = cfg
        self.block_sizes = np.asarray(cfg.block_sizes, dtype=np.int32)
        self.b_count = int(self.block_sizes.size)
        self.h_steps = int(cfg.horizon_steps)
        edges = np.concatenate(([0], np.cumsum(self.block_sizes)))
        self.b_starts = edges[:-1]
        self.b_ends = edges[1:]
        self.block_mids = 0.5 * (self.b_starts + self.b_ends).astype(np.float64)
        self._block_lengths = self.block_sizes.astype(np.float64)
        shifted_mids = np.clip(self.block_mids + 1.0, self.block_mids[0], self.block_mids[-1])
        hi_idx = np.clip(np.searchsorted(self.block_mids, shifted_mids, side="right"), 1, max(self.b_count - 1, 1))
        lo_idx = np.maximum(hi_idx - 1, 0)
        denom = np.maximum(self.block_mids[hi_idx] - self.block_mids[lo_idx], 1e-12)
        self._interp_lo = lo_idx
        self._interp_hi = hi_idx
        self._interp_w = np.clip((shifted_mids - self.block_mids[lo_idx]) / denom, 0.0, 1.0)[None, :]

    def ensure_lti_ops(
        self,
        step_count: int,
        rc: RCParams3Node,
        exo: ForecastBundle,
        lti_ops: LTIBlockOps | None,
        v_zones: int,
    ) -> LTIBlockOps:
        need_refresh = (
            lti_ops is None
            or lti_ops.S_blk.shape != (v_zones, self.b_count, self.b_count)
            or (step_count - lti_ops.last_refresh_step) >= self.cfg.admm_refresh_interval
            or exo.regime_key != lti_ops.last_regime_key
            or lti_ops.last_theta_glob is None
            or float(np.max(np.abs(rc.theta_glob - lti_ops.last_theta_glob))) > 0.02
            or abs(float(rc.rho_m_hat) - float(lti_ops.last_rho_m_hat)) / max(float(lti_ops.last_rho_m_hat), 1.0) > 0.05
            or lti_ops.last_theta_zone_ext is None
            or lti_ops.last_theta_zone_ext.shape != rc.theta_zone_ext.shape
            or (rc.theta_zone_ext.size > 0 and float(np.max(np.abs(rc.theta_zone_ext - lti_ops.last_theta_zone_ext))) > 0.04)
        )
        if need_refresh:
            return build_lti_block_ops(rc, self.cfg, step_count=step_count, regime_key=exo.regime_key)
        return lti_ops

    def solve(
        self,
        step_count: int,
        dec: DecodedObs,
        wm_state: WorldModelStateBundle,
        rc: RCParams3Node,
        geom: ZoneGeometry3Node,
        exo: ForecastBundle,
        lti_ops: LTIBlockOps,
        admm_state: ADMMState3Node,
        term_val: TerminalValueParams,
        res_act: ResidualActionBundle,
        l_reach_blk: np.ndarray,
        u_reach_blk: np.ndarray,
    ) -> MPCPlan3Node:
        """Solve 8-block 3-Node ADMM-EMPC using precomputed LTIBlockOps and exact terminal KKT prox."""
        v_zones = int(wm_state.t_air.size)
        b_cnt = self.b_count
        h_cnt = self.h_steps

        if v_zones == 0:
            empty_vb = np.empty((0, b_cnt), dtype=np.float64)
            empty_v = np.empty(0, dtype=np.float64)
            zeros_h = np.zeros(h_cnt, dtype=np.float64)
            return MPCPlan3Node(
                q_hvac_target_w=empty_v,
                t_aim_next_k=empty_v,
                t_free_next_k=empty_v,
                t_free_h_k=empty_v,
                t_m_free_h_k=empty_v,
                d_z0_stiffness=empty_v,
                u_blocks_w=empty_vb,
                z_blocks_k=empty_vb,
                w_risk_blocks=empty_vb,
                l_blocks=empty_vb,
                u_lim_blocks=empty_vb,
                q_heat_fut_total_w=zeros_h,
                q_heat_fut_peak_w=zeros_h,
            )

        s_scale = lti_ops.s_scale
        s_tilde = lti_ops.S_tilde
        m_inv_0 = lti_ops.M_inv_0
        d_z0 = lti_ops.d_z0_3

        t_free_blk, t_free_next_k, t_m_free_h_k = compute_free_response_blas(
            t_air_hat=wm_state.t_air,
            t_mass_hat=wm_state.t_mass,
            t_wall_hat=wm_state.t_wall,
            d_struct=wm_state.d_struct,
            d_occ=wm_state.d_occ,
            rc=rc,
            geom=geom,
            comfort_active=exo.comfort_active,
            n_occ_tot_hat=exo.n_occ_tot_hat,
            t_out_eff=exo.t_out_eff,
            ops=lti_ops,
            block_sizes=self.block_sizes,
            d_struct_decay=self.cfg.d_struct_decay,
            d_occ_decay=self.cfg.d_occ_decay,
            z_full_prev=admm_state.z_full_prev,
            dq_bias_zone=res_act.delta_q_bias,
        )
        t_free_h_k = t_free_blk[:, -1].copy()

        t_comf_lo, t_comf_hi = exo.comfort_band_low, exo.comfort_band_high
        # Base window endpoints before CC-ARC cushions
        base_comf_lo = exo.next_comfort_low - self.cfg.delta_pad_k
        base_comf_hi = exo.next_comfort_high + self.cfg.delta_pad_k
        # All horizon blocks are contiguous.  Aggregate them in C rather than
        # re-entering NumPy once per block on every MPC solve.
        c_heat_blk = np.add.reduceat(exo.c_heat_per_w, self.b_starts) / self._block_lengths
        c_cool_blk = np.add.reduceat(exo.c_cool_per_w, self.b_starts) / self._block_lengths
        n_occ_blk = np.add.reduceat(exo.n_occ_tot_hat, self.b_starts) / self._block_lengths
        comfort_active_blk = np.add.reduceat(
            exo.comfort_active.astype(np.int32), self.b_starts
        ) > 0
        l_occ = np.maximum.reduceat(t_comf_lo, self.b_starts)
        u_occ = np.minimum.reduceat(t_comf_hi, self.b_starts)

        l_cc = base_comf_lo + exo.delta_pad_lo
        u_cc = base_comf_hi - exo.delta_pad_hi
        bad_cc = l_cc > u_cc
        mid_cc = 0.5 * (l_cc + u_cc)
        l_cc = np.where(bad_cc, mid_cc, l_cc)
        u_cc = np.where(bad_cc, mid_cc, u_cc)
        occupied_blk = (~comfort_active_blk) & (n_occ_blk > 0.0)
        l_blocks = np.where(
            comfort_active_blk[None, :], l_cc,
            np.where(occupied_blk[None, :], l_occ[None, :], l_reach_blk),
        )
        u_lim_blocks = np.where(
            comfort_active_blk[None, :], u_cc,
            np.where(occupied_blk[None, :], u_occ[None, :], u_reach_blk),
        )

        u_max_w = np.minimum(
            60000.0,
            2414.4 * np.maximum(VAV_MAX_DISCHARGE_K - wm_state.t_air, 8.0),
        )
        u_min_w = -np.minimum(
            60000.0,
            2414.4 * np.maximum(wm_state.t_air - min(285.0, float(dec.t_out_mean_k)), 8.0),
        )
        u_tilde_min = (s_scale * u_min_w)[:, None]
        u_tilde_max = (s_scale * u_max_w)[:, None]

        if (
            admm_state.u_tilde is not None
            and admm_state.z_traj is not None
            and admm_state.u_tilde.shape == (v_zones, b_cnt)
        ):
            w_i = self._interp_w
            u_tilde_init = (1.0 - w_i) * admm_state.u_tilde[:, self._interp_lo] + w_i * admm_state.u_tilde[:, self._interp_hi]
            z_init = (1.0 - w_i) * admm_state.z_traj[:, self._interp_lo] + w_i * admm_state.z_traj[:, self._interp_hi]
            u_tilde_cur = np.clip(u_tilde_init, u_tilde_min, u_tilde_max)
            z_traj_cur = z_init
            nu_u = 0.5 * admm_state.nu_u if admm_state.nu_u is not None else np.zeros((v_zones, b_cnt))
            nu_z = 0.5 * admm_state.nu_z if admm_state.nu_z is not None else np.zeros((v_zones, b_cnt))
        else:
            u_tilde_cur = np.zeros((v_zones, b_cnt), dtype=np.float64)
            z_traj_cur = t_free_blk.copy()
            nu_u = np.zeros((v_zones, b_cnt), dtype=np.float64)
            nu_z = np.zeros((v_zones, b_cnt), dtype=np.float64)

        # Risk weights: RL-prioritized comfort vs Night Reachable Set soft barrier
        d_init = np.maximum(0.0, np.maximum(l_blocks - z_traj_cur, z_traj_cur - u_lim_blocks))
        base_w = 0.6 / float(v_zones)
        safety_w = (float(self.cfg.night_safety_w) / float(v_zones)) * (1.0 + float(res_act.kappa_night_mult))
        active_or_occupied = comfort_active_blk | (n_occ_blk > 0.0)
        act_b = np.minimum(
            1.0,
            np.maximum(n_occ_blk, np.where(comfort_active_blk, 0.5, 0.0)) / 0.5,
        )
        tail_scale = np.minimum(1.0, 1.0 / np.maximum(1.0, n_occ_blk))
        active_weight = act_b[None, :] * base_w * res_act.m_prio[:, None] * (
            1.0 + self.cfg.eta_risk * tail_scale[None, :] * (d_init > 2.5)
        )
        outside_reach = (
            (t_free_blk < l_reach_blk) | (t_free_blk > u_reach_blk)
            | (z_traj_cur < l_reach_blk) | (z_traj_cur > u_reach_blk)
        )
        w_risk_blocks = np.where(
            active_or_occupied[None, :], active_weight,
            np.where(outside_reach, safety_w, 0.0),
        )

        if exo.steps_to_next_comfort <= 108 and not comfort_active_blk[-1]:
            ramp = max(0.0, 1.0 - max(0, exo.steps_to_next_comfort - 84) / 24.0)
            gamma_term = ramp * base_w * 6.0
        else:
            gamma_term = 0.0

        m_b = self._block_lengths[None, :]
        empc_scale = 1.0 + float(res_act.alpha_empc_mult)
        c_heat_tilde = m_b * empc_scale * c_heat_blk[None, :] / s_scale[:, None]
        c_cool_tilde = m_b * empc_scale * c_cool_blk[None, :] / s_scale[:, None]
        eps_u_tilde = (1e-8 / (float(v_zones) * (s_scale * s_scale)))[:, None]
        alpha_comf = m_b * w_risk_blocks
        rho_admm = float(self.cfg.admm_rho0) / float(v_zones)
        alpha_relax = float(self.cfg.admm_alpha)

        # Sherman-Morrison Rank-1 coupling for 0.5 * gamma_m * (T_{m,H} - T_{m,ref})^2 in x-update
        s_m_tilde = lti_ops.s_m_end / s_scale[:, None]  # (V, B)
        gamma_m_tilde = np.maximum(term_val.gamma_m, 0.0) / max(rho_admm, 1e-12)
        if np.any(gamma_m_tilde > 0.0):
            u_sm = np.matmul(m_inv_0, s_m_tilde[:, :, None])[:, :, 0]  # (V, B)
            s_dot_u = np.einsum("vb,vb->v", s_m_tilde, u_sm)
            sm_coeff = gamma_m_tilde / np.maximum(1.0 + gamma_m_tilde * s_dot_u, 1e-12)
            m_inv_eff = m_inv_0 - sm_coeff[:, None, None] * (u_sm[:, :, None] * u_sm[:, None, :])
            r_m_rhs = (gamma_m_tilde * (term_val.t_m_ref - t_m_free_h_k))[:, None] * s_m_tilde
        else:
            m_inv_eff = m_inv_0
            r_m_rhs = None

        # Precompute branch-free KKT lookup tables for block b = B - 1 outside ADMM loop
        base_g_last, inv_d_last, shift_last = precompute_kkt_prox_8segment(
            alpha_comf=alpha_comf[:, -1],
            l_bound=l_blocks[:, -1],
            u_bound=u_lim_blocks[:, -1],
            rho_admm=rho_admm,
            gamma_pos=term_val.gamma_pos,
            gamma_neg=term_val.gamma_neg,
            beta_air=term_val.beta,
            t_ref=term_val.t_ref,
            gamma_term=gamma_term,
            l_next=np.maximum(exo.next_comfort_low, l_blocks[:, -1]),
            u_next=np.minimum(exo.next_comfort_high, u_lim_blocks[:, -1]),
            huber_delta_k=self.cfg.huber_delta_k,
            w_ref=5.0,
        )
        s_tilde_t = np.ascontiguousarray(s_tilde.swapaxes(1, 2))
        row_idx = np.arange(v_zones)
        inv_u_denom = 1.0 / np.maximum(rho_admm + eps_u_tilde, 1e-12)
        alpha_in = alpha_comf[:, :-1]
        l_in = l_blocks[:, :-1]
        u_in = u_lim_blocks[:, :-1]
        h_d = float(self.cfg.huber_delta_k)
        w_r = 5.0
        rho_safe = max(rho_admm, 1e-12)
        inv_rw_in = alpha_in / (rho_safe * w_r)
        d1_in = h_d + inv_rw_in
        d2_in = w_r + inv_rw_in
        b2_scale_in = rho_admm / np.maximum(rho_admm + alpha_in / (w_r * h_d), 1e-12)
        inv_b4_in = 1.0 / np.maximum(rho_admm + 2.0 * alpha_in / (w_r * w_r), 1e-12)
        a_div_w_in = alpha_in / w_r
        one_m_relax = 1.0 - alpha_relax

        for _ in range(self.cfg.admm_iters):
            rhs = (u_tilde_cur - nu_u) + np.matmul(s_tilde_t, (z_traj_cur - t_free_blk - nu_z)[:, :, None])[:, :, 0]
            if r_m_rhs is not None:
                rhs += r_m_rhs
            x = np.matmul(m_inv_eff, rhs[:, :, None])[:, :, 0]
            y_lin = t_free_blk + np.matmul(s_tilde, x[:, :, None])[:, :, 0]

            x_hat = alpha_relax * x + one_m_relax * u_tilde_cur
            y_hat = alpha_relax * y_lin + one_m_relax * z_traj_cur

            u_tilde_cur = _prox_u_box(
                x_hat + nu_u,
                c_heat_tilde,
                c_cool_tilde,
                rho_admm,
                inv_u_denom,
                u_tilde_min,
                u_tilde_max,
            )

            v_z = y_hat + nu_z
            if b_cnt > 1:
                v_in = v_z[:, :-1]
                d_v = np.maximum(0.0, np.maximum(l_in - v_in, v_in - u_in))
                b2 = b2_scale_in * d_v
                b3 = d_v - inv_rw_in
                b4 = w_r + (rho_admm * (d_v - w_r) - a_div_w_in) * inv_b4_in
                d_star = np.where(d_v <= 0.0, 0.0, np.where(d_v <= d1_in, b2, np.where(d_v <= d2_in, b3, b4)))
                z_traj_cur[:, :-1] = np.where(v_in < l_in, l_in - d_star, np.where(v_in > u_in, u_in + d_star, v_in))

            rv = rho_admm * v_z[:, -1]
            m_star = np.sum(base_g_last <= rv[:, None], axis=1)
            z_traj_cur[:, -1] = rv * inv_d_last[row_idx, m_star] + shift_last[row_idx, m_star]

            nu_u += x_hat - u_tilde_cur
            nu_z += y_hat - z_traj_cur

        u_blocks_w = u_tilde_cur / s_scale[:, None]
        q_hvac_target_w = u_blocks_w[:, 0].copy()
        tau_eff = float(np.clip(self.cfg.tau_smooth + float(res_act.tau_smooth_delta), 0.50, 0.99))
        mpc_target = t_free_next_k + q_hvac_target_w / np.maximum(d_z0, 1e-6)
        t_aim_next_k = np.where(
            np.abs(q_hvac_target_w) <= 1e-6,
            t_free_next_k,
            wm_state.t_air + tau_eff * (mpc_target - wm_state.t_air),
        )
        t_aim_next_k = np.clip(t_aim_next_k, 260.0, 330.0)

        u_step_w = np.repeat(u_blocks_w, self.block_sizes, axis=1)
        q_heat_fut = np.maximum(0.0, u_step_w)
        q_heat_fut_total_w = np.sum(q_heat_fut, axis=0)
        q_heat_fut_peak_w = np.max(q_heat_fut, axis=0)

        admm_state.u_tilde = u_tilde_cur.copy()
        admm_state.z_traj = z_traj_cur.copy()
        admm_state.nu_u = nu_u.copy()
        admm_state.nu_z = nu_z.copy()
        admm_state.z_full_prev = np.repeat(z_traj_cur, self.block_sizes, axis=1)

        return MPCPlan3Node(
            q_hvac_target_w=q_hvac_target_w,
            t_aim_next_k=t_aim_next_k,
            t_free_next_k=t_free_next_k,
            t_free_h_k=t_free_h_k,
            t_m_free_h_k=t_m_free_h_k,
            d_z0_stiffness=d_z0,
            u_blocks_w=u_blocks_w,
            z_blocks_k=z_traj_cur.copy(),
            w_risk_blocks=w_risk_blocks,
            l_blocks=l_blocks,
            u_lim_blocks=u_lim_blocks,
            q_heat_fut_total_w=q_heat_fut_total_w,
            q_heat_fut_peak_w=q_heat_fut_peak_w,
        )
