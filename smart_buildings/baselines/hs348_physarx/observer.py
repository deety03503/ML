"""Layer 2: Split Dual Per-Zone Causal Observer (Ref-RLS + Gated Storage-ARX-RLS).

Preserves the exact split-observer design of `hot-storage348`
(`StorageObserverOnlyPolicy` + `CausalIdentifiedReservePolicy`):
  - Model A (Reference 6-feature bounded RLS): used for stable control inversion,
    free drift, comfort margin reserve, and non-gated delay compensation.
    Upgraded with floor-plan neighbor coupling `W_nbr @ T` and a covariance
    L-infinity norm cap (`ref_cov_norm_cap`) to prevent windup during idle stretches.
  - Model B (Storage-ARX 6-feature bounded RLS): captures 2nd-order slab thermal
    inertia via `(delta_{t-1}, Q_{t-1})`. Gated per zone strictly for 1-step delayed
    temperature reconstruction (Smith Predictor) and Layer 4 morning slab guards.
  - Replaces `hot-storage348`'s shadow policy + per-step `copy.deepcopy(history)`
    with flat, BLAS-backed batched RLS updates.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .types import (
    GeometryPriors,
    HistoryEntry,
    HS348PhysARXConfig,
    IndexMaps,
    ObserverState,
)

_REF_COV_DIAG = np.array([0.12, 0.20, 0.15, 0.15, 0.16, 0.80], dtype=np.float64)
_ARX_COV_DIAG = np.array([0.12, 0.20, 0.15, 0.30, 0.16, 0.80], dtype=np.float64)
_REF_UPPER_BASE = np.array([2.0, 5.0, 2.0, 2.0, 2.0, 1.0], dtype=np.float64)
_ARX_UPPER_BASE = np.array([2.0, 10.0, 0.99, 0.0, 2.0, 1.0], dtype=np.float64)


def init_observer_state(
    idx: IndexMaps,
    geom: GeometryPriors,
    cfg: HS348PhysARXConfig,
) -> ObserverState:
    """Initialize Model A (Reference) and Model B (Storage-ARX) per-zone RLS state."""
    n = idx.V
    alpha = cfg.response_scale
    g0 = geom.initial_gain

    ref_theta = np.zeros((n, 6), dtype=np.float64)
    ref_theta[:, 0] = alpha * g0 * geom.zone_area * 2.0e-3
    ref_theta[:, 1] = alpha * g0 * geom.zone_ua_ext * 20.0e-3
    ref_theta[:, 2] = 0.18
    ref_theta[:, 3] = 0.08
    ref_theta[:, 4] = alpha * g0 * geom.zone_area * 8.0e-3
    ref_theta[:, 5] = alpha * g0
    ref_prior = ref_theta[:, 5].copy()
    ref_cov = np.broadcast_to(np.diag(_REF_COV_DIAG), (n, 6, 6)).copy()

    ref_lower = np.zeros((n, 6), dtype=np.float64)
    ref_lower[:, 0] = -2.0
    ref_lower[:, 5] = cfg.ref_gain_min_ratio * ref_prior
    ref_upper = np.broadcast_to(_REF_UPPER_BASE, (n, 6)).copy()
    ref_upper[:, 1] = cfg.ref_ua_upper_bound
    ref_upper[:, 5] = cfg.ref_gain_max_ratio * ref_prior

    arx_gain = ref_theta[:, 5] * 1.1
    ret = cfg.initial_storage_retention
    arx_theta = np.empty((n, 6), dtype=np.float64)
    arx_theta[:, 0] = ref_theta[:, 0]
    arx_theta[:, 1] = ref_theta[:, 1]
    arx_theta[:, 2] = ret
    arx_theta[:, 3] = -ret * arx_gain
    arx_theta[:, 4] = ref_theta[:, 4]
    arx_theta[:, 5] = arx_gain
    arx_prior = arx_gain.copy()
    arx_cov = np.broadcast_to(np.diag(_ARX_COV_DIAG), (n, 6, 6)).copy()

    arx_lower = np.zeros((n, 6), dtype=np.float64)
    arx_lower[:, 0] = -2.0
    arx_lower[:, 3] = -4.0
    arx_lower[:, 5] = 0.25 * arx_prior
    arx_upper = np.broadcast_to(_ARX_UPPER_BASE, (n, 6)).copy()
    arx_upper[:, 5] = cfg.max_arx_response_ratio * arx_prior

    return ObserverState(
        ref_theta=ref_theta,
        ref_cov=ref_cov,
        ref_prior=ref_prior,
        ref_lower=ref_lower,
        ref_upper=ref_upper,
        ref_residual=np.zeros(n, dtype=np.float64),
        ref_prefit_error=np.full(n, 0.08, dtype=np.float64),
        arx_theta=arx_theta,
        arx_cov=arx_cov,
        arx_prior=arx_prior,
        arx_lower=arx_lower,
        arx_upper=arx_upper,
        arx_residual=np.zeros(n, dtype=np.float64),
        arx_prefit_error=np.full(n, 0.08, dtype=np.float64),
        arx_observed=None,
        arx_previous_delta=np.zeros(n, dtype=np.float64),
        arx_current_delta=np.zeros(n, dtype=np.float64),
        storage_gate=np.zeros(n, dtype=bool),
        slow_temperature=None,
        previous_observed=None,
        history=deque(maxlen=3),
    )


def _neighbor_temperature(
    temperature: np.ndarray,
    idx: IndexMaps,
    geom: GeometryPriors,
) -> np.ndarray:
    """Physical floor-plan neighbor temperature (falls back to AHU group area mean)."""
    if geom.w_nbr is not None:
        return geom.w_nbr @ temperature

    group_means = temperature.copy()
    for grp, weights in zip(idx.groups, geom.group_area_weights):
        if grp.size:
            group_means[grp] = float(np.dot(temperature[grp], weights))
    return group_means


def _ref_features(
    temperature: np.ndarray,
    outside: np.ndarray,
    mode: bool,
    slow: np.ndarray,
    idx: IndexMaps,
    geom: GeometryPriors,
) -> np.ndarray:
    """Build Model A 5-feature free-drift regressor matrix of shape (V, 5)."""
    nbr_temp = _neighbor_temperature(temperature, idx, geom)
    features = np.empty((idx.V, 5), dtype=np.float64)
    features[:, 0] = 1.0
    features[:, 1] = np.clip((outside - temperature) * 0.05, -5.0, 5.0)
    features[:, 2] = np.clip((slow - temperature) * 0.2, -5.0, 5.0)
    features[:, 3] = np.clip((nbr_temp - temperature) * 0.2, -5.0, 5.0)
    features[:, 4] = 1.0 if mode else 0.0
    return features


def _arx_features(
    temperature: np.ndarray,
    outside: np.ndarray,
    mode: bool,
    previous_delta: np.ndarray,
    previous_power: np.ndarray,
) -> np.ndarray:
    """Build Model B 5-feature Storage-ARX regressor matrix of shape (V, 5)."""
    features = np.empty((temperature.shape[0], 5), dtype=np.float64)
    features[:, 0] = 1.0
    features[:, 1] = np.clip((outside - temperature) * 0.05, -5.0, 5.0)
    features[:, 2] = np.clip(previous_delta, -8.0, 8.0)
    features[:, 3] = np.clip(previous_power * 1.0e-3, -100.0, 100.0)
    features[:, 4] = 1.0 if mode else 0.0
    return features


def _cap_covariance_linf(covariance: np.ndarray, cap: float) -> np.ndarray:
    """Softly scale per-zone covariance matrices whose L-infinity norm exceeds `cap`."""
    if cap <= 0.0:
        return covariance
    magnitude = np.max(np.sum(np.abs(covariance), axis=2), axis=1)
    if not bool(np.any(magnitude > cap)):
        return covariance
    scale = np.minimum(1.0, cap / np.maximum(magnitude, 1.0e-12))
    return covariance * scale[:, None, None]


def _bounded_rls(
    theta: np.ndarray,
    covariance: np.ndarray,
    x: np.ndarray,
    target: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    forgetting: float,
    cov_norm_cap: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """BLAS-backed per-zone bounded RLS with exponential forgetting and norm guard."""
    cov = _cap_covariance_linf(covariance, cov_norm_cap)
    px = (cov @ x[..., None])[..., 0]
    denom = forgetting + np.sum(x * px, axis=1)
    gain = px / np.maximum(denom[:, None], 1.0e-9)
    innovation = np.clip(target - np.sum(theta * x, axis=1), -2.0, 2.0)
    fitted = np.clip(theta + gain * innovation[:, None], lower, upper)
    updated = (cov - gain[:, :, None] * px[:, None, :]) * (1.0 / forgetting)
    updated = 0.5 * (updated + np.swapaxes(updated, 1, 2))
    return fitted, updated


def storage_temperature_step(
    temperature: np.ndarray,
    previous_delta: np.ndarray,
    previous_conductance: np.ndarray,
    previous_supply: np.ndarray,
    previous_reheat: np.ndarray,
    conductance: np.ndarray,
    supply: np.ndarray,
    reheat: np.ndarray,
    outside: np.ndarray | float,
    mode: bool | float,
    arx_theta: np.ndarray,
    arx_residual: np.ndarray,
) -> np.ndarray:
    """Vectorized implicit 1-step temperature forecast under Model B (Storage-ARX)."""
    temp = np.asarray(temperature, dtype=np.float64)
    theta = np.asarray(arx_theta, dtype=np.float64)
    previous_power = previous_conductance * (previous_supply - temp) + previous_reheat
    lin = (
        theta[..., 0]
        + theta[..., 1] * np.clip((outside - temp) * 0.05, -5.0, 5.0)
        + theta[..., 2] * np.clip(previous_delta, -8.0, 8.0)
        + theta[..., 3] * np.clip(previous_power * 1.0e-3, -100.0, 100.0)
        + (theta[..., 4] * float(mode) if mode else 0.0)
    )
    multiplier = 1.0 + theta[..., 1] * 0.05
    drift = np.clip((lin + arx_residual) / multiplier, -5.0, 5.0)
    gain = theta[..., 5] / (1000.0 * multiplier)
    return (temp + drift + gain * (conductance * supply + reheat)) / (1.0 + gain * conductance)


def learn_dual_observer(
    state: ObserverState,
    observed: np.ndarray,
    step_count: int,
    idx: IndexMaps,
    geom: GeometryPriors,
    cfg: HS348PhysARXConfig,
) -> None:
    """Causally score prior forecasts, then update Model A & B RLS, residuals, and gate."""
    if state.slow_temperature is None:
        state.slow_temperature = observed.copy()

    old = state.previous_observed
    current_delta = np.zeros(idx.V, dtype=np.float64) if old is None else (observed - old)

    # Simulator carries 1-step observation delay: obs(t) reflects history[-2]
    if old is not None and len(state.history) >= 2:
        applied = state.history[-2]
        previous = state.history[-3] if len(state.history) >= 3 else None
        power = (applied.conductance * (applied.supply - observed) + applied.reheat) * 1.0e-3
        applied_heat_term = applied.conductance * applied.supply + applied.reheat
        rate = float(cfg.disturbance_rate)
        one_m_rate = 1.0 - rate
        forgetting = float(cfg.forgetting_factor)

        # ------------------------------------------------------------------
        # Model A (Reference): causal pre-fit error -> bounded RLS -> residual
        # ------------------------------------------------------------------
        ref_feat = _ref_features(old, applied.outside, applied.mode, applied.slow, idx, geom)
        ref_drift_pre = np.sum(state.ref_theta[:, :5] * ref_feat, axis=1) + state.ref_residual
        ref_gain_pre = state.ref_theta[:, 5] * 1.0e-3
        ref_pred_pre = (old + ref_drift_pre + ref_gain_pre * applied_heat_term) / (
            1.0 + ref_gain_pre * applied.conductance
        )
        ref_diff = observed - ref_pred_pre
        ref_err = np.where(np.isfinite(ref_diff), np.minimum(np.abs(ref_diff), 2.0), 2.0)
        # Preserve active-mode error memory overnight/weekends while capturing upward shocks
        if applied.mode:
            state.ref_prefit_error = 0.94 * state.ref_prefit_error + 0.06 * ref_err
        else:
            active_err_mask = (applied.conductance > 1.0e-6) | (ref_err > state.ref_prefit_error)
            if bool(np.any(active_err_mask)):
                updated_ref_err = 0.94 * state.ref_prefit_error + 0.06 * ref_err
                state.ref_prefit_error = np.where(
                    active_err_mask, updated_ref_err, state.ref_prefit_error
                )

        x_ref = np.empty((idx.V, 6), dtype=np.float64)
        x_ref[:, :5] = ref_feat
        x_ref[:, 5] = power
        delta_finite = np.isfinite(current_delta)
        abs_delta = np.abs(current_delta)
        valid_ref = np.all(np.isfinite(x_ref), axis=1) & delta_finite & (abs_delta <= 3.0)
        if bool(np.all(valid_ref)):
            state.ref_theta, state.ref_cov = _bounded_rls(
                state.ref_theta,
                state.ref_cov,
                x_ref,
                current_delta - state.ref_residual,
                state.ref_lower,
                state.ref_upper,
                forgetting,
                cfg.ref_cov_norm_cap,
            )
        elif bool(np.any(valid_ref)):
            fit_ref, cov_ref = _bounded_rls(
                state.ref_theta[valid_ref],
                state.ref_cov[valid_ref],
                x_ref[valid_ref],
                current_delta[valid_ref] - state.ref_residual[valid_ref],
                state.ref_lower[valid_ref],
                state.ref_upper[valid_ref],
                forgetting,
                cfg.ref_cov_norm_cap,
            )
            state.ref_theta[valid_ref] = fit_ref
            state.ref_cov[valid_ref] = cov_ref

        rem_ref = np.clip(current_delta - np.sum(state.ref_theta * x_ref, axis=1), -5.0, 5.0)
        rem_ref = np.where(np.isfinite(rem_ref), rem_ref, state.ref_residual)
        state.ref_residual = np.clip(one_m_rate * state.ref_residual + rate * rem_ref, -5.0, 5.0)

        # ------------------------------------------------------------------
        # Model B (Storage-ARX): causal pre-fit error -> bounded RLS -> residual
        # ------------------------------------------------------------------
        if previous is not None:
            previous_power = previous.conductance * (previous.supply - old) + previous.reheat
        else:
            previous_power = np.zeros(idx.V, dtype=np.float64)

        before_feat = _arx_features(
            old, applied.outside, applied.mode, state.arx_previous_delta, previous_power
        )
        raw = state.arx_theta
        multiplier = 1.0 + raw[:, 1] * 0.05
        arx_gain_pre = raw[:, 5] * 1.0e-3
        arx_drift_pre = np.sum(raw[:, :5] * before_feat, axis=1) + state.arx_residual
        arx_pred_pre = (multiplier * old + arx_drift_pre + arx_gain_pre * applied_heat_term) / (
            multiplier + arx_gain_pre * applied.conductance
        )
        arx_diff = observed - arx_pred_pre
        arx_err = np.where(np.isfinite(arx_diff), np.minimum(np.abs(arx_diff), 2.0), 2.0)
        state.arx_prefit_error = 0.94 * state.arx_prefit_error + 0.06 * arx_err

        # Endpoint regressor: reuse cols 0, 2, 3, 4; update col 1 from old -> observed
        x_arx = np.empty((idx.V, 6), dtype=np.float64)
        x_arx[:, :5] = before_feat
        x_arx[:, 1] = np.clip((applied.outside - observed) * 0.05, -5.0, 5.0)
        x_arx[:, 5] = power
        valid_arx = np.all(np.isfinite(x_arx), axis=1) & delta_finite & (abs_delta <= 8.0)
        all_arx = bool(np.all(valid_arx))
        if all_arx or bool(np.any(valid_arx)):
            if all_arx:
                proposed, updated_cov = _bounded_rls(
                    raw,
                    state.arx_cov,
                    x_arx,
                    current_delta - state.arx_residual,
                    state.arx_lower,
                    state.arx_upper,
                    forgetting,
                    cfg.arx_cov_norm_cap,
                )
                proposed[:, 3] = np.maximum(proposed[:, 3], -0.99 * proposed[:, 5])
                state.arx_theta = proposed
                state.arx_cov = updated_cov
                finite_err = np.isfinite(arx_diff)
                if bool(np.any(finite_err)):
                    state.arx_error_sum += float(np.sum(np.abs(arx_diff[finite_err])))
                    state.arx_error_count += int(np.count_nonzero(finite_err))
            else:
                proposed, updated_cov = _bounded_rls(
                    raw[valid_arx],
                    state.arx_cov[valid_arx],
                    x_arx[valid_arx],
                    current_delta[valid_arx] - state.arx_residual[valid_arx],
                    state.arx_lower[valid_arx],
                    state.arx_upper[valid_arx],
                    forgetting,
                    cfg.arx_cov_norm_cap,
                )
                proposed[:, 3] = np.maximum(proposed[:, 3], -0.99 * proposed[:, 5])
                state.arx_theta[valid_arx] = proposed
                state.arx_cov[valid_arx] = updated_cov
                sub_diff = arx_diff[valid_arx]
                finite_err = np.isfinite(sub_diff)
                if bool(np.any(finite_err)):
                    state.arx_error_sum += float(np.sum(np.abs(sub_diff[finite_err])))
                    state.arx_error_count += int(np.count_nonzero(finite_err))
            state.arx_updates += 1

        rem_arx = np.clip(current_delta - np.sum(state.arx_theta * x_arx, axis=1), -5.0, 5.0)
        rem_arx = np.where(np.isfinite(rem_arx), rem_arx, state.arx_residual)
        state.arx_residual = np.clip(one_m_rate * state.arx_residual + rate * rem_arx, -5.0, 5.0)

    state.arx_observed = observed.copy()
    state.arx_previous_delta = current_delta.copy()
    state.arx_current_delta = current_delta.copy()

    # Selective per-zone storage gate (hot-storage348 GatedStorageARXPolicy law)
    if step_count < cfg.min_gate_steps:
        state.storage_gate.fill(False)
        return

    raw_response = state.arx_theta[:, 5] / (1.0 + state.arx_theta[:, 1] * 0.05)
    ref_response = state.ref_theta[:, 5]
    valid_gate = (
        np.isfinite(raw_response)
        & (raw_response > 0.01)
        & np.isfinite(state.arx_prefit_error)
        & np.isfinite(state.ref_prefit_error)
        & (state.ref_prefit_error > cfg.gate_min_ref_error_k)
    )
    ratio = raw_response / np.maximum(ref_response, 0.01)
    state.storage_gate = (
        valid_gate
        & (state.arx_prefit_error < cfg.storage_error_ratio * state.ref_prefit_error)
        & (ratio >= cfg.gate_min_ratio)
        & (ratio <= cfg.gate_max_ratio)
    )
    n_gated = int(np.count_nonzero(state.storage_gate))
    if n_gated:
        state.gated_zone_steps += n_gated
        state.storage_ref_ratio_sum += float(
            np.sum(
                state.arx_prefit_error[state.storage_gate]
                / state.ref_prefit_error[state.storage_gate]
            )
        )


def compute_reference_free_drift(
    state: ObserverState,
    temperature: np.ndarray,
    outside: np.ndarray,
    mode: bool,
    idx: IndexMaps,
    geom: GeometryPriors,
) -> np.ndarray:
    """Predict 1-step free drift using Model A (Reference) for stable controller inversion."""
    slow = state.slow_temperature if state.slow_temperature is not None else temperature
    nbr_temp = _neighbor_temperature(temperature, idx, geom)
    th = state.ref_theta
    lin = (
        th[:, 0]
        + th[:, 1] * np.clip((outside - temperature) * 0.05, -5.0, 5.0)
        + th[:, 2] * np.clip((slow - temperature) * 0.2, -5.0, 5.0)
        + th[:, 3] * np.clip((nbr_temp - temperature) * 0.2, -5.0, 5.0)
        + (th[:, 4] if mode else 0.0)
    )
    return np.clip(lin + state.ref_residual, -5.0, 5.0)


def reconstruct_current_temperature(
    state: ObserverState,
    observed: np.ndarray,
    idx: IndexMaps,
    geom: GeometryPriors,
) -> np.ndarray:
    """1-step Smith Predictor reconstructing T_hat(t) from delayed T_obs(t-1)."""
    if not state.history:
        return observed.copy()

    last = state.history[-1]
    ref_drift = compute_reference_free_drift(state, observed, last.outside, last.mode, idx, geom)
    ref_gain = state.ref_theta[:, 5] * 1.0e-3
    t_est = (
        observed + ref_drift + ref_gain * (last.conductance * last.supply + last.reheat)
    ) / (1.0 + ref_gain * last.conductance)

    gate = state.storage_gate
    if state.arx_observed is not None and bool(np.any(gate)):
        prev = state.history[-2] if len(state.history) >= 2 else None
        if prev is not None:
            prev_g = prev.conductance[gate]
            prev_sup = prev.supply[gate]
            prev_h = prev.reheat[gate]
        else:
            n_g = int(np.count_nonzero(gate))
            prev_g = np.zeros(n_g, dtype=np.float64)
            prev_sup = observed[gate]
            prev_h = np.zeros(n_g, dtype=np.float64)
        t_arx = storage_temperature_step(
            observed[gate],
            state.arx_current_delta[gate],
            prev_g,
            prev_sup,
            prev_h,
            last.conductance[gate],
            last.supply[gate],
            last.reheat[gate],
            last.outside[gate],
            last.mode,
            state.arx_theta[gate],
            state.arx_residual[gate],
        )
        t_est[gate] = np.where(np.isfinite(t_arx), t_arx, t_est[gate])

    t_est = np.where(np.isfinite(t_est), t_est, observed)
    return np.clip(t_est, observed - 8.0, observed + 8.0)


def advance_observer_after_action(
    state: ObserverState,
    observed: np.ndarray,
    temperature: np.ndarray,
    entry: HistoryEntry,
    cfg: HS348PhysARXConfig,
) -> None:
    """Append executed physical HVAC history and advance slow thermal mass & previous obs."""
    state.history.append(entry)
    if state.slow_temperature is None:
        state.slow_temperature = observed.copy()
    state.slow_temperature += (temperature - state.slow_temperature) / max(cfg.slow_tau_steps, 1.0)
    state.previous_observed = observed.copy()
