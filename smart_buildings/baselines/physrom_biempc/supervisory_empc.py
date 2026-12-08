"""24-hour block-coordinate EMPC, switching-time search, and costates."""

from __future__ import annotations

import time

import numpy as np

from .estimator_id import _air_temperature
from .types import (
    BOILER_C_TANK_JK,
    BOILER_MAX_BURN_EXCESS_W,
    BOILER_UA_LOSS_WK,
    DT_SEC,
    OCC_SENSIBLE_HEAT_W,
    Q_INT_COMFORT_WM2,
    Q_INT_ECO_WM2,
    CostateBundle,
    DecodedObs,
    EstimatorState5Node,
    Forecast24hBundle,
    IndexMaps,
    LTIBlockOps24h,
    PhysROMConfig,
    PROMGeometry5State,
    SupervisoryWarmState,
    ZoneLTI5StateParams,
)


def _block_layout(cfg: PhysROMConfig) -> tuple[np.ndarray, np.ndarray]:
    sizes = np.asarray(cfg.block_sizes, dtype=np.int32)
    if sizes.size != 18 or int(sizes.sum()) != cfg.horizon_steps:
        raise ValueError("PhysROM 24-hour horizon requires 18 blocks summing to 288 steps")
    ends = np.cumsum(sizes)
    starts = np.concatenate(([0], ends[:-1]))
    return starts, ends


def _isolated_lti_matrices_batch(
    params: ZoneLTI5StateParams, geom: PROMGeometry5State
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    zones = geom.n_tot.size
    capacities_dt = (
        np.stack(
            [params.c_core, params.c_perim, params.c_mass, params.c_w1, params.c_w2],
            axis=1,
        )
        / DT_SEC
    )
    if zones == 0:
        empty55 = np.zeros((0, 5, 5), dtype=np.float64)
        empty5 = np.zeros((0, 5), dtype=np.float64)
        return empty55, empty5, empty5.copy(), empty5.copy(), empty5.copy(), empty55.copy()

    a_iso = np.zeros((zones, 5, 5), dtype=np.float64)
    a_iso[:, 0, 0] = capacities_dt[:, 0] + params.g_cp + params.g_m_core
    a_iso[:, 1, 1] = capacities_dt[:, 1] + params.g_cp + params.g_m_perim + params.g_p_w1
    a_iso[:, 2, 2] = capacities_dt[:, 2] + params.g_m_core + params.g_m_perim
    a_iso[:, 3, 3] = capacities_dt[:, 3] + params.g_p_w1 + params.g_w1_w2
    a_iso[:, 4, 4] = capacities_dt[:, 4] + params.g_w1_w2 + params.g_w2_amb

    a_iso[:, 0, 1] = a_iso[:, 1, 0] = -params.g_cp
    a_iso[:, 0, 2] = a_iso[:, 2, 0] = -params.g_m_core
    a_iso[:, 1, 2] = a_iso[:, 2, 1] = -params.g_m_perim
    a_iso[:, 1, 3] = a_iso[:, 3, 1] = -params.g_p_w1
    a_iso[:, 3, 4] = a_iso[:, 4, 3] = -params.g_w1_w2

    a_inv = np.linalg.inv(a_iso)
    m5 = a_inv * capacities_dt[:, None, :]

    b_u = np.zeros((zones, 5), dtype=np.float64)
    b_u[:, 0] = geom.alpha_diff_core
    b_u[:, 1] = 1.0 - geom.alpha_diff_core
    g_u_5 = np.einsum("vij,vj->vi", a_inv, b_u)

    c_obs = np.zeros((zones, 5), dtype=np.float64)
    c_obs[:, 0] = geom.frac_core
    c_obs[:, 1] = geom.frac_perim
    g_exo_5 = np.einsum("vij,vj->vi", a_inv, c_obs)

    g_out_5 = a_inv[:, :, 4] * params.g_w2_amb[:, None]
    row_drift = (np.sum(m5, axis=-1) + g_out_5) - 1.0
    m5[:, :, 0] -= row_drift
    return m5, g_u_5, g_exo_5, g_out_5, c_obs, a_inv


def _zone_step_matrices(
    zone: int, params: ZoneLTI5StateParams, geom: PROMGeometry5State
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m5, g_u_5, _, g_out_5, c_obs, _ = _isolated_lti_matrices_batch(params, geom)
    return m5[zone], g_u_5[zone], g_out_5[zone], c_obs[zone]


def refresh_lti_ops_24h(
    step_count: int,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    cfg: PhysROMConfig,
    ops: LTIBlockOps24h | None = None,
) -> LTIBlockOps24h:
    signature = np.concatenate(
        [
            params.c_core,
            params.c_perim,
            params.c_mass,
            params.g_cp,
            params.g_w2_amb,
        ]
    )
    if (
        ops is not None
        and step_count - ops.last_refresh_step < cfg.lti_refresh_interval
        and ops.last_theta is not None
        and ops.last_theta.shape == signature.shape
        and (
            signature.size == 0
            or np.max(np.abs(signature - ops.last_theta) / np.maximum(np.abs(ops.last_theta), 1.0))
            < 0.03
        )
    ):
        return ops

    starts, ends = _block_layout(cfg)
    zones = geom.n_tot.size
    blocks = starts.size
    horizon = int(cfg.horizon_steps)

    m5, g_u_5, g_exo_5, g_out_5, c_obs, _ = _isolated_lti_matrices_batch(params, geom)

    k_init = np.zeros((zones, blocks, 5), dtype=np.float64)
    k_q = np.zeros((zones, blocks, horizon), dtype=np.float64)
    k_exo = np.zeros((zones, blocks, horizon), dtype=np.float64)
    k_out = np.zeros((zones, blocks, horizon), dtype=np.float64)
    s_block = np.zeros((zones, blocks, blocks), dtype=np.float64)
    m0_inv = np.zeros((zones, blocks, blocks), dtype=np.float64)

    if zones > 0:
        h_powers = c_obs[:, None, :].copy()
        mat_pow = m5.copy()
        while h_powers.shape[1] < horizon + 1:
            need = (horizon + 1) - h_powers.shape[1]
            chunk = h_powers[:, :need, :] @ mat_pow
            h_powers = np.concatenate((h_powers, chunk), axis=1)
            if h_powers.shape[1] < horizon + 1:
                mat_pow = mat_pow @ mat_pow

        k_init = h_powers[:, ends, :].copy()
        g_stack = np.stack((g_u_5, g_exo_5, g_out_5), axis=2)
        impulses = h_powers[:, :horizon, :] @ g_stack
        impulse_q = impulses[:, :, 0]
        impulse_exo = impulses[:, :, 1]
        impulse_out = impulses[:, :, 2]

        for blk_idx, (start, end) in enumerate(zip(starts, ends)):
            k_q[:, blk_idx, :end] = impulse_q[:, :end][:, ::-1]
            k_exo[:, blk_idx, :end] = impulse_exo[:, :end][:, ::-1]
            k_out[:, blk_idx, :end] = impulse_out[:, :end][:, ::-1]

        for blk_idx, (start, end) in enumerate(zip(starts, ends)):
            s_block[:, :, blk_idx] = np.sum(k_q[:, :, start:end], axis=2)

        s_scale = np.maximum(s_block[:, 0, 0], 1.0e-8)
        s_tilde = s_block / s_scale[:, None, None]
        normal = np.eye(blocks, dtype=np.float64)[None, :, :] + (
            cfg.admm_rho_z / max(cfg.admm_rho_q, 1.0e-8)
        ) * (np.swapaxes(s_tilde, -1, -2) @ s_tilde)
        try:
            m0_inv = np.linalg.inv(normal)
        except np.linalg.LinAlgError:
            for zone in range(zones):
                m0_inv[zone] = np.linalg.pinv(normal[zone])

    return LTIBlockOps24h(
        K_init=k_init,
        K_q=k_q,
        K_exo=k_exo,
        K_out=k_out,
        S_blk=s_block,
        M_0_inv=m0_inv,
        M_5=m5,
        g_u_5=g_u_5,
        g_exo_5=g_exo_5,
        g_out_5=g_out_5,
        last_refresh_step=step_count,
        last_theta=signature,
    )


def _build_q_exo_24h(
    geom: PROMGeometry5State,
    fc: Forecast24hBundle,
    d_occ: np.ndarray | None = None,
    d_struct: np.ndarray | None = None,
) -> np.ndarray:
    zones = geom.n_tot.size
    horizon = fc.t_out_eff.size
    if zones == 0:
        return np.zeros((0, horizon), dtype=np.float64)
    d_occ_vec = np.zeros(zones, dtype=np.float64) if d_occ is None else d_occ
    d_struct_vec = np.zeros(zones, dtype=np.float64) if d_struct is None else d_struct
    q_int_24h = (
        np.where(fc.comfort_active[None, :], Q_INT_COMFORT_WM2, Q_INT_ECO_WM2)
        * geom.area_m2[:, None]
    )
    q_occ_24h = (
        OCC_SENSIBLE_HEAT_W * np.maximum(0.0, fc.n_occ_hat) / max(1, zones)
    )[None, :]
    occ_active = fc.comfort_active & (fc.n_occ_hat > 0.0)
    return (
        q_int_24h
        + q_occ_24h
        + d_occ_vec[:, None] * occ_active[None, :]
        + (d_struct_vec * geom.area_m2)[:, None]
    )


def compute_reachable_tube_5state(
    x_state: np.ndarray,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    dec: DecodedObs,
    fc: Forecast24hBundle,
    cfg: PhysROMConfig,
    d_occ: np.ndarray | None = None,
    d_struct: np.ndarray | None = None,
    ops: LTIBlockOps24h | None = None,
    q_exo_24h: np.ndarray | None = None,
    t_free_blocks: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    zones = geom.n_tot.size
    horizon = int(cfg.horizon_steps)
    if zones == 0:
        empty = np.zeros((0, horizon), dtype=np.float64)
        return empty, empty.copy(), empty.copy(), empty.copy()

    if ops is not None:
        m5 = ops.M_5
        g_u_5 = ops.g_u_5
        g_exo_5 = ops.g_exo_5
        g_out_5 = ops.g_out_5
        c_obs = np.zeros((zones, 5), dtype=np.float64)
        c_obs[:, 0] = geom.frac_core
        c_obs[:, 1] = geom.frac_perim
    else:
        m5, g_u_5, g_exo_5, g_out_5, c_obs, _ = _isolated_lti_matrices_batch(params, geom)

    if t_free_blocks is not None and t_free_blocks.shape[0] == zones:
        block_sizes = np.asarray(cfg.block_sizes, dtype=np.int32)
        free = np.repeat(t_free_blocks, block_sizes, axis=1)[:, :horizon]
    else:
        c_core_dt = np.maximum(params.c_core / DT_SEC, 1.0e-12)
        a_inv_col0 = m5[:, :, 0] / c_core_dt[:, None]

        if q_exo_24h is None:
            q_exo_24h = _build_q_exo_24h(geom, fc, d_occ, d_struct)

        g_int_zero = params.g_int.copy()
        np.fill_diagonal(g_int_zero, 0.0)
        row_sum_g_int = np.sum(g_int_zero, axis=1)

        free = np.empty((zones, horizon), dtype=np.float64)
        state = np.asarray(x_state, dtype=np.float64).copy()
        has_inter = zones > 1 and bool(np.any(row_sum_g_int > 0.0))
        forcing = (
            g_out_5[:, None, :] * fc.t_out_eff[None, :horizon, None]
            + g_exo_5[:, None, :] * q_exo_24h[:, :horizon, None]
        )

        for step in range(horizon):
            prev = state
            state = (m5 @ prev[..., None])[..., 0] + forcing[:, step, :]
            if has_inter:
                q_inter = (g_int_zero @ prev[:, 0]) - row_sum_g_int * prev[:, 0]
                state += a_inv_col0 * q_inter[:, None]
            free[:, step] = geom.frac_core * state[:, 0] + geom.frac_perim * state[:, 1]

    l_target = np.empty(horizon, dtype=np.float64)
    u_target = np.empty(horizon, dtype=np.float64)
    steps_to_comf = np.empty(horizon, dtype=np.float64)
    next_l = 289.0
    next_u = 298.0
    steps_rem = 144.0
    comfort_flags = fc.comfort_active[:horizon]
    band_low = fc.comfort_band_low[:horizon]
    band_high = fc.comfort_band_high[:horizon]
    for step in range(horizon - 1, -1, -1):
        if comfort_flags[step]:
            next_l = float(band_low[step])
            next_u = float(band_high[step])
            steps_rem = 0.0
        else:
            steps_rem += 1.0
        l_target[step] = next_l
        u_target[step] = next_u
        steps_to_comf[step] = steps_rem

    # 5-node cold-wall & thermal-mass aware net recovery rates (K/step)
    v_max_eff = (
        np.clip(dec.zone_max_flows, 0.2, 2.0)
        if dec.zone_max_flows.size == zones
        else np.full(zones, 2.0, dtype=np.float64)
    )
    g_max_eff = 1207.2 * v_max_eff
    d_z0 = (
        params.d_z0
        if params.d_z0 is not None and params.d_z0.size == zones
        else (params.c_core + params.c_perim) / DT_SEC
    )
    denom = np.maximum(d_z0 + g_max_eff, 1.0)
    g_m_tot = params.g_m_core + params.g_m_perim
    g_ext_eff = np.where(
        geom.has_ext_wall,
        1.0
        / (
            1.0 / np.maximum(params.g_p_w1, 1.0e-6)
            + 1.0 / np.maximum(params.g_w1_w2, 1.0e-6)
            + 1.0 / np.maximum(params.g_w2_amb, 1.0e-6)
        ),
        0.0,
    )
    t_mass_hat = x_state[:, 2]
    t_w1_hat = x_state[:, 3]

    return_temp = np.mean(free, axis=0)
    t_mix_min = np.minimum(0.70 * return_temp + 0.30 * fc.t_out_q10[:horizon], 305.0)
    # Boiler ramps at +2.5 K/step toward 350 K while AHUs stay OFF before arrival.
    t_w_avail = np.minimum(350.0, float(dec.t_water_k) + 2.5 * np.minimum(steps_to_comf, 16.0))
    t_dis_cap = np.minimum(np.maximum(t_w_avail, 305.0), 308.15)
    q_coil_cap_1d = 560.8058 * np.maximum(0.0, t_w_avail - t_mix_min)
    q_heat_cap_room = np.minimum(
        60000.0,
        np.minimum(
            g_max_eff[:, None] * np.maximum(0.0, t_dis_cap[None, :] - l_target[None, :]),
            q_coil_cap_1d[None, :],
        ),
    )
    q_sink_heat = (
        params.g_p_w1[:, None] * np.maximum(0.0, l_target[None, :] - t_w1_hat[:, None])
        + g_ext_eff[:, None] * np.maximum(0.0, l_target[None, :] - fc.t_out_q10[None, :horizon])
        + g_m_tot[:, None] * np.maximum(0.0, l_target[None, :] - t_mass_hat[:, None])
    )
    r_heat_max = np.clip(
        np.maximum(0.0, q_heat_cap_room - q_sink_heat) / denom[:, None],
        0.02,
        2.5,
    )

    t_sup_cool_cap = np.minimum(285.0, fc.t_out_q10[:horizon])
    q_cool_cap_room = np.minimum(
        60000.0,
        g_max_eff[:, None] * np.maximum(0.0, u_target[None, :] - t_sup_cool_cap[None, :]),
    )
    q_sink_cool = (
        params.g_p_w1[:, None] * np.maximum(0.0, t_w1_hat[:, None] - u_target[None, :])
        + g_ext_eff[:, None] * np.maximum(0.0, fc.t_out_q90[None, :horizon] - u_target[None, :])
        + g_m_tot[:, None] * np.maximum(0.0, t_mass_hat[:, None] - u_target[None, :])
    )
    r_cool_max = np.clip(
        np.maximum(0.0, q_cool_cap_room - q_sink_cool) / denom[:, None],
        0.02,
        2.5,
    )

    dt_heat = np.clip(12.0 * cfg.reachable_tube_alpha * r_heat_max, 0.24, 12.0)
    dt_cool = np.clip(12.0 * cfg.reachable_tube_alpha * r_cool_max, 0.24, 12.0)

    # Smooth funnel closing cleanly to [band_low, band_high] at occupancy start (no 1-hour jump).
    dk_steps = np.maximum(0.0, steps_to_comf - 1.0)[None, :]
    l_reach_unocc = np.clip(l_target[None, :] - cfg.reachable_tube_alpha * r_heat_max * dk_steps, 278.0, 305.0)
    u_reach_unocc = np.clip(u_target[None, :] + cfg.reachable_tube_alpha * r_cool_max * dk_steps, 278.0, 305.0)
    lower = np.where(comfort_flags[None, :], band_low[None, :], l_reach_unocc)
    upper = np.where(comfort_flags[None, :], band_high[None, :], u_reach_unocc)
    bad = lower > upper
    if bool(np.any(bad)):
        mid = 0.5 * (lower + upper)
        lower = np.where(bad, mid, lower)
        upper = np.where(bad, mid, upper)
    return dt_heat, dt_cool, lower, upper


def _huber_hinge_array(
    temp: np.ndarray, lower: np.ndarray, upper: np.ndarray, delta: float
) -> np.ndarray:
    deviation = np.maximum(0.0, np.maximum(lower - temp, temp - upper))
    return np.where(
        deviation <= delta,
        (deviation * deviation) / (10.0 * delta),
        np.where(
            deviation <= 5.0,
            deviation / 5.0 - delta / 10.0,
            1.0 + ((deviation - 5.0) / 5.0) ** 2,
        ),
    )


def _huber_hinge_value(temp: float, lower: float, upper: float, delta: float) -> float:
    if temp < lower:
        deviation = lower - temp
    elif temp > upper:
        deviation = temp - upper
    else:
        return 0.0
    if deviation <= delta:
        return deviation * deviation / (10.0 * delta)
    if deviation <= 5.0:
        return deviation / 5.0 - delta / 10.0
    return 1.0 + ((deviation - 5.0) / 5.0) ** 2


def _huber_hinge_derivatives_array(
    temp: np.ndarray, lower: np.ndarray, upper: np.ndarray, delta: float
) -> tuple[np.ndarray, np.ndarray]:
    cold = temp < lower
    hot = temp > upper
    outside = cold | hot
    deviation = np.where(cold, lower - temp, np.where(hot, temp - upper, 0.0))
    sign = np.where(cold, -1.0, np.where(hot, 1.0, 0.0))
    deriv = np.where(
        outside,
        np.where(
            deviation <= delta,
            sign * deviation / (5.0 * delta),
            np.where(
                deviation <= 5.0,
                sign / 5.0,
                sign * 2.0 * (deviation - 5.0) / 25.0,
            ),
        ),
        0.0,
    )
    curv = np.where(
        outside,
        np.where(
            deviation <= delta,
            1.0 / (5.0 * delta),
            np.where(deviation <= 5.0, 0.0, 2.0 / 25.0),
        ),
        0.0,
    )
    return deriv, curv


def _huber_hinge_derivatives(
    temp: float, lower: float, upper: float, delta: float
) -> tuple[float, float]:
    if temp < lower:
        deviation, sign = lower - temp, -1.0
    elif temp > upper:
        deviation, sign = temp - upper, 1.0
    else:
        return 0.0, 0.0
    if deviation <= delta:
        return sign * deviation / (5.0 * delta), 1.0 / (5.0 * delta)
    if deviation <= 5.0:
        return sign / 5.0, 0.0
    return sign * 2.0 * (deviation - 5.0) / 25.0, 2.0 / 25.0


def prox_z_7segment_kkt(
    v: np.ndarray,
    alpha_comf: np.ndarray,
    l_bound: np.ndarray,
    u_bound: np.ndarray,
    rho: float,
    huber_delta_k: float = 0.04,
    w_ref: float = 5.0,
) -> np.ndarray:
    del w_ref
    values, weights, lower_raw, upper_raw = np.broadcast_arrays(
        np.asarray(v, dtype=np.float64),
        np.asarray(alpha_comf, dtype=np.float64),
        np.asarray(l_bound, dtype=np.float64),
        np.asarray(u_bound, dtype=np.float64),
    )
    if values.size == 0:
        return values.copy()

    alpha = np.maximum(weights, 0.0)
    rho_val = max(float(rho), 1.0e-8)
    delta = min(max(float(huber_delta_k), 1.0e-8), 5.0)

    low = np.minimum(lower_raw, upper_raw)
    high = np.maximum(lower_raw, upper_raw)

    # Exact symmetric 2D closed-form proximal operator (zero 13-candidate 3D tensor).
    below = values < low
    above = values > high
    d_v = np.where(below, low - values, np.where(above, values - high, 0.0))

    shift = alpha * (0.2 / rho_val)
    d_hub = (rho_val * d_v) / (rho_val + alpha / (5.0 * delta))
    d_lin = d_v - shift
    d_in = np.where(
        d_v <= 0.0,
        0.0,
        np.where(
            d_v <= delta + shift,
            d_hub,
            np.where(d_v <= 5.0 + shift, d_lin, 5.0),
        ),
    )

    if bool(np.any(d_v > 5.0)):
        d_out = 5.0 + (rho_val * np.maximum(d_v - 5.0, 0.0)) / (rho_val + 0.08 * alpha)
        s_in = np.where(
            d_in <= delta,
            (d_in * d_in) / (10.0 * delta),
            0.2 * d_in - 0.1 * delta,
        )
        diff_in = d_in - d_v
        obj_in = (0.5 * rho_val) * (diff_in * diff_in) + alpha * s_in
        ex_out = d_out - 5.0
        diff_out = d_out - d_v
        obj_out = (0.5 * rho_val) * (diff_out * diff_out) + alpha * (
            1.0 + 0.04 * (ex_out * ex_out)
        )
        d_star = np.where((d_v > 5.0) & (obj_out < obj_in), d_out, d_in)
    else:
        d_star = d_in

    return np.where(below, low - d_star, np.where(above, high + d_star, values))


def _block_forecast(fc: Forecast24hBundle, ends: np.ndarray) -> dict[str, np.ndarray]:
    last_steps = np.maximum(ends - 1, 0)
    if ends.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {
            "tout": empty,
            "sigma": empty.copy(),
            "comfort": np.zeros(0, dtype=bool),
            "low": empty.copy(),
            "high": empty.copy(),
            "occ": empty.copy(),
            "lambda_elec": empty.copy(),
            "lambda_gas": empty.copy(),
        }
    starts = np.concatenate(([0], ends[:-1]))
    valid_blocks = (ends > starts) & (starts >= 0) & (int(ends[-1]) <= fc.t_out_eff.size)
    if not bool(np.all(valid_blocks)):
        return {
            "tout": fc.t_out_eff[last_steps],
            "sigma": fc.sigma_out[last_steps],
            "comfort": fc.comfort_active[last_steps],
            "low": fc.comfort_band_low[last_steps],
            "high": fc.comfort_band_high[last_steps],
            "occ": fc.p_occ_nz[last_steps],
            "lambda_elec": fc.lambda_elec[last_steps],
            "lambda_gas": fc.lambda_gas[last_steps],
        }
    inv_sizes = 1.0 / (ends - starts).astype(np.float64)
    end_limit = int(ends[-1])
    comf_slice = fc.comfort_active[:end_limit]
    comf_counts = np.add.reduceat(comf_slice.astype(np.float64), starts)
    has_comf = comf_counts > 0.0
    occ_active = np.where(comf_slice, fc.p_occ_nz[:end_limit], 0.0)
    occ_mean = np.add.reduceat(occ_active, starts) * inv_sizes
    low_comf = np.where(comf_slice, fc.comfort_band_low[:end_limit], -np.inf)
    high_comf = np.where(comf_slice, fc.comfort_band_high[:end_limit], np.inf)
    low_blk = np.where(
        has_comf,
        np.maximum.reduceat(low_comf, starts),
        fc.comfort_band_low[last_steps],
    )
    high_blk = np.where(
        has_comf,
        np.minimum.reduceat(high_comf, starts),
        fc.comfort_band_high[last_steps],
    )
    return {
        "tout": np.add.reduceat(fc.t_out_eff[:end_limit], starts) * inv_sizes,
        "sigma": np.add.reduceat(fc.sigma_out[:end_limit], starts) * inv_sizes,
        "comfort": has_comf,
        "low": low_blk,
        "high": high_blk,
        "occ": occ_mean,
        "lambda_elec": np.add.reduceat(fc.lambda_elec[:end_limit], starts) * inv_sizes,
        "lambda_gas": np.add.reduceat(fc.lambda_gas[:end_limit], starts) * inv_sizes,
    }


def _inactive_comfort_weights(
    active: np.ndarray,
    sizes: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    zone_count: int,
) -> np.ndarray:
    weights = np.zeros(sizes.shape, dtype=np.float64)
    next_active_start: int | None = None
    for block in range(active.size - 1, -1, -1):
        if active[block]:
            next_active_start = int(starts[block])
        elif next_active_start is not None:
            hours_to_occupancy = (next_active_start - int(ends[block])) * DT_SEC / 3600.0
            if hours_to_occupancy <= 4.0:
                weights[block] = 1.0e-4 * sizes[block] / max(1, zone_count)
    return weights


def _plan_cost(
    q: np.ndarray,
    z: np.ndarray,
    t_hw: np.ndarray,
    t_pred: np.ndarray,
    idx: IndexMaps,
    geom: PROMGeometry5State,
    fc: Forecast24hBundle,
    starts: np.ndarray,
    ends: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
    huber_delta_k: float = 0.04,
) -> float:
    del geom
    data = _block_forecast(fc, ends)
    sizes = (ends - starts).astype(np.float64)
    active_blk = data["comfort"] & (data["occ"] > 0.0)

    low_mat = np.where(active_blk[None, :], data["low"][None, :], lower_bound)
    high_mat = np.where(active_blk[None, :], data["high"][None, :], upper_bound)
    weight_blk = (
        0.6 * sizes * data["occ"] / max(1, idx.V) * active_blk
        + _inactive_comfort_weights(active_blk, sizes, starts, ends, idx.V)
    )
    comfort_cost = float(
        np.sum(
            weight_blk[None, :]
            * _huber_hinge_array(t_pred, low_mat, high_mat, huber_delta_k)
        )
    )
    cool_mult = 0.08 + np.where(data["tout"] > 294.5, 1.0 / 3.5, 0.0)
    zone_energy_cost = float(
        np.sum(
            sizes[None, :]
            * (
                data["lambda_gas"][None, :] * 1.05 * np.maximum(q, 0.0)
                + data["lambda_elec"][None, :] * cool_mult[None, :] * np.maximum(-q, 0.0)
            )
        )
    )
    ahu_zone_counts = np.asarray(
        [max(1, zone_slice.size) for zone_slice in idx.ahu_zone_slices],
        dtype=np.float64,
    )
    ahu_fixed_cost = float(
        np.sum(
            (18.271 * ahu_zone_counts)[:, None]
            * (sizes * data["lambda_elec"])[None, :]
            * z
        )
    )
    q_burn = np.maximum(
        0.0, (t_hw[1:] - t_hw[:-1]) * BOILER_C_TANK_JK / (sizes * DT_SEC)
    )
    boiler_cost = float(np.sum(sizes * data["lambda_gas"] * q_burn))
    return comfort_cost + zone_energy_cost + ahu_fixed_cost + boiler_cost


def _compute_t_free_blocks(
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    fc: Forecast24hBundle,
    ops: LTIBlockOps24h,
    q_exo_24h: np.ndarray | None = None,
) -> np.ndarray:
    zones = geom.n_tot.size
    blocks = ops.K_init.shape[1]
    horizon = ops.K_out.shape[2]
    if zones == 0:
        return np.zeros((0, blocks), dtype=np.float64)

    if q_exo_24h is None:
        q_exo_24h = _build_q_exo_24h(geom, fc, est.d_occ, est.d_struct)

    term_init = np.einsum("vbi,vi->vb", ops.K_init, est.x_state)
    term_out = ops.K_out @ fc.t_out_eff[:horizon]
    term_exo = np.einsum("vbh,vh->vb", ops.K_exo, q_exo_24h[:, :horizon])

    if zones > 1:
        if params.g_int_row_sum is not None:
            g_int_zero = params.g_int
            row_sum_g = params.g_int_row_sum
        else:
            g_int_zero = params.g_int.copy()
            np.fill_diagonal(g_int_zero, 0.0)
            row_sum_g = np.sum(g_int_zero, axis=1)
        q_inter_0 = (g_int_zero @ est.x_state[:, 0]) - row_sum_g * est.x_state[:, 0]
        decay_h = np.exp(-np.arange(horizon, dtype=np.float64) / 6.0)
        term_inter = (ops.K_q @ decay_h) * q_inter_0[:, None]
    else:
        term_inter = 0.0

    return term_init + term_out + term_exo + term_inter


def _solve_continuous_schedule(
    step_count: int,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    dec: DecodedObs,
    fc: Forecast24hBundle,
    ops: LTIBlockOps24h,
    idx: IndexMaps,
    z_fixed: np.ndarray | None,
    warm_state: SupervisoryWarmState,
    cfg: PhysROMConfig,
    iterations: int,
    boiler_constraint: tuple[int, str, float] | None = None,
    reachable_tube: tuple[np.ndarray, np.ndarray] | None = None,
    t_free_precomp: np.ndarray | None = None,
    q_init_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    del step_count
    starts, ends = _block_layout(cfg)
    sizes = (ends - starts).astype(np.float64)
    blocks = starts.size
    zones = idx.V
    data = _block_forecast(fc, ends)

    t_bar_now = _air_temperature(est.x_state, geom)
    mean_now = float(np.mean(t_bar_now)) if t_bar_now.size else 293.15
    t_ret_est = np.where(
        data["comfort"],
        idx.comfort_temp_window[0],
        np.clip(mean_now, idx.eco_temp_window[0], idx.comfort_temp_window[0]),
    )
    t_sup_est = np.minimum(0.70 * t_ret_est + 0.30 * data["tout"], 305.0)
    t_mix_min = np.minimum(
        0.70 * t_ret_est + 0.30 * fc.t_out_q10[np.maximum(ends - 1, 0)], 305.0
    )

    if reachable_tube is None:
        _, _, reach_lower_full, reach_upper_full = compute_reachable_tube_5state(
            est.x_state, params, geom, dec, fc, cfg, est.d_occ, est.d_struct, ops
        )
    else:
        reach_lower_full, reach_upper_full = reachable_tube

    last_steps = np.maximum(ends - 1, 0)
    reach_lower = reach_lower_full[:, last_steps]
    reach_upper = reach_upper_full[:, last_steps]
    active_blk = data["comfort"] & (data["occ"] > 0.0)
    comfort_low = np.where(active_blk[None, :], data["low"][None, :], reach_lower)
    comfort_high = np.where(active_blk[None, :], data["high"][None, :], reach_upper)

    if t_free_precomp is None:
        t_free = _compute_t_free_blocks(est, params, geom, fc, ops)
    else:
        t_free = t_free_precomp

    z = (
        np.asarray(z_fixed, dtype=np.float64).copy()
        if z_fixed is not None
        else np.clip(warm_state.z_disc_prev, 0.0, 1.0).copy()
    )
    if z.shape != (idx.K, blocks):
        z = np.zeros((idx.K, blocks), dtype=np.float64)

    if q_init_override is not None and q_init_override.shape == (zones, blocks):
        q_init = np.clip(q_init_override, -1.0e5, 1.0e5).copy()
    else:
        q_init = np.clip(warm_state.q_prev, -1.0e5, 1.0e5).copy()
        if q_init.shape != (zones, blocks):
            q_init = np.zeros((zones, blocks), dtype=np.float64)
    if z_fixed is not None and zones > 0:
        q_init *= z[idx.zone_to_ahu]

    t_hw = np.full(blocks + 1, dec.t_water_k, dtype=np.float64)
    if warm_state.t_hw_prev.shape == t_hw.shape:
        t_hw = warm_state.t_hw_prev.copy()
        t_hw[0] = dec.t_water_k

    u_z = np.zeros((zones, blocks), dtype=np.float64)
    u_q = np.zeros((zones, blocks), dtype=np.float64)

    weight_1d = (
        0.6 * sizes * data["occ"] / max(1, zones) * active_blk
        + _inactive_comfort_weights(active_blk, sizes, starts, ends, zones)
    )
    weight = np.broadcast_to(weight_1d[None, :], (zones, blocks))

    rho_q = max(float(cfg.admm_rho_q), 1.0e-8)
    rho_z = max(float(cfg.admm_rho_z), 1.0e-8)
    rho_ratio = rho_z / rho_q

    c_heat_over_rho = (1.05 * sizes * data["lambda_gas"]) / rho_q
    c_cool_over_rho = (
        sizes
        * data["lambda_elec"]
        * (0.08 + np.where(data["tout"] > 294.5, 1.0 / 3.5, 0.0))
    ) / rho_q
    q_cool_max = 2414.4 * np.maximum(1.0, t_free - 285.0)

    ahu_coeff = np.zeros((idx.K, blocks), dtype=np.float64)
    if z_fixed is None and zones > 0:
        for ahu in range(idx.K):
            z_slice = idx.ahu_zone_slices[ahu]
            ahu_coeff[ahu] = sizes * data["lambda_elec"] * (18.271 * max(1, z_slice.size))

    if zones > 0:
        s_scale = np.maximum(ops.S_blk[:, 0, 0], 1.0e-8)
        inv_s_scale = 1.0 / s_scale
        s_tilde = ops.S_blk * inv_s_scale[:, None, None]
        s_tilde_t = np.swapaxes(s_tilde, -1, -2)
        u_var = q_init * s_scale[:, None]
        u_aux = u_var.copy()
        c_heat_tilde = c_heat_over_rho[None, :] * inv_s_scale[:, None]
        c_cool_tilde = c_cool_over_rho[None, :] * inv_s_scale[:, None]
        u_cool_max = q_cool_max * s_scale[:, None]
        t_pred = t_free + (s_tilde @ u_var[..., None])[..., 0]
        alpha_rel = float(np.clip(cfg.admm_alpha, 1.0, 1.8))
        one_m_alpha = 1.0 - alpha_rel
        z_t = prox_z_7segment_kkt(
            t_pred,
            weight,
            comfort_low,
            comfort_high,
            rho_z,
            cfg.huber_delta_k,
        )
        for _ in range(iterations):
            r_u = u_aux - u_q + rho_ratio * (
                s_tilde_t @ (z_t - t_free - u_z)[..., None]
            )[..., 0]
            u_var = (ops.M_0_inv @ r_u[..., None])[..., 0]
            t_pred = t_free + (s_tilde @ u_var[..., None])[..., 0]

            t_hat = alpha_rel * t_pred + one_m_alpha * z_t
            z_t = prox_z_7segment_kkt(
                t_hat + u_z,
                weight,
                comfort_low,
                comfort_high,
                rho_z,
                cfg.huber_delta_k,
            )

            u_hat = alpha_rel * u_var + one_m_alpha * u_aux
            u_tilde = u_hat + u_q
            u_soft = np.maximum(0.0, u_tilde - c_heat_tilde) - np.maximum(
                0.0, -u_tilde - c_cool_tilde
            )
            q_heat_max_blk = np.minimum(
                560.8058 * np.maximum(0.0, t_hw[:-1] - t_mix_min),
                2414.4 * np.maximum(0.0, 308.15 - t_mix_min),
            )
            u_heat_max = s_scale[:, None] * q_heat_max_blk[None, :]

            if z_fixed is None:
                heat_req = np.maximum(u_soft, 0.0) / np.maximum(
                    u_heat_max, 1.0e-9
                )
                cool_req = np.maximum(-u_soft, 0.0) / np.maximum(u_cool_max, 1.0e-9)
                zone_req = np.minimum(np.maximum(heat_req, cool_req), 1.0)
                for ahu in range(idx.K):
                    z_slice = idx.ahu_zone_slices[ahu]
                    z_min = (
                        np.max(zone_req[z_slice], axis=0)
                        if z_slice.size
                        else np.zeros(blocks, dtype=np.float64)
                    )
                    z[ahu] = np.where(ahu_coeff[ahu] >= 0.0, z_min, 1.0)

            z_zone = z[idx.zone_to_ahu]
            u_aux = np.minimum(
                np.maximum(u_soft, -z_zone * u_cool_max),
                z_zone * u_heat_max,
            )

            u_z += t_hat - z_t
            u_q += u_hat - u_aux

            q_pos = np.maximum(u_aux, 0.0) * inv_s_scale[:, None]
            q_coils_list = np.sum(q_pos, axis=0).tolist()
            q_max_list = np.max(q_pos, axis=0).tolist()
            tout_list = data["tout"].tolist()
            tsup_list = t_sup_est.tolist()
            sizes_list = sizes.tolist()
            thw_cur = float(t_hw[0])
            for block in range(blocks):
                size = sizes_list[block]
                q_coils = q_coils_list[block]
                diff_out = thw_cur - tout_list[block]
                q_loss = BOILER_UA_LOSS_WK * (diff_out if diff_out > 0.0 else 0.0)
                t_req_raw = tsup_list[block] + q_max_list[block] / 560.8058
                t_req = 310.0 if t_req_raw < 310.0 else (350.0 if t_req_raw > 350.0 else t_req_raw)
                required_burn = q_coils + q_loss + (
                    (t_req - thw_cur) * BOILER_C_TANK_JK / (size * DT_SEC)
                )
                max_burn = q_coils + q_loss + BOILER_MAX_BURN_EXCESS_W
                q_burn = 0.0 if required_burn < 0.0 else (max_burn if required_burn > max_burn else required_burn)
                if boiler_constraint is not None:
                    c_blk, c_kind, c_val = boiler_constraint
                    if c_kind == "off" and block == c_blk:
                        q_burn = 0.0
                next_t = thw_cur + (size * DT_SEC / BOILER_C_TANK_JK) * (
                    q_burn - q_coils - q_loss
                )
                ramp = 2.5 * size
                if (
                    boiler_constraint is not None
                    and boiler_constraint[1] == "floor"
                    and block + 1 == boiler_constraint[0]
                ):
                    if boiler_constraint[2] > t_req:
                        t_req = boiler_constraint[2]
                cap_ramp = thw_cur + ramp
                lower_t = 310.0 if (t_req if t_req < cap_ramp else cap_ramp) < 310.0 else (t_req if t_req < cap_ramp else cap_ramp)
                upper_t = 350.0 if cap_ramp > 350.0 else cap_ramp
                if upper_t < lower_t:
                    upper_t = lower_t
                thw_cur = lower_t if next_t < lower_t else (upper_t if next_t > upper_t else next_t)
                t_hw[block + 1] = thw_cur

        q_final = u_aux * inv_s_scale[:, None]
    else:
        q_final = q_init
    t_pred = (
        t_free + (ops.S_blk @ q_final[..., None])[..., 0]
        if zones > 0
        else t_free.copy()
    )
    cost = _plan_cost(
        q_final,
        z,
        t_hw,
        t_pred,
        idx,
        geom,
        fc,
        starts,
        ends,
        reach_lower,
        reach_upper,
        cfg.huber_delta_k,
    )
    return q_final, z, t_hw, t_pred, cost


SUPPLY_AIR_HEAT_BASE = 310.0


def _schedule_candidates(
    z_disc: np.ndarray,
    idx: IndexMaps,
    starts: np.ndarray,
    ends: np.ndarray,
    tabu_hashes: list[bytes],
) -> list[np.ndarray]:
    candidates: list[np.ndarray] = []
    current_hash = z_disc.astype(np.uint8).tobytes()
    for ahu in range(idx.K):
        active = z_disc[ahu] > 0.5
        changes = np.flatnonzero(active[1:] != active[:-1])
        for boundary in changes[:2]:
            for direction in (-1, 1):
                candidate = z_disc.copy()
                block = int(boundary + 1)
                moved = block + direction
                if 0 <= moved < z_disc.shape[1]:
                    candidate[ahu, moved] = candidate[ahu, block]
                    candidate[ahu, block] = 1.0 - candidate[ahu, block]
                    candidates.append(candidate)
    midpoint_hours = (starts + ends) * 0.5 * DT_SEC / 3600.0
    cheap = np.flatnonzero((midpoint_hours >= 3.0) & (midpoint_hours < 6.0))
    peak = np.flatnonzero((midpoint_hours >= 14.0) & (midpoint_hours < 17.0))
    if cheap.size and peak.size:
        for ahu in range(idx.K):
            candidate = z_disc.copy()
            candidate[ahu, int(cheap[0])] = 1.0
            candidate[ahu, int(peak[-1])] = 0.0
            candidates.append(candidate)
    for ahu in range(idx.K):
        active_blocks = np.flatnonzero(z_disc[ahu] > 0.5)
        if active_blocks.size and active_blocks[0] > 0:
            candidate = z_disc.copy()
            candidate[ahu, int(active_blocks[0]) - 1] = 1.0
            candidates.append(candidate)
    unique: list[np.ndarray] = []
    seen = {current_hash, *tabu_hashes}
    for candidate in candidates:
        digest = candidate.astype(np.uint8).tobytes()
        if digest not in seen:
            seen.add(digest)
            unique.append(candidate)
    return unique


def _boiler_precharge_candidates(
    q: np.ndarray,
    t_hw: np.ndarray,
    fc: Forecast24hBundle,
    idx: IndexMaps,
    geom: PROMGeometry5State,
    est: EstimatorState5Node,
    starts: np.ndarray,
    ends: np.ndarray,
) -> list[tuple[int, str, float]]:
    if q.size == 0:
        return []
    heat_load = np.sum(np.maximum(q, 0.0), axis=0)
    heat_blocks = np.flatnonzero(heat_load > 500.0)
    if heat_blocks.size == 0:
        return []
    b_heat = int(heat_blocks[0])
    if b_heat == 0:
        return []
    block_data = _block_forecast(fc, ends)
    current_air = _air_temperature(est.x_state, geom)
    mean_air = float(np.mean(current_air)) if current_air.size else 293.15
    return_temp = np.where(
        block_data["comfort"],
        idx.comfort_temp_window[0],
        np.clip(mean_air, idx.eco_temp_window[0], idx.comfort_temp_window[0]),
    )
    t_sup_est = np.minimum(0.70 * return_temp + 0.30 * block_data["tout"], 305.0)
    t_req = float(
        np.clip(
            t_sup_est[b_heat] + np.max(np.maximum(q[:, b_heat], 0.0)) / 560.8058,
            310.0,
            350.0,
        )
    )
    b_pre = b_heat
    for block in range(b_heat + 1):
        size = int(ends[block] - starts[block])
        q_coils = float(heat_load[block])
        q_loss = BOILER_UA_LOSS_WK * max(0.0, float(t_hw[block] - block_data["tout"][block]))
        q_burn = (
            (t_hw[block + 1] - t_hw[block]) * BOILER_C_TANK_JK / (size * DT_SEC)
            + q_coils
            + q_loss
        )
        if q_burn > 100.0:
            b_pre = block
            break
    constraints: list[tuple[int, str, float]] = []
    if b_pre >= 1:
        floor = min(350.0, max(t_req, float(t_hw[b_heat])))
        constraints.append((b_pre, "floor", floor))
    if b_pre < b_heat:
        constraints.append((b_pre, "off", 0.0))
    return constraints


def solve_supervisory_24h_empc(
    step_count: int,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    dec: DecodedObs,
    fc: Forecast24hBundle,
    ops: LTIBlockOps24h,
    idx: IndexMaps,
    warm_state: SupervisoryWarmState,
    cfg: PhysROMConfig,
) -> CostateBundle:
    starts, ends = _block_layout(cfg)
    sizes = (ends - starts).astype(np.float64)
    q_exo_24h = _build_q_exo_24h(geom, fc, est.d_occ, est.d_struct)
    t_free_precomp = _compute_t_free_blocks(est, params, geom, fc, ops, q_exo_24h)
    _, _, reach_lower_full, reach_upper_full = compute_reachable_tube_5state(
        est.x_state,
        params,
        geom,
        dec,
        fc,
        cfg,
        est.d_occ,
        est.d_struct,
        ops,
        q_exo_24h,
        t_free_blocks=t_free_precomp,
    )

    q_rel, z_relaxed, t_hw_rel, t_pred_rel, _ = _solve_continuous_schedule(
        step_count,
        est,
        params,
        geom,
        dec,
        fc,
        ops,
        idx,
        None,
        warm_state,
        cfg,
        cfg.admm_iters_warm if warm_state.last_solve_step >= 0 else cfg.admm_iters_cold,
        reachable_tube=(reach_lower_full, reach_upper_full),
        t_free_precomp=t_free_precomp,
    )
    z_disc = (z_relaxed >= 0.015).astype(np.float64)
    q, _, t_hw, t_pred, best_cost = _solve_continuous_schedule(
        step_count,
        est,
        params,
        geom,
        dec,
        fc,
        ops,
        idx,
        z_disc,
        warm_state,
        cfg,
        cfg.alns_inner_iters,
        reachable_tube=(reach_lower_full, reach_upper_full),
        t_free_precomp=t_free_precomp,
        q_init_override=q_rel,
    )
    del q_rel, t_hw_rel, t_pred_rel

    if cfg.alns_max_candidates > 0 and cfg.alns_time_budget_ms > 0.0:
        start_time = time.perf_counter()
        tabu = list(warm_state.tabu_hashes[-cfg.alns_tabu_len :])
        candidate_entries: list[tuple[np.ndarray, tuple[int, str, float] | None]] = []
        if warm_state.last_solve_step >= 0 and warm_state.z_disc_prev.shape == z_disc.shape:
            shifted = np.roll(warm_state.z_disc_prev, -1, axis=1)
            shifted[:, -1] = shifted[:, -2]
            if shifted.astype(np.uint8).tobytes() != z_disc.astype(np.uint8).tobytes():
                candidate_entries.append((shifted, None))
        candidate_entries.extend(
            (candidate, None)
            for candidate in _schedule_candidates(z_disc, idx, starts, ends, tabu)
        )
        candidate_entries.extend(
            (z_disc.copy(), constraint)
            for constraint in _boiler_precharge_candidates(
                q, t_hw, fc, idx, geom, est, starts, ends
            )
        )

        candidate_count = 0
        for candidate, boiler_constraint in candidate_entries:
            if candidate_count >= cfg.alns_max_candidates:
                break
            if (time.perf_counter() - start_time) * 1000.0 >= cfg.alns_time_budget_ms:
                break
            candidate_q, _, candidate_hw, candidate_t, candidate_cost = (
                _solve_continuous_schedule(
                    step_count,
                    est,
                    params,
                    geom,
                    dec,
                    fc,
                    ops,
                    idx,
                    candidate,
                    warm_state,
                    cfg,
                    cfg.alns_inner_iters,
                    boiler_constraint,
                    (reach_lower_full, reach_upper_full),
                    t_free_precomp,
                    q,
                )
            )
            candidate_count += 1
            if candidate_cost < best_cost:
                z_disc, q, t_hw, t_pred, best_cost = (
                    candidate,
                    candidate_q,
                    candidate_hw,
                    candidate_t,
                    candidate_cost,
                )

    warm_state.tabu_hashes.append(z_disc.astype(np.uint8).tobytes())
    warm_state.tabu_hashes = warm_state.tabu_hashes[-cfg.alns_tabu_len :]
    warm_state.q_prev = q.copy()
    warm_state.z_disc_prev = z_disc.copy()
    warm_state.t_hw_prev = t_hw.copy()
    warm_state.last_solve_step = step_count
    warm_state.last_regime_key = (dec.weekday, dec.comfort_now, dec.hws_run_obs)

    data = _block_forecast(fc, ends)
    last_steps = np.maximum(ends - 1, 0)
    reach_lower = reach_lower_full[:, last_steps]
    reach_upper = reach_upper_full[:, last_steps]
    active_blk = data["comfort"] & (data["occ"] > 0.0)
    comfort_low = np.where(active_blk[None, :], data["low"][None, :], reach_lower)
    comfort_high = np.where(active_blk[None, :], data["high"][None, :], reach_upper)
    weight_1d = (
        0.6 * sizes * data["occ"] / max(1, idx.V) * active_blk
        + _inactive_comfort_weights(active_blk, sizes, starts, ends, idx.V)
    )

    t_star = t_pred[:, 0].copy()
    if idx.V > 0:
        t_sub = t_pred[:, 1:]
        low_sub = comfort_low[:, 1:]
        high_sub = comfort_high[:, 1:]
        deriv, curv = _huber_hinge_derivatives_array(
            t_sub,
            low_sub,
            high_sub,
            cfg.huber_delta_k,
        )
        s00 = np.maximum(ops.S_blk[:, 0:1, 0], 1.0e-9)
        inv_s00 = 1.0 / s00
        sens = np.maximum(ops.S_blk[:, 1:, 0] * inv_s00, 1.0e-6)
        w_sub = weight_1d[None, 1:]

        # Second-law consistent envelope-theorem costate: a 1-step thermal
        # impulse delta_T_0 decays to sens_b * delta_T_0 entering block b and
        # can be cancelled in a SINGLE step at marginal energy cost
        # c_energy_b / S_{0,0} whenever block b is controllable and unsaturated.
        # Saturated or uncontrolled blocks carry full comfort sensitivity.
        n_sub = t_sub.shape[1]
        t_bar_now = _air_temperature(est.x_state, geom)
        mean_now = float(np.mean(t_bar_now)) if t_bar_now.size else 293.15
        t_ret_est = np.where(
            data["comfort"],
            idx.comfort_temp_window[0],
            np.clip(mean_now, idx.eco_temp_window[0], idx.comfort_temp_window[0]),
        )
        t_mix_min = np.minimum(
            0.70 * t_ret_est + 0.30 * fc.t_out_q10[last_steps], 305.0
        )
        q_heat_cap_sub = np.minimum(
            560.8058 * np.maximum(0.0, t_hw[1:-1] - t_mix_min[1:]),
            2414.4 * np.maximum(0.0, 308.15 - t_mix_min[1:]),
        )[None, :]
        q_cool_cap_sub = 2414.4 * np.maximum(1.0, t_free_precomp[:, 1:] - 285.0)
        z_zone_sub = z_disc[idx.zone_to_ahu, 1:] > 0.5
        q_sub = q[:, 1:]

        cool_mult_env = 0.025 + np.where(data["tout"][1:] > 294.5, 1.0 / 3.5, 0.0)
        c_heat_1step = data["lambda_gas"][1:][None, :] * inv_s00
        c_cool_1step = (data["lambda_elec"][1:] * cool_mult_env)[None, :] * inv_s00

        heat_unsat = z_zone_sub & (q_heat_cap_sub > 100.0) & (q_sub < 0.90 * q_heat_cap_sub)
        cool_unsat = z_zone_sub & (q_cool_cap_sub > 100.0) & (-q_sub < 0.90 * q_cool_cap_sub)

        g_comf = w_sub * deriv
        g_eff = np.where(
            (g_comf < 0.0) & heat_unsat,
            np.maximum(g_comf, -c_heat_1step),
            np.where(
                (g_comf > 0.0) & cool_unsat,
                np.minimum(g_comf, c_cool_1step),
                g_comf,
            ),
        )
        absorbed = ((g_comf < 0.0) & heat_unsat) | ((g_comf > 0.0) & cool_unsat)
        tau = np.ones_like(g_eff)
        if n_sub > 1:
            cum_absorbed = np.cumsum(absorbed.astype(np.int32), axis=1)
            tau[:, 1:] = np.where(cum_absorbed[:, :-1] > 0, 0.0, 1.0)
        lambda_t = np.sum(tau * g_eff * sens, axis=1)

        # Energy-only shadow price for TOU arbitrage (including converged active blocks).
        q_act_heat = (q_sub > 50.0) & heat_unsat
        q_act_cool = (q_sub < -50.0) & cool_unsat
        g_energy_blk = np.where(
            (g_comf < 0.0) & heat_unsat,
            np.maximum(g_comf, -c_heat_1step),
            np.where(
                (g_comf > 0.0) & cool_unsat,
                np.minimum(g_comf, c_cool_1step),
                np.where(q_act_heat, -c_heat_1step, np.where(q_act_cool, c_cool_1step, 0.0)),
            ),
        )
        abs_energy = absorbed | q_act_heat | q_act_cool
        tau_e = np.ones_like(g_eff)
        if n_sub > 1:
            cum_e = np.cumsum(abs_energy.astype(np.int32), axis=1)
            tau_e[:, 1:] = np.where(cum_e[:, :-1] > 0, 0.0, 1.0)
        lambda_energy = np.sum(np.where(abs_energy, tau_e * g_energy_blk * sens, 0.0), axis=1)
        tau_sat_fut = np.where(absorbed, 0.0, tau)

        dev_sub = np.maximum(0.0, np.maximum(low_sub - t_sub, t_sub - high_sub))
        secant_curv = np.where(
            dev_sub > 0.0,
            np.maximum(
                curv,
                np.abs(deriv) / np.maximum(dev_sub, max(float(cfg.huber_delta_k), 1.0e-6)),
            ),
            0.0,
        )
        eff_ratio = np.where(
            np.abs(g_comf) > 1.0e-12,
            np.minimum(1.0, np.abs(g_eff) / np.maximum(np.abs(g_comf), 1.0e-12)),
            0.0,
        )
        d_z0 = inv_s00[:, 0]
        mu_reg = 0.05 * (1.05 * data["lambda_gas"][0] + data["lambda_elec"][0]) * d_z0
        mu_raw = cfg.costate_curv_scale * (
            np.sum(tau * eff_ratio * w_sub * secant_curv * sens * sens, axis=1) + mu_reg
        )
        mu_floor = np.maximum(1.0e-5, np.abs(lambda_t) / 0.35)
        mu_t = np.clip(np.maximum(mu_raw, mu_floor), 1.0e-5, 2.0)

        z_t_proj = prox_z_7segment_kkt(
            t_pred,
            weight_1d[None, :],
            comfort_low,
            comfort_high,
            max(float(cfg.admm_rho_z), 1.0e-8),
            cfg.huber_delta_k,
        )
        t_aim_next = np.clip(t_pred[:, 0], reach_lower_full[:, 0], reach_upper_full[:, 0])
        q_target_0 = q[:, 0].copy()
        z_blk_fut = z_t_proj[:, 1:].copy()
        r_shift = sens
        w_blk_fut = weight_1d[1:].copy()
        l_blk_fut = low_sub.copy()
        u_blk_fut = high_sub.copy()
    else:
        empty_1d = np.zeros(0, dtype=np.float64)
        empty_2d = np.zeros((0, max(0, starts.size - 1)), dtype=np.float64)
        lambda_t = empty_1d
        mu_t = empty_1d.copy()
        lambda_energy = empty_1d.copy()
        t_aim_next = empty_1d.copy()
        q_target_0 = empty_1d.copy()
        z_blk_fut = empty_2d
        r_shift = empty_2d.copy()
        w_blk_fut = weight_1d[1:].copy()
        l_blk_fut = empty_2d.copy()
        u_blk_fut = empty_2d.copy()
        tau_sat_fut = empty_2d.copy()

    h_w = max(1, int(cfg.hydronic_horizon_steps))
    q_heat_fut_total_w = np.zeros(h_w, dtype=np.float64)
    q_heat_fut_peak_w = np.zeros(h_w, dtype=np.float64)
    if q.size > 0:
        q_pos_all = np.maximum(q, 0.0)
        q_tot_blk = np.sum(q_pos_all, axis=0)
        q_pk_blk = np.max(q_pos_all, axis=0)
        for blk_i, (s_i, e_i) in enumerate(zip(starts, ends)):
            if int(s_i) >= h_w:
                break
            e_clip = min(int(e_i), h_w)
            q_heat_fut_total_w[int(s_i) : e_clip] = float(q_tot_blk[blk_i])
            q_heat_fut_peak_w[int(s_i) : e_clip] = float(q_pk_blk[blk_i])
    q_max_3h = float(np.max(q_heat_fut_total_w)) if q_heat_fut_total_w.size else 0.0

    initial_hw = float(t_hw[1])
    delta = 0.5
    j0 = _boiler_tail_cost(initial_hw, q, t_hw, data, starts, ends)
    plus = min(350.0, initial_hw + delta)
    minus = max(310.0, initial_hw - delta)
    j_plus = _boiler_tail_cost(plus, q, t_hw, data, starts, ends)
    j_minus = _boiler_tail_cost(minus, q, t_hw, data, starts, ends)
    lambda_hw = (j_plus - j_minus) / max(plus - minus, 1.0e-9)
    mu_hw = float(
        np.clip(
            cfg.costate_curv_scale
            * max(1.0e-6, (j_plus - 2.0 * j0 + j_minus) / (delta * delta)),
            1.0e-6,
            1.0e-2,
        )
    )

    costate = CostateBundle(
        t_star_next=t_star,
        t_hw_star_next=initial_hw,
        lambda_t=lambda_t,
        mu_t=mu_t,
        lambda_hw=float(lambda_hw),
        mu_hw=mu_hw,
        q_heat_fut_max_3h_w=q_max_3h,
        l_reach_now=reach_lower_full[:, 0].copy(),
        u_reach_now=reach_upper_full[:, 0].copy(),
        t_aim_next=t_aim_next,
        q_target_0=q_target_0,
        z_blk_fut=z_blk_fut,
        r_shift=r_shift,
        w_blk_fut=w_blk_fut,
        l_blk_fut=l_blk_fut,
        u_blk_fut=u_blk_fut,
        tau_sat_fut=tau_sat_fut,
        lambda_energy=lambda_energy,
        q_heat_fut_total_w=q_heat_fut_total_w,
        q_heat_fut_peak_w=q_heat_fut_peak_w,
    )
    warm_state.last_costate = costate
    return costate


def _boiler_tail_cost(
    initial_temp: float,
    q: np.ndarray,
    t_hw: np.ndarray,
    data: dict[str, np.ndarray],
    starts: np.ndarray,
    ends: np.ndarray,
) -> float:
    state = float(initial_temp)
    total = 0.0
    q_coils_all = (
        np.sum(np.maximum(q, 0.0), axis=0)
        if q.size
        else np.zeros(starts.size, dtype=np.float64)
    )
    for block in range(1, min(18, starts.size)):
        size = int(ends[block] - starts[block])
        q_coils = float(q_coils_all[block])
        loss = BOILER_UA_LOSS_WK * max(0.0, state - float(data["tout"][block]))
        required = max(0.0, (float(t_hw[block + 1]) - state) * BOILER_C_TANK_JK / (size * DT_SEC))
        burn = min(q_coils + loss + BOILER_MAX_BURN_EXCESS_W, q_coils + loss + required)
        total += size * float(data["lambda_gas"][block]) * burn
        state += (size * DT_SEC / BOILER_C_TANK_JK) * (burn - q_coils - loss)
    return total
