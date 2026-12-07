"""Costate-guided boiler, VAV, and AHU plant optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .estimator_id import _air_temperature
from .plant_closed_form import solve_plant_closed_form_v3
from .types import (
    AHU_COOLING_COP,
    AHU_FAN_EFF,
    AHU_MAX_FLOW_M3S,
    AHU_MAX_RECIRC,
    AHU_MAX_SP_PA,
    AHU_MIN_SP_PA,
    BOILER_K_TANK_WK,
    BOILER_MAX_BURN_EXCESS_W,
    BOILER_UA_LOSS_WK,
    CAP_AIR_HVAC,
    CAP_WATER_PER_SQRT_BAR,
    HWS_MAX_DP_BAR,
    HWS_MIN_DP_BAR,
    OCC_SENSIBLE_HEAT_W,
    PUMP_W_PER_VALVE_BAR32,
    Q_INT_COMFORT_WM2,
    Q_INT_ECO_WM2,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
    VAV_MAX_DISCHARGE_K,
    VAV_MAX_FLOW_M3S,
    VAV_MIN_DAMPER,
    VAV_MIN_FLOW_FLOOR_M3S,
    WATER_TEMP_MAX_K,
    WATER_TEMP_MIN_K,
    CostateBundle,
    DecodedObs,
    EstimatorState5Node,
    Forecast24hBundle,
    IndexMaps,
    PhysROMConfig,
    PlantDecision,
    PlantFSMState,
    PROMGeometry5State,
    ZoneLTI5StateParams,
)

_DAMPER_GRID = np.asarray([0.1, 0.25, 0.45, 0.70, 1.0], dtype=np.float64)
_GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True)
class _ZoneSchurPrecomp:
    q_exo: np.ndarray
    rhs_0_base: np.ndarray
    rhs_1_base: np.ndarray
    w_0: float
    low_0: float
    high_0: float
    t_core_off: np.ndarray
    t_perim_off: np.ndarray
    t_bar_next_off: np.ndarray
    eta0_off: np.ndarray
    j_off_zone: np.ndarray
    ahu_zone_mask: np.ndarray
    zone_needs_heat: np.ndarray | None = None


@dataclass(frozen=True)
class _AHUOnSolution:
    t_sp: float
    p_st: float
    recirc: float
    dampers: np.ndarray
    valves: np.ndarray
    j_on_lagrangian: float
    t_bar_next: np.ndarray
    t_core_next: np.ndarray
    eta0: np.ndarray
    q_reheat: np.ndarray
    t_sup: float
    flows: np.ndarray
    elec_cost: float


def _s_exact(temp: float, lower: float, upper: float) -> float:
    deviation = max(0.0, lower - temp, temp - upper)
    if deviation <= 5.0:
        return deviation / 5.0
    return 1.0 + ((deviation - 5.0) / 5.0) ** 2


def _s_exact_array(temp: np.ndarray, lower: float, upper: float) -> np.ndarray:
    deviation = np.maximum(0.0, np.maximum(lower - temp, temp - upper))
    return np.where(
        deviation <= 5.0,
        deviation * 0.2,
        1.0 + ((deviation - 5.0) * 0.2) ** 2,
    )


def _s_exact_derivatives(temp: float, lower: float, upper: float) -> tuple[float, float]:
    if temp < lower:
        deviation, sign = lower - temp, -1.0
    elif temp > upper:
        deviation, sign = temp - upper, 1.0
    else:
        return 0.0, 0.0
    if deviation <= 5.0:
        return sign / 5.0, 0.0
    return sign * 2.0 * (deviation - 5.0) / 25.0, 2.0 / 25.0


def schur_2state_step(
    x_state: np.ndarray,
    q_exo: np.ndarray | float,
    t_out: float,
    c_air: np.ndarray | float,
    t_sup: np.ndarray | float,
    q_rh: np.ndarray | float,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1-step 2x2 Schur complement propagation for (T_core, T_perim, T_bar)."""
    state = np.asarray(x_state, dtype=np.float64)
    zones = state.shape[0]
    if zones == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    exo = np.broadcast_to(np.asarray(q_exo, dtype=np.float64), (zones,))
    air_cap = np.maximum(np.broadcast_to(np.asarray(c_air, dtype=np.float64), (zones,)), 0.0)
    sup = np.broadcast_to(np.asarray(t_sup, dtype=np.float64), (zones,))
    reheat = np.broadcast_to(np.asarray(q_rh, dtype=np.float64), (zones,))

    g_int_zero = params.g_int.copy()
    np.fill_diagonal(g_int_zero, 0.0)

    rhs_0 = (
        np.einsum("vi,vi->v", params.c_prev_x[:, 0, :], state)
        + params.c_out[:, 0] * float(t_out)
        + (g_int_zero @ state[:, 0] if zones > 1 else 0.0)
        + geom.frac_core * exo
        + air_cap * geom.alpha_diff_core * sup
        + geom.alpha_diff_core * reheat
    )
    rhs_1 = (
        np.einsum("vi,vi->v", params.c_prev_x[:, 1, :], state)
        + params.c_out[:, 1] * float(t_out)
        + geom.frac_perim * exo
        + air_cap * (1.0 - geom.alpha_diff_core) * sup
        + (1.0 - geom.alpha_diff_core) * reheat
    )

    a00 = params.a2_base[:, 0, 0] + air_cap * geom.alpha_diff_core
    a11 = params.a2_base[:, 1, 1] + air_cap * (1.0 - geom.alpha_diff_core)
    a01 = params.a2_base[:, 0, 1]
    det = np.maximum(a00 * a11 - a01 * a01, 1.0e-12)

    t_core = (rhs_0 * a11 - rhs_1 * a01) / det
    t_perim = (a00 * rhs_1 - a01 * rhs_0) / det
    t_bar = geom.frac_core * t_core + geom.frac_perim * t_perim
    return t_core, t_perim, t_bar


def _precompute_zone_schur_terms(
    t_out: float,
    comfort_now: bool,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    fc: Forecast24hBundle,
    costate: CostateBundle,
    idx: IndexMaps,
    q_exo_override: np.ndarray | None = None,
    compute_heat_mask: bool = False,
) -> _ZoneSchurPrecomp:
    zones = idx.V
    low_raw = float(fc.comfort_band_low[0])
    high_raw = float(fc.comfort_band_high[0])
    low_0 = min(low_raw, high_raw)
    high_0 = max(low_raw, high_raw)
    active_0 = bool(fc.comfort_active[0]) and float(fc.n_occ_hat[0]) > 0.0
    w_0 = 0.6 * float(fc.p_occ_nz[0]) / max(1, zones) if active_0 else 0.0

    ahu_zone_mask = np.zeros((idx.K, zones), dtype=np.float64)
    for a_i, z_slice in enumerate(idx.ahu_zone_slices):
        if z_slice.size:
            ahu_zone_mask[a_i, z_slice] = 1.0

    if zones == 0:
        empty = np.zeros(0, dtype=np.float64)
        return _ZoneSchurPrecomp(
            q_exo=empty,
            rhs_0_base=empty.copy(),
            rhs_1_base=empty.copy(),
            w_0=w_0,
            low_0=low_0,
            high_0=high_0,
            t_core_off=empty.copy(),
            t_perim_off=empty.copy(),
            t_bar_next_off=empty.copy(),
            eta0_off=empty.copy(),
            j_off_zone=empty.copy(),
            ahu_zone_mask=ahu_zone_mask,
            zone_needs_heat=np.zeros(0, dtype=bool) if compute_heat_mask else None,
        )

    if q_exo_override is not None:
        q_exo = np.asarray(q_exo_override, dtype=np.float64)
    else:
        q_int = (Q_INT_COMFORT_WM2 if comfort_now else Q_INT_ECO_WM2) * geom.area_m2
        q_occ = OCC_SENSIBLE_HEAT_W * max(0.0, float(fc.n_occ_hat[0])) / max(1, zones)
        q_exo = q_int + q_occ + est.d_occ + est.d_struct * geom.area_m2

    g_int_zero = params.g_int.copy()
    np.fill_diagonal(g_int_zero, 0.0)
    inter_core = g_int_zero @ est.x_state[:, 0] if zones > 1 else 0.0

    rhs_0_base = (
        np.einsum("vi,vi->v", params.c_prev_x[:, 0, :], est.x_state)
        + params.c_out[:, 0] * float(t_out)
        + inter_core
        + geom.frac_core * q_exo
    )
    rhs_1_base = (
        np.einsum("vi,vi->v", params.c_prev_x[:, 1, :], est.x_state)
        + params.c_out[:, 1] * float(t_out)
        + geom.frac_perim * q_exo
    )

    c_air_off = CAP_AIR_HVAC * VAV_MIN_FLOW_FLOOR_M3S
    alpha = geom.alpha_diff_core
    one_minus_alpha = 1.0 - alpha
    a00_off = params.a2_base[:, 0, 0] + c_air_off * alpha
    a11_off = params.a2_base[:, 1, 1] + c_air_off * one_minus_alpha
    a01 = params.a2_base[:, 0, 1]
    det_off = np.maximum(a00_off * a11_off - a01 * a01, 1.0e-12)

    r0_off = rhs_0_base + c_air_off * alpha * float(t_out)
    r1_off = rhs_1_base + c_air_off * one_minus_alpha * float(t_out)
    t_core_off = (r0_off * a11_off - r1_off * a01) / det_off
    t_perim_off = (a00_off * r1_off - a01 * r0_off) / det_off
    t_bar_next_off = geom.frac_core * t_core_off + geom.frac_perim * t_perim_off
    eta0_off = (geom.frac_core * a11_off - geom.frac_perim * a01) / det_off

    j_off_zone = (
        w_0 * _s_exact_array(t_bar_next_off, low_0, high_0)
        + costate.lambda_t * t_bar_next_off
        + 0.5 * costate.mu_t * (t_bar_next_off - costate.t_star_next) ** 2
    )

    zone_needs_heat: np.ndarray | None = None
    if compute_heat_mask:
        t_bar_now = _air_temperature(est.x_state, geom)
        t_under = np.minimum(t_bar_next_off, t_bar_now) - 0.5
        t_heat_ref = np.where(
            costate.lambda_t < 0.0,
            costate.t_star_next,
            np.minimum(costate.t_star_next, 0.5 * (low_0 + high_0)),
        )
        zone_needs_heat = ((w_0 > 0.0) & (t_under < low_0)) | (
            (costate.lambda_t + costate.mu_t * (t_under - t_heat_ref)) < -1.0e-7
        )

    return _ZoneSchurPrecomp(
        q_exo=q_exo,
        rhs_0_base=rhs_0_base,
        rhs_1_base=rhs_1_base,
        w_0=w_0,
        low_0=low_0,
        high_0=high_0,
        t_core_off=t_core_off,
        t_perim_off=t_perim_off,
        t_bar_next_off=t_bar_next_off,
        eta0_off=eta0_off,
        j_off_zone=j_off_zone,
        ahu_zone_mask=ahu_zone_mask,
        zone_needs_heat=zone_needs_heat,
    )


def solve_boiler_setpoint_closed_form(
    q_coils_w: float,
    t_hw_now: float,
    t_out_now: float,
    lambda_gas: float,
    costate: CostateBundle,
    cfg: PhysROMConfig,
) -> tuple[float, float, float, float]:
    q_loss = BOILER_UA_LOSS_WK * max(0.0, t_hw_now - t_out_now)
    q_max = max(q_coils_w, 0.0) + q_loss + BOILER_MAX_BURN_EXCESS_W
    mu_hw = max(costate.mu_hw, 1.0e-6)
    q_burn = float(
        np.clip(
            q_coils_w
            + q_loss
            + BOILER_K_TANK_WK
            * (
                costate.t_hw_star_next
                - t_hw_now
                - (costate.lambda_hw + BOILER_K_TANK_WK * lambda_gas) / mu_hw
            ),
            0.0,
            q_max,
        )
    )
    no_nearby_heat = costate.q_heat_fut_max_3h_w <= 500.0
    if q_burn <= 1.0 and no_nearby_heat:
        q_burn = 0.0
        t_hw_next = t_hw_now + (q_burn - q_coils_w - q_loss) / BOILER_K_TANK_WK
        t_hw_sp = WATER_TEMP_MIN_K
    else:
        t_hw_next = t_hw_now + (q_burn - q_coils_w - q_loss) / BOILER_K_TANK_WK
        t_hw_sp = float(np.clip(t_hw_next, WATER_TEMP_MIN_K, WATER_TEMP_MAX_K))
        if no_nearby_heat:
            t_hw_sp = WATER_TEMP_MIN_K
    if 1.0 < q_burn < q_max - 1.0:
        pi_coil = float(lambda_gas)
    else:
        pi_coil = max(
            0.0,
            (-costate.lambda_hw + mu_hw * (costate.t_hw_star_next - t_hw_next))
            / BOILER_K_TANK_WK,
        )
    boiler_obj = (
        lambda_gas * q_burn
        + costate.lambda_hw * t_hw_next
        + 0.5 * mu_hw * (t_hw_next - costate.t_hw_star_next) ** 2
    )
    return t_hw_sp, q_burn, pi_coil, float(boiler_obj)


def _solve_vav_zones_vectorized(
    t_sup_mrv: np.ndarray,
    flow_scale_mv: np.ndarray,
    dp_bar: float | np.ndarray,
    t_hw_now: float,
    pi_coil: float | np.ndarray,
    lam_elec: float,
    zone_indices: np.ndarray,
    ahu_group_mask: np.ndarray | None,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    costate: CostateBundle,
    cfg: PhysROMConfig,
    precomp: _ZoneSchurPrecomp,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """High-speed vectorized VAV solver over (M, R, V_sel) supporting scalar or per-row dp_bar."""
    zones = np.asarray(zone_indices, dtype=np.int32)
    m_count, r_count, v_sel = t_sup_mrv.shape
    if v_sel == 0:
        empty = np.zeros((m_count, r_count, 0), dtype=np.float64)
        k_groups = ahu_group_mask.shape[0] if ahu_group_mask is not None else 1
        return (
            empty,
            empty.copy(),
            empty.copy(),
            empty.copy(),
            np.zeros((m_count, r_count, k_groups), dtype=np.float64),
            empty.copy(),
            empty.copy(),
        )

    alpha = geom.alpha_diff_core[zones]
    one_minus_alpha = 1.0 - alpha
    f_core = geom.frac_core[zones]
    f_perim = geom.frac_perim[zones]

    rhs_0_z = precomp.rhs_0_base[zones]
    rhs_1_z = precomp.rhs_1_base[zones]
    base_00 = params.a2_base[zones, 0, 0]
    base_01 = params.a2_base[zones, 0, 1]
    base_11 = params.a2_base[zones, 1, 1]

    w_0 = precomp.w_0
    lower = precomp.low_0
    upper = precomp.high_0

    lam_t_z = costate.lambda_t[zones]
    mu_t_z = costate.mu_t[zones]
    t_star_z = costate.t_star_next[zones]
    heat_mask_z = (
        precomp.zone_needs_heat[zones]
        if precomp.zone_needs_heat is not None
        else None
    )

    dp_vec = np.maximum(np.broadcast_to(np.asarray(dp_bar, dtype=np.float64), (m_count,)), 0.0)
    pi_vec = np.broadcast_to(np.asarray(pi_coil, dtype=np.float64), (m_count,))
    root_dp_m = np.sqrt(dp_vec)
    reheat_active = (
        bool(np.any(dp_vec > 0.0))
        and t_hw_now > SUPPLY_AIR_MIN_K
        and (heat_mask_z is None or bool(np.any(heat_mask_z)))
    )
    if reheat_active:
        m_q = CAP_WATER_PER_SQRT_BAR * root_dp_m[:, None, None] * np.maximum(0.0, t_hw_now - t_sup_mrv)
        pump_unit_m = lam_elec * PUMP_W_PER_VALVE_BAR32 * (dp_vec**1.5)
        linear_cost = pi_vec[:, None, None] * m_q + pump_unit_m[:, None, None]
    else:
        m_q = None
        linear_cost = None

    def evaluate_dampers(
        dampers_mrdv: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        flow_vals = np.maximum(
            dampers_mrdv * flow_scale_mv[:, None, None, :], VAV_MIN_FLOW_FLOOR_M3S
        )
        c_air = CAP_AIR_HVAC * flow_vals
        a00 = base_00[None, None, None, :] + c_air * alpha[None, None, None, :]
        a11 = base_11[None, None, None, :] + c_air * one_minus_alpha[None, None, None, :]
        a01 = base_01[None, None, None, :]
        det = np.maximum(a00 * a11 - a01 * a01, 1.0e-12)

        sup = t_sup_mrv[:, :, None, :]
        r0 = rhs_0_z[None, None, None, :] + c_air * alpha[None, None, None, :] * sup
        r1 = (
            rhs_1_z[None, None, None, :]
            + c_air * one_minus_alpha[None, None, None, :] * sup
        )
        t_core_zero = (r0 * a11 - r1 * a01) / det
        t_perim_zero = (a00 * r1 - a01 * r0) / det
        t_zero = (
            f_core[None, None, None, :] * t_core_zero
            + f_perim[None, None, None, :] * t_perim_zero
        )
        eta0 = (
            f_core[None, None, None, :] * a11 - f_perim[None, None, None, :] * a01
        ) / det

        if not reheat_active:
            s_ex = _s_exact_array(t_zero, lower, upper)
            diff_star = t_zero - t_star_z[None, None, None, :]
            obj_zero = (
                w_0 * s_ex
                + lam_t_z[None, None, None, :] * t_zero
                + (0.5 * mu_t_z[None, None, None, :]) * (diff_star * diff_star)
            )
            zeros = np.zeros_like(t_zero)
            return zeros, zeros, t_zero, obj_zero, t_core_zero, eta0

        d_t_core_dq = (
            alpha[None, None, None, :] * a11 - one_minus_alpha[None, None, None, :] * a01
        ) / det
        d_t_perim_dq = (
            a00 * one_minus_alpha[None, None, None, :] - a01 * alpha[None, None, None, :]
        ) / det
        gamma = (
            f_core[None, None, None, :] * d_t_core_dq
            + f_perim[None, None, None, :] * d_t_perim_dq
        )

        hw_avail = np.maximum(t_hw_now - sup, 0.0)
        headroom = np.maximum(VAV_MAX_DISCHARGE_K - sup, 0.0)
        sat_frac = np.divide(
            headroom,
            hw_avail,
            out=np.zeros_like(headroom),
            where=hw_avail > 0.0,
        )
        u_sat = np.minimum(
            1.0,
            c_air
            / (CAP_WATER_PER_SQRT_BAR * np.maximum(root_dp_m[:, None, None, None], 1.0e-12))
            * np.minimum(1.0, sat_frac),
        )
        u_sat = np.where(
            (sup >= VAV_MAX_DISCHARGE_K)
            | (sup >= t_hw_now)
            | (dp_vec[:, None, None, None] <= 0.0),
            0.0,
            u_sat,
        )
        if heat_mask_z is not None:
            u_sat = np.where(heat_mask_z[None, None, None, :], u_sat, 0.0)

        m_q_4d = m_q[:, :, None, :]
        kappa = gamma * m_q_4d
        u_sat = np.where(kappa <= 1.0e-15, 0.0, u_sat)
        inv_kappa = 1.0 / np.maximum(kappa, 1.0e-12)

        e1 = np.minimum(np.maximum((lower - 5.0 - t_zero) * inv_kappa, 0.0), u_sat)
        e4 = np.minimum(np.maximum((upper + 5.0 - t_zero) * inv_kappa, 0.0), u_sat)

        lam_4d = lam_t_z[None, None, None, :]
        mu_4d = mu_t_z[None, None, None, :]
        tstar_4d = t_star_z[None, None, None, :]
        lin_4d = linear_cost[:, :, None, :]

        t_mid_unc = tstar_4d - (lam_4d + lin_4d * inv_kappa) / mu_4d
        shift_t = (0.2 * w_0) / mu_4d
        t_in_opt = (
            np.minimum(np.maximum(t_mid_unc, lower), upper)
            + np.minimum(0.0, t_mid_unc + shift_t - lower)
            + np.maximum(0.0, t_mid_unc - shift_t - upper)
        )
        best_valve = np.minimum(
            np.maximum((t_in_opt - t_zero) * inv_kappa, e1), e4
        )
        best_temp = t_zero + kappa * best_valve
        s_in = np.maximum(0.0, np.maximum(lower - best_temp, best_temp - upper)) * 0.2
        diff_in = best_temp - tstar_4d
        best_obj = (
            w_0 * s_in
            + lam_4d * best_temp
            + (0.5 * mu_4d) * (diff_in * diff_in)
            + lin_4d * best_valve
        )

        if np.any(e1 > 0.0):
            kappa2 = kappa * kappa
            denom_out = np.maximum((0.08 * w_0 + mu_4d) * kappa2, 1.0e-15)
            base_grad = lam_4d + mu_4d * (t_zero - tstar_4d)
            u1 = np.minimum(
                np.maximum(
                    -(kappa * (base_grad + 0.08 * w_0 * (t_zero - (lower - 5.0))) + lin_4d)
                    / denom_out,
                    0.0,
                ),
                e1,
            )
            t1 = t_zero + kappa * u1
            d1 = (lower - 5.0) - t1
            diff1 = t1 - tstar_4d
            obj1 = (
                w_0 * (1.0 + 0.04 * (d1 * d1))
                + lam_4d * t1
                + (0.5 * mu_4d) * (diff1 * diff1)
                + lin_4d * u1
            )
            better1 = (e1 > 0.0) & (obj1 < best_obj)
            best_valve = np.where(better1, u1, best_valve)
            best_temp = np.where(better1, t1, best_temp)
            best_obj = np.where(better1, obj1, best_obj)

        if np.any(e4 < u_sat):
            kappa2 = kappa * kappa
            denom_out = np.maximum((0.08 * w_0 + mu_4d) * kappa2, 1.0e-15)
            base_grad = lam_4d + mu_4d * (t_zero - tstar_4d)
            u5 = np.minimum(
                np.maximum(
                    -(kappa * (base_grad + 0.08 * w_0 * (t_zero - (upper + 5.0))) + lin_4d)
                    / denom_out,
                    e4,
                ),
                u_sat,
            )
            t5 = t_zero + kappa * u5
            d5 = t5 - (upper + 5.0)
            diff5 = t5 - tstar_4d
            obj5 = (
                w_0 * (1.0 + 0.04 * (d5 * d5))
                + lam_4d * t5
                + (0.5 * mu_4d) * (diff5 * diff5)
                + lin_4d * u5
            )
            better5 = (e4 < u_sat) & (obj5 < best_obj)
            best_valve = np.where(better5, u5, best_valve)
            best_temp = np.where(better5, t5, best_temp)
            best_obj = np.where(better5, obj5, best_obj)

        best_q = m_q_4d * best_valve
        t_core_best = t_core_zero + d_t_core_dq * best_q
        return best_valve, best_q, best_temp, best_obj, t_core_best, eta0

    d_size = _DAMPER_GRID.size
    grid = np.broadcast_to(
        _DAMPER_GRID[None, None, :, None], (m_count, r_count, d_size, v_sel)
    )
    g_valve, g_q, g_temp, g_obj, g_tcore, g_eta0 = evaluate_dampers(grid)
    best_d_idx = np.argmin(g_obj, axis=2)

    m_grid = np.arange(m_count)[:, None, None]
    r_grid = np.arange(r_count)[None, :, None]
    v_grid = np.arange(v_sel)[None, None, :]

    best_damper = _DAMPER_GRID[best_d_idx].copy()
    best_valve = g_valve[m_grid, r_grid, best_d_idx, v_grid]
    best_q = g_q[m_grid, r_grid, best_d_idx, v_grid]
    best_temp = g_temp[m_grid, r_grid, best_d_idx, v_grid]
    best_obj = g_obj[m_grid, r_grid, best_d_idx, v_grid]
    best_tcore = g_tcore[m_grid, r_grid, best_d_idx, v_grid]
    best_eta0 = g_eta0[m_grid, r_grid, best_d_idx, v_grid]

    left_d = _DAMPER_GRID[np.maximum(best_d_idx - 1, 0)]
    right_d = _DAMPER_GRID[np.minimum(best_d_idx + 1, d_size - 1)]

    d_pair = np.empty((m_count, r_count, 2, v_sel), dtype=np.float64)
    for _ in range(cfg.vav_damper_refine_iters):
        span = right_d - left_d
        d1 = right_d - _GOLDEN_RATIO * span
        d2 = left_d + _GOLDEN_RATIO * span
        d_pair[:, :, 0, :] = d1
        d_pair[:, :, 1, :] = d2
        r_valve, r_q, r_temp, r_obj, r_tcore, r_eta0 = evaluate_dampers(d_pair)

        left_better = r_obj[:, :, 0, :] <= r_obj[:, :, 1, :]
        cand_d = np.where(left_better, d1, d2)
        cand_obj = np.where(left_better, r_obj[:, :, 0, :], r_obj[:, :, 1, :])
        cand_valve = np.where(left_better, r_valve[:, :, 0, :], r_valve[:, :, 1, :])
        cand_q = np.where(left_better, r_q[:, :, 0, :], r_q[:, :, 1, :])
        cand_temp = np.where(left_better, r_temp[:, :, 0, :], r_temp[:, :, 1, :])
        cand_tcore = np.where(left_better, r_tcore[:, :, 0, :], r_tcore[:, :, 1, :])
        cand_eta0 = np.where(left_better, r_eta0[:, :, 0, :], r_eta0[:, :, 1, :])

        right_d = np.where(left_better, d2, right_d)
        left_d = np.where(left_better, left_d, d1)

        improved = cand_obj < best_obj
        best_damper = np.where(improved, cand_d, best_damper)
        best_obj = np.where(improved, cand_obj, best_obj)
        best_valve = np.where(improved, cand_valve, best_valve)
        best_q = np.where(improved, cand_q, best_q)
        best_temp = np.where(improved, cand_temp, best_temp)
        best_tcore = np.where(improved, cand_tcore, best_tcore)
        best_eta0 = np.where(improved, cand_eta0, best_eta0)

    flow = np.maximum(best_damper * flow_scale_mv[:, None, :], VAV_MIN_FLOW_FLOOR_M3S)
    if ahu_group_mask is None:
        total_flow_mrk = np.sum(flow, axis=2, keepdims=True)
        over_flow_mrk = total_flow_mrk > AHU_MAX_FLOW_M3S
        any_over = bool(np.any(over_flow_mrk))
    else:
        total_flow_mrk = flow @ ahu_group_mask.T
        over_flow_mrk = total_flow_mrk > AHU_MAX_FLOW_M3S
        any_over = bool(np.any(over_flow_mrk))

    if any_over:
        zone_temps = _air_temperature(est.x_state, geom)[zones]
        dev = np.maximum(lower - zone_temps, 0.0) + np.maximum(zone_temps - upper, 0.0)
        red_weight = 1.0 / (1.0 + dev)
        reducible = np.maximum(flow - VAV_MIN_DAMPER * flow_scale_mv[:, None, :], 0.0)
        if ahu_group_mask is None:
            excess_mrv = np.maximum(total_flow_mrk - AHU_MAX_FLOW_M3S, 0.0)
            w_sum = max(float(np.sum(red_weight)), 1.0e-9)
            reduction = np.minimum(reducible, excess_mrv * (red_weight[None, None, :] / w_sum))
            over_mrv = np.broadcast_to(over_flow_mrk, flow.shape)
        else:
            excess_mrk = np.maximum(total_flow_mrk - AHU_MAX_FLOW_M3S, 0.0)
            w_per_k = np.maximum(ahu_group_mask @ red_weight, 1.0e-9)
            norm_excess_mrk = excess_mrk / w_per_k[None, None, :]
            reduction = np.minimum(
                reducible,
                (norm_excess_mrk @ ahu_group_mask) * red_weight[None, None, :],
            )
            over_mrv = (over_flow_mrk.astype(np.float64) @ ahu_group_mask) > 0.5

        capped_flow = flow - reduction
        safe_scale = np.maximum(flow_scale_mv[:, None, :], 1.0e-9)
        reduced_damper = np.minimum(np.maximum(capped_flow / safe_scale, VAV_MIN_DAMPER), 1.0)
        best_damper = np.where(over_mrv, reduced_damper, best_damper)
        c_valve, c_q, c_temp, c_obj, c_tcore, c_eta0 = evaluate_dampers(
            best_damper[:, :, None, :]
        )
        best_valve = np.where(over_mrv, c_valve[:, :, 0, :], best_valve)
        best_q = np.where(over_mrv, c_q[:, :, 0, :], best_q)
        best_temp = np.where(over_mrv, c_temp[:, :, 0, :], best_temp)
        best_obj = np.where(over_mrv, c_obj[:, :, 0, :], best_obj)
        best_tcore = np.where(over_mrv, c_tcore[:, :, 0, :], best_tcore)
        best_eta0 = np.where(over_mrv, c_eta0[:, :, 0, :], best_eta0)

    if ahu_group_mask is None:
        obj_mrk = np.sum(best_obj, axis=2, keepdims=True)
    else:
        obj_mrk = best_obj @ ahu_group_mask.T

    return (
        best_damper,
        best_valve,
        best_temp,
        best_q,
        obj_mrk,
        best_tcore,
        best_eta0,
    )


def _solve_vav_exact_rhdr0_multi(
    t_sup_values: np.ndarray,
    p_st_a: float,
    dp_bar: float,
    t_hw_now: float,
    pi_coil: float,
    lam_elec: float,
    zone_slice: np.ndarray,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    costate: CostateBundle,
    fc: Forecast24hBundle,
    idx: IndexMaps,
    cfg: PhysROMConfig,
    precomp: _ZoneSchurPrecomp | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    zones = np.asarray(zone_slice, dtype=np.int32)
    supplies = np.asarray(t_sup_values, dtype=np.float64).reshape(-1)
    r_count = supplies.size
    if zones.size == 0:
        empty = np.zeros((r_count, 0), dtype=np.float64)
        return empty, empty.copy(), empty.copy(), empty.copy(), np.zeros(r_count, dtype=np.float64)
    if precomp is None:
        precomp = _precompute_zone_schur_terms(
            float(fc.t_out_eff[0]),
            bool(fc.comfort_active[0]),
            est,
            params,
            geom,
            fc,
            costate,
            idx,
        )
    t_sup_mrv = np.broadcast_to(supplies[None, :, None], (1, r_count, zones.size))
    flow_scale_mv = np.full(
        (1, zones.size),
        VAV_MAX_FLOW_M3S * math.sqrt(max(float(p_st_a), 0.0) / 2000.0),
        dtype=np.float64,
    )
    dampers, valves, temps, qs, obj_mrk, _, _ = _solve_vav_zones_vectorized(
        t_sup_mrv,
        flow_scale_mv,
        dp_bar,
        t_hw_now,
        pi_coil,
        lam_elec,
        zones,
        None,
        est,
        params,
        geom,
        costate,
        cfg,
        precomp,
    )
    return dampers[0], valves[0], temps[0], qs[0], obj_mrk[0, :, 0]


def solve_vav_exact_rhdr0(
    t_sup_a: float,
    p_st_a: float,
    dp_bar: float,
    t_hw_now: float,
    pi_coil: float,
    lam_elec: float,
    zone_slice: np.ndarray,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    costate: CostateBundle,
    fc: Forecast24hBundle,
    idx: IndexMaps,
    cfg: PhysROMConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    damper, valve, next_temp, q_reheat, objective = _solve_vav_exact_rhdr0_multi(
        np.asarray([t_sup_a], dtype=np.float64),
        p_st_a,
        dp_bar,
        t_hw_now,
        pi_coil,
        lam_elec,
        zone_slice,
        est,
        params,
        geom,
        costate,
        fc,
        idx,
        cfg,
    )
    return damper[0], valve[0], next_temp[0], q_reheat[0], float(objective[0])


def _halton(index: int, base: int) -> float:
    fraction = 1.0
    value = 0.0
    while index > 0:
        fraction /= base
        index, digit = divmod(index, base)
        value += fraction * digit
    return value


def _ahu_evaluate_batch(
    t_sp_vec: np.ndarray,
    p_st_vec: np.ndarray,
    a_idx: int,
    dp_bar: float,
    pi_coil: float,
    t_ret: float,
    t_out: float,
    t_hw_now: float,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    costate: CostateBundle,
    fc: Forecast24hBundle,
    idx: IndexMaps,
    cfg: PhysROMConfig,
    precomp: _ZoneSchurPrecomp,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Vectorized single-AHU evaluation of M (T_sp, P_st) candidates across 3 economizer modes."""
    t_sp = np.asarray(t_sp_vec, dtype=np.float64).reshape(-1)
    p_st = np.asarray(p_st_vec, dtype=np.float64).reshape(-1)
    m_count = t_sp.size
    zones = idx.ahu_zone_slices[a_idx]
    v_a = zones.size

    if abs(t_ret - t_out) > 1.0e-9:
        mix_ratio = np.minimum(np.maximum((t_sp - t_out) / (t_ret - t_out), 0.0), AHU_MAX_RECIRC)
    else:
        mix_ratio = np.zeros(m_count, dtype=np.float64)

    recirc_mr = np.empty((m_count, 3), dtype=np.float64)
    recirc_mr[:, 0] = 0.0
    recirc_mr[:, 1] = mix_ratio
    recirc_mr[:, 2] = AHU_MAX_RECIRC

    t_mix_mr = recirc_mr * t_ret + (1.0 - recirc_mr) * t_out
    t_sup_mr = np.minimum(t_mix_mr, t_sp[:, None])
    t_sup_mrv = np.broadcast_to(t_sup_mr[:, :, None], (m_count, 3, v_a))

    flow_scale_m = VAV_MAX_FLOW_M3S * np.sqrt(np.maximum(p_st, 0.0) / 2000.0)
    flow_scale_mv = np.broadcast_to(flow_scale_m[:, None], (m_count, v_a))
    lam_elec = float(fc.lambda_elec[0])

    dampers, valves, next_temps, q_reheats, zone_obj_mr1, t_cores, eta0s = (
        _solve_vav_zones_vectorized(
            t_sup_mrv,
            flow_scale_mv,
            dp_bar,
            t_hw_now,
            pi_coil,
            lam_elec,
            zones,
            None,
            est,
            params,
            geom,
            costate,
            cfg,
            precomp,
        )
    )
    zone_objs = zone_obj_mr1[:, :, 0]
    flows = np.maximum(dampers * flow_scale_m[:, None, None], VAV_MIN_FLOW_FLOOR_M3S)
    total_flow = np.sum(flows, axis=2)

    cooling_w = (
        total_flow * CAP_AIR_HVAC * np.maximum(0.0, t_mix_mr - t_sup_mr) / AHU_COOLING_COP
    )
    fan_w = (2.0 - recirc_mr) * total_flow * p_st[:, None] / AHU_FAN_EFF
    ahu_elec_cost = lam_elec * (cooling_w + fan_w)
    total_obj_mr = ahu_elec_cost + zone_objs

    best_r_idx = np.argmin(total_obj_mr, axis=1)
    m_idx = np.arange(m_count)

    return (
        total_obj_mr[m_idx, best_r_idx],
        recirc_mr[m_idx, best_r_idx],
        dampers[m_idx, best_r_idx],
        valves[m_idx, best_r_idx],
        next_temps[m_idx, best_r_idx],
        q_reheats[m_idx, best_r_idx],
        t_cores[m_idx, best_r_idx],
        eta0s[m_idx, best_r_idx],
        t_sup_mr[m_idx, best_r_idx],
        flows[m_idx, best_r_idx],
        ahu_elec_cost[m_idx, best_r_idx],
    )


def _evaluate_all_ahus_population(
    t_sp_mk: np.ndarray,
    p_st_mk: np.ndarray,
    t_ret_mk: np.ndarray,
    dp_bar: float | np.ndarray,
    pi_coil: float | np.ndarray,
    t_out: float,
    t_hw_now: float,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    costate: CostateBundle,
    fc: Forecast24hBundle,
    idx: IndexMaps,
    cfg: PhysROMConfig,
    precomp: _ZoneSchurPrecomp,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Simultaneous evaluation of M candidates across ALL K AHUs and V zones in one tensor pass."""
    m_count, k_count = t_sp_mk.shape
    v_count = idx.V
    z2a = idx.zone_to_ahu
    ahu_mask = precomp.ahu_zone_mask
    t_ret_2d = (
        t_ret_mk[None, :] if t_ret_mk.ndim == 1 else t_ret_mk
    )

    denom = t_ret_2d - t_out
    mix_ratio_mk = np.where(
        np.abs(denom) > 1.0e-9,
        np.minimum(
            np.maximum(
                (t_sp_mk - t_out) / np.where(np.abs(denom) > 1.0e-9, denom, 1.0),
                0.0,
            ),
            AHU_MAX_RECIRC,
        ),
        0.0,
    )
    recirc_mrk = np.empty((m_count, 3, k_count), dtype=np.float64)
    recirc_mrk[:, 0, :] = 0.0
    recirc_mrk[:, 1, :] = mix_ratio_mk
    recirc_mrk[:, 2, :] = AHU_MAX_RECIRC

    t_mix_mrk = recirc_mrk * t_ret_2d[:, None, :] + (1.0 - recirc_mrk) * t_out
    t_sup_mrk = np.minimum(t_mix_mrk, t_sp_mk[:, None, :])

    t_sup_mrv = t_sup_mrk[:, :, z2a] if v_count > 0 else np.zeros((m_count, 3, 0), dtype=np.float64)
    flow_scale_mk = VAV_MAX_FLOW_M3S * np.sqrt(np.maximum(p_st_mk, 0.0) / 2000.0)
    flow_scale_mv = flow_scale_mk[:, z2a] if v_count > 0 else np.zeros((m_count, 0), dtype=np.float64)
    lam_elec = float(fc.lambda_elec[0])

    dampers, valves, next_temps, q_reheats, zone_obj_mrk, t_cores, eta0s = (
        _solve_vav_zones_vectorized(
            t_sup_mrv,
            flow_scale_mv,
            dp_bar,
            t_hw_now,
            pi_coil,
            lam_elec,
            np.arange(v_count, dtype=np.int32),
            ahu_mask,
            est,
            params,
            geom,
            costate,
            cfg,
            precomp,
        )
    )

    flows_mrv = np.maximum(dampers * flow_scale_mv[:, None, :], VAV_MIN_FLOW_FLOOR_M3S)
    total_flow_mrk = flows_mrv @ ahu_mask.T if v_count > 0 else np.zeros((m_count, 3, k_count), dtype=np.float64)

    cooling_w = (
        total_flow_mrk * CAP_AIR_HVAC * np.maximum(0.0, t_mix_mrk - t_sup_mrk) / AHU_COOLING_COP
    )
    fan_w = (2.0 - recirc_mrk) * total_flow_mrk * p_st_mk[:, None, :] / AHU_FAN_EFF
    ahu_elec_mrk = lam_elec * (cooling_w + fan_w)
    total_obj_mrk = ahu_elec_mrk + zone_obj_mrk

    best_r_mk = np.argmin(total_obj_mrk, axis=1)
    m_grid = np.arange(m_count)[:, None]
    k_grid = np.arange(k_count)[None, :]

    best_obj_mk = total_obj_mrk[m_grid, best_r_mk, k_grid]
    best_recirc_mk = recirc_mrk[m_grid, best_r_mk, k_grid]
    best_tsup_mk = t_sup_mrk[m_grid, best_r_mk, k_grid]
    best_elec_mk = ahu_elec_mrk[m_grid, best_r_mk, k_grid]

    if v_count > 0:
        best_r_mv = best_r_mk[:, z2a]
        v_grid = np.arange(v_count)[None, :]
        best_dampers_mv = dampers[m_grid, best_r_mv, v_grid]
        best_valves_mv = valves[m_grid, best_r_mv, v_grid]
        best_temps_mv = next_temps[m_grid, best_r_mv, v_grid]
        best_qs_mv = q_reheats[m_grid, best_r_mv, v_grid]
        best_tcores_mv = t_cores[m_grid, best_r_mv, v_grid]
        best_eta0s_mv = eta0s[m_grid, best_r_mv, v_grid]
        best_flows_mv = flows_mrv[m_grid, best_r_mv, v_grid]
    else:
        empty_mv = np.zeros((m_count, 0), dtype=np.float64)
        best_dampers_mv = empty_mv
        best_valves_mv = empty_mv.copy()
        best_temps_mv = empty_mv.copy()
        best_qs_mv = empty_mv.copy()
        best_tcores_mv = empty_mv.copy()
        best_eta0s_mv = empty_mv.copy()
        best_flows_mv = empty_mv.copy()

    return (
        best_obj_mk,
        best_recirc_mk,
        best_dampers_mv,
        best_valves_mv,
        best_temps_mv,
        best_qs_mv,
        best_tcores_mv,
        best_eta0s_mv,
        best_tsup_mk,
        best_flows_mv,
        best_elec_mk,
    )


def _solve_multi_dp_all_ahus_micro_de_2d(
    dp_candidates: np.ndarray,
    pi_coils: np.ndarray,
    t_ret_init: float,
    prev_t_sp: np.ndarray,
    prev_p_st: np.ndarray,
    t_out: float,
    t_hw_now: float,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    costate: CostateBundle,
    fc: Forecast24hBundle,
    idx: IndexMaps,
    cfg: PhysROMConfig,
    precomp: _ZoneSchurPrecomp,
) -> list[list[_AHUOnSolution]]:
    """Simultaneous Batched Micro-DE 2D across ALL N_dp pressure levels and ALL K AHUs at once."""
    n_dp = dp_candidates.size
    k_count = idx.K
    if k_count == 0 or n_dp == 0:
        return [[] for _ in range(n_dp)]

    zone_air = _air_temperature(est.x_state, geom)
    mean_zone = np.empty(k_count, dtype=np.float64)
    max_zone = np.empty(k_count, dtype=np.float64)
    min_zone = np.empty(k_count, dtype=np.float64)
    t_ret_k = np.empty(k_count, dtype=np.float64)
    for a_i in range(k_count):
        z_a = idx.ahu_zone_slices[a_i]
        if z_a.size:
            z_temps = zone_air[z_a]
            mz = float(np.mean(z_temps))
            max_zone[a_i] = float(np.max(z_temps))
            min_zone[a_i] = float(np.min(z_temps))
        else:
            mz = 293.15
            max_zone[a_i] = 293.15
            min_zone[a_i] = 293.15
        mean_zone[a_i] = mz
        local_ret = mz if z_a.size else float(t_ret_init)
        t_ret_k[a_i] = 0.5 * float(t_ret_init) + 0.5 * local_ret

    cold_mix = 0.70 * t_ret_k + 0.30 * t_out <= SUPPLY_AIR_MIN_K
    compress_dp = (
        n_dp > 2
        and float(dp_candidates[0]) <= 0.0
        and bool(np.all(dp_candidates[1:] > 0.0))
    )
    if compress_dp:
        dp_geom = math.sqrt(
            float(np.min(dp_candidates[1:]) * np.max(dp_candidates[1:]))
        )
        de_dp = np.asarray([float(dp_candidates[0]), dp_geom], dtype=np.float64)
        de_pi = np.asarray(
            [float(pi_coils[0]), float(np.mean(pi_coils[1:]))], dtype=np.float64
        )
    else:
        de_dp = dp_candidates
        de_pi = pi_coils
    n_de = de_dp.size

    if np.all(cold_mix):
        p_base = np.linspace(AHU_MIN_SP_PA, AHU_MAX_SP_PA, 5, dtype=np.float64)
        p_grid = np.broadcast_to(p_base[None, :, None], (n_de, 5, k_count)).reshape(n_de * 5, k_count)
        t_grid = np.full((n_de * 5, k_count), SUPPLY_AIR_MAX_K, dtype=np.float64)
        dp_rep5 = np.repeat(de_dp, 5)
        pi_rep5 = np.repeat(de_pi, 5)
        objs_5, *_ = _evaluate_all_ahus_population(
            t_grid, p_grid, t_ret_k, dp_rep5, pi_rep5, t_out, t_hw_now,
            est, params, geom, costate, fc, idx, cfg, precomp,
        )
        objs_dp5k = objs_5.reshape(n_de, 5, k_count)
        best_i = np.argmin(objs_dp5k, axis=1)
        dp_idx = np.arange(n_de)[:, None]
        k_idx = np.arange(k_count)[None, :]
        best_p = p_base[best_i].copy()
        best_f = objs_dp5k[dp_idx, best_i, k_idx].copy()
        p_left = np.maximum(AHU_MIN_SP_PA, best_p - 200.0)
        p_right = np.minimum(AHU_MAX_SP_PA, best_p + 200.0)
        t_pair = np.full((n_de * 2, k_count), SUPPLY_AIR_MAX_K, dtype=np.float64)
        dp_rep2 = np.repeat(de_dp, 2)
        pi_rep2 = np.repeat(de_pi, 2)
        for _ in range(cfg.vav_damper_refine_iters):
            p1 = p_left + 0.382 * (p_right - p_left)
            p2 = p_left + 0.618 * (p_right - p_left)
            p_pair = np.stack((p1, p2), axis=1).reshape(n_de * 2, k_count)
            r_objs, *_ = _evaluate_all_ahus_population(
                t_pair, p_pair, t_ret_k, dp_rep2, pi_rep2, t_out, t_hw_now,
                est, params, geom, costate, fc, idx, cfg, precomp,
            )
            r_dp2k = r_objs.reshape(n_de, 2, k_count)
            left_win = r_dp2k[:, 0, :] <= r_dp2k[:, 1, :]
            p_right = np.where(left_win, p2, p_right)
            p_left = np.where(left_win, p_left, p1)
            cand_f = np.where(left_win, r_dp2k[:, 0, :], r_dp2k[:, 1, :])
            cand_p = np.where(left_win, p1, p2)
            imp = cand_f < best_f
            best_f = np.where(imp, cand_f, best_f)
            best_p = np.where(imp, cand_p, best_p)
        t_sp_de = np.full((n_de, k_count), SUPPLY_AIR_MAX_K, dtype=np.float64)
        p_st_de = best_p
    else:
        pop_size = max(2, int(cfg.micro_de_pop))
        t_mix_free = 0.70 * t_ret_k + 0.30 * t_out
        p_min_cool = np.clip(
            200.0 + 180.0 * np.maximum(0.0, max_zone - idx.comfort_temp_window[1]),
            200.0,
            1200.0,
        )
        p_worst = np.clip(
            400.0 + 500.0 * np.maximum(0.0, max_zone - idx.comfort_temp_window[1] + 0.5),
            400.0,
            2000.0,
        )
        p_heat = np.clip(
            500.0 + 200.0 * np.maximum(0.0, idx.comfort_temp_window[0] - min_zone),
            200.0,
            2000.0,
        )
        base_t = np.zeros((max(8, pop_size), k_count), dtype=np.float64)
        base_p = np.zeros((max(8, pop_size), k_count), dtype=np.float64)
        base_t[0] = prev_t_sp
        base_p[0] = prev_p_st
        base_t[1] = t_mix_free
        base_p[1] = p_min_cool
        base_t[2] = SUPPLY_AIR_MIN_K
        base_p[2] = p_worst
        base_t[3] = SUPPLY_AIR_MIN_K
        base_p[3] = AHU_MIN_SP_PA
        base_t[4] = SUPPLY_AIR_MAX_K
        base_p[4] = p_heat
        for i in range(5, max(8, pop_size)):
            h_idx = i - 4
            base_t[i] = SUPPLY_AIR_MIN_K + 20.0 * _halton(h_idx, 2)
            base_p[i] = 200.0 + 1800.0 * _halton(h_idx, 3)

        init_t = np.clip(base_t[:pop_size], SUPPLY_AIR_MIN_K, SUPPLY_AIR_MAX_K)
        init_p = np.clip(base_p[:pop_size], AHU_MIN_SP_PA, AHU_MAX_SP_PA)
        if np.any(cold_mix):
            init_t[:, cold_mix] = SUPPLY_AIR_MAX_K
            init_p[: min(5, pop_size), cold_mix] = np.linspace(
                AHU_MIN_SP_PA, AHU_MAX_SP_PA, min(5, pop_size)
            )[:, None]

        pop_t = np.broadcast_to(init_t[None, :, :], (n_de, pop_size, k_count)).copy()
        pop_p = np.broadcast_to(init_p[None, :, :], (n_de, pop_size, k_count)).copy()
        dp_rep = np.repeat(de_dp, pop_size)
        pi_rep = np.repeat(de_pi, pop_size)

        fit_flat, *_ = _evaluate_all_ahus_population(
            pop_t.reshape(n_de * pop_size, k_count),
            pop_p.reshape(n_de * pop_size, k_count),
            t_ret_k,
            dp_rep,
            pi_rep,
            t_out,
            t_hw_now,
            est,
            params,
            geom,
            costate,
            fc,
            idx,
            cfg,
            precomp,
        )
        fitness = fit_flat.reshape(n_de, pop_size, k_count)

        pbest_count = max(2, int(math.ceil(0.2 * pop_size)))
        ind_idx = np.arange(pop_size)
        dp_grid = np.arange(n_de)[:, None, None]
        k_grid = np.arange(k_count)[None, None, :]

        for generation in range(cfg.micro_de_gens):
            order = np.argsort(fitness, axis=1, kind="stable")
            r1 = (ind_idx + 1 + generation) % pop_size
            r1 = np.where(r1 == ind_idx, (r1 + 1) % pop_size, r1)
            r2 = (ind_idx + 4 + generation) % pop_size
            r2 = np.where((r2 == ind_idx) | (r2 == r1), (r2 + 1) % pop_size, r2)
            r2 = np.where((r2 == ind_idx) | (r2 == r1), (r2 + 1) % pop_size, r2)

            pbest_rows = order[:, (generation + ind_idx) % pbest_count, :]
            pbest_t = pop_t[dp_grid, pbest_rows, k_grid]
            pbest_p = pop_p[dp_grid, pbest_rows, k_grid]

            mut_t = np.minimum(
                np.maximum(
                    pop_t + cfg.micro_de_f * (pbest_t - pop_t + pop_t[:, r1, :] - pop_t[:, r2, :]),
                    SUPPLY_AIR_MIN_K,
                ),
                SUPPLY_AIR_MAX_K,
            )
            mut_p = np.minimum(
                np.maximum(
                    pop_p + cfg.micro_de_f * (pbest_p - pop_p + pop_p[:, r1, :] - pop_p[:, r2, :]),
                    AHU_MIN_SP_PA,
                ),
                AHU_MAX_SP_PA,
            )
            if np.any(cold_mix):
                mut_t[:, :, cold_mix] = SUPPLY_AIR_MAX_K

            trial_t = pop_t.copy()
            trial_p = pop_p.copy()
            for ind in range(pop_size):
                seed_idx = 1 + generation * pop_size + ind
                cross0 = _halton(seed_idx, 2) < cfg.micro_de_cr
                cross1 = _halton(seed_idx, 3) < cfg.micro_de_cr
                if (ind + generation) % 2 == 0:
                    cross0 = True
                else:
                    cross1 = True
                if cross0:
                    trial_t[:, ind, :] = mut_t[:, ind, :]
                if cross1:
                    trial_p[:, ind, :] = mut_p[:, ind, :]

            tfit_flat, *_ = _evaluate_all_ahus_population(
                trial_t.reshape(n_de * pop_size, k_count),
                trial_p.reshape(n_de * pop_size, k_count),
                t_ret_k,
                dp_rep,
                pi_rep,
                t_out,
                t_hw_now,
                est,
                params,
                geom,
                costate,
                fc,
                idx,
                cfg,
                precomp,
            )
            trial_fit = tfit_flat.reshape(n_de, pop_size, k_count)
            imp = trial_fit <= fitness
            pop_t = np.where(imp, trial_t, pop_t)
            pop_p = np.where(imp, trial_p, pop_p)
            fitness = np.where(imp, trial_fit, fitness)

        best_row = np.argmin(fitness, axis=1)
        dp_2d = np.arange(n_de)[:, None]
        k_2d = np.arange(k_count)[None, :]
        t_sp_de = pop_t[dp_2d, best_row, k_2d]
        p_st_de = pop_p[dp_2d, best_row, k_2d]

    if compress_dp:
        t_sp_opt = np.empty((n_dp, k_count), dtype=np.float64)
        p_st_opt = np.empty((n_dp, k_count), dtype=np.float64)
        t_sp_opt[0] = t_sp_de[0]
        p_st_opt[0] = p_st_de[0]
        t_sp_opt[1:] = t_sp_de[1]
        p_st_opt[1:] = p_st_de[1]
    else:
        t_sp_opt = t_sp_de
        p_st_opt = p_st_de

    t_ret_fp = np.broadcast_to(t_ret_k[None, :], (n_dp, k_count)).copy()
    n_fp = max(1, int(cfg.recirc_fp_iters) + 1)
    for fp_step in range(n_fp):
        (
            best_obj_mk,
            best_recirc_mk,
            best_dampers_mv,
            best_valves_mv,
            best_temps_mv,
            best_qs_mv,
            best_tcores_mv,
            best_eta0s_mv,
            best_tsup_mk,
            best_flows_mv,
            best_elec_mk,
        ) = _evaluate_all_ahus_population(
            t_sp_opt,
            p_st_opt,
            t_ret_fp,
            dp_candidates,
            pi_coils,
            t_out,
            t_hw_now,
            est,
            params,
            geom,
            costate,
            fc,
            idx,
            cfg,
            precomp,
        )
        if fp_step + 1 < n_fp and idx.V > 0:
            num = (best_flows_mv * zone_air[None, :]) @ precomp.ahu_zone_mask.T
            den = best_flows_mv @ precomp.ahu_zone_mask.T
            t_ret_fp = np.where(den > 1.0e-9, num / np.maximum(den, 1.0e-9), t_ret_fp)

    all_solutions: list[list[_AHUOnSolution]] = []
    lam_e0 = float(fc.lambda_elec[0])
    for d_i in range(n_dp):
        dp_pos = max(float(dp_candidates[d_i]), 0.0)
        pump_factor = lam_e0 * PUMP_W_PER_VALVE_BAR32 * (dp_pos**1.5)
        sols_d: list[_AHUOnSolution] = []
        for a_i in range(k_count):
            z_a = idx.ahu_zone_slices[a_i]
            valves_a = best_valves_mv[d_i, z_a]
            pump_cost_a = pump_factor * float(np.sum(valves_a)) if z_a.size else 0.0
            sols_d.append(
                _AHUOnSolution(
                    t_sp=float(t_sp_opt[d_i, a_i]),
                    p_st=float(p_st_opt[d_i, a_i]),
                    recirc=float(best_recirc_mk[d_i, a_i]),
                    dampers=best_dampers_mv[d_i, z_a],
                    valves=valves_a,
                    j_on_lagrangian=float(best_obj_mk[d_i, a_i]),
                    t_bar_next=best_temps_mv[d_i, z_a],
                    t_core_next=best_tcores_mv[d_i, z_a],
                    eta0=best_eta0s_mv[d_i, z_a],
                    q_reheat=best_qs_mv[d_i, z_a],
                    t_sup=float(best_tsup_mk[d_i, a_i]),
                    flows=best_flows_mv[d_i, z_a],
                    elec_cost=float(best_elec_mk[d_i, a_i]) + pump_cost_a,
                )
            )
        all_solutions.append(sols_d)
    return all_solutions


def _solve_all_ahus_micro_de_2d(
    dp_bar: float,
    pi_coil: float,
    t_ret_init: float,
    prev_t_sp: np.ndarray,
    prev_p_st: np.ndarray,
    t_out: float,
    t_hw_now: float,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    costate: CostateBundle,
    fc: Forecast24hBundle,
    idx: IndexMaps,
    cfg: PhysROMConfig,
    precomp: _ZoneSchurPrecomp,
) -> list[_AHUOnSolution]:
    return _solve_multi_dp_all_ahus_micro_de_2d(
        np.asarray([float(dp_bar)], dtype=np.float64),
        np.asarray([float(pi_coil)], dtype=np.float64),
        t_ret_init,
        prev_t_sp,
        prev_p_st,
        t_out,
        t_hw_now,
        est,
        params,
        geom,
        costate,
        fc,
        idx,
        cfg,
        precomp,
    )[0]


def solve_ahu_micro_de_2d(
    a_idx: int,
    dp_bar: float,
    pi_coil: float,
    t_ret_init: float,
    prev_t_sp: float,
    prev_p_st: float,
    t_out: float,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    costate: CostateBundle,
    fc: Forecast24hBundle,
    idx: IndexMaps,
    cfg: PhysROMConfig,
    t_hw_now: float | None = None,
) -> tuple[float, float, float, np.ndarray, np.ndarray, float]:
    hw_temp = costate.t_hw_star_next if t_hw_now is None else float(t_hw_now)
    precomp = _precompute_zone_schur_terms(
        t_out,
        bool(fc.comfort_active[0]),
        est,
        params,
        geom,
        fc,
        costate,
        idx,
    )
    prev_t_arr = np.full(idx.K, float(prev_t_sp), dtype=np.float64)
    prev_p_arr = np.full(idx.K, float(prev_p_st), dtype=np.float64)
    sol = _solve_all_ahus_micro_de_2d(
        dp_bar,
        pi_coil,
        t_ret_init,
        prev_t_arr,
        prev_p_arr,
        t_out,
        hw_temp,
        est,
        params,
        geom,
        costate,
        fc,
        idx,
        cfg,
        precomp,
    )[a_idx]
    return (
        sol.t_sp,
        sol.p_st,
        sol.recirc,
        sol.dampers.copy(),
        sol.valves.copy(),
        sol.j_on_lagrangian,
    )


def solve_exact_bilinear_plant_minlp(
    dec: DecodedObs,
    est: EstimatorState5Node,
    params: ZoneLTI5StateParams,
    geom: PROMGeometry5State,
    fc: Forecast24hBundle,
    costate: CostateBundle,
    prev_plant: PlantDecision | None,
    idx: IndexMaps,
    cfg: PhysROMConfig,
    fsm_state: PlantFSMState | None = None,
) -> PlantDecision:
    if cfg.use_closed_form_plant and costate.z_blk_fut is not None:
        return solve_plant_closed_form_v3(
            dec,
            est,
            params,
            geom,
            fc,
            costate,
            prev_plant,
            idx,
            cfg,
            fsm_state=fsm_state,
        )
    t_out = float(dec.t_out_mean_k)
    t_bar_now = _air_temperature(est.x_state, geom)
    t_ret = float(np.mean(t_bar_now)) if t_bar_now.size else 293.15
    lambda_gas = float(fc.lambda_gas[0])

    precomp = _precompute_zone_schur_terms(
        t_out,
        dec.comfort_now,
        est,
        params,
        geom,
        fc,
        costate,
        idx,
        compute_heat_mask=True,
    )
    if idx.V > 0:
        new_t_star = costate.t_star_next
        new_lambda_t = costate.lambda_t
        new_mu_t = costate.mu_t
        costate_updated = False
        if precomp.w_0 > 0.0:
            clamped_t_star = np.clip(new_t_star, precomp.low_0, precomp.high_0)
            capped_mu_t = np.minimum(new_mu_t, 0.15)
            if bool(np.any(clamped_t_star != new_t_star)) or bool(
                np.any(capped_mu_t != new_mu_t)
            ):
                new_t_star = clamped_t_star
                new_mu_t = capped_mu_t
                costate_updated = True
        in_comf = (precomp.t_bar_next_off >= precomp.low_0) & (
            precomp.t_bar_next_off <= precomp.high_0
        )
        in_reach = (precomp.t_bar_next_off >= costate.l_reach_now) & (
            precomp.t_bar_next_off <= costate.u_reach_now
        )
        safe_band = in_comf if precomp.w_0 > 0.0 else in_reach
        coast_zone = safe_band & (np.abs(costate.lambda_t) < 1.0e-4)
        if bool(np.any(coast_zone)):
            new_t_star = np.where(coast_zone, precomp.t_bar_next_off, new_t_star)
            new_lambda_t = np.where(coast_zone, 0.0, new_lambda_t)
            new_mu_t = np.where(coast_zone, 1.0e-5, new_mu_t)
            costate_updated = True
        if costate_updated:
            costate = CostateBundle(
                t_star_next=new_t_star,
                t_hw_star_next=costate.t_hw_star_next,
                lambda_t=new_lambda_t,
                mu_t=new_mu_t,
                lambda_hw=costate.lambda_hw,
                mu_hw=costate.mu_hw,
                q_heat_fut_max_3h_w=costate.q_heat_fut_max_3h_w,
                l_reach_now=costate.l_reach_now,
                u_reach_now=costate.u_reach_now,
            )
            precomp = _precompute_zone_schur_terms(
                t_out,
                dec.comfort_now,
                est,
                params,
                geom,
                fc,
                costate,
                idx,
                compute_heat_mask=True,
            )

    heating_possible = dec.t_water_k > SUPPLY_AIR_MIN_K + 0.5 and (
        not cfg.enable_heating_pruning
        or (
            precomp.zone_needs_heat is not None
            and bool(np.any(precomp.zone_needs_heat))
        )
    )
    previous_temp = (
        prev_plant.ahu_t_sp_k.copy()
        if prev_plant is not None
        else np.full(idx.K, 293.15, dtype=np.float64)
    )
    previous_pressure = (
        prev_plant.ahu_p_st_pa.copy()
        if prev_plant is not None
        else np.full(idx.K, 600.0, dtype=np.float64)
    )

    ahu_off_cost = (
        precomp.ahu_zone_mask @ precomp.j_off_zone
        if idx.V > 0
        else np.zeros(idx.K, dtype=np.float64)
    )
    ahu_hyst = np.zeros(idx.K, dtype=np.float64)
    for ahu in range(idx.K):
        zones = idx.ahu_zone_slices[ahu]
        out_of_band = bool(fc.comfort_active[0]) and bool(
            np.any(
                (t_bar_now[zones] < precomp.low_0)
                | (t_bar_now[zones] > precomp.high_0)
            )
        )
        ahu_hyst[ahu] = 0.0 if out_of_band else float(cfg.ahu_hyst_reward)

    g_int_inter = params.g_int.copy()
    if idx.V > 0:
        np.fill_diagonal(g_int_inter, 0.0)
        same_ahu = idx.zone_to_ahu[:, None] == idx.zone_to_ahu[None, :]
        g_int_inter[same_ahu] = 0.0
    has_inter_ahu = idx.V > 1 and bool(np.any(g_int_inter > 0.0))

    _, _, pi_coil_base, _ = solve_boiler_setpoint_closed_form(
        0.0, dec.t_water_k, t_out, lambda_gas, costate, cfg
    )
    pi_coil_init = max(lambda_gas, pi_coil_base)

    def score_dp_solution(
        dp_val: float, ahu_solutions: list[_AHUOnSolution]
    ) -> tuple[float, PlantDecision]:
        hws_candidate = dp_val > 0.0
        ahu_on_cost = np.asarray(
            [sol.j_on_lagrangian for sol in ahu_solutions], dtype=np.float64
        )
        greedy_flags = (ahu_on_cost + ahu_hyst) < ahu_off_cost

        def score_flags(
            flags: np.ndarray,
        ) -> tuple[float, PlantDecision, float, float]:
            sel_ahu_temp = np.full(idx.K, SUPPLY_AIR_MAX_K, dtype=np.float64)
            sel_ahu_press = np.full(idx.K, AHU_MIN_SP_PA, dtype=np.float64)
            sel_ahu_recirc = np.zeros(idx.K, dtype=np.float64)
            sel_damper = np.full(idx.V, VAV_MIN_DAMPER, dtype=np.float64)
            sel_valve = np.zeros(idx.V, dtype=np.float64)
            sel_q = np.zeros(idx.V, dtype=np.float64)
            sel_t_sup = np.full(idx.V, t_out, dtype=np.float64)
            sel_flow = np.full(idx.V, VAV_MIN_FLOW_FLOOR_M3S, dtype=np.float64)

            t_bar_base = precomp.t_bar_next_off.copy()
            t_core_base = precomp.t_core_off.copy()
            eta0_vec = precomp.eta0_off.copy()
            plant_elec_and_hyst = 0.0

            for a_idx in range(idx.K):
                if not flags[a_idx]:
                    continue
                sol_a = ahu_solutions[a_idx]
                z_a = idx.ahu_zone_slices[a_idx]
                sel_ahu_temp[a_idx] = sol_a.t_sp
                sel_ahu_press[a_idx] = sol_a.p_st
                sel_ahu_recirc[a_idx] = sol_a.recirc
                sel_damper[z_a] = sol_a.dampers
                sel_valve[z_a] = sol_a.valves
                sel_q[z_a] = sol_a.q_reheat if hws_candidate else 0.0
                sel_t_sup[z_a] = sol_a.t_sup
                sel_flow[z_a] = sol_a.flows
                t_bar_base[z_a] = sol_a.t_bar_next
                t_core_base[z_a] = sol_a.t_core_next
                eta0_vec[z_a] = sol_a.eta0
                plant_elec_and_hyst += sol_a.elec_cost + ahu_hyst[a_idx]

            if has_inter_ahu:
                delta_rhs0 = g_int_inter @ (t_core_base - est.x_state[:, 0])
                t_bar_coupled = t_bar_base + eta0_vec * delta_rhs0
            else:
                t_bar_coupled = t_bar_base

            zone_thermal_obj = (
                float(
                    np.sum(
                        precomp.w_0
                        * _s_exact_array(t_bar_coupled, precomp.low_0, precomp.high_0)
                        + costate.lambda_t * t_bar_coupled
                        + 0.5 * costate.mu_t * (t_bar_coupled - costate.t_star_next) ** 2
                    )
                )
                if idx.V > 0
                else 0.0
            )

            coils = float(np.sum(sel_q)) if hws_candidate else 0.0
            t_hw_sp, q_burn_local, _, boiler_obj_local = (
                solve_boiler_setpoint_closed_form(
                    coils,
                    dec.t_water_k,
                    t_out,
                    lambda_gas,
                    costate,
                    cfg,
                )
            )
            pump_enabled = bool(hws_candidate and coils > 1.0)
            if not pump_enabled:
                sel_valve.fill(0.0)
                sel_q.fill(0.0)

            total_obj = zone_thermal_obj + plant_elec_and_hyst + boiler_obj_local
            decision = PlantDecision(
                ahu_run=flags.astype(np.int32),
                ahu_t_sp_k=sel_ahu_temp,
                ahu_p_st_pa=sel_ahu_press,
                ahu_recirc=sel_ahu_recirc,
                zone_damper=sel_damper,
                zone_reheat_valve=sel_valve,
                zone_reheat_req_w=sel_q,
                zone_t_sup_k=sel_t_sup,
                zone_c_air=CAP_AIR_HVAC * sel_flow,
                hws_run=int(pump_enabled),
                hws_dp_bar=float(dp_val if pump_enabled else 0.0),
                hws_water_sp_k=float(t_hw_sp),
            )
            return total_obj, decision, coils, q_burn_local

        current_flags = greedy_flags.copy()
        total_score, selected_plant, q_coils, q_burn = score_flags(current_flags)
        q_loss_now = BOILER_UA_LOSS_WK * max(0.0, dec.t_water_k - t_out)
        ramp_saturated = (
            q_burn >= q_coils + q_loss_now + BOILER_MAX_BURN_EXCESS_W - 1.0
        )

        margins = np.abs((ahu_on_cost + ahu_hyst) - ahu_off_cost)
        bitflip_candidates = [
            ahu
            for ahu in range(idx.K)
            if margins[ahu] < cfg.bitflip_border_margin
            or (current_flags[ahu] and ramp_saturated)
            or has_inter_ahu
        ]
        bitflip_candidates.sort(key=lambda ahu: (float(margins[ahu]), ahu))

        for ahu in bitflip_candidates[: cfg.bitflip_max_candidates]:
            trial_flags = current_flags.copy()
            trial_flags[ahu] = not trial_flags[ahu]
            trial_score, trial_plant, _, _ = score_flags(trial_flags)
            if trial_score < total_score - 1.0e-12:
                current_flags = trial_flags
                total_score = trial_score
                selected_plant = trial_plant

        return total_score, selected_plant

    def evaluate_dp_candidates(
        dp_values: np.ndarray,
    ) -> list[tuple[float, PlantDecision]]:
        pi_coils = np.where(dp_values > 0.0, pi_coil_init, lambda_gas)
        solutions = _solve_multi_dp_all_ahus_micro_de_2d(
            dp_values,
            pi_coils,
            t_ret,
            previous_temp,
            previous_pressure,
            t_out,
            dec.t_water_k,
            est,
            params,
            geom,
            costate,
            fc,
            idx,
            cfg,
            precomp,
        )
        return [
            score_dp_solution(float(dp_val), ahu_solutions)
            for dp_val, ahu_solutions in zip(dp_values, solutions)
        ]

    if heating_possible:
        log_lower = math.log(HWS_MIN_DP_BAR)
        log_upper = math.log(HWS_MAX_DP_BAR)
        golden = (math.sqrt(5.0) - 1.0) / 2.0
        x_left = log_upper - golden * (log_upper - log_lower)
        x_right = log_lower + golden * (log_upper - log_lower)
        x_left_next = x_right - golden * (x_right - log_lower)
        x_right_next = x_left + golden * (log_upper - x_left)
        evaluated = evaluate_dp_candidates(
            np.asarray(
                [
                    0.0,
                    math.exp(x_left),
                    math.exp(x_right),
                    math.exp(x_left_next),
                    math.exp(x_right_next),
                ],
                dtype=np.float64,
            )
        )
        best_score, best_plant = evaluated[0]
        (score_left, plant_left), (score_right, plant_right) = evaluated[1:3]
        if score_left <= score_right:
            candidate_score, candidate_plant = evaluated[3]
            if score_left < candidate_score:
                candidate_score, candidate_plant = score_left, plant_left
        else:
            candidate_score, candidate_plant = evaluated[4]
            if score_right < candidate_score:
                candidate_score, candidate_plant = score_right, plant_right
        if candidate_score < best_score:
            best_score = candidate_score
            best_plant = candidate_plant
    else:
        best_score, best_plant = evaluate_dp_candidates(
            np.asarray([0.0], dtype=np.float64)
        )[0]

    if best_plant is None:
        t_hw_sp_fb, _, _, _ = solve_boiler_setpoint_closed_form(
            0.0, dec.t_water_k, t_out, lambda_gas, costate, cfg
        )
        best_plant = PlantDecision(
            ahu_run=np.zeros(idx.K, dtype=np.int32),
            ahu_t_sp_k=np.full(idx.K, SUPPLY_AIR_MAX_K, dtype=np.float64),
            ahu_p_st_pa=np.full(idx.K, AHU_MIN_SP_PA, dtype=np.float64),
            ahu_recirc=np.zeros(idx.K, dtype=np.float64),
            zone_damper=np.full(idx.V, VAV_MIN_DAMPER, dtype=np.float64),
            zone_reheat_valve=np.zeros(idx.V, dtype=np.float64),
            zone_reheat_req_w=np.zeros(idx.V, dtype=np.float64),
            zone_t_sup_k=np.full(idx.V, t_out, dtype=np.float64),
            zone_c_air=np.full(
                idx.V, CAP_AIR_HVAC * VAV_MIN_FLOW_FLOOR_M3S, dtype=np.float64
            ),
            hws_run=0,
            hws_dp_bar=0.0,
            hws_water_sp_k=float(t_hw_sp_fb),
        )

    if idx.V > 0:
        off_ahu = best_plant.ahu_run == 0
        best_plant.zone_reheat_valve[off_ahu[idx.zone_to_ahu]] = 0.0
        best_plant.zone_reheat_req_w[off_ahu[idx.zone_to_ahu]] = 0.0
        if best_plant.hws_run == 0:
            best_plant.zone_reheat_valve.fill(0.0)
            best_plant.zone_reheat_req_w.fill(0.0)
    return best_plant
