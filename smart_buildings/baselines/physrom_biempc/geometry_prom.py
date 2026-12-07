"""Exact floor-plan reduction and five-state thermal network construction."""

from __future__ import annotations

import math
import time

import numpy as np

try:
    from scipy import ndimage, sparse
    from scipy.sparse.linalg import splu
except ImportError:  # pragma: no cover - optional runtime fallback
    ndimage = None
    sparse = None
    splu = None

from .types import (
    CAP_AIR_CV_PDE,
    C_MASS_PER_RHO_M2,
    CV_AREA_M2,
    CV_SIDE_M,
    CV_VOL_M3,
    DIFFUSER_BUFFER_CV,
    DIFFUSER_MIN_ROOM_CVS,
    DIFFUSER_SPACING_CV,
    DT_SEC,
    GM_PER_M2,
    K_AIR_CONV_EFF,
    K_AIR_PDE,
    K_EXT_BOUNDS,
    K_INT_WALL_BOUNDS,
    RHO_CP_EXT_BOUNDS,
    RHO_CP_EXT_PRIOR,
    RHO_INT_WALL_BOUNDS,
    RHO_INT_WALL_PRIOR,
    RHO_M_BOUNDS,
    RHO_M_PRIOR,
    U_EFF_PRIOR,
    ETA_SURF_PRIOR,
    CP_INT_WALL_PRIOR,
    PhysROMConfig,
    PhysicalTheta6,
    PROMGeometry5State,
    ZoneLTI5StateParams,
)

_STRUCT4 = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
_FACE_AREA_M2 = CV_SIDE_M * 3.0


def _fallback_geometry(v_zones: int) -> PROMGeometry5State:
    v_count = max(0, int(v_zones))
    n_tot = np.full(v_count, 3000.0, dtype=np.float64)
    area = n_tot * CV_AREA_M2
    zeros = np.zeros(v_count, dtype=np.float64)
    zeros_mat = np.zeros((v_count, v_count), dtype=np.float64)
    return PROMGeometry5State(
        used_floor_plan=False,
        used_coarse_calib=False,
        n_tot=n_tot,
        n_mass=n_tot.copy(),
        n_core=n_tot.copy(),
        n_perim=zeros.copy(),
        n_ext_wall_adj=zeros.copy(),
        area_m2=area,
        area_core_m2=area.copy(),
        area_perim_m2=zeros.copy(),
        area_mass_m2=area.copy(),
        frac_core=np.ones(v_count, dtype=np.float64),
        frac_perim=zeros.copy(),
        alpha_diff_core=np.ones(v_count, dtype=np.float64),
        a_ext_edge_m2=zeros.copy(),
        a_ext_corner_m2=zeros.copy(),
        a_wall_inner_m2=zeros.copy(),
        a_cp_m2=zeros.copy(),
        d_cp_m=np.full(v_count, 0.4, dtype=np.float64),
        a_int_wall_mat=zeros_mat.copy(),
        a_door_mat=zeros_mat.copy(),
        n_int_wall_faces=zeros.copy(),
        has_ext_wall=np.zeros(v_count, dtype=bool),
        calib_g_cp=np.ones(v_count, dtype=np.float64),
        calib_g_ext=np.ones(v_count, dtype=np.float64),
        calib_g_int=np.ones((v_count, v_count), dtype=np.float64),
    )


def _padded_maps(
    floor_plan: np.ndarray, zone_map: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    top = int(np.any(floor_plan[0, :] == 1))
    bottom = int(np.any(floor_plan[-1, :] == 1))
    left = int(np.any(floor_plan[:, 0] == 1))
    right = int(np.any(floor_plan[:, -1] == 1))
    pad = ((top, bottom), (left, right))
    if any((top, bottom, left, right)):
        floor_plan = np.pad(floor_plan, pad, mode="constant", constant_values=2)
        zone_map = np.pad(zone_map, pad, mode="constant", constant_values=2)
    return floor_plan, zone_map


def extract_exact_diffusers_for_room(
    room_rc: np.ndarray,
    interior_walls_mask: np.ndarray,
    spacing: int = DIFFUSER_SPACING_CV,
    buffer_from_walls: int = DIFFUSER_BUFFER_CV,
    min_room_size: int = DIFFUSER_MIN_ROOM_CVS,
) -> np.ndarray:
    room = np.asarray(room_rc, dtype=np.int64).reshape((-1, 2))
    if room.shape[0] < min_room_size:
        return np.zeros((0, 2), dtype=np.int32)
    rows = room[:, 0]
    cols = room[:, 1]
    start_r, end_r = int(rows.min()), int(rows.max())
    start_c, end_c = int(cols.min()), int(cols.max())
    rectangular_volume = max(end_r - start_r, 1) * max(end_c - start_c, 1)
    rectangular = room.shape[0] / rectangular_volume > 0.1

    if rectangular:
        if end_r - start_r > 2 * buffer_from_walls:
            start_r += buffer_from_walls
            end_r -= buffer_from_walls
        if end_c - start_c > 2 * buffer_from_walls:
            start_c += buffer_from_walls
            end_c -= buffer_from_walls
        row_indices = _evenly_spaced_indices(start_r, end_r, spacing)
        col_indices = _evenly_spaced_indices(start_c, end_c, spacing)
        selected = np.asarray(
            [cell for cell in room if cell[0] in row_indices and cell[1] in col_indices],
            dtype=np.int32,
        ).reshape((-1, 2))
    else:
        diffuser_count = max(1, int(np.round(room.shape[0] / float(spacing * spacing))))
        selected = np.random.default_rng(23).choice(
            room, diffuser_count, replace=False
        ).astype(np.int32)

    walls = np.asarray(interior_walls_mask, dtype=bool)
    if selected.size and walls.ndim == 2:
        in_bounds = (
            (selected[:, 0] >= 0)
            & (selected[:, 0] < walls.shape[0])
            & (selected[:, 1] >= 0)
            & (selected[:, 1] < walls.shape[1])
        )
        selected = selected[in_bounds]
        if selected.size:
            selected = selected[~walls[selected[:, 0], selected[:, 1]]]
    return selected.reshape((-1, 2))


def _evenly_spaced_indices(start: int, end: int, spacing: int) -> set[int]:
    length = end - start
    if length == 0:
        return {start}
    count = max(1, int(np.round(length / max(1, spacing))))
    values = np.arange(start, end, length / (count + 1))[1:]
    return {int(math.ceil(value)) for value in values}


def _numeric_room_grid(
    labels: np.ndarray, room_nums: np.ndarray, v_count: int
) -> np.ndarray | None:
    room_grid = np.full(labels.shape, -1, dtype=np.int32)
    if room_nums.size != v_count:
        return None
    for zone_index, room_number in enumerate(room_nums):
        if room_number <= 0 or room_number >= int(labels.max()) + 1:
            return None
        room_grid[labels == room_number] = zone_index
    if np.any(np.bincount(room_grid[room_grid >= 0], minlength=v_count) == 0):
        return None
    return room_grid


def _adjacent_counts(mask: np.ndarray, zone_grid: np.ndarray, v_count: int) -> np.ndarray:
    result = np.zeros(v_count, dtype=np.float64)
    rows, cols = mask.shape
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0, r1 = max(0, -dr), rows - max(0, dr)
        c0, c1 = max(0, -dc), cols - max(0, dc)
        source = zone_grid[r0:r1, c0:c1]
        target = mask[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        active = (source >= 0) & target
        if np.any(active):
            result += np.bincount(source[active], minlength=v_count)
    return result


def _interzone_faces(
    floor_plan: np.ndarray, zone_grid: np.ndarray, v_count: int
) -> tuple[np.ndarray, np.ndarray]:
    wall_area = np.zeros((v_count, v_count), dtype=np.float64)
    door_area = np.zeros_like(wall_area)
    rows, cols = zone_grid.shape
    for dr, dc in ((2, 0), (0, 2)):
        if dr:
            first, second = zone_grid[:-dr, :], zone_grid[dr:, :]
            middle = floor_plan[1:-1, :]
        else:
            first, second = zone_grid[:, :-dc], zone_grid[:, dc:]
            middle = floor_plan[:, 1:-1]
        valid = (first >= 0) & (second >= 0) & (first != second) & (middle != 2)
        if not np.any(valid):
            continue
        zone_a, zone_b = first[valid], second[valid]
        values = middle[valid]
        for value, matrix in ((1, wall_area), (0, door_area)):
            selected = values == value
            if np.any(selected):
                np.add.at(matrix, (zone_a[selected], zone_b[selected]), _FACE_AREA_M2)
                np.add.at(matrix, (zone_b[selected], zone_a[selected]), _FACE_AREA_M2)
    np.fill_diagonal(wall_area, 0.0)
    np.fill_diagonal(door_area, 0.0)
    return wall_area, door_area


def _physical_bounds() -> tuple[tuple[float, float], tuple[float, float]]:
    u_values: list[float] = []
    eta_values: list[float] = []
    for k_ext in K_EXT_BOUNDS:
        for h_wind in (5.0, 35.0):
            r_film = 1.0 / h_wind
            r_wall = 0.1 / k_ext
            u_values.append(1.0 / (r_film + r_wall))
            eta_values.append(r_film / (r_film + r_wall))
    return (min(u_values), max(u_values)), (min(eta_values), max(eta_values))


def decode_physical_theta6(z_theta: np.ndarray) -> PhysicalTheta6:
    z = np.asarray(z_theta, dtype=np.float64).reshape(6)
    u_bounds, eta_bounds = _physical_bounds()
    u_eff = float(np.clip(np.exp(z[0]), *u_bounds))
    eta = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(z[1], -40.0, 40.0))), *eta_bounds))
    k_ext = float(np.clip(0.1 * u_eff / max(1.0 - eta, 1e-12), *K_EXT_BOUNDS))
    h_wind = float(np.clip(u_eff / max(eta, 1e-12), 5.0, 35.0))
    rho_cp_ext = float(np.clip(np.exp(z[2]), *RHO_CP_EXT_BOUNDS))
    rho_m = float(np.clip(np.exp(z[3]), *RHO_M_BOUNDS))
    k_int_wall = float(np.clip(z[4], *K_INT_WALL_BOUNDS))
    rho_int_wall = float(np.clip(np.exp(z[5]), *RHO_INT_WALL_BOUNDS))
    return PhysicalTheta6(z, k_ext, h_wind, rho_cp_ext, rho_m, k_int_wall, rho_int_wall)


def _prior_theta() -> PhysicalTheta6:
    _, eta_bounds = _physical_bounds()
    eta = float(np.clip(ETA_SURF_PRIOR, *eta_bounds))
    z = np.asarray(
        [
            math.log(U_EFF_PRIOR),
            math.log(eta / (1.0 - eta)),
            math.log(RHO_CP_EXT_PRIOR),
            math.log(RHO_M_PRIOR),
            0.525,
            math.log(RHO_INT_WALL_PRIOR),
        ],
        dtype=np.float64,
    )
    return decode_physical_theta6(z)


def _coarse_pde_response(
    floor_plan: np.ndarray,
    room_grid: np.ndarray,
    ext_wall: np.ndarray,
    int_wall: np.ndarray,
    diffuser_grid: np.ndarray,
    theta: PhysicalTheta6,
    stride: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    if sparse is None or splu is None:
        return None
    rows, cols = floor_plan.shape
    coarse_rows = (rows + stride - 1) // stride
    coarse_cols = (cols + stride - 1) // stride
    active_fine = floor_plan != 2
    padded_active = np.zeros((coarse_rows * stride, coarse_cols * stride), dtype=bool)
    padded_active[:rows, :cols] = active_fine
    coarse_active = padded_active.reshape(
        coarse_rows, stride, coarse_cols, stride
    ).any(axis=(1, 3))
    coarse_ids = np.cumsum(coarse_active.ravel(), dtype=np.int32) - 1
    coarse_ids[~coarse_active.ravel()] = -1
    node_grid = np.repeat(
        np.repeat(coarse_ids.reshape(coarse_rows, coarse_cols), stride, axis=0),
        stride,
        axis=1,
    )[:rows, :cols]
    node_grid[~active_fine] = -1
    node_count = int(np.count_nonzero(coarse_active))
    if node_count == 0:
        return None

    room_count = int(room_grid.max()) + 1
    node_ids = node_grid[active_fine]
    fine_rooms = room_grid[active_fine]
    fine_ext = ext_wall[active_fine]
    fine_int = int_wall[active_fine]
    fine_diffusers = diffuser_grid[active_fine]
    node_cell_count = np.bincount(node_ids, minlength=node_count).astype(np.float64)
    cell_fraction = (stride * stride) / np.maximum(node_cell_count[node_ids], 1.0)
    room_cells = fine_rooms >= 0
    air_count = np.bincount(node_ids[room_cells], minlength=node_count).astype(np.float64)
    mass_count = air_count.copy()
    int_wall_count = np.bincount(node_ids[fine_int], minlength=node_count).astype(np.float64)
    ext_wall_count = np.bincount(node_ids[fine_ext], minlength=node_count).astype(np.float64)
    gm = GM_PER_M2 * CV_AREA_M2 * mass_count
    p_matrix = np.zeros((node_count, room_count), dtype=np.float64)
    q_matrix = np.zeros((node_count, room_count), dtype=np.float64)
    if np.any(room_cells):
        np.add.at(q_matrix, (node_ids[room_cells], fine_rooms[room_cells]), 1.0)
        np.add.at(
            p_matrix,
            (node_ids[room_cells], fine_rooms[room_cells]),
            fine_diffusers[room_cells],
        )
    conductivity = np.full(node_ids.size, K_AIR_CONV_EFF, dtype=np.float64)
    conductivity[fine_ext] = theta.k_ext
    conductivity[fine_int] = theta.k_int_wall
    k_resistance = np.bincount(
        node_ids, weights=cell_fraction / np.maximum(conductivity, 1e-12), minlength=node_count
    )
    k_vol = np.bincount(node_ids, weights=cell_fraction, minlength=node_count)
    exterior_faces = np.zeros_like(floor_plan, dtype=np.uint8)
    exterior_faces[1:, :] += floor_plan[:-1, :] == 2
    exterior_faces[:-1, :] += floor_plan[1:, :] == 2
    exterior_faces[:, 1:] += floor_plan[:, :-1] == 2
    exterior_faces[:, :-1] += floor_plan[:, 1:] == 2
    ambient_per_ext = (
        theta.h_wind
        * _FACE_AREA_M2
        * exterior_faces[ext_wall]
        / (1.0 + theta.h_wind * 0.1 / max(theta.k_ext, 1e-12))
    )
    ambient = np.bincount(
        node_grid[ext_wall], weights=ambient_per_ext, minlength=node_count
    )

    k_node = np.divide(
        k_vol,
        k_resistance,
        out=np.full(node_count, K_AIR_CONV_EFF),
        where=k_resistance > 0,
    )
    q_matrix /= float(stride * stride)
    ca = CAP_AIR_CV_PDE * air_count + CV_VOL_M3 * (
        int_wall_count * theta.rho_int_wall * CP_INT_WALL_PRIOR
        + ext_wall_count * theta.rho_cp_ext
    )
    cm = C_MASS_PER_RHO_M2 * theta.rho_m * CV_AREA_M2 * mass_count
    gm_eff = gm * (cm / DT_SEC) / np.maximum(cm / DT_SEC + gm, 1e-12)
    diagonal = ca / DT_SEC + gm_eff + ambient
    edge_first: list[np.ndarray] = []
    edge_second: list[np.ndarray] = []
    edge_values: list[np.ndarray] = []
    for first, second in (
        (node_grid[:-1, :], node_grid[1:, :]),
        (node_grid[:, :-1], node_grid[:, 1:]),
    ):
        connected = (first >= 0) & (second >= 0) & (first != second)
        first_nodes = first[connected]
        second_nodes = second[connected]
        conductance = _FACE_AREA_M2 / (
            0.1 / np.maximum(k_node[first_nodes], 1e-12)
            + 0.1 / np.maximum(k_node[second_nodes], 1e-12)
        )
        diagonal += np.bincount(first_nodes, weights=conductance, minlength=node_count)
        diagonal += np.bincount(second_nodes, weights=conductance, minlength=node_count)
        edge_first.append(first_nodes)
        edge_second.append(second_nodes)
        edge_values.append(conductance)
    off_rows = np.concatenate(edge_first + edge_second)
    off_cols = np.concatenate(edge_second + edge_first)
    off_values = -np.concatenate(edge_values + edge_values)
    matrix = sparse.diags(diagonal, format="csc") + sparse.coo_matrix(
        (off_values, (off_rows, off_cols)), shape=(node_count, node_count)
    ).tocsc()
    try:
        lu = splu(matrix, permc_spec="MMD_AT_PLUS_A")
        response = np.zeros((room_count, room_count), dtype=np.float64)
        for start in range(0, room_count, 16):
            stop = min(room_count, start + 16)
            solved = lu.solve(p_matrix[:, start:stop])
            response[:, start:stop] = q_matrix.T @ solved
        ambient_response = q_matrix.T @ lu.solve(ambient)
    except (RuntimeError, ValueError):
        return None
    return response, ambient_response


def _prom_response(
    geom: PROMGeometry5State, params: ZoneLTI5StateParams
) -> tuple[np.ndarray, np.ndarray]:
    v_count = geom.n_tot.size
    size = 5 * v_count
    matrix = np.zeros((size, size), dtype=np.float64)
    rhs_p = np.zeros((size, v_count), dtype=np.float64)
    rhs_amb = np.zeros(size, dtype=np.float64)
    capacities = np.stack(
        [params.c_core, params.c_perim, params.c_mass, params.c_w1, params.c_w2], axis=1
    )
    for zone in range(v_count):
        indices = np.arange(5) + 5 * zone
        matrix[indices, indices] += capacities[zone] / DT_SEC
        pairs = (
            (0, 1, params.g_cp[zone]),
            (0, 2, params.g_m_core[zone]),
            (1, 2, params.g_m_perim[zone]),
            (1, 3, params.g_p_w1[zone]),
            (3, 4, params.g_w1_w2[zone]),
        )
        for first, second, conductance in pairs:
            matrix[indices[first], indices[first]] += conductance
            matrix[indices[second], indices[second]] += conductance
            matrix[indices[first], indices[second]] -= conductance
            matrix[indices[second], indices[first]] -= conductance
        matrix[indices[4], indices[4]] += params.g_w2_amb[zone]
        rhs_amb[indices[4]] = params.g_w2_amb[zone]
        for neighbor in range(v_count):
            if neighbor == zone:
                continue
            conductance = params.g_int[zone, neighbor]
            matrix[indices[0], indices[0]] += conductance
            matrix[indices[0], 5 * neighbor] -= conductance
        rhs_p[indices[0], zone] = geom.alpha_diff_core[zone]
        rhs_p[indices[1], zone] = 1.0 - geom.alpha_diff_core[zone]
    try:
        solved_p = np.linalg.solve(matrix, rhs_p)
        solved_amb = np.linalg.solve(matrix, rhs_amb)
    except np.linalg.LinAlgError:
        return np.zeros((v_count, v_count)), np.zeros(v_count)
    response = np.zeros((v_count, v_count), dtype=np.float64)
    ambient_response = np.zeros(v_count, dtype=np.float64)
    for zone in range(v_count):
        response[zone] = (
            geom.frac_core[zone] * solved_p[5 * zone]
            + geom.frac_perim[zone] * solved_p[5 * zone + 1]
        )
        ambient_response[zone] = (
            geom.frac_core[zone] * solved_amb[5 * zone]
            + geom.frac_perim[zone] * solved_amb[5 * zone + 1]
        )
    return response, ambient_response


def _coarse_calibration(
    fp: np.ndarray,
    room_grid: np.ndarray,
    ext_aug: np.ndarray,
    int_wall: np.ndarray,
    diffuser_grid: np.ndarray,
    geom: PROMGeometry5State,
    cfg: PhysROMConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    v_count = geom.n_tot.size
    ones = np.ones(v_count, dtype=np.float64)
    int_ones = np.ones((v_count, v_count), dtype=np.float64)
    if not cfg.enable_coarse_pde_calib or sparse is None or splu is None:
        return ones, ones.copy(), int_ones, False
    if v_count == 0:
        return ones, ones.copy(), int_ones, False
    start_time = time.perf_counter()
    solved_count = int(np.count_nonzero(fp != 2))
    stride = max(3, int(math.ceil(math.sqrt(solved_count / max(1, cfg.coarse_target_max_cvs)))))
    theta = _prior_theta()
    coarse = _coarse_pde_response(
        fp, room_grid, ext_aug, int_wall, diffuser_grid, theta, stride
    )
    if coarse is None or time.perf_counter() - start_time > cfg.turn0_calib_budget_sec:
        return ones, ones.copy(), int_ones, False
    nominal_geom = geom
    nominal_params = build_5state_params(nominal_geom, theta)
    response_nom, ambient_nom = _prom_response(nominal_geom, nominal_params)
    response_coarse, ambient_coarse = coarse
    g_ext = np.ones(v_count, dtype=np.float64)
    g_cp = np.ones(v_count, dtype=np.float64)
    g_int = np.ones((v_count, v_count), dtype=np.float64)
    for zone in range(v_count):
        if geom.has_ext_wall[zone]:
            g_ext[zone] = np.clip(
                ambient_coarse[zone] / max(ambient_nom[zone], 1e-9), 0.55, 1.80
            )
        if geom.frac_perim[zone] > 0.0:
            g_cp[zone] = np.clip(
                response_nom[zone, zone] / max(response_coarse[zone, zone], 1e-12),
                0.55,
                1.80,
            )
        for other in range(zone + 1, v_count):
            if response_nom[zone, other] > 1e-9 and response_nom[other, zone] > 1e-9:
                ratio = 0.5 * (
                    response_coarse[zone, other] / response_nom[zone, other]
                    + response_coarse[other, zone] / response_nom[other, zone]
                )
                g_int[zone, other] = g_int[other, zone] = np.clip(ratio, 0.55, 1.80)
    np.fill_diagonal(g_int, 1.0)
    return g_cp, g_ext, g_int, True


def build_prom_geometry(
    floor_plan: np.ndarray | None,
    zone_map: np.ndarray | None,
    room_nums: np.ndarray,
    num_floors: int,
    cfg: PhysROMConfig,
) -> PROMGeometry5State:
    del num_floors
    v_count = int(np.asarray(room_nums).size)
    if (
        v_count == 0
        or ndimage is None
        or floor_plan is None
        or zone_map is None
    ):
        return _fallback_geometry(v_count)
    fp = np.asarray(floor_plan, dtype=np.int32)
    zm = np.asarray(zone_map, dtype=np.int32)
    if fp.ndim != 2 or zm.ndim != 2 or fp.shape != zm.shape or min(fp.shape) < 3:
        return _fallback_geometry(v_count)
    fp, zm = _padded_maps(fp, zm)
    labels, room_count = ndimage.label(zm == 0, structure=_STRUCT4)
    if room_count != v_count:
        return _fallback_geometry(v_count)
    room_grid = _numeric_room_grid(labels, np.asarray(room_nums, dtype=np.int64), v_count)
    if room_grid is None:
        return _fallback_geometry(v_count)

    ext_air = fp == 2
    ext_orig = (fp == 1) & ndimage.binary_dilation(ext_air, structure=_STRUCT4)
    ext_aug = (fp == 1) & (np.round(ndimage.distance_transform_edt(~ext_orig), 2) <= 2.0)
    int_wall = (fp == 1) & ~ext_aug
    mass_mask = room_grid >= 0
    n_tot = np.bincount(room_grid[mass_mask], minlength=v_count).astype(np.float64)
    if np.any(n_tot <= 0.0):
        return _fallback_geometry(v_count)

    nearest = ndimage.distance_transform_edt(~mass_mask, return_distances=False, return_indices=True)
    nearest_z = room_grid[tuple(nearest)]
    ext_assigned = ext_aug & (nearest_z >= 0)
    n_ext = np.bincount(nearest_z[ext_assigned], minlength=v_count).astype(np.float64)
    ext_air_neighbors = np.zeros(fp.shape, dtype=np.int32)
    ext_air_neighbors[1:, :] += ext_air[:-1, :]
    ext_air_neighbors[:-1, :] += ext_air[1:, :]
    ext_air_neighbors[:, 1:] += ext_air[:, :-1]
    ext_air_neighbors[:, :-1] += ext_air[:, 1:]
    assigned_zones = nearest_z[ext_assigned]
    assigned_counts = ext_air_neighbors[ext_assigned]
    edge_mask = assigned_counts == 1
    corner_mask = assigned_counts >= 2
    ext_faces = (
        np.bincount(assigned_zones[edge_mask], minlength=v_count).astype(np.float64)
        * _FACE_AREA_M2
    )
    ext_corners = (
        np.bincount(
            assigned_zones[corner_mask],
            weights=assigned_counts[corner_mask].astype(np.float64),
            minlength=v_count,
        )
        * _FACE_AREA_M2
    )

    ext_adj_faces = _adjacent_counts(ext_aug, room_grid, v_count)
    int_adj_faces = _adjacent_counts(int_wall, room_grid, v_count)
    a_wall_inner = ext_adj_faces * _FACE_AREA_M2
    n_int_faces = int_adj_faces
    has_ext = n_ext > 0.0
    n_perim = np.zeros(v_count, dtype=np.float64)
    perim_mask = np.zeros_like(mass_mask)
    ext_distance: np.ndarray | None = None
    if np.any(ext_aug):
        ext_distance = ndimage.distance_transform_edt(~ext_aug)
        perim_mask = mass_mask & (CV_SIDE_M * ext_distance <= cfg.perim_band_m)
        n_perim_raw = np.bincount(room_grid[perim_mask], minlength=v_count).astype(np.float64)
        n_perim = np.where(has_ext, n_perim_raw, 0.0)
    narrow = (~has_ext) | ((n_tot - n_perim) < 0.1 * n_tot)
    n_perim = np.where(narrow, 0.0, n_perim)
    n_core = n_tot - n_perim
    area = n_tot * CV_AREA_M2
    area_core = n_core * CV_AREA_M2
    area_perim = n_perim * CV_AREA_M2
    frac_core = np.divide(n_core, n_tot, out=np.ones(v_count), where=n_tot > 0)
    frac_perim = 1.0 - frac_core

    diffusers_by_zone: list[np.ndarray] = []
    diffuser_grid = np.zeros_like(room_grid, dtype=np.float64)
    diffuser_core = np.zeros(v_count, dtype=np.float64)
    diffuser_total = np.zeros(v_count, dtype=np.float64)
    for zone in range(v_count):
        room_rc = np.argwhere(room_grid == zone)
        selected = extract_exact_diffusers_for_room(room_rc, int_wall)
        diffusers_by_zone.append(selected)
        if selected.size:
            diffuser_grid[selected[:, 0], selected[:, 1]] += 1.0
            diffuser_total[zone] = selected.shape[0]
            if has_ext[zone] and ext_distance is not None:
                core_flags = CV_SIDE_M * ext_distance[selected[:, 0], selected[:, 1]] > cfg.perim_band_m
                diffuser_core[zone] = float(np.count_nonzero(core_flags))
            else:
                diffuser_core[zone] = float(
                    np.count_nonzero(room_grid[selected[:, 0], selected[:, 1]] == zone)
                )
    alpha_core = np.divide(
        diffuser_core,
        diffuser_total,
        out=frac_core.copy(),
        where=diffuser_total > 0,
    )
    alpha_core = np.where(frac_perim > 0.0, alpha_core, 1.0)

    a_cp = np.zeros(v_count, dtype=np.float64)
    d_cp = np.full(v_count, 0.4, dtype=np.float64)
    for zone in range(v_count):
        if frac_perim[zone] <= 0.0:
            continue
        core = (room_grid == zone) & ~perim_mask
        perim = (room_grid == zone) & perim_mask
        a_cp[zone] = float(_adjacent_counts(perim, np.where(core, 0, -1), 1)[0]) * _FACE_AREA_M2
        core_rc = np.argwhere(core)
        perim_rc = np.argwhere(perim)
        if core_rc.size and perim_rc.size:
            d_cp[zone] = max(
                0.4,
                CV_SIDE_M
                * float(np.linalg.norm(core_rc.mean(axis=0) - perim_rc.mean(axis=0))),
            )

    int_wall_mat, door_mat = _interzone_faces(fp, room_grid, v_count)
    geom = PROMGeometry5State(
        used_floor_plan=True,
        used_coarse_calib=False,
        n_tot=n_tot,
        n_mass=n_tot.copy(),
        n_core=n_core,
        n_perim=n_perim,
        n_ext_wall_adj=n_ext,
        area_m2=area,
        area_core_m2=area_core,
        area_perim_m2=area_perim,
        area_mass_m2=area.copy(),
        frac_core=frac_core,
        frac_perim=frac_perim,
        alpha_diff_core=alpha_core,
        a_ext_edge_m2=ext_faces,
        a_ext_corner_m2=ext_corners,
        a_wall_inner_m2=a_wall_inner,
        a_cp_m2=a_cp,
        d_cp_m=d_cp,
        a_int_wall_mat=int_wall_mat,
        a_door_mat=door_mat,
        n_int_wall_faces=n_int_faces,
        has_ext_wall=has_ext,
        calib_g_cp=np.ones(v_count, dtype=np.float64),
        calib_g_ext=np.ones(v_count, dtype=np.float64),
        calib_g_int=np.ones((v_count, v_count), dtype=np.float64),
    )
    g_cp, g_ext, g_int, calibrated = _coarse_calibration(
        fp, room_grid, ext_aug, int_wall, diffuser_grid, geom, cfg
    )
    return PROMGeometry5State(
        **{
            **geom.__dict__,
            "used_coarse_calib": calibrated,
            "calib_g_cp": g_cp,
            "calib_g_ext": g_ext,
            "calib_g_int": g_int,
        }
    )


def build_5state_params(
    geom: PROMGeometry5State, theta: PhysicalTheta6
) -> ZoneLTI5StateParams:
    n = geom.n_tot.size
    c_int_fast = 0.25 * CV_VOL_M3 * geom.n_int_wall_faces * theta.rho_int_wall * CP_INT_WALL_PRIOR
    c_core = CAP_AIR_CV_PDE * geom.n_core + geom.frac_core * c_int_fast
    c_perim = CAP_AIR_CV_PDE * geom.n_perim + geom.frac_perim * c_int_fast
    no_perim = geom.frac_perim <= 0.0
    c_perim[no_perim] = 1.0
    c_mass = C_MASS_PER_RHO_M2 * theta.rho_m * geom.area_mass_m2
    c_wall = 0.5 * CV_VOL_M3 * geom.n_ext_wall_adj * theta.rho_cp_ext
    no_ext = ~geom.has_ext_wall
    c_w1 = c_wall.copy()
    c_w2 = c_wall.copy()
    c_w1[no_ext] = 1.0
    c_w2[no_ext] = 1.0

    g_cp = geom.calib_g_cp * K_AIR_CONV_EFF * geom.a_cp_m2 / np.maximum(geom.d_cp_m, 0.4)
    g_cp[no_perim] = 0.0
    g_m_core = GM_PER_M2 * geom.area_core_m2
    g_m_perim = GM_PER_M2 * geom.area_perim_m2
    wall_thickness = np.clip(
        CV_VOL_M3 * geom.n_ext_wall_adj / np.maximum(geom.a_wall_inner_m2, 0.1),
        0.20,
        0.80,
    )
    g_p_w1 = geom.calib_g_ext * geom.a_wall_inner_m2 / (
        0.10 / K_AIR_CONV_EFF + 0.25 * wall_thickness / theta.k_ext
    )
    g_w1_w2 = geom.calib_g_ext * geom.a_wall_inner_m2 / (
        0.50 * wall_thickness / theta.k_ext
    )
    g_w2_amb = geom.calib_g_ext * (
        theta.h_wind
        * geom.a_ext_edge_m2
        / (1.0 + theta.h_wind * 0.25 * wall_thickness / theta.k_ext)
        + theta.h_wind
        * geom.a_ext_corner_m2
        / (1.0 + theta.h_wind * 0.125 * wall_thickness / theta.k_ext)
    )
    g_p_w1[no_perim | no_ext] = 0.0
    g_w1_w2[no_ext] = 0.0
    g_w2_amb[no_ext] = 0.0
    g_int_wall = geom.a_int_wall_mat / (
        0.20 / theta.k_int_wall + 0.20 / K_AIR_CONV_EFF
    )
    g_int_door = geom.a_door_mat * K_AIR_CONV_EFF / 0.40
    g_int = geom.calib_g_int * (g_int_wall + g_int_door)
    g_int = 0.5 * (g_int + g_int.T)
    np.fill_diagonal(g_int, 0.0)

    g_int_row_sum = np.sum(g_int, axis=1)
    a_m = c_mass / DT_SEC + g_m_core + g_m_perim
    a_w2 = c_w2 / DT_SEC + g_w1_w2 + g_w2_amb
    a_w1_eff = c_w1 / DT_SEC + g_p_w1 + g_w1_w2 * (
        1.0 - g_w1_w2 / np.maximum(a_w2, 1e-12)
    )
    a2_base = np.zeros((n, 2, 2), dtype=np.float64)
    a2_base[:, 0, 0] = (
        c_core / DT_SEC
        + g_cp
        + g_int_row_sum
        + g_m_core * (1.0 - g_m_core / np.maximum(a_m, 1e-12))
    )
    a2_base[:, 1, 1] = (
        c_perim / DT_SEC
        + g_cp
        + g_m_perim * (1.0 - g_m_perim / np.maximum(a_m, 1e-12))
        + g_p_w1 * (1.0 - g_p_w1 / np.maximum(a_w1_eff, 1e-12))
    )
    cross = -g_cp - (g_m_core * g_m_perim) / np.maximum(a_m, 1e-12)
    a2_base[:, 0, 1] = cross
    a2_base[:, 1, 0] = cross
    c_prev_x = np.zeros((n, 2, 5), dtype=np.float64)
    c_prev_x[:, 0, 0] = c_core / DT_SEC
    c_prev_x[:, 0, 2] = (c_mass / DT_SEC) * g_m_core / np.maximum(a_m, 1e-12)
    c_prev_x[:, 1, 1] = c_perim / DT_SEC
    c_prev_x[:, 1, 2] = (c_mass / DT_SEC) * g_m_perim / np.maximum(a_m, 1e-12)
    c_prev_x[:, 1, 3] = (g_p_w1 / np.maximum(a_w1_eff, 1e-12)) * (c_w1 / DT_SEC)
    c_prev_x[:, 1, 4] = (
        (g_p_w1 / np.maximum(a_w1_eff, 1e-12))
        * (g_w1_w2 / np.maximum(a_w2, 1e-12))
        * (c_w2 / DT_SEC)
    )
    c_out = np.zeros((n, 2), dtype=np.float64)
    c_out[:, 1] = (
        (g_p_w1 / np.maximum(a_w1_eff, 1e-12))
        * (g_w1_w2 / np.maximum(a_w2, 1e-12))
        * g_w2_amb
    )
    det_a2 = np.maximum(
        a2_base[:, 0, 0] * a2_base[:, 1, 1] - a2_base[:, 0, 1] * a2_base[:, 0, 1],
        1.0e-12,
    )
    inv_a2_h = np.empty((n, 2), dtype=np.float64)
    inv_a2_h[:, 0] = (
        a2_base[:, 1, 1] * geom.frac_core - a2_base[:, 0, 1] * geom.frac_perim
    ) / det_a2
    inv_a2_h[:, 1] = (
        -a2_base[:, 0, 1] * geom.frac_core + a2_base[:, 0, 0] * geom.frac_perim
    ) / det_a2
    gamma_air = (
        inv_a2_h[:, 0] * geom.alpha_diff_core
        + inv_a2_h[:, 1] * (1.0 - geom.alpha_diff_core)
    )
    d_z0 = 1.0 / np.maximum(gamma_air, 1.0e-12)
    return ZoneLTI5StateParams(
        c_core=c_core,
        c_perim=c_perim,
        c_mass=c_mass,
        c_w1=c_w1,
        c_w2=c_w2,
        g_cp=g_cp,
        g_m_core=g_m_core,
        g_m_perim=g_m_perim,
        g_p_w1=g_p_w1,
        g_w1_w2=g_w1_w2,
        g_w2_amb=g_w2_amb,
        g_int=g_int,
        a2_base=a2_base,
        c_prev_x=c_prev_x,
        c_out=c_out,
        d_z0=d_z0,
        inv_a2_h=inv_a2_h,
        g_int_row_sum=g_int_row_sum,
    )