"""Pure NumPy/SciPy 2-Node RC geometry prior extraction with graceful fallback."""

from __future__ import annotations

import numpy as np

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover - optional SciPy fallback
    ndimage = None

from smart_buildings.baselines.pg_aempc.types import (
    CAP_AIR_CV_PDE,
    CP_EXT_PRIOR,
    CP_INT_WALL_PRIOR,
    CV_AREA_M2,
    CV_SIDE_M,
    CV_VOL_M3,
    DT_SEC,
    GM_PER_M2,
    G_IN_EXT_FACE_PRIOR,
    G_IN_INT_FACE_PRIOR,
    RHO_EXT_PRIOR,
    RHO_INT_WALL_PRIOR,
    RHO_MASS_PRIOR,
    U_EXT_PRIOR,
    Z_HEIGHT_M,
    RCParams,
    ZoneGeometry,
)


def _fallback_geometry(v_zones: int) -> ZoneGeometry:
    """Return sensible homogeneous 2-Node priors when floor maps are unavailable."""
    v = max(int(v_zones), 0)
    n_tot = np.full(v, 3000.0, dtype=np.float64)
    area_m2 = CV_AREA_M2 * n_tot
    l_ext_m = np.full(v, 10.0, dtype=np.float64)
    n_ext_faces = np.full(v, 50.0, dtype=np.float64)
    n_int_faces = np.full(v, 60.0, dtype=np.float64)
    l_int_wall_mat = np.zeros((v, v), dtype=np.float64)
    l_door_mat = np.zeros((v, v), dtype=np.float64)
    return ZoneGeometry(
        used_floor_plan=False,
        n_tot=n_tot,
        area_m2=area_m2,
        l_ext_m=l_ext_m,
        n_ext_faces=n_ext_faces,
        n_int_faces=n_int_faces,
        l_int_wall_mat=l_int_wall_mat,
        l_door_mat=l_door_mat,
    )


def extract_geometry_priors(
    floor_plan: np.ndarray | None,
    zone_map: np.ndarray | None,
    room_nums: np.ndarray,
    num_floors: int = 1,
) -> ZoneGeometry:
    """Extract room areas, exterior perimeters, wall faces, and inter-zone coupling."""
    del num_floors  # Multi-floor grids stack vertically with exterior padding rows.
    room_nums_arr = np.asarray(room_nums, dtype=np.int64)
    v_zones = int(room_nums_arr.size)
    if v_zones <= 0 or ndimage is None or floor_plan is None or zone_map is None:
        return _fallback_geometry(v_zones)

    fp = np.asarray(floor_plan, dtype=np.int32)
    zm = np.asarray(zone_map, dtype=np.int32)
    if fp.ndim != 2 or zm.ndim != 2 or fp.shape != zm.shape or min(fp.shape) < 3:
        return _fallback_geometry(v_zones)

    # Replicate building_utils.guarantee_air_padding_in_frame so wall classification
    # matches the PDE domain even when walls sit flush against the grid border.
    pad_top = int(np.any(fp[0, :] == 1))
    pad_bot = int(np.any(fp[-1, :] == 1))
    pad_left = int(np.any(fp[:, 0] == 1))
    pad_right = int(np.any(fp[:, -1] == 1))
    if pad_top or pad_bot or pad_left or pad_right:
        pad_width = ((pad_top, pad_bot), (pad_left, pad_right))
        fp = np.pad(fp, pad_width=pad_width, mode="constant", constant_values=2)
        zm = np.pad(zm, pad_width=pad_width, mode="constant", constant_values=2)

    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    labels, num_rooms = ndimage.label(zm == 0, structure=struct4)
    if num_rooms != v_zones:
        return _fallback_geometry(v_zones)
    if (
        np.any(room_nums_arr < 1)
        or np.any(room_nums_arr > num_rooms)
        or np.unique(room_nums_arr).size != v_zones
    ):
        return _fallback_geometry(v_zones)

    label_to_zidx = np.full(num_rooms + 1, -1, dtype=np.int32)
    for z_idx, r_num in enumerate(room_nums_arr):
        label_to_zidx[int(r_num)] = z_idx
    z_grid = label_to_zidx[labels]

    valid_cells = z_grid >= 0
    n_tot = np.bincount(z_grid[valid_cells], minlength=v_zones).astype(np.float64)
    if np.any(n_tot <= 0.0):
        return _fallback_geometry(v_zones)
    area_m2 = CV_AREA_M2 * n_tot

    # Replicate enlarge_exterior_walls(amount=2) from building.py / building_utils.py.
    ext_air = fp == 2
    shell = ndimage.binary_dilation(ext_air, structure=struct4) & (~ext_air)
    wall_all = fp == 1
    ext_wall = wall_all & (ndimage.distance_transform_edt(~shell) <= 2.0)
    int_wall = wall_all & (~ext_wall)

    ext_shell_faces = np.zeros(v_zones, dtype=np.float64)
    n_ext_faces = np.zeros(v_zones, dtype=np.float64)
    n_int_faces = np.zeros(v_zones, dtype=np.float64)

    rows, cols = z_grid.shape
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0 = max(0, -dr)
        r1 = rows - max(0, dr)
        c0 = max(0, -dc)
        c1 = cols - max(0, dc)
        src = z_grid[r0:r1, c0:c1]
        in_room = src >= 0
        nbr_shell = shell[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        nbr_ext = ext_wall[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        nbr_int = int_wall[r0 + dr : r1 + dr, c0 + dc : c1 + dc]

        ext_shell_faces += np.bincount(src[in_room & nbr_shell], minlength=v_zones)
        n_ext_faces += np.bincount(src[in_room & nbr_ext], minlength=v_zones)
        n_int_faces += np.bincount(src[in_room & nbr_int], minlength=v_zones)

    l_ext_m = CV_SIDE_M * ext_shell_faces

    l_int_wall_mat = np.zeros((v_zones, v_zones), dtype=np.float64)
    l_door_mat = np.zeros((v_zones, v_zones), dtype=np.float64)

    # Same-floor inter-zone adjacency separated by 1 CV wall/door (2-pixel stride).
    if rows >= 3:
        z_top = z_grid[:-2, :]
        z_bot = z_grid[2:, :]
        v_mask = (z_top >= 0) & (z_bot >= 0) & (z_top != z_bot) & (zm[1:-1, :] == 1)
        if np.any(v_mask):
            z1 = z_top[v_mask]
            z2 = z_bot[v_mask]
            mid_fp = fp[1:-1, :][v_mask]
            door_m = mid_fp == 0
            wall_m = mid_fp == 1
            if np.any(door_m):
                np.add.at(l_door_mat, (z1[door_m], z2[door_m]), CV_SIDE_M)
                np.add.at(l_door_mat, (z2[door_m], z1[door_m]), CV_SIDE_M)
            if np.any(wall_m):
                np.add.at(l_int_wall_mat, (z1[wall_m], z2[wall_m]), CV_SIDE_M)
                np.add.at(l_int_wall_mat, (z2[wall_m], z1[wall_m]), CV_SIDE_M)

    if cols >= 3:
        z_left = z_grid[:, :-2]
        z_right = z_grid[:, 2:]
        h_mask = (
            (z_left >= 0) & (z_right >= 0) & (z_left != z_right) & (zm[:, 1:-1] == 1)
        )
        if np.any(h_mask):
            z1 = z_left[h_mask]
            z2 = z_right[h_mask]
            mid_fp = fp[:, 1:-1][h_mask]
            door_m = mid_fp == 0
            wall_m = mid_fp == 1
            if np.any(door_m):
                np.add.at(l_door_mat, (z1[door_m], z2[door_m]), CV_SIDE_M)
                np.add.at(l_door_mat, (z2[door_m], z1[door_m]), CV_SIDE_M)
            if np.any(wall_m):
                np.add.at(l_int_wall_mat, (z1[wall_m], z2[wall_m]), CV_SIDE_M)
                np.add.at(l_int_wall_mat, (z2[wall_m], z1[wall_m]), CV_SIDE_M)

    np.fill_diagonal(l_int_wall_mat, 0.0)
    np.fill_diagonal(l_door_mat, 0.0)

    return ZoneGeometry(
        used_floor_plan=True,
        n_tot=n_tot,
        area_m2=area_m2,
        l_ext_m=l_ext_m,
        n_ext_faces=n_ext_faces,
        n_int_faces=n_int_faces,
        l_int_wall_mat=l_int_wall_mat,
        l_door_mat=l_door_mat,
    )


def init_rc_params(geom: ZoneGeometry) -> RCParams:
    """Build 2-Node RC thermal network priors from extracted zone geometry."""
    v_zones = int(geom.n_tot.size)
    c_air_0 = CAP_AIR_CV_PDE * geom.n_tot
    c_wall_fast_0 = DT_SEC * (
        G_IN_EXT_FACE_PRIOR * geom.n_ext_faces
        + G_IN_INT_FACE_PRIOR * geom.n_int_faces
    )
    c_ext_wall_raw = geom.n_ext_faces * CV_VOL_M3 * RHO_EXT_PRIOR * CP_EXT_PRIOR
    c_int_wall_raw = (
        0.5 * geom.n_int_faces * CV_VOL_M3 * RHO_INT_WALL_PRIOR * CP_INT_WALL_PRIOR
    )
    c_wall_slow_0 = 0.25 * c_ext_wall_raw + 0.50 * c_int_wall_raw
    c_slab_per_rho = (Z_HEIGHT_M * CV_AREA_M2 * 1000.0) * geom.n_tot
    g_m = GM_PER_M2 * geom.area_m2
    g_ext_0 = U_EXT_PRIOR * geom.l_ext_m * Z_HEIGHT_M

    g_int_0 = Z_HEIGHT_M * (2.60 * geom.l_int_wall_mat + 15.0 * geom.l_door_mat)
    g_int_0 = 0.5 * (g_int_0 + g_int_0.T)
    np.fill_diagonal(g_int_0, 0.0)

    theta_glob = np.ones(4, dtype=np.float64)
    theta_zone_c_wall = np.ones(v_zones, dtype=np.float64)
    theta_zone_ext = np.ones(v_zones, dtype=np.float64)
    rho_m_hat = float(RHO_MASS_PRIOR)

    c_eff = theta_glob[0] * c_air_0 + theta_zone_c_wall * c_wall_fast_0
    c_m = rho_m_hat * c_slab_per_rho + theta_zone_c_wall * c_wall_slow_0
    g_ext = theta_zone_ext * g_ext_0
    g_int = theta_glob[3] * g_int_0

    return RCParams(
        c_air_0=c_air_0,
        c_wall_fast_0=c_wall_fast_0,
        c_wall_slow_0=c_wall_slow_0,
        c_slab_per_rho=c_slab_per_rho,
        g_m=g_m,
        g_ext_0=g_ext_0,
        g_int_0=g_int_0,
        theta_glob=theta_glob,
        theta_zone_c_wall=theta_zone_c_wall,
        theta_zone_ext=theta_zone_ext,
        rho_m_hat=rho_m_hat,
        c_eff=c_eff,
        c_m=c_m,
        g_ext=g_ext,
        g_int=g_int,
    )
