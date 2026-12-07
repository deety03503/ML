"""GeoExtract-v2 (exact enlarge_exterior_walls fix) and pure-NumPy 2-layer GeoParamNet."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping

import numpy as np

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover - optional pure-NumPy fallback
    ndimage = None

from .types import (
    CAP_AIR_CV_PDE,
    CP_EXT_PRIOR,
    CP_INT_WALL_PRIOR,
    CV_AREA_M2,
    CV_SIDE_M,
    CV_VOL_M3,
    DT_SEC,
    GM_PER_M2,
    G_IN_INT_FACE_PRIOR,
    RHO_EXT_PRIOR,
    RHO_INT_WALL_PRIOR,
    RHO_MASS_PRIOR,
    RLMPCConfig,
    U_EXT_PRIOR,
    Z_HEIGHT_M,
    RCParams3Node,
    ZoneGeometry3Node,
)


def _silu(x: np.ndarray) -> np.ndarray:
    x_safe = np.clip(x, -40.0, 40.0)
    return x * (1.0 / (1.0 + np.exp(-x_safe)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_safe = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_safe))


def _layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def _dilate4_numpy(mask: np.ndarray) -> np.ndarray:
    if ndimage is not None:
        struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        return ndimage.binary_dilation(mask, structure=struct4)
    out = mask.copy()
    if mask.shape[0] > 1:
        out[1:, :] |= mask[:-1, :]
        out[:-1, :] |= mask[1:, :]
    if mask.shape[1] > 1:
        out[:, 1:] |= mask[:, :-1]
        out[:, :-1] |= mask[:, 1:]
    return out


def _label4_numpy(mask: np.ndarray) -> tuple[np.ndarray, int]:
    if ndimage is not None:
        struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        return ndimage.label(mask, structure=struct4)
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    cur = 0
    for r in range(h):
        for c in range(w):
            if mask[r, c] and labels[r, c] == 0:
                cur += 1
                q = deque([(r, c)])
                labels[r, c] = cur
                while q:
                    rr, cc = q.popleft()
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = rr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and labels[nr, nc] == 0:
                            labels[nr, nc] = cur
                            q.append((nr, nc))
    return labels, cur


def _edt_numpy(fg_mask: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance transform with SciPy fast path and NumPy 2-pass fallback."""
    if ndimage is not None:
        return ndimage.distance_transform_edt(fg_mask)
    # 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher)
    h, w = fg_mask.shape
    inf = 1.0e12
    g = np.where(fg_mask, inf, 0.0)
    # Along rows
    for c in range(w):
        if np.any(g[:, c] == 0.0):
            # forward & backward pass for 1D exact L1/parabola envelope
            d = np.where(g[:, c] == 0.0, 0.0, inf)
            for r in range(1, h):
                if d[r - 1] + 1.0 < d[r]:
                    d[r] = d[r - 1] + 1.0
            for r in range(h - 2, -1, -1):
                if d[r + 1] + 1.0 < d[r]:
                    d[r] = d[r + 1] + 1.0
            g[:, c] = d * d
    # Exact 1D parabola envelope across columns
    out = np.empty((h, w), dtype=np.float64)
    v = np.zeros(w, dtype=np.int32)
    z = np.zeros(w + 1, dtype=np.float64)
    for r in range(h):
        f = g[r]
        k = 0
        v[0] = 0
        z[0] = -inf
        z[1] = inf
        for q in range(1, w):
            while True:
                p = v[k]
                s = ((f[q] + q * q) - (f[p] + p * p)) / (2.0 * (q - p))
                if s <= z[k]:
                    k -= 1
                else:
                    break
            k += 1
            v[k] = q
            z[k] = s
            z[k + 1] = inf
        k = 0
        for q in range(w):
            while z[k + 1] < q:
                k += 1
            p = v[k]
            out[r, q] = np.sqrt(max((q - p) * (q - p) + f[p], 0.0))
    return out


def _find_bboxes(z_grid: np.ndarray, v_zones: int) -> list[tuple[int, int, int, int]]:
    """Fast bounding boxes [(r0, r1, c0, c1)] for each zone 0..V-1."""
    if ndimage is not None:
        objs = ndimage.find_objects(z_grid + 1, max_label=v_zones)
        boxes: list[tuple[int, int, int, int]] = []
        for sl in objs:
            if sl is None:
                boxes.append((0, 1, 0, 1))
            else:
                boxes.append((sl[0].start, sl[0].stop, sl[1].start, sl[1].stop))
        return boxes
    boxes = []
    for z in range(v_zones):
        rs, cs = np.nonzero(z_grid == z)
        if rs.size == 0:
            boxes.append((0, 1, 0, 1))
        else:
            boxes.append((int(rs.min()), int(rs.max()) + 1, int(cs.min()), int(cs.max()) + 1))
    return boxes


def _fallback_geometry_3node(v_zones: int) -> ZoneGeometry3Node:
    """Canonical 12m x 10m room priors when floor maps are unavailable."""
    v = max(int(v_zones), 0)
    n_tot = np.full(v, 3000.0, dtype=np.float64)
    n_ext_aug = np.full(v, 100.0, dtype=np.float64)
    n_mass = np.full(v, 2900.0, dtype=np.float64)
    area_m2 = CV_AREA_M2 * n_tot
    area_mass_m2 = CV_AREA_M2 * n_mass
    l_ext_m = np.full(v, 10.0, dtype=np.float64)
    n_ext_faces = np.full(v, 50.0, dtype=np.float64)
    n_int_faces = np.full(v, 60.0, dtype=np.float64)
    l_int_wall_mat = np.zeros((v, v), dtype=np.float64)
    l_door_mat = np.zeros((v, v), dtype=np.float64)

    g_z = np.zeros((v, 18), dtype=np.float32)
    if v > 0:
        g_z[:, 0] = np.log(120.0 / 100.0)
        g_z[:, 1] = 100.0 / 3000.0
        g_z[:, 2] = 2900.0 / 3000.0
        g_z[:, 3] = 10.0 / 120.0
        g_z[:, 4] = 0.0
        g_z[:, 5] = 0.0
        g_z[:, 6] = 4.0 / 3000.0
        g_z[:, 7] = 0.0
        g_z[:, 8] = 1.4 / 10.0
        g_z[:, 9] = 6.2 / 10.0
        g_z[:, 10] = 3.46 / 10.0
        g_z[:, 11] = np.log1p(12.0 / 10.0)
        g_z[:, 12] = (12.0 / np.sqrt(12.0)) / 10.0
        g_z[:, 13] = 1.0
        g_z[:, 14] = 20.0 / 3000.0 * 100.0
        g_z[:, 15] = 0.77 / 5.0
        g_z[:, 16] = 0.0
        g_z[:, 17] = 0.0
    boundary_exposure = g_z[:, [1, 5, 2, 15]].copy()

    return ZoneGeometry3Node(
        used_floor_plan=False,
        n_tot=n_tot,
        n_ext_aug=n_ext_aug,
        n_mass=n_mass,
        area_m2=area_m2,
        area_mass_m2=area_mass_m2,
        l_ext_m=l_ext_m,
        n_ext_faces=n_ext_faces,
        n_int_faces=n_int_faces,
        l_int_wall_mat=l_int_wall_mat,
        l_door_mat=l_door_mat,
        g_z=g_z,
        e_raw=np.zeros((0, 6), dtype=np.float32),
        edge_src=np.zeros(0, dtype=np.int32),
        edge_dst=np.zeros(0, dtype=np.int32),
        w_adj=np.zeros((v, v), dtype=np.float32),
        boundary_exposure=boundary_exposure,
    )


def extract_geometry_v2(
    floor_plan: np.ndarray | None,
    zone_map: np.ndarray | None,
    room_nums: np.ndarray,
    num_floors: int = 1,
) -> ZoneGeometry3Node:
    """Extract 3-Node geometry with exact enlarge_exterior_walls into zm==0, 18 node & 6 edge features."""
    del num_floors
    room_nums_arr = np.asarray(room_nums, dtype=np.int64)
    v_zones = int(room_nums_arr.size)
    if v_zones <= 0 or floor_plan is None or zone_map is None:
        return _fallback_geometry_3node(v_zones)

    fp = np.asarray(floor_plan, dtype=np.int32)
    zm = np.asarray(zone_map, dtype=np.int32)
    if fp.ndim != 2 or zm.ndim != 2 or fp.shape != zm.shape or min(fp.shape) < 3:
        return _fallback_geometry_3node(v_zones)

    # Replicate building_utils.guarantee_air_padding_in_frame
    pad_top = int(np.any(fp[0, :] != 2))
    pad_bot = int(np.any(fp[-1, :] != 2))
    pad_left = int(np.any(fp[:, 0] != 2))
    pad_right = int(np.any(fp[:, -1] != 2))
    if pad_top or pad_bot or pad_left or pad_right:
        pad_w = ((pad_top, pad_bot), (pad_left, pad_right))
        fp = np.pad(fp, pad_width=pad_w, mode="constant", constant_values=2)
        zm = np.pad(zm, pad_width=pad_w, mode="constant", constant_values=2)

    labels, num_rooms = _label4_numpy(zm == 0)
    if num_rooms != v_zones:
        return _fallback_geometry_3node(v_zones)
    if (
        np.any(room_nums_arr < 1)
        or np.any(room_nums_arr > num_rooms)
        or np.unique(room_nums_arr).size != v_zones
    ):
        return _fallback_geometry_3node(v_zones)

    label_to_zidx = np.full(num_rooms + 1, -1, dtype=np.int32)
    for z_idx, r_num in enumerate(room_nums_arr):
        label_to_zidx[int(r_num)] = z_idx
    z_grid = label_to_zidx[labels]

    valid_cells = z_grid >= 0
    n_tot = np.bincount(z_grid[valid_cells], minlength=v_zones).astype(np.float64)
    if np.any(n_tot <= 0.0):
        return _fallback_geometry_3node(v_zones)
    area_m2 = CV_AREA_M2 * n_tot

    # Exact enlarge_exterior_walls into BOTH fp==1 and zm==0 (building_utils.py:484-507)
    ext_air = fp == 2
    ext_orig = (fp == 1) & _dilate4_numpy(ext_air)
    edt_ext_orig = _edt_numpy(~ext_orig)
    ext_aug = (np.round(edt_ext_orig, 2) <= 2.0) & (~ext_air)
    edt_ext_air_m = CV_SIDE_M * _edt_numpy(~ext_air)

    wall_all = fp == 1
    ext_wall = wall_all & ext_aug
    int_wall = wall_all & (~ext_aug)

    omega_mass_all = valid_cells & (~ext_aug) & (~wall_all)
    n_ext_aug = np.bincount(z_grid[valid_cells & ext_aug], minlength=v_zones).astype(np.float64)
    n_mass_raw = np.bincount(z_grid[omega_mass_all], minlength=v_zones).astype(np.float64)
    n_mass = np.maximum(n_mass_raw, 1.0)
    area_mass_m2 = CV_AREA_M2 * n_mass

    # Convex 2-orthogonal-face CORNER CVs inside Omega_z & ext_aug
    rows, cols = z_grid.shape
    bnd = ext_wall | ext_air
    near_u = np.zeros_like(bnd)
    near_d = np.zeros_like(bnd)
    near_l = np.zeros_like(bnd)
    near_r = np.zeros_like(bnd)
    for shift in (1, 2):
        if rows > shift:
            near_u[shift:, :] |= bnd[:-shift, :]
            near_d[:-shift, :] |= bnd[shift:, :]
        if cols > shift:
            near_l[:, shift:] |= bnd[:, :-shift]
            near_r[:, :-shift] |= bnd[:, shift:]
    corner_cv_mask = valid_cells & ext_aug & ((near_u | near_d) & (near_l | near_r))
    n_corner_cv = np.bincount(z_grid[corner_cv_mask], minlength=v_zones).astype(np.float64)

    # Boundary face counts (shell, ext_wall, int_wall)
    ext_shell_faces = np.zeros(v_zones, dtype=np.float64)
    n_ext_faces = np.zeros(v_zones, dtype=np.float64)
    n_int_faces = np.zeros(v_zones, dtype=np.float64)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0 = max(0, -dr)
        r1 = rows - max(0, dr)
        c0 = max(0, -dc)
        c1 = cols - max(0, dc)
        src = z_grid[r0:r1, c0:c1]
        in_room = src >= 0
        nbr_shell = ext_orig[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        nbr_ext = ext_wall[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        nbr_int = int_wall[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        ext_shell_faces += np.bincount(src[in_room & nbr_shell], minlength=v_zones)
        n_ext_faces += np.bincount(src[in_room & nbr_ext], minlength=v_zones)
        n_int_faces += np.bincount(src[in_room & nbr_int], minlength=v_zones)
    l_ext_m = CV_SIDE_M * np.maximum(ext_shell_faces, n_ext_faces)

    # Same-floor inter-zone adjacency separated by 1 CV wall/door
    l_int_wall_mat = np.zeros((v_zones, v_zones), dtype=np.float64)
    l_door_mat = np.zeros((v_zones, v_zones), dtype=np.float64)
    if rows >= 3:
        z_top = z_grid[:-2, :]
        z_bot = z_grid[2:, :]
        v_mask = (z_top >= 0) & (z_bot >= 0) & (z_top != z_bot) & (zm[1:-1, :] == 1)
        if np.any(v_mask):
            z1, z2 = z_top[v_mask], z_bot[v_mask]
            mid_fp = fp[1:-1, :][v_mask]
            dm, wm = mid_fp == 0, mid_fp == 1
            if np.any(dm):
                np.add.at(l_door_mat, (z1[dm], z2[dm]), CV_SIDE_M)
                np.add.at(l_door_mat, (z2[dm], z1[dm]), CV_SIDE_M)
            if np.any(wm):
                np.add.at(l_int_wall_mat, (z1[wm], z2[wm]), CV_SIDE_M)
                np.add.at(l_int_wall_mat, (z2[wm], z1[wm]), CV_SIDE_M)
    if cols >= 3:
        z_left = z_grid[:, :-2]
        z_right = z_grid[:, 2:]
        h_mask = (z_left >= 0) & (z_right >= 0) & (z_left != z_right) & (zm[:, 1:-1] == 1)
        if np.any(h_mask):
            z1, z2 = z_left[h_mask], z_right[h_mask]
            mid_fp = fp[:, 1:-1][h_mask]
            dm, wm = mid_fp == 0, mid_fp == 1
            if np.any(dm):
                np.add.at(l_door_mat, (z1[dm], z2[dm]), CV_SIDE_M)
                np.add.at(l_door_mat, (z2[dm], z1[dm]), CV_SIDE_M)
            if np.any(wm):
                np.add.at(l_int_wall_mat, (z1[wm], z2[wm]), CV_SIDE_M)
                np.add.at(l_int_wall_mat, (z2[wm], z1[wm]), CV_SIDE_M)
    np.fill_diagonal(l_int_wall_mat, 0.0)
    np.fill_diagonal(l_door_mat, 0.0)

    # Bounding-box fast extraction of 18 node features & zone centroids
    boxes = _find_bboxes(z_grid, v_zones)
    g_z = np.zeros((v_zones, 18), dtype=np.float32)
    centroids_m = np.zeros((v_zones, 2), dtype=np.float64)

    for z_idx in range(v_zones):
        r0, r1, c0, c1 = boxes[z_idx]
        sub_mask = z_grid[r0:r1, c0:c1] == z_idx
        sub_pad = np.pad(sub_mask.astype(np.int32), 1, mode="constant", constant_values=0)
        win_sum = sub_pad[:-1, :-1] + sub_pad[:-1, 1:] + sub_pad[1:, :-1] + sub_pad[1:, 1:]
        n_2x2_conv = float(np.sum(win_sum == 1))
        n_2x2_conc = float(np.sum(win_sum == 3))

        rr, cc = np.nonzero(sub_mask)
        r_abs = (rr + r0).astype(np.float64) * CV_SIDE_M
        c_abs = (cc + c0).astype(np.float64) * CV_SIDE_M
        centroids_m[z_idx, 0] = float(np.mean(r_abs))
        centroids_m[z_idx, 1] = float(np.mean(c_abs))

        if r_abs.size >= 4:
            dr_m = r_abs - centroids_m[z_idx, 0]
            dc_m = c_abs - centroids_m[z_idx, 1]
            c_rr = float(np.mean(dr_m * dr_m))
            c_cc = float(np.mean(dc_m * dc_m))
            c_rc = float(np.mean(dr_m * dc_m))
            tr = c_rr + c_cc
            disc = np.sqrt(max((c_rr - c_cc) ** 2 + 4.0 * c_rc * c_rc, 0.0))
            lam_max = max(0.5 * (tr + disc), 1e-4)
            lam_min = max(0.5 * (tr - disc), 1e-4)
        else:
            lam_max = 1.0
            lam_min = 1.0

        d_air_vals = edt_ext_air_m[r0:r1, c0:c1][sub_mask]
        q10_air = float(np.percentile(d_air_vals, 10.0))
        q50_air = float(np.percentile(d_air_vals, 50.0))
        std_air = float(np.std(d_air_vals))

        # Virtual diffusers on 10-CV grid with >=3 CV wall clearance
        edt_room = _edt_numpy(sub_pad > 0)[1:-1, 1:-1]
        grid_r = ((np.arange(r0, r1) % 10) == 0)[:, None]
        grid_c = ((np.arange(c0, c1) % 10) == 0)[None, :]
        diff_mask = sub_mask & grid_r & grid_c & (edt_room >= 3.0)
        if not np.any(diff_mask):
            max_edt = float(np.max(edt_room))
            diff_mask = sub_mask & (edt_room >= 0.7 * max_edt)
        n_diff = float(np.sum(diff_mask))
        edt_diff_m = CV_SIDE_M * _edt_numpy(~diff_mask)
        diff_lag = float(np.mean(edt_diff_m[sub_mask]))

        bbox_cells = float((r1 - r0) * (c1 - c0))
        nt_z = n_tot[z_idx]
        az = max(area_m2[z_idx], 1.0)

        g_z[z_idx, 0] = np.log(az / 100.0)
        g_z[z_idx, 1] = n_ext_aug[z_idx] / nt_z
        g_z[z_idx, 2] = n_mass_raw[z_idx] / nt_z
        g_z[z_idx, 3] = l_ext_m[z_idx] / az
        g_z[z_idx, 4] = n_corner_cv[z_idx] / max(n_ext_faces[z_idx], 1.0)
        g_z[z_idx, 5] = n_corner_cv[z_idx] / nt_z
        g_z[z_idx, 6] = n_2x2_conv / nt_z
        g_z[z_idx, 7] = n_2x2_conc / nt_z
        g_z[z_idx, 8] = q10_air / 10.0
        g_z[z_idx, 9] = q50_air / 10.0
        g_z[z_idx, 10] = std_air / 10.0
        g_z[z_idx, 11] = np.log1p(min(max(lam_max / lam_min, 1.0), 100.0))
        g_z[z_idx, 12] = np.sqrt(lam_max) / 10.0
        g_z[z_idx, 13] = nt_z / max(bbox_cells, 1.0)
        g_z[z_idx, 14] = (n_diff / nt_z) * 100.0
        g_z[z_idx, 15] = diff_lag / 5.0
        g_z[z_idx, 16] = float(np.sum(l_int_wall_mat[z_idx, :])) / az
        g_z[z_idx, 17] = float(np.sum(l_door_mat[z_idx, :])) / az

    boundary_exposure = g_z[:, [1, 5, 2, 15]].copy()

    # Edge features (6D) & row-normalized W_adj (V, V)
    coupling_raw = l_int_wall_mat + 5.0 * l_door_mat
    edge_u, edge_v = np.nonzero(coupling_raw > 0.0)
    n_edges = int(edge_u.size)
    if n_edges > 0:
        lw = l_int_wall_mat[edge_u, edge_v]
        ld = l_door_mat[edge_u, edge_v]
        au = np.maximum(area_m2[edge_u], 10.0)
        av = np.maximum(area_m2[edge_v], 10.0)
        dist_m = np.linalg.norm(centroids_m[edge_u] - centroids_m[edge_v], axis=1)
        e_raw = np.column_stack(
            (
                lw / au,
                ld / au,
                (lw + 5.0 * ld) / au,
                np.log(np.maximum(area_m2[edge_u], 1.0) / np.maximum(area_m2[edge_v], 1.0)),
                g_z[edge_u, 1].astype(np.float64) - g_z[edge_v, 1].astype(np.float64),
                dist_m / 20.0,
            )
        ).astype(np.float32)
        row_sum = np.sum(coupling_raw, axis=1, keepdims=True)
        w_adj = np.where(row_sum > 1e-8, coupling_raw / np.maximum(row_sum, 1e-8), 0.0).astype(
            np.float32
        )
    else:
        e_raw = np.zeros((0, 6), dtype=np.float32)
        w_adj = np.zeros((v_zones, v_zones), dtype=np.float32)

    return ZoneGeometry3Node(
        used_floor_plan=True,
        n_tot=n_tot,
        n_ext_aug=n_ext_aug,
        n_mass=n_mass,
        area_m2=area_m2,
        area_mass_m2=area_mass_m2,
        l_ext_m=l_ext_m,
        n_ext_faces=n_ext_faces,
        n_int_faces=n_int_faces,
        l_int_wall_mat=l_int_wall_mat,
        l_door_mat=l_door_mat,
        g_z=g_z,
        e_raw=e_raw,
        edge_src=edge_u.astype(np.int32),
        edge_dst=edge_v.astype(np.int32),
        w_adj=w_adj,
        boundary_exposure=boundary_exposure,
    )


class GeoParamNet:
    """Pure-NumPy 2-layer MeshGraphNets predicting SPD-preserving geometry multipliers at Turn 0."""

    def __init__(
        self,
        weights: Mapping[str, np.ndarray] | None = None,
        kappa_max: float = 0.45,
    ) -> None:
        self.kappa_max = float(kappa_max)
        self.has_weights = False
        if weights is not None and "wm/geo_node_in_w" in weights and "wm/geo_out_node_w" in weights:
            self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items() if k.startswith("wm/geo_")}
            self.has_weights = True
        else:
            self.w = {}

    def forward(
        self,
        geom: ZoneGeometry3Node,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (psi_ca, psi_cm, psi_cw, psi_gext, psi_gint, eta_w, e_stat)."""
        v_zones = int(geom.n_tot.size)
        ones_v = np.ones(v_zones, dtype=np.float64)
        ones_mat = np.ones((v_zones, v_zones), dtype=np.float64)
        half_v = np.full(v_zones, 0.50, dtype=np.float64)
        zero_stat = np.zeros((v_zones, 16), dtype=np.float32)

        if v_zones == 0 or (not geom.used_floor_plan) or (not self.has_weights):
            return ones_v, ones_v, ones_v, ones_v, ones_mat, half_v, zero_stat

        w = self.w
        h_v = _silu(
            _layer_norm(
                geom.g_z @ w["wm/geo_node_in_w"] + w["wm/geo_node_in_b"],
                w["wm/geo_node_in_ln_g"],
                w["wm/geo_node_in_ln_b"],
            )
        )
        n_edges = int(geom.edge_src.size)
        if n_edges > 0:
            h_e = _silu(
                _layer_norm(
                    geom.e_raw @ w["wm/geo_edge_in_w"] + w["wm/geo_edge_in_b"],
                    w["wm/geo_edge_in_ln_g"],
                    w["wm/geo_edge_in_ln_b"],
                )
            )
            src = geom.edge_src
            dst = geom.edge_dst
            deg = np.maximum(np.bincount(src, minlength=v_zones).astype(np.float32), 1.0)[:, None]
            for l_idx in (0, 1):
                p = f"wm/geo_mp{l_idx}"
                e_in = np.concatenate((h_v[src], h_v[dst], h_e), axis=1)
                m_e = _silu(e_in @ w[f"{p}_edge_w1"] + w[f"{p}_edge_b1"])
                m_e = m_e @ w[f"{p}_edge_w2"] + w[f"{p}_edge_b2"]
                h_e = _layer_norm(h_e + m_e, w[f"{p}_edge_ln_g"], w[f"{p}_edge_ln_b"])

                agg = np.zeros((v_zones, h_e.shape[1]), dtype=np.float32)
                np.add.at(agg, src, h_e)
                agg /= np.sqrt(deg)
                n_in = np.concatenate((h_v, agg), axis=1)
                m_n = _silu(n_in @ w[f"{p}_node_w1"] + w[f"{p}_node_b1"])
                m_n = m_n @ w[f"{p}_node_w2"] + w[f"{p}_node_b2"]
                h_v = _layer_norm(h_v + m_n, w[f"{p}_node_ln_g"], w[f"{p}_node_ln_b"])

            raw_e = (h_e @ w["wm/geo_out_edge_w"] + w["wm/geo_out_edge_b"]).ravel().astype(np.float64)
            psi_gint_raw = np.ones((v_zones, v_zones), dtype=np.float64)
            e_mat = np.zeros((v_zones, v_zones), dtype=np.float64)
            e_mat[src, dst] = raw_e
            e_sym = 0.5 * (e_mat + e_mat.T)
            psi_gint = np.exp(self.kappa_max * np.tanh(e_sym))
            np.fill_diagonal(psi_gint, 1.0)
            psi_gint = np.where(e_mat != 0.0, psi_gint, psi_gint_raw)
        else:
            for l_idx in (0, 1):
                p = f"wm/geo_mp{l_idx}"
                agg = np.zeros_like(h_v)
                n_in = np.concatenate((h_v, agg), axis=1)
                m_n = _silu(n_in @ w[f"{p}_node_w1"] + w[f"{p}_node_b1"])
                m_n = m_n @ w[f"{p}_node_w2"] + w[f"{p}_node_b2"]
                h_v = _layer_norm(h_v + m_n, w[f"{p}_node_ln_g"], w[f"{p}_node_ln_b"])
            psi_gint = ones_mat

        out_n = (h_v @ w["wm/geo_out_node_w"] + w["wm/geo_out_node_b"]).astype(np.float64)
        psi_ca = np.exp(self.kappa_max * np.tanh(out_n[:, 0]))
        psi_cm = np.exp(self.kappa_max * np.tanh(out_n[:, 1]))
        psi_cw = np.exp(self.kappa_max * np.tanh(out_n[:, 2]))
        psi_gext = np.exp(self.kappa_max * np.tanh(out_n[:, 3]))
        eta_w = 0.25 + 0.50 * _sigmoid(out_n[:, 4])

        e_stat = np.tanh(h_v @ w["wm/geo_stat_w"] + w["wm/geo_stat_b"]).astype(np.float32)
        return psi_ca, psi_cm, psi_cw, psi_gext, psi_gint, eta_w, e_stat


def init_rc_params_3node(
    geom: ZoneGeometry3Node,
    gnn: GeoParamNet | None = None,
    cfg: RLMPCConfig | None = None,
) -> RCParams3Node:
    """Build 3-Node Air-Mass-Wall RC thermal network parameters from GeoExtract-v2 & GeoParamNet."""
    v_zones = int(geom.n_tot.size)
    kappa = cfg.geo_kappa_max if cfg is not None else 0.45
    if gnn is None:
        gnn = GeoParamNet(None, kappa_max=kappa)
    psi_ca, psi_cm, psi_cw, psi_gext, psi_gint, eta_w, e_stat = gnn.forward(geom)

    # Interior mass & air CVs live strictly on Omega_mass (excluding 2-CV enlarged exterior walls)
    c_air_0 = CAP_AIR_CV_PDE * geom.n_mass
    c_int_w_fast_0 = DT_SEC * G_IN_INT_FACE_PRIOR * geom.n_int_faces
    c_int_w_slow_0 = 0.25 * geom.n_int_faces * CV_VOL_M3 * RHO_INT_WALL_PRIOR * CP_INT_WALL_PRIOR
    c_wall_0 = CV_VOL_M3 * geom.n_ext_aug * RHO_EXT_PRIOR * CP_EXT_PRIOR
    c_slab_per_rho = (Z_HEIGHT_M * CV_AREA_M2 * 1000.0) * geom.n_mass

    g_m = GM_PER_M2 * geom.area_mass_m2
    g_ext_0 = U_EXT_PRIOR * geom.l_ext_m * Z_HEIGHT_M
    g_int_0 = Z_HEIGHT_M * (2.60 * geom.l_int_wall_mat + 15.0 * geom.l_door_mat)
    g_int_0 = 0.5 * (g_int_0 + g_int_0.T)
    np.fill_diagonal(g_int_0, 0.0)

    theta_glob = np.ones(5, dtype=np.float64)
    theta_zone_cw = np.ones(v_zones, dtype=np.float64)
    theta_zone_ext = np.ones(v_zones, dtype=np.float64)
    rho_m_hat = float(RHO_MASS_PRIOR)

    c_eff = theta_glob[0] * psi_ca * c_air_0 + theta_glob[1] * c_int_w_fast_0
    c_m = rho_m_hat * psi_cm * c_slab_per_rho + theta_glob[1] * c_int_w_slow_0
    c_w = theta_zone_cw * psi_cw * c_wall_0
    g_ext = theta_zone_ext * psi_gext * g_ext_0
    has_ext = geom.n_ext_aug > 0.0
    g_w_in = np.where(has_ext, g_ext / np.maximum(eta_w, 1e-6), 0.0)
    g_w_out = np.where(has_ext, g_ext / np.maximum(1.0 - eta_w, 1e-6), 0.0)
    g_int = theta_glob[4] * psi_gint * g_int_0
    g_int = 0.5 * (g_int + g_int.T)
    np.fill_diagonal(g_int, 0.0)

    return RCParams3Node(
        c_air_0=c_air_0,
        c_int_w_fast_0=c_int_w_fast_0,
        c_int_w_slow_0=c_int_w_slow_0,
        c_wall_0=c_wall_0,
        c_slab_per_rho=c_slab_per_rho,
        g_m=g_m,
        g_ext_0=g_ext_0,
        g_int_0=g_int_0,
        psi_ca=psi_ca,
        psi_cm=psi_cm,
        psi_cw=psi_cw,
        psi_gext=psi_gext,
        psi_gint=psi_gint,
        eta_w=eta_w,
        e_stat=e_stat,
        theta_glob=theta_glob,
        theta_zone_cw=theta_zone_cw,
        theta_zone_ext=theta_zone_ext,
        rho_m_hat=rho_m_hat,
        c_eff=c_eff,
        c_m=c_m,
        c_w=c_w,
        g_ext=g_ext,
        g_w_in=g_w_in,
        g_w_out=g_w_out,
        g_int=g_int,
    )
