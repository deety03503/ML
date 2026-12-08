"""Layer 1: Fast pure-NumPy floor-plan geometry and inter-zone neighbor graph extractor.

Upgrades `hot-storage348`'s slow Python BFS (`zone_map`-only) with `physarx_hs`'s
vectorized scanline union-find, outer-wall border padding, edge/corner exterior UA,
and physical inter-zone conductance graph `W_nbr` (single walls, open doors, and
optional double-cell interior walls). Gracefully falls back when `floor_plan` or
`zone_map` is unavailable or mismatched.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from .types import (
    CV_AREA_M2,
    FACE_AREA_M2,
    G_INT_DOOR_FACE_WK,
    G_INT_DOUBLE_WALL_FACE_WK,
    G_INT_WALL_FACE_WK,
    GeometryPriors,
    HS348PhysARXConfig,
    IndexMaps,
)

_TRAILING_INT_RE = re.compile(r"(\d+)$")


def _label_4connected_scanline(inside_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Exact row-major 4-connected component labeling in pure NumPy + scanline union-find.

    Returns (labels, num_components) with background=-1 and component IDs 0..K-1
    in canonical row-major order of first occurrence (matching hot-storage348 BFS
    and scipy.ndimage.label with 4-connectivity).
    """
    height, width = inside_mask.shape
    labels = np.full((height, width), -1, dtype=np.int32)
    if not bool(np.any(inside_mask)):
        return labels, 0

    padded = np.zeros((height, width + 2), dtype=np.int8)
    padded[:, 1:-1] = inside_mask
    diffs = np.diff(padded, axis=1)
    start_rows, start_cols = np.nonzero(diffs == 1)
    _, end_cols = np.nonzero(diffs == -1)

    n_runs = int(start_rows.size)
    if n_runs == 0:
        return labels, 0

    parent = list(range(n_runs))

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Always keep smaller run index as root so row-major order is preserved
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    row_counts = np.bincount(start_rows, minlength=height)
    row_offsets = np.zeros(height + 1, dtype=np.int32)
    np.cumsum(row_counts, out=row_offsets[1:])

    s_cols = start_cols.tolist()
    e_cols = end_cols.tolist()
    r_offs = row_offsets.tolist()

    for r in range(1, height):
        p0, p1 = r_offs[r - 1], r_offs[r]
        c0, c1 = r_offs[r], r_offs[r + 1]
        if p0 == p1 or c0 == c1:
            continue
        i, j = p0, c0
        while i < p1 and j < c1:
            ps, pe = s_cols[i], e_cols[i]
            cs, ce = s_cols[j], e_cols[j]
            if pe <= cs:
                i += 1
            elif ce <= ps:
                j += 1
            else:
                union(i, j)
                if pe < ce:
                    i += 1
                else:
                    j += 1

    root_to_id: dict[int, int] = {}
    run_comp = [0] * n_runs
    next_id = 0
    for idx_run in range(n_runs):
        root = find(idx_run)
        cid = root_to_id.get(root)
        if cid is None:
            cid = next_id
            root_to_id[root] = cid
            next_id += 1
        run_comp[idx_run] = cid

    s_rows = start_rows.tolist()
    for idx_run in range(n_runs):
        labels[s_rows[idx_run], s_cols[idx_run] : e_cols[idx_run]] = run_comp[idx_run]

    return labels, next_id


def _pad_outer_walls(
    zone_map: np.ndarray, floor_plan: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Pad any grid border containing wall cells (1) with exterior air (2)."""
    ref = floor_plan if floor_plan is not None else zone_map
    top = int(np.any(ref[0, :] == 1))
    bottom = int(np.any(ref[-1, :] == 1))
    left = int(np.any(ref[:, 0] == 1))
    right = int(np.any(ref[:, -1] == 1))
    if top or bottom or left or right:
        pad = ((top, bottom), (left, right))
        zone_map = np.pad(zone_map, pad, mode="constant", constant_values=2)
        if floor_plan is not None:
            floor_plan = np.pad(floor_plan, pad, mode="constant", constant_values=2)
    return zone_map, floor_plan


def _fallback_priors(idx: IndexMaps) -> GeometryPriors:
    """Uniform geometry priors matching hot-storage348 fallback values."""
    areas = np.full(idx.V, 55.0, dtype=np.float64)
    ua = np.full(idx.V, 18.0, dtype=np.float64)
    n_int = np.zeros(idx.V, dtype=np.float64)
    eff_cap = 3800.0 * areas + 21000.0 * np.sqrt(areas)
    initial_gain = np.clip(300000.0 / eff_cap, 0.08, 2.5)
    group_weights = tuple(
        (areas[g] / max(float(np.sum(areas[g])), 1.0e-12))
        if g.size
        else np.zeros(0, dtype=np.float64)
        for g in idx.groups
    )
    return GeometryPriors(
        zone_area=areas,
        zone_ua_ext=ua,
        n_int_faces=n_int,
        w_nbr=None,
        has_neighbors=np.zeros(idx.V, dtype=bool),
        initial_gain=initial_gain,
        group_area_weights=group_weights,
        used_floor_plan=False,
        used_zone_map=False,
    )


def build_geometry_priors(
    floor_plan: Any,
    zone_map: Any,
    idx: IndexMaps,
    cfg: HS348PhysARXConfig,
) -> GeometryPriors:
    """Extract per-zone floor area, exterior UA, neighbor graph W_nbr, and prior gain."""
    if zone_map is None:
        return _fallback_priors(idx)

    zm = np.asarray(zone_map, dtype=np.int32)
    if zm.ndim != 2 or zm.size == 0 or zm.size > 5_000_000 or min(zm.shape) < 3:
        return _fallback_priors(idx)

    fp: np.ndarray | None = None
    if cfg.enable_floor_plan_graph and floor_plan is not None:
        fp_arr = np.asarray(floor_plan, dtype=np.int32)
        if fp_arr.ndim == 2 and fp_arr.shape == zm.shape:
            fp = fp_arr

    zm, fp = _pad_outer_walls(zm, fp)
    raw_labels, n_comp = _label_4connected_scanline(zm == 0)
    if n_comp != idx.V:
        return _fallback_priors(idx)

    comp_to_zone = np.full(n_comp, -1, dtype=np.int32)
    for j, name in enumerate(idx.zone_ids):
        m = _TRAILING_INT_RE.search(name)
        label_id = int(m.group(1)) - 1 if m else j
        if 0 <= label_id < n_comp:
            comp_to_zone[label_id] = j
        else:
            return _fallback_priors(idx)
    if bool(np.any(comp_to_zone < 0)):
        return _fallback_priors(idx)

    room_grid = np.where(raw_labels >= 0, comp_to_zone[np.maximum(raw_labels, 0)], -1)

    # 1. Per-zone floor area [m^2]
    counts = np.bincount(room_grid[room_grid >= 0], minlength=idx.V).astype(np.float64)
    if bool(np.any(counts <= 0.0)):
        return _fallback_priors(idx)
    areas = np.maximum(1.0, CV_AREA_M2 * counts)

    # 2. Exterior exposure (edge vs corner) & interior partition faces
    ref = fp if fp is not None else zm
    ext_air = ref == 2
    wall_mask = ref == 1

    ext_air_nbrs = np.zeros(ref.shape, dtype=np.int8)
    ext_air_nbrs[1:, :] += ext_air[:-1, :]
    ext_air_nbrs[:-1, :] += ext_air[1:, :]
    ext_air_nbrs[:, 1:] += ext_air[:, :-1]
    ext_air_nbrs[:, :-1] += ext_air[:, 1:]

    ext_wall_1 = wall_mask & (ext_air_nbrs > 0)
    ext_wall_1_nbrs = np.zeros(ref.shape, dtype=np.int8)
    ext_wall_1_nbrs[1:, :] += ext_wall_1[:-1, :]
    ext_wall_1_nbrs[:-1, :] += ext_wall_1[1:, :]
    ext_wall_1_nbrs[:, 1:] += ext_wall_1[:, :-1]
    ext_wall_1_nbrs[:, :-1] += ext_wall_1[:, 1:]
    ext_wall_band = ext_wall_1 | (wall_mask & (ext_wall_1_nbrs > 0))
    int_wall = wall_mask & ~ext_wall_band

    n_edge = np.zeros(idx.V, dtype=np.float64)
    n_corner = np.zeros(idx.V, dtype=np.float64)
    n_int_faces = np.zeros(idx.V, dtype=np.float64)

    rows, cols = ref.shape
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0, r1 = max(0, -dr), rows - max(0, dr)
        c0, c1 = max(0, -dc), cols - max(0, dc)
        src = room_grid[r0:r1, c0:c1]
        in_room = src >= 0

        nbr1_ext = ext_air[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        direct_ext = in_room & nbr1_ext
        if bool(np.any(direct_ext)):
            n_edge += np.bincount(src[direct_ext], minlength=idx.V)

        nbr1_int = int_wall[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        adj_int = in_room & nbr1_int
        if bool(np.any(adj_int)):
            n_int_faces += np.bincount(src[adj_int], minlength=idx.V)

        nbr1_ew = ext_wall_band[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        adj_ew = in_room & nbr1_ew
        if bool(np.any(adj_ew)):
            if fp is not None:
                w_ext_cnt = ext_air_nbrs[r0 + dr : r1 + dr, c0 + dc : c1 + dc].copy()
                r2_0, r2_1 = max(0, -2 * dr), rows - max(0, 2 * dr)
                c2_0, c2_1 = max(0, -2 * dc), cols - max(0, 2 * dc)
                dr2 = r2_0 - r0
                dc2 = c2_0 - c0
                h_sub = r2_1 - r2_0
                w_sub = c2_1 - c2_0
                if h_sub > 0 and w_sub > 0:
                    sub_w = w_ext_cnt[dr2 : dr2 + h_sub, dc2 : dc2 + w_sub]
                    step2_cnt = ext_air_nbrs[
                        r2_0 + 2 * dr : r2_1 + 2 * dr, c2_0 + 2 * dc : c2_1 + 2 * dc
                    ]
                    step2_is_air = ext_air[
                        r2_0 + 2 * dr : r2_1 + 2 * dr, c2_0 + 2 * dc : c2_1 + 2 * dc
                    ]
                    sub_w = np.where(sub_w > 0, sub_w, np.where(step2_is_air, 1, step2_cnt))
                    w_ext_cnt[dr2 : dr2 + h_sub, dc2 : dc2 + w_sub] = sub_w
                is_corner = adj_ew & (w_ext_cnt >= 2)
                is_edge = adj_ew & ~is_corner
                if bool(np.any(is_edge)):
                    n_edge += np.bincount(src[is_edge], minlength=idx.V)
                if bool(np.any(is_corner)):
                    n_corner += np.bincount(src[is_corner], minlength=idx.V)
            else:
                n_edge += np.bincount(src[adj_ew], minlength=idx.V)

    if fp is not None:
        ua_ext = np.maximum(0.5, (n_edge + 1.25 * n_corner) * FACE_AREA_M2 * 1.30)
    else:
        ua_ext = np.maximum(0.5, n_edge * FACE_AREA_M2 * 1.30)

    # 3. Physical inter-zone neighbor conductance matrix W_nbr (single wall, door, double wall)
    w_nbr: np.ndarray | None = None
    has_neighbors = np.zeros(idx.V, dtype=bool)
    if fp is not None and idx.V > 1:
        g_nbr = np.zeros((idx.V, idx.V), dtype=np.float64)
        # 1-cell partition or open doorway (rooms separated by 2 grid steps)
        for dr, dc in ((2, 0), (0, 2)):
            if dr:
                first, second = room_grid[:-2, :], room_grid[2:, :]
                middle = fp[1:-1, :]
            else:
                first, second = room_grid[:, :-2], room_grid[:, 2:]
                middle = fp[:, 1:-1]
            valid = (first >= 0) & (second >= 0) & (first != second) & (middle != 2)
            if not bool(np.any(valid)):
                continue
            za = first[valid]
            zb = second[valid]
            mid_val = middle[valid]
            is_wall = mid_val == 1
            if bool(np.any(is_wall)):
                np.add.at(g_nbr, (za[is_wall], zb[is_wall]), G_INT_WALL_FACE_WK)
                np.add.at(g_nbr, (zb[is_wall], za[is_wall]), G_INT_WALL_FACE_WK)
            is_door = mid_val == 0
            if bool(np.any(is_door)):
                np.add.at(g_nbr, (za[is_door], zb[is_door]), G_INT_DOOR_FACE_WK)
                np.add.at(g_nbr, (zb[is_door], za[is_door]), G_INT_DOOR_FACE_WK)

        # Optional 2-cell thick double interior wall (rooms separated by 3 grid steps)
        if cfg.enable_double_wall_neighbors:
            if rows >= 4:
                f_v, s_v = room_grid[:-3, :], room_grid[3:, :]
                dbl_v = (
                    (f_v >= 0) & (s_v >= 0) & (f_v != s_v)
                    & (fp[1:-2, :] == 1) & (fp[2:-1, :] == 1)
                )
                if bool(np.any(dbl_v)):
                    za, zb = f_v[dbl_v], s_v[dbl_v]
                    np.add.at(g_nbr, (za, zb), G_INT_DOUBLE_WALL_FACE_WK)
                    np.add.at(g_nbr, (zb, za), G_INT_DOUBLE_WALL_FACE_WK)
            if cols >= 4:
                f_h, s_h = room_grid[:, :-3], room_grid[:, 3:]
                dbl_h = (
                    (f_h >= 0) & (s_h >= 0) & (f_h != s_h)
                    & (fp[:, 1:-2] == 1) & (fp[:, 2:-1] == 1)
                )
                if bool(np.any(dbl_h)):
                    za, zb = f_h[dbl_h], s_h[dbl_h]
                    np.add.at(g_nbr, (za, zb), G_INT_DOUBLE_WALL_FACE_WK)
                    np.add.at(g_nbr, (zb, za), G_INT_DOUBLE_WALL_FACE_WK)

        np.fill_diagonal(g_nbr, 0.0)
        row_sums = np.sum(g_nbr, axis=1)
        has_neighbors = row_sums > 0.0
        if bool(np.any(has_neighbors)):
            w_nbr = np.zeros_like(g_nbr)
            w_nbr[has_neighbors] = g_nbr[has_neighbors] / row_sums[has_neighbors, None]

    # 4. Five-minute effective thermal capacitance & prior gain (hot-storage348 law)
    eff_cap = 3800.0 * areas + 21000.0 * np.sqrt(areas)
    initial_gain = np.clip(300000.0 / eff_cap, 0.08, 2.5)

    group_weights = tuple(
        (areas[g] / max(float(np.sum(areas[g])), 1.0e-12))
        if g.size
        else np.zeros(0, dtype=np.float64)
        for g in idx.groups
    )

    # Pre-bake AHU group area fallback rows into w_nbr for isolated zones so
    # neighbor lookup at runtime is a single branchless BLAS matvec (w_nbr @ T).
    if w_nbr is not None and not bool(np.all(has_neighbors)):
        for a_i, grp in enumerate(idx.groups):
            if grp.size == 0:
                continue
            iso = grp[~has_neighbors[grp]]
            if iso.size:
                w_nbr[iso[:, None], grp[None, :]] = group_weights[a_i][None, :]

    return GeometryPriors(
        zone_area=areas,
        zone_ua_ext=ua_ext,
        n_int_faces=n_int_faces,
        w_nbr=w_nbr,
        has_neighbors=has_neighbors,
        initial_gain=initial_gain,
        group_area_weights=group_weights,
        used_floor_plan=fp is not None,
        used_zone_map=True,
    )
