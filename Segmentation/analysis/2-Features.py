from __future__ import annotations

from time import perf_counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

KDTree = cKDTree

POINT_COLUMNS = ["centroid_z", "centroid_y", "centroid_x"]
EMPTY_FACES = np.empty((0, 3), dtype=int)

def _fit_projection_circle(points_xy):
    pts = np.asarray(points_xy, dtype=np.float64)
    if len(pts) < 3:
        if len(pts) == 0:
            return np.zeros(2, dtype=np.float64)
        return np.mean(pts, axis=0)

    x = pts[:, 0]
    y = pts[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x * x + y * y)
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.array([-0.5 * coef[0], -0.5 * coef[1]], dtype=np.float64)


def _chunk_ranges(n, chunk_size):
    step = int(max(256, chunk_size))
    for start in range(0, int(n), step):
        yield start, min(start + step, int(n))


def _query_tree_knn(tree, points, k, workers=-1):
    if len(points) == 0:
        return np.empty((0, 0), dtype=np.float64), np.empty((0, 0), dtype=np.intp)

    try:
        dist, idx = tree.query(points, k=int(k), workers=int(workers))
    except TypeError:
        dist, idx = tree.query(points, k=int(k))

    dist = np.asarray(dist, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.intp)
    if dist.ndim == 1:
        dist = dist[:, None]
        idx = idx[:, None]
    return dist, idx


def _numeric_column(df, column, fill_value=0.0, dtype=np.float64):
    if column not in df.columns:
        return np.full(len(df), fill_value, dtype=dtype)

    values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    if np.isnan(fill_value):
        return values.astype(dtype, copy=False)

    values[~np.isfinite(values)] = fill_value
    return values.astype(dtype, copy=False)


def _safe_quantile(values, q, default=0.0):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(default)
    return float(np.quantile(arr, q))


def _quantile_scaled(values, q=0.95, default=1.0):
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    denom = max(_safe_quantile(arr, q, default=default), 1e-6)
    return np.clip(arr / denom, 0.0, 1.0)


def compute_surface_support_prior(
    df,
    score_floor=0.45,
    score_quantile=0.65,
    planarity_floor=0.08,
    planarity_quantile=0.25,
):
    n = len(df)
    if n == 0:
        return np.empty((0,), dtype=np.int32)

    planarity = _numeric_column(df, "planarity_R100", fill_value=0.0)
    scattering = _numeric_column(df, "scattering_R100", fill_value=0.0)
    bridge = _numeric_column(df, "surface_bridge_score_R260", fill_value=0.0)

    bridge_scaled = _quantile_scaled(bridge)

    score = (
        planarity
        + 1.15 * bridge_scaled
        - 0.8 * scattering
    )

    score_threshold = max(float(score_floor), _safe_quantile(score, score_quantile, default=score_floor))
    planarity_threshold = max(
        float(planarity_floor),
        _safe_quantile(planarity, planarity_quantile, default=planarity_floor),
    )
    surface_like = (score >= score_threshold) & (planarity >= planarity_threshold)
    return surface_like.astype(np.int32, copy=False)


def _fit_depth_quantile_profile(depth_values, prefer_three=False):
    x = np.asarray(depth_values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 120:
        return None

    x_hi = float(np.quantile(x, 0.995)) if x.size >= 200 else float(np.max(x))
    x_core = x[x <= x_hi]
    if x_core.size < 120:
        x_core = x

    k = 3 if prefer_three or x_core.size < 600 else 4
    quantile_grid = np.linspace(0.0, 1.0, int(k) + 1, dtype=np.float64)
    edges = np.quantile(x_core, quantile_grid)
    edges = np.maximum.accumulate(np.asarray(edges, dtype=np.float64))
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-6

    return {
        "edges": edges,
        "depth_sorted": np.sort(x_core),
        "q90": float(np.quantile(x_core, 0.90)),
        "q98": float(np.quantile(x_core, 0.98)),
    }


def compute_hemisphere_depth_features(
    df,
    phi_bins=12,
    radius_bins=5,
    outer_quantile=0.995,
):
    """Compute depth profile features per spatial sector of the cornea.
    
    If df has 'latitude_deg' and 'azimuth_rad' columns, uses 3D latitude+azimuth grid.
    Otherwise falls back to 2D ZY-projection (legacy).
    """
    n = len(df)
    result = {
        "hemisphere_radius_frac": np.zeros(n, dtype=np.float64),
        "hemisphere_depth_q98": np.ones(n, dtype=np.float64),
        "hemisphere_depth_norm": np.zeros(n, dtype=np.float64),
        "hemisphere_depth_percentile": np.zeros(n, dtype=np.float64),
        "hemisphere_depth_confidence": np.zeros(n, dtype=np.float64),
        "hemisphere_surface_score": np.zeros(n, dtype=np.float64),
    }

    required = {"distance_to_right_surface"}
    if n == 0 or not required.issubset(df.columns):
        return result

    right_dist = _numeric_column(df, "distance_to_right_surface", fill_value=np.nan)
    bridge = _numeric_column(df, "surface_bridge_score_R260", fill_value=0.0)
    planarity = _numeric_column(df, "planarity_R100", fill_value=0.0)

    # Use 3D latitude+azimuth if available, else 2D ZY-projection
    use_latitude = {"latitude_deg", "azimuth_rad"}.issubset(df.columns)

    if use_latitude:
        lat = df["latitude_deg"].to_numpy(dtype=np.float64, copy=False)
        az = df["azimuth_rad"].to_numpy(dtype=np.float64, copy=False)
        valid_lat = np.isfinite(lat) & np.isfinite(az)
        if np.count_nonzero(valid_lat) < 100:
            return result
        
        # Normalised latitude [0, 1] as analogue of radius_frac
        max_lat = float(np.max(lat[valid_lat]))
        radius_frac = np.clip(lat / max_lat, 0.0, 1.25) if max_lat > 0 else np.zeros(n)
        
        n_phi = int(max(8, phi_bins))
        phi_edges = np.linspace(0.0, 2.0 * np.pi, n_phi + 1, dtype=np.float64)
        phi_id = np.full(n, -1, dtype=np.intp)
        phi_id[valid_lat] = np.clip(
            np.searchsorted(phi_edges, az[valid_lat], side="right") - 1, 0, n_phi - 1
        )
        
        n_radius = int(max(3, radius_bins))
        max_lat_norm = max(1.0, float(np.quantile(radius_frac[valid_lat], 0.995)))
        radius_edges = np.linspace(0.0, max_lat_norm, n_radius + 1, dtype=np.float64)
        radius_edges[-1] = max(radius_edges[-1], float(np.max(radius_frac)) + 1e-6)
        radius_id = np.full(n, -1, dtype=np.intp)
        radius_id[valid_lat] = np.clip(
            np.searchsorted(radius_edges, radius_frac[valid_lat], side="right") - 1, 0, n_radius - 1
        )
    else:
        # Legacy: 2D ZY-projection polar grid
        base = df[["centroid_z", "centroid_y"]].to_numpy(dtype=np.float64, copy=False)
        center = _fit_projection_circle(base)
        rel = base - center
        theta = (np.arctan2(rel[:, 1], rel[:, 0]) + 2.0 * np.pi) % (2.0 * np.pi)
        rho = np.linalg.norm(rel, axis=1)

        n_phi = int(max(8, phi_bins))
        phi_edges = np.linspace(0.0, 2.0 * np.pi, n_phi + 1, dtype=np.float64)
        phi_id = np.clip(np.searchsorted(phi_edges, theta, side="right") - 1, 0, n_phi - 1)

        outer_radius = np.full(n_phi, np.nan, dtype=np.float64)
        min_points_per_sector = max(18, n // (n_phi * 50))
        for sector_id in range(n_phi):
            mask = phi_id == sector_id
            if int(np.sum(mask)) < int(min_points_per_sector):
                continue
            outer_radius[sector_id] = float(np.quantile(rho[mask], float(outer_quantile)))

        outer_radius = _interpolate_circular_bins(outer_radius)
        outer_radius = ndimage.gaussian_filter1d(outer_radius, sigma=1.8, mode="wrap")
        point_outer_radius = np.maximum(outer_radius[phi_id], 1e-6)
        radius_frac = np.clip(rho / point_outer_radius, 0.0, 1.25)

        n_radius = int(max(3, radius_bins))
        max_radius_frac = max(1.0, float(np.quantile(radius_frac, 0.995)))
        radius_edges = np.linspace(0.0, max_radius_frac, n_radius + 1, dtype=np.float64)
        radius_edges[-1] = max(radius_edges[-1], float(np.max(radius_frac)) + 1e-6)
        radius_id = np.clip(np.searchsorted(radius_edges, radius_frac, side="right") - 1, 0, n_radius - 1)

    models = {}
    cell_centers = {}
    for rid in range(n_radius):
        for pid in range(n_phi):
            cell_id = rid * n_phi + pid
            mask = (radius_id == rid) & (phi_id == pid) & np.isfinite(right_dist)
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                continue

            model = _fit_depth_quantile_profile(
                right_dist[idx],
                prefer_three=(radius_edges[rid] >= 0.82 * max(radius_edges) if not use_latitude else False),
            )
            if model is None:
                continue

            models[cell_id] = model
            cell_centers[cell_id] = (
                float(0.5 * (radius_edges[rid] + radius_edges[rid + 1])),
                float(0.5 * (phi_edges[pid] + phi_edges[pid + 1])),
            )

    if not models:
        result["hemisphere_radius_frac"] = radius_frac
        return result

    valid_cells = list(models)
    for rid in range(n_radius):
        for pid in range(n_phi):
            cell_id = rid * n_phi + pid
            if cell_id in models:
                continue

            target_r = float(0.5 * (radius_edges[rid] + radius_edges[rid + 1]))
            target_phi = float(0.5 * (phi_edges[pid] + phi_edges[pid + 1]))
            nearest = min(
                valid_cells,
                key=lambda cid: (
                    (cell_centers[cid][0] - target_r) ** 2
                    + (500.0 * (cell_centers[cid][1] - target_phi)) ** 2
                ),
            )
            models[cell_id] = models[nearest]

    q90 = np.ones(n, dtype=np.float64)
    q98 = np.ones(n, dtype=np.float64)
    depth_norm = np.zeros(n, dtype=np.float64)
    depth_pct = np.zeros(n, dtype=np.float64)
    depth_conf = np.zeros(n, dtype=np.float64)

    for rid in range(n_radius):
        for pid in range(n_phi):
            cell_id = rid * n_phi + pid
            mask = (radius_id == rid) & (phi_id == pid) & np.isfinite(right_dist)
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                continue

            model = models[cell_id]
            q90[idx] = max(model["q90"], 1e-6)
            q98[idx] = max(model["q98"], model["q90"] + 1e-6)
            depth_norm[idx] = right_dist[idx] / np.maximum(q90[idx], 1e-6)

            sorted_depth = model["depth_sorted"]
            cdf_pos = np.searchsorted(sorted_depth, right_dist[idx], side="right")
            depth_pct[idx] = cdf_pos / max(len(sorted_depth), 1)

            edges = np.asarray(model["edges"], dtype=np.float64)
            rank = np.searchsorted(edges[1:-1], right_dist[idx], side="right")
            lo = edges[rank]
            hi = edges[np.minimum(rank + 1, len(edges) - 1)]
            bin_width = np.maximum(hi - lo, 1e-6)
            edge_margin = np.minimum(right_dist[idx] - lo, hi - right_dist[idx]) / (0.5 * bin_width)
            depth_conf[idx] = np.clip(0.50 + 0.50 * edge_margin, 0.0, 1.0)

    surface_score = (
        np.clip(1.0 - depth_pct, 0.0, 1.0)
        * (0.35 + 0.35 * np.clip(bridge, 0.0, 1.0))
        * (0.30 + 0.70 * np.clip(planarity, 0.0, 1.0))
    )

    result["hemisphere_radius_frac"] = radius_frac
    result["hemisphere_depth_q98"] = q98
    result["hemisphere_depth_norm"] = depth_norm
    result["hemisphere_depth_percentile"] = depth_pct
    result["hemisphere_depth_confidence"] = depth_conf
    result["hemisphere_surface_score"] = surface_score
    return result


def _interpolate_circular_bins(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    valid = np.flatnonzero(np.isfinite(values))
    if valid.size == 0:
        return values
    if valid.size == 1:
        return np.full(n, values[valid[0]], dtype=np.float64)

    x = np.r_[valid[-1] - n, valid, valid[0] + n]
    y = np.r_[values[valid[-1]], values[valid], values[valid[0]]]
    return np.interp(np.arange(n), x, y)


def _convex_hull_back_faces(points, z_normal_threshold=-0.4):
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 4:
        return pts.copy(), EMPTY_FACES.copy()

    import trimesh

    hull = trimesh.Trimesh(vertices=pts, process=False).convex_hull
    face_normals = np.asarray(hull.face_normals, dtype=np.float64)
    if len(face_normals) == 0:
        return np.asarray(hull.vertices, dtype=np.float64).copy(), EMPTY_FACES.copy()

    mask = face_normals[:, 2] < float(z_normal_threshold)
    faces = np.asarray(hull.faces[mask], dtype=np.intp)
    return np.asarray(hull.vertices, dtype=np.float64).copy(), faces.copy()


def _circular_base_coverage(base_points, n_theta=48, min_count=12):
    pts = np.asarray(base_points, dtype=np.float64)
    if len(pts) < 256:
        return 0.0

    center = _fit_projection_circle(pts)
    rel = pts - center
    theta = (np.arctan2(rel[:, 1], rel[:, 0]) + 2.0 * np.pi) % (2.0 * np.pi)
    theta_edges = np.linspace(0.0, 2.0 * np.pi, int(n_theta) + 1, dtype=np.float64)
    counts, _ = np.histogram(theta, bins=theta_edges)
    return float(np.mean(counts >= int(min_count)))


def _polar_disk_surface(
    points,
    n_theta=72,
    n_r=26,
    outer_quantile=0.995,
    surface_quantile=0.04,
    neighbor_k=256,
    local_neighbor_quantile=0.70,
    neighbor_radius_floor=140.0,
):
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 256:
        return _convex_hull_back_faces(pts)

    base = pts[:, :2]
    x_values = pts[:, 2]
    center = _fit_projection_circle(base)
    rel = base - center
    rho = np.linalg.norm(rel, axis=1)
    theta = (np.arctan2(rel[:, 1], rel[:, 0]) + 2.0 * np.pi) % (2.0 * np.pi)

    n_theta = int(max(24, n_theta))
    n_r = int(max(8, n_r))
    theta_edges = np.linspace(0.0, 2.0 * np.pi, n_theta + 1, dtype=np.float64)
    theta_centers = 0.5 * (theta_edges[:-1] + theta_edges[1:])

    outer_radius = np.full(n_theta, np.nan, dtype=np.float64)
    min_points_per_sector = max(12, len(pts) // (n_theta * 40))
    for sector_id in range(n_theta):
        mask = (theta >= theta_edges[sector_id]) & (theta < theta_edges[sector_id + 1])
        if int(np.sum(mask)) < int(min_points_per_sector):
            continue
        outer_radius[sector_id] = float(np.quantile(rho[mask], float(outer_quantile)))

    valid = np.flatnonzero(np.isfinite(outer_radius))
    if valid.size < max(8, n_theta // 4):
        return _convex_hull_back_faces(pts)

    x_wrap = np.r_[valid[-1] - n_theta, valid, valid[0] + n_theta]
    y_wrap = np.r_[outer_radius[valid[-1]], outer_radius[valid], outer_radius[valid[0]]]
    outer_radius = np.interp(np.arange(n_theta, dtype=np.float64), x_wrap, y_wrap)
    outer_radius = ndimage.gaussian_filter1d(outer_radius, sigma=2.0, mode="wrap")

    radial_fracs = np.linspace(1.0 / max(n_r - 1, 1), 1.0, n_r - 1, dtype=np.float64)
    grid_base = [center.astype(np.float64, copy=True)]
    for sector_id, theta_center in enumerate(theta_centers):
        radius_limit = outer_radius[sector_id]
        for frac in radial_fracs:
            radius = float(frac * radius_limit)
            zy = center + np.array(
                [radius * np.cos(theta_center), radius * np.sin(theta_center)],
                dtype=np.float64,
            )
            grid_base.append(zy)

    grid_base = np.asarray(grid_base, dtype=np.float64)
    tree = KDTree(base)
    k = int(min(max(32, neighbor_k), len(base)))
    dist, idx = tree.query(grid_base, k=k)
    if dist.ndim == 1:
        dist = dist[:, None]
        idx = idx[:, None]

    surface_x = np.zeros(len(grid_base), dtype=np.float64)
    center_mask = rho <= max(float(np.quantile(rho, 0.05)), 120.0)
    surface_x[0] = float(np.quantile(x_values[center_mask], float(surface_quantile))) if np.any(center_mask) else float(np.quantile(x_values, float(surface_quantile)))

    ring_x = np.zeros((n_theta, n_r - 1), dtype=np.float64)
    grid_idx = 1
    for sector_id in range(n_theta):
        for radial_id in range(n_r - 1):
            local_dist = dist[grid_idx]
            local_x = x_values[idx[grid_idx]]
            keep_radius = max(float(np.quantile(local_dist, float(local_neighbor_quantile))), float(neighbor_radius_floor))
            keep = local_dist <= keep_radius
            vals = local_x[keep]
            if vals.size < 24:
                vals = local_x
            ring_x[sector_id, radial_id] = float(np.quantile(vals, float(surface_quantile)))
            grid_idx += 1

    ring_x = ndimage.gaussian_filter1d(ring_x, sigma=1.2, axis=0, mode="wrap")
    ring_x = ndimage.gaussian_filter1d(ring_x, sigma=0.9, axis=1, mode="nearest")
    surface_x[1:] = ring_x.reshape(-1)

    vertices = np.column_stack([grid_base[:, 0], grid_base[:, 1], surface_x])

    faces = []
    first_ring_offset = 1
    for sector_id in range(n_theta):
        next_sector = (sector_id + 1) % n_theta
        a = first_ring_offset + sector_id * (n_r - 1)
        b = first_ring_offset + next_sector * (n_r - 1)
        faces.append((0, a, b))

    for sector_id in range(n_theta):
        next_sector = (sector_id + 1) % n_theta
        base_a = first_ring_offset + sector_id * (n_r - 1)
        base_b = first_ring_offset + next_sector * (n_r - 1)
        for radial_id in range(n_r - 2):
            a = base_a + radial_id
            b = base_a + radial_id + 1
            c = base_b + radial_id
            d = base_b + radial_id + 1
            faces.append((a, b, c))
            faces.append((b, d, c))

    return vertices.astype(np.float64, copy=False), np.asarray(faces, dtype=np.intp)


def build_surface(df):
    points = df[POINT_COLUMNS].to_numpy(dtype=np.float64, copy=False)
    base_coverage = _circular_base_coverage(points[:, :2])
    if base_coverage >= 0.70:
        return _polar_disk_surface(points)
    return _convex_hull_back_faces(points)


def _dot_rows(a, b):
    return np.einsum("ij,ij->i", a, b)


def _closest_points_to_triangle(points, a, b, c):
    ab = b - a
    ac = c - a
    bc = c - b

    ap = points - a
    d1 = ap @ ab
    d2 = ap @ ac

    closest = np.empty_like(points)
    sqdist = np.full(points.shape[0], np.inf, dtype=np.float64)

    mask = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(mask):
        closest[mask] = a
        diff = points[mask] - a
        sqdist[mask] = _dot_rows(diff, diff)

    bp = points - b
    d3 = bp @ ab
    d4 = bp @ ac
    mask = (d3 >= 0.0) & (d4 <= d3)
    if np.any(mask):
        closest[mask] = b
        diff = points[mask] - b
        sqdist[mask] = _dot_rows(diff, diff)

    vc = d1 * d4 - d3 * d2
    mask = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(mask):
        v = (d1[mask] / np.maximum(d1[mask] - d3[mask], 1e-12))[:, None]
        cp = a + v * ab
        closest[mask] = cp
        diff = points[mask] - cp
        sqdist[mask] = _dot_rows(diff, diff)

    cp_vec = points - c
    d5 = cp_vec @ ab
    d6 = cp_vec @ ac
    mask = (d6 >= 0.0) & (d5 <= d6)
    if np.any(mask):
        closest[mask] = c
        diff = points[mask] - c
        sqdist[mask] = _dot_rows(diff, diff)

    vb = d5 * d2 - d1 * d6
    mask = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(mask):
        w = (d2[mask] / np.maximum(d2[mask] - d6[mask], 1e-12))[:, None]
        cp = a + w * ac
        closest[mask] = cp
        diff = points[mask] - cp
        sqdist[mask] = _dot_rows(diff, diff)

    va = d3 * d6 - d5 * d4
    mask = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(mask):
        w = ((d4[mask] - d3[mask]) / np.maximum((d4[mask] - d3[mask]) + (d5[mask] - d6[mask]), 1e-12))[:, None]
        cp = b + w * bc
        closest[mask] = cp
        diff = points[mask] - cp
        sqdist[mask] = _dot_rows(diff, diff)

    mask = np.isinf(sqdist)
    if np.any(mask):
        va_m = va[mask]
        vb_m = vb[mask]
        vc_m = vc[mask]
        denom = np.maximum(va_m + vb_m + vc_m, 1e-12)
        v = (vb_m / denom)[:, None]
        w = (vc_m / denom)[:, None]
        cp = a + ab * v + ac * w
        closest[mask] = cp
        diff = points[mask] - cp
        sqdist[mask] = _dot_rows(diff, diff)

    return closest, sqdist


def _closest_points_to_triangles(points, a, b, c):
    pts = np.asarray(points, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    if pts.size == 0:
        return np.empty_like(pts), np.empty((0,), dtype=np.float64)

    ab = b - a
    ac = c - a
    bc = c - b

    ap = pts - a
    d1 = _dot_rows(ap, ab)
    d2 = _dot_rows(ap, ac)

    closest = np.empty_like(pts)
    sqdist = np.full(pts.shape[0], np.inf, dtype=np.float64)

    mask = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(mask):
        closest[mask] = a[mask]
        diff = pts[mask] - a[mask]
        sqdist[mask] = _dot_rows(diff, diff)

    bp = pts - b
    d3 = _dot_rows(bp, ab)
    d4 = _dot_rows(bp, ac)
    mask = (d3 >= 0.0) & (d4 <= d3)
    if np.any(mask):
        closest[mask] = b[mask]
        diff = pts[mask] - b[mask]
        sqdist[mask] = _dot_rows(diff, diff)

    vc = d1 * d4 - d3 * d2
    mask = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(mask):
        denom = np.maximum(d1[mask] - d3[mask], 1e-12)
        v = (d1[mask] / denom)[:, None]
        cp = a[mask] + v * ab[mask]
        closest[mask] = cp
        diff = pts[mask] - cp
        sqdist[mask] = _dot_rows(diff, diff)

    cp_vec = pts - c
    d5 = _dot_rows(cp_vec, ab)
    d6 = _dot_rows(cp_vec, ac)
    mask = (d6 >= 0.0) & (d5 <= d6)
    if np.any(mask):
        closest[mask] = c[mask]
        diff = pts[mask] - c[mask]
        sqdist[mask] = _dot_rows(diff, diff)

    vb = d5 * d2 - d1 * d6
    mask = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(mask):
        denom = np.maximum(d2[mask] - d6[mask], 1e-12)
        w = (d2[mask] / denom)[:, None]
        cp = a[mask] + w * ac[mask]
        closest[mask] = cp
        diff = pts[mask] - cp
        sqdist[mask] = _dot_rows(diff, diff)

    va = d3 * d6 - d5 * d4
    mask = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(mask):
        denom = np.maximum((d4[mask] - d3[mask]) + (d5[mask] - d6[mask]), 1e-12)
        w = ((d4[mask] - d3[mask]) / denom)[:, None]
        cp = b[mask] + w * bc[mask]
        closest[mask] = cp
        diff = pts[mask] - cp
        sqdist[mask] = _dot_rows(diff, diff)

    mask = np.isinf(sqdist)
    if np.any(mask):
        va_m = va[mask]
        vb_m = vb[mask]
        vc_m = vc[mask]
        denom = np.maximum(va_m + vb_m + vc_m, 1e-12)
        v = (vb_m / denom)[:, None]
        w = (vc_m / denom)[:, None]
        cp = a[mask] + ab[mask] * v + ac[mask] * w
        closest[mask] = cp
        diff = pts[mask] - cp
        sqdist[mask] = _dot_rows(diff, diff)

    return closest, sqdist


def _closest_points_on_surface(
    points,
    vertices,
    faces,
    exact_work_limit=25_000_000,
    candidate_faces=64,
    chunk_size=8192,
):
    pts = np.asarray(points, dtype=np.float64)
    verts = np.asarray(vertices, dtype=np.float64)
    tri = np.asarray(faces, dtype=np.intp)

    if pts.size == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.intp),
            np.empty((0,), dtype=np.float64),
        )
    if tri.size == 0:
        return (
            np.full_like(pts, np.nan),
            np.full((pts.shape[0],), -1, dtype=np.intp),
            np.full((pts.shape[0],), np.nan),
        )

    if int(pts.shape[0]) * int(tri.shape[0]) <= int(exact_work_limit):
        best_sq = np.full(pts.shape[0], np.inf, dtype=np.float64)
        best_face = np.full(pts.shape[0], -1, dtype=np.intp)
        best_points = np.zeros_like(pts)

        for face_idx, (ia, ib, ic) in enumerate(tri):
            closest, sqdist = _closest_points_to_triangle(pts, verts[ia], verts[ib], verts[ic])
            update = sqdist < best_sq
            if np.any(update):
                best_sq[update] = sqdist[update]
                best_face[update] = face_idx
                best_points[update] = closest[update]

        return best_points, best_face, np.sqrt(best_sq)

    best_sq = np.full(pts.shape[0], np.inf, dtype=np.float64)
    best_face = np.full(pts.shape[0], -1, dtype=np.intp)
    best_points = np.zeros_like(pts)

    face_centers = np.mean(verts[tri], axis=1)
    face_tree = KDTree(face_centers)
    k_faces = int(min(max(1, int(candidate_faces)), len(tri)))
    for start, stop in _chunk_ranges(len(pts), chunk_size):
        chunk = pts[start:stop]
        _, candidate_idx = _query_tree_knn(face_tree, chunk, k_faces, workers=-1)
        chunk_best_sq = np.full(len(chunk), np.inf, dtype=np.float64)
        chunk_best_face = np.full(len(chunk), -1, dtype=np.intp)
        chunk_best_points = np.zeros_like(chunk)

        for slot in range(candidate_idx.shape[1]):
            face_idx = candidate_idx[:, slot]
            local_tri = tri[face_idx]
            closest, sqdist = _closest_points_to_triangles(
                chunk,
                verts[local_tri[:, 0]],
                verts[local_tri[:, 1]],
                verts[local_tri[:, 2]],
            )
            update = sqdist < chunk_best_sq
            if np.any(update):
                chunk_best_sq[update] = sqdist[update]
                chunk_best_face[update] = face_idx[update]
                chunk_best_points[update] = closest[update]

        best_sq[start:stop] = chunk_best_sq
        best_face[start:stop] = chunk_best_face
        best_points[start:stop] = chunk_best_points

    return best_points, best_face, np.sqrt(best_sq)


def compute_distance_to_surface(points, vertices, faces):
    if faces is None or len(faces) == 0:
        return np.full(len(points), np.nan)

    pts = np.asarray(points, dtype=np.float64)
    verts = np.asarray(vertices, dtype=np.float64)
    tri_faces = np.asarray(faces, dtype=np.intp)
    _, _, dist = _closest_points_on_surface(pts, verts, tri_faces)
    return dist


def _print_timing(label: str, start: float) -> None:
    print(f"{label}: {perf_counter() - start:.2f}s")


def _sample_chunk_ranges(n: int, chunk_size: int):
    for start in range(0, n, chunk_size):
        yield start, min(start + chunk_size, n)


def _query_knn(tree: cKDTree, coords: np.ndarray, k: int, workers: int) -> tuple[np.ndarray, np.ndarray]:
    if len(coords) == 0:
        return np.empty((0, 0), dtype=np.float64), np.empty((0, 0), dtype=np.intp)

    k_eff = int(max(1, min(k, len(tree.data))))
    dist, idx = tree.query(coords, k=k_eff, workers=int(max(1, workers)))

    dist = np.asarray(dist, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.intp)
    if dist.ndim == 1:
        dist = dist[:, None]
        idx = idx[:, None]
    return dist, idx


def _query_ball_counts(tree: cKDTree, coords: np.ndarray, radius: float, workers: int) -> np.ndarray:
    try:
        counts = tree.query_ball_point(coords, r=float(radius), return_length=True, workers=int(max(1, workers)))
    except TypeError:
        counts = tree.query_ball_point(coords, r=float(radius), return_length=True)
    return np.asarray(counts, dtype=np.int32)


def compute_local_geometry_sampled(
    coords: np.ndarray,
    tree: cKDTree,
    radius: float,
    k_neighbors: int,
    chunk_size: int,
    workers: int,
    min_neighbors: int = 24,
    adaptive_radius_factor: float = 2.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(coords)
    planarity = np.zeros(n, dtype=np.float64)
    scattering = np.zeros(n, dtype=np.float64)
    normals = np.zeros((n, 3), dtype=np.float64)

    k_query = min(int(k_neighbors) + 1, n)
    denom_eps = 1e-9

    t0 = perf_counter()
    for chunk_no, (start, stop) in enumerate(_sample_chunk_ranges(n, chunk_size), start=1):
        pts = coords[start:stop]
        dist, idx = _query_knn(tree, pts, k_query, workers)
        if dist.shape[1] <= 1:
            continue

        neigh_dist = dist[:, 1:]
        neigh_idx = idx[:, 1:]
        local = coords[neigh_idx]

        base_mask = neigh_dist <= float(radius)
        counts = base_mask.sum(axis=1)
        if int(min_neighbors) > 0:
            rank = np.arange(neigh_dist.shape[1])[None, :]
            adaptive_mask = (
                (counts[:, None] < int(min_neighbors))
                & (rank < int(min_neighbors))
                & (neigh_dist <= float(radius) * float(adaptive_radius_factor))
            )
            mask = base_mask | adaptive_mask
            counts = mask.sum(axis=1)
        else:
            mask = base_mask
        valid_rows = counts >= 4
        if not np.any(valid_rows):
            if chunk_no == 1 or chunk_no % 10 == 0 or stop == n:
                print(f"geometry {stop}/{n}")
            continue

        weights = mask.astype(np.float64)[..., None]
        safe_counts = np.maximum(counts, 1).astype(np.float64)
        mean = (local * weights).sum(axis=1) / safe_counts[:, None]
        centered = (local - mean[:, None, :]) * weights
        cov = np.matmul(centered.transpose(0, 2, 1), centered)
        cov /= np.maximum(counts - 1, 1).astype(np.float64)[:, None, None]

        vals, vecs = np.linalg.eigh(cov[valid_rows])
        denom = vals[:, 2] + denom_eps
        global_idx = np.arange(start, stop)[valid_rows]
        planarity[global_idx] = (vals[:, 1] - vals[:, 0]) / denom
        scattering[global_idx] = vals[:, 0] / denom
        normals[global_idx] = vecs[:, :, 0]

        if chunk_no == 1 or chunk_no % 10 == 0 or stop == n:
            print(f"geometry {stop}/{n}")

    _print_timing("local geometry", t0)
    return planarity, scattering, normals


def compute_surface_bridge_score_sampled(
    coords: np.ndarray,
    tree: cKDTree,
    normals: np.ndarray,
    planarity: np.ndarray,
    radius: float,
    k_neighbors: int,
    plane_tol: float,
    normal_cos_tol: float,
    chunk_size: int,
    workers: int,
    min_neighbors: int = 32,
    adaptive_radius_factor: float = 2.0,
    adaptive_plane_tol_fraction: float = 0.055,
) -> np.ndarray:
    n = len(coords)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    scores = np.zeros(n, dtype=np.float64)
    k_query = min(int(k_neighbors) + 1, n)
    eps = 1e-12
    normal_norms = np.linalg.norm(normals, axis=1)

    t0 = perf_counter()
    for chunk_no, (start, stop) in enumerate(_sample_chunk_ranges(n, chunk_size), start=1):
        pts = coords[start:stop]
        dist, idx = _query_knn(tree, pts, k_query, workers)
        if dist.shape[1] <= 1:
            continue

        neigh_dist = dist[:, 1:]
        neigh_idx = idx[:, 1:]
        neigh_pts = coords[neigh_idx]
        neigh_normals = normals[neigh_idx]
        neigh_norms = normal_norms[neigh_idx]
        self_normals = normals[start:stop]
        self_norms = normal_norms[start:stop]

        delta = neigh_pts - pts[:, None, :]
        cosang = np.zeros_like(neigh_dist, dtype=np.float64)
        valid_norm = (self_norms[:, None] > eps) & (neigh_norms > eps)
        denom = self_norms[:, None] * neigh_norms + eps
        dot = np.abs(np.sum(neigh_normals * self_normals[:, None, :], axis=2))
        cosang[valid_norm] = dot[valid_norm] / denom[valid_norm]

        plane_dist_i = np.abs(np.sum(delta * self_normals[:, None, :], axis=2)) / (self_norms[:, None] + eps)
        plane_dist_j = np.abs(np.sum(delta * neigh_normals, axis=2)) / (neigh_norms + eps)

        base_radius = neigh_dist <= float(radius)
        if int(min_neighbors) > 0:
            base_total = base_radius.sum(axis=1)
            rank = np.arange(neigh_dist.shape[1])[None, :]
            adaptive_radius = float(radius) * float(adaptive_radius_factor)
            within_radius = (
                base_radius
                | (
                    (base_total[:, None] < int(min_neighbors))
                    & (rank < int(min_neighbors))
                    & (neigh_dist <= adaptive_radius)
                )
            )
        else:
            within_radius = base_radius

        selected_dist = np.where(within_radius, neigh_dist, 0.0)
        selected_radius = np.max(selected_dist, axis=1)
        plane_tol_eff = np.maximum(
            float(plane_tol),
            selected_radius * float(adaptive_plane_tol_fraction),
        )
        good = (
            within_radius
            & valid_norm
            & (cosang >= float(normal_cos_tol))
            & (plane_dist_i <= plane_tol_eff[:, None])
            & (plane_dist_j <= plane_tol_eff[:, None])
        )

        total = within_radius.sum(axis=1)
        good_count = good.sum(axis=1)
        frac = np.divide(
            good_count,
            np.maximum(total, 1),
            out=np.zeros_like(good_count, dtype=np.float64),
            where=total > 0,
        )
        scores[start:stop] = frac * np.clip(planarity[start:stop], 0.0, None)

        if chunk_no == 1 or chunk_no % 10 == 0 or stop == n:
            print(f"bridge score {stop}/{n}")

    _print_timing("surface bridge score", t0)
    return scores


def compute_far_surface_planar_component_extent(
    coords: np.ndarray,
    right_dist: np.ndarray,
    planarity: np.ndarray,
    radius: float = 180.0,
    distance_quantile: float = 0.85,
    planarity_quantile: float = 0.72,
    min_component_points: int = 8,
    workers: int = 1,
) -> np.ndarray:
    n = len(coords)
    extent = np.zeros(n, dtype=np.float64)
    if n == 0:
        return extent

    dist = np.asarray(right_dist, dtype=np.float64)
    planar = np.asarray(planarity, dtype=np.float64)
    valid = np.isfinite(dist) & np.isfinite(planar)
    if np.count_nonzero(valid) < int(min_component_points):
        return extent

    distance_floor = float(np.quantile(dist[valid], float(distance_quantile)))
    planarity_floor = float(np.quantile(planar[valid], float(planarity_quantile)))
    anchor_mask = valid & (dist >= distance_floor) & (planar >= planarity_floor)
    anchor_idx = np.flatnonzero(anchor_mask)
    if anchor_idx.size < int(min_component_points):
        return extent

    anchor_coords = coords[anchor_idx]
    anchor_tree = cKDTree(anchor_coords)
    try:
        neighbors = anchor_tree.query_ball_point(anchor_coords, r=float(radius), workers=int(max(1, workers)))
    except TypeError:
        neighbors = anchor_tree.query_ball_point(anchor_coords, r=float(radius))

    seen = np.zeros(anchor_idx.size, dtype=bool)
    t0 = perf_counter()
    for seed in range(anchor_idx.size):
        if seen[seed]:
            continue

        stack = [seed]
        seen[seed] = True
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neigh in neighbors[node]:
                if not seen[neigh]:
                    seen[neigh] = True
                    stack.append(neigh)

        if len(component) < int(min_component_points):
            continue

        comp_idx = np.asarray(component, dtype=np.intp)
        comp_coords = anchor_coords[comp_idx]
        if len(comp_coords) == 1:
            comp_extent = 0.0
        else:
            centered = comp_coords - np.mean(comp_coords, axis=0)
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            projected = centered @ vh[0]
            comp_extent = float(np.max(projected) - np.min(projected))
        extent[anchor_idx[comp_idx]] = comp_extent

    _print_timing("far-surface planar component extent", t0)
    return extent


def compute_neighbors_same_right_distance_sampled(
    coords: np.ndarray,
    right_dist: np.ndarray,
    tree: cKDTree,
    radius: float,
    tol: float,
    k_neighbors: int,
    chunk_size: int,
    workers: int,
) -> np.ndarray:
    n = len(coords)
    counts = np.zeros(n, dtype=np.int32)
    if n == 0:
        return counts

    k_query = min(int(k_neighbors) + 1, n)
    t0 = perf_counter()
    for chunk_no, (start, stop) in enumerate(_sample_chunk_ranges(n, chunk_size), start=1):
        pts = coords[start:stop]
        total = _query_ball_counts(tree, pts, radius, workers) - 1
        total = np.maximum(total, 0)

        dist, idx = _query_knn(tree, pts, k_query, workers)
        if dist.shape[1] <= 1:
            continue

        neigh_dist = dist[:, 1:]
        neigh_idx = idx[:, 1:]
        sample_mask = neigh_dist <= float(radius)
        sampled_total = sample_mask.sum(axis=1)

        local_right = right_dist[start:stop]
        neigh_right = right_dist[neigh_idx]
        same_mask = sample_mask & (np.abs(neigh_right - local_right[:, None]) <= float(tol))
        sampled_same = same_mask.sum(axis=1)

        sampled_frac = np.divide(
            sampled_same,
            np.maximum(sampled_total, 1),
            out=np.zeros_like(sampled_same, dtype=np.float64),
            where=sampled_total > 0,
        )
        estimated = np.rint(sampled_frac * total).astype(np.int32)
        exact_mask = total <= sampled_total
        estimated[exact_mask] = sampled_same[exact_mask].astype(np.int32, copy=False)
        counts[start:stop] = estimated

        if chunk_no == 1 or chunk_no % 10 == 0 or stop == n:
            print(f"same-right count {stop}/{n}")

    _print_timing("same-right-distance count", t0)
    return counts


X_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _fit_circle(points_xy):
    pts = np.asarray(points_xy, dtype=np.float64)
    if len(pts) < 3:
        return np.zeros(2, dtype=np.float64), 0.0
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x*x + y*y)
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = -0.5*coef[0], -0.5*coef[1]
    R = float(np.sqrt(cx*cx + cy*cy - coef[2]))
    return np.array([cx, cy], dtype=np.float64), R


def _fit_spheroid(verts):
    """Fit spheroid (a=b) to all vertices. Returns (centre, dome_axis)."""
    pts = np.asarray(verts, dtype=np.float64)
    A = np.column_stack([2*pts, np.ones(len(pts))])
    b = (pts**2).sum(axis=1)
    cx, cy, cz, d = np.linalg.lstsq(A, b, rcond=None)[0]
    centre = np.array([cx, cy, cz], dtype=np.float64)
    centred = pts - centre
    cov = centred.T @ centred / (len(pts) - 1)
    _, eigvecs = np.linalg.eigh(cov)
    best_pc = int(np.argmax(np.abs(eigvecs.T @ X_AXIS)))
    dome_axis = eigvecs[:, best_pc].copy()
    if dome_axis[2] < 0:
        dome_axis = -dome_axis
    return centre, dome_axis


def _fit_spheroid_params(verts, centre, axis):
    """Compute spheroid equatorial radius a and polar radius c given centre and axis.
    
    Fits spheroid (a=b) by linear least squares:
    (r/a)^2 + (d/c)^2 = 1  =>  d^2 = c^2 - (c^2/a^2)*r^2
    where r = equatorial radius, d = distance along axis.
    """
    pts = np.asarray(verts, dtype=np.float64)
    centred = pts - centre
    # Build orthonormal basis in equatorial plane
    if abs(axis[2]) < 0.9:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    eq1 = np.cross(axis, ref)
    eq1 /= np.linalg.norm(eq1) + 1e-12
    eq2 = np.cross(axis, eq1)
    # Project
    rho_eq = np.sqrt((centred @ eq1)**2 + (centred @ eq2)**2)  # equatorial radius
    d_axis = centred @ axis  # distance along axis
    
    # Linear fit: d^2 = A + B * r^2
    # A = c^2, B = -c^2/a^2
    valid = np.isfinite(rho_eq) & np.isfinite(d_axis)
    r2 = rho_eq[valid]**2
    d2 = d_axis[valid]**2
    
    if np.count_nonzero(valid) < 10:
        a = float(np.max(rho_eq))
        c = float(np.max(np.abs(d_axis)))
        return a, c, eq1, eq2
    
    # Iterative reweighted least squares
    w = np.ones(len(r2))
    for _ in range(3):
        A_mat = np.column_stack([np.ones_like(r2), r2])
        coeff, _, _, _ = np.linalg.lstsq(A_mat * w[:, None], d2 * w, rcond=None)
        A, B = coeff
        residuals = np.abs(d2 - (A + B * r2))
        mad = float(np.median(residuals))
        w = np.clip(1.0 / (1.0 + (residuals / max(mad, 1e-12))**2), 0.01, 1.0)
    
    if B >= 0:
        a = float(np.max(rho_eq))
        c = float(np.max(np.abs(d_axis)))
    else:
        c = float(np.sqrt(max(A, 0)))
        a = float(np.sqrt(-A / B)) if B < 0 and A > 0 else float(np.max(rho_eq))
        # Note: max(rho_eq) fallback removed for inner_fine (overestimates for seed points)
    
    return a, c, eq1, eq2


def _fit_inner_spheroid(
    centroids,
    outer_centre,
    outer_axis,
    outer_a,
    outer_c,
    eq1,
    eq2,
    right_dist=None,
    latitude=None,
    latitude_max=50.0,
    a_max=4000.0,
    max_shift=500.0,
    n_bins=5,
    right_dist_exclude=100.0,
    min_nuclei=50,
    scale_min=0.3,
):
    """Fit inner spheroid using adaptive knee detection.

    Two-stage search:
      Stage 1: coarse grid over (d, scale) where a2 = scale·min(a1,4000),
               c2 = scale·min(c1,4000).
      Stage 2: fine grid around best (d, scale).

    Selection uses knee detection in (CV, N_tissue) space:
    normalises both to [0,1] and finds candidate closest to
    ideal point (CV=0, N_tissue=max). Adapts automatically
    to each sample's CV distribution.

    Parameters
    ----------
    centroids : (N, 3) array
    outer_centre : (3,) array
    outer_axis : (3,) array (unit)
    outer_a, outer_c : float
    eq1, eq2 : (3,) array — equatorial basis
    right_dist : (N,) array or None — distance_to_right_surface
    latitude : (N,) array or None — latitude in degrees for tissue filtering
    latitude_max : float — max latitude for tissue points (default 50)
    a_max : float — cap for a2, c2 (default 4000)
    max_shift : float — max centre shift along axis (default 500)
    n_bins : int — bins for density profile (default 5)
    right_dist_exclude : float — exclude centroids with right_dist < this (default 100)
    min_nuclei : int — minimum tissue count (default 50)
    scale_min : float — minimum a2/a1, c2/c1 ratio (default 0.3)

    Returns
    -------
    dict or None
    """
    pts = np.asarray(centroids, dtype=np.float64)
    
    # Precompute outer spheroid geometry (shift-independent)
    centred = pts - outer_centre
    d_axis = centred @ outer_axis
    rho_eq = np.sqrt((centred @ eq1)**2 + (centred @ eq2)**2)
    
    outer_a_s = max(outer_a, 1e-12)
    outer_c_s = max(outer_c, 1e-12)
    norm_outer = np.sqrt((rho_eq / outer_a_s)**2 + (d_axis / outer_c_s)**2)
    inside_outer = norm_outer < 1.0
    
    # Right distance filter (from mesh, excludes surface-proximal nuclei)
    if right_dist is not None:
        rd = np.asarray(right_dist, dtype=np.float64)
        valid_right = np.isfinite(rd) & (rd >= right_dist_exclude)
    else:
        sd_outer = 1.0 - norm_outer
        valid_right = sd_outer >= right_dist_exclude / max(outer_a_s, outer_c_s, 1.0)
    
    # Base inner semi-axes (capped at a_max)
    a2_cap = min(float(outer_a), float(a_max))
    c2_cap = min(float(outer_c), float(a_max))
    
    def _eval_candidate(d, a2, c2, dx=0.0, dy=0.0):
        """Evaluate a candidate inner spheroid.
        d = centre shift along axis
        dx, dy = centre offset perpendicular to axis (eq1, eq2 directions)
        Returns (d, a2, c2, cv, n_tissue) or None if invalid.
        """
        # Free centre: outer_centre + d*axis + dx*eq1 + dy*eq2
        centre_offset = d * outer_axis + dx * eq1 + dy * eq2
        d_axis_shifted = d_axis - d - dx * (eq1 @ outer_axis) - dy * (eq2 @ outer_axis)
        # Simplified: since eq1, eq2 are perpendicular to axis, their projection on axis is 0
        # So d_axis_shifted = d_axis - d (same as before for axial component)
        # For equatorial component: rho_eq needs adjustment
        # centred_shifted = (pts - outer_centre) - (d*axis + dx*eq1 + dy*eq2)
        # We need to recompute rho_eq for the shifted centre
        shifted = centred - centre_offset  # centred = pts - outer_centre
        d_ax_s = shifted @ outer_axis
        rho_eq_s = np.sqrt((shifted @ eq1)**2 + (shifted @ eq2)**2)
        norm_inner = np.sqrt(
            (rho_eq_s / max(a2, 1e-12))**2
            + (d_ax_s / max(c2, 1e-12))**2
        )
        tissue = inside_outer & (norm_inner > 1.0 + 1e-12) & valid_right
        if latitude is not None:
            tissue &= (latitude < latitude_max)
        n_tissue = int(np.count_nonzero(tissue))
        if n_tissue < min_nuclei:
            return None
        
        cv, _ = _tissue_homogeneity(norm_outer[tissue], n_bins=n_bins)
        return (float(d), float(a2), float(c2), cv, n_tissue)
    
    def _select_knee(candidates):
        """Select best candidate via knee detection in (cv, n_tissue) space.
        
        Normalises CV and N_tissue to [0, 1] and finds the candidate
        closest to the ideal point (cv=0, n_tissue=max).
        This adapts to each sample's natural CV distribution.
        """
        cvs = np.array([c[3] for c in candidates])
        nts = np.array([c[4] for c in candidates])
        
        cv_min, cv_max = float(cvs.min()), float(cvs.max())
        nt_min, nt_max = float(nts.min()), float(nts.max())
        
        if cv_max - cv_min < 1e-12 or nt_max - nt_min < 1e-12:
            idx = int(np.argmax(nts))
            return candidates[idx]
        
        cv_norm = (cvs - cv_min) / (cv_max - cv_min)
        nt_norm = (nts - nt_min) / (nt_max - nt_min)
        
        # Distance from ideal (0, 1) — low CV, high N_tissue
        # Equal weight for CV and N_tissue
        dist = np.sqrt(cv_norm**2 + (1.0 - nt_norm)**2)
        idx = int(np.argmin(dist))
        return candidates[idx]
    
    def _check_constraint(d, a2, c2):
        """Check all constraints for inner spheroid.
        
        1. Inner inside outer at pole: 0 <= c1 - d - c2
        2. Max distance at pole: c1 - d - c2 <= 400
        3. Max distance at equator: a1 - a2 <= 400
        """
        along = outer_c - d - c2  # distance at pole
        eq_dist = outer_a - a2     # distance at equator
        return (0.0 <= along <= 400.0) and (0.0 <= eq_dist <= 400.0)
    
    # ============================================================
    # Stage 1: coarse grid over (d, scale)
    # ============================================================
    d_vals_1 = np.linspace(0.0, max_shift, max(3, int(max_shift / 50.0) + 1))
    scale_vals_1 = np.linspace(max(scale_min, 0.1), 1.0, max(3, int((1.0 - scale_min) / 0.05) + 1))
    
    candidates_1 = []
    for d in d_vals_1:
        for s in scale_vals_1:
            a2 = s * a2_cap
            a2 = s * a2_cap
            c2 = s * c2_cap
            if not _check_constraint(d, a2, c2):
                continue
            result = _eval_candidate(d, a2, c2)
            if result is not None:
                candidates_1.append(result)
    
    if not candidates_1:
        return None
    
    best_d, best_a2, best_c2, _, _ = _select_knee(candidates_1)
    
    # ============================================================
    # Stage 2: parallel dense refinement over (d, a2, c2, dx, dy)
    # ============================================================
    d_range = abs(d_vals_1[1] - d_vals_1[0]) if len(d_vals_1) > 1 else max_shift * 0.2
    d_try = np.unique(np.clip(np.linspace(best_d - d_range, best_d + d_range, 9), 0.0, max_shift))
    
    a2_try = np.unique(np.clip(
        np.linspace(best_a2 - max(100.0, best_a2*0.12), best_a2 + max(100.0, best_a2*0.12), 7),
        scale_min * a2_cap, a2_cap))
    c2_try = np.unique(np.clip(
        np.linspace(best_c2 - max(100.0, best_c2*0.12), best_c2 + max(100.0, best_c2*0.12), 7),
        scale_min * c2_cap, c2_cap))
    
    offsets = np.array([0.0, 20.0, -20.0, 40.0, -40.0, 60.0, -60.0])
    
    # Parallel evaluation: one task per (d, dx, dy) combination
    # Each task computes shifted arrays once, then loops over (a2, c2)
    def _eval_ddxdy(d, dx, dy):
        """Evaluate all (a2, c2) for one (d, dx, dy). Returns list of candidates."""
        centre_off = d * outer_axis + dx * eq1 + dy * eq2
        shifted = centred - centre_off
        d_ax_s = shifted @ outer_axis
        rho_eq_s = np.sqrt((shifted @ eq1)**2 + (shifted @ eq2)**2)
        
        local_results = []
        for a2 in a2_try:
            for c2 in c2_try:
                if not _check_constraint(d, a2, c2):
                    continue
                norm_inner = np.sqrt(
                    (rho_eq_s / max(a2, 1e-12))**2
                    + (d_ax_s / max(c2, 1e-12))**2
                )
                tissue = inside_outer & (norm_inner > 1.0 + 1e-12) & valid_right
                if latitude is not None:
                    tissue &= (latitude < latitude_max)
                n_tissue = int(np.count_nonzero(tissue))
                if n_tissue < min_nuclei:
                    continue
                cv, _ = _tissue_homogeneity(norm_outer[tissue], n_bins=n_bins)
                local_results.append((float(d), float(a2), float(c2), cv, n_tissue))
        return local_results
    
    # Create task list
    tasks = [(d, dx, dy) for d in d_try for dx in offsets for dy in offsets]
    
    candidates_2 = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(_eval_ddxdy, d, dx, dy): (d, dx, dy) for d, dx, dy in tasks}
        for future in as_completed(futures):
            try:
                result = future.result()
                candidates_2.extend(result)
            except Exception:
                pass
    
    if candidates_2:
        best_d, best_a2, best_c2, _, _ = _select_knee(candidates_2)
    
    # Build result
    centre2 = outer_centre + best_d * outer_axis
    return {
        "centre": centre2.copy(),
        "axis": outer_axis,
        "eq1": eq1,
        "eq2": eq2,
        "a": float(best_a2),
        "c": float(best_c2),
        "shift": float(best_d),
    }


def _tissue_homogeneity(norm_outer_vals, n_bins=5):
    """Compute CV of density across the tissue band.

    Uses equal-width bins in sd_outer (distance from outer surface).
    Volume normalization via n_lo³ - n_hi³ (spheroid shell volume).

    Parameters
    ----------
    norm_outer_vals : (M,) array — norm_outer of tissue centroids
        (norm < 1 means inside outer spheroid, smaller = deeper)
    n_bins : int — number of equal-width bins in sd_outer space

    Returns
    -------
    cv : float — coefficient of variation
    densities : (n_bins,) array — density per bin (for diagnostics)
    """
    m = len(norm_outer_vals)
    if m < n_bins * 5:
        return 1.0, np.full(n_bins, np.nan)
    
    # sd_outer = 1 - norm (distance from outer surface inward)
    sd = 1.0 - norm_outer_vals
    sd_min, sd_max = float(sd.min()), float(sd.max())
    
    if sd_max - sd_min < 1e-12:
        return 0.0, np.full(n_bins, 1.0)
    
    # Equal-width bins in sd_outer space
    bin_edges = np.linspace(sd_min, sd_max, n_bins + 1)
    densities = np.zeros(n_bins, dtype=np.float64)
    
    for k in range(n_bins):
        lo, hi = bin_edges[k], bin_edges[k + 1]
        if k < n_bins - 1:
            mask = (sd >= lo) & (sd < hi)
        else:
            mask = (sd >= lo) & (sd <= hi)
        count = int(np.count_nonzero(mask))
        if count < 1:
            densities[k] = 0.0
            continue
        
        # Shell volume for spheroid: V ∝ n_lo³ - n_hi³
        # where n = norm_outer = 1 - sd
        n_lo = max(0.0, 1.0 - lo)  # outer edge of bin (larger norm)
        n_hi = max(0.0, 1.0 - hi)  # inner edge of bin (smaller norm)
        volume_weight = abs(n_lo**3 - n_hi**3)
        if volume_weight < 1e-12:
            densities[k] = 0.0
            continue
        
        densities[k] = float(count) / volume_weight
    
    mean_d = float(np.mean(densities))
    if mean_d <= 0.0:
        return 1.0, densities
    
    std_d = float(np.std(densities, ddof=1))
    cv = std_d / mean_d
    
    return cv, densities


def compute_inner_spheroid_signed_distance(
    points,
    inner_params,
):
    """Compute signed distance to inner spheroid.
    Positive = inside spheroid (garbage), negative = outside (tissue).
    """
    if inner_params is None:
        return np.full(len(points), np.nan)
    
    pts = np.asarray(points, dtype=np.float64)
    centre = inner_params["centre"]
    axis = inner_params["axis"]
    eq1 = inner_params["eq1"]
    eq2 = inner_params["eq2"]
    a = inner_params["a"]
    c = inner_params["c"]
    
    centred = pts - centre
    d_axis = centred @ axis
    rho_eq = np.sqrt((centred @ eq1)**2 + (centred @ eq2)**2)
    
    # Spheroid equation: (r/a)^2 + (d/c)^2 = 1
    # signed_distance > 0 => inside spheroid
    norm = np.sqrt((rho_eq / max(a, 1e-12))**2 + (d_axis / max(c, 1e-12))**2)
    signed = 1.0 - norm  # positive = inside
    
    return signed


def _find_apex(verts, centre_2d):
    """Find apex = min x among vertices near centre_2d."""
    dz = verts[:, 0] - centre_2d[0]
    dy = verts[:, 1] - centre_2d[1]
    dist_zy = np.sqrt(dz*dz + dy*dy)
    central = dist_zy <= (np.quantile(dist_zy, 0.95) * 0.3)
    central_verts = verts[central]
    return central_verts[np.argmin(central_verts[:, 2])].copy()


def _compute_azimuth(closest, centre, dome_axis):
    """Azimuthal angle (radians [0, 2π)) around dome axis for projected points."""
    vec = closest - centre
    # Project onto plane perpendicular to dome_axis
    proj = vec - np.outer(vec @ dome_axis, dome_axis)
    # Build orthonormal basis in the plane
    z_basis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Make orthogonal to dome_axis
    dot_az = z_basis @ dome_axis
    z_basis = z_basis - dot_az * dome_axis
    zb_norm = np.linalg.norm(z_basis)
    if zb_norm > 1e-12:
        z_basis = z_basis / zb_norm
    else:
        z_basis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    y_basis = np.cross(dome_axis, z_basis)
    azimuth = np.arctan2(proj @ y_basis, proj @ z_basis)
    return (azimuth + 2.0 * np.pi) % (2.0 * np.pi)


def compute_latitude(
    verts: np.ndarray,
    closest: np.ndarray,
    df: pd.DataFrame,
) -> np.ndarray:
    """Compute spherical latitude (deg from dome axis) for each nucleus.
    verts: surface mesh vertices (N, 3)
    closest: projected centroids onto surface (N, 3)
    df: original DataFrame with centroids
    """
    centre, dome_axis = _fit_spheroid(verts)
    vec = closest - centre
    v_norm = np.linalg.norm(vec, axis=1)
    valid = v_norm > 0
    cos_theta = np.full(len(df), np.nan, dtype=np.float64)
    cos_theta[valid] = np.abs(vec[valid] @ dome_axis) / v_norm[valid]
    return np.arccos(np.clip(cos_theta, -1.0, 1.0)) * 180.0 / np.pi


def compute_latitude_with_geometry(
    verts: np.ndarray,
    closest: np.ndarray,
    df: pd.DataFrame,
):
    """Like compute_latitude but also returns centre, dome_axis for azimuth.
    Returns (lat_deg, centre, dome_axis).
    """
    centre, dome_axis = _fit_spheroid(verts)
    vec = closest - centre
    v_norm = np.linalg.norm(vec, axis=1)
    valid = v_norm > 0
    cos_theta = np.full(len(df), np.nan, dtype=np.float64)
    cos_theta[valid] = np.abs(vec[valid] @ dome_axis) / v_norm[valid]
    lat_deg = np.arccos(np.clip(cos_theta, -1.0, 1.0)) * 180.0 / np.pi
    return lat_deg, centre, dome_axis


def extract_features_from_centroids(
    df: pd.DataFrame,
    chunk_size: int = 4096,
    geometry_k: int = 128,
    bridge_k: int = 256,
    same_right_k: int = 512,
    workers: int = 1,
    sample_label: str = None,
) -> pd.DataFrame:
    out = df.copy()
    coords = out[["centroid_z", "centroid_y", "centroid_x"]].to_numpy(dtype=np.float64, copy=False)
    tree = cKDTree(coords)

    t0 = perf_counter()
    verts_r, faces_r = build_surface(out)
    out["distance_to_right_surface"] = compute_distance_to_surface(coords, verts_r, faces_r)
    _print_timing("surface + distance", t0)

    planarity, scattering, normals = compute_local_geometry_sampled(
        coords,
        tree,
        radius=100.0,
        k_neighbors=geometry_k,
        chunk_size=chunk_size,
        workers=workers,
    )
    out["planarity_R100"] = planarity
    out["scattering_R100"] = scattering

    out["surface_bridge_score_R260"] = compute_surface_bridge_score_sampled(
        coords,
        tree,
        normals=normals,
        planarity=planarity,
        radius=260.0,
        k_neighbors=bridge_k,
        plane_tol=12.0,
        normal_cos_tol=0.75,
        chunk_size=chunk_size,
        workers=workers,
    )

    out["neighbors_same_right_dist_R400"] = compute_neighbors_same_right_distance_sampled(
        coords,
        out["distance_to_right_surface"].to_numpy(dtype=np.float64, copy=False),
        tree,
        radius=400.0,
        tol=1.0,
        k_neighbors=same_right_k,
        chunk_size=chunk_size,
        workers=workers,
    )

    # Compute spherical latitude + azimuth (before hemisphere features which now use them)
    t_lat = perf_counter()
    closest, _, _ = _closest_points_on_surface(coords, verts_r, faces_r, chunk_size=chunk_size)
    lat_deg, centre_coarse, dome_axis_coarse = compute_latitude_with_geometry(verts_r, closest, df)
    out["latitude_deg"] = lat_deg
    out["azimuth_rad"] = _compute_azimuth(closest, centre_coarse, dome_axis_coarse)
    _print_timing("latitude + azimuth", t_lat)
    
    # Save coarse outer spheroid (initial fit, before lat filter)
    out["outer_spheroid_coarse_centre_z"] = centre_coarse[0]
    out["outer_spheroid_coarse_centre_y"] = centre_coarse[1]
    out["outer_spheroid_coarse_centre_x"] = centre_coarse[2]
    out["outer_spheroid_coarse_axis_z"] = dome_axis_coarse[0]
    out["outer_spheroid_coarse_axis_y"] = dome_axis_coarse[1]
    out["outer_spheroid_coarse_axis_x"] = dome_axis_coarse[2]
    
    # === Rebuild outer spheroid: filter mesh by fixed latitude threshold ===
    # 1. Compute vertex latitude from first spheroid
    # 2. Keep vertices with lat < 50 (remove corneal edge)
    # 3. Refit spheroid to filtered vertices
    # 4. Recalculate latitude for all centroids with new spheroid
    t_refit = perf_counter()
    
    # Build eq basis for coarse spheroid
    if abs(dome_axis_coarse[2]) < 0.9:
        ref_v = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        ref_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    eq1_v = np.cross(dome_axis_coarse, ref_v)
    eq1_v /= np.linalg.norm(eq1_v) + 1e-12
    eq2_v = np.cross(dome_axis_coarse, eq1_v)
    
    # Vertex latitude relative to first spheroid
    verts_centred = verts_r - centre_coarse
    verts_d = verts_centred @ dome_axis_coarse
    verts_r_eq = np.sqrt((verts_centred @ eq1_v)**2 + (verts_centred @ eq2_v)**2)
    verts_norm = np.sqrt(verts_d**2 + verts_r_eq**2)
    verts_cos = np.full(len(verts_r), np.nan, dtype=np.float64)
    valid_v = verts_norm > 0
    verts_cos[valid_v] = np.abs(verts_d[valid_v]) / verts_norm[valid_v]
    verts_lat = np.arccos(np.clip(verts_cos, -1.0, 1.0)) * 180.0 / np.pi
    
    # Filter: keep vertices with lat < 50 (fixed threshold)
    keep_v = np.isfinite(verts_lat) & (verts_lat < 50.0)
    centre_fine = centre_coarse.copy()
    dome_axis_fine = dome_axis_coarse.copy()
    if np.count_nonzero(keep_v) >= 100:
        verts_r_filt = verts_r[keep_v].copy()
        
        # New spheroid from filtered vertices
        centre_fine, dome_axis_fine = _fit_spheroid(verts_r_filt)
        
        # New latitude for centroids
        lat_refit = compute_latitude(verts_r_filt, closest, df)
        out["latitude_deg"] = lat_refit
        out["azimuth_rad"] = _compute_azimuth(closest, centre_fine, dome_axis_fine)
        
        # Update verts_r to filtered verts for downstream a/c computation
        verts_r = verts_r_filt
    
    # Save fine outer spheroid (refit after lat filter)
    out["outer_spheroid_fine_centre_z"] = centre_fine[0]
    out["outer_spheroid_fine_centre_y"] = centre_fine[1]
    out["outer_spheroid_fine_centre_x"] = centre_fine[2]
    out["outer_spheroid_fine_axis_z"] = dome_axis_fine[0]
    out["outer_spheroid_fine_axis_y"] = dome_axis_fine[1]
    out["outer_spheroid_fine_axis_x"] = dome_axis_fine[2]
    
    _print_timing("outer spheroid refit (filtered lat<50)", t_refit)

    # Compute INNER COARSE spheroid (homogeneity-based) for garbage filtering
    t_inner = perf_counter()
    outer_a, outer_c, eq1, eq2 = _fit_spheroid_params(verts_r, centre_fine, dome_axis_fine)
    out["outer_spheroid_fine_a"] = outer_a
    out["outer_spheroid_fine_c"] = outer_c
    
    inner_coarse = _fit_inner_spheroid(
        coords, centre_fine, dome_axis_fine, outer_a, outer_c, eq1, eq2,
        right_dist=out["distance_to_right_surface"].to_numpy(dtype=np.float64, copy=False),
        latitude=out["latitude_deg"].to_numpy(dtype=np.float64, copy=False),
    )
    if inner_coarse is not None:
        sd_coarse = compute_inner_spheroid_signed_distance(coords, inner_coarse)
        out["inner_spheroid_coarse_signed_dist"] = sd_coarse
        out["inner_spheroid_coarse_a"] = inner_coarse["a"]
        out["inner_spheroid_coarse_c"] = inner_coarse["c"]
        out["inner_spheroid_coarse_shift"] = inner_coarse["shift"]
    else:
        out["inner_spheroid_coarse_signed_dist"] = np.full(len(df), np.nan, dtype=np.float64)
    _print_timing("inner spheroid coarse", t_inner)
    
    # Compute fractional depth (normed position between outer and inner spheroids)
    # 0 = on outer surface, 1 = on inner surface
    if inner_coarse is not None and outer_a > 0 and outer_c > 0:
        ic = inner_coarse
        centred = coords - centre_fine
        d_ax = centred @ dome_axis_fine
        rho_eq = np.sqrt((centred @ eq1)**2 + (centred @ eq2)**2)
        norm_outer = np.sqrt(
            (rho_eq / max(outer_a, 1e-12))**2
            + (d_ax / max(outer_c, 1e-12))**2
        )
        
        centred_inner = coords - ic["centre"]
        d_ax_in = centred_inner @ ic["axis"]
        rho_eq_in = np.sqrt((centred_inner @ ic["eq1"])**2 + (centred_inner @ ic["eq2"])**2)
        norm_inner = np.sqrt(
            (rho_eq_in / max(ic["a"], 1e-12))**2
            + (d_ax_in / max(ic["c"], 1e-12))**2
        )
        
        sd_outer = np.clip(1.0 - norm_outer, 0.0, None)   # depth from outer surface
        sd_inner = np.clip(norm_inner - 1.0, 0.0, None)    # distance from inner surface
        denom = sd_outer + sd_inner
        frac_depth = np.full(len(coords), np.nan, dtype=np.float64)
        valid = denom > 1e-12
        frac_depth[valid] = sd_outer[valid] / denom[valid]
        out["fractional_depth"] = frac_depth
    else:
        out["fractional_depth"] = np.full(len(df), np.nan, dtype=np.float64)

    # Hemisphere depth features (now uses latitude+azimuth grid instead of 2D ZY-projection)
    hemisphere = compute_hemisphere_depth_features(out)
    for col, values in hemisphere.items():
        out[col] = values

    out["far_surface_planar_component_extent_R180"] = compute_far_surface_planar_component_extent(
        coords,
        out["distance_to_right_surface"].to_numpy(dtype=np.float64, copy=False),
        planarity,
        radius=180.0,
        workers=workers,
    )

    # Compute spheroid radius R_curve for volume-normalised threshold
    pts = verts_r
    A = np.column_stack([2*pts, np.ones(len(pts))])
    b = (pts**2).sum(axis=1)
    cx, cy, cz, d = np.linalg.lstsq(A, b, rcond=None)[0]
    R_curve = float(np.sqrt(float(d) + cx**2 + cy**2 + cz**2))
    out["R_curve"] = R_curve

    # Save spheroid params to per-sample CSV if sample_label provided
    if sample_label is not None:
        import os
        data_dir = os.path.join(os.path.dirname(__file__), 'data')
        spheroid_csv = os.path.join(data_dir, f'{sample_label}_full_spheroid_params.csv')
        row = {"label": sample_label, "n_nuclei": len(df)}
        for prefix in ["outer_spheroid_fine", "inner_spheroid_coarse"]:
            for suffix in ["a", "c", "shift", "centre_z", "centre_y", "centre_x",
                           "axis_z", "axis_y", "axis_x"]:
                col = f"{prefix}_{suffix}"
                val = out[col].iloc[0] if col in out.columns else None
                row[col] = val
        pd.DataFrame([row]).to_csv(spheroid_csv, index=False)

    return out
