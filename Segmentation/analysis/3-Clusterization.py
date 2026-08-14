import importlib.util
import os
from pathlib import Path

if not os.environ.get("LOKY_MAX_CPU_COUNT"):
    os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 1)

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def _load_features_module():
    module_path = Path(__file__).resolve().parent / "2-Features.py"
    spec = importlib.util.spec_from_file_location("features_stage", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FEATURES_MODULE = _load_features_module()
compute_surface_support_prior = FEATURES_MODULE.compute_surface_support_prior
_fit_projection_circle = FEATURES_MODULE._fit_projection_circle

# MARK: Far-garbage detection before assigning biological layers
def detect_far_garbage(
    df,
    far_quantile=0.93,
    radius=60.0,
    right_tol=15.0,
    min_component_size=50,
    rel_component_size=0.06,
    edge_z_pad=3.5,
    edge_min_z_span=60.0,
    edge_keep_min_size=12,
    edge_keep_max_extra_dist=180.0,
):
    n = len(df)
    garbage = np.zeros(n, dtype=bool)

    if n < 32 or "distance_to_right_surface" not in df.columns:
        return garbage

    coords = df[["centroid_z", "centroid_y", "centroid_x"]].to_numpy()
    right_dist = df["distance_to_right_surface"].to_numpy()
    z_vals = coords[:, 0]
    z_min = float(np.min(z_vals))
    z_max = float(np.max(z_vals))

    far_threshold = float(np.quantile(right_dist, far_quantile))
    far_idx = np.flatnonzero(right_dist >= far_threshold)
    if len(far_idx) < 8:
        return garbage

    coords_far = coords[far_idx]
    dist_far = right_dist[far_idx]
    tree = cKDTree(coords_far)
    neigh = tree.query_ball_point(coords_far, r=radius)

    rows = []
    cols = []
    for i, lst in enumerate(neigh):
        di = dist_far[i]
        for j in lst:
            if j <= i:
                continue
            if abs(dist_far[j] - di) <= right_tol:
                rows.extend((i, j))
                cols.extend((j, i))

    graph = csr_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(len(far_idx), len(far_idx)),
    )
    _, comp_labels = connected_components(graph, directed=False)
    comp_sizes = np.bincount(comp_labels)
    dominant = int(np.argmax(comp_sizes))
    dominant_size = int(comp_sizes[dominant])
    dominant_dist = float(np.median(dist_far[comp_labels == dominant]))
    small_limit = max(min_component_size, int(np.ceil(dominant_size * rel_component_size)))

    for comp_id, comp_size in enumerate(comp_sizes):
        if comp_id == dominant:
            continue

        member_local = np.flatnonzero(comp_labels == comp_id)
        if member_local.size == 0:
            continue

        member_global = far_idx[member_local]
        comp_dist = float(np.median(right_dist[member_global]))
        comp_z = z_vals[member_global]
        comp_z_span = float(np.max(comp_z) - np.min(comp_z))
        touches_z_edge = (
            np.min(comp_z) <= z_min + edge_z_pad
            or np.max(comp_z) >= z_max - edge_z_pad
        )
        if (
            touches_z_edge
            and comp_z_span >= edge_min_z_span
            and comp_size >= edge_keep_min_size
            and comp_dist <= dominant_dist + edge_keep_max_extra_dist
        ):
            continue

        if comp_size <= small_limit and comp_dist >= dominant_dist:
            garbage[member_global] = True

    return garbage


def detect_far_garbage_iterative(
    df,
    degree=4,
    n_iterations=5,
    mad_threshold=2.0,
):
    """Detect far garbage via iterative reweighted polynomial fit.
    
    Fits a smooth curve right_dist ~ f(latitude) to the upper boundary of the
    tissue density. Points above the fitted curve by > mad_threshold*MAD are
    marked as garbage.
    
    The iterative reweighting automatically excludes garbage outliers from
    the fit, converging to the true tissue upper boundary.
    
    Requires columns: latitude_deg, distance_to_right_surface.
    """
    n = len(df)
    garbage = np.zeros(n, dtype=bool)
    required = {"latitude_deg", "distance_to_right_surface"}
    if n < 100 or not required.issubset(df.columns):
        return garbage

    lat = df["latitude_deg"].to_numpy(dtype=np.float64, copy=False)
    right_dist = df["distance_to_right_surface"].to_numpy(dtype=np.float64, copy=False)
    valid = np.isfinite(lat) & np.isfinite(right_dist)
    if np.count_nonzero(valid) < 100:
        return garbage

    lat_v = lat[valid]
    dist_v = right_dist[valid]
    
    # Iterative reweighted polynomial fit
    w = np.ones(len(lat_v))
    final_mad = 1.0
    
    for iteration in range(n_iterations):
        coeff = np.polyfit(lat_v, dist_v, int(degree), w=w)
        pred = np.polyval(coeff, lat_v)
        residual = dist_v - pred
        
        # Only positive residuals matter (points above curve = potential garbage)
        pos_res = np.maximum(residual, 0)
        mad = float(np.median(pos_res[pos_res > 0])) if np.any(pos_res > 0) else 1.0
        final_mad = mad
        
        # Weights: 1 for points near or below curve, 0 for outliers above
        w = np.where(pos_res < float(mad_threshold) * mad, 1.0, 0.0)
    
    # Final garbage: points above curve by > mad_threshold * MAD
    pred = np.polyval(np.polyfit(lat_v, dist_v, int(degree), w=w), lat_v)
    residual = dist_v - pred
    pos_res = np.maximum(residual, 0)
    mad = final_mad
    
    # Map back to full array
    is_garbage = np.zeros(len(lat_v), dtype=bool)
    if mad > 0:
        is_garbage = pos_res > float(mad_threshold) * mad
    garbage[valid] = is_garbage
    
    return garbage


def detect_latitude_garbage(
    df,
    n_bins=60,
    smooth_sigma=2.0,
):
    """Mark nuclei with latitude > threshold as garbage.
    Threshold = volume-normalized crossover of density(depth<100) and density(depth 100-200).
    Requires columns: latitude_deg, distance_to_right_surface.
    """
    n = len(df)
    garbage = np.zeros(n, dtype=bool)
    required = {"latitude_deg", "distance_to_right_surface"}
    if n < 100 or not required.issubset(df.columns):
        return garbage

    lat = df["latitude_deg"].to_numpy(dtype=np.float64, copy=False)
    depth = df["distance_to_right_surface"].to_numpy(dtype=np.float64, copy=False)
    valid = np.isfinite(lat) & np.isfinite(depth)
    if np.count_nonzero(valid) < 100:
        return garbage

    # Use R_curve from features (spheroid fit to mesh vertices), else fallback to centroid fit
    if "R_curve" in df.columns and np.isfinite(df["R_curve"].iloc[0]):
        R_curve = float(df["R_curve"].iloc[0])
    else:
        # Fallback: fit sphere to centroids (less accurate)
        coords = df[["centroid_z", "centroid_y", "centroid_x"]].to_numpy(dtype=np.float64, copy=False)
        c = coords[valid][::max(1, np.count_nonzero(valid) // 1000)]
        A = np.column_stack([2 * c, np.ones(len(c))])
        b = (c**2).sum(axis=1)
        cx, cy, cz, d = np.linalg.lstsq(A, b, rcond=None)[0]
        R_curve = float(np.sqrt(float(d) + cx**2 + cy**2 + cz**2))

    be = np.linspace(0, 90, n_bins + 1)
    raf = 2 * np.pi * (np.cos(be[:-1] * np.pi / 180) - np.cos(be[1:] * np.pi / 180))
    lat_bin = np.clip(np.digitize(lat[valid], be) - 1, 0, n_bins - 1)
    d = depth[valid]

    r_shallow = R_curve - 50
    r_deep = max(R_curve - 150, 1.0)
    ds = np.zeros(n_bins)
    dd = np.zeros(n_bins)
    for i in range(n_bins):
        m = (lat_bin == i)
        ds[i] = np.count_nonzero(m & (d < 100)) / max(raf[i] * r_shallow**2 * 100, 1e-12)
        dd[i] = np.count_nonzero(m & (d >= 100) & (d < 200)) / max(raf[i] * r_deep**2 * 100, 1e-12)

    from scipy.ndimage import gaussian_filter1d
    ss = gaussian_filter1d(ds, sigma=smooth_sigma, mode="nearest")
    sd = gaussian_filter1d(dd, sigma=smooth_sigma, mode="nearest")

    lo = int(40.0 / 90.0 * n_bins)
    hi = int(80.0 / 90.0 * n_bins)
    hi = min(hi, n_bins - 1)
    thr = 90.0
    for i in range(lo, hi + 1):
        if sd[i] > ss[i]:
            thr = (i + 0.5) * 90.0 / n_bins
            break

    garbage = lat > thr
    return garbage


def detect_inner_spheroid_garbage(df, signed_dist_threshold=0.0, min_garbage=50):
    """Mark nuclei inside inner spheroid as garbage.
    
    Uses inner_spheroid_coarse_signed_dist from features.
    Positive signed distance = inside spheroid = deeper than tissue = garbage.
    
    Parameters
    ----------
    df : DataFrame with 'inner_spheroid_coarse_signed_dist' column
    signed_dist_threshold : float
        Threshold for garbage. Default 0.0 (strictly inside spheroid).
        Positive = margin (centroids within threshold voxels inside are tissue).
        Negative = more conservative (centroids near surface are garbage).
    min_garbage : int
        Minimum garbage count to report.
    """
    n = len(df)
    garbage = np.zeros(n, dtype=bool)
    
    if "inner_spheroid_coarse_signed_dist" not in df.columns:
        return garbage
    
    signed = df["inner_spheroid_coarse_signed_dist"].to_numpy(dtype=np.float64, copy=False)
    valid = np.isfinite(signed)
    if np.count_nonzero(valid) < min_garbage:
        return garbage
    
    garbage[valid] = signed[valid] > float(signed_dist_threshold)
    return garbage


def detect_projection_base_artifacts(
    df,
    existing_garbage=None,
    outer_quantiles=(0.80, 0.90, 0.95),
    outer_margin_frac=0.035,
    min_outer_margin=35.0,
    radius_frac_threshold=1.08,
    max_candidate_fraction=0.18,
):
    n = len(df)
    artifacts = np.zeros(n, dtype=bool)
    required = {"centroid_z", "centroid_y"}
    if n < 256 or not required.issubset(df.columns):
        return artifacts

    base = df[["centroid_z", "centroid_y"]].to_numpy(dtype=np.float64, copy=False)
    finite = np.isfinite(base).all(axis=1)
    if np.count_nonzero(finite) < 256:
        return artifacts

    center = _fit_projection_circle(base[finite])
    rho = np.full(n, np.nan, dtype=np.float64)
    rho[finite] = np.linalg.norm(base[finite] - center, axis=1)

    if existing_garbage is None:
        existing = np.zeros(n, dtype=bool)
    else:
        existing = np.asarray(existing_garbage, dtype=bool)

    ref_mask = finite & (~existing)
    if np.count_nonzero(ref_mask) < 256:
        ref_mask = finite

    ref_rho = rho[ref_mask]
    ref_rho = ref_rho[np.isfinite(ref_rho)]
    if ref_rho.size < 256 or float(np.max(ref_rho)) <= 0.0:
        return artifacts

    # For a filled circular projection, quantile q scales as sqrt(q) * R.
    # This estimates the real outer radius without letting sparse outside
    # appendages define the base boundary.
    outer_estimates = []
    for q in outer_quantiles:
        q = float(q)
        if not 0.0 < q < 1.0:
            continue
        outer_estimates.append(float(np.quantile(ref_rho, q)) / np.sqrt(q))
    if not outer_estimates:
        return artifacts

    outer_radius = float(np.median(outer_estimates))
    margin = max(float(min_outer_margin), float(outer_margin_frac) * outer_radius)
    candidate = finite & (rho > outer_radius + margin)

    radius_frac = _numeric_array(df, "hemisphere_radius_frac", fill_value=np.nan, dtype=np.float64)
    frac_candidate = (
        finite
        & np.isfinite(radius_frac)
        & (radius_frac >= float(radius_frac_threshold))
        & (rho > outer_radius + 0.5 * margin)
    )
    candidate |= frac_candidate

    candidate &= ~existing
    if np.count_nonzero(candidate) > int(max_candidate_fraction * max(n, 1)):
        candidate = finite & (~existing) & (rho > outer_radius + 2.0 * margin)

    artifacts[candidate] = True
    return artifacts


def _numeric_array(df, column, fill_value=0.0, dtype=float):
    if column not in df.columns:
        return np.full(len(df), fill_value, dtype=dtype)
    values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    if not np.isnan(fill_value):
        values[~np.isfinite(values)] = fill_value
    return values.astype(dtype, copy=False)


def _run_hemisphere_feature_clustering(df, use_class3_refine=False):
    right_dist = _numeric_array(df, "distance_to_right_surface", fill_value=0.0, dtype=np.float64)
    # Step 0: latitude-based garbage (corneal edge) — runs first
    latitude_garbage = detect_latitude_garbage(df)
    far_mask = detect_far_garbage(df)
    projection_artifact_mask = np.zeros(len(df), dtype=bool)
    # inner_spheroid_garbage NOT added to garbage_mask — used as K-means feature instead
    base_garbage_mask = far_mask | projection_artifact_mask | latitude_garbage
    surface_like = compute_surface_support_prior(df)
    surface_like_mask = surface_like.astype(bool, copy=False)

    same_right = _numeric_array(df, "neighbors_same_right_dist_R400", fill_value=0.0, dtype=np.float64)
    bridge = _numeric_array(df, "surface_bridge_score_R260", fill_value=0.0, dtype=np.float64)
    planarity = _numeric_array(df, "planarity_R100", fill_value=0.0, dtype=np.float64)

    bridge_floor = float(np.quantile(bridge[~base_garbage_mask], 0.04)) if np.any(~base_garbage_mask) else 0.0
    planarity_floor = float(np.quantile(planarity[~base_garbage_mask], 0.04)) if np.any(~base_garbage_mask) else 0.0
    weak_support = (
        (bridge <= bridge_floor)
        & (planarity <= planarity_floor)
        & (~surface_like_mask)
    )

    depth_norm = _numeric_array(df, "hemisphere_depth_norm", fill_value=0.0, dtype=np.float64)
    depth_pct = _numeric_array(df, "hemisphere_depth_percentile", fill_value=0.0, dtype=np.float64)
    depth_conf = _numeric_array(df, "hemisphere_depth_confidence", fill_value=0.0, dtype=np.float64)
    surface_score = _numeric_array(df, "hemisphere_surface_score", fill_value=0.0, dtype=np.float64)
    far_surface_planar_extent = _numeric_array(
        df,
        "far_surface_planar_component_extent_R180",
        fill_value=0.0,
        dtype=np.float64,
    )
    q98 = _numeric_array(df, "hemisphere_depth_q98", fill_value=np.nan, dtype=np.float64)

    if np.any(~base_garbage_mask):
        low_surface_score = surface_score <= float(np.quantile(surface_score[~base_garbage_mask], 0.03))
    else:
        low_surface_score = np.zeros(len(df), dtype=bool)

    garbage_structural = (
        weak_support
        & (
            (depth_conf < 0.58)
            | (depth_norm > 1.12)
            | (low_surface_score & (depth_pct < 0.12))
        )
    )
    garbage_structural |= np.isfinite(q98) & ((right_dist > (q98 + 35.0)) & (depth_conf < 0.60))
    if np.any(~base_garbage_mask):
        valid_core = ~base_garbage_mask
        far_tail = (right_dist >= 90.0) & (right_dist >= float(np.quantile(right_dist[valid_core], 0.93)))
        loose_planarity = planarity <= float(np.quantile(planarity[valid_core], 0.12))
        weak_bridge = bridge <= float(np.quantile(bridge[valid_core], 0.12))
        weak_far_surface_extent = far_surface_planar_extent <= float(
            np.quantile(far_surface_planar_extent[valid_core], 0.15)
        )
        loose_far_fraction = np.mean(
            far_tail
            & loose_planarity
            & weak_bridge
            & weak_far_surface_extent
            & (~surface_like_mask)
        )
        if loose_far_fraction >= 0.020:
            garbage_structural |= (
                far_tail
                & loose_planarity
                & weak_bridge
                & weak_far_surface_extent
                & (~surface_like_mask)
            )
    garbage_mask = (far_mask | projection_artifact_mask | garbage_structural)
    if np.any(np.isfinite(right_dist)):
        finite_dist = right_dist[np.isfinite(right_dist)]
        garbage_distance_floor = max(150.0, float(np.quantile(finite_dist, 0.96)))
        garbage_mask &= right_dist >= garbage_distance_floor
    # Latitude garbage is purely geometric (edge of cornea) — no distance floor
    garbage_mask |= latitude_garbage

    fit_mask = ~garbage_mask

    fit_count = int(np.count_nonzero(fit_mask))
    if fit_count < 1000:
        raise ValueError(
            f"Need at least 1000 non-garbage hemisphere points for clustering; got {fit_count}."
        )

    bridge_scale_denom = max(float(np.quantile(bridge[fit_mask], 0.95)), 1e-6)
    right_scale_denom = max(float(np.quantile(right_dist[fit_mask], 0.95)), 1e-6)
    same_scale_denom = max(float(np.quantile(same_right[fit_mask], 0.95)), 1.0)
    bridge_scaled = np.clip(bridge / bridge_scale_denom, 0.0, 1.0)
    right_scaled = np.clip(right_dist / right_scale_denom, 0.0, 1.6)
    same_scaled = np.clip(same_right / same_scale_denom, 0.0, 1.0)
    planarity_distance_score = np.clip(planarity, 0.0, None) * right_scaled
    planarity_distance_sq_score = np.clip(planarity, 0.0, None) * np.clip(right_scaled, 0.0, None) ** 2
    far_planarity_bridge_score = np.clip(planarity, 0.0, None) * bridge_scaled * right_scaled
    
    # Inner signed distance as K-means feature
    inner_signed = _numeric_array(df, "inner_spheroid_coarse_signed_dist", fill_value=0.0, dtype=np.float64)
    inner_abs_max = 1.0
    if np.any(fit_mask & np.isfinite(inner_signed)):
        inner_abs_max = max(float(np.nanmax(np.abs(inner_signed[fit_mask & np.isfinite(inner_signed)]))), 1e-6)
    inner_scaled = np.clip(inner_signed / inner_abs_max, -3.0, 3.0)

    def _sequential_kmeans_step(features, active_mask, n_clusters, weights, random_state):
        active_rows = np.flatnonzero(active_mask)
        if active_rows.size < max(40, n_clusters * 10):
            return None, None, 0.0
        local_scaler = StandardScaler()
        local_scaler.fit(features[active_rows])
        fit_local = active_rows
        if fit_local.size > 60_000:
            rng = np.random.default_rng(random_state)
            fit_local = np.sort(rng.choice(fit_local, size=60_000, replace=False))
        transformed_all = local_scaler.transform(features) * weights
        variant = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=30,
            max_iter=500,
        )
        variant.fit(transformed_all[fit_local])
        raw = variant.predict(transformed_all).astype(np.int32, copy=False)
        fit_labels = raw[fit_local]
        if np.unique(fit_labels).size > 1:
            metric_rows = fit_local
            if metric_rows.size > 10_000:
                rng = np.random.default_rng(random_state + 1000)
                metric_rows = np.sort(rng.choice(metric_rows, size=10_000, replace=False))
            try:
                quality = float(silhouette_score(transformed_all[metric_rows], raw[metric_rows]))
            except ValueError:
                quality = 0.0
        else:
            quality = 0.0
        centers_scaled = np.divide(
            variant.cluster_centers_,
            weights,
            out=np.zeros_like(variant.cluster_centers_),
            where=weights > 0,
        )
        return raw, local_scaler.inverse_transform(centers_scaled), quality

    labels_seq = np.full(len(df), 4, dtype=np.int32)
    seq_active = fit_mask.copy()
    SURFACE_MERGE_RIGHT_MARGIN = 0.18
    
    # Step 1: surface (epithelium)
    step1_features = np.column_stack([right_scaled, surface_score, bridge_scaled, same_scaled, inner_scaled])
    step1_raw, step1_centers, _ = _sequential_kmeans_step(
        step1_features, seq_active, 3,
        np.array([1.65, 1.0, 0.85, 0.75, 1.2], dtype=np.float64), 51,
    )
    if step1_raw is not None:
        c0 = step1_centers[:, 0]
        surface_comps = np.flatnonzero(c0 <= float(np.min(c0)) + SURFACE_MERGE_RIGHT_MARGIN)
        step1_mask = seq_active & np.isin(step1_raw, surface_comps)
        labels_seq[step1_mask] = 0
        seq_active &= ~step1_mask

    # Step 2: stroma and endothelium split
    step2_features = np.column_stack([right_scaled, planarity_distance_score, bridge_scaled, same_scaled, inner_scaled])
    step2_raw, step2_centers, _ = _sequential_kmeans_step(
        step2_features, seq_active, 3,
        np.array([1.75, 2.45, 1.30, 1.30, 1.5], dtype=np.float64), 52,
    )
    step2_ok = False
    if step2_raw is not None:
        step2_surface_comp = int(np.argmin(step2_centers[:, 0]))
        step2_mask = seq_active & (step2_raw == step2_surface_comp)
        step2_min_size = max(40, len(df) // 2000)
        step2_ok = np.count_nonzero(step2_mask) >= step2_min_size
        if step2_ok:
            labels_seq[step2_mask] = 1
            seq_active &= ~step2_mask

    # Step 3: far garbage among remaining
    step3_features = np.column_stack([
        right_scaled, planarity_distance_score, planarity_distance_sq_score,
        far_planarity_bridge_score, bridge_scaled, inner_scaled,
    ])
    step3_raw, step3_centers, step3_quality = _sequential_kmeans_step(
        step3_features, seq_active, 2,
        np.array([1.05, 2.20, 1.20, 1.85, 1.35, 1.5], dtype=np.float64), 53,
    )
    if step2_ok and step3_raw is not None and np.any(seq_active):
        step3_order = np.argsort(step3_centers[:, 0])
        far_comp = int(step3_order[1])
        active_pd = planarity_distance_score[seq_active]
        active_pd_sq = planarity_distance_sq_score[seq_active]
        pd_gate = float(np.quantile(active_pd, 0.56))
        pd_sq_gate = float(np.quantile(active_pd_sq, 0.54))
        far_is_real = (
            step3_quality >= 0.18
            and step3_centers[far_comp, 1] >= pd_gate
            and step3_centers[far_comp, 2] >= pd_sq_gate
            and np.count_nonzero(seq_active & (step3_raw == far_comp)) >= max(40, len(df) // 2000)
        )
        labels_seq[seq_active] = 2  # endothelium by default
        if far_is_real:
            far_chosen = (seq_active & (step3_raw == far_comp)
                         & (planarity_distance_score >= pd_gate)
                         & (planarity_distance_sq_score >= pd_sq_gate))
            labels_seq[far_chosen] = 3  # far garbage
    elif step2_ok:
        labels_seq[seq_active] = 2
    
    # Final: garbage mask overrides everything
    labels_seq[garbage_mask] = 4
    # Remaining active (unassigned after steps) = also garbage
    labels_seq[seq_active & (labels_seq == 4)] = 4
    
    # Remap: 0→0(epithelium=class1), 1→1(stroma=class2), 2→2(endothelium=class3), 3→3(garbage=class4), 4→3(garbage)
    remap = np.array([0, 1, 2, 3, 3], dtype=np.int32)
    labels_seq = remap[labels_seq]
    
    if use_class3_refine:
        # ============================================================
        # Refinement 1: Class 3 (endothelium) — outlier removal + az flood-fill
        # ============================================================
        from scipy.interpolate import RegularGridInterpolator
        coords_3d = df[['centroid_z', 'centroid_y', 'centroid_x']].to_numpy(dtype=np.float64)
        lat_v = df['latitude_deg'].to_numpy(dtype=np.float64) if 'latitude_deg' in df.columns else None
        az_v = df['azimuth_rad'].to_numpy(dtype=np.float64) if 'azimuth_rad' in df.columns else None
        
        if lat_v is not None and az_v is not None:
            lat_v = lat_v.copy()
            az_v = az_v.copy()
            n_lat3, n_az3 = 8, 12
            lat_b3 = np.linspace(0, 90, n_lat3 + 1)
            az_b3 = np.linspace(0, 2*np.pi, n_az3 + 1)
            
            # Step A: remove outliers (+/-50 from bin median)
            far3 = labels_seq == 2
            for li in range(n_lat3):
                lm = (lat_v >= lat_b3[li]) & (lat_v < lat_b3[li+1])
                for ai in range(n_az3):
                    am = (az_v >= az_b3[ai]) & (az_v < az_b3[ai+1])
                    bm = far3 & lm & am
                    if bm.sum() < 3:
                        continue
                    r = right_dist[bm]
                    med = float(np.median(r))
                    idx = np.flatnonzero(bm)
                    below = r < med - 50.0
                    above = r > med + 50.0
                    if below.sum() > 0:
                        labels_seq[idx[below]] = 1
                        far3[idx[below]] = False
                    if above.sum() > 0:
                        labels_seq[idx[above]] = 3
                        far3[idx[above]] = False
            
            # Step B: find clean bins (75% points within +/-20 of median)
            stats3 = {}
            for li in range(n_lat3):
                lm = (lat_v >= lat_b3[li]) & (lat_v < lat_b3[li+1])
                for ai in range(n_az3):
                    am = (az_v >= az_b3[ai]) & (az_v < az_b3[ai+1])
                    bm = far3 & lm & am
                    if bm.sum() < 3:
                        continue
                    r = right_dist[bm]
                    med = float(np.median(r))
                    frac = float(np.mean(np.abs(r - med) <= 20.0))
                    stats3[(li, ai)] = {'q50': med}
                    if frac >= 0.75:
                        stats3[(li, ai)]['clean'] = True
                        idx = np.flatnonzero(bm)
                        below = r < med - 20.0
                        above = r > med + 20.0
                        if below.sum() > 0:
                            labels_seq[idx[below]] = 1
                            far3[idx[below]] = False
                        if above.sum() > 0:
                            labels_seq[idx[above]] = 3
                            far3[idx[above]] = False
            
            # Step C: check az-neighbor median conflict (>40 diff)
            clean3 = {k for k, v in stats3.items() if v.get('clean')}
            for li in range(n_lat3):
                for ai in range(n_az3):
                    if (li, ai) not in clean3:
                        continue
                    q = stats3[(li, ai)]['q50']
                    for dai in [-1, 1]:
                        nai = (ai + dai) % n_az3
                        if (li, nai) not in clean3:
                            continue
                        if abs(q - stats3[(li, nai)]['q50']) > 40.0:
                            ai_agree = nai_agree = 0
                            for td in [-1, 1]:
                                ta = (ai + td) % n_az3
                                if ta != nai and (li, ta) in clean3:
                                    if abs(q - stats3[(li, ta)]['q50']) <= 40:
                                        ai_agree += 1
                                tna = (nai + td) % n_az3
                                if tna != ai and (li, tna) in clean3:
                                    if abs(stats3[(li, nai)]['q50'] - stats3[(li, tna)]['q50']) <= 40:
                                        nai_agree += 1
                            if ai_agree < nai_agree:
                                clean3.discard((li, ai))
                            elif nai_agree < ai_agree:
                                clean3.discard((li, nai))
            
            # Step D: 1 az flood-fill for noisy bins
            for li in range(n_lat3):
                for ai in range(n_az3):
                    if (li, ai) in clean3:
                        continue
                    if (li, ai) not in stats3:
                        continue
                    refs = []
                    for dai in [-1, 1]:
                        nai = (ai + dai) % n_az3
                        if (li, nai) in clean3:
                            refs.append(stats3[(li, nai)]['q50'])
                    if not refs:
                        continue
                    ref = float(np.median(refs))
                    am = (az_v >= az_b3[ai]) & (az_v < az_b3[ai+1])
                    bm = far3 & (lat_v >= lat_b3[li]) & (lat_v < lat_b3[li+1]) & am
                    if bm.sum() < 3:
                        continue
                    r = right_dist[bm]
                    idx = np.flatnonzero(bm)
                    below = r < ref - 20.0
                    above = r > ref + 20.0
                    if below.sum() > 0:
                        labels_seq[idx[below]] = 1
                        far3[idx[below]] = False
                    if above.sum() > 0:
                        labels_seq[idx[above]] = 3
                        far3[idx[above]] = False
            
            # ============================================================
            # Refinement 2: Class 1 (epithelium) — per-bin top 10% RD check
            # ============================================================
            from scipy.spatial import cKDTree
            cls1_mask = labels_seq == 0
            if cls1_mask.sum() >= 100:
                cls1_coords = coords_3d[cls1_mask]
                cls1_rd = right_dist[cls1_mask]
                cls1_lat = lat_v[cls1_mask]
                cls1_az = az_v[cls1_mask]
                cls1_global = np.flatnonzero(cls1_mask)
                tree = cKDTree(cls1_coords)
                
                for li in range(n_lat3):
                    lm = (cls1_lat >= lat_b3[li]) & (cls1_lat < lat_b3[li+1])
                    for ai in range(n_az3):
                        am = (cls1_az >= az_b3[ai]) & (cls1_az < az_b3[ai+1])
                        bm = lm & am
                        if bm.sum() < 10:
                            continue
                        local_order = np.argsort(cls1_rd[bm])[::-1]
                        local_idx = np.flatnonzero(bm)
                        
                        batch_start = 0
                        while batch_start < len(local_order):
                            be = min(batch_start + max(1, int(len(local_order) * 0.10)), len(local_order))
                            kept = False
                            for pos in local_order[batch_start:be]:
                                gp = cls1_global[local_idx[pos]]
                                pt_rd = cls1_rd[local_idx[pos]]
                                nbrs = tree.query_ball_point(cls1_coords[local_idx[pos]], r=50.0)
                                n_match = sum(1 for nb in nbrs if nb != local_idx[pos] and abs(cls1_rd[nb] - pt_rd) <= 5.0)
                                if n_match < 10:
                                    labels_seq[gp] = 1
                                else:
                                    kept = True
                            if kept:
                                break
                            batch_start = be
    
    df["planarity_distance_score"] = planarity_distance_score
    df["planarity_distance_sq_score"] = planarity_distance_sq_score
    df["far_planarity_bridge_score"] = far_planarity_bridge_score
    df["garbage"] = (labels_seq == 3).astype(np.int32, copy=False)
    df["slice_id"] = labels_seq.astype(np.int32, copy=False)
    df["slice_id_sequential_kmeans_surface_planarity"] = labels_seq.astype(np.int32, copy=False)
    df["class"] = (labels_seq + 1).astype(np.int32, copy=False)
    return df


def run_hemisphere_sector_clustering(df, merge_stroma=False):
    """Run hemisphere sector clustering.

    Parameters
    ----------
    df : DataFrame with hemisphere features
    merge_stroma : bool — if True, merge stroma (class 2) and endothelium (class 3) into stroma (class 2)
    """
    df = df.copy()
    required = {
        "centroid_z",
        "centroid_y",
        "centroid_x",
        "distance_to_right_surface",
        "surface_bridge_score_R260",
        "planarity_R100",
        "neighbors_same_right_dist_R400",
        "hemisphere_radius_frac",
        "hemisphere_depth_percentile",
        "hemisphere_depth_confidence",
        "hemisphere_depth_norm",
        "hemisphere_surface_score",
        "hemisphere_depth_q98",
        "far_surface_planar_component_extent_R180",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            "Missing high-volume hemisphere features: "
            + ", ".join(missing)
            + ". Recompute features with run_centroid_pipeline.py."
        )

    df = _run_hemisphere_feature_clustering(df, use_class3_refine=(not merge_stroma))
    if merge_stroma and 'class' in df.columns:
        # Merge endothelium → stroma 
        df.loc[df['class'] == 3, 'class'] = 2
        # Update garbage flag: only class 4 is garbage
        df['garbage'] = (df['class'] == 4).astype(np.int32, copy=False)
    return df


# MARK: CLI entry point
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python 3-Clusterization.py features.csv output_dir")
        sys.exit(0)

    features_path = sys.argv[1]
    output_dir = Path(sys.argv[2])

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(features_path)
    df = run_hemisphere_sector_clustering(df)

    out_csv = output_dir / "clusters.csv"
    df.to_csv(out_csv, index=False)
