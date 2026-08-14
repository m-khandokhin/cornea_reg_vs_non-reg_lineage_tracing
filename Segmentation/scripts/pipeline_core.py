"""Core 3D nuclei segmentation logic (config-driven)."""
import ctypes

import gc
import hashlib
import json
import os
import shutil
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import cupy as cp
import cupyx.scipy.ndimage as ndi_cp
import numpy as np
import scipy.ndimage as ndi_cpu
from skimage.feature import peak_local_max
from skimage.morphology import reconstruction
from skimage.segmentation import relabel_sequential, watershed

DEFAULT_CONFIG: Dict[str, Any] = {
    # Density-adaptive segmentation
    "DENSITY_ADAPTIVE_ENABLED": False,
    "DENSITY_BLUR_SIGMA": 20.0,
    "DENSITY_DOWNSAMPLE": 8,
    "DENSITY_APPLY_CLAHE": True,
    "DENSITY_THRESHOLD_FACTOR": 0.3,
    "DENSITY_FG_BLUR_SIGMA": 100.0,
    # Dense-region overrides (None = use base params)
    "DENSE_PEAK_PROMINENCE": None,
    "DENSE_PEAK_MIN_DISTANCE": None,
    "DENSE_PEAK_FINAL_MIN_VOLUME": None,
    "DENSE_POST_FILTER_MIN_VOLUME": None,
    # Sparse-region overrides (None = use base params)
    "SPARSE_PEAK_PROMINENCE": None,
    "SPARSE_PEAK_MIN_DISTANCE": None,
    "SPARSE_PEAK_FINAL_MIN_VOLUME": None,
    "SPARSE_POST_FILTER_MIN_VOLUME": None,

    "MASK_BG_SUBTRACTION_SIGMA": 10.0,
    "BG_SUBTRACTION_SIGMA": 5.0,
    "UNSHARP_WEIGHT": 1.1,
    "APPLY_GAUSSIAN_BLUR": False,
    "GAUSSIAN_BLUR_SIGMA": 1.0,
    "APPLY_MEDIAN_FILTER": False,
    "MEDIAN_FILTER_SIZE": 3,
    "APPLY_LOG_TRANSFORM": True,
    "APPLY_SQRT_TRANSFORM": False,
    "APPLY_WATERSHED": True,
    "PEAK_FOOTPRINT_SIZE": 4,
    "PEAK_PROMINENCE": 0.1,
    "APPLY_PEAK_GAUSSIAN_BLUR": True,
    "PEAK_GAUSSIAN_BLUR_SIGMA": 1.0,
    "USE_MARKER_FALLBACK": False,
    "MIN_NUCLEUS_VOLUME": 50,
    "EXPECTED_NUCLEUS_VOLUME_MIN": 500,
    "EXPECTED_NUCLEUS_VOLUME_MAX": 15000,
    "POST_FILTER_MIN_VOLUME": 200,
    "POST_FILTER_MAX_VOLUME": 0,
    "MARKER_MODE": "per_object",  # per_object | global
    "MARKER_METHOD": "hmax",  # hmax | edt
    "MARKER_EDT_SMOOTH_SIGMA": None,  # isotropic sigma (float) or [z,y,x]; smooths EDT before peaks
    "MARKER_MAX_PER_OBJECT": None,  # keep top-N EDT/intensity peaks per unit CC (1 reduces splits)
    "SQRT_MASK_CLOSE_RADIUS": 0,  # isotropic binary closing radius on sqrt mask (0=off)
    "ADAPTIVE_SQRT_THRESHOLD": False,
    "SQRT_THRESHOLD_FACTORS": [0.85, 1.0, 1.15],  # multipliers on Otsu sqrt threshold
    "SQRT_PERSISTENCE_MIN_LEVELS": 2,  # voxel must appear in at least N factor masks
    "SQRT_PERSISTENCE_MIN_VOLUME": 15,  # drop tiny CCs from persistence seed mask
    "ADAPTIVE_BASE_THRESHOLD": False,
    "BASE_UNSHARP_WEIGHT_FACTORS": [0.85, 1.0, 1.15],  # bg subtraction strength (higher = stricter)
    "BASE_PERSISTENCE_MIN_LEVELS": 2,
    "BASE_PERSISTENCE_MIN_VOLUME": 15,
    "MARKER_UNIT": "sqrt",  # sqrt | region — CC used for per-object marker search
    "REGION_MASK_CLOSE_RADIUS": 0,  # closing on base_mask before region CCs (1–2 typical)
    "REGION_MASK_FILL_HOLES": False,
    "USE_SQRT_SEED": True,  # peak search constrained to sqrt_mask within each unit CC
    "WATERSHED_MASK": "base",  # base | region — foreground mask for watershed
    "MERGE_WEAK_BOUNDARIES": False,
    "MERGE_MAX_COMBINED_VOLUME": 12000,
    "MERGE_MAX_SINGLE_VOLUME": 6000,
    "MERGE_SMALL_FRAGMENTS": True,
    "MERGE_SMALL_FRAGMENT_MAX_VOLUME": 50,
    "MERGE_SMALL_FRAGMENT_MAX_ROUNDS": 16,
    "MERGE_RAG_ONE_PASS": True,
    "MERGE_DENSITY_ADAPTIVE": False,
    "MERGE_DENSITY_BLOCK": 128,
    "MERGE_DENSITY_MIN_LABEL_VOLUME": 200,
    "MERGE_DENSITY_HIGH": 15,
    "MERGE_DENSITY_LARGE_TOUCH_HITS": 4,
    "WATERSHED_TOPOGRAPHY": "intensity",  # intensity | distance
    "MAX_WORKERS": None,
    "SEGMENTATION_MODE": "watershed",  # watershed | multi_mask_ladder
    "BASE_BLUR_SIGMAS": [20, 12, 8, 4, 2],
    "SQRT_BLUR_SIGMAS": [12, 8, 6, 4, 2],
    "MULTI_MASK_MIN_WIDE_LEVELS": 2,
    "MULTI_MASK_MIN_SQRT_LEVELS": 2,
    "MULTI_MASK_MIN_CC_OVERLAP": 0.25,
    "MULTI_MASK_PEAK_SPLIT": True,
    "MULTI_MASK_PEAK_SPLIT_SEED": True,
    "MULTI_MASK_PEAK_SPLIT_FINAL": True,
    "MULTI_MASK_PEAK_PROMINENCE": 0.08,
    "MULTI_MASK_PEAK_MIN_DISTANCE": None,
    "MULTI_MASK_PEAK_MIN_SPLIT_VOLUME": None,
    "MULTI_MASK_PEAK_FINAL_MIN_VOLUME": None,
    "MULTI_MASK_PEAK_INTENSITY": "original",
    "MULTI_MASK_SPLIT_VALIDATE": True,
    "MULTI_MASK_SPLIT_VALIDATE_MIN_SUB_VOLUME": None,
    "MULTI_MASK_SPLIT_VALIDATE_REFERENCE_VOLUME": None,
    "MULTI_MASK_SPLIT_VALIDATE_MIN_PARENT_VOLUME": None,
    "MULTI_MASK_SPLIT_VALIDATE_HALVED_MAX_RATIO": 1.3,
    "PRODUCTION_CHUNKED": None,
    "PRODUCTION_GPU_CHUNK_SIZE": 512,
    "PRODUCTION_GPU_CHUNK_BYTES": 3 * 1024 ** 3,
    "PRODUCTION_GPU_CHUNK_OVERLAP": None,
    "PRODUCTION_GPU_MAX_VOXELS": 256 ** 3,
    "PRODUCTION_OTSU_SAMPLE_STRIDE": [1, 2, 2],
    "PRODUCTION_OTSU_DOWNSAMPLE": None,
    "PRODUCTION_GPU_XY_TILE": None,
    "PRODUCTION_GPU_XY_TILE_SIZE": 2048,
    # Egor adaptive threshold mode
    "ADAPTIVE_THR_BLOCK_SIZE": 61,
    "ADAPTIVE_THR_C": 16,
    "ADAPTIVE_THR_USE_GAUSSIAN": True,
    "ADAPTIVE_THR_CLAHE": True,
    "ADAPTIVE_THR_CLAHE_CLIP": 2.0,
    "ADAPTIVE_THR_CLAHE_TILE": 15,
    "ADAPTIVE_THR_SQRT": True,
    "ADAPTIVE_THR_ROLLING_BALL": True,
    "ADAPTIVE_THR_ROLLING_BALL_RADIUS": 30,
    "ADAPTIVE_THR_SHADING_CORRECTION": True,
    "ADAPTIVE_THR_SHADING_SIGMA": 60.0,
    "ADAPTIVE_THR_SHADING_STRENGTH": 0.6,
    "ADAPTIVE_THR_BRIGHT_FLOOR": True,
    "ADAPTIVE_THR_BRIGHT_FLOOR_FRAC": 0.70,
    # Local Otsu threshold (per-block instead of global)
    "LOCAL_OTSU_ENABLED": False,
    "LOCAL_OTSU_BLOCK_SIZE": 64,
    "LOCAL_OTSU_INTERP": "nearest",
    "PRODUCTION_GPU_CUBE": None,
    "PRODUCTION_GPU_CUBE_SIZE": 512,
    "PRODUCTION_ANALYSIS_CUBE": None,
    "PRODUCTION_ANALYSIS_CUBE_SIZE": None,
    "PRODUCTION_SKIP_EMPTY_GPU_USE_LOAD": None,
    "PRODUCTION_SKIP_EMPTY_GPU_FOREGROUND_BLUR": True,
    "PRODUCTION_SKIP_EMPTY_GPU_FOREGROUND_SIGMA": 20.0,
    "PRODUCTION_GPU_WORKERS": 1,
    "PRODUCTION_GPU_PREFETCH_WORKERS": 8,
    "PRODUCTION_GPU_PREFETCH_DEPTH": 3,
    "PRODUCTION_GPU_PEAK_ARRAYS": 3,
    "PRODUCTION_GPU_FREE_EACH_JOB": False,
    "PRODUCTION_PIN_INPUT_RAM": True,
    "PRODUCTION_PARALLEL_MASK_BUILD": False,
    "PRODUCTION_MASK_BACKEND": "gpu",  # gpu | cpu | cv2 | cpp
    "PRODUCTION_LADDER_BITMASK": True,
    "PRODUCTION_SKIP_REF_INTENSITY": True,
    "PRODUCTION_PARALLEL_PEAK_SPLIT": True,
    "PRODUCTION_FAST_PEAK_SPLIT": True,
    "PRODUCTION_LADDER_HITS_CHUNK_Z": 64,
    "PRODUCTION_PARALLEL_ANALYSIS": True,
    "PRODUCTION_LABEL_CHUNK_Z": 128,
    "PRODUCTION_LABEL_BACKEND": "auto",  # auto | cc3d | scipy | 2d_merge | 2d_merge_c
    "PRODUCTION_CC3D_THREADS": None,
    "PRODUCTION_CC3D_CROP_SEED": True,
    "PRODUCTION_CC3D_KEEP_CROP_LABELS": True,
    "PRODUCTION_DEFER_LABEL_EMBED": True,
    "PRODUCTION_CC3D_USE_FG_BBOX": True,
    "PRODUCTION_VOXEL_SEED_FG_FILTER": True,
    "PRODUCTION_PEAK_SPLIT_PROCESS_POOL": True,
    "PRODUCTION_PEAK_SPLIT_FAST_PREFILTER": True,
    "PRODUCTION_PIN_ANALYSIS_RAM": True,
    "PRODUCTION_USE_NUMBA": True,
    "PRODUCTION_NUMBA_THREADS": None,
    "PRODUCTION_STATS_BITMASK_VOXEL_COUNTS": False,
    "PRODUCTION_SIGNAL_BBOX": True,
    "PRODUCTION_SIGNAL_BBOX_THRESHOLD": 10,
    "PRODUCTION_SIGNAL_BBOX_DOWNSAMPLE": 8,
    "PRODUCTION_SIGNAL_BBOX_PAD": None,
    "PRODUCTION_APPLY_CLAHE": False,
    "PRODUCTION_CLAHE_CLIP_LIMIT": 1.5,
    "PRODUCTION_CLAHE_TILE_GRID": [8, 8],
    "PRODUCTION_CLAHE_BACKEND": "auto",
    "PRODUCTION_CLAHE_WORKERS": None,
    "PRODUCTION_SKIP_EMPTY_GPU_JOBS": True,
    "PRODUCTION_SKIP_EMPTY_GPU_THRESHOLD": 10,
    "PRODUCTION_SKIP_EMPTY_GPU_DOWNSAMPLE": 8,
    "PRODUCTION_SAVE_LABEL_CHUNK_Z": 256,
    "PRODUCTION_SAVE_LABEL_WORKERS": None,
    "PRODUCTION_MASK_CACHE_DIR": None,
    "PRODUCTION_SAVE_MASK_CACHE": False,
    "PRODUCTION_LOAD_MASK_CACHE": True,
    "PRODUCTION_SAVE_ANALYSIS_CACHE": False,
    "PRODUCTION_LOAD_ANALYSIS_CACHE": True,
    "PRODUCTION_RESUME_ANALYSIS_STAGE": None,
    "PRODUCTION_MINIMAL_RETENTION": True,
    "PRODUCTION_DOWNSAMPLE": 1,
    "PRODUCTION_USE_MEMMAP": False,
    "PRODUCTION_CUPY_MEM_LIMIT_GB": 42,
}


@dataclass
class SegmentationResult:
    """Minimal segmentation result — only labels + metadata.
    All intermediate arrays are freed inside run_segmentation."""
    labels: np.ndarray
    diagnostic: Dict[str, Any] = field(default_factory=dict)
    timing: Dict[str, float] = field(default_factory=dict)


def merge_config(user_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = DEFAULT_CONFIG.copy()
    if user_config:
        cfg.update(user_config)
    return cfg


def compute_density_map(volume, config):
    """Compute a coarse continuous density map [0, 1] + foreground mask.

    Pipeline
    --------
    1. ``_build_skip_foreground_mask()`` — blur σ=20 + threshold=10 + dilation → FG mask
    2. Downsample volume → light Gaussian blur (``DENSITY_BLUR_SIGMA``, default 20)
    3. Normalise blurred values to [0, 1] **only inside foreground**
    4. Outside foreground → density = 0.0

    Returns
    -------
    density_map : np.ndarray, float32, shape ``(Z//s, Y//s, X//s)``
        Continuous density score in [0, 1] where
        0.0 = empty / very sparse, 1.0 = maximum density.
    fg_mask : np.ndarray, bool, same shape
        Foreground tissue mask (``True`` = tissue region).
    """
    if not config.get("DENSITY_ADAPTIVE_ENABLED", False):
        return None, None

    stride = int(config.get("DENSITY_DOWNSAMPLE", 8))
    blur_sigma = float(config.get("DENSITY_BLUR_SIGMA", 20.0))

    # ---- Foreground mask via _build_skip_foreground_mask (blur + threshold + dilation) ----
    fg_mask, fg_down = _build_skip_foreground_mask(volume, config, log_fn=None)

    # ---- Light blur for density grading (on GPU, downsampled) ----
    vol_ds = volume[::stride, ::stride, ::stride].astype(np.float32, copy=False)
    img = cp.asarray(vol_ds, dtype=cp.float32)
    blurred = ndi_cp.gaussian_filter(img, sigma=max(1.0, blur_sigma / stride), axes=[1, 2])
    blurred_cpu = cp.asnumpy(blurred)
    del img, blurred
    _free_gpu_pool()

    # ---- Continuous density: normalise [0, 1] inside foreground only ----
    density = np.zeros_like(blurred_cpu, dtype=np.float32)
    if fg_mask.any():
        fg_vals = blurred_cpu[fg_mask]
        vmin, vmax = float(fg_vals.min()), float(fg_vals.max())
        if vmax > vmin:
            density[fg_mask] = (blurred_cpu[fg_mask] - vmin) / (vmax - vmin)
        else:
            density[fg_mask] = 0.5
    # Outside foreground stays 0.0

    return density, fg_mask


DENSITY_PARAM_KEYS = {
    "prominence": "PEAK_PROMINENCE",
    "min_distance": "PEAK_MIN_DISTANCE",
    "final_min_volume": "PEAK_FINAL_MIN_VOLUME",
    "post_filter_min_volume": "POST_FILTER_MIN_VOLUME",
}


def get_peak_params_for_region(region, config, base_params=None):
    """Return a peak-params dict with density-region overrides applied.

    Parameters
    ----------
    region : str
        ``"dense"`` or ``"sparse"``.
    config : dict
        Full pipeline config.
    base_params : dict or None
        Output of ``nucleus_peak_params(config)`` — used for fallback values.

    Returns
    -------
    dict with keys ``prominence``, ``min_distance``, ``final_min_volume``,
    ``post_filter_min_volume``, ``vol_min``, ``vol_max``, ``max_peaks_cap``.
    """
    base = dict(base_params) if base_params else nucleus_peak_params(config)
    prefix = f"{region.upper()}_"
    overrides = {
        "prominence": prefix + "PEAK_PROMINENCE",
        "min_distance": prefix + "PEAK_MIN_DISTANCE",
        "final_min_volume": prefix + "PEAK_FINAL_MIN_VOLUME",
        "post_filter_min_volume": prefix + "POST_FILTER_MIN_VOLUME",
    }
    for key, cfg_key in overrides.items():
        val = config.get(cfg_key)
        if val is not None:
            if key == "prominence":
                base["prominence"] = float(val)
            elif key == "min_distance":
                base["min_distance"] = max(2, int(val))
            elif key == "final_min_volume":
                base["final_min_volume"] = int(val)
            elif key == "post_filter_min_volume":
                base["post_filter_min_volume"] = int(val)
    return base


def density_score_at(centroid_zyx, density_map, stride=8):
    """Look up the continuous density score [0, 1] at an object centroid.

    Parameters
    ----------
    centroid_zyx : tuple of int
        (Z, Y, X) centroid in full-resolution coordinates.
    density_map : np.ndarray, float32
        Coarse density map at ``(Z//stride, Y//stride, X//stride)``.
    stride : int
        Downsample factor.

    Returns
    -------
    float : density score in [0, 1].  Returns 0.0 if outside the map.
    """
    if density_map is None:
        return 0.0
    cz, cy, cx = centroid_zyx
    dz, dy, dx = cz // stride, cy // stride, cx // stride
    shape = density_map.shape
    if not (0 <= dz < shape[0] and 0 <= dy < shape[1] and 0 <= dx < shape[2]):
        return 0.0
    return float(density_map[dz, dy, dx])


def density_adjusted_params(centroid_zyx, density_mask, config, stride=8):
    """DEPRECATED: use ``density_score_at`` + ``interpolate_peak_params``.

    Kept for backward compatibility with binary density masks.
    """
    # Delegate to new continuous path
    score = density_score_at(centroid_zyx, density_mask, stride)
    return get_peak_params_for_region(
        "dense" if score > 0.5 else "sparse", config
    )


def interpolate_peak_params(density_score, config, base_params=None):
    """Interpolate peak-split parameters continuously from density score.

    For each parameter, the value smoothly transitions between the
    ``SPARSE_*`` and ``DENSE_*`` extremes based on ``density_score``:

        value(v) = sparse_val + (dense_val - sparse_val) × v

    where ``v = density_score``.

    Parameters
    ----------
    density_score : float
        Continuous density in [0, 1] (0 = sparse, 1 = dense).
    config : dict
    base_params : dict or None
        Baseline params from ``nucleus_peak_params()``.

    Returns
    -------
    dict with keys ``prominence``, ``min_distance``, ``final_min_volume``,
    ``post_filter_min_volume``, ``vol_min``, ``vol_max``, ``max_peaks_cap``.
    """
    base = dict(base_params) if base_params else nucleus_peak_params(config)

    def _interp(sparse_val, dense_val, score):
        return sparse_val + (dense_val - sparse_val) * score

    # Importance / min_distance
    sparse_prom = config.get("SPARSE_PEAK_PROMINENCE")
    dense_prom = config.get("DENSE_PEAK_PROMINENCE")
    base_prom = base.get("prominence", 0.3)
    if sparse_prom is not None and dense_prom is not None:
        base["prominence"] = _interp(float(sparse_prom), float(dense_prom), density_score)
    elif dense_prom is not None:
        base["prominence"] = _interp(base_prom, float(dense_prom), density_score)

    sparse_md = config.get("SPARSE_PEAK_MIN_DISTANCE")
    dense_md = config.get("DENSE_PEAK_MIN_DISTANCE")
    base_md = base.get("min_distance", 10)
    if sparse_md is not None and dense_md is not None:
        base["min_distance"] = max(2, int(round(_interp(float(sparse_md), float(dense_md), density_score))))
    elif dense_md is not None:
        base["min_distance"] = max(2, int(round(_interp(float(base_md), float(dense_md), density_score))))

    # Final min volume
    sparse_fmv = config.get("SPARSE_PEAK_FINAL_MIN_VOLUME")
    dense_fmv = config.get("DENSE_PEAK_FINAL_MIN_VOLUME")
    base_fmv = base.get("final_min_volume", 500)
    if sparse_fmv is not None and dense_fmv is not None:
        base["final_min_volume"] = int(round(_interp(float(sparse_fmv), float(dense_fmv), density_score)))
    elif dense_fmv is not None:
        base["final_min_volume"] = int(round(_interp(float(base_fmv), float(dense_fmv), density_score)))

    return base


def otsu_threshold_gpu(img):
    hist = cp.histogram(img, bins=256, range=(float(img.min()), float(img.max())))[0]
    hist = hist / hist.sum()
    bin_centers = cp.linspace(float(img.min()), float(img.max()), 256)
    w0 = cp.cumsum(hist)
    w1 = 1.0 - w0
    mean0 = cp.cumsum(hist * bin_centers) / (w0 + 1e-10)
    mean1 = (cp.cumsum((hist * bin_centers)[::-1])[::-1]) / (w1 + 1e-10)
    variance = w0 * w1 * (mean0 - mean1) ** 2
    return bin_centers[cp.argmax(variance)]


def filter_labels_by_volume(labels, min_volume=0, max_volume=0, config=None):
    """Keep labels whose voxel count is within [min_volume, max_volume]."""
    min_volume = int(min_volume or 0)
    max_volume = int(max_volume or 0)
    if min_volume <= 0 and max_volume <= 0:
        return labels
    labels = labels.astype(np.int32, copy=False)
    max_id = int(labels.max())
    if config and labels.ndim == 3 and labels.size > 256**3:
        sizes = _bincount_labels_parallel(labels, max_id + 1, config)
    else:
        sizes = np.bincount(labels.ravel(), minlength=max_id + 1)
    keep = np.ones(len(sizes), dtype=bool)
    keep[0] = True
    if min_volume > 0:
        keep &= sizes >= min_volume
    if max_volume > 0:
        keep &= sizes <= max_volume
    if not keep[1:].all():
        remap = np.zeros(len(keep), dtype=np.int32)
        kept_ids = np.flatnonzero(keep)
        remap[kept_ids] = np.arange(len(kept_ids), dtype=np.int32)
        if config and labels.ndim == 3 and labels.size > 256**3:
            _remap_labels_inplace_parallel(labels, remap, config)
        else:
            labels[:] = remap[labels]
    return labels


def filter_small_labels(labels, min_volume, config=None):
    return filter_labels_by_volume(labels, min_volume=min_volume, config=config)


def expected_nucleus_volume_range(config):
    """Typical nucleus size (voxels) used to adjust analysis strictness, not hard cutoffs."""
    vol_min = int(config.get("EXPECTED_NUCLEUS_VOLUME_MIN") or 500)
    vol_max = int(config.get("EXPECTED_NUCLEUS_VOLUME_MAX") or 15000)
    return vol_min, vol_max


def post_filter_min_volume(config):
    """Remove only obvious noise artifacts after segmentation."""
    return int(config.get("POST_FILTER_MIN_VOLUME") or config.get("MIN_NUCLEUS_VOLUME") or 50)


def post_filter_max_volume(config):
    """Drop labels larger than this voxel count (0 = disabled)."""
    return int(config.get("POST_FILTER_MAX_VOLUME") or 0)


def merge_small_fragment_max_volume(config):
    """Labels at or below this voxel count are merged into a neighbor."""
    return int(
        config.get("MERGE_SMALL_FRAGMENT_MAX_VOLUME")
        or config.get("MIN_NUCLEUS_VOLUME")
        or 50
    )


def merge_small_fragments_enabled(config):
    return bool(config.get("MERGE_SMALL_FRAGMENTS", True))


def merge_small_fragment_max_rounds(config):
    return max(1, int(config.get("MERGE_SMALL_FRAGMENT_MAX_ROUNDS") or 16))


def merge_density_adaptive_enabled(config):
    return bool(config.get("MERGE_DENSITY_ADAPTIVE", False))


def merge_density_block(config):
    raw = config.get("MERGE_DENSITY_BLOCK") or 128
    if isinstance(raw, (list, tuple)):
        return (max(8, int(raw[0])), max(8, int(raw[1])), max(8, int(raw[2])))
    b = max(8, int(raw))
    return (b, b, b)


def merge_density_min_label_volume(config):
    explicit = config.get("MERGE_DENSITY_MIN_LABEL_VOLUME")
    if explicit is not None:
        return max(1, int(explicit))
    return max(1, post_filter_min_volume(config) or 200)


def merge_density_high_threshold(config):
    return float(config.get("MERGE_DENSITY_HIGH") or 15)


def merge_density_large_touch_hits(config):
    return max(0, int(config.get("MERGE_DENSITY_LARGE_TOUCH_HITS") or 0))


def _build_merge_density_skip(counts, sum_z, sum_y, sum_x, volume_shape, config):
    """Per-label skip mask from coarse centroid density (O(n_labels), no extra volume pass)."""
    cfg = config or {}
    if not merge_density_adaptive_enabled(cfg):
        return None
    counts = np.asarray(counts, dtype=np.float64)
    max_id = int(counts.shape[0]) - 1
    if max_id <= 0:
        return None
    bz, by, bx = merge_density_block(cfg)
    z_total, y_total, x_total = (int(s) for s in volume_shape)
    gz = max(1, (z_total + bz - 1) // bz)
    gy = max(1, (y_total + by - 1) // by)
    gx = max(1, (x_total + bx - 1) // bx)
    grid = np.zeros((gz, gy, gx), dtype=np.int32)
    min_vol = float(merge_density_min_label_volume(cfg))
    high = merge_density_high_threshold(cfg)
    active = np.flatnonzero((counts[1:] >= min_vol) & (counts[1:] > 0)) + 1
    if active.size == 0:
        return np.zeros(max_id + 1, dtype=np.bool_)
    cz = (sum_z[active] / counts[active]).astype(np.int64, copy=False)
    cy = (sum_y[active] / counts[active]).astype(np.int64, copy=False)
    cx = (sum_x[active] / counts[active]).astype(np.int64, copy=False)
    iz = np.minimum(cz // bz, gz - 1)
    iy = np.minimum(cy // by, gy - 1)
    ix = np.minimum(cx // bx, gx - 1)
    np.add.at(grid, (iz, iy, ix), 1)
    label_density = np.zeros(max_id + 1, dtype=np.float32)
    all_ids = np.flatnonzero(counts[1:] > 0) + 1
    cz_all = (sum_z[all_ids] / counts[all_ids]).astype(np.int64, copy=False)
    cy_all = (sum_y[all_ids] / counts[all_ids]).astype(np.int64, copy=False)
    cx_all = (sum_x[all_ids] / counts[all_ids]).astype(np.int64, copy=False)
    iz_all = np.minimum(cz_all // bz, gz - 1)
    iy_all = np.minimum(cy_all // by, gy - 1)
    ix_all = np.minimum(cx_all // bx, gx - 1)
    label_density[all_ids] = grid[iz_all, iy_all, ix_all].astype(np.float32, copy=False)
    skip = np.zeros(max_id + 1, dtype=np.bool_)
    skip[all_ids] = label_density[all_ids] >= high
    return skip


def apply_post_filter(labels, config):
    """Apply min/max volume cutoffs after segmentation."""
    if config.get("TUNING_SKIP_POST_FILTER"):
        return labels
    return filter_labels_by_volume(
        labels,
        min_volume=post_filter_min_volume(config),
        max_volume=post_filter_max_volume(config),
        config=config,
    )


def volume_ladder_extra_levels(volumes, vol_min, vol_max, max_extra=2):
    """Extra ladder levels required when volume is outside the expected nucleus range."""
    volumes = np.asarray(volumes, dtype=np.float64)
    extra = np.zeros(len(volumes), dtype=np.int32)
    if vol_min > 0:
        small = volumes < vol_min
        if np.any(small):
            ratio = volumes[small] / vol_min
            extra[small] = np.where(ratio >= 0.5, 1, max_extra).astype(np.int32)
    if vol_max > 0:
        large = volumes > vol_max
        if np.any(large):
            ratio = vol_max / volumes[large]
            extra[large] = np.maximum(
                extra[large], np.where(ratio >= 0.5, 1, max_extra).astype(np.int32)
            )
    return extra


def _watershed_split_object(intensity, obj_mask, coords):
    if len(coords) < 2:
        return None
    markers = np.zeros(obj_mask.shape, dtype=np.int32)
    for i, (z, y, x) in enumerate(coords, start=1):
        markers[z, y, x] = i
    topography = -np.asarray(intensity, dtype=np.float32)
    topography[~obj_mask] = float(topography[obj_mask].min() - 1.0)
    return watershed(topography, markers, mask=obj_mask)


def _split_validate_reference_volume(config, peak_params):
    ref_vol = config.get("MULTI_MASK_SPLIT_VALIDATE_REFERENCE_VOLUME")
    if ref_vol is not None:
        return float(ref_vol)
    vol_min = peak_params["vol_min"]
    # Typical single nucleus (~1200–1500 vox), not midpoint to vol_max.
    return float(max(vol_min * 4, 1000))


def accept_peak_watershed_split(ws, obj_mask, obj_vol, n_peaks, config, peak_params):
    """Keep split unless a part is post-filter noise or a modest blob was halved in two."""
    if not config.get("MULTI_MASK_SPLIT_VALIDATE", True):
        return True

    sub_volumes = []
    for sub_id in range(1, int(ws.max()) + 1):
        sub_mask = obj_mask & (ws == sub_id)
        if sub_mask.any():
            sub_volumes.append(int(sub_mask.sum()))
    if len(sub_volumes) < 2:
        return False

    min_sub = config.get("MULTI_MASK_SPLIT_VALIDATE_MIN_SUB_VOLUME")
    if min_sub is None:
        min_sub = post_filter_min_volume(config)
    min_sub = int(min_sub)
    large_parts = sum(1 for volume in sub_volumes if volume >= min_sub)
    if large_parts < 2:
        return False

    ref_vol = _split_validate_reference_volume(config, peak_params)
    halved_max_ratio = float(config.get("MULTI_MASK_SPLIT_VALIDATE_HALVED_MAX_RATIO") or 1.3)
    if (
        len(sub_volumes) == 2
        and min(sub_volumes) >= 0.4 * obj_vol
        and obj_vol < halved_max_ratio * ref_vol
    ):
        return False

    return True


def split_parent_eligible_for_split(obj_vol, config, peak_params):
    """Skip peak split attempts on blobs too small to plausibly contain two nuclei."""
    if not config.get("MULTI_MASK_SPLIT_VALIDATE", True):
        return True
    vol_min = peak_params["vol_min"]
    min_parent = config.get("MULTI_MASK_SPLIT_VALIDATE_MIN_PARENT_VOLUME")
    if min_parent is None:
        min_parent = max(int(1.5 * vol_min), post_filter_min_volume(config))
    return obj_vol >= int(min_parent)


def nucleus_peak_params(config):
    """Peak-search settings derived from expected nucleus volume (voxels)."""
    vol_min, vol_max = expected_nucleus_volume_range(config)
    r_min = (3.0 * vol_min / (4.0 * np.pi)) ** (1.0 / 3.0)
    min_distance = max(2, int(round(2.0 * r_min)))
    peak_min_distance = config.get("MULTI_MASK_PEAK_MIN_DISTANCE")
    if peak_min_distance is not None:
        min_distance = max(2, int(peak_min_distance))
    max_peaks_cap = max(2, int(round(vol_max / max(vol_min, 1))))
    prominence = float(
        config.get("MULTI_MASK_PEAK_PROMINENCE", config.get("PEAK_PROMINENCE", 0.08))
    )
    return {
        "vol_min": vol_min,
        "vol_max": vol_max,
        "min_distance": min_distance,
        "max_peaks_cap": max_peaks_cap,
        "prominence": prominence,
    }


def prepare_peak_intensity(img_cpu, config):
    """Intensity map for peak search and split watershed (default: raw stack).

    Keeps native dtype (e.g. uint8) to avoid a full float32 copy on large stacks;
    per-object slices are promoted to float32 inside peak split.
    """
    mode = str(config.get("MULTI_MASK_PEAK_INTENSITY", "original")).lower()
    if mode != "original":
        raise ValueError(
            f"Unsupported MULTI_MASK_PEAK_INTENSITY={mode!r}; only 'original' is supported"
        )
    return np.asarray(img_cpu)


def _find_peaks_in_object(intensity, obj_mask, peak_mask, min_distance, prominence, max_peaks, config=None):
    if not obj_mask.any():
        return np.empty((0, 3), dtype=int)
    search_mask = obj_mask
    if peak_mask is not None:
        constrained = peak_mask & obj_mask
        if constrained.any():
            search_mask = constrained

    obj_intensity = np.asarray(intensity, dtype=np.float32)
    if config and config.get("PRODUCTION_PEAK_SPLIT_FAST_PREFILTER", True):
        if config.get("PRODUCTION_FAST_PEAK_SPLIT", True) and prominence > 0:
            vals = obj_intensity[obj_mask]
            if vals.size == 0:
                return np.empty((0, 3), dtype=int)
            h = float(vals.max()) * float(prominence)
            if _production_use_numba(config) and vals.size > 4096:
                above = _require_pipeline_numba().count_masked_above(
                    obj_intensity, obj_mask, h
                )
            else:
                above = int(np.count_nonzero(vals >= h))
            if above < 2:
                return np.empty((0, 3), dtype=int)
    peak_data = np.where(obj_mask, obj_intensity, 0)
    if config and config.get("PRODUCTION_FAST_PEAK_SPLIT", True):
        if prominence > 0:
            h = float(peak_data[obj_mask].max()) * prominence
            peak_data = np.where(peak_data >= h, peak_data, 0)
    else:
        peak_data = _peak_surface(peak_data, obj_mask, prominence)
    coords = peak_local_max(
        peak_data,
        min_distance=min_distance,
        labels=search_mask,
        threshold_abs=0,
    )
    if len(coords) == 0:
        return coords
    if max_peaks is not None and len(coords) > max_peaks:
        values = peak_data[coords[:, 0], coords[:, 1], coords[:, 2]]
        coords = coords[np.argsort(values)[-max_peaks:]]
    return coords


def _limit_blas_threads():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


_PEAK_MP_CTX = None


def _slice_to_tuple(slc):
    return tuple((int(s.start), int(s.stop)) for s in slc)


def _tuple_to_slice(parts):
    return tuple(slice(int(a), int(b)) for a, b in parts)


def _array_memmap_path(arr):
    filename = getattr(arr, "filename", None)
    if not filename:
        return None
    return os.path.abspath(filename)


def _peak_split_use_process_pool(config, labels, peak_intensity):
    if not (config or {}).get("PRODUCTION_PEAK_SPLIT_PROCESS_POOL", True):
        return False
    if config.get("PRODUCTION_PARALLEL_PEAK_SPLIT", True) is False:
        return False
    return _array_memmap_path(labels) is not None and _array_memmap_path(peak_intensity) is not None


def _peak_split_spill_dir(config):
    root = (config or {}).get("PRODUCTION_MASK_CACHE_DIR")
    if not root:
        root = (config or {}).get("PRODUCTION_PROJECT_ROOT")
    if not root:
        root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")
    path = os.path.join(root, "_peak_split_spill")
    os.makedirs(path, exist_ok=True)
    return path


def _cleanup_spill_paths(paths):
    for path in paths or []:
        try:
            if path and os.path.isfile(path):
                os.remove(path)
        except OSError:
            pass


def _spill_volume_to_memmap(volume, config, tag, log_fn=None):
    """Spill RAM arrays to read-only memmap so ProcessPool workers share one copy."""
    existing = _array_memmap_path(volume)
    if existing is not None:
        return volume, []
    volume = np.asarray(volume)
    spill_dir = _peak_split_spill_dir(config)
    path = os.path.join(
        spill_dir,
        f"{tag}_{os.getpid()}_{int(time.time() * 1000)}.{volume.dtype.name}",
    )
    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Peak split spill {tag} -> memmap "
            f"shape={volume.shape}"
        )
    t0 = time.time()
    mm = np.memmap(path, dtype=volume.dtype, mode="w+", shape=volume.shape)
    chunk_z = max(16, int((config or {}).get("PRODUCTION_SAVE_LABEL_CHUNK_Z") or 256))
    z_total = volume.shape[0]
    z_starts = list(range(0, z_total, chunk_z))
    workers = _production_analysis_workers(config)

    def _copy(z0):
        z1 = min(z_total, z0 + chunk_z)
        mm[z0:z1] = volume[z0:z1]

    if not _should_use_parallel_pool(len(z_starts), workers, config):
        for z0 in z_starts:
            _copy(z0)
    else:
        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            list(executor.map(_copy, z_starts))
    del mm
    if log_fn:
        log_fn(f"[{time.strftime('%H:%M:%S')}] Peak split spill {tag} done {time.time() - t0:.1f}s")
    return np.memmap(path, dtype=volume.dtype, mode="r", shape=volume.shape), [path]


def _peak_mp_init(ctx):
    global _PEAK_MP_CTX
    labels = np.memmap(
        ctx["labels_path"],
        dtype=np.dtype(ctx["labels_dtype"]),
        mode="r",
        shape=tuple(ctx["labels_shape"]),
    )
    intensity = np.memmap(
        ctx["intensity_path"],
        dtype=np.dtype(ctx["intensity_dtype"]),
        mode="r",
        shape=tuple(ctx["intensity_shape"]),
    )
    peak_seed_mask = None
    if ctx.get("peak_seed_path"):
        peak_seed_mask = np.memmap(
            ctx["peak_seed_path"],
            dtype=np.dtype(ctx["peak_seed_dtype"]),
            mode="r",
            shape=tuple(ctx["peak_seed_shape"]),
        )
    _PEAK_MP_CTX = {
        "labels": labels,
        "intensity": intensity,
        "peak_seed_mask": peak_seed_mask,
        "config": ctx["config"],
    }
    _limit_blas_threads()


def _peak_split_pool_result(result):
    """Compact peak-split payload for ProcessPool (avoids WinError 87 on large bool masks)."""
    item = {
        "obj_id": int(result["obj_id"]),
        "split": bool(result["split"]),
        "rejected": bool(result["rejected"]),
        "coords": result["coords"],
    }
    if not result["split"]:
        return item
    slc = result["slc"]
    item["slc"] = _slice_to_tuple(slc)
    item["part_idx"] = [
        np.flatnonzero(part.ravel()).astype(np.int32, copy=False) for part in result["parts"]
    ]
    return item


def _peak_mp_run(task):
    global _PEAK_MP_CTX
    ctx = _PEAK_MP_CTX or {}
    slc = _tuple_to_slice(task["slc"])
    peak_params = task["peak_params"]
    result = _compute_peak_split_for_object(
        task["obj_id"],
        slc,
        task["obj_vol"],
        ctx["labels"],
        ctx["intensity"],
        ctx.get("peak_seed_mask"),
        ctx["config"],
        peak_params,
        task["only_oversized"],
        task["final_min_vol"],
        task["min_split_vol"],
        peak_params["vol_min"],
        peak_params["vol_max"],
    )
    return _peak_split_pool_result(result)


def _peak_split_memmap_ctx(labels, peak_intensity, peak_seed_mask, config):
    ctx = {
        "labels_path": _array_memmap_path(labels),
        "labels_shape": labels.shape,
        "labels_dtype": labels.dtype.str,
        "intensity_path": _array_memmap_path(peak_intensity),
        "intensity_shape": peak_intensity.shape,
        "intensity_dtype": peak_intensity.dtype.str,
        "config": dict(config or {}),
    }
    seed_path = _array_memmap_path(peak_seed_mask) if peak_seed_mask is not None else None
    if seed_path is not None:
        ctx["peak_seed_path"] = seed_path
        ctx["peak_seed_shape"] = peak_seed_mask.shape
        ctx["peak_seed_dtype"] = peak_seed_mask.dtype.str
    return ctx


def _run_peak_split_tasks(tasks, labels, peak_intensity, peak_seed_mask, config, peak_params, worker_count):
    if not tasks:
        return []

    use_process = _peak_split_use_process_pool(config, labels, peak_intensity)
    if use_process:
        spill_paths = []
        log_fn = (config or {}).get("_PEAK_SPLIT_LOG_FN")
        try:
            labels_mp, spill = _spill_volume_to_memmap(labels, config, "labels", log_fn=log_fn)
            spill_paths.extend(spill)
            peak_int_mp, spill = _spill_volume_to_memmap(
                peak_intensity, config, "peak_intensity", log_fn=log_fn
            )
            spill_paths.extend(spill)
            peak_seed_mp = peak_seed_mask
            if peak_seed_mask is not None:
                peak_seed_mp, spill = _spill_volume_to_memmap(
                    peak_seed_mask, config, "peak_seed", log_fn=log_fn
                )
                spill_paths.extend(spill)
            mp_ctx = _peak_split_memmap_ctx(labels_mp, peak_int_mp, peak_seed_mp, config)
            if not _should_use_parallel_pool(len(tasks), worker_count, config):
                _peak_mp_init(mp_ctx)
                try:
                    return [_peak_mp_run(task) for task in tasks]
                finally:
                    global _PEAK_MP_CTX
                    _PEAK_MP_CTX = None
            chunksize = _production_executor_chunksize(len(tasks), worker_count)
            with ProcessPoolExecutor(
                max_workers=worker_count,
                initializer=_peak_mp_init,
                initargs=(mp_ctx,),
            ) as executor:
                return list(executor.map(_peak_mp_run, tasks, chunksize=chunksize))
        finally:
            _cleanup_spill_paths(spill_paths)

    def run_one(task):
        slc = _tuple_to_slice(task["slc"])
        pp = task.get("peak_params", peak_params)  # per-object params when density-adaptive
        return _compute_peak_split_for_object(
            task["obj_id"],
            slc,
            task["obj_vol"],
            labels,
            peak_intensity,
            peak_seed_mask,
            config,
            pp,
            task["only_oversized"],
            task["final_min_vol"],
            task["min_split_vol"],
            pp["vol_min"],
            pp["vol_max"],
        )

    if not _should_use_parallel_pool(len(tasks), worker_count, config):
        return [run_one(task) for task in tasks]
    chunksize = _production_executor_chunksize(len(tasks), worker_count)
    with ThreadPoolExecutor(max_workers=worker_count, initializer=_limit_blas_threads) as executor:
        return list(executor.map(run_one, tasks, chunksize=chunksize))


def _fg_mask_bbox_fullres(fg_mask, fg_down, full_shape, pad=4):
    """Upsample fg envelope bbox to full resolution (avoids full-volume seed mask scan)."""
    if fg_mask is None or not fg_mask.any():
        return None
    down = max(1, int(fg_down))
    pad = max(0, int(pad))
    nz = np.any(fg_mask, axis=(1, 2))
    z_idx = np.flatnonzero(nz)
    z0 = max(0, int(z_idx[0]) * down - pad)
    z1 = min(int(full_shape[0]), (int(z_idx[-1]) + 1) * down + pad)
    ny = np.any(fg_mask, axis=(0, 2))
    y_idx = np.flatnonzero(ny)
    y0 = max(0, int(y_idx[0]) * down - pad)
    y1 = min(int(full_shape[1]), (int(y_idx[-1]) + 1) * down + pad)
    nx = np.any(fg_mask, axis=(0, 1))
    x_idx = np.flatnonzero(nx)
    x0 = max(0, int(x_idx[0]) * down - pad)
    x1 = min(int(full_shape[2]), (int(x_idx[-1]) + 1) * down + pad)
    if z0 >= z1 or y0 >= y1 or x0 >= x1:
        return None
    return z0, z1, y0, y1, x0, x1


def _binary_mask_tight_bbox(binary_mask, config=None):
    """Axis-aligned bbox of True voxels; None if empty."""
    cached = (config or {}).get("_ANALYSIS_SEED_BBOX")
    if cached is not None:
        return tuple(int(v) for v in cached)
    return _binary_mask_tight_bbox_chunked(binary_mask, config)


def _binary_mask_tight_bbox_chunked(binary_mask, config=None):
    """Z-chunked bbox scan (lower peak RAM / faster than 3 full-volume projections)."""
    config = config or {}
    chunk_z = max(64, int(config.get("PRODUCTION_LADDER_HITS_CHUNK_Z") or 128))
    z_total, y_total, x_total = binary_mask.shape
    z0, z1 = z_total, 0
    found = False
    for zoff in range(0, z_total, chunk_z):
        z_end = min(z_total, zoff + chunk_z)
        slab = binary_mask[zoff:z_end]
        if not slab.any():
            continue
        found = True
        nz = np.any(slab, axis=(1, 2))
        idx = np.flatnonzero(nz)
        z0 = min(z0, zoff + int(idx[0]))
        z1 = max(z1, zoff + int(idx[-1]) + 1)
    if not found:
        return None
    sub = binary_mask[z0:z1]
    ny = np.any(sub, axis=(0, 2))
    y_idx = np.flatnonzero(ny)
    y0, y1 = int(y_idx[0]), int(y_idx[-1]) + 1
    nx = np.any(sub, axis=(0, 1))
    x_idx = np.flatnonzero(nx)
    x0, x1 = int(x_idx[0]), int(x_idx[-1]) + 1
    return z0, z1, y0, y1, x0, x1
_gpu_semaphore = threading.Semaphore(1)  # replaced dynamically before GPU jobs
_gpu_semaphore_max = 1


def _ensure_gpu_semaphore(max_workers):
    global _gpu_semaphore, _gpu_semaphore_max
    if max_workers != _gpu_semaphore_max:
        _gpu_semaphore = threading.Semaphore(max_workers)
        _gpu_semaphore_max = max_workers


def _production_gpu_workers(config):
    n = int(config.get("PRODUCTION_GPU_WORKERS") or 1)
    return max(1, min(8, n))




def _production_worker_count(config, cap=56):
    workers = config.get("MAX_WORKERS")
    if workers is not None:
        return max(1, int(workers))
    cpu = os.cpu_count() or 1
    return max(1, min(int(cap), cpu - 4))


def _production_parallel_min_items(config=None):
    return max(1, int((config or {}).get("PRODUCTION_PARALLEL_MIN_ITEMS") or 2))


def _should_use_parallel_pool(n_items, workers, config=None):
    return int(workers) > 1 and int(n_items) >= _production_parallel_min_items(config)


def _production_save_label_workers(config):
    workers = (config or {}).get("PRODUCTION_SAVE_LABEL_WORKERS")
    if workers is not None:
        return max(1, int(workers))
    cap = max(1, int((config or {}).get("MAX_WORKERS") or 8))
    return min(32, cap)


def _peak_split_worker_count(config):
    if config.get("PRODUCTION_PARALLEL_PEAK_SPLIT", True) is False:
        return 1
    return _production_worker_count(config)


def _compute_peak_split_for_object(
    obj_id,
    slc,
    obj_vol,
    labels,
    intensity,
    peak_seed_mask,
    config,
    peak_params,
    only_oversized,
    final_min_vol,
    min_split_vol,
    vol_min,
    vol_max,
):
    obj_mask = labels[slc] == obj_id
    min_distance = peak_params["min_distance"]
    prominence = peak_params["prominence"]
    max_peaks_cap = peak_params["max_peaks_cap"]

    if only_oversized and obj_vol < final_min_vol:
        return {"obj_id": obj_id, "slc": slc, "parts": [obj_mask], "coords": [], "split": False, "rejected": False}
    if not only_oversized and obj_vol < min_split_vol and obj_vol <= vol_max:
        return {"obj_id": obj_id, "slc": slc, "parts": [obj_mask], "coords": [], "split": False, "rejected": False}
    if not split_parent_eligible_for_split(obj_vol, config, peak_params):
        return {"obj_id": obj_id, "slc": slc, "parts": [obj_mask], "coords": [], "split": False, "rejected": False}

    max_peaks = max(1, min(max_peaks_cap, int(round(obj_vol / vol_min))))
    peak_mask = peak_seed_mask[slc] if peak_seed_mask is not None else None
    coords = _find_peaks_in_object(
        intensity[slc], obj_mask, peak_mask, min_distance, prominence, max_peaks, config
    )
    if len(coords) < 2:
        return {"obj_id": obj_id, "slc": slc, "parts": [obj_mask], "coords": [], "split": False, "rejected": False}

    ws = _watershed_split_object(intensity[slc], obj_mask, coords)
    if ws is None or ws.max() <= 1:
        return {"obj_id": obj_id, "slc": slc, "parts": [obj_mask], "coords": [], "split": False, "rejected": False}

    if not accept_peak_watershed_split(ws, obj_mask, obj_vol, len(coords), config, peak_params):
        return {"obj_id": obj_id, "slc": slc, "parts": [obj_mask], "coords": [], "split": False, "rejected": True}

    parts = []
    for sub_id in range(1, int(ws.max()) + 1):
        sub_mask = obj_mask & (ws == sub_id)
        if sub_mask.any():
            parts.append(sub_mask)
    marker_coords = []
    for z, y, x in coords:
        marker_coords.append((slc[0].start + z, slc[1].start + y, slc[2].start + x))
    return {
        "obj_id": obj_id,
        "slc": slc,
        "parts": parts,
        "coords": marker_coords,
        "split": True,
        "rejected": False,
    }


def _apply_peak_split_results(results, label_shape):
    out = np.zeros(label_shape, dtype=np.int32)
    next_id = 1
    marker_count = 0
    split_objects = 0
    split_rejected = 0
    for item in results:
        slc = item["slc"]
        for part in item["parts"]:
            out[slc][part] = next_id
            next_id += 1
        if item["split"]:
            split_objects += 1
        if item["rejected"]:
            split_rejected += 1
        marker_count += len(item["coords"])
    return out, split_objects, marker_count, split_rejected


def _apply_peak_splits_inplace(labels, results):
    """Apply splits in-place; unchanged objects keep their label ids."""
    next_id = int(labels.max()) + 1
    split_objects = 0
    split_rejected = 0
    marker_count = 0
    for item in results:
        if item["rejected"]:
            split_rejected += 1
        if not item["split"]:
            continue
        slc = item["slc"]
        if isinstance(slc, tuple) and slc and isinstance(slc[0], (tuple, list)):
            slc = _tuple_to_slice(slc)
        part_idx = item.get("part_idx")
        if part_idx is not None:
            sub_shape = labels[slc].shape
            for part_flat in part_idx:
                coords = np.unravel_index(part_flat, sub_shape)
                labels[slc][coords] = next_id
                next_id += 1
        else:
            for part in item["parts"]:
                labels[slc][part] = next_id
                next_id += 1
        split_objects += 1
        marker_count += len(item["coords"])
    return split_objects, split_rejected, marker_count


def split_label_field_by_unsharp_peaks(
    labels,
    peak_intensity,
    peak_seed_mask,
    config,
    peak_params,
    only_oversized=False,
    density_mask=None,
):
    """Split label CCs using local maxima in raw stack intensity.

    When ``density_mask`` is provided, per-object peak parameters are
    adjusted based on the local density (dense/sparse region) at each
    object's centroid, enabling region-adaptive splitting behaviour.

    Returns (labels, split_objects, marker_count, split_rejected).
    marker_count is an int (no full-volume marker array allocated).
    """
    if not config.get("MULTI_MASK_PEAK_SPLIT", True):
        return labels, 0, 0, 0

    if peak_intensity is None:
        return labels, 0, 0, 0

    max_id = int(labels.max())
    if max_id == 0:
        return labels, 0, 0, 0

    if config and labels.ndim == 3 and labels.size > 256**3:
        sizes = _bincount_labels_parallel(labels, max_id + 1, config)
    else:
        sizes = np.bincount(labels.ravel(), minlength=max_id + 1)
    vol_min = peak_params["vol_min"]
    vol_max = peak_params["vol_max"]
    min_split_vol = int(
        config.get("MULTI_MASK_PEAK_MIN_SPLIT_VOLUME") or (2 * vol_min)
    )
    final_min_vol = config.get("MULTI_MASK_PEAK_FINAL_MIN_VOLUME")
    if final_min_vol is not None:
        final_min_vol = int(final_min_vol)
    else:
        final_min_vol = vol_max

    worker_count = _peak_split_worker_count(config)

    use_density = bool(
        config.get("DENSITY_ADAPTIVE_ENABLED", False)
        and density_mask is not None
    )

    def _make_task(obj_id, slc, obj_vol):
        task = {
            "obj_id": int(obj_id),
            "slc": _slice_to_tuple(slc),
            "obj_vol": int(obj_vol),
            "only_oversized": bool(only_oversized),
            "final_min_vol": int(final_min_vol),
            "min_split_vol": int(min_split_vol),
        }
        if use_density:
            # Approximate centroid from slice bbox center
            cz = (slc[0].start + slc[0].stop) // 2
            cy = (slc[1].start + slc[1].stop) // 2
            cx = (slc[2].start + slc[2].stop) // 2
            stride = int(config.get("DENSITY_DOWNSAMPLE", 8))
            score = density_score_at((cz, cy, cx), density_mask, stride)
            task["peak_params"] = interpolate_peak_params(score, config, base_params=peak_params)
        else:
            task["peak_params"] = peak_params
        return task

    if only_oversized:
        label_mask = np.zeros(max_id + 1, dtype=bool)
        label_mask[1:] = sizes[1:] >= final_min_vol
        slices = _find_label_slices_parallel(labels, max_id, config, label_mask=label_mask)
        tasks = []
        for obj_id in np.flatnonzero(label_mask):
            slc = slices[obj_id]
            if slc is None:
                continue
            tasks.append(_make_task(int(obj_id), slc, int(sizes[obj_id])))
        if not tasks:
            return labels, 0, 0, 0
        results = _run_peak_split_tasks(
            tasks, labels, peak_intensity, peak_seed_mask, config, peak_params, worker_count
        )
        split_objects, split_rejected, marker_count = _apply_peak_splits_inplace(labels, results)
        return labels, split_objects, marker_count, split_rejected

    slices = _find_label_slices_parallel(labels, max_id, config)
    tasks = []
    for obj_id in range(1, max_id + 1):
        slc = slices[obj_id]
        if slc is None:
            continue
        tasks.append(_make_task(obj_id, slc, int(sizes[obj_id])))

    results = _run_peak_split_tasks(
        tasks, labels, peak_intensity, peak_seed_mask, config, peak_params, worker_count
    )
    out, split_objects, marker_count, split_rejected = _apply_peak_split_results(
        results, labels.shape
    )
    return out, split_objects, marker_count, split_rejected


def _binary_close(mask, radius):
    radius = int(radius or 0)
    if radius <= 0:
        return mask
    structure = ndi_cpu.generate_binary_structure(3, 1)
    if radius > 1:
        structure = ndi_cpu.iterate_structure(structure, radius)
    return ndi_cpu.binary_closing(mask, structure=structure)


def build_region_mask(base_mask, config):
    region = _binary_close(base_mask, config.get("REGION_MASK_CLOSE_RADIUS"))
    if config.get("REGION_MASK_FILL_HOLES"):
        region = ndi_cpu.binary_fill_holes(region)
    return region


def _apply_base_preprocess_gpu(img, bg_mask, weight, config):
    """Unsharp base intensity: max(img - weight * bg, 0) + optional filters."""
    img_mask_base = cp.maximum(img - float(weight) * bg_mask, 0).astype(cp.float32)
    if config["APPLY_GAUSSIAN_BLUR"]:
        img_mask_base = ndi_cp.gaussian_filter(img_mask_base, sigma=config["GAUSSIAN_BLUR_SIGMA"])
    if config["APPLY_MEDIAN_FILTER"]:
        img_mask_base = ndi_cp.median_filter(img_mask_base, size=config["MEDIAN_FILTER_SIZE"])
    if config["APPLY_LOG_TRANSFORM"]:
        img_mask_base = cp.log1p(img_mask_base)
    if config["APPLY_SQRT_TRANSFORM"]:
        img_mask_base = cp.sqrt(img_mask_base)
    return img_mask_base


def _filter_mask_small_cc(mask, min_volume):
    if min_volume <= 0 or not mask.any():
        return mask
    labeled, _ = ndi_cpu.label(mask)
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_volume
    keep[0] = False
    return keep[labeled]


def build_adaptive_base_mask(img, bg_mask, config):
    """Persistence base mask from several unsharp bg-subtraction weights."""
    weights = list(config.get("BASE_UNSHARP_WEIGHT_FACTORS") or [0.85, 1.0, 1.15])
    min_levels = int(config.get("BASE_PERSISTENCE_MIN_LEVELS") or 2)
    min_volume = int(config.get("BASE_PERSISTENCE_MIN_VOLUME") or 0)

    ladder = []
    intensities = []
    thresholds = []
    for weight in weights:
        intensity = _apply_base_preprocess_gpu(img, bg_mask, weight, config)
        thr = otsu_threshold_gpu(intensity)
        thresholds.append(float(thr))
        ladder.append(intensity > thr)
        intensities.append(intensity)

    mid_idx = min(range(len(weights)), key=lambda i: abs(weights[i] - 1.0))
    level_count = sum(mask.astype(cp.uint8) for mask in ladder)
    persistence = cp.asnumpy(level_count >= min_levels)
    persistence = _filter_mask_small_cc(persistence, min_volume)

    ladder_np = [cp.asnumpy(mask) for mask in ladder]
    stats = {
        "adaptive_base": True,
        "base_unsharp_weight_factors": weights,
        "base_persistence_min_levels": min_levels,
        "base_persistence_min_volume": min_volume,
        "base_mask_lo_voxels": int(ladder_np[0].sum()),
        "base_mask_mid_voxels": int(ladder_np[mid_idx].sum()),
        "base_mask_hi_voxels": int(ladder_np[-1].sum()),
        "base_persistence_voxels": int(persistence.sum()),
        "base_otsu_cc": int(ndi_cpu.label(ladder_np[mid_idx])[1]),
        "base_persistence_cc": int(ndi_cpu.label(persistence)[1]),
        "base_otsu_thr_mid": thresholds[mid_idx],
    }
    return (
        persistence,
        ladder_np[mid_idx],
        ladder_np,
        cp.asnumpy(intensities[mid_idx]),
        thresholds[mid_idx],
        stats,
    )


def build_adaptive_sqrt_mask(img_nobg, sqrt_thr, config):
    """Build persistence sqrt seed from several Otsu-scaled thresholds."""
    factors = list(config.get("SQRT_THRESHOLD_FACTORS") or [0.85, 1.0, 1.15])
    min_levels = int(config.get("SQRT_PERSISTENCE_MIN_LEVELS") or 2)
    min_volume = int(config.get("SQRT_PERSISTENCE_MIN_VOLUME") or 0)
    sqrt_thr = float(sqrt_thr)

    ladder = [img_nobg > sqrt_thr * float(factor) for factor in factors]
    level_count = sum(mask.astype(np.uint8) for mask in ladder)
    persistence = level_count >= min_levels

    if min_volume > 0 and persistence.any():
        labeled, _ = ndi_cpu.label(persistence)
        sizes = np.bincount(labeled.ravel())
        keep = sizes >= min_volume
        keep[0] = False
        persistence = keep[labeled]

    mid_idx = min(range(len(factors)), key=lambda i: abs(factors[i] - 1.0))
    otsu_mask = ladder[mid_idx]
    stats = {
        "adaptive_sqrt": True,
        "sqrt_threshold_factors": factors,
        "sqrt_persistence_min_levels": min_levels,
        "sqrt_persistence_min_volume": min_volume,
        "sqrt_mask_lo_voxels": int(ladder[0].sum()),
        "sqrt_mask_mid_voxels": int(ladder[mid_idx].sum()),
        "sqrt_mask_hi_voxels": int(ladder[-1].sum()),
        "sqrt_persistence_voxels": int(persistence.sum()),
        "sqrt_otsu_cc": int(ndi_cpu.label(otsu_mask)[1]),
        "sqrt_persistence_cc": int(ndi_cpu.label(persistence)[1]),
    }
    return persistence, otsu_mask, ladder, stats


def _base_intensity_from_blur_sigma(img, blur_sigma, config):
    # 2D gaussian blur (axes=[1,2] = YX-only) — ~Z× faster, no cross-Z smearing
    bg = ndi_cp.gaussian_filter(img, sigma=float(blur_sigma), axes=[1, 2])
    intensity = cp.maximum(img - bg, 0).astype(cp.float32)
    del bg
    if config["APPLY_GAUSSIAN_BLUR"]:
        intensity = ndi_cp.gaussian_filter(intensity, sigma=config["GAUSSIAN_BLUR_SIGMA"], axes=[1, 2])
    if config["APPLY_MEDIAN_FILTER"]:
        intensity = ndi_cp.median_filter(intensity, size=config["MEDIAN_FILTER_SIZE"])
    if config["APPLY_LOG_TRANSFORM"]:
        intensity = cp.log1p(intensity)
    if config["APPLY_SQRT_TRANSFORM"]:
        intensity = cp.sqrt(intensity)
    return intensity


def build_wide_mask_ladder(img, config):
    sigmas = list(config.get("BASE_BLUR_SIGMAS") or [20, 12, 8, 4, 2])
    ladder = []
    intensities = []
    thresholds = []
    for sigma in sigmas:
        intensity = _base_intensity_from_blur_sigma(img, sigma, config)
        thr = otsu_threshold_gpu(intensity)
        thresholds.append(float(thr))
        intensities.append(intensity)
        ladder.append(cp.asnumpy(intensity > thr))
    mid_idx = min(range(len(sigmas)), key=lambda i: abs(sigmas[i] - 8))
    return ladder, cp.asnumpy(intensities[mid_idx]), thresholds, sigmas


def _sqrt_unsharp_intensity(img, blur_sigma, config):
    """Sqrt-domain unsharp: square(max(sqrt(img) - weight * blur(sqrt), 0))."""
    sqrt_weight = float(config.get("SQRT_UNSHARP_WEIGHT", config.get("UNSHARP_WEIGHT", 1.0)))
    sqrt_img = cp.sqrt(img)
    blur_sqrt = ndi_cp.gaussian_filter(sqrt_img, sigma=float(blur_sigma), axes=[1, 2])
    unsharp = cp.maximum(sqrt_img - sqrt_weight * blur_sqrt, 0)
    del sqrt_img, blur_sqrt
    out = cp.square(unsharp).astype(cp.float32)
    del unsharp
    return out


def build_sqrt_mask_ladder(img, config):
    """Build sqrt ladder from unsharp at several blur sigmas, Otsu per level."""
    sigmas = list(config.get("SQRT_BLUR_SIGMAS") or [12, 8, 6, 4, 2])
    ladder = []
    intensities = []
    thresholds = []
    for sigma in sigmas:
        intensity = _sqrt_unsharp_intensity(img, sigma, config)
        thr = otsu_threshold_gpu(intensity)
        thresholds.append(float(thr))
        intensities.append(intensity)
        ladder.append(cp.asnumpy(intensity > thr))
    ref_sigma = float(config.get("BG_SUBTRACTION_SIGMA") or 6.0)
    mid_idx = min(range(len(sigmas)), key=lambda i: abs(sigmas[i] - ref_sigma))
    return ladder, cp.asnumpy(intensities[mid_idx]), thresholds, sigmas


def _use_chunked_gpu(img_cpu, config):
    mode = config.get("PRODUCTION_CHUNKED")
    if mode is False:
        return False
    if mode is True:
        return True
    max_voxels = int(config.get("PRODUCTION_GPU_MAX_VOXELS") or (256 ** 3))
    return int(np.prod(img_cpu.shape)) > max_voxels


def _production_z_overlap(config):
    overlap = config.get("PRODUCTION_GPU_CHUNK_OVERLAP")
    if overlap is not None:
        return max(0, int(overlap))
    wide_sigmas = list(config.get("BASE_BLUR_SIGMAS") or [20, 12, 8, 4, 2])
    sqrt_sigmas = list(config.get("SQRT_BLUR_SIGMAS") or [12, 8, 6, 4, 2])
    max_sigma = max(max(wide_sigmas), max(sqrt_sigmas))
    return int(np.ceil(3.0 * float(max_sigma))) + 2


def _production_gpu_peak_arrays(config):
    return max(3, int(config.get("PRODUCTION_GPU_PEAK_ARRAYS") or 5))


def _production_gpu_max_span(config, shape):
    """Max Z slices loaded to GPU at once for this XY footprint."""
    if shape is None or len(shape) < 3:
        return None
    y, x = int(shape[1]), int(shape[2])
    bytes_per_z = y * x * 4
    if bytes_per_z <= 0:
        return None
    peak_arrays = _production_gpu_peak_arrays(config)
    limit_gb = config.get("PRODUCTION_CUPY_MEM_LIMIT_GB")
    if limit_gb is None or float(limit_gb) <= 0:
        return None
    limit_bytes = int(float(limit_gb) * 1024 ** 3 * 0.88)
    return max(16, limit_bytes // (peak_arrays * bytes_per_z))


def _production_gpu_chunk_size(config, shape=None):
    cap = max(8, int(config.get("PRODUCTION_GPU_CHUNK_SIZE") or 512))
    if shape is None or len(shape) < 3:
        return cap
    target_bytes = int(config.get("PRODUCTION_GPU_CHUNK_BYTES") or (3 * 1024 ** 3))
    y, x = int(shape[1]), int(shape[2])
    bytes_per_z = y * x * 4
    if bytes_per_z <= 0:
        return cap

    overlap = _production_z_overlap(config)
    z_from_target = max(8, target_bytes // bytes_per_z)
    max_span = _production_gpu_max_span(config, shape)
    if max_span is not None:
        z_from_gpu = max(8, max_span - 2 * overlap)
        z_fit = min(z_from_target, z_from_gpu)
    else:
        z_fit = z_from_target
    return max(8, min(cap, z_fit))


def _production_otsu_sample_stride(config):
    stride = config.get("PRODUCTION_OTSU_SAMPLE_STRIDE") or [2, 4, 4]
    return tuple(max(1, int(v)) for v in stride)


def _iter_z_chunks(z_total, chunk_size, overlap, max_span=None):
    z = 0
    while z < z_total:
        insert_len = min(chunk_size, z_total - z)
        while insert_len >= 8:
            z_start = max(0, z - overlap)
            z_end = min(z_total, z + insert_len + overlap)
            if max_span is None or (z_end - z_start) <= max_span:
                break
            insert_len -= 8
        else:
            z_start = max(0, z - overlap)
            z_end = min(z_total, z + overlap + 8)
            if max_span is not None:
                z_end = min(z_end, z_start + max_span)
            insert_len = max(8, min(z_total - z, z_end - z))
        valid_start = z - z_start
        insert_start = z
        insert_end = insert_start + insert_len
        valid_end = valid_start + insert_len
        yield z_start, z_end, valid_start, valid_end, insert_start, insert_end
        z += insert_len


def _free_gpu_pool():
    cp.get_default_memory_pool().free_all_blocks()


def _maybe_free_gpu_pool(config):
    if config and config.get("PRODUCTION_GPU_FREE_EACH_JOB", False):
        _free_gpu_pool()


def _should_pin_input_ram(config):
    return bool((config or {}).get("PRODUCTION_PIN_INPUT_RAM", True))


def _should_pin_analysis_ram(config):
    cfg = config or {}
    if "PRODUCTION_PIN_ANALYSIS_RAM" in cfg:
        return bool(cfg.get("PRODUCTION_PIN_ANALYSIS_RAM"))
    return _should_pin_input_ram(cfg)


def _pin_uint8_volume(volume, config, log_fn=print, name="input"):
    """Copy memmap/fragmented uint8 volume into contiguous RAM for fast random access."""
    pin = _should_pin_input_ram(config) if name == "input" else _should_pin_analysis_ram(config)
    if not pin:
        return volume
    arr = np.asarray(volume)
    if arr.dtype != np.uint8:
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
    elif isinstance(arr, np.memmap) or not arr.flags["C_CONTIGUOUS"]:
        pass
    else:
        return arr

    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Pin {name} to RAM "
        f"shape={arr.shape} ({arr.nbytes / 1e9:.1f} GB)..."
    )
    t0 = time.time()
    pinned = np.empty(arr.shape, dtype=np.uint8)
    workers = _production_worker_count(config)
    z_total = arr.shape[0]
    chunk_z = max(32, (z_total + workers - 1) // workers)
    z_starts = list(range(0, z_total, chunk_z))

    def _copy(z0):
        z1 = min(z_total, z0 + chunk_z)
        pinned[z0:z1] = arr[z0:z1]

    if not _should_use_parallel_pool(len(z_starts), workers, config):
        for z0 in z_starts:
            _copy(z0)
    else:
        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            list(executor.map(_copy, z_starts))
    log_fn(f"[{time.strftime('%H:%M:%S')}] Pin {name} done {time.time() - t0:.1f}s")
    return pinned


def _production_executor_chunksize(n_tasks, worker_count, min_per_worker=4):
    """Batch ThreadPool tasks to cut scheduling overhead on large job counts."""
    n_tasks = int(n_tasks)
    worker_count = max(1, int(worker_count))
    if n_tasks < worker_count * 2:
        return 1
    return max(1, n_tasks // (worker_count * max(1, int(min_per_worker))))


def _reduce_sum_arrays(arrays):
    """Vectorized sum of same-shape 1d arrays (bit-exact vs serial +=)."""
    if not arrays:
        return None
    if len(arrays) == 1:
        return arrays[0]
    return np.add.reduce(np.stack(arrays, axis=0), axis=0)


def _merge_level_overlap_partials(level_overlaps, partials_list):
    """Merge Z-chunk overlap histograms into level_overlaps in-place."""
    if not partials_list:
        return
    n_levels = len(level_overlaps)
    for level in range(n_levels):
        level_overlaps[level] += _reduce_sum_arrays([partials[level] for partials in partials_list])


def _configure_cupy_for_production(config):
    limit_gb = config.get("PRODUCTION_CUPY_MEM_LIMIT_GB")
    if limit_gb is not None and float(limit_gb) > 0:
        cp.get_default_memory_pool().set_limit(size=int(float(limit_gb) * 1024 ** 3))


def _sample_intensity_stride(intensity, stride):
    if stride == (1, 1, 1):
        return cp.asnumpy(intensity).ravel()
    return cp.asnumpy(intensity[:: stride[0], :: stride[1], :: stride[2]]).ravel()


class _StreamingOtsuState:
    __slots__ = ("global_min", "global_max", "bin_edges", "bin_centers", "hist")

    def __init__(self):
        self.global_min = np.inf
        self.global_max = -np.inf
        self.bin_edges = None
        self.bin_centers = None
        self.hist = None

    def observe(self, values):
        if values.size == 0:
            return
        self.global_min = min(self.global_min, float(values.min()))
        self.global_max = max(self.global_max, float(values.max()))

    def prepare_histogram(self):
        if not np.isfinite(self.global_min) or not np.isfinite(self.global_max):
            return False
        if self.global_max <= self.global_min:
            return False
        self.bin_edges = np.linspace(self.global_min, self.global_max, 257)
        self.bin_centers = (self.bin_edges[:-1] + self.bin_edges[1:]) / 2.0
        self.hist = np.zeros(256, dtype=np.float64)
        return True

    def accumulate(self, values):
        if values.size == 0 or self.bin_edges is None:
            return
        chunk_hist, _ = np.histogram(values, bins=self.bin_edges)
        self.hist += chunk_hist

    def threshold(self):
        if self.hist is None:
            return 0.0
        return _otsu_threshold_from_histogram(self.hist, self.bin_centers)


def _production_otsu_downsample_factor(config, shape):
    """Downsample factor for global Otsu only (masks stay full resolution)."""
    explicit = config.get("PRODUCTION_OTSU_DOWNSAMPLE")
    if explicit is not None:
        return max(1, int(explicit))
    max_voxels = int(config.get("PRODUCTION_GPU_MAX_VOXELS") or (256 ** 3))
    voxels = int(np.prod(shape))
    if voxels > max_voxels * 32:
        return 8
    if voxels > max_voxels * 8:
        return 4
    return 1


def _scale_blur_sigmas(sigmas, factor):
    if factor <= 1:
        return list(sigmas)
    return [max(1.0, float(s) / float(factor)) for s in sigmas]


def _production_signal_bbox_pad(config):
    pad = (config or {}).get("PRODUCTION_SIGNAL_BBOX_PAD")
    if pad is not None:
        return max(0, int(pad))
    wide = config.get("BASE_BLUR_SIGMAS") or [20, 12, 8, 4, 2]
    sqrt = config.get("SQRT_BLUR_SIGMAS") or [12, 8, 6, 4, 2]
    max_sigma = max([float(s) for s in wide] + [float(s) for s in sqrt])
    return int(max(80, 3 * max_sigma + 16))


def compute_signal_bbox(volume, config=None, log_fn=None):
    """Tissue bounding box from downsampled intensity threshold (axis-aligned)."""
    config = config or {}
    down = max(1, int(config.get("PRODUCTION_SIGNAL_BBOX_DOWNSAMPLE") or 8))
    threshold = int(config.get("PRODUCTION_SIGNAL_BBOX_THRESHOLD") or 10)
    arr = np.asarray(volume)
    shape = arr.shape
    ds = arr if down <= 1 else arr[::down, ::down, ::down]
    active = ds > threshold
    if not active.any():
        return (0, shape[0], 0, shape[1], 0, shape[2])

    nz = np.any(active, axis=(1, 2))
    ny = np.any(active, axis=(0, 2))
    nx = np.any(active, axis=(0, 1))
    z0 = int(np.flatnonzero(nz)[0]) * down
    z1 = min(shape[0], (int(np.flatnonzero(nz)[-1]) + 1) * down)
    y0 = int(np.flatnonzero(ny)[0]) * down
    y1 = min(shape[1], (int(np.flatnonzero(ny)[-1]) + 1) * down)
    x0 = int(np.flatnonzero(nx)[0]) * down
    x1 = min(shape[2], (int(np.flatnonzero(nx)[-1]) + 1) * down)

    pad = _production_signal_bbox_pad(config)
    z0 = max(0, z0 - pad)
    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)
    z1 = min(shape[0], z1 + pad)
    y1 = min(shape[1], y1 + pad)
    x1 = min(shape[2], x1 + pad)
    bbox = (z0, z1, y0, y1, x0, x1)
    if log_fn:
        frac = (z1 - z0) * (y1 - y0) * (x1 - x0) / max(int(np.prod(shape)), 1)
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Signal bbox thr={threshold} down={down} pad={pad}: "
            f"Z[{z0}:{z1}] Y[{y0}:{y1}] X[{x0}:{x1}] ({frac * 100:.1f}% of volume)"
        )
    return bbox


def crop_volume_bbox(volume, bbox):
    z0, z1, y0, y1, x0, x1 = bbox
    return np.asarray(volume[z0:z1, y0:y1, x0:x1])


def embed_labels_in_full_shape(full_shape, labels, bbox):
    z0, z1, y0, y1, x0, x1 = bbox
    full = np.zeros(full_shape, dtype=np.int32)
    full[z0:z1, y0:y1, x0:x1] = np.asarray(labels, dtype=np.int32)
    return full


def embed_production_labels(labels, work_shape, full_shape, signal_bbox, label_crop_origin, config=None, log_fn=print):
    """Expand cropped labels to work/full stack shape via Z-slab memmap (low RAM)."""
    config = config or {}
    if label_crop_origin is not None:
        labels = _embed_crop_labels_zslab(
            work_shape, labels, label_crop_origin, config, log_fn=log_fn
        )
    if signal_bbox is None:
        return labels
    z0, z1, y0, y1, x0, x1 = signal_bbox
    if (z0, y0, x0) == (0, 0, 0) and tuple(full_shape) == (z1, y1, x1):
        return labels
    if (z0, y0, x0) == (0, 0, 0) and tuple(labels.shape) == tuple(full_shape):
        return labels
    return _embed_crop_labels_zslab(
        full_shape, labels, (z0, y0, x0), config, log_fn=log_fn
    )


def _mask_job_use_load_region(config):
    cfg = config or {}
    if "PRODUCTION_SKIP_EMPTY_GPU_USE_LOAD" in cfg:
        return bool(cfg.get("PRODUCTION_SKIP_EMPTY_GPU_USE_LOAD"))
    return bool(cfg.get("PRODUCTION_GPU_CUBE"))


def _mask_job_bounds(job, downsample, use_load):
    if use_load:
        z0, z1 = job.z_start, job.z_end
        y0, y1 = job.load_y0, job.load_y1
        x0, x1 = job.load_x0, job.load_x1
    else:
        z0, z1 = job.insert_z0, job.insert_z1
        y0, y1 = job.insert_y0, job.insert_y1
        x0, x1 = job.insert_x0, job.insert_x1
    if downsample <= 1:
        return z0, z1, y0, y1, x0, x1
    return (
        z0 // downsample,
        (z1 + downsample - 1) // downsample,
        y0 // downsample,
        (y1 + downsample - 1) // downsample,
        x0 // downsample,
        (x1 + downsample - 1) // downsample,
    )


def _build_skip_foreground_mask(img_cpu, config, log_fn=None):
    """Dilated blur envelope for safe empty-job skip (load region must intersect)."""
    config = config or {}
    down = max(1, int(config.get("PRODUCTION_SKIP_EMPTY_GPU_DOWNSAMPLE") or 8))
    threshold = float(config.get("PRODUCTION_SKIP_EMPTY_GPU_THRESHOLD") or 10)
    arr = np.asarray(img_cpu)
    ds = arr if down <= 1 else arr[::down, ::down, ::down]
    if config.get("PRODUCTION_SKIP_EMPTY_GPU_FOREGROUND_BLUR", True):
        sigma = float(config.get("PRODUCTION_SKIP_EMPTY_GPU_FOREGROUND_SIGMA") or 20.0)
        sigma_ds = max(0.5, sigma / float(down))
        smooth = ndi_cpu.gaussian_filter(ds.astype(np.float32, copy=False), sigma=sigma_ds)
        fg = smooth > threshold
    else:
        fg = ds > threshold
    overlap = _production_z_overlap(config)
    rad = int(np.ceil(overlap / down))
    if rad > 0:
        fg = ndi_cpu.binary_dilation(fg, iterations=rad)
    if log_fn:
        frac = float(fg.mean()) if fg.size else 0.0
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Skip foreground envelope down={down} "
            f"thr={threshold:g} dilate={rad} ({frac * 100:.1f}% of downsampled volume)"
        )
    return fg, down


def _mask_job_has_signal(
    img_cpu,
    job,
    threshold,
    downsample,
    img_ds=None,
    fg_mask=None,
    use_load=None,
    config=None,
):
    config = config or {}
    if use_load is None:
        use_load = _mask_job_use_load_region(config)
    if fg_mask is not None:
        z0, z1, y0, y1, x0, x1 = _mask_job_bounds(job, downsample, use_load=True)
        z1 = min(fg_mask.shape[0], z1)
        y1 = min(fg_mask.shape[1], y1)
        x1 = min(fg_mask.shape[2], x1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            return False
        return bool(fg_mask[z0:z1, y0:y1, x0:x1].any())
    if downsample > 1:
        if img_ds is None:
            img_ds = img_cpu[::downsample, ::downsample, ::downsample]
        z0, z1, y0, y1, x0, x1 = _mask_job_bounds(job, downsample, use_load)
        z1 = min(img_ds.shape[0], z1)
        y1 = min(img_ds.shape[1], y1)
        x1 = min(img_ds.shape[2], x1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            return False
        return int(img_ds[z0:z1, y0:y1, x0:x1].max()) > threshold
    z0, z1, y0, y1, x0, x1 = _mask_job_bounds(job, 1, use_load)
    block = img_cpu[z0:z1, y0:y1, x0:x1]
    return int(block.max()) > threshold


def _filter_empty_mask_jobs(jobs, img_cpu, config, log_fn=print):
    if not config.get("PRODUCTION_SKIP_EMPTY_GPU_JOBS", True):
        return jobs, 0
    threshold = int(config.get("PRODUCTION_SKIP_EMPTY_GPU_THRESHOLD") or 10)
    down = max(1, int(config.get("PRODUCTION_SKIP_EMPTY_GPU_DOWNSAMPLE") or 8))
    img_ds = img_cpu if down <= 1 else img_cpu[::down, ::down, ::down]
    use_load = _mask_job_use_load_region(config)
    fg_mask = None
    if config.get("PRODUCTION_SKIP_EMPTY_GPU_FOREGROUND_BLUR", True):
        fg_mask, fg_down = _build_skip_foreground_mask(img_cpu, config, log_fn=log_fn)
        if fg_down != down:
            down = fg_down
            img_ds = img_cpu if down <= 1 else img_cpu[::down, ::down, ::down]
    kept = [
        job
        for job in jobs
        if _mask_job_has_signal(
            img_cpu,
            job,
            threshold,
            down,
            img_ds,
            fg_mask=fg_mask,
            use_load=use_load,
            config=config,
        )
    ]
    skipped = len(jobs) - len(kept)
    if skipped and log_fn:
        region = "load+halo" if use_load or fg_mask is not None else "insert"
        mode = "blur_fg" if fg_mask is not None else f"max>{threshold}"
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Skip {skipped}/{len(jobs)} empty GPU mask jobs "
            f"(down={down}, {mode}, {region})"
        )
    return kept, skipped


def _production_use_xy_tiles(config, shape):
    if _production_use_cube_chunks(config, shape):
        return False
    mode = config.get("PRODUCTION_GPU_XY_TILE")
    if mode is False:
        return False
    if mode is True:
        return True
    if len(shape) < 3:
        return False
    max_voxels = int(config.get("PRODUCTION_GPU_MAX_VOXELS") or (256 ** 3))
    if int(np.prod(shape)) <= max_voxels:
        return False
    chunk = _production_gpu_chunk_size(config, shape)
    return chunk <= 32


def _production_xy_tile_size(config):
    return max(512, int(config.get("PRODUCTION_GPU_XY_TILE_SIZE") or 2048))


def _production_use_cube_chunks(config, shape):
    mode = (config or {}).get("PRODUCTION_GPU_CUBE")
    if mode is False:
        return False
    if mode is True:
        return len(shape) >= 3
    if len(shape) < 3:
        return False
    max_voxels = int(config.get("PRODUCTION_GPU_MAX_VOXELS") or (256 ** 3))
    return int(np.prod(shape)) > max_voxels


def _production_gpu_cube_size(config, shape=None):
    """Cube insert edge length from explicit config and PRODUCTION_GPU_CHUNK_BYTES."""
    cap = max(64, int(config.get("PRODUCTION_GPU_CUBE_SIZE") or 512))
    halo = _production_z_overlap(config)
    target_bytes = int(config.get("PRODUCTION_GPU_CHUNK_BYTES") or (3 * 1024 ** 3))
    peak = _production_gpu_peak_arrays(config)
    limit_gb = config.get("PRODUCTION_CUPY_MEM_LIMIT_GB")
    if limit_gb is not None and float(limit_gb) > 0:
        gpu_cap = int(float(limit_gb) * 1024 ** 3 * 0.40)
        target_bytes = min(target_bytes, gpu_cap)
    for cube in range(cap, 63, -8):
        load = cube + 2 * halo
        bytes_needed = (load ** 3) * 4 * peak
        if bytes_needed <= target_bytes:
            return cube
    return max(64, min(cap, 128))


def _count_3d_grid(dim, step):
    return max(1, (int(dim) + step - 1) // step)


@dataclass(frozen=True)
class _AnalysisCube:
    z0: int
    z1: int
    y0: int
    y1: int
    x0: int
    x1: int


def _production_use_analysis_cubes(config, shape):
    mode = (config or {}).get("PRODUCTION_ANALYSIS_CUBE")
    if mode is False:
        return False
    if mode is True:
        return len(shape) >= 3
    return _production_use_cube_chunks(config, shape)


def _production_analysis_cube_size(config, shape):
    explicit = (config or {}).get("PRODUCTION_ANALYSIS_CUBE_SIZE")
    if explicit is not None:
        return max(64, int(explicit))
    return _production_gpu_cube_size(config, shape)


def _iter_analysis_cubes(shape, cube_size):
    z_max, y_max, x_max = (int(shape[0]), int(shape[1]), int(shape[2]))
    cube_size = max(8, int(cube_size))
    z = 0
    while z < z_max:
        y = 0
        while y < y_max:
            x = 0
            while x < x_max:
                yield _AnalysisCube(
                    z,
                    min(z_max, z + cube_size),
                    y,
                    min(y_max, y + cube_size),
                    x,
                    min(x_max, x + cube_size),
                )
                x += cube_size
            y += cube_size
        z += cube_size


def _analysis_cube_grid_meta(shape, cube_size):
    nz = _count_3d_grid(shape[0], cube_size)
    ny = _count_3d_grid(shape[1], cube_size)
    nx = _count_3d_grid(shape[2], cube_size)
    return {
        "cube_size": cube_size,
        "grid_z": nz,
        "grid_y": ny,
        "grid_x": nx,
        "n_total": nz * ny * nx,
    }


def _cube_bounds_on_downsample(fg_mask, fg_down, cube):
    z0 = cube.z0 // fg_down
    z1 = min(fg_mask.shape[0], (cube.z1 + fg_down - 1) // fg_down)
    y0 = cube.y0 // fg_down
    y1 = min(fg_mask.shape[1], (cube.y1 + fg_down - 1) // fg_down)
    x0 = cube.x0 // fg_down
    x1 = min(fg_mask.shape[2], (cube.x1 + fg_down - 1) // fg_down)
    return z0, z1, y0, y1, x0, x1


def _cube_intersects_fg(fg_mask, fg_down, cube):
    z0, z1, y0, y1, x0, x1 = _cube_bounds_on_downsample(fg_mask, fg_down, cube)
    if z0 >= z1 or y0 >= y1 or x0 >= x1:
        return False
    return bool(fg_mask[z0:z1, y0:y1, x0:x1].any())


def _production_voxel_seed_fg_filter(config):
    return bool((config or {}).get("PRODUCTION_VOXEL_SEED_FG_FILTER", True))


def _production_use_fg_envelope(config):
    if _production_voxel_seed_fg_filter(config):
        return True
    return bool((config or {}).get("PRODUCTION_CC3D_USE_FG_BBOX", True))


def _filter_analysis_cubes_by_bitmask(wide_bitmask, sqrt_bitmask, cubes, down=8):
    """Keep cubes with any ladder bitmask activity (coarse downsample probe, full-res seed in numba)."""
    down = max(1, int(down))
    kept = []
    for cube in cubes:
        sl = (
            slice(cube.z0, cube.z1, down),
            slice(cube.y0, cube.y1, down),
            slice(cube.x0, cube.x1, down),
        )
        if wide_bitmask[sl].any() or sqrt_bitmask[sl].any():
            kept.append(cube)
    return kept


def _bitmask_fg_envelope(wide_bitmask, sqrt_bitmask, config):
    """Fallback fg envelope from bitmask union when intensity is unavailable."""
    down = max(1, int(config.get("PRODUCTION_SKIP_EMPTY_GPU_DOWNSAMPLE") or 8))
    wide = np.asarray(wide_bitmask)
    sqrt = np.asarray(sqrt_bitmask)
    ds_w = wide if down <= 1 else wide[::down, ::down, ::down]
    ds_s = sqrt if down <= 1 else sqrt[::down, ::down, ::down]
    fg = (ds_w > 0) | (ds_s > 0)
    overlap = _production_z_overlap(config)
    rad = int(np.ceil(overlap / down))
    if rad > 0:
        fg = ndi_cpu.binary_dilation(fg, iterations=rad)
    return fg, down


def _analysis_fg_mask(intensity_or_bitmask, config, wide_bitmask=None, sqrt_bitmask=None, log_fn=None):
    if intensity_or_bitmask is not None:
        return _build_skip_foreground_mask(intensity_or_bitmask, config, log_fn=log_fn)
    if wide_bitmask is not None and sqrt_bitmask is not None:
        fg, down = _bitmask_fg_envelope(wide_bitmask, sqrt_bitmask, config)
        if log_fn:
            frac = float(fg.mean()) if fg.size else 0.0
            log_fn(
                f"[{time.strftime('%H:%M:%S')}] Analysis fg envelope from bitmasks down={down} "
                f"({frac * 100:.1f}% of downsampled volume)"
            )
        return fg, down
    return None, 8


def _filter_analysis_cubes_by_fg(all_cubes, fg_mask, fg_down):
    return [cube for cube in all_cubes if _cube_intersects_fg(fg_mask, fg_down, cube)]


def _filter_analysis_cubes_by_seed(all_cubes, seed_labels, crop_origin=None):
    oz, oy, ox = _seed_crop_origin(crop_origin)
    kept = []
    for cube in all_cubes:
        sl = seed_labels[
            cube.z0 - oz : cube.z1 - oz,
            cube.y0 - oy : cube.y1 - oy,
            cube.x0 - ox : cube.x1 - ox,
        ]
        if sl.any():
            kept.append(cube)
    return kept


def _analysis_cubes_to_bounds(cubes):
    if not cubes:
        return np.empty((0, 6), dtype=np.int64)
    bounds = np.empty((len(cubes), 6), dtype=np.int64)
    for i, cube in enumerate(cubes):
        bounds[i] = (cube.z0, cube.z1, cube.y0, cube.y1, cube.x0, cube.x1)
    return bounds


def _iter_3d_cube_jobs(shape, cube_size, halo):
    z_max, y_max, x_max = (int(shape[0]), int(shape[1]), int(shape[2]))
    cube_size = max(8, int(cube_size))
    halo = max(0, int(halo))
    z = 0
    while z < z_max:
        y = 0
        while y < y_max:
            x = 0
            while x < x_max:
                ins_z0, ins_z1 = z, min(z_max, z + cube_size)
                ins_y0, ins_y1 = y, min(y_max, y + cube_size)
                ins_x0, ins_x1 = x, min(x_max, x + cube_size)
                load_z0 = max(0, ins_z0 - halo)
                load_z1 = min(z_max, ins_z1 + halo)
                load_y0 = max(0, ins_y0 - halo)
                load_y1 = min(y_max, ins_y1 + halo)
                load_x0 = max(0, ins_x0 - halo)
                load_x1 = min(x_max, ins_x1 + halo)
                valid_z0 = ins_z0 - load_z0
                valid_y0 = ins_y0 - load_y0
                valid_x0 = ins_x0 - load_x0
                valid_z1 = valid_z0 + (ins_z1 - ins_z0)
                valid_y1 = valid_y0 + (ins_y1 - ins_y0)
                valid_x1 = valid_x0 + (ins_x1 - ins_x0)
                yield _MaskJob(
                    load_z0,
                    load_z1,
                    load_y0,
                    load_y1,
                    load_x0,
                    load_x1,
                    valid_z0,
                    valid_z1,
                    valid_y0,
                    valid_y1,
                    valid_x0,
                    valid_x1,
                    ins_z0,
                    ins_z1,
                    ins_y0,
                    ins_y1,
                    ins_x0,
                    ins_x1,
                )
                x += cube_size
            y += cube_size
        z += cube_size


def _iter_xy_tiles(y_max, x_max, tile_size, halo):
    y = 0
    while y < y_max:
        x = 0
        while x < x_max:
            load_y0 = max(0, y - halo)
            load_y1 = min(y_max, y + tile_size + halo)
            load_x0 = max(0, x - halo)
            load_x1 = min(x_max, x + tile_size + halo)
            ins_y0, ins_y1 = y, min(y_max, y + tile_size)
            ins_x0, ins_x1 = x, min(x_max, x + tile_size)
            valid_y0 = ins_y0 - load_y0
            valid_x0 = ins_x0 - load_x0
            valid_y1 = valid_y0 + (ins_y1 - ins_y0)
            valid_x1 = valid_x0 + (ins_x1 - ins_x0)
            yield (
                load_y0,
                load_y1,
                load_x0,
                load_x1,
                ins_y0,
                ins_y1,
                ins_x0,
                ins_x1,
                valid_y0,
                valid_y1,
                valid_x0,
                valid_x1,
            )
            x += tile_size
        y += tile_size


def _otsu_subsample_volume(img, factor, config=None):
    """Fast strided subsample for global Otsu (parallel Z copy when large)."""
    factor = int(factor)
    arr = np.asarray(img)
    if factor <= 1:
        if arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"]:
            return arr
        return np.ascontiguousarray(arr, dtype=np.float32)
    view = arr[::factor, ::factor, ::factor]
    workers = _production_worker_count(config) if config else 1
    z2 = view.shape[0]
    if workers <= 1 or z2 < 16:
        return np.ascontiguousarray(view, dtype=np.float32)
    out = np.empty(view.shape, dtype=np.float32)
    z_step = max(1, (z2 + workers - 1) // workers)

    def _copy_z_block(z0):
        z1 = min(z2, z0 + z_step)
        out[z0:z1] = view[z0:z1]

    with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
        list(executor.map(_copy_z_block, range(0, z2, z_step)))
    return out


def _write_gpu_uint8_mask_to_host(host_arr, insert_z, insert_y, insert_x, gpu_arr):
    host_view = host_arr[insert_z, insert_y, insert_x]
    np.bitwise_or(host_view, cp.asnumpy(gpu_arr), out=host_view)


def _write_gpu_uint8_add_to_host(host_arr, insert_z, insert_y, insert_x, gpu_arr):
    host_view = host_arr[insert_z, insert_y, insert_x]
    np.add(host_view, cp.asnumpy(gpu_arr), out=host_view, casting="unsafe")


def _gpu_write_ladder_masks(
    chunk_gpu,
    valid_z,
    valid_y,
    valid_x,
    insert_z,
    insert_y,
    insert_x,
    wide_sigmas,
    sqrt_sigmas,
    wide_thrs,
    sqrt_thrs,
    wide_bitmask,
    sqrt_bitmask,
    wide_level_map,
    sqrt_level_map,
    wide_ladder,
    sqrt_ladder,
    use_bitmask,
    config,
):
    valid_shape = chunk_gpu[valid_z, valid_y, valid_x].shape

    # Build per-voxel density map for this chunk from config-stored density map
    density_chunk = None
    density_factor = float(config.get("DENSITY_THRESHOLD_FACTOR", 0.3))
    density_map = config.get("_DENSITY_MAP")
    density_stride = int(config.get("_DENSITY_MAP_STRIDE", config.get("DENSITY_DOWNSAMPLE", 8)))
    if density_map is not None and density_factor > 0 and density_map.size > 0:
        # Global Z range for this chunk's valid region: insert_z gives global coordinates
        gz0 = int(insert_z.start)
        gz1 = int(insert_z.stop)
        gy0 = int(insert_y.start)
        gy1 = int(insert_y.stop)
        gx0 = int(insert_x.start)
        gx1 = int(insert_x.stop)
        dz0 = gz0 // density_stride
        dz1 = (gz1 + density_stride - 1) // density_stride
        dy0 = gy0 // density_stride
        dy1 = (gy1 + density_stride - 1) // density_stride
        dx0 = gx0 // density_stride
        dx1 = (gx1 + density_stride - 1) // density_stride
        dshape = density_map.shape
        dz0, dz1 = max(0, dz0), min(dshape[0], dz1)
        dy0, dy1 = max(0, dy0), min(dshape[1], dy1)
        dx0, dx1 = max(0, dx0), min(dshape[2], dx1)
        if dz0 < dz1 and dy0 < dy1 and dx0 < dx1:
            coarse_slab = density_map[dz0:dz1, dy0:dy1, dx0:dx1]
            z_repeat = max(1, (gz1 - gz0) // (dz1 - dz0))
            y_repeat = max(1, (gy1 - gy0) // (dy1 - dy0))
            x_repeat = max(1, (gx1 - gx0) // (dx1 - dx0))
            up = np.repeat(np.repeat(np.repeat(
                coarse_slab, z_repeat, axis=0), y_repeat, axis=1), x_repeat, axis=2)
            # Crop to exact valid shape
            up = up[:valid_shape[0], :valid_shape[1], :valid_shape[2]]
            if up.shape == valid_shape:
                density_chunk = cp.asarray(up, dtype=cp.float32)
            del up

    wide_bm_gpu = cp.zeros(valid_shape, dtype=cp.uint8)
    wide_lm_gpu = cp.zeros(valid_shape, dtype=cp.uint8)
    local_otsu_data = config.get("_LOCAL_OTSU_MAPS")
    for idx, sigma in enumerate(wide_sigmas):
        intensity = _base_intensity_from_blur_sigma(chunk_gpu, sigma, config)
        if local_otsu_data is not None and idx < len(local_otsu_data["wide_maps"]):
            # Local Otsu: per-voxel threshold from block map
            thr_gpu = _get_local_threshold_for_chunk(
                insert_z, insert_y, insert_x,
                local_otsu_data["wide_maps"][idx],
                local_otsu_data["otsu_factor"],
                valid_shape
            )
            if density_chunk is not None:
                factor = 1.0 + density_factor * (density_chunk - 0.5)
                valid = (intensity[valid_z, valid_y, valid_x] > thr_gpu * factor)
            else:
                valid = (intensity[valid_z, valid_y, valid_x] > thr_gpu)
            del thr_gpu
        else:
            thr = float(wide_thrs[idx])
            if density_chunk is not None:
                # Per-voxel adaptive threshold
                factor = 1.0 + density_factor * (density_chunk - 0.5)
                valid = (intensity[valid_z, valid_y, valid_x] > thr * factor)
            else:
                valid = (intensity > thr)[valid_z, valid_y, valid_x]
        del intensity
        wide_bm_gpu |= (valid.astype(cp.uint8) << idx)
        wide_lm_gpu += valid.astype(cp.uint8)
        del valid
    if use_bitmask:
        _write_gpu_uint8_mask_to_host(wide_bitmask, insert_z, insert_y, insert_x, wide_bm_gpu)
        if wide_level_map is not None:
            _write_gpu_uint8_add_to_host(wide_level_map, insert_z, insert_y, insert_x, wide_lm_gpu)
    else:
        wide_bm_np = cp.asnumpy(wide_bm_gpu)
        for idx in range(len(wide_sigmas)):
            wide_ladder[idx][insert_z, insert_y, insert_x] = (wide_bm_np >> idx) & 1
    del wide_bm_gpu, wide_lm_gpu
    _free_gpu_pool()

    sqrt_bm_gpu = cp.zeros(valid_shape, dtype=cp.uint8)
    sqrt_lm_gpu = cp.zeros(valid_shape, dtype=cp.uint8)
    sqrt_weight = float(config.get("SQRT_UNSHARP_WEIGHT", config.get("UNSHARP_WEIGHT", 1.0)))
    sqrt_img = cp.sqrt(chunk_gpu)
    del chunk_gpu
    _free_gpu_pool()
    for idx, sigma in enumerate(sqrt_sigmas):
        blur_sqrt = ndi_cp.gaussian_filter(sqrt_img, sigma=float(sigma))
        cp.multiply(blur_sqrt, sqrt_weight, out=blur_sqrt)
        cp.subtract(sqrt_img, blur_sqrt, out=blur_sqrt)
        cp.maximum(blur_sqrt, 0, out=blur_sqrt)
        cp.square(blur_sqrt, out=blur_sqrt)
        if local_otsu_data is not None and idx < len(local_otsu_data["sqrt_maps"]):
            # Local Otsu: per-voxel threshold from block map
            thr_gpu = _get_local_threshold_for_chunk(
                insert_z, insert_y, insert_x,
                local_otsu_data["sqrt_maps"][idx],
                local_otsu_data["otsu_factor"],
                valid_shape
            )
            if density_chunk is not None:
                factor = 1.0 + density_factor * (density_chunk - 0.5)
                valid = (blur_sqrt[valid_z, valid_y, valid_x] > thr_gpu * factor)
            else:
                valid = (blur_sqrt[valid_z, valid_y, valid_x] > thr_gpu)
            del thr_gpu
        else:
            thr = float(sqrt_thrs[idx])
            if density_chunk is not None:
                factor = 1.0 + density_factor * (density_chunk - 0.5)
                valid = (blur_sqrt[valid_z, valid_y, valid_x] > thr * factor)
            else:
                valid = (blur_sqrt > thr)[valid_z, valid_y, valid_x]
        sqrt_bm_gpu |= (valid.astype(cp.uint8) << idx)
        sqrt_lm_gpu += valid.astype(cp.uint8)
        del valid, blur_sqrt
    del sqrt_img
    if use_bitmask:
        _write_gpu_uint8_mask_to_host(sqrt_bitmask, insert_z, insert_y, insert_x, sqrt_bm_gpu)
        if sqrt_level_map is not None:
            _write_gpu_uint8_add_to_host(sqrt_level_map, insert_z, insert_y, insert_x, sqrt_lm_gpu)
    else:
        sqrt_bm_np = cp.asnumpy(sqrt_bm_gpu)
        for idx in range(len(sqrt_sigmas)):
            sqrt_ladder[idx][insert_z, insert_y, insert_x] = (sqrt_bm_np >> idx) & 1
    del sqrt_bm_gpu, sqrt_lm_gpu


@dataclass(frozen=True)
class _MaskJob:
    z_start: int
    z_end: int
    load_y0: int
    load_y1: int
    load_x0: int
    load_x1: int
    valid_z0: int
    valid_z1: int
    valid_y0: int
    valid_y1: int
    valid_x0: int
    valid_x1: int
    insert_z0: int
    insert_z1: int
    insert_y0: int
    insert_y1: int
    insert_x0: int
    insert_x1: int


def _production_parallel_mask_build(config, n_jobs):
    mode = config.get("PRODUCTION_PARALLEL_MASK_BUILD")
    if mode is False:
        return False
    if mode is True:
        return n_jobs >= 2
    return n_jobs >= 4 and _production_worker_count(config) > 1


def _production_mask_backend(config, n_jobs):
    backend = str(config.get("PRODUCTION_MASK_BACKEND") or "auto").lower()
    if backend in ("cpu", "parallel", "cpu_parallel"):
        return "cpu"
    if backend == "cv2":
        return "cv2"
    if backend == "cpp":
        return "cpp"
    return "gpu"


def _build_mask_job_list(shape, config):
    overlap = _production_z_overlap(config)
    xy_halo = overlap

    if _production_use_cube_chunks(config, shape):
        cube_size = _production_gpu_cube_size(config, shape)
        jobs = list(_iter_3d_cube_jobs(shape, cube_size, overlap))
        nz = _count_3d_grid(shape[0], cube_size)
        ny = _count_3d_grid(shape[1], cube_size)
        nx = _count_3d_grid(shape[2], cube_size)
        load_edge = cube_size + 2 * overlap
        meta = {
            "mode": "cube",
            "cube_size": cube_size,
            "halo": overlap,
            "load_edge": load_edge,
            "n_cubes": len(jobs),
            "grid_z": nz,
            "grid_y": ny,
            "grid_x": nx,
        }
        return jobs, meta

    use_xy = _production_use_xy_tiles(config, shape)

    if use_xy:
        tile_size = _production_xy_tile_size(config)
        tile_y = min(shape[1], tile_size + 2 * xy_halo)
        tile_x = min(shape[2], tile_size + 2 * xy_halo)
        tile_shape = (shape[0], tile_y, tile_x)
        chunk_size = _production_gpu_chunk_size(config, tile_shape)
        max_span = _production_gpu_max_span(config, tile_shape)
        xy_tiles = list(_iter_xy_tiles(shape[1], shape[2], tile_size, xy_halo))
        z_chunks = list(_iter_z_chunks(shape[0], chunk_size, overlap, max_span=max_span))
        jobs = []
        for (
            load_y0,
            load_y1,
            load_x0,
            load_x1,
            ins_y0,
            ins_y1,
            ins_x0,
            ins_x1,
            valid_y0,
            valid_y1,
            valid_x0,
            valid_x1,
        ) in xy_tiles:
            for z_start, z_end, valid_start, valid_end, insert_start, insert_end in z_chunks:
                jobs.append(
                    _MaskJob(
                        z_start,
                        z_end,
                        load_y0,
                        load_y1,
                        load_x0,
                        load_x1,
                        valid_start,
                        valid_end,
                        valid_y0,
                        valid_y1,
                        valid_x0,
                        valid_x1,
                        insert_start,
                        insert_end,
                        ins_y0,
                        ins_y1,
                        ins_x0,
                        ins_x1,
                    )
                )
        meta = {
            "mode": "xy_tiled",
            "tile_size": tile_size,
            "chunk_size": chunk_size,
            "max_span": max_span,
            "n_tiles": len(xy_tiles),
            "n_z_chunks": len(z_chunks),
        }
        return jobs, meta

    chunk_size = _production_gpu_chunk_size(config, shape)
    max_span = _production_gpu_max_span(config, shape)
    z_chunks = list(_iter_z_chunks(shape[0], chunk_size, overlap, max_span=max_span))
    jobs = []
    for z_start, z_end, valid_start, valid_end, insert_start, insert_end in z_chunks:
        jobs.append(
            _MaskJob(
                z_start,
                z_end,
                0,
                shape[1],
                0,
                shape[2],
                valid_start,
                valid_end,
                0,
                shape[1],
                0,
                shape[2],
                insert_start,
                insert_end,
                0,
                shape[1],
                0,
                shape[2],
            )
        )
    meta = {
        "mode": "z_chunked",
        "chunk_size": chunk_size,
        "max_span": max_span,
        "n_tiles": 1,
        "n_z_chunks": len(z_chunks),
    }
    return jobs, meta


def _gaussian_blur_slice_2d(slice_2d, sigma):
    """cv2 GaussianBlur on a single 2D float32 slice (fast, optimized)."""
    import cv2
    return cv2.GaussianBlur(slice_2d, (0, 0), sigma)


def _base_intensity_from_blur_sigma_cv2(img_3d, blur_sigma, config):
    """Per-slice cv2 GaussianBlur + unsharp, same logic as _base_intensity_from_blur_sigma_cpu."""
    Z = img_3d.shape[0]
    bg = np.empty_like(img_3d, dtype=np.float32)
    for z in range(Z):
        bg[z] = _gaussian_blur_slice_2d(img_3d[z], blur_sigma)
    intensity = np.maximum(img_3d - bg, 0).astype(np.float32)
    del bg
    if config.get("APPLY_GAUSSIAN_BLUR"):
        for z in range(Z):
            intensity[z] = _gaussian_blur_slice_2d(intensity[z], config["GAUSSIAN_BLUR_SIGMA"])
    if config.get("APPLY_MEDIAN_FILTER"):
        for z in range(Z):
            intensity[z] = ndi_cpu.median_filter(intensity[z], size=config["MEDIAN_FILTER_SIZE"])
    if config.get("APPLY_LOG_TRANSFORM"):
        intensity = np.log1p(intensity)
    if config.get("APPLY_SQRT_TRANSFORM"):
        intensity = np.sqrt(intensity)
    return intensity


# ---- C++ FIR gaussian blur (mask_ladders_fast.dll) ----
_CPP_MASK_DLL = None

def _try_import_mask_ladders_cpp():
    global _CPP_MASK_DLL
    if _CPP_MASK_DLL is False:
        return None
    if _CPP_MASK_DLL is None:
        try:
            import ctypes, os
            dll_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "mask_ladders_fast.dll")
            if not os.path.isfile(dll_path):
                _CPP_MASK_DLL = False
                return None
            dll = ctypes.CDLL(dll_path)
            dml = dll  # shorthand
            dml.gaussian_blur_2d.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
            ]
            dml.gaussian_blur_2d.restype = None
            dml.base_intensity_slice.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
            ]
            dml.base_intensity_slice.restype = None
            dml.sqrt_unsharp_slice.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
            ]
            dml.sqrt_unsharp_slice.restype = None
            _CPP_MASK_DLL = dml
        except Exception:
            _CPP_MASK_DLL = False
            return None
    return _CPP_MASK_DLL


def _base_intensity_from_blur_sigma_cpp(img_3d, blur_sigma, config):
    """C++ FIR gaussian blur + unsharp per slice."""
    dll = _try_import_mask_ladders_cpp()
    if dll is None:
        raise ImportError("mask_ladders_fast.dll not available")
    Z = img_3d.shape[0]
    result = np.empty_like(img_3d, dtype=np.float32)
    weight = float(config.get("UNSHARP_WEIGHT", 1.0))
    for z in range(Z):
        src = np.asarray(img_3d[z], dtype=np.float32, order='C')
        dst = np.empty_like(src)
        dll.base_intensity_slice(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            src.shape[0], src.shape[1], blur_sigma, weight,
        )
        result[z] = dst
    return result


def _sqrt_unsharp_intensity_cpp(img_3d, blur_sigma, config):
    """C++ FIR sqrt unsharp per slice."""
    dll = _try_import_mask_ladders_cpp()
    if dll is None:
        raise ImportError("mask_ladders_fast.dll not available")
    Z = img_3d.shape[0]
    result = np.empty_like(img_3d, dtype=np.float32)
    weight = float(config.get("UNSHARP_WEIGHT", config.get("SQRT_UNSHARP_WEIGHT", 1.0)))
    for z in range(Z):
        src = np.asarray(img_3d[z], dtype=np.float32, order='C')
        dst = np.empty_like(src)
        dll.sqrt_unsharp_slice(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            src.shape[0], src.shape[1], blur_sigma, weight,
        )
        result[z] = dst
    return result


def _write_mask_job_cpp(job, chunk, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config):
    """Write mask ladders using C++ FIR gaussian blur."""
    wide_bitmask, sqrt_bitmask, wide_level_map, sqrt_level_map, wide_ladder, sqrt_ladder, use_bitmask = arrays
    vz = slice(job.valid_z0, job.valid_z1)
    vy = slice(job.valid_y0, job.valid_y1)
    vx = slice(job.valid_x0, job.valid_x1)
    iz = slice(job.insert_z0, job.insert_z1)
    iy = slice(job.insert_y0, job.insert_y1)
    ix = slice(job.insert_x0, job.insert_x1)
    for idx, sigma in enumerate(wide_sigmas):
        intensity = _base_intensity_from_blur_sigma_cpp(chunk, sigma, config)
        valid = (intensity > wide_thrs[idx])[vz, vy, vx]
        del intensity
        if use_bitmask:
            wide_bitmask[iz, iy, ix] |= (valid.astype(np.uint8) << idx)
            if wide_level_map is not None:
                wide_level_map[iz, iy, ix] += valid.astype(np.uint8)
        else:
            wide_ladder[idx][iz, iy, ix] = valid
    for idx, sigma in enumerate(sqrt_sigmas):
        intensity = _sqrt_unsharp_intensity_cpp(chunk, sigma, config)
        valid = (intensity > sqrt_thrs[idx])[vz, vy, vx]
        del intensity
        if use_bitmask:
            sqrt_bitmask[iz, iy, ix] |= (valid.astype(np.uint8) << idx)
            if sqrt_level_map is not None:
                sqrt_level_map[iz, iy, ix] += valid.astype(np.uint8)
        else:
            sqrt_ladder[idx][iz, iy, ix] = valid


def _run_mask_job_cpp(job, img_cpu, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config):
    """Mask job using C++ FIR gaussian blur."""
    chunk = np.asarray(
        img_cpu[job.z_start : job.z_end, job.load_y0 : job.load_y1, job.load_x0 : job.load_x1],
        dtype=np.uint8,
    ).astype(np.float32, copy=False)
    _write_mask_job_cpp(job, chunk, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config)


def _sqrt_unsharp_intensity_cv2(img_3d, blur_sigma, config):
    """Per-slice cv2 sqrt unsharp mask."""
    weight = float(config.get("UNSHARP_WEIGHT", config.get("SQRT_UNSHARP_WEIGHT", 1.0)))
    Z = img_3d.shape[0]
    sqrt_img = np.sqrt(np.maximum(img_3d, 0))
    blur = np.empty_like(sqrt_img, dtype=np.float32)
    for z in range(Z):
        blur[z] = _gaussian_blur_slice_2d(sqrt_img[z], blur_sigma)
    unsharp = np.maximum(sqrt_img - weight * blur, 0)
    del blur, sqrt_img
    return np.square(unsharp)


def _base_intensity_from_blur_sigma_cpu(img, blur_sigma, config):
    bg = ndi_cpu.gaussian_filter(img, sigma=float(blur_sigma), axes=[1, 2])
    intensity = np.maximum(img - bg, 0).astype(np.float32)
    del bg
    if config["APPLY_GAUSSIAN_BLUR"]:
        intensity = ndi_cpu.gaussian_filter(intensity, sigma=config["GAUSSIAN_BLUR_SIGMA"], axes=[1, 2])
    if config["APPLY_MEDIAN_FILTER"]:
        intensity = ndi_cpu.median_filter(intensity, size=config["MEDIAN_FILTER_SIZE"])
    if config["APPLY_LOG_TRANSFORM"]:
        intensity = np.log1p(intensity)
    if config["APPLY_SQRT_TRANSFORM"]:
        intensity = np.sqrt(intensity)
    return intensity


def _sqrt_unsharp_intensity_cpu(img, blur_sigma, config):
    sqrt_weight = float(config.get("SQRT_UNSHARP_WEIGHT", config.get("UNSHARP_WEIGHT", 1.0)))
    sqrt_img = np.sqrt(img)
    blur_sqrt = ndi_cpu.gaussian_filter(sqrt_img, sigma=float(blur_sigma), axes=[1, 2])
    unsharp = np.maximum(sqrt_img - sqrt_weight * blur_sqrt, 0)
    del sqrt_img, blur_sqrt
    return np.square(unsharp).astype(np.float32)


def _write_mask_job_cpu(job, chunk, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config):
    wide_bitmask, sqrt_bitmask, wide_level_map, sqrt_level_map, wide_ladder, sqrt_ladder, use_bitmask = arrays
    vz = slice(job.valid_z0, job.valid_z1)
    vy = slice(job.valid_y0, job.valid_y1)
    vx = slice(job.valid_x0, job.valid_x1)
    iz = slice(job.insert_z0, job.insert_z1)
    iy = slice(job.insert_y0, job.insert_y1)
    ix = slice(job.insert_x0, job.insert_x1)
    for idx, sigma in enumerate(wide_sigmas):
        intensity = _base_intensity_from_blur_sigma_cpu(chunk, sigma, config)
        valid = (intensity > wide_thrs[idx])[vz, vy, vx]
        del intensity
        if use_bitmask:
            wide_bitmask[iz, iy, ix] |= (valid.astype(np.uint8) << idx)
            if wide_level_map is not None:
                wide_level_map[iz, iy, ix] += valid.astype(np.uint8)
        else:
            wide_ladder[idx][iz, iy, ix] = valid
    for idx, sigma in enumerate(sqrt_sigmas):
        intensity = _sqrt_unsharp_intensity_cpu(chunk, sigma, config)
        valid = (intensity > sqrt_thrs[idx])[vz, vy, vx]
        del intensity
        if use_bitmask:
            sqrt_bitmask[iz, iy, ix] |= (valid.astype(np.uint8) << idx)
            if sqrt_level_map is not None:
                sqrt_level_map[iz, iy, ix] += valid.astype(np.uint8)
        else:
            sqrt_ladder[idx][iz, iy, ix] = valid


def _write_mask_job_cv2(job, chunk, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config):
    """Write mask ladders using cv2 per-slice GaussianBlur."""
    wide_bitmask, sqrt_bitmask, wide_level_map, sqrt_level_map, wide_ladder, sqrt_ladder, use_bitmask = arrays
    vz = slice(job.valid_z0, job.valid_z1)
    vy = slice(job.valid_y0, job.valid_y1)
    vx = slice(job.valid_x0, job.valid_x1)
    iz = slice(job.insert_z0, job.insert_z1)
    iy = slice(job.insert_y0, job.insert_y1)
    ix = slice(job.insert_x0, job.insert_x1)
    for idx, sigma in enumerate(wide_sigmas):
        intensity = _base_intensity_from_blur_sigma_cv2(chunk, sigma, config)
        valid = (intensity > wide_thrs[idx])[vz, vy, vx]
        del intensity
        if use_bitmask:
            wide_bitmask[iz, iy, ix] |= (valid.astype(np.uint8) << idx)
            if wide_level_map is not None:
                wide_level_map[iz, iy, ix] += valid.astype(np.uint8)
        else:
            wide_ladder[idx][iz, iy, ix] = valid
    for idx, sigma in enumerate(sqrt_sigmas):
        intensity = _sqrt_unsharp_intensity_cv2(chunk, sigma, config)
        valid = (intensity > sqrt_thrs[idx])[vz, vy, vx]
        del intensity
        if use_bitmask:
            sqrt_bitmask[iz, iy, ix] |= (valid.astype(np.uint8) << idx)
            if sqrt_level_map is not None:
                sqrt_level_map[iz, iy, ix] += valid.astype(np.uint8)
        else:
            sqrt_ladder[idx][iz, iy, ix] = valid


def _run_mask_job_cv2(job, img_cpu, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config):
    """Mask job using cv2 GaussianBlur per slice (ThreadPool-safe, no GPU/scipy)."""
    chunk = np.asarray(
        img_cpu[job.z_start : job.z_end, job.load_y0 : job.load_y1, job.load_x0 : job.load_x1],
        dtype=np.uint8,
    ).astype(np.float32, copy=False)
    _write_mask_job_cv2(job, chunk, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config)


def _run_mask_job_cpu(job, img_cpu, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config):
    chunk = np.asarray(
        img_cpu[job.z_start : job.z_end, job.load_y0 : job.load_y1, job.load_x0 : job.load_x1],
        dtype=np.uint8,
    ).astype(np.float32, copy=False)
    _write_mask_job_cpu(job, chunk, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config)


def _run_mask_job_gpu(job, img_cpu, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config):
    with _gpu_semaphore:
        chunk_gpu = cp.asarray(
            img_cpu[job.z_start : job.z_end, job.load_y0 : job.load_y1, job.load_x0 : job.load_x1],
            dtype=cp.uint8,
        ).astype(cp.float32)
        wide_bitmask, sqrt_bitmask, wide_level_map, sqrt_level_map, wide_ladder, sqrt_ladder, use_bitmask = arrays
        _gpu_write_ladder_masks(
            chunk_gpu,
            slice(job.valid_z0, job.valid_z1),
            slice(job.valid_y0, job.valid_y1),
            slice(job.valid_x0, job.valid_x1),
            slice(job.insert_z0, job.insert_z1),
            slice(job.insert_y0, job.insert_y1),
            slice(job.insert_x0, job.insert_x1),
            wide_sigmas,
            sqrt_sigmas,
            wide_thrs,
            sqrt_thrs,
            wide_bitmask,
            sqrt_bitmask,
            wide_level_map,
            sqrt_level_map,
            wide_ladder,
            sqrt_ladder,
            use_bitmask,
            config,
        )
        del chunk_gpu


def _load_mask_job_chunk(job, img_cpu):
    return np.asarray(
        img_cpu[job.z_start : job.z_end, job.load_y0 : job.load_y1, job.load_x0 : job.load_x1],
        dtype=np.uint8,
    )


def _run_mask_job_gpu_from_chunk(job, chunk_cpu, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config):
    with _gpu_semaphore:
        chunk_gpu = cp.asarray(chunk_cpu, dtype=cp.uint8).astype(cp.float32)
        wide_bitmask, sqrt_bitmask, wide_level_map, sqrt_level_map, wide_ladder, sqrt_ladder, use_bitmask = arrays
        _gpu_write_ladder_masks(
            chunk_gpu,
            slice(job.valid_z0, job.valid_z1),
            slice(job.valid_y0, job.valid_y1),
            slice(job.valid_x0, job.valid_x1),
            slice(job.insert_z0, job.insert_z1),
            slice(job.insert_y0, job.insert_y1),
            slice(job.insert_x0, job.insert_x1),
            wide_sigmas,
            sqrt_sigmas,
            wide_thrs,
            sqrt_thrs,
            wide_bitmask,
            sqrt_bitmask,
            wide_level_map,
            sqrt_level_map,
            wide_ladder,
            sqrt_ladder,
            use_bitmask,
            config,
        )
        del chunk_gpu


def _execute_mask_jobs(
    jobs,
    img_cpu,
    wide_sigmas,
    sqrt_sigmas,
    wide_thrs,
    sqrt_thrs,
    wide_bitmask,
    sqrt_bitmask,
    wide_level_map,
    sqrt_level_map,
    wide_ladder,
    sqrt_ladder,
    use_bitmask,
    config,
    log_fn=print,
):
    arrays = (
        wide_bitmask,
        sqrt_bitmask,
        wide_level_map,
        sqrt_level_map,
        wide_ladder,
        sqrt_ladder,
        use_bitmask,
    )
    backend = _production_mask_backend(config, len(jobs))
    workers = _production_worker_count(config)
    total = len(jobs)
    gpu_workers = _production_gpu_workers(config) if backend == "gpu" else 1
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Parallel mask build: backend={backend}, "
        f"workers={workers if backend in ('cpu', 'cv2', 'cpp') else gpu_workers}, jobs={total}"
    )
    done = 0
    done_lock = threading.Lock()
    t0 = time.time()
    progress_step = max(1, min(50, total // 20))
    if backend == "cpu":
        def _cpu_task(job):
            nonlocal done
            _run_mask_job_cpu(
                job, img_cpu, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config
            )
            with done_lock:
                done += 1
                current = done
            if current == 1 or current == total or current % progress_step == 0:
                elapsed = time.time() - t0
                rate = current / max(elapsed, 1e-6)
                eta = (total - current) / max(rate, 1e-6)
                log_fn(
                    f"[{time.strftime('%H:%M:%S')}] Mask jobs {current}/{total} "
                    f"({100.0 * current / total:.0f}%) ETA {eta / 60:.0f}m"
                )

        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            list(executor.map(_cpu_task, jobs))
    elif backend == "cv2":
        def _cv2_task(job):
            nonlocal done
            _run_mask_job_cv2(
                job, img_cpu, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config
            )
            with done_lock:
                done += 1
                current = done
            if current == 1 or current == total or current % progress_step == 0:
                elapsed = time.time() - t0
                rate = current / max(elapsed, 1e-6)
                eta = (total - current) / max(rate, 1e-6)
                log_fn(
                    f"[{time.strftime('%H:%M:%S')}] Mask jobs {current}/{total} "
                    f"({100.0 * current / total:.0f}%) ETA {eta / 60:.0f}m"
                )

        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            list(executor.map(_cv2_task, jobs))
    elif backend == "cpp":
        def _cpp_task(job):
            nonlocal done
            _run_mask_job_cpp(
                job, img_cpu, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config
            )
            with done_lock:
                done += 1
                current = done
            if current == 1 or current == total or current % progress_step == 0:
                elapsed = time.time() - t0
                rate = current / max(elapsed, 1e-6)
                eta = (total - current) / max(rate, 1e-6)
                log_fn(
                    f"[{time.strftime('%H:%M:%S')}] Mask jobs {current}/{total} "
                    f"({100.0 * current / total:.0f}%) ETA {eta / 60:.0f}m"
                )

        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            list(executor.map(_cpp_task, jobs))
    else:
        gpu_workers = _production_gpu_workers(config)
        _ensure_gpu_semaphore(gpu_workers)

        def _gpu_task(job):
            nonlocal done
            _run_mask_job_gpu(
                job, img_cpu, wide_sigmas, sqrt_sigmas, wide_thrs, sqrt_thrs, arrays, config
            )
            with done_lock:
                done += 1
                current = done
            if current == 1 or current == total or current % progress_step == 0:
                elapsed = time.time() - t0
                rate = current / max(elapsed, 1e-6)
                eta = (total - current) / max(rate, 1e-6)
                log_fn(
                    f"[{time.strftime('%H:%M:%S')}] Mask jobs {current}/{total} "
                    f"({100.0 * current / total:.0f}%) ETA {eta / 60:.0f}m"
                )

        with ThreadPoolExecutor(max_workers=gpu_workers) as executor:
            list(executor.map(_gpu_task, jobs))
        _free_gpu_pool()

    return time.time() - t0


def _fill_mask_ladders_chunked(
    img_cpu,
    shape,
    wide_sigmas,
    sqrt_sigmas,
    wide_thrs,
    sqrt_thrs,
    wide_bitmask,
    sqrt_bitmask,
    wide_level_map,
    sqrt_level_map,
    wide_ladder,
    sqrt_ladder,
    use_bitmask,
    config,
    log_fn=print,
):
    jobs, meta = _build_mask_job_list(shape, config)
    jobs, n_skipped = _filter_empty_mask_jobs(jobs, img_cpu, config, log_fn=log_fn)
    meta["jobs_skipped_empty"] = n_skipped
    if meta["mode"] == "cube":
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Cube GPU masks: edge={meta['cube_size']}, "
            f"halo={meta['halo']}, grid={meta['grid_z']}x{meta['grid_y']}x{meta['grid_x']}, "
            f"jobs={len(jobs)}"
            + (f", skipped_empty={n_skipped}" if n_skipped else "")
        )
    elif meta["mode"] == "xy_tiled":
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] XY-tiled masks: tile={meta['tile_size']}, "
            f"chunk={meta['chunk_size']}, max_span={meta['max_span']}, jobs={len(jobs)} "
            f"({meta['n_tiles']} tiles x {meta['n_z_chunks']} Z)"
            + (f", skipped_empty={n_skipped}" if n_skipped else "")
        )
    else:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Z-chunked masks: chunk={meta['chunk_size']}, "
            f"max_span={meta['max_span']}, jobs={len(jobs)}"
        )
    return _execute_mask_jobs(
        jobs,
        img_cpu,
        wide_sigmas,
        sqrt_sigmas,
        wide_thrs,
        sqrt_thrs,
        wide_bitmask,
        sqrt_bitmask,
        wide_level_map,
        sqrt_level_map,
        wide_ladder,
        sqrt_ladder,
        use_bitmask,
        config,
        log_fn=log_fn,
    )


def _volume_fits_gpu_otsu(img_cpu, config):
    peak = _production_gpu_peak_arrays(config)
    limit_gb = config.get("PRODUCTION_CUPY_MEM_LIMIT_GB")
    if limit_gb is None or float(limit_gb) <= 0:
        return int(np.prod(img_cpu.shape)) <= 256 ** 3
    limit_bytes = int(float(limit_gb) * 1024 ** 3 * 0.80)
    return int(np.prod(img_cpu.shape)) * 4 * peak <= limit_bytes


def _build_otsu_jobs(wide_sigmas, sqrt_sigmas, config):
    wide_states = [_StreamingOtsuState() for _ in wide_sigmas]
    sqrt_states = [_StreamingOtsuState() for _ in sqrt_sigmas]
    jobs = []
    for idx, sigma in enumerate(wide_sigmas):
        jobs.append((
            lambda chunk, sigma=sigma: _base_intensity_from_blur_sigma(chunk, sigma, config),
            wide_states[idx],
        ))
    for idx, sigma in enumerate(sqrt_sigmas):
        jobs.append((
            lambda chunk, sigma=sigma: _sqrt_unsharp_intensity(chunk, sigma, config),
            sqrt_states[idx],
        ))
    return jobs


def _gpu_otsu_thresholds_whole_volume(img_cpu, wide_sigmas, sqrt_sigmas, config):
    _configure_cupy_for_production(config)
    img = cp.asarray(img_cpu, dtype=cp.float32)
    wide_thrs = []
    for sigma in wide_sigmas:
        intensity = _base_intensity_from_blur_sigma(img, sigma, config)
        wide_thrs.append(float(otsu_threshold_gpu(intensity)))
        del intensity
        _maybe_free_gpu_pool(config)
    sqrt_thrs = []
    for sigma in sqrt_sigmas:
        intensity = _sqrt_unsharp_intensity(img, sigma, config)
        sqrt_thrs.append(float(otsu_threshold_gpu(intensity)))
        del intensity
        _maybe_free_gpu_pool(config)
    del img
    _free_gpu_pool()
    return wide_thrs, sqrt_thrs


def _compute_local_otsu_thresholds(img_otsu, wide_sigmas, sqrt_sigmas, config, log_fn=print):
    """Compute per-block Otsu thresholds, upsample to img_otsu shape.

    Returns:
        wide_thr_maps: list of 3D arrays (img_otsu shape), one per wide sigma
        sqrt_thr_maps: list of 3D arrays (img_otsu shape), one per sqrt sigma
        wide_thrs_mean: list of float — mean threshold per wide sigma
        sqrt_thrs_mean: list of float
        otsu_factor: int (for later upsample to full res)
    """
    _configure_cupy_for_production(config)
    block_size = int(config.get("LOCAL_OTSU_BLOCK_SIZE", 64))
    img_gpu = cp.asarray(img_otsu, dtype=cp.float32)
    shape = img_gpu.shape  # (Z', Y', X') — downsampled

    # Build block grid
    nz = max(1, (shape[0] + block_size - 1) // block_size)
    ny = max(1, (shape[1] + block_size - 1) // block_size)
    nx = max(1, (shape[2] + block_size - 1) // block_size)
    grid_shape = (nz, ny, nx)

    def _block_otsu_map(sigmas, intensity_fn):
        maps = []
        means = []
        for sigma in sigmas:
            intensity = intensity_fn(img_gpu, sigma, config).astype(cp.float32)
            thr_map = cp.zeros((nz, ny, nx), dtype=cp.float32)
            for bz in range(nz):
                z0 = bz * block_size
                z1 = min(z0 + block_size, shape[0])
                for by in range(ny):
                    y0 = by * block_size
                    y1 = min(y0 + block_size, shape[1])
                    for bx in range(nx):
                        x0 = bx * block_size
                        x1 = min(x0 + block_size, shape[2])
                        block = intensity[z0:z1, y0:y1, x0:x1]
                        if block.size > 0:
                            thr_map[bz, by, bx] = float(otsu_threshold_gpu(block))
            del intensity
            # Upsample block map to img_otsu shape using nearest neighbor
            z_repeat = max(1, shape[0] // nz)
            y_repeat = max(1, shape[1] // ny)
            x_repeat = max(1, shape[2] // nx)
            up_np = cp.asnumpy(thr_map)
            up = np.repeat(np.repeat(np.repeat(
                up_np, z_repeat, axis=0), y_repeat, axis=1), x_repeat, axis=2)
            up = up[:shape[0], :shape[1], :shape[2]]
            maps.append(up)
            means.append(float(thr_map.mean()))
        del thr_map
        return maps, means

    wide_thr_maps, wide_means = _block_otsu_map(wide_sigmas, _base_intensity_from_blur_sigma)
    sqrt_thr_maps, sqrt_means = _block_otsu_map(sqrt_sigmas, _sqrt_unsharp_intensity)
    del img_gpu
    _free_gpu_pool()

    log_fn(
        f"  Local Otsu: block_size={block_size}, grid={grid_shape}, "
        f"wide={[f'{m:.2f}' for m in wide_means]}, "
        f"sqrt={[f'{m:.2f}' for m in sqrt_means]}"
    )
    return wide_thr_maps, sqrt_thr_maps, wide_means, sqrt_means


def _get_local_threshold_for_chunk(
    insert_z, insert_y, insert_x, thr_map, otsu_factor, valid_shape
):
    """Slice from pre-upsampled full-resolution threshold map (fast)."""
    z0, z1 = int(insert_z.start), int(insert_z.stop)
    y0, y1 = int(insert_y.start), int(insert_y.stop)
    x0, x1 = int(insert_x.start), int(insert_x.stop)
    dz, dy, dx = valid_shape
    result = thr_map[z0:z1, y0:y1, x0:x1]
    result = result[:dz, :dy, :dx]
    return cp.asarray(np.ascontiguousarray(result), dtype=cp.float32)


def _compute_ladder_otsu_thresholds(img_cpu, wide_sigmas, sqrt_sigmas, config, log_fn=print):
    otsu_factor = _production_otsu_downsample_factor(config, img_cpu.shape)

    # Local Otsu mode
    if config.get("LOCAL_OTSU_ENABLED") and otsu_factor > 1:
        t0 = time.time()
        img_otsu = _otsu_subsample_volume(img_cpu, otsu_factor, config)
        wide_ds = _scale_blur_sigmas(wide_sigmas, otsu_factor)
        sqrt_ds = _scale_blur_sigmas(sqrt_sigmas, otsu_factor)
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Local Otsu (block={config.get('LOCAL_OTSU_BLOCK_SIZE', 64)}): "
            f"{img_cpu.shape} -> {img_otsu.shape}"
        )
        wide_maps, sqrt_maps, wide_means, sqrt_means = \
            _compute_local_otsu_thresholds(img_otsu, wide_ds, sqrt_ds, config, log_fn=log_fn)
        # Pre-upsample maps to full resolution ONCE (not per-chunk)
        full_shape = img_cpu.shape
        from math import ceil
        wide_full = []
        for m in wide_maps:
            zf = ceil(full_shape[0] / m.shape[0])
            yf = ceil(full_shape[1] / m.shape[1])
            xf = ceil(full_shape[2] / m.shape[2])
            up = np.repeat(np.repeat(np.repeat(m, zf, axis=0), yf, axis=1), xf, axis=2)
            wide_full.append(up[:full_shape[0], :full_shape[1], :full_shape[2]])
        sqrt_full = []
        for m in sqrt_maps:
            zf = ceil(full_shape[0] / m.shape[0])
            yf = ceil(full_shape[1] / m.shape[1])
            xf = ceil(full_shape[2] / m.shape[2])
            up = np.repeat(np.repeat(np.repeat(m, zf, axis=0), yf, axis=1), xf, axis=2)
            sqrt_full.append(up[:full_shape[0], :full_shape[1], :full_shape[2]])
        del wide_maps, sqrt_maps
        config["_LOCAL_OTSU_MAPS"] = {
            "wide_maps": wide_full,
            "sqrt_maps": sqrt_full,
            "otsu_factor": 1,  # already at full resolution
        }
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Local Otsu ready in {time.time() - t0:.1f}s "
            f"(mean wide={[f'{m:.2f}' for m in wide_means]})"
        )
        return wide_means, sqrt_means

    # Original global Otsu
    if otsu_factor > 1:
        t0 = time.time()
        img_otsu = _otsu_subsample_volume(img_cpu, otsu_factor, config)
        wide_ds = _scale_blur_sigmas(wide_sigmas, otsu_factor)
        sqrt_ds = _scale_blur_sigmas(sqrt_sigmas, otsu_factor)
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Otsu on downsample x{otsu_factor}: "
            f"{img_cpu.shape} -> {img_otsu.shape}"
        )
        if _volume_fits_gpu_otsu(img_otsu, config):
            wide_thrs, sqrt_thrs = _gpu_otsu_thresholds_whole_volume(
                img_otsu, wide_ds, sqrt_ds, config
            )
        else:
            jobs = _build_otsu_jobs(wide_ds, sqrt_ds, config)
            all_thrs = _streaming_otsu_threshold_batch(img_otsu, jobs, config)
            wide_thrs = all_thrs[: len(wide_ds)]
            sqrt_thrs = all_thrs[len(wide_ds) :]
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Otsu thresholds ready in {time.time() - t0:.1f}s "
            f"(downsample x{otsu_factor})"
        )
        return wide_thrs, sqrt_thrs

    t0 = time.time()
    jobs = _build_otsu_jobs(wide_sigmas, sqrt_sigmas, config)
    all_thrs = _streaming_otsu_threshold_batch(img_cpu, jobs, config)
    log_fn(f"[{time.strftime('%H:%M:%S')}] Otsu thresholds ready in {time.time() - t0:.1f}s")
    return all_thrs[: len(wide_sigmas)], all_thrs[len(wide_sigmas) :]


def _streaming_otsu_threshold(img_cpu, intensity_builder, config, log_fn=print):
    states = [_StreamingOtsuState()]
    thresholds = _streaming_otsu_threshold_batch(
        img_cpu, [(intensity_builder, states[0])], config
    )
    return thresholds[0]


def _streaming_otsu_threshold_batch(img_cpu, builders_and_states, config):
    stride = _production_otsu_sample_stride(config)
    chunk_size = _production_gpu_chunk_size(config, img_cpu.shape)
    overlap = _production_z_overlap(config)
    max_span = _production_gpu_max_span(config, img_cpu.shape)
    z_total = img_cpu.shape[0]

    for z_start, z_end, valid_start, valid_end, insert_start, insert_end in _iter_z_chunks(
        z_total, chunk_size, overlap, max_span=max_span
    ):
        chunk_gpu = cp.asarray(img_cpu[z_start:z_end], dtype=cp.float32)
        for builder, state in builders_and_states:
            intensity = builder(chunk_gpu)
            state.observe(_sample_intensity_stride(intensity, stride))
            del intensity
            _maybe_free_gpu_pool(config)
        del chunk_gpu
        _free_gpu_pool()

    for _, state in builders_and_states:
        state.prepare_histogram()

    for z_start, z_end, valid_start, valid_end, insert_start, insert_end in _iter_z_chunks(
        z_total, chunk_size, overlap, max_span=max_span
    ):
        chunk_gpu = cp.asarray(img_cpu[z_start:z_end], dtype=cp.float32)
        for builder, state in builders_and_states:
            intensity = builder(chunk_gpu)
            state.accumulate(_sample_intensity_stride(intensity, stride))
            del intensity
            _maybe_free_gpu_pool(config)
        del chunk_gpu
        _free_gpu_pool()

    return [state.threshold() for _, state in builders_and_states]


def _bitmask_level_mask(bitmask, level):
    return ((bitmask >> level) & 1).astype(bool)


def _voxels_per_bitmask_level(bitmask, n_levels):
    return [int(np.count_nonzero((bitmask >> level) & 1)) for level in range(n_levels)]


def _production_analysis_workers(config):
    if config.get("PRODUCTION_PARALLEL_ANALYSIS", True) is False:
        return 1
    return _production_worker_count(config)


def _production_minimal_retention(config):
    return bool(config.get("PRODUCTION_MINIMAL_RETENTION", True))


def _release_ladder_volumes(holder, *keys):
    if not holder:
        return
    for key in keys:
        if key in holder:
            holder[key] = None


def _production_label_chunk_z(config):
    return max(64, int(config.get("PRODUCTION_LABEL_CHUNK_Z") or 128))


def _bitmask_level_count_slice(bitmask_slice, n_levels):
    count = np.zeros(bitmask_slice.shape, dtype=np.uint8)
    for level in range(n_levels):
        count += (bitmask_slice >> level) & 1
    return count


def _bitmask_max_level_count(bitmask, n_levels, config):
    chunk_z = _production_ladder_hits_chunk_z(config)
    z_total = bitmask.shape[0]
    max_count = 0
    for z0 in range(0, z_total, chunk_z):
        z1 = min(z_total, z0 + chunk_z)
        max_count = max(max_count, int(_bitmask_level_count_slice(bitmask[z0:z1], n_levels).max()))
    return max_count


def _build_voxel_seed_from_bitmasks(
    wide_bitmask,
    sqrt_bitmask,
    n_wide,
    n_sqrt,
    min_wide,
    min_sqrt,
    config,
    fg_mask=None,
    fg_down=8,
    log_fn=None,
):
    config = config or {}
    shape = wide_bitmask.shape
    if _production_use_analysis_cubes(config, shape):
        cube_size = _production_analysis_cube_size(config, shape)
        all_cubes = list(_iter_analysis_cubes(shape, cube_size))
        if fg_mask is not None and _production_voxel_seed_fg_filter(config):
            active = _filter_analysis_cubes_by_fg(all_cubes, fg_mask, fg_down)
            active_tag = "fg-active"
        else:
            active = all_cubes
            active_tag = "all-cubes"
        meta = _analysis_cube_grid_meta(shape, cube_size)
        if log_fn:
            log_fn(
                f"[{time.strftime('%H:%M:%S')}] Analysis voxel_seed cubes edge={cube_size} "
                f"grid={meta['grid_z']}x{meta['grid_y']}x{meta['grid_x']}: "
                f"{len(active)}/{meta['n_total']} {active_tag}"
            )
        bounds = _analysis_cubes_to_bounds(active)
        if _production_use_numba(config):
            return _require_pipeline_numba().build_voxel_seed_cubes(
                wide_bitmask, sqrt_bitmask, n_wide, n_sqrt, min_wide, min_sqrt, bounds
            )
        voxel_seed = np.zeros(shape, dtype=bool)
        for cube in active:
            wide_count = _bitmask_level_count_slice(
                wide_bitmask[cube.z0 : cube.z1, cube.y0 : cube.y1, cube.x0 : cube.x1], n_wide
            )
            sqrt_count = _bitmask_level_count_slice(
                sqrt_bitmask[cube.z0 : cube.z1, cube.y0 : cube.y1, cube.x0 : cube.x1], n_sqrt
            )
            sl = (
                slice(cube.z0, cube.z1),
                slice(cube.y0, cube.y1),
                slice(cube.x0, cube.x1),
            )
            voxel_seed[sl] = (wide_count >= min_wide) & (sqrt_count >= min_sqrt)
        return voxel_seed

    if _production_use_numba(config):
        return _require_pipeline_numba().build_voxel_seed_from_bitmasks(
            wide_bitmask, sqrt_bitmask, n_wide, n_sqrt, min_wide, min_sqrt
        )

    workers = _production_analysis_workers(config)
    chunk_z = _production_ladder_hits_chunk_z(config)
    shape = wide_bitmask.shape
    z_total = shape[0]
    z_starts = list(range(0, z_total, chunk_z))
    voxel_seed = np.empty(shape, dtype=bool)

    def _seed_chunk(z0):
        z1 = min(z_total, z0 + chunk_z)
        wide_count = _bitmask_level_count_slice(wide_bitmask[z0:z1], n_wide)
        sqrt_count = _bitmask_level_count_slice(sqrt_bitmask[z0:z1], n_sqrt)
        return z0, z1, (wide_count >= min_wide) & (sqrt_count >= min_sqrt)

    if not _should_use_parallel_pool(len(z_starts), workers, config):
        for z0 in z_starts:
            z0, z1, chunk = _seed_chunk(z0)
            voxel_seed[z0:z1] = chunk
        return voxel_seed

    chunksize = _production_executor_chunksize(len(z_starts), workers)
    with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
        for z0, z1, chunk in executor.map(_seed_chunk, z_starts, chunksize=chunksize):
            voxel_seed[z0:z1] = chunk
    return voxel_seed


def _bincount_labels_parallel(labels, minlength, config):
    """Z-chunked label histogram without a full-volume ravel."""
    config = config or {}
    chunk_z = _production_ladder_hits_chunk_z(config)
    z_total = labels.shape[0]
    z_starts = list(range(0, z_total, chunk_z))
    if len(z_starts) < 2:
        return np.bincount(labels.ravel(), minlength=minlength)

    if _production_use_numba(config):
        z_starts_arr = np.arange(0, z_total, chunk_z, dtype=np.int64)
        return _require_pipeline_numba().bincount_labels(
            labels, z_starts_arr, chunk_z, minlength
        )

    workers = _production_analysis_workers(config)

    def _chunk_bincount(z0):
        z1 = min(z_total, z0 + chunk_z)
        flat = labels[z0:z1].ravel()
        idx = np.flatnonzero(flat)
        if idx.size == 0:
            return np.zeros(minlength, dtype=np.int64)
        return np.bincount(flat[idx], minlength=minlength)

    chunksize = _production_executor_chunksize(len(z_starts), workers)
    with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
        partials = list(executor.map(_chunk_bincount, z_starts, chunksize=chunksize))
    return _reduce_sum_arrays(partials)


_CC3D = None
_CC3D_FAST = None
_NUMBA = None


def _try_import_pipeline_numba():
    global _NUMBA
    if _NUMBA is False:
        return None
    if _NUMBA is None:
        try:
            import pipeline_numba as nb_mod

            _NUMBA = nb_mod
        except ImportError:
            _NUMBA = False
            return None
    return _NUMBA


def _require_pipeline_numba():
    nb = _try_import_pipeline_numba()
    if nb is None:
        raise ImportError(
            "PRODUCTION_USE_NUMBA is enabled but numba is not installed. "
            "Run: python -m pip install numba"
        )
    return nb


def _production_use_numba(config):
    if not (config or {}).get("PRODUCTION_USE_NUMBA", True):
        return False
    return _try_import_pipeline_numba() is not None


def _configure_numba_for_production(config, log_fn=print):
    if not _production_use_numba(config):
        return 0
    try:
        import numba

        threads = (config or {}).get("PRODUCTION_NUMBA_THREADS")
        if threads is None:
            threads = _production_worker_count(config)
        threads = max(1, int(threads))
        numba.set_num_threads(threads)
        if log_fn:
            log_fn(
                f"[{time.strftime('%H:%M:%S')}] Numba threads={threads} "
                f"(parallel kernels: voxel_seed, bincount, ladder_hits, remap)"
            )
        return threads
    except ImportError:
        return 0


def _stats_bitmask_voxel_counts(config):
    return bool((config or {}).get("PRODUCTION_STATS_BITMASK_VOXEL_COUNTS", False))


def _voxels_per_bitmask_level_fast(bitmask, n_levels, config=None):
    if not _stats_bitmask_voxel_counts(config):
        return [0] * n_levels
    return _voxels_per_bitmask_level(bitmask, n_levels)


def _try_import_cc3d():
    global _CC3D
    if _CC3D is False:
        return None
    if _CC3D is None:
        try:
            import cc3d as cc3d_mod

            _CC3D = cc3d_mod
        except ImportError:
            _CC3D = False
            return None
    return _CC3D


def _try_import_cc3d_fast():
    """Try to load the C DLL for 2D CC + Union-Find merge (cc3d_fast_mingw.dll)."""
    global _CC3D_FAST
    if _CC3D_FAST is False:
        return None
    if _CC3D_FAST is None:
        try:
            import ctypes, numpy as np, os
            dll_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "cpp", "cc3d_fast_mingw.dll")
            if not os.path.isfile(dll_path):
                _CC3D_FAST = False
                return None
            dll = ctypes.CDLL(dll_path)
            dll.label_2d_merge.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ]
            dll.label_2d_merge.restype = ctypes.POINTER(ctypes.c_int32)
            dll.free_labels.argtypes = [ctypes.POINTER(ctypes.c_int32)]
            dll.free_labels.restype = None
            dll.version.restype = ctypes.c_char_p
            _CC3D_FAST = dll
        except Exception:
            _CC3D_FAST = False
            return None
    return _CC3D_FAST


def _production_label_backend(config):
    backend = str((config or {}).get("PRODUCTION_LABEL_BACKEND") or "auto").lower()
    if backend == "auto":
        return "cc3d" if _try_import_cc3d() else "scipy"
    if backend in ("cc3d", "scipy", "2d_merge", "2d_merge_c"):
        return backend
    return "scipy"


def _production_cc3d_threads(config):
    threads = (config or {}).get("PRODUCTION_CC3D_THREADS")
    if threads is not None:
        return max(1, int(threads))
    return _production_worker_count(config or {})


def _seed_crop_origin(origin):
    if not origin:
        return 0, 0, 0
    return int(origin[0]), int(origin[1]), int(origin[2])


def _analysis_volumes_for_labels(labels, crop_origin, peak_intensity, voxel_seed):
    """Align peak intensity and voxel_seed to a (possibly cropped) label field."""
    if crop_origin is None:
        return peak_intensity, voxel_seed
    z0, y0, x0 = _seed_crop_origin(crop_origin)
    cz, cy, cx = labels.shape
    sl = (slice(z0, z0 + cz), slice(y0, y0 + cy), slice(x0, x0 + cx))
    return peak_intensity[sl], voxel_seed[sl]


def _production_defer_label_embed(config):
    return bool((config or {}).get("PRODUCTION_DEFER_LABEL_EMBED", True))


def _release_analysis_intermediates(*arrays):
    for arr in arrays:
        del arr


def _embed_crop_labels_zslab(full_shape, crop_labels, crop_origin, config, log_fn=print):
    """Embed cropped seed labels into full-shape memmap (avoids ~450 GB RAM zero fill)."""
    z0, y0, x0 = _seed_crop_origin(crop_origin)
    cz, cy, cx = crop_labels.shape
    z1, y1, x1 = z0 + cz, y0 + cy, x0 + cx
    chunk_z = max(64, int((config or {}).get("PRODUCTION_SAVE_LABEL_CHUNK_Z") or 256))
    cache_dir = (config or {}).get("PRODUCTION_MASK_CACHE_DIR") or (config or {}).get(
        "PRODUCTION_PROJECT_ROOT"
    )
    if not cache_dir:
        cache_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(
        cache_dir,
        f"_seed_labels_full_{os.getpid()}_{int(time.time())}.int32",
    )
    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Embed seed_labels crop -> full memmap "
            f"{tuple(int(s) for s in full_shape)} ({path})"
        )
    t0 = time.time()
    full_labels = np.memmap(path, dtype=np.int32, mode="w+", shape=tuple(int(s) for s in full_shape))
    crop_labels = np.asarray(crop_labels)
    z_starts = list(range(0, cz, chunk_z))
    workers = _production_save_label_workers(config)

    def _embed(zoff):
        z_end = min(cz, zoff + chunk_z)
        full_labels[z0 + zoff : z0 + z_end, y0:y1, x0:x1] = crop_labels[zoff:z_end]

    if not _should_use_parallel_pool(len(z_starts), workers, config):
        for zoff in z_starts:
            _embed(zoff)
    else:
        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            list(executor.map(_embed, z_starts))
    del crop_labels
    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Embed seed_labels done {time.time() - t0:.1f}s"
        )
    return full_labels


def _label_binary_volume_scipy(binary_mask, log_fn=None):
    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label scipy "
            f"monolithic shape={binary_mask.shape}"
        )
    labels, n = ndi_cpu.label(binary_mask)
    if labels.dtype != np.int32:
        labels = labels.astype(np.int32, copy=False)
    return labels, int(n), None


def _label_binary_volume_cc3d(binary_mask, config, log_fn=None):
    cc3d = _try_import_cc3d()
    if cc3d is None:
        raise ImportError("connected-components-3d (cc3d) is not installed")
    threads = _production_cc3d_threads(config)
    crop_seed = bool((config or {}).get("PRODUCTION_CC3D_CROP_SEED", True))
    full_shape = binary_mask.shape
    work_mask = binary_mask
    offset = (0, 0, 0, 0, 0, 0)
    if crop_seed:
        bbox = None
        if (config or {}).get("PRODUCTION_CC3D_USE_FG_BBOX", True):
            cached = (config or {}).get("_ANALYSIS_SEED_BBOX")
            if cached is not None:
                bbox = tuple(int(v) for v in cached)
        else:
            cached = (config or {}).get("_VOXEL_SEED_TIGHT_BBOX")
            if cached is not None:
                bbox = tuple(int(v) for v in cached)
        if bbox is None:
            bbox = _binary_mask_tight_bbox_chunked(binary_mask, config)
        if bbox is not None:
            z0, z1, y0, y1, x0, x1 = bbox
            if (z1 - z0, y1 - y0, x1 - x0) != full_shape:
                work_mask = binary_mask[z0:z1, y0:y1, x0:x1]
                offset = (z0, z1, y0, y1, x0, x1)
                if log_fn:
                    log_fn(
                        f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label cc3d crop "
                        f"{full_shape} -> {work_mask.shape}"
                    )
    if log_fn and offset == (0, 0, 0, 0, 0, 0):
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label cc3d "
            f"connectivity=6 binary_image=True threads={threads} shape={full_shape}"
        )
    prev_env = {
        key: os.environ.get(key)
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    try:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        if work_mask.dtype != bool:
            work_mask = work_mask.astype(bool, copy=False)
        cc_kwargs = {
            "connectivity": 6,
            "return_N": True,
            "out_dtype": np.int32,
            "binary_image": True,
        }
        t_cc = time.time()
        try:
            labels, n = cc3d.connected_components(work_mask, **cc_kwargs)
        except (TypeError, ValueError):
            cc_kwargs["out_dtype"] = np.uint32
            labels, n = cc3d.connected_components(work_mask, **cc_kwargs)
        if log_fn:
            log_fn(
                f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label cc3d core "
                f"{time.time() - t_cc:.1f}s shape={work_mask.shape}"
            )
        del work_mask
    finally:
        for key, value in prev_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    if labels.dtype != np.int32:
        labels = np.asarray(labels, dtype=np.int32)
    crop_origin = None
    if offset != (0, 0, 0, 0, 0, 0):
        z0, z1, y0, y1, x0, x1 = offset
        crop_origin = (z0, y0, x0)
        if log_fn:
            log_fn(
                f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label cc3d "
                f"connectivity=6 binary_image=True threads={threads} "
                f"crop_cc={int(n)} keep_crop={bool((config or {}).get('PRODUCTION_CC3D_KEEP_CROP_LABELS', True))}"
            )
        if not (config or {}).get("PRODUCTION_CC3D_KEEP_CROP_LABELS", True):
            full_labels = _embed_crop_labels_zslab(
                full_shape, labels, crop_origin, config, log_fn=log_fn
            )
            labels = full_labels
            crop_origin = None
    return labels, int(n), crop_origin


def _label_binary_volume_2d_merge(binary_mask, config, log_fn=None):
    """2D-connected components per slice + numpy-vectorised merge across Z.
    Uses cc3d per slice (faster than ndi.label) and vectorised Union-Find + relabel.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    Z, Y, X = binary_mask.shape
    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label 2d_merge "
            f"shape=({Z}, {Y}, {X})"
        )
    
    # Step 1: 2D CC per Z-slice using cc3d (parallel)
    t0 = time.time()
    labels = np.zeros_like(binary_mask, dtype=np.int32)
    cc3d_mod = _try_import_cc3d()
    
    def _label_slice(z):
        if not binary_mask[z].any():
            return z, 0
        if cc3d_mod is not None:
            labels_z, n = cc3d_mod.connected_components(binary_mask[z], connectivity=8, return_N=True)
            labels_z = np.asarray(labels_z, dtype=np.int32)
        else:
            labels_z, n = ndi_cpu.label(binary_mask[z])
        return z, labels_z, int(n) if isinstance(n, (int, np.integer)) else int(n)
    
    with ThreadPoolExecutor(max_workers=56) as pool:
        futures = [pool.submit(_label_slice, z) for z in range(Z)]
        offset = 1
        for future in as_completed(futures):
            z, labels_z, n = future.result()
            if n > 0:
                labels[z] = np.where(labels_z > 0, labels_z + offset - 1, 0)
                offset += n
    
    max_label = int(labels.max())
    t_label = time.time() - t0
    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label 2d_merge label "
            f"{t_label:.1f}s max_id={max_label}"
        )
    
    # Step 2: Collect all overlap pairs across Z
    t0 = time.time()
    all_pairs_list = []
    for z in range(Z - 1):
        overlap = binary_mask[z] & binary_mask[z + 1]
        if not overlap.any():
            continue
        lz = labels[z][overlap]
        lz1 = labels[z + 1][overlap]
        pairs = np.unique(np.column_stack([lz, lz1]), axis=0)
        all_pairs_list.append(pairs)
    
    if all_pairs_list:
        all_pairs = np.concatenate(all_pairs_list, axis=0)
        all_pairs = np.unique(all_pairs, axis=0)
        
        parent = np.arange(max_label + 1, dtype=np.int32)
        for a, b in all_pairs:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            while parent[b] != b:
                parent[b] = parent[parent[b]]
                b = parent[b]
            if a != b:
                parent[a] = b
    else:
        parent = np.arange(max_label + 1, dtype=np.int32)
    
    t_union = time.time() - t0
    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label 2d_merge union "
            f"{t_union:.1f}s"
        )
    
    # Step 3: Vectorised relabel
    t0 = time.time()
    roots = np.copy(parent)
    for _ in range(3):
        roots = parent[roots]
    
    unique_roots, inverse = np.unique(roots[1:], return_inverse=True)
    mapping = np.zeros(max_label + 1, dtype=np.int32)
    mapping[1:] = inverse + 1
    new_labels = mapping[labels]
    
    n_out = int(unique_roots.size)
    t_relabel = time.time() - t0
    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label 2d_merge relabel "
            f"{t_relabel:.1f}s n_out={n_out}"
        )
    
    return new_labels, n_out, None


def _label_binary_volume_2d_merge_c(binary_mask, config, log_fn=None):
    """2D CC per slice + Union-Find merge via C DLL (cc3d_fast_mingw.dll).

    4-connectivity 2D + 6-connectivity Z merge, OpenMP parallel per slice.
    """
    import ctypes

    dll = _try_import_cc3d_fast()
    if dll is None:
        raise ImportError("cc3d_fast C DLL not available")

    if binary_mask.dtype != np.uint8:
        mask_u8 = binary_mask.astype(np.uint8, copy=False)
    else:
        mask_u8 = binary_mask

    Z, Y, X = mask_u8.shape
    t0 = time.time()
    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label 2d_merge_c "
            f"shape=({Z}, {Y}, {X})"
        )

    ptr = mask_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    result_ptr = dll.label_2d_merge(ptr, Z, Y, X)
    if not result_ptr:
        raise MemoryError("cc3d_fast DLL returned NULL")

    arr = np.ctypeslib.as_array(result_ptr, shape=(Z * Y * X,)).reshape(Z, Y, X)
    labels = arr.copy()
    dll.free_labels(result_ptr)

    n_out = int(labels.max())
    t1 = time.time()
    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label 2d_merge_c "
            f"{t1 - t0:.1f}s n_out={n_out}"
        )
    return labels, n_out, None


def _label_binary_volume_fast(binary_mask, config, log_fn=None):
    """Single-pass 6-connected CC; cc3d (multi-thread) with scipy fallback or 2d_merge."""
    config = config or {}
    backend = _production_label_backend(config)
    if backend == "2d_merge":
        return _label_binary_volume_2d_merge(binary_mask, config, log_fn=log_fn)
    if backend == "2d_merge_c":
        try:
            return _label_binary_volume_2d_merge_c(binary_mask, config, log_fn=log_fn)
        except (ImportError, MemoryError) as e:
            if log_fn:
                log_fn(
                    f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label 2d_merge_c "
                    f"unavailable ({e}), falling back to scipy"
                )
            return _label_binary_volume_scipy(binary_mask, log_fn=log_fn)
    if backend == "cc3d":
        try:
            return _label_binary_volume_cc3d(binary_mask, config, log_fn=log_fn)
        except ImportError:
            if log_fn:
                log_fn(
                    f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label cc3d unavailable, "
                    "falling back to scipy"
                )
            return _label_binary_volume_scipy(binary_mask, log_fn=log_fn)
    return _label_binary_volume_scipy(binary_mask, log_fn=log_fn)


def _build_voxel_seed_parallel(wide_level_map, sqrt_level_map, min_wide, min_sqrt, config):
    config = config or {}
    workers = _production_analysis_workers(config)
    chunk_z = _production_ladder_hits_chunk_z(config)
    shape = wide_level_map.shape
    z_total = shape[0]
    z_starts = list(range(0, z_total, chunk_z))
    if workers <= 1 or len(z_starts) < 2:
        return (wide_level_map >= min_wide) & (sqrt_level_map >= min_sqrt)

    voxel_seed = np.empty(shape, dtype=bool)

    def _seed_chunk(z0):
        z1 = min(z_total, z0 + chunk_z)
        return z0, z1, (wide_level_map[z0:z1] >= min_wide) & (sqrt_level_map[z0:z1] >= min_sqrt)

    chunksize = _production_executor_chunksize(len(z_starts), workers)
    with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
        for z0, z1, chunk in executor.map(_seed_chunk, z_starts, chunksize=chunksize):
            voxel_seed[z0:z1] = chunk
    return voxel_seed


def _remap_labels_fg_inplace(labels, remap, config=None):
    """Remap only foreground voxels (O(fg) instead of O(volume))."""
    config = config or {}
    chunk_z = _production_ladder_hits_chunk_z(config)
    z_total = labels.shape[0]
    z_starts = list(range(0, z_total, chunk_z))
    workers = _production_analysis_workers(config)

    def _remap_chunk(z0):
        z1 = min(z_total, z0 + chunk_z)
        flat = labels[z0:z1].ravel()
        idx = np.flatnonzero(flat)
        if idx.size == 0:
            return
        labs = flat[idx]
        mapped = remap[labs]
        changed = mapped != labs
        if changed.any():
            flat[idx[changed]] = mapped[changed]

    if not _should_use_parallel_pool(len(z_starts), workers, config):
        for z0 in z_starts:
            _remap_chunk(z0)
        return

    chunksize = _production_executor_chunksize(len(z_starts), workers)
    with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
        list(executor.map(_remap_chunk, z_starts, chunksize=chunksize))


def _relabel_sequential_fg(labels):
    """Relabel to 1..N on foreground only; preserves C-order first-seen ids."""
    flat = labels.ravel()
    idx = np.flatnonzero(flat)
    if idx.size == 0:
        return labels, 0, {}
    labs = flat[idx]
    max_id = int(labs.max())
    first_seen = np.full(max_id + 1, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first_seen, labs, idx)
    present = np.flatnonzero(first_seen < np.iinfo(np.int64).max)
    order = np.argsort(first_seen[present], kind="mergesort")
    new_map = np.zeros(max_id + 1, dtype=np.int32)
    new_map[present[order]] = np.arange(1, present.size + 1, dtype=np.int32)
    flat[idx] = new_map[labs]
    return labels, int(present.size), {}


def _remap_labels_inplace_parallel(labels, remap, config):
    config = config or {}
    if labels.ndim == 3 and labels.size > 256**3:
        _remap_labels_fg_inplace(labels, remap, config)
        return
    if _production_use_numba(config):
        _require_pipeline_numba().remap_labels_inplace(labels, remap)
        return

    workers = _production_analysis_workers(config)
    chunk_z = _production_ladder_hits_chunk_z(config)
    z_total = labels.shape[0]
    z_starts = list(range(0, z_total, chunk_z))
    if workers <= 1 or len(z_starts) < 2:
        labels[:] = remap[labels]
        return

    def _remap_chunk(z0):
        z1 = min(z_total, z0 + chunk_z)
        sl = labels[z0:z1]
        sl[:] = remap[sl]

    chunksize = _production_executor_chunksize(len(z_starts), workers)
    with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
        list(executor.map(_remap_chunk, z_starts, chunksize=chunksize))


def _bitmask_level_overlap_chunk(seed_labels, bitmask, level, z0, z1, max_label):
    sl = seed_labels[z0:z1]
    if not sl.any():
        return np.zeros(max_label + 1, dtype=np.float64)
    flat_sl = sl.ravel()
    idx = np.flatnonzero(flat_sl)
    labs = flat_sl[idx]
    bm = bitmask[z0:z1].ravel()[idx]
    weights = ((bm >> level) & 1).astype(np.float64)
    return np.bincount(labs, weights=weights, minlength=max_label + 1)


def _bitmask_levels_overlap_chunk(seed_labels, bitmask, n_levels, z0, z1, max_label, config=None):
    """All bitmask levels for one Z-chunk (single seed/bitmask read)."""
    if _production_use_numba(config):
        return _require_pipeline_numba().bitmask_levels_overlap_chunk(
            seed_labels, bitmask, n_levels, z0, z1, max_label
        )
    sl = seed_labels[z0:z1]
    empty = np.zeros(max_label + 1, dtype=np.float64)
    if not sl.any():
        return tuple(empty for _ in range(n_levels))
    flat_sl = sl.ravel()
    idx = np.flatnonzero(flat_sl)
    labs = flat_sl[idx]
    bm = bitmask[z0:z1].ravel()[idx]
    return tuple(
        np.bincount(labs, weights=((bm >> level) & 1).astype(np.float64), minlength=max_label + 1)
        for level in range(n_levels)
    )


def _bitmasks_levels_overlap_cube(
    seed_labels,
    wide_bitmask,
    sqrt_bitmask,
    n_wide,
    n_sqrt,
    cube,
    max_label,
    config=None,
    crop_origin=None,
):
    """Wide + sqrt overlaps for one analysis cube insert (sparse seed voxels)."""
    oz, oy, ox = _seed_crop_origin(crop_origin)
    sl = seed_labels[
        cube.z0 - oz : cube.z1 - oz,
        cube.y0 - oy : cube.y1 - oy,
        cube.x0 - ox : cube.x1 - ox,
    ]
    empty = np.zeros(max_label + 1, dtype=np.float64)
    if not sl.any():
        return tuple(empty for _ in range(n_wide)), tuple(empty for _ in range(n_sqrt))
    flat_sl = sl.ravel()
    idx = np.flatnonzero(flat_sl)
    labs = flat_sl[idx]
    wide_bm = wide_bitmask[cube.z0 : cube.z1, cube.y0 : cube.y1, cube.x0 : cube.x1].ravel()[idx]
    sqrt_bm = sqrt_bitmask[cube.z0 : cube.z1, cube.y0 : cube.y1, cube.x0 : cube.x1].ravel()[idx]
    wide_out = tuple(
        np.bincount(labs, weights=((wide_bm >> level) & 1).astype(np.float64), minlength=max_label + 1)
        for level in range(n_wide)
    )
    sqrt_out = tuple(
        np.bincount(labs, weights=((sqrt_bm >> level) & 1).astype(np.float64), minlength=max_label + 1)
        for level in range(n_sqrt)
    )
    return wide_out, sqrt_out


def _bitmasks_levels_overlap_chunk(
    seed_labels, wide_bitmask, sqrt_bitmask, n_wide, n_sqrt, z0, z1, max_label, config=None
):
    """Wide + sqrt bitmask levels for one Z-chunk (single seed_labels read)."""
    if _production_use_numba(config):
        return _require_pipeline_numba().bitmasks_levels_overlap_chunk(
            seed_labels, wide_bitmask, sqrt_bitmask, n_wide, n_sqrt, z0, z1, max_label
        )
    sl = seed_labels[z0:z1]
    empty = np.zeros(max_label + 1, dtype=np.float64)
    if not sl.any():
        return (
            tuple(empty for _ in range(n_wide)),
            tuple(empty for _ in range(n_sqrt)),
        )
    flat_sl = sl.ravel()
    idx = np.flatnonzero(flat_sl)
    labs = flat_sl[idx]
    wide_bm = wide_bitmask[z0:z1].ravel()[idx]
    sqrt_bm = sqrt_bitmask[z0:z1].ravel()[idx]
    wide_out = tuple(
        np.bincount(labs, weights=((wide_bm >> level) & 1).astype(np.float64), minlength=max_label + 1)
        for level in range(n_wide)
    )
    sqrt_out = tuple(
        np.bincount(labs, weights=((sqrt_bm >> level) & 1).astype(np.float64), minlength=max_label + 1)
        for level in range(n_sqrt)
    )
    return wide_out, sqrt_out


def _ladder_level_overlap_chunk(seed_labels, mask, z0, z1, max_label):
    sl = seed_labels[z0:z1]
    if not sl.any():
        return np.zeros(max_label + 1, dtype=np.float64)
    flat_sl = sl.ravel()
    idx = np.flatnonzero(flat_sl)
    labs = flat_sl[idx]
    weights = mask[z0:z1].ravel()[idx].astype(np.float64)
    return np.bincount(labs, weights=weights, minlength=max_label + 1)


def _ladder_masks_levels_overlap_chunk(seed_labels, ladder, z0, z1, max_label):
    """All bool ladder levels for one Z-chunk (single seed_labels read)."""
    sl = seed_labels[z0:z1]
    n_levels = len(ladder)
    empty = np.zeros(max_label + 1, dtype=np.float64)
    if not sl.any():
        return tuple(empty for _ in range(n_levels))
    flat_sl = sl.ravel()
    idx = np.flatnonzero(flat_sl)
    labs = flat_sl[idx]
    return tuple(
        np.bincount(labs, weights=ladder[level][z0:z1].ravel()[idx].astype(np.float64), minlength=max_label + 1)
        for level in range(n_levels)
    )


def _find_label_slices_parallel(labels, max_id, config=None, label_mask=None):
    """Bounding-box slices compatible with scipy ndi.find_objects (parallel Z-chunks)."""
    config = config or {}
    if _production_use_numba(config) and labels.ndim == 3:
        return _require_pipeline_numba().find_label_slices(
            labels,
            max_id,
            label_mask,
            _production_ladder_hits_chunk_z(config),
        )

    shape = labels.shape
    z_lo = np.full(max_id + 1, shape[0], dtype=np.int32)
    z_hi = np.full(max_id + 1, -1, dtype=np.int32)
    y_lo = np.full(max_id + 1, shape[1], dtype=np.int32)
    y_hi = np.full(max_id + 1, -1, dtype=np.int32)
    x_lo = np.full(max_id + 1, shape[2], dtype=np.int32)
    x_hi = np.full(max_id + 1, -1, dtype=np.int32)

    chunk_z = _production_ladder_hits_chunk_z(config)
    z_total = shape[0]
    z_starts = list(range(0, z_total, chunk_z))
    workers = _production_analysis_workers(config)

    def _scan_chunk(z0):
        z1 = min(z_total, z0 + chunk_z)
        sl = labels[z0:z1]
        if not sl.any():
            return None
        flat = sl.ravel()
        idx = np.flatnonzero(flat)
        if idx.size == 0:
            return None
        labs = flat[idx]
        if label_mask is not None:
            keep = label_mask[labs]
            if not keep.any():
                return None
            idx = idx[keep]
            labs = labs[keep]
        lz, ly, lx = np.unravel_index(idx, sl.shape)
        gz = (lz + z0).astype(np.int32, copy=False)
        ly = ly.astype(np.int32, copy=False)
        lx = lx.astype(np.int32, copy=False)
        np.minimum.at(z_lo, labs, gz)
        np.maximum.at(z_hi, labs, gz)
        np.minimum.at(y_lo, labs, ly)
        np.maximum.at(y_hi, labs, ly)
        np.minimum.at(x_lo, labs, lx)
        np.maximum.at(x_hi, labs, lx)
        return None

    if not _should_use_parallel_pool(len(z_starts), workers, config):
        for z0 in z_starts:
            _scan_chunk(z0)
    else:
        chunksize = _production_executor_chunksize(len(z_starts), workers)
        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            list(executor.map(_scan_chunk, z_starts, chunksize=chunksize))

    out = [None] * (max_id + 1)
    if label_mask is None:
        obj_ids = range(1, max_id + 1)
    else:
        obj_ids = np.flatnonzero(label_mask)
        obj_ids = obj_ids[obj_ids > 0]
    for obj_id in obj_ids:
        if z_hi[obj_id] >= 0:
            out[obj_id] = (
                slice(int(z_lo[obj_id]), int(z_hi[obj_id]) + 1),
                slice(int(y_lo[obj_id]), int(y_hi[obj_id]) + 1),
                slice(int(x_lo[obj_id]), int(x_hi[obj_id]) + 1),
            )
    return out


def _production_ladder_hits_chunk_z(config):
    return max(16, int(config.get("PRODUCTION_LADDER_HITS_CHUNK_Z") or 32))


def _production_merge_chunk_z(config):
    """Small Z chunks for merge (many tasks to saturate analysis workers)."""
    return max(16, int(config.get("MERGE_CHUNK_Z") or 32))


def _hits_from_level_overlaps(level_overlaps, sizes, min_overlap):
    hits = np.zeros(len(sizes), dtype=np.int32)
    denom = np.maximum(sizes, 1.0)
    for level_overlap in level_overlaps:
        frac = level_overlap / denom
        hits += (frac >= min_overlap).astype(np.int32)
    hits[0] = 0
    return hits


def _ladder_hits_from_bitmask(seed_labels, bitmask, n_levels, min_overlap, config=None):
    config = config or {}
    max_label = int(seed_labels.max())
    if max_label == 0:
        return np.zeros(1, dtype=np.int32)

    sizes = _bincount_labels_parallel(seed_labels, max_label + 1, config).astype(np.float64)
    chunk_z = _production_ladder_hits_chunk_z(config)
    z_total = seed_labels.shape[0]
    z_starts = list(range(0, z_total, chunk_z))
    workers = _production_analysis_workers(config)
    level_overlaps = [np.zeros(max_label + 1, dtype=np.float64) for _ in range(n_levels)]

    def _task(z0):
        z1 = min(z_total, z0 + chunk_z)
        return _bitmask_levels_overlap_chunk(
            seed_labels, bitmask, n_levels, z0, z1, max_label, config
        )

    if not _should_use_parallel_pool(len(z_starts), workers, config):
        partials_list = [_task(z0) for z0 in z_starts]
    else:
        chunksize = _production_executor_chunksize(len(z_starts), workers)
        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            partials_list = list(executor.map(_task, z_starts, chunksize=chunksize))
    _merge_level_overlap_partials(level_overlaps, partials_list)
    return _hits_from_level_overlaps(level_overlaps, sizes, min_overlap)


def _ladder_hits_from_bitmasks_fused(
    seed_labels,
    wide_bitmask,
    sqrt_bitmask,
    n_wide,
    n_sqrt,
    min_overlap,
    config=None,
    log_fn=None,
    crop_origin=None,
    full_shape=None,
):
    """Wide + sqrt ladder hits in one pass (bit-exact vs separate calls)."""
    config = config or {}
    max_label = int(seed_labels.max())
    if max_label == 0:
        return np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.int32)

    sizes = _bincount_labels_parallel(seed_labels, max_label + 1, config).astype(np.float64)
    shape = tuple(full_shape or wide_bitmask.shape)

    if _production_use_analysis_cubes(config, shape):
        cube_size = _production_analysis_cube_size(config, shape)
        all_cubes = list(_iter_analysis_cubes(shape, cube_size))
        active = _filter_analysis_cubes_by_seed(all_cubes, seed_labels, crop_origin=crop_origin)
        meta = _analysis_cube_grid_meta(shape, cube_size)
        if log_fn:
            log_fn(
                f"[{time.strftime('%H:%M:%S')}] Analysis ladder_hits cubes edge={cube_size}: "
                f"{len(active)}/{meta['n_total']} seed-active"
            )
        bounds = _analysis_cubes_to_bounds(active)
        if _production_use_numba(config):
            origin = np.array(_seed_crop_origin(crop_origin), dtype=np.int64)
            wide_overlaps, sqrt_overlaps = _require_pipeline_numba().fused_ladder_hits_cubes(
                seed_labels,
                wide_bitmask,
                sqrt_bitmask,
                n_wide,
                n_sqrt,
                max_label,
                bounds,
                origin,
            )
        else:
            wide_overlaps = [np.zeros(max_label + 1, dtype=np.float64) for _ in range(n_wide)]
            sqrt_overlaps = [np.zeros(max_label + 1, dtype=np.float64) for _ in range(n_sqrt)]
            workers = _production_analysis_workers(config)

            def _cube_task(cube):
                return _bitmasks_levels_overlap_cube(
                    seed_labels,
                    wide_bitmask,
                    sqrt_bitmask,
                    n_wide,
                    n_sqrt,
                    cube,
                    max_label,
                    config,
                    crop_origin=crop_origin,
                )

            if not _should_use_parallel_pool(len(active), workers, config):
                chunk_results = [_cube_task(cube) for cube in active]
            else:
                chunksize = _production_executor_chunksize(len(active), workers)
                with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
                    chunk_results = list(executor.map(_cube_task, active, chunksize=chunksize))
            _merge_level_overlap_partials(wide_overlaps, [wide for wide, _ in chunk_results])
            _merge_level_overlap_partials(sqrt_overlaps, [sqrt for _, sqrt in chunk_results])
    elif _production_use_numba(config):
        if crop_origin is not None:
            raise ValueError("Z-chunk ladder_hits requires full-shape seed_labels")
        chunk_z = _production_ladder_hits_chunk_z(config)
        wide_overlaps, sqrt_overlaps = _require_pipeline_numba().fused_ladder_hits(
            seed_labels, wide_bitmask, sqrt_bitmask, n_wide, n_sqrt, chunk_z, max_label
        )
    else:
        chunk_z = _production_ladder_hits_chunk_z(config)
        z_total = seed_labels.shape[0]
        z_starts = list(range(0, z_total, chunk_z))
        workers = _production_analysis_workers(config)
        wide_overlaps = [np.zeros(max_label + 1, dtype=np.float64) for _ in range(n_wide)]
        sqrt_overlaps = [np.zeros(max_label + 1, dtype=np.float64) for _ in range(n_sqrt)]

        def _task(z0):
            z1 = min(z_total, z0 + chunk_z)
            return _bitmasks_levels_overlap_chunk(
                seed_labels, wide_bitmask, sqrt_bitmask, n_wide, n_sqrt, z0, z1, max_label, config
            )

        if not _should_use_parallel_pool(len(z_starts), workers, config):
            chunk_results = [_task(z0) for z0 in z_starts]
        else:
            chunksize = _production_executor_chunksize(len(z_starts), workers)
            with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
                chunk_results = list(executor.map(_task, z_starts, chunksize=chunksize))
        _merge_level_overlap_partials(wide_overlaps, [wide for wide, _ in chunk_results])
        _merge_level_overlap_partials(sqrt_overlaps, [sqrt for _, sqrt in chunk_results])

    wide_hits = _hits_from_level_overlaps(wide_overlaps, sizes, min_overlap)
    sqrt_hits = _hits_from_level_overlaps(sqrt_overlaps, sizes, min_overlap)
    return wide_hits, sqrt_hits


def _otsu_threshold_from_histogram(hist, bin_centers):
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return float(bin_centers[0]) if len(bin_centers) else 0.0
    hist = hist / total
    w0 = np.cumsum(hist)
    w1 = 1.0 - w0
    mean0 = np.cumsum(hist * bin_centers) / (w0 + 1e-10)
    mean_total = np.sum(hist * bin_centers)
    mean1 = (mean_total - np.cumsum(hist * bin_centers)) / (w1 + 1e-10)
    variance = w0 * w1 * (mean0 - mean1) ** 2
    return float(bin_centers[int(np.argmax(variance))])


_MASK_CACHE_VERSION = 1
_MASK_CACHE_WIDE = "wide_bitmask.uint8"
_MASK_CACHE_SQRT = "sqrt_bitmask.uint8"
_MASK_CACHE_META = "ladder_meta.json"
_MASK_CACHE_CONFIG_KEYS = (
    "BASE_BLUR_SIGMAS",
    "SQRT_BLUR_SIGMAS",
    "SQRT_UNSHARP_WEIGHT",
    "BG_SUBTRACTION_SIGMA",
    "PRODUCTION_LADDER_BITMASK",
    "PRODUCTION_SKIP_REF_INTENSITY",
    "PRODUCTION_OTSU_DOWNSAMPLE",
    "PRODUCTION_OTSU_SAMPLE_STRIDE",
    "PRODUCTION_SIGNAL_BBOX",
    "PRODUCTION_SIGNAL_BBOX_THRESHOLD",
    "PRODUCTION_SIGNAL_BBOX_DOWNSAMPLE",
    "PRODUCTION_SIGNAL_BBOX_PAD",
    "PRODUCTION_GPU_CUBE",
    "PRODUCTION_GPU_CUBE_SIZE",
    "PRODUCTION_SKIP_EMPTY_GPU_JOBS",
    "PRODUCTION_SKIP_EMPTY_GPU_THRESHOLD",
    "PRODUCTION_SKIP_EMPTY_GPU_DOWNSAMPLE",
    "PRODUCTION_SKIP_EMPTY_GPU_FOREGROUND_BLUR",
    "PRODUCTION_SKIP_EMPTY_GPU_FOREGROUND_SIGMA",
)


def _mask_build_fingerprint(shape, config):
    payload = {
        "shape": [int(s) for s in shape],
        "keys": {k: (config or {}).get(k) for k in _MASK_CACHE_CONFIG_KEYS},
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def resolve_mask_cache_dir(config, input_basename=None):
    cfg = config or {}
    explicit = cfg.get("PRODUCTION_MASK_CACHE_DIR")
    if explicit:
        return os.path.abspath(str(explicit))
    base = input_basename or cfg.get("PRODUCTION_INPUT_BASENAME")
    if not base:
        return None
    if cfg.get("PRODUCTION_APPLY_CLAHE"):
        clip = float(cfg.get("PRODUCTION_CLAHE_CLIP_LIMIT") or 1.5)
        grid = cfg.get("PRODUCTION_CLAHE_TILE_GRID") or [8, 8]
        gx = int(grid[0]) if isinstance(grid, (list, tuple)) and len(grid) >= 1 else 8
        gy = int(grid[1]) if isinstance(grid, (list, tuple)) and len(grid) >= 2 else 8
        base = f"{base}_clahe_c{clip:g}_g{gx}x{gy}"
    root = cfg.get("PRODUCTION_PROJECT_ROOT")
    if not root:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "cache", "mask_ladders", str(base))


def _save_uint8_volume_zslab(path, volume, config, log_fn=print, name="volume"):
    volume = np.asarray(volume)
    shape = volume.shape
    chunk_z = max(64, int((config or {}).get("PRODUCTION_SAVE_LABEL_CHUNK_Z") or 256))
    workers = _production_save_label_workers(config)
    nbytes = volume.nbytes
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Saving {name} "
        f"shape={shape} ({nbytes / 1e9:.1f} GB, chunk_z={chunk_z})..."
    )
    t0 = time.time()
    out = np.memmap(path, dtype=np.uint8, mode="w+", shape=shape)
    z_starts = list(range(0, shape[0], chunk_z))

    def _write(z0):
        z1 = min(shape[0], z0 + chunk_z)
        out[z0:z1] = volume[z0:z1]

    if not _should_use_parallel_pool(len(z_starts), workers, config):
        for z0 in z_starts:
            _write(z0)
    else:
        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            list(executor.map(_write, z_starts))
    del out
    log_fn(f"[{time.strftime('%H:%M:%S')}] Saved {name} in {time.time() - t0:.1f}s")

def _load_uint8_volume_zslab(path, shape):
    shape = tuple(int(s) for s in shape)
    expected = int(np.prod(shape, dtype=np.int64))
    if not os.path.isfile(path) or os.path.getsize(path) != expected:
        return None
    return np.memmap(path, dtype=np.uint8, mode="r", shape=shape)


def save_ladder_mask_cache(cache_dir, ladder_pack, shape, config, log_fn=print):
    cfg = config or {}
    os.makedirs(cache_dir, exist_ok=True)
    wide = ladder_pack.get("wide_bitmask")
    sqrt = ladder_pack.get("sqrt_bitmask")
    if wide is None or sqrt is None:
        raise ValueError("Mask cache requires wide_bitmask and sqrt_bitmask")
    wide_path = os.path.join(cache_dir, _MASK_CACHE_WIDE)
    sqrt_path = os.path.join(cache_dir, _MASK_CACHE_SQRT)
    meta_path = os.path.join(cache_dir, _MASK_CACHE_META)
    t0 = time.time()
    _save_uint8_volume_zslab(wide_path, wide, cfg, log_fn=log_fn, name="wide_bitmask")
    _save_uint8_volume_zslab(sqrt_path, sqrt, cfg, log_fn=log_fn, name="sqrt_bitmask")
    meta = {
        "version": _MASK_CACHE_VERSION,
        "shape": [int(s) for s in shape],
        "fingerprint": _mask_build_fingerprint(shape, cfg),
        "signal_bbox": cfg.get("_PRODUCTION_SIGNAL_BBOX"),
        "wide_thrs": [float(x) for x in ladder_pack["wide_thrs"]],
        "sqrt_thrs": [float(x) for x in ladder_pack["sqrt_thrs"]],
        "wide_sigmas": [float(x) for x in ladder_pack["wide_sigmas"]],
        "sqrt_sigmas": [float(x) for x in ladder_pack["sqrt_sigmas"]],
        "ref_wide_idx": int(ladder_pack["ref_wide_idx"]),
        "ref_sqrt_idx": int(ladder_pack["ref_sqrt_idx"]),
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "save_seconds": time.time() - t0,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Mask cache written: {cache_dir} "
        f"({time.time() - t0:.1f}s)"
    )


def load_ladder_mask_cache(cache_dir, shape, config, log_fn=print):
    cfg = config or {}
    meta_path = os.path.join(cache_dir, _MASK_CACHE_META)
    wide_path = os.path.join(cache_dir, _MASK_CACHE_WIDE)
    sqrt_path = os.path.join(cache_dir, _MASK_CACHE_SQRT)
    if not os.path.isfile(meta_path):
        return None
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    shape = tuple(int(s) for s in shape)
    if tuple(meta.get("shape") or ()) != shape:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Mask cache shape mismatch "
            f"cache={meta.get('shape')} current={list(shape)}"
        )
        return None
    fingerprint = _mask_build_fingerprint(shape, cfg)
    if meta.get("fingerprint") != fingerprint:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Mask cache config mismatch "
            f"(cache={meta.get('fingerprint')} current={fingerprint})"
        )
        return None
    wide = _load_uint8_volume_zslab(wide_path, shape)
    sqrt = _load_uint8_volume_zslab(sqrt_path, shape)
    if wide is None or sqrt is None:
        log_fn(f"[{time.strftime('%H:%M:%S')}] Mask cache files missing or wrong size")
        return None
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Loaded mask cache from {cache_dir} "
        f"(memmap, saved {meta.get('saved_at', '?')})"
    )
    return {
        "wide_ladder": None,
        "wide_bitmask": wide,
        "wide_level_map": None,
        "img_mask_base_cpu": None,
        "wide_thrs": meta["wide_thrs"],
        "wide_sigmas": meta["wide_sigmas"],
        "sqrt_ladder": None,
        "sqrt_bitmask": sqrt,
        "sqrt_level_map": None,
        "img_nobg_cpu": None,
        "sqrt_thrs": meta["sqrt_thrs"],
        "sqrt_sigmas": meta["sqrt_sigmas"],
        "ref_wide_idx": meta["ref_wide_idx"],
        "ref_sqrt_idx": meta["ref_sqrt_idx"],
    }


_ANALYSIS_CACHE_VERSION = 1
_ANALYSIS_CHECKPOINT_FILES = {
    "seed_label": "seed_labels.int32",
    "ladder": "labels_ladder.int32",
    "peak_split": "labels_peak.int32",
    "post_merge": "labels_post_merge.int32",
}
_ANALYSIS_CACHE_CONFIG_KEYS = (
    "BASE_BLUR_SIGMAS",
    "SQRT_BLUR_SIGMAS",
    "SQRT_UNSHARP_WEIGHT",
    "BG_SUBTRACTION_SIGMA",
    "MULTI_MASK_MIN_WIDE_LEVELS",
    "MULTI_MASK_MIN_SQRT_LEVELS",
    "MULTI_MASK_MIN_CC_OVERLAP",
    "MULTI_MASK_PEAK_SPLIT",
    "MULTI_MASK_PEAK_SPLIT_SEED",
    "MULTI_MASK_PEAK_SPLIT_FINAL",
    "MULTI_MASK_PEAK_PROMINENCE",
    "MULTI_MASK_PEAK_MIN_DISTANCE",
    "MULTI_MASK_PEAK_FINAL_MIN_VOLUME",
    "MULTI_MASK_PEAK_INTENSITY",
    "EXPECTED_NUCLEUS_VOLUME_MIN",
    "EXPECTED_NUCLEUS_VOLUME_MAX",
    "PRODUCTION_CC3D_CROP_SEED",
    "PRODUCTION_CC3D_USE_FG_BBOX",
    "PRODUCTION_DEFER_LABEL_EMBED",
    "PRODUCTION_ANALYSIS_CUBE",
    "PRODUCTION_ANALYSIS_CUBE_SIZE",
    "PRODUCTION_LADDER_HITS_CHUNK_Z",
    "PRODUCTION_PARALLEL_PEAK_SPLIT",
    "PRODUCTION_PEAK_SPLIT_PROCESS_POOL",
)
_MERGE_CACHE_CONFIG_KEYS = (
    "MERGE_SMALL_FRAGMENTS",
    "MERGE_SMALL_FRAGMENT_MAX_VOLUME",
    "MERGE_SMALL_FRAGMENT_MAX_ROUNDS",
    "MERGE_CHUNK_Z",
    "MERGE_DENSITY_ADAPTIVE",
    "MERGE_DENSITY_BLOCK",
    "MERGE_DENSITY_MIN_LABEL_VOLUME",
    "MERGE_DENSITY_HIGH",
    "MERGE_DENSITY_LARGE_TOUCH_HITS",
    "POST_FILTER_MIN_VOLUME",
)


def _analysis_cache_fingerprint(shape, config, stage=None):
    keys = _ANALYSIS_CACHE_CONFIG_KEYS
    if stage == "post_merge":
        keys = _ANALYSIS_CACHE_CONFIG_KEYS + _MERGE_CACHE_CONFIG_KEYS
    payload = {
        "shape": [int(s) for s in shape],
        "signal_bbox": (config or {}).get("_PRODUCTION_SIGNAL_BBOX"),
        "keys": {k: (config or {}).get(k) for k in keys},
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def resolve_analysis_cache_dir(config, input_basename=None):
    cfg = config or {}
    explicit = cfg.get("PRODUCTION_ANALYSIS_CACHE_DIR")
    if explicit:
        return os.path.abspath(explicit)
    mask_dir = resolve_mask_cache_dir(cfg, input_basename)
    base = os.path.basename(mask_dir.rstrip("\\/"))
    root = os.path.dirname(os.path.dirname(mask_dir))
    return os.path.join(root, "analysis", base)


def _save_int32_volume_zslab(path, volume, config, log_fn=print, name="labels"):
    volume = np.asarray(volume)
    shape = tuple(int(s) for s in volume.shape)
    chunk_z = max(64, int((config or {}).get("PRODUCTION_SAVE_LABEL_CHUNK_Z") or 256))
    workers = _production_save_label_workers(config)
    nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(np.int32).itemsize
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Saving {name} "
        f"shape={shape} ({nbytes / 1e9:.1f} GB, chunk_z={chunk_z})..."
    )
    t0 = time.time()
    out = np.memmap(path, dtype=np.int32, mode="w+", shape=shape)
    z_starts = list(range(0, shape[0], chunk_z))

    def _write(z0):
        z1 = min(shape[0], z0 + chunk_z)
        slab = volume[z0:z1]
        if slab.dtype != np.int32 or not slab.flags["C_CONTIGUOUS"]:
            slab = np.ascontiguousarray(slab, dtype=np.int32)
        out[z0:z1] = slab

    if not _should_use_parallel_pool(len(z_starts), workers, config):
        for z0 in z_starts:
            _write(z0)
    else:
        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            list(executor.map(_write, z_starts))
    del out
    log_fn(f"[{time.strftime('%H:%M:%S')}] Saved {name} in {time.time() - t0:.1f}s")


def _load_int32_volume_zslab(path, shape, writable=False):
    shape = tuple(int(s) for s in shape)
    expected = int(np.prod(shape, dtype=np.int64)) * np.dtype(np.int32).itemsize
    if not os.path.isfile(path) or os.path.getsize(path) != expected:
        return None
    mode = "r+" if writable else "r"
    return np.memmap(path, dtype=np.int32, mode=mode, shape=shape)


def _analysis_work_dir(config):
    cfg = config or {}
    explicit = cfg.get("PRODUCTION_ANALYSIS_WORK_DIR")
    if explicit:
        return os.path.abspath(explicit)
    out_dir = cfg.get("PRODUCTION_OUT_DIR")
    if out_dir:
        return os.path.join(os.path.abspath(out_dir), "_analysis_work")
    return os.path.join(resolve_analysis_cache_dir(cfg), "_work")


def _checkpoint_stage_from_filename(path):
    name = os.path.basename(path)
    for stage, fname in _ANALYSIS_CHECKPOINT_FILES.items():
        if name == fname:
            return stage
    return "labels"


def _is_analysis_cache_label_path(path, config):
    if not path:
        return False
    cache_dir = resolve_analysis_cache_dir(config or {})
    try:
        return os.path.commonpath(
            [os.path.abspath(path), os.path.abspath(cache_dir)]
        ) == os.path.abspath(cache_dir)
    except ValueError:
        return False


def _resolve_label_source_path(labels, config, stage=None):
    labels = np.asarray(labels)
    path = getattr(labels, "filename", None)
    if path and os.path.isfile(path):
        return os.path.abspath(path)
    stage = str(stage or "")
    fname = _ANALYSIS_CHECKPOINT_FILES.get(stage)
    if not fname and path:
        stage = _checkpoint_stage_from_filename(path)
        fname = _ANALYSIS_CHECKPOINT_FILES.get(stage)
    if fname:
        candidate = os.path.join(resolve_analysis_cache_dir(config or {}), fname)
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return None


def _clone_analysis_labels_to_work(labels, config, stage, log_fn=print):
    """Copy read-only analysis checkpoint to a writable work memmap (cache stays immutable)."""
    labels = np.asarray(labels)
    shape = tuple(int(s) for s in labels.shape)
    src_path = _resolve_label_source_path(labels, config, stage)
    if not src_path:
        raise RuntimeError(
            f"Cannot clone analysis labels for stage={stage}: source checkpoint file not found"
        )
    work_dir = _analysis_work_dir(config)
    os.makedirs(work_dir, exist_ok=True)
    stage = str(stage or _checkpoint_stage_from_filename(src_path))
    work_path = os.path.join(work_dir, f"{stage}_work.int32")
    meta_path = os.path.join(work_dir, f"{stage}_work.json")
    src_mtime = os.path.getmtime(src_path)
    src_size = os.path.getsize(src_path)
    if os.path.isfile(work_path) and os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            wmeta = json.load(f)
        if (
            wmeta.get("source") == os.path.abspath(src_path)
            and wmeta.get("source_mtime") == src_mtime
            and wmeta.get("source_size") == src_size
            and tuple(wmeta.get("shape") or ()) == shape
        ):
            log_fn(
                f"[{time.strftime('%H:%M:%S')}] Reuse analysis work copy: "
                f"{os.path.basename(work_path)}"
            )
            return np.memmap(work_path, dtype=np.int32, mode="r+", shape=shape)
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Cloning checkpoint/{stage} to work memmap "
        f"({src_size / 1e9:.1f} GB, cache stays read-only)..."
    )
    t0 = time.time()
    expected = int(np.prod(shape, dtype=np.int64)) * np.dtype(np.int32).itemsize
    if src_size == expected:
        shutil.copyfile(src_path, work_path)
    else:
        src = np.memmap(src_path, dtype=np.int32, mode="r", shape=shape)
        _save_int32_volume_zslab(work_path, src, config, log_fn=log_fn, name=f"work/{stage}")
        del src
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source": os.path.abspath(src_path),
                "source_mtime": src_mtime,
                "source_size": src_size,
                "shape": list(shape),
                "cloned_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
            f,
            indent=2,
        )
    log_fn(f"[{time.strftime('%H:%M:%S')}] Work copy ready in {time.time() - t0:.1f}s")
    return np.memmap(work_path, dtype=np.int32, mode="r+", shape=shape)


def _ensure_writable_labels(labels, config=None, stage=None, log_fn=print, allow_cache_rplus=True):
    """Writable int32 labels without copying full-volume memmap into RAM."""
    labels = np.asarray(labels)
    if labels.flags.writeable:
        if labels.dtype != np.int32 or not labels.flags["C_CONTIGUOUS"]:
            return np.ascontiguousarray(labels, dtype=np.int32)
        return labels
    path = _resolve_label_source_path(labels, config, stage)
    if path and os.path.isfile(path):
        if _is_analysis_cache_label_path(path, config):
            return _clone_analysis_labels_to_work(labels, config, stage, log_fn=log_fn)
        if allow_cache_rplus:
            shape = labels.shape
            if log_fn:
                log_fn(
                    f"[{time.strftime('%H:%M:%S')}] Labels writable memmap "
                    f"(no RAM copy): {os.path.basename(path)} shape={shape}"
                )
            del labels
            return np.memmap(path, dtype=np.int32, mode="r+", shape=shape)
    nbytes = int(np.prod(labels.shape, dtype=np.int64)) * np.dtype(np.int32).itemsize
    if nbytes > 256 * 1024 * 1024:
        raise RuntimeError(
            f"Refusing full-volume RAM copy for labels shape={labels.shape} "
            f"({nbytes / 1e9:.1f} GB); use analysis work memmap"
        )
    return np.array(labels, dtype=np.int32, copy=True)


def save_analysis_checkpoint(stage, labels, config, log_fn=print, extra_meta=None):
    cfg = config or {}
    if not cfg.get("PRODUCTION_SAVE_ANALYSIS_CACHE", False):
        return None
    stage = str(stage)
    fname = _ANALYSIS_CHECKPOINT_FILES.get(stage)
    if not fname:
        return None
    cache_dir = resolve_analysis_cache_dir(cfg)
    os.makedirs(cache_dir, exist_ok=True)
    labels = np.asarray(labels)
    shape = tuple(int(s) for s in labels.shape)
    data_path = os.path.join(cache_dir, fname)
    meta_path = os.path.join(cache_dir, f"{stage}.json")
    t0 = time.time()
    _save_int32_volume_zslab(data_path, labels, cfg, log_fn=log_fn, name=f"checkpoint/{stage}")
    meta = {
        "version": _ANALYSIS_CACHE_VERSION,
        "stage": stage,
        "shape": list(shape),
        "fingerprint": _analysis_cache_fingerprint(shape, cfg, stage),
        "max_id": int(labels.max()),
        "label_crop_origin": list(extra_meta.get("label_crop_origin"))
        if extra_meta and extra_meta.get("label_crop_origin") is not None
        else None,
        "full_label_shape": list(extra_meta.get("full_label_shape"))
        if extra_meta and extra_meta.get("full_label_shape") is not None
        else None,
        "partial_stats": extra_meta.get("partial_stats") if extra_meta else None,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "save_seconds": time.time() - t0,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Analysis checkpoint saved: {stage} "
        f"max_id={meta['max_id']} -> {cache_dir}"
    )
    return meta


def load_analysis_checkpoint(stage, config, log_fn=print):
    cfg = config or {}
    if not cfg.get("PRODUCTION_LOAD_ANALYSIS_CACHE", True):
        return None
    stage = str(stage)
    fname = _ANALYSIS_CHECKPOINT_FILES.get(stage)
    if not fname:
        return None
    cache_dir = resolve_analysis_cache_dir(cfg)
    meta_path = os.path.join(cache_dir, f"{stage}.json")
    data_path = os.path.join(cache_dir, fname)
    if not os.path.isfile(meta_path):
        return None
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    shape = tuple(int(s) for s in meta.get("shape") or ())
    if not shape:
        return None
    fingerprint = _analysis_cache_fingerprint(shape, cfg, stage)
    if meta.get("fingerprint") != fingerprint:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] Analysis checkpoint {stage} config mismatch "
            f"(cache={meta.get('fingerprint')} current={fingerprint})"
        )
        return None
    labels = _load_int32_volume_zslab(data_path, shape, writable=False)
    if labels is None:
        log_fn(f"[{time.strftime('%H:%M:%S')}] Analysis checkpoint {stage} data missing or wrong size")
        return None
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Loaded analysis checkpoint {stage} from {cache_dir} "
        f"(max_id={meta.get('max_id')}, saved {meta.get('saved_at', '?')})"
    )
    return labels, meta


def _run_final_peak_split(labels, label_crop_origin, voxel_seed, peak_search_intensity, config, peak_params, log_fn, density_mask=None):
    if not (
        peak_search_intensity is not None
        and int(labels.max()) > 0
        and config.get("MULTI_MASK_PEAK_SPLIT", True)
        and config.get("MULTI_MASK_PEAK_SPLIT_FINAL", True)
    ):
        return labels, 0, 0, 0, 0.0
    peak_int_work, voxel_seed_work = _analysis_volumes_for_labels(
        labels, label_crop_origin, peak_search_intensity, voxel_seed
    )
    t0 = time.time()
    labels, peak_splits_final, peak_marker_count, final_rejected = split_label_field_by_unsharp_peaks(
        labels,
        peak_int_work,
        voxel_seed_work,
        config,
        peak_params,
        only_oversized=True,
        density_mask=density_mask,
    )
    elapsed = time.time() - t0
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Analysis: peak split final "
        f"{elapsed:.1f}s (splits={peak_splits_final}, nuclei={int(labels.max())})"
    )
    return labels, peak_splits_final, peak_marker_count, final_rejected, elapsed


def _rebuild_voxel_seed_from_ladder_pack(ladder_pack, config, log_fn=print):
    if ladder_pack is None:
        return None
    wb = ladder_pack.get("wide_bitmask")
    sb = ladder_pack.get("sqrt_bitmask")
    if wb is None or sb is None:
        return None
    min_wide = int(config.get("MULTI_MASK_MIN_WIDE_LEVELS") or 2)
    min_sqrt = int(config.get("MULTI_MASK_MIN_SQRT_LEVELS") or 2)
    n_wide = len(config.get("BASE_BLUR_SIGMAS") or [20, 12, 8, 4, 2])
    n_sqrt = len(config.get("SQRT_BLUR_SIGMAS") or [12, 8, 6, 4, 2])
    t0 = time.time()
    voxel_seed = _build_voxel_seed_from_bitmasks(
        wb, sb, n_wide, n_sqrt, min_wide, min_sqrt, config, log_fn=log_fn
    )
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Resume: rebuilt voxel_seed in {time.time() - t0:.1f}s "
        f"(voxels={int(np.count_nonzero(voxel_seed))})"
    )
    return voxel_seed


def _resume_analysis_from_checkpoint(stage, config, ladder_pack, peak_intensity, log_fn=print):
    stage = str(stage).strip().lower()
    if stage == "ladder":
        loaded = load_analysis_checkpoint("ladder", config, log_fn=log_fn)
        if loaded is None:
            return None
        labels, meta = loaded
        labels = _clone_analysis_labels_to_work(labels, config, "ladder", log_fn=log_fn)
        label_crop_origin = tuple(meta["label_crop_origin"]) if meta.get("label_crop_origin") else None
        voxel_seed = _rebuild_voxel_seed_from_ladder_pack(ladder_pack, config, log_fn=log_fn)
        peak_params = nucleus_peak_params(config)
        labels, peak_splits_final, peak_marker_count, final_rejected, ps_elapsed = _run_final_peak_split(
            labels,
            label_crop_origin,
            voxel_seed,
            peak_intensity,
            config,
            peak_params,
            log_fn,
        )
        save_analysis_checkpoint(
            "peak_split",
            labels,
            config,
            log_fn=log_fn,
            extra_meta={
                "label_crop_origin": list(label_crop_origin) if label_crop_origin is not None else None,
                "full_label_shape": meta.get("full_label_shape"),
                "partial_stats": {
                    "peak_splits_final": int(peak_splits_final),
                    "peak_marker_count": int(peak_marker_count),
                },
            },
        )
        stats = dict(meta.get("partial_stats") or {})
        stats.update(
            {
                "objects_kept": int(labels.max()),
                "peak_splits_final": int(peak_splits_final),
                "peak_marker_count": int(peak_marker_count),
                "peak_splits_rejected": int(final_rejected),
                "analysis_timing": {"peak_split_final": ps_elapsed},
            }
        )
        return labels, stats

    if stage in ("peak_split", "merge"):
        loaded = load_analysis_checkpoint("peak_split", config, log_fn=log_fn)
        if loaded is None:
            return None
        labels, meta = loaded
        stats = dict(meta.get("partial_stats") or {})
        stats["objects_kept"] = int(meta.get("max_id") or 0)
        stats["peak_marker_count"] = int(stats.get("peak_marker_count") or 0)
        return labels, stats
    return None


def _egor_adaptive_threshold_slice(slice_2d, config):
    """Apply Egor's 2D adaptive threshold pipeline to one slice.
    
    Steps: CLAHE → sqrt → rolling ball → shading correction → adaptive threshold → morph open → bright floor.
    Returns: binary mask (uint8, 0 or 255)
    """
    import cv2
    from skimage.exposure import equalize_adapthist
    cfg = config
    
    # 1. CLAHE
    img = slice_2d
    if cfg.get("ADAPTIVE_THR_CLAHE", True):
        clip = float(cfg.get("ADAPTIVE_THR_CLAHE_CLIP", 2.0))
        tile = int(cfg.get("ADAPTIVE_THR_CLAHE_TILE", 15))
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
        img = clahe.apply(img)
    
    img_f32 = img.astype(np.float32)
    
    # 2. sqrt transform
    if cfg.get("ADAPTIVE_THR_SQRT", True):
        img_f32 = np.sqrt(img_f32 / 255.0) * 255.0
    
    # 3. Rolling ball bg subtraction (gaussian blur → subtract)
    if cfg.get("ADAPTIVE_THR_ROLLING_BALL", True):
        rb_radius = int(cfg.get("ADAPTIVE_THR_ROLLING_BALL_RADIUS", 30))
        rb_ds = int(cfg.get("ADAPTIVE_THR_ROLLING_BALL_DOWNSAMPLE", 4))
        rb_sigma = rb_radius / rb_ds if rb_ds > 1 else rb_radius
        bg = cv2.GaussianBlur(img_f32, (0, 0), sigmaX=rb_sigma)
        if rb_ds > 1:
            h, w = img_f32.shape
            small = cv2.resize(img_f32, (w // rb_ds, h // rb_ds), interpolation=cv2.INTER_LINEAR)
            bg_small = cv2.GaussianBlur(small, (0, 0), sigmaX=rb_sigma)
            bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        img_f32 = np.maximum(img_f32 - bg, 0)
    
    # 4. Shading correction
    if cfg.get("ADAPTIVE_THR_SHADING_CORRECTION", True):
        sh_sigma = float(cfg.get("ADAPTIVE_THR_SHADING_SIGMA", 60.0))
        sh_strength = float(cfg.get("ADAPTIVE_THR_SHADING_STRENGTH", 0.6))
        sh_ds = int(cfg.get("ADAPTIVE_THR_SHADING_DOWNSAMPLE", 8))
        h, w = img_f32.shape
        small = cv2.resize(img_f32, (w // sh_ds, h // sh_ds), interpolation=cv2.INTER_LINEAR)
        bg_small = cv2.GaussianBlur(small, (0, 0), sigmaX=sh_sigma / sh_ds)
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        bg = np.maximum(bg, 0.001)
        background = 1.0 + sh_strength * (1.0 - bg / bg.mean())
        img_f32 = img_f32 * background
        img_f32 = np.minimum(img_f32, 255.0)
    
    enhanced = img_f32.astype(np.uint8)
    
    # 5. Adaptive threshold
    block_size = int(cfg.get("ADAPTIVE_THR_BLOCK_SIZE", 61)) | 1  # ensure odd
    c_val = int(cfg.get("ADAPTIVE_THR_C", 16))
    use_gaussian = cfg.get("ADAPTIVE_THR_USE_GAUSSIAN", True)
    method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if use_gaussian else cv2.ADAPTIVE_THRESH_MEAN_C
    mask = cv2.adaptiveThreshold(enhanced, 255, method, cv2.THRESH_BINARY, block_size, -c_val)
    
    # 6. Bright floor (force bright pixels into mask)
    if cfg.get("ADAPTIVE_THR_BRIGHT_FLOOR", True):
        frac = float(cfg.get("ADAPTIVE_THR_BRIGHT_FLOOR_FRAC", 0.70))
        thr = frac * 255.0
        _, bright = cv2.threshold(slice_2d, thr, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_or(mask, bright)
    
    # 7. Morphology OPEN (erode + dilate, ellipse 3x3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    return mask


def build_adaptive_threshold_mask(img_cpu, config, log_fn=print):
    """Apply Egor's adaptive threshold per slice, return binary mask.
    
    Returns: (voxel_seed: bool 3D array, timing: dict)
    """
    t0 = time.time()
    Z = img_cpu.shape[0]
    log_fn(f"  Building adaptive threshold mask ({Z} slices)...")
    
    # Process in batches to avoid memory issues
    batch_z = 16
    mask_3d = np.zeros(img_cpu.shape, dtype=np.uint8)
    
    for z0 in range(0, Z, batch_z):
        z1 = min(z0 + batch_z, Z)
        for z in range(z0, z1):
            mask_3d[z] = _egor_adaptive_threshold_slice(img_cpu[z], config)
        log_fn(f"    slices {z0}-{z1}/{Z}...", flush=True)
    
    timing = {"adaptive_threshold": time.time() - t0}
    return mask_3d > 0, timing


def build_mask_ladders_chunked(img_cpu, config, log_fn=print):
    """GPU Z-chunked wide + sqrt mask ladders for volumes that do not fit on GPU."""
    shape = img_cpu.shape
    wide_sigmas = list(config.get("BASE_BLUR_SIGMAS") or [20, 12, 8, 4, 2])
    sqrt_sigmas = list(config.get("SQRT_BLUR_SIGMAS") or [12, 8, 6, 4, 2])
    chunk_size = _production_gpu_chunk_size(config, shape)
    overlap = _production_z_overlap(config)
    max_span = _production_gpu_max_span(config, shape)
    use_bitmask = bool(config.get("PRODUCTION_LADDER_BITMASK", True))
    skip_ref = bool(config.get("PRODUCTION_SKIP_REF_INTENSITY", True))

    _configure_cupy_for_production(config)
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Chunked GPU ladders: "
        f"chunk={chunk_size}, overlap={overlap}, max_span={max_span}, shape={shape}, "
        f"bitmask={use_bitmask}, skip_ref={skip_ref}"
    )

    t0 = time.time()
    wide_thrs, sqrt_thrs = _compute_ladder_otsu_thresholds(
        img_cpu, wide_sigmas, sqrt_sigmas, config, log_fn=log_fn
    )
    timing_otsu = time.time() - t0

    ref_wide_idx = min(range(len(wide_sigmas)), key=lambda i: abs(wide_sigmas[i] - 8))
    ref_sqrt_idx = min(
        range(len(sqrt_sigmas)),
        key=lambda i: abs(sqrt_sigmas[i] - float(config.get("BG_SUBTRACTION_SIGMA") or 6.0)),
    )

    if use_bitmask:
        wide_bitmask = np.zeros(shape, dtype=np.uint8)
        sqrt_bitmask = np.zeros(shape, dtype=np.uint8)
        wide_level_map = None
        sqrt_level_map = None
        wide_ladder = None
        sqrt_ladder = None
    else:
        wide_bitmask = None
        sqrt_bitmask = None
        wide_level_map = None
        sqrt_level_map = None
        wide_ladder = [np.zeros(shape, dtype=bool) for _ in wide_sigmas]
        sqrt_ladder = [np.zeros(shape, dtype=bool) for _ in sqrt_sigmas]

    if skip_ref:
        img_mask_base_cpu = None
        img_nobg_cpu = None
    else:
        img_mask_base_cpu = np.zeros(shape, dtype=np.float32)
        img_nobg_cpu = np.zeros(shape, dtype=np.float32)

    t0 = time.time()
    timing_masks = _fill_mask_ladders_chunked(
        img_cpu,
        shape,
        wide_sigmas,
        sqrt_sigmas,
        wide_thrs,
        sqrt_thrs,
        wide_bitmask,
        sqrt_bitmask,
        wide_level_map,
        sqrt_level_map,
        wide_ladder,
        sqrt_ladder,
        use_bitmask,
        config,
        log_fn=log_fn,
    )
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Chunked ladders done: "
        f"otsu={timing_otsu:.1f}s, masks={timing_masks:.1f}s"
    )
    return {
        "wide_ladder": wide_ladder,
        "wide_bitmask": wide_bitmask,
        "wide_level_map": wide_level_map,
        "img_mask_base_cpu": img_mask_base_cpu,
        "wide_thrs": wide_thrs,
        "wide_sigmas": wide_sigmas,
        "sqrt_ladder": sqrt_ladder,
        "sqrt_bitmask": sqrt_bitmask,
        "sqrt_level_map": sqrt_level_map,
        "img_nobg_cpu": img_nobg_cpu,
        "sqrt_thrs": sqrt_thrs,
        "sqrt_sigmas": sqrt_sigmas,
        "ref_wide_idx": ref_wide_idx,
        "ref_sqrt_idx": ref_sqrt_idx,
    }


def _ladder_level_maps(wide_ladder, sqrt_ladder):
    wide_level_map = np.zeros(wide_ladder[0].shape, dtype=np.uint8)
    for mask in wide_ladder:
        wide_level_map += mask.astype(np.uint8, copy=False)
    sqrt_level_map = np.zeros(sqrt_ladder[0].shape, dtype=np.uint8)
    for mask in sqrt_ladder:
        sqrt_level_map += mask.astype(np.uint8, copy=False)
    return wide_level_map, sqrt_level_map


def _ladder_hits_per_label(seed_labels, ladder, min_overlap, config=None):
    """Count ladder levels matched per label (Z-chunked, seed voxels only)."""
    config = config or {}
    max_label = int(seed_labels.max())
    if max_label == 0:
        return np.zeros(1, dtype=np.int32)

    sizes = _bincount_labels_parallel(seed_labels, max_label + 1, config).astype(np.float64)
    chunk_z = _production_ladder_hits_chunk_z(config)
    z_total = seed_labels.shape[0]
    z_starts = list(range(0, z_total, chunk_z))
    workers = _production_analysis_workers(config)
    level_overlaps = [np.zeros(max_label + 1, dtype=np.float64) for _ in range(len(ladder))]

    if not _should_use_parallel_pool(len(z_starts), workers, config):
        partials_list = [
            _ladder_masks_levels_overlap_chunk(
                seed_labels, ladder, z0, min(z_total, z0 + chunk_z), max_label
            )
            for z0 in z_starts
        ]
    else:
        def _task(z0):
            z1 = min(z_total, z0 + chunk_z)
            return _ladder_masks_levels_overlap_chunk(seed_labels, ladder, z0, z1, max_label)

        chunksize = _production_executor_chunksize(len(z_starts), workers)
        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            partials_list = list(executor.map(_task, z_starts, chunksize=chunksize))
    _merge_level_overlap_partials(level_overlaps, partials_list)
    return _hits_from_level_overlaps(level_overlaps, sizes, min_overlap)


def segment_from_multi_mask_ladder(
    wide_ladder,
    sqrt_ladder,
    config,
    peak_intensity=None,
    wide_level_map=None,
    sqrt_level_map=None,
    wide_bitmask=None,
    sqrt_bitmask=None,
    intensity_for_fg=None,
    log_fn=print,
    release_holder=None,
    density_mask=None,
):
    """Analyze mask ladders: voxel persistence seed + per-object ladder voting."""
    min_wide = int(config.get("MULTI_MASK_MIN_WIDE_LEVELS") or 2)
    min_sqrt = int(config.get("MULTI_MASK_MIN_SQRT_LEVELS") or 2)
    min_overlap = float(config.get("MULTI_MASK_MIN_CC_OVERLAP") or 0.25)
    peak_params = nucleus_peak_params(config)
    peak_search_intensity = peak_intensity
    peak_intensity_mode = str(config.get("MULTI_MASK_PEAK_INTENSITY", "original")).lower()
    analysis_timing = {}

    n_wide = len(config.get("BASE_BLUR_SIGMAS") or [20, 12, 8, 4, 2])
    n_sqrt = len(config.get("SQRT_BLUR_SIGMAS") or [12, 8, 6, 4, 2])

    log_fn(f"[{time.strftime('%H:%M:%S')}] Analysis: prep start (bitmask stats + fg envelope)")
    if wide_bitmask is not None and sqrt_bitmask is not None:
        # Packed bitmasks: at most one bit per ladder level — no full-volume max scan.
        wide_level_max = n_wide
        sqrt_level_max = n_sqrt
    elif wide_level_map is None or sqrt_level_map is None:
        wide_level_map, sqrt_level_map = _ladder_level_maps(wide_ladder, sqrt_ladder)
        wide_level_max = int(wide_level_map.max())
        sqrt_level_max = int(sqrt_level_map.max())
    else:
        wide_level_max = int(wide_level_map.max())
        sqrt_level_max = int(sqrt_level_map.max())

    if wide_bitmask is not None:
        wide_voxels_per_level = _voxels_per_bitmask_level_fast(wide_bitmask, n_wide, config)
    else:
        wide_voxels_per_level = [int(m.sum()) for m in wide_ladder]
    if sqrt_bitmask is not None:
        sqrt_voxels_per_level = _voxels_per_bitmask_level_fast(sqrt_bitmask, n_sqrt, config)
    else:
        sqrt_voxels_per_level = [int(m.sum()) for m in sqrt_ladder]

    fg_mask, fg_down = None, 8
    if wide_bitmask is not None and _production_use_analysis_cubes(config, wide_bitmask.shape):
        if _production_use_fg_envelope(config):
            fg_mask, fg_down = _analysis_fg_mask(
                None,
                config,
                wide_bitmask=wide_bitmask,
                sqrt_bitmask=sqrt_bitmask,
                log_fn=log_fn,
            )
            if fg_mask is not None and config.get("PRODUCTION_CC3D_USE_FG_BBOX", True):
                seed_bbox = _fg_mask_bbox_fullres(fg_mask, fg_down, wide_bitmask.shape)
                if seed_bbox is not None:
                    config["_ANALYSIS_SEED_BBOX"] = seed_bbox

    t0 = time.time()
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Analysis: voxel_seed start "
        f"shape={wide_bitmask.shape if wide_bitmask is not None else 'maps'}"
    )
    if wide_bitmask is not None and sqrt_bitmask is not None:
        voxel_seed = _build_voxel_seed_from_bitmasks(
            wide_bitmask,
            sqrt_bitmask,
            n_wide,
            n_sqrt,
            min_wide,
            min_sqrt,
            config,
            fg_mask=fg_mask,
            fg_down=fg_down,
            log_fn=log_fn,
        )
    else:
        voxel_seed = _build_voxel_seed_parallel(
            wide_level_map, sqrt_level_map, min_wide, min_sqrt, config
        )
    if (
        bool(config.get("PRODUCTION_CC3D_CROP_SEED", True))
        and not config.get("PRODUCTION_CC3D_USE_FG_BBOX", True)
    ):
        tight_bbox = _binary_mask_tight_bbox_chunked(voxel_seed, config)
        if tight_bbox is not None:
            config["_VOXEL_SEED_TIGHT_BBOX"] = tight_bbox
    _release_ladder_volumes(release_holder, "wide_level_map", "sqrt_level_map")
    del wide_level_map, sqrt_level_map
    wide_level_map = sqrt_level_map = None
    analysis_timing["voxel_seed"] = time.time() - t0
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Analysis: voxel_seed {analysis_timing['voxel_seed']:.1f}s "
        f"(voxels={int(np.count_nonzero(voxel_seed))})"
    )

    t0 = time.time()
    seed_labels, seed_n, seed_crop_origin = _label_binary_volume_fast(voxel_seed, config, log_fn=log_fn)
    analysis_timing["seed_label"] = time.time() - t0
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Analysis: seed_label {analysis_timing['seed_label']:.1f}s "
        f"(cc={seed_n})"
    )
    full_label_shape = voxel_seed.shape
    voxel_seed_voxels = int(np.count_nonzero(voxel_seed))

    peak_splits_seed = 0
    peak_splits_final = 0
    peak_splits_rejected = 0
    peak_marker_count = 0
    if (
        peak_search_intensity is not None
        and seed_n > 0
        and config.get("MULTI_MASK_PEAK_SPLIT", True)
        and config.get("MULTI_MASK_PEAK_SPLIT_SEED", True)
    ):
        peak_int_seed, voxel_seed_seed = _analysis_volumes_for_labels(
            seed_labels, seed_crop_origin, peak_search_intensity, voxel_seed
        )
        seed_labels, peak_splits_seed, _, seed_rejected = split_label_field_by_unsharp_peaks(
            seed_labels,
            peak_int_seed,
            voxel_seed_seed,
            config,
            peak_params,
            only_oversized=False,
            density_mask=density_mask,
        )
        peak_splits_rejected += seed_rejected
        seed_n = int(seed_labels.max())

    save_analysis_checkpoint(
        "seed_label",
        seed_labels,
        config,
        log_fn=log_fn,
        extra_meta={
            "label_crop_origin": list(seed_crop_origin) if seed_crop_origin is not None else None,
            "full_label_shape": list(full_label_shape),
        },
    )

    if seed_n == 0:
        labels = np.zeros(voxel_seed.shape, dtype=np.int32)
        vol_min, vol_max = expected_nucleus_volume_range(config)
        stats = {
            "segmentation_mode": "multi_mask_ladder",
            "wide_mask_levels": n_wide,
            "sqrt_mask_levels": n_sqrt,
            "multi_mask_min_wide_levels": min_wide,
            "multi_mask_min_sqrt_levels": min_sqrt,
            "multi_mask_min_cc_overlap": min_overlap,
            "expected_nucleus_volume_min": vol_min,
            "expected_nucleus_volume_max": vol_max,
            "peak_min_distance": peak_params["min_distance"],
            "peak_max_cap": peak_params["max_peaks_cap"],
            "peak_prominence": peak_params["prominence"],
            "peak_intensity_mode": peak_intensity_mode,
            "peak_splits_seed": 0,
            "peak_splits_final": 0,
            "peak_marker_count": 0,
            "wide_level_map_max": wide_level_max,
            "sqrt_level_map_max": sqrt_level_max,
            "voxel_seed_voxels": 0,
            "voxel_seed_cc": 0,
            "objects_kept": 0,
            "objects_rejected_wide": 0,
            "objects_rejected_sqrt": 0,
            "objects_rejected_volume_strict": 0,
            "wide_voxels_per_level": wide_voxels_per_level,
            "sqrt_voxels_per_level": sqrt_voxels_per_level,
        }
        del voxel_seed
        return labels, None, None, None, stats, None

    if wide_bitmask is not None and sqrt_bitmask is not None:
        t0 = time.time()
        wide_hits, sqrt_hits = _ladder_hits_from_bitmasks_fused(
            seed_labels,
            wide_bitmask,
            sqrt_bitmask,
            n_wide,
            n_sqrt,
            min_overlap,
            config,
            log_fn=log_fn,
            crop_origin=seed_crop_origin,
            full_shape=full_label_shape,
        )
        analysis_timing["ladder_hits"] = time.time() - t0
        analysis_timing["wide_hits"] = analysis_timing["ladder_hits"]
        analysis_timing["sqrt_hits"] = 0.0
    else:
        if wide_bitmask is not None:
            t0 = time.time()
            wide_hits = _ladder_hits_from_bitmask(seed_labels, wide_bitmask, n_wide, min_overlap, config)
            analysis_timing["wide_hits"] = time.time() - t0
        else:
            t0 = time.time()
            wide_hits = _ladder_hits_per_label(seed_labels, wide_ladder, min_overlap, config)
            analysis_timing["wide_hits"] = time.time() - t0
        if sqrt_bitmask is not None:
            t0 = time.time()
            sqrt_hits = _ladder_hits_from_bitmask(seed_labels, sqrt_bitmask, n_sqrt, min_overlap, config)
            analysis_timing["sqrt_hits"] = time.time() - t0
        else:
            t0 = time.time()
            sqrt_hits = _ladder_hits_per_label(seed_labels, sqrt_ladder, min_overlap, config)
            analysis_timing["sqrt_hits"] = time.time() - t0
    _release_ladder_volumes(release_holder, "wide_bitmask", "sqrt_bitmask")
    del wide_bitmask, sqrt_bitmask
    wide_bitmask = sqrt_bitmask = None
    log_fn(
        f"[{time.strftime('%H:%M:%S')}] Analysis: ladder hits "
        f"fused={analysis_timing.get('ladder_hits', analysis_timing['wide_hits'] + analysis_timing['sqrt_hits']):.1f}s"
    )

    vol_min, vol_max = expected_nucleus_volume_range(config)
    sizes = _bincount_labels_parallel(seed_labels, seed_n + 1, config)
    seed_volumes = sizes[1:]

    extra_levels = volume_ladder_extra_levels(seed_volumes, vol_min, vol_max)
    req_wide = np.minimum(min_wide + extra_levels, n_wide)
    req_sqrt = np.minimum(min_sqrt + extra_levels, n_sqrt)

    base_ok = (wide_hits[1:] >= min_wide) & (sqrt_hits[1:] >= min_sqrt)
    keep = np.zeros(seed_n + 1, dtype=bool)
    keep[1:] = (wide_hits[1:] >= req_wide) & (sqrt_hits[1:] >= req_sqrt)
    remap = np.zeros(seed_n + 1, dtype=np.int32)
    kept_ids = np.flatnonzero(keep)
    remap[kept_ids] = np.arange(1, len(kept_ids) + 1, dtype=np.int32)
    t0 = time.time()
    _remap_labels_inplace_parallel(seed_labels, remap, config)
    labels = seed_labels
    del seed_labels
    analysis_timing["remap"] = time.time() - t0
    log_fn(f"[{time.strftime('%H:%M:%S')}] Analysis: remap {analysis_timing['remap']:.1f}s")

    rejected_wide = int(np.sum((wide_hits[1:] < min_wide) & (sqrt_hits[1:] >= min_sqrt)))
    rejected_sqrt = int(np.sum((wide_hits[1:] >= min_wide) & (sqrt_hits[1:] < min_sqrt)))
    rejected_both = int(seed_n - len(kept_ids) - rejected_wide - rejected_sqrt)
    rejected_volume_strict = int(np.sum(base_ok & ~keep[1:]))

    _release_analysis_intermediates(
        wide_hits, sqrt_hits, sizes, seed_volumes, extra_levels, req_wide, req_sqrt, base_ok, keep, remap
    )

    label_crop_origin = seed_crop_origin
    defer_embed = _production_defer_label_embed(config)
    if seed_crop_origin is not None and not defer_embed:
        labels = _embed_crop_labels_zslab(
            full_label_shape, labels, seed_crop_origin, config, log_fn=log_fn
        )
        label_crop_origin = None

    save_analysis_checkpoint(
        "ladder",
        labels,
        config,
        log_fn=log_fn,
        extra_meta={
            "label_crop_origin": list(label_crop_origin) if label_crop_origin is not None else None,
            "full_label_shape": list(full_label_shape),
        },
    )

    labels, peak_splits_final, peak_marker_count, final_rejected, ps_elapsed = _run_final_peak_split(
        labels,
        label_crop_origin,
        voxel_seed,
        peak_search_intensity,
        config,
        peak_params,
        log_fn,
        density_mask=density_mask,
    )
    if ps_elapsed > 0:
        analysis_timing["peak_split_final"] = ps_elapsed
        peak_splits_rejected += final_rejected

    save_analysis_checkpoint(
        "peak_split",
        labels,
        config,
        log_fn=log_fn,
        extra_meta={
            "label_crop_origin": list(label_crop_origin) if label_crop_origin is not None else None,
            "full_label_shape": list(full_label_shape),
            "partial_stats": {
                "peak_splits_final": int(peak_splits_final),
                "peak_splits_seed": int(peak_splits_seed),
            },
        },
    )

    del voxel_seed
    voxel_seed = None

    stats = {
        "segmentation_mode": "multi_mask_ladder",
        "wide_mask_levels": n_wide,
        "sqrt_mask_levels": n_sqrt,
        "multi_mask_min_wide_levels": min_wide,
        "multi_mask_min_sqrt_levels": min_sqrt,
        "multi_mask_min_cc_overlap": min_overlap,
        "expected_nucleus_volume_min": vol_min,
        "expected_nucleus_volume_max": vol_max,
        "peak_min_distance": peak_params["min_distance"],
        "peak_max_cap": peak_params["max_peaks_cap"],
        "peak_prominence": peak_params["prominence"],
        "peak_intensity_mode": peak_intensity_mode,
        "peak_splits_seed": int(peak_splits_seed),
        "peak_splits_final": int(peak_splits_final),
        "peak_splits_rejected": int(peak_splits_rejected),
        "split_validate_enabled": bool(config.get("MULTI_MASK_SPLIT_VALIDATE", True)),
        "peak_marker_count": int(peak_marker_count),
        "label_crop_origin": list(label_crop_origin) if label_crop_origin is not None else None,
        "wide_level_map_max": wide_level_max,
        "sqrt_level_map_max": sqrt_level_max,
        "voxel_seed_voxels": voxel_seed_voxels,
        "voxel_seed_cc": int(seed_n),
        "objects_kept": int(labels.max()),
        "objects_rejected_wide": rejected_wide + rejected_both,
        "objects_rejected_sqrt": rejected_sqrt,
        "objects_rejected_volume_strict": rejected_volume_strict,
        "wide_voxels_per_level": wide_voxels_per_level,
        "sqrt_voxels_per_level": sqrt_voxels_per_level,
        "analysis_timing": analysis_timing,
    }
    return labels, None, None, None, stats, None


def run_multi_mask_ladder_segmentation(img_cpu, config=None, log_fn=print):
    cfg = merge_config(config)
    timing = {}
    t_total = time.time()

    log_fn(f"[{time.strftime('%H:%M:%S')}] Stack shape (Z, Y, X): {img_cpu.shape}")
    log_fn(f"[{time.strftime('%H:%M:%S')}] Mode: multi_mask_ladder + peak split")
    img_cpu = _pin_uint8_volume(img_cpu, cfg, log_fn=log_fn)

    # CLAHE preprocessing (affects mask ladders, peak intensity, and density map)
    if cfg.get("DENSITY_APPLY_CLAHE", True) or cfg.get("PRODUCTION_APPLY_CLAHE", False):
        t_clahe = time.time()
        from production_clahe import apply_production_clahe
        img_cpu = apply_production_clahe(img_cpu, cfg, log_fn=log_fn)
        timing["clahe"] = time.time() - t_clahe
        log_fn(f"[{time.strftime('%H:%M:%S')}] CLAHE applied in {timing['clahe']:.1f}s")

    peak_intensity = prepare_peak_intensity(img_cpu, cfg)

    # Compute density map BEFORE mask building (so ladders can use adaptive thresholds)
    density_mask = None
    fg_mask = None
    if cfg.get("DENSITY_ADAPTIVE_ENABLED", False):
        t_density = time.time()
        log_fn(f"[{time.strftime('%H:%M:%S')}] Computing density map "
               f"(blur sigma={cfg.get('DENSITY_BLUR_SIGMA', 20.0)}, "
               f"downsample={cfg.get('DENSITY_DOWNSAMPLE', 8)})...")
        density_mask, fg_mask = compute_density_map(img_cpu, cfg)
        timing["density_map"] = time.time() - t_density
        if density_mask is not None:
            # Store in config so mask building can use it
            cfg["_DENSITY_MAP"] = density_mask
            cfg["_DENSITY_MAP_STRIDE"] = int(cfg.get("DENSITY_DOWNSAMPLE", 8))
            mean_d = float(np.mean(density_mask[density_mask > 0]) if np.any(density_mask > 0) else 0)
            fg_frac = float(np.mean(fg_mask)) if fg_mask is not None else 0
            log_fn(f"[{time.strftime('%H:%M:%S')}] Density map done "
                   f"{timing['density_map']:.2f}s "
                   f"(mean_density_in_fg={mean_d:.3f}, fg_frac={fg_frac*100:.1f}%)")

    ladder_pack = None
    cache_dir = resolve_mask_cache_dir(cfg)
    if cache_dir and cfg.get("PRODUCTION_LOAD_MASK_CACHE", True):
        ladder_pack = load_ladder_mask_cache(cache_dir, img_cpu.shape, cfg, log_fn=log_fn)
        if ladder_pack is not None:
            timing["mask_ladders_chunked"] = 0.0
            timing["mask_cache_load"] = 0.0

    if ladder_pack is None:
        if cache_dir and cfg.get("PRODUCTION_LOAD_MASK_CACHE", True) and not cfg.get(
            "PRODUCTION_SAVE_MASK_CACHE", False
        ):
            log_fn(
                f"[{time.strftime('%H:%M:%S')}] No mask cache at {cache_dir}; building masks..."
            )
        if _use_chunked_gpu(img_cpu, cfg):
            t0 = time.time()
            ladder_pack = build_mask_ladders_chunked(img_cpu, cfg, log_fn=log_fn)
            timing["mask_ladders_chunked"] = time.time() - t0
            if cache_dir and cfg.get("PRODUCTION_SAVE_MASK_CACHE", False):
                t_save = time.time()
                save_ladder_mask_cache(cache_dir, ladder_pack, img_cpu.shape, cfg, log_fn=log_fn)
                timing["mask_cache_save"] = time.time() - t_save
        else:
            ladder_pack = None

    if ladder_pack is not None and _use_chunked_gpu(img_cpu, cfg):
        wide_ladder = ladder_pack["wide_ladder"]
        sqrt_ladder = ladder_pack["sqrt_ladder"]
        img_mask_base_cpu = ladder_pack["img_mask_base_cpu"]
        wide_thrs = ladder_pack["wide_thrs"]
        wide_sigmas = ladder_pack["wide_sigmas"]
        sqrt_thrs = ladder_pack["sqrt_thrs"]
        sqrt_sigmas = ladder_pack["sqrt_sigmas"]
        img_nobg_cpu = ladder_pack["img_nobg_cpu"]
        ref_wide_idx = ladder_pack["ref_wide_idx"]
        ref_sqrt_idx = ladder_pack["ref_sqrt_idx"]
    else:
        ladder_pack = None
        img = cp.asarray(img_cpu, dtype=cp.float32)
        t0 = time.time()
        wide_ladder, img_mask_base_cpu, wide_thrs, wide_sigmas = build_wide_mask_ladder(img, cfg)
        timing["wide_ladder"] = time.time() - t0

        t0 = time.time()
        sqrt_ladder, img_nobg_cpu, sqrt_thrs, sqrt_sigmas = build_sqrt_mask_ladder(img, cfg)
        timing["sqrt_ladder"] = time.time() - t0
        del img
        _free_gpu_pool()
        ref_wide_idx = len(wide_ladder) // 2
        ref_sqrt_idx = min(
            range(len(sqrt_sigmas)),
            key=lambda i: abs(sqrt_sigmas[i] - float(cfg.get("BG_SUBTRACTION_SIGMA") or 6.0)),
        )

    if ladder_pack is not None and cfg.get("PRODUCTION_PIN_ANALYSIS_RAM", False):
        wb = ladder_pack.get("wide_bitmask")
        sb = ladder_pack.get("sqrt_bitmask")
        if wb is not None and (isinstance(wb, np.memmap) or not np.asarray(wb).flags["C_CONTIGUOUS"]):
            ladder_pack["wide_bitmask"] = _pin_uint8_volume(wb, cfg, log_fn=log_fn, name="wide_bitmask")
        if sb is not None and (isinstance(sb, np.memmap) or not np.asarray(sb).flags["C_CONTIGUOUS"]):
            ladder_pack["sqrt_bitmask"] = _pin_uint8_volume(sb, cfg, log_fn=log_fn, name="sqrt_bitmask")

    if cfg.get("PRODUCTION_USE_NUMBA", True):
        _configure_numba_for_production(cfg, log_fn=log_fn)
        nb = _require_pipeline_numba()
        log_fn(f"[{time.strftime('%H:%M:%S')}] Numba analysis kernels (warmup)...")
        t_w = time.time()
        nb.warmup()
        log_fn(f"[{time.strftime('%H:%M:%S')}] Numba warmup done {time.time() - t_w:.1f}s")

    t0 = time.time()
    analysis_mask = None
    wide_level_map = None
    sqrt_level_map = None
    peak_markers = None
    analysis_stats = {}
    resume_stage = cfg.get("PRODUCTION_RESUME_ANALYSIS_STAGE")
    if resume_stage:
        resume_stage = str(resume_stage).strip().lower()

    resumed = None
    if resume_stage:
        log_fn(f"[{time.strftime('%H:%M:%S')}] Resume analysis from stage: {resume_stage}")
        resumed = _resume_analysis_from_checkpoint(
            resume_stage, cfg, ladder_pack, peak_intensity, log_fn=log_fn
        )

    if resumed is not None:
        labels, analysis_stats = resumed
        if resume_stage in ("peak_split", "merge"):
            labels = _clone_analysis_labels_to_work(labels, cfg, resume_stage, log_fn=log_fn)
        log_fn(f"[{time.strftime('%H:%M:%S')}] Resume labels ready (writable={labels.flags.writeable})")
        timing["multi_mask_analysis"] = 0.0
        if analysis_stats.get("analysis_timing"):
            timing.update(analysis_stats["analysis_timing"])
    else:
        if resume_stage:
            log_fn(f"[{time.strftime('%H:%M:%S')}] Resume cache miss; running full analysis")
        labels, analysis_mask, wide_level_map, sqrt_level_map, analysis_stats, peak_markers = (
            segment_from_multi_mask_ladder(
                wide_ladder,
                sqrt_ladder,
                cfg,
                peak_intensity=peak_intensity,
                wide_level_map=ladder_pack.get("wide_level_map") if ladder_pack else None,
                sqrt_level_map=ladder_pack.get("sqrt_level_map") if ladder_pack else None,
                wide_bitmask=ladder_pack.get("wide_bitmask") if ladder_pack else None,
                sqrt_bitmask=ladder_pack.get("sqrt_bitmask") if ladder_pack else None,
                intensity_for_fg=img_cpu,
                log_fn=log_fn,
                release_holder=ladder_pack,
                density_mask=density_mask,
            )
        )
        timing["multi_mask_analysis"] = time.time() - t0
        if analysis_stats.get("analysis_timing"):
            timing.update(analysis_stats["analysis_timing"])
    if ladder_pack is not None:
        del ladder_pack

    if analysis_stats.get("objects_kept"):
        cfg["_MERGE_KNOWN_MAX_ID"] = int(analysis_stats["objects_kept"])

    t0 = time.time()
    labels, fragment_merge_count = merge_small_fragments_to_nearest(labels, cfg, log_fn=log_fn)
    timing["merge_small_fragments"] = time.time() - t0

    save_analysis_checkpoint("post_merge", labels, cfg, log_fn=log_fn)

    t0 = time.time()
    labels = apply_post_filter(labels, cfg)
    timing["post_filter"] = time.time() - t0
    timing["total"] = time.time() - t_total

    if img_mask_base_cpu is None:
        img_mask_base_cpu = peak_intensity

    minimal = _production_minimal_retention(cfg)
    if minimal:
        base_mask = None
        sqrt_mask = None
        region_mask = None
        wide_ladder_out = None
        sqrt_ladder_out = None
        base_mask_otsu = None
        sqrt_mask_otsu = None
    else:
        if wide_ladder is not None:
            base_mask = wide_ladder[ref_wide_idx]
            sqrt_mask = sqrt_ladder[ref_sqrt_idx]
            wide_ladder_out = wide_ladder
            sqrt_ladder_out = sqrt_ladder
            base_mask_otsu = wide_ladder[0]
            sqrt_mask_otsu = sqrt_mask
            region_mask = build_region_mask(base_mask, cfg)
        else:
            base_mask = None
            sqrt_mask = None
            region_mask = None
            wide_ladder_out = None
            sqrt_ladder_out = None
            base_mask_otsu = None
            sqrt_mask_otsu = None

    diagnostic = {
        "base_cc": analysis_stats.get("voxel_seed_cc", 0),
        "region_cc": analysis_stats.get("voxel_seed_cc", 0),
        "sqrt_objects": analysis_stats.get("objects_kept", 0),
        "nuclei_count": int(analysis_stats.get("objects_kept", 0)),
        "marker_count": int(analysis_stats.get("peak_marker_count", 0)),
        "merge_count": int(fragment_merge_count),
        "fragment_merge_count": int(fragment_merge_count),
        "base_blur_sigmas": wide_sigmas,
        "sqrt_blur_sigmas": sqrt_sigmas,
        "wide_otsu_thresholds": wide_thrs,
        "sqrt_otsu_thresholds": sqrt_thrs,
        "sqrt_otsu_thr": sqrt_thrs[ref_sqrt_idx],
        **analysis_stats,
    }

    return SegmentationResult(
        labels=labels,
        diagnostic=diagnostic,
        timing=timing,
    )


def _label_sizes(labels):
    sizes = np.bincount(labels.ravel())
    if len(sizes) <= 1:
        return sizes
    return sizes


def _adjacent_label_pairs(labels):
    pairs = set()
    for axis in range(3):
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_a[axis] = slice(0, -1)
        sl_b[axis] = slice(1, None)
        a = labels[tuple(sl_a)]
        b = labels[tuple(sl_b)]
        valid = (a != 0) & (b != 0) & (a != b)
        if not valid.any():
            continue
        for left, right in zip(a[valid], b[valid]):
            left = int(left)
            right = int(right)
            pairs.add((min(left, right), max(left, right)))
    return pairs


def _union_find_root(parent, node):
    if node not in parent:
        parent[node] = node
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def merge_weak_boundary_labels(labels, config):
    if not config.get("MERGE_WEAK_BOUNDARIES"):
        return labels, 0

    max_combined = int(config.get("MERGE_MAX_COMBINED_VOLUME") or 0)
    if max_combined <= 0:
        return labels, 0

    max_single = int(config.get("MERGE_MAX_SINGLE_VOLUME") or (max_combined // 2))
    max_rounds = int(config.get("MERGE_MAX_ROUNDS") or 32)
    labels = labels.astype(np.int32, copy=True)
    merged = 0

    for _ in range(max_rounds):
        sizes = _label_sizes(labels)
        pairs = _adjacent_label_pairs(labels)
        parent = {}
        merges = []

        for label_a, label_b in pairs:
            vol_a = int(sizes[label_a]) if label_a < len(sizes) else 0
            vol_b = int(sizes[label_b]) if label_b < len(sizes) else 0
            if vol_a <= 0 or vol_b <= 0:
                continue
            if vol_a + vol_b > max_combined or min(vol_a, vol_b) > max_single:
                continue

            root_a = _union_find_root(parent, label_a)
            root_b = _union_find_root(parent, label_b)
            if root_a == root_b:
                continue
            keep = root_a if sizes[root_a] >= sizes[root_b] else root_b
            drop = root_b if keep == root_a else root_a
            parent.setdefault(keep, keep)
            parent.setdefault(drop, drop)
            parent[drop] = keep
            merges.append((drop, keep))

        if not merges:
            break

        for drop, keep in merges:
            labels[labels == drop] = keep
            merged += 1
        labels, _, _ = relabel_sequential(labels)

    return labels, merged


def _foreground_bbox_parallel(labels, config=None, margin=1):
    """Axis-aligned bbox of label>0 voxels (parallel Z-chunks), expanded by margin."""
    if labels.ndim != 3:
        return None
    shape = labels.shape
    z_lo, y_lo, x_lo = shape[0], shape[1], shape[2]
    z_hi, y_hi, x_hi = -1, -1, -1
    chunk_z = _production_ladder_hits_chunk_z(config or {})
    z_total = shape[0]
    z_starts = list(range(0, z_total, chunk_z))
    workers = _production_analysis_workers(config or {})

    def _scan_chunk(z0):
        z1 = min(z_total, z0 + chunk_z)
        sl = labels[z0:z1]
        flat = sl.ravel()
        idx = np.flatnonzero(flat)
        if idx.size == 0:
            return None
        lz, ly, lx = np.unravel_index(idx, sl.shape)
        return (
            int(z0 + lz.min()),
            int(z0 + lz.max()),
            int(ly.min()),
            int(ly.max()),
            int(lx.min()),
            int(lx.max()),
        )

    if not _should_use_parallel_pool(len(z_starts), workers, config):
        parts = [_scan_chunk(z0) for z0 in z_starts]
    else:
        chunksize = _production_executor_chunksize(len(z_starts), workers)
        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            parts = list(executor.map(_scan_chunk, z_starts, chunksize=chunksize))

    for part in parts:
        if part is None:
            continue
        cz0, cz1, cy0, cy1, cx0, cx1 = part
        z_lo = min(z_lo, cz0)
        z_hi = max(z_hi, cz1)
        y_lo = min(y_lo, cy0)
        y_hi = max(y_hi, cy1)
        x_lo = min(x_lo, cx0)
        x_hi = max(x_hi, cx1)

    if z_hi < 0:
        return None

    margin = max(0, int(margin))
    z0 = max(0, z_lo - margin)
    y0 = max(0, y_lo - margin)
    x0 = max(0, x_lo - margin)
    z1 = min(shape[0], z_hi + 1 + margin)
    y1 = min(shape[1], y_hi + 1 + margin)
    x1 = min(shape[2], x_hi + 1 + margin)
    return (slice(z0, z1), slice(y0, y1), slice(x0, x1))


def _label_centroids_bincount(labels, max_id, config=None):
    """Memory-efficient 3D centroids indexed by label id (row 0 unused)."""
    minlength = int(max_id) + 1
    sum_z = np.zeros(minlength, dtype=np.float64)
    sum_y = np.zeros(minlength, dtype=np.float64)
    sum_x = np.zeros(minlength, dtype=np.float64)
    y_size = labels.shape[1]
    x_size = labels.shape[2]

    chunk_z = labels.shape[0]
    if config and labels.ndim == 3:
        chunk_z = _production_ladder_hits_chunk_z(config)

    for z0 in range(0, labels.shape[0], chunk_z):
        z1 = min(labels.shape[0], z0 + chunk_z)
        chunk = labels[z0:z1]
        flat = chunk.ravel()
        idx = np.flatnonzero(flat)
        if idx.size == 0:
            continue
        labs = flat[idx]
        lz, ly, lx = np.unravel_index(idx, chunk.shape)
        zz = (lz + z0).astype(np.float64, copy=False)
        yy = ly.astype(np.float64, copy=False)
        xx = lx.astype(np.float64, copy=False)
        sum_z += np.bincount(labs, weights=zz, minlength=minlength)
        sum_y += np.bincount(labs, weights=yy, minlength=minlength)
        sum_x += np.bincount(labs, weights=xx, minlength=minlength)

    if config and labels.ndim == 3 and labels.size > 256**3:
        counts = _bincount_labels_parallel(labels, minlength, config).astype(np.float64)
    elif labels.ndim == 3 and labels.size > 16**3:
        counts = np.zeros(minlength, dtype=np.float64)
        for z0 in range(0, labels.shape[0], chunk_z):
            z1 = min(labels.shape[0], z0 + chunk_z)
            flat = labels[z0:z1].ravel()
            idx = np.flatnonzero(flat)
            if idx.size:
                counts += np.bincount(flat[idx], minlength=minlength)
    else:
        counts = np.bincount(labels.ravel(), minlength=minlength).astype(np.float64)

    centroids = np.full((minlength, 3), np.nan, dtype=np.float64)
    valid = counts > 0
    if valid.any():
        centroids[valid, 0] = sum_z[valid] / counts[valid]
        centroids[valid, 1] = sum_y[valid] / counts[valid]
        centroids[valid, 2] = sum_x[valid] / counts[valid]
    return centroids, counts


def _label_fragment_stats_parallel(labels, max_id, config=None):
    """Foreground-only label stats with parallel Z-chunks (large volumes)."""
    config = config or {}
    minlength = int(max_id) + 1
    chunk_z = _production_merge_chunk_z(config)
    z_total = labels.shape[0]
    z_starts = list(range(0, z_total, chunk_z))
    workers = _production_analysis_workers(config)

    def _chunk_stats(z0):
        z1 = min(z_total, z0 + chunk_z)
        chunk = labels[z0:z1]
        flat = chunk.ravel()
        idx = np.flatnonzero(flat)
        if idx.size == 0:
            return None
        labs = flat[idx]
        lz, ly, lx = np.unravel_index(idx, chunk.shape)
        zz = (lz + z0).astype(np.float64, copy=False)
        yy = ly.astype(np.float64, copy=False)
        xx = lx.astype(np.float64, copy=False)
        order = np.argsort(labs, kind="mergesort")
        sl = labs[order]
        zz_s = zz[order]
        yy_s = yy[order]
        xx_s = xx[order]
        run_starts = np.concatenate(([0], np.flatnonzero(sl[1:] != sl[:-1]) + 1))
        run_labels = sl[run_starts]
        run_ends = np.concatenate((run_starts[1:], [sl.size]))
        run_counts = (run_ends - run_starts).astype(np.float64, copy=False)
        run_sz = np.add.reduceat(zz_s, run_starts)
        run_sy = np.add.reduceat(yy_s, run_starts)
        run_sx = np.add.reduceat(xx_s, run_starts)
        return run_labels, run_counts, run_sz, run_sy, run_sx

    if not _should_use_parallel_pool(len(z_starts), workers, config):
        parts = [_chunk_stats(z0) for z0 in z_starts]
    else:
        chunksize = _production_executor_chunksize(len(z_starts), workers)
        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            parts = list(executor.map(_chunk_stats, z_starts, chunksize=chunksize))

    counts = np.zeros(minlength, dtype=np.float64)
    sum_z = np.zeros(minlength, dtype=np.float64)
    sum_y = np.zeros(minlength, dtype=np.float64)
    sum_x = np.zeros(minlength, dtype=np.float64)
    for part in parts:
        if part is None:
            continue
        rl, rc, rz, ry, rx = part
        np.add.at(counts, rl, rc)
        np.add.at(sum_z, rl, rz)
        np.add.at(sum_y, rl, ry)
        np.add.at(sum_x, rl, rx)
    return counts, sum_z, sum_y, sum_x


def _label_fragment_stats(labels, max_id, config=None):
    """Label counts and centroid coordinate sums."""
    config = config or {}
    if _production_use_numba(config) and labels.ndim == 3 and labels.size <= 256**3:
        return _require_pipeline_numba().accumulate_label_stats(labels, max_id)
    if labels.ndim == 3 and labels.size > 16**3:
        return _label_fragment_stats_parallel(labels, max_id, config)
    centroids, counts = _label_centroids_bincount(labels, max_id, config)
    sum_z = centroids[:, 0] * counts
    sum_y = centroids[:, 1] * counts
    sum_x = centroids[:, 2] * counts
    return counts, sum_z, sum_y, sum_x


def _edge_update_nearest_touching(src, dst, centroids, best_target, best_dist2):
    if src.size == 0:
        return
    s = src
    n = dst
    diff = centroids[n] - centroids[s]
    d2 = np.einsum("ij,ij->i", diff, diff)
    order = np.argsort(s, kind="mergesort")
    s = s[order]
    n = n[order]
    d2 = d2[order]
    split = np.flatnonzero(s[1:] != s[:-1]) + 1
    starts = np.concatenate(([0], split))
    ends = np.concatenate((split, [s.size]))
    for start, end in zip(starts, ends):
        sid = int(s[start])
        local = d2[start:end]
        idx = start + int(np.argmin(local))
        nb = int(n[idx])
        dd = float(d2[idx])
        if dd < best_dist2[sid]:
            best_dist2[sid] = dd
            best_target[sid] = nb


def _fragment_merge_scan_mask(labels, is_small_label):
    small_ids = np.flatnonzero(is_small_label)
    if small_ids.size == 0:
        return None
    small_voxel = np.isin(labels, small_ids)
    if not small_voxel.any():
        return None
    return ndi_cpu.binary_dilation(
        small_voxel, structure=np.ones((3, 3, 3), dtype=np.bool_)
    )


def _fragment_merge_scan_indices(labels, is_small_label, config=None):
    """Sparse flat indices around small labels (+ bbox slices when numba path)."""
    config = config or {}
    if config and _production_use_numba(config):
        return _require_pipeline_numba().build_fragment_scan_indices(
            labels,
            is_small_label,
            _production_merge_chunk_z(config),
            _production_analysis_workers(config),
        )
    scan_mask = _fragment_merge_scan_mask(labels, is_small_label)
    if scan_mask is None:
        return None, None
    return np.flatnonzero(scan_mask.ravel()).astype(np.int64), None


def _nearest_touching_neighbors_sparse(
    labels, is_small_label, sum_z, sum_y, sum_x, counts, scan_indices
):
    max_id = len(counts) - 1
    best_target = np.zeros(max_id + 1, dtype=np.int32)
    best_dist2 = np.full(max_id + 1, np.inf, dtype=np.float64)
    centroids = np.zeros((max_id + 1, 3), dtype=np.float64)
    valid = counts > 0
    if valid.any():
        centroids[valid, 0] = sum_z[valid] / counts[valid]
        centroids[valid, 1] = sum_y[valid] / counts[valid]
        centroids[valid, 2] = sum_x[valid] / counts[valid]

    shape = labels.shape
    nxy = shape[1] * shape[2]
    nx = shape[2]

    def _check(la, lb):
        if la <= 0 or lb <= 0 or la == lb:
            return
        if is_small_label[la]:
            diff = centroids[lb] - centroids[la]
            d2 = float(np.dot(diff, diff))
            if d2 < best_dist2[la]:
                best_dist2[la] = d2
                best_target[la] = lb
        if is_small_label[lb]:
            diff = centroids[la] - centroids[lb]
            d2 = float(np.dot(diff, diff))
            if d2 < best_dist2[lb]:
                best_dist2[lb] = d2
                best_target[lb] = la

    for fi in scan_indices:
        fi = int(fi)
        z = fi // nxy
        rem = fi - z * nxy
        y = rem // nx
        x = rem - y * nx
        la = int(labels[z, y, x])
        if la <= 0:
            continue
        if x + 1 < nx:
            _check(la, int(labels[z, y, x + 1]))
        if y + 1 < shape[1]:
            _check(la, int(labels[z, y + 1, x]))
        if z + 1 < shape[0]:
            _check(la, int(labels[z + 1, y, x]))
    return best_target


def _nearest_touching_neighbors(labels, sizes, max_small, sum_z, sum_y, sum_x, counts, scan_mask):
    max_id = len(sizes) - 1
    best_target = np.zeros(max_id + 1, dtype=np.int32)
    best_dist2 = np.full(max_id + 1, np.inf, dtype=np.float64)
    centroids = np.zeros((max_id + 1, 3), dtype=np.float64)
    valid = counts > 0
    if valid.any():
        centroids[valid, 0] = sum_z[valid] / counts[valid]
        centroids[valid, 1] = sum_y[valid] / counts[valid]
        centroids[valid, 2] = sum_x[valid] / counts[valid]

    is_small_label = np.zeros(max_id + 1, dtype=np.bool_)
    is_small_label[1:] = (sizes[1:] > 0) & (sizes[1:] <= max_small)

    for axis in range(3):
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_a[axis] = slice(0, -1)
        sl_b[axis] = slice(1, None)
        a = labels[tuple(sl_a)].ravel()
        b = labels[tuple(sl_b)].ravel()
        mask_a = scan_mask[tuple(sl_a)].ravel()
        mask_b = scan_mask[tuple(sl_b)].ravel()
        valid_edge = (a != 0) & (b != 0) & (a != b) & (mask_a | mask_b)
        if not valid_edge.any():
            continue
        a = a[valid_edge]
        b = b[valid_edge]
        sm_a = is_small_label[a]
        if sm_a.any():
            _edge_update_nearest_touching(a[sm_a], b[sm_a], centroids, best_target, best_dist2)
        sm_b = is_small_label[b]
        if sm_b.any():
            _edge_update_nearest_touching(b[sm_b], a[sm_b], centroids, best_target, best_dist2)
    return best_target


def _compress_remap_inplace(remap, config=None):
    if config and _production_use_numba(config):
        _require_pipeline_numba().compress_remap_inplace(remap)
        return
    n = remap.shape[0]
    for i in range(1, n):
        if remap[i] == i:
            continue
        j = int(remap[i])
        steps = 0
        while remap[j] != j:
            j = int(remap[j])
            steps += 1
            if steps >= n:
                j = i
                break
        remap[i] = j


def _apply_fragment_merge_stats_delta(remap, counts, sum_z, sum_y, sum_x):
    """Update label stats after batch remap (compressed parent pointers)."""
    if _try_import_pipeline_numba() is not None:
        _require_pipeline_numba().apply_fragment_merge_stats_delta(remap, counts, sum_z, sum_y, sum_x)
        return
    for i in range(1, remap.shape[0]):
        j = int(remap[i])
        if j == i or counts[i] <= 0:
            continue
        counts[j] += counts[i]
        sum_z[j] += sum_z[i]
        sum_y[j] += sum_y[i]
        sum_x[j] += sum_x[i]
        counts[i] = 0
        sum_z[i] = 0
        sum_y[i] = 0
        sum_x[i] = 0


def _remap_merged_labels_local(labels, remap, config, label_core_flat=None, label_slices=None):
    """Remap merged-away labels using flat core indices (fast) or bbox fallback."""
    config = config or {}
    if label_core_flat is not None and _production_use_numba(config):
        return _require_pipeline_numba().remap_merged_labels_by_core(
            labels,
            remap,
            label_core_flat,
            _production_analysis_workers(config),
        )
    if label_slices is None:
        max_id = int(remap.shape[0]) - 1
        src_ids = np.flatnonzero(remap[1:] != np.arange(1, max_id + 1, dtype=np.int32)) + 1
        if src_ids.size == 0:
            return 0
        label_mask = np.zeros(max_id + 1, dtype=np.bool_)
        label_mask[src_ids] = True
        label_slices = _find_label_slices_parallel(labels, max_id, config, label_mask=label_mask)
    else:
        max_id = int(remap.shape[0]) - 1
        src_ids = np.flatnonzero(remap[1:] != np.arange(1, max_id + 1, dtype=np.int32)) + 1
        if src_ids.size == 0:
            return 0
    if _production_use_numba(config):
        return _require_pipeline_numba().remap_merged_labels_local(labels, remap, label_slices)

    workers = _production_analysis_workers(config)
    dst_ids = remap[src_ids]

    def _remap_one(k):
        src = int(src_ids[k])
        dst = int(dst_ids[k])
        sl = label_slices[src]
        if sl is None:
            return
        sub = labels[sl]
        sub[sub == src] = dst

    if workers <= 1 or src_ids.size < 32:
        for k in range(src_ids.size):
            _remap_one(k)
    else:
        chunksize = _production_executor_chunksize(int(src_ids.size), workers)
        with ThreadPoolExecutor(max_workers=workers, initializer=_limit_blas_threads) as executor:
            list(executor.map(_remap_one, range(src_ids.size), chunksize=chunksize))
    return int(src_ids.size)


def _apply_fragment_merge_round(
    labels, sizes, max_small, best_target, config, counts=None, sum_z=None, sum_y=None, sum_x=None, label_core_flat=None
):
    max_id = len(sizes) - 1
    remap = np.arange(max_id + 1, dtype=np.int32)
    small_ids = np.flatnonzero((sizes > 0) & (sizes <= max_small))
    if small_ids.size == 0:
        return 0
    order = np.argsort(sizes[small_ids], kind="mergesort")
    merged = 0
    for sid in small_ids[order]:
        sid = int(sid)
        target = int(best_target[sid])
        if target <= 0 or target == sid:
            continue
        root = sid
        while remap[root] != root:
            root = int(remap[root])
        root_target = target
        while remap[root_target] != root_target:
            root_target = int(remap[root_target])
        if root == root_target:
            continue
        if (
            sizes[root_target] <= max_small
            and int(best_target[root_target]) == root
            and sizes[root] >= sizes[root_target]
        ):
            continue
        remap[root] = root_target
        merged += 1
    if merged == 0:
        return 0
    _compress_remap_inplace(remap, config)
    if counts is not None:
        _apply_fragment_merge_stats_delta(remap, counts, sum_z, sum_y, sum_x)
    _remap_merged_labels_local(labels, remap, config, label_core_flat=label_core_flat)
    return merged


def _merge_small_fragments_rag(labels, config, log_fn=None):
    """Fast one-pass RAG merge: touching largest neighbor, relabel small voxels only."""
    max_small = merge_small_fragment_max_volume(config)
    labels = _ensure_writable_labels(labels, config, stage="peak_split", log_fn=log_fn)

    def _log(msg):
        if log_fn:
            log_fn(msg)

    bbox = _foreground_bbox_parallel(labels, config, margin=1)
    if bbox is None:
        return labels, 0
    labels_roi = labels[bbox]
    known_max = (config or {}).get("_MERGE_KNOWN_MAX_ID")
    if known_max:
        max_id = int(known_max)
    else:
        _log(f"merge rag: scanning max label id...")
        max_id = int(labels_roi.max())
    if max_id <= 0:
        return labels, 0

    t0 = time.time()
    counts, sum_z, sum_y, sum_x = _label_fragment_stats(labels_roi, max_id, config)
    t_stats = time.time() - t0
    n_small = int(np.count_nonzero((counts[1:] > 0) & (counts[1:] <= max_small)))
    density_skip = _build_merge_density_skip(counts, sum_z, sum_y, sum_x, labels_roi.shape, config)
    n_density_skip = 0
    if density_skip is not None:
        is_small_mask = (counts[1:] > 0) & (counts[1:] <= max_small)
        n_density_skip = int(np.count_nonzero(density_skip[1:] & is_small_mask))
    _log(
        f"merge rag: stats {t_stats:.1f}s max_id={max_id} small_labels={n_small}"
        + (
            f" density_skip={n_density_skip} (high>={merge_density_high_threshold(config):.0f})"
            if density_skip is not None
            else ""
        )
    )
    if n_small == 0:
        return labels, 0

    chunk_z = _production_merge_chunk_z(config)
    min_touch_hits = merge_density_large_touch_hits(config) if merge_density_adaptive_enabled(config) else 0
    t1 = time.time()
    merged = _require_pipeline_numba().merge_small_fragments_rag(
        labels_roi,
        counts,
        max_small,
        chunk_z,
        density_skip,
        min_touch_hits,
    )
    t_scan = time.time() - t1
    _log(
        f"merge rag: scan+apply {t_scan:.1f}s chunk_z={chunk_z} "
        f"merged={merged} max_id={max_id}"
    )
    return labels, int(merged)


def merge_small_fragments_to_nearest(labels, config, log_fn=None):
    """Merge tiny labels into the nearest touching neighbor; skip if none."""
    if not merge_small_fragments_enabled(config):
        return labels, 0

    max_small = merge_small_fragment_max_volume(config)
    if max_small <= 0:
        return labels, 0

    if config.get("MERGE_RAG_ONE_PASS", True) and _production_use_numba(config):
        return _merge_small_fragments_rag(labels, config, log_fn=log_fn)

    max_rounds = merge_small_fragment_max_rounds(config)
    if labels.dtype != np.int32 or not labels.flags["C_CONTIGUOUS"]:
        labels = np.ascontiguousarray(labels, dtype=np.int32)
    elif not labels.flags.writeable:
        labels = np.array(labels, dtype=np.int32, copy=True)
    merged_total = 0

    bbox = _foreground_bbox_parallel(labels, config, margin=1)
    if bbox is None:
        return labels, 0
    labels_roi = labels[bbox]
    use_numba_neighbors = bool(config and _production_use_numba(config))
    scan_workers = _production_analysis_workers(config or {})

    max_id = int(labels_roi.max())
    if max_id <= 0:
        return labels, 0

    def _log(msg):
        if log_fn:
            log_fn(msg)

    t_stats = time.time()
    counts, sum_z, sum_y, sum_x = _label_fragment_stats(labels_roi, max_id, config)
    _log(f"merge: initial stats {time.time() - t_stats:.1f}s max_id={max_id}")

    for round_idx in range(max_rounds):
        sizes = counts.astype(np.int64, copy=False)
        is_small_label = np.zeros(max_id + 1, dtype=np.bool_)
        is_small_label[1:] = (sizes[1:] > 0) & (sizes[1:] <= max_small)
        n_small = int(is_small_label[1:].sum())
        if n_small == 0:
            break
        t_round = time.time()
        scan_indices, label_core_flat = _fragment_merge_scan_indices(labels_roi, is_small_label, config)
        if scan_indices is None or scan_indices.size == 0:
            break

        t_scan = time.time()
        if use_numba_neighbors:
            best_target = _require_pipeline_numba().nearest_touching_neighbors(
                labels_roi,
                None,
                is_small_label,
                sum_z,
                sum_y,
                sum_x,
                counts,
                scan_indices,
                scan_workers,
            )
        else:
            best_target = _nearest_touching_neighbors_sparse(
                labels_roi, is_small_label, sum_z, sum_y, sum_x, counts, scan_indices
            )
        t_neighbor = time.time()

        if use_numba_neighbors:
            n_mergeable = _require_pipeline_numba().count_fragment_merges(
                sizes.astype(np.int64, copy=False), max_small, best_target
            )
            if n_mergeable == 0:
                _log(
                    f"merge: round {round_idx + 1} {time.time() - t_round:.1f}s "
                    f"build={t_scan - t_round:.1f}s neighbor={t_neighbor - t_scan:.1f}s "
                    f"small={n_small} mergeable=0 (stop)"
                )
                break

        merged = _apply_fragment_merge_round(
            labels_roi,
            sizes,
            max_small,
            best_target,
            config,
            counts,
            sum_z,
            sum_y,
            sum_x,
            label_core_flat,
        )
        _log(
            f"merge: round {round_idx + 1} {time.time() - t_round:.1f}s "
            f"build={t_scan - t_round:.1f}s neighbor={t_neighbor - t_scan:.1f}s "
            f"small={n_small} merged={merged} total={merged_total + merged}"
        )
        if merged == 0:
            break
        merged_total += merged

    _log(f"merge: done {merged_total} merges")
    return labels, merged_total


def _smooth_edt(dist, sigma):
    if sigma is None:
        return dist
    if isinstance(sigma, (list, tuple)):
        if len(sigma) == 3:
            return ndi_cpu.gaussian_filter(dist, sigma=sigma)
        sigma = float(sigma[0])
    return ndi_cpu.gaussian_filter(dist, sigma=float(sigma))


def _edt_for_markers(mask, config):
    dist = ndi_cpu.distance_transform_edt(mask)
    dist = _smooth_edt(dist, config.get("MARKER_EDT_SMOOTH_SIGMA"))
    if config["PEAK_PROMINENCE"] > 0:
        dist = _peak_surface(dist, mask, config["PEAK_PROMINENCE"])
    return dist


def _peak_surface(intensity, mask, prominence):
    """H-maxima surface for marker detection."""
    masked = intensity.copy()
    masked[~mask] = 0
    if not mask.any():
        return masked
    max_val = masked[mask].max()
    h = max_val * prominence
    if h > 0:
        seed = np.maximum(masked - h, 0)
        return reconstruction(seed, masked, method="dilation")
    return masked


def find_markers_global(intensity, foreground_mask, seed_mask, config):
    """Fast global marker detection for large volumes."""
    if config.get("USE_SQRT_SEED", True):
        peak_mask = seed_mask & foreground_mask
    else:
        peak_mask = foreground_mask
    if not peak_mask.any():
        peak_mask = foreground_mask

    if config.get("MARKER_METHOD") == "edt":
        intensity_for_peaks = _edt_for_markers(peak_mask, config)
    elif config["APPLY_PEAK_GAUSSIAN_BLUR"] and config["PEAK_GAUSSIAN_BLUR_SIGMA"] > 0:
        intensity_for_peaks = ndi_cpu.gaussian_filter(intensity, sigma=config["PEAK_GAUSSIAN_BLUR_SIGMA"])
    else:
        intensity_for_peaks = intensity

    coords = peak_local_max(
        intensity_for_peaks,
        min_distance=config["PEAK_FOOTPRINT_SIZE"],
        labels=peak_mask,
        threshold_abs=0,
    )

    markers = np.zeros(foreground_mask.shape, dtype=np.int32)
    for marker_id, (z, y, x) in enumerate(coords, start=1):
        if foreground_mask[z, y, x]:
            markers[z, y, x] = marker_id
    return markers, len(coords)


def _limit_peak_coords(coords, values, max_count):
    if max_count is None or len(coords) <= max_count:
        return coords
    top_idx = np.argsort(values)[-max_count:]
    return coords[top_idx]


def find_markers_per_unit(intensity, foreground_mask, seed_mask, unit_labels, config, log_fn=print):
    if config.get("MARKER_METHOD") == "edt":
        intensity_for_peaks = None
    elif config["APPLY_PEAK_GAUSSIAN_BLUR"] and config["PEAK_GAUSSIAN_BLUR_SIGMA"] > 0:
        intensity_for_peaks = ndi_cpu.gaussian_filter(intensity, sigma=config["PEAK_GAUSSIAN_BLUR_SIGMA"])
    else:
        intensity_for_peaks = intensity

    unit_slices = ndi_cpu.find_objects(unit_labels)
    use_fallback = config["USE_MARKER_FALLBACK"]
    prominence = config["PEAK_PROMINENCE"]
    footprint = config["PEAK_FOOTPRINT_SIZE"]
    max_per_object = config.get("MARKER_MAX_PER_OBJECT")
    use_sqrt_seed = config.get("USE_SQRT_SEED", True)
    max_workers = config["MAX_WORKERS"] or os.cpu_count() or 1
    unit_num = int(unit_labels.max())

    def process_unit_peaks(obj_id, slc):
        if slc is None:
            return []
        obj_mask = unit_labels[slc] == obj_id
        obj_foreground = obj_mask & foreground_mask[slc]
        if not obj_foreground.any():
            return []

        if use_sqrt_seed:
            peak_labels = obj_mask & seed_mask[slc]
            if not peak_labels.any():
                peak_labels = obj_foreground
        else:
            peak_labels = obj_foreground

        if config.get("MARKER_METHOD") == "edt":
            reconstructed = _edt_for_markers(obj_foreground, config)
        else:
            obj_intensity = intensity_for_peaks[slc].copy()
            obj_intensity[~obj_mask] = 0
            reconstructed = _peak_surface(obj_intensity, obj_mask, prominence)

        coords_local = peak_local_max(
            reconstructed,
            min_distance=footprint,
            labels=peak_labels,
            threshold_abs=0,
        )
        if len(coords_local) > 0 and max_per_object is not None:
            peak_values = reconstructed[coords_local[:, 0], coords_local[:, 1], coords_local[:, 2]]
            coords_local = _limit_peak_coords(coords_local, peak_values, max_per_object)

        z0, y0, x0 = (axis_slice.start for axis_slice in slc)
        coords_global = []
        for z, y, x in coords_local:
            gz, gy, gx = z0 + z, y0 + y, x0 + x
            if foreground_mask[gz, gy, gx]:
                coords_global.append((gz, gy, gx))

        if not coords_global and use_fallback:
            if config.get("MARKER_METHOD") == "edt":
                fallback_values = np.where(obj_foreground, ndi_cpu.distance_transform_edt(obj_foreground), -np.inf)
            else:
                fallback_values = np.where(obj_foreground, intensity_for_peaks[slc], -np.inf)
            z, y, x = np.unravel_index(np.argmax(fallback_values), fallback_values.shape)
            coords_global.append((z0 + z, y0 + y, x0 + x))
        return coords_global

    valid_objects = [(obj_id, slc) for obj_id, slc in enumerate(unit_slices, start=1) if slc is not None]
    all_peak_coords = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_unit_peaks, oid, slc) for oid, slc in valid_objects]
        for future in as_completed(futures):
            all_peak_coords.extend(future.result())

    markers = np.zeros_like(foreground_mask, dtype=np.int32)
    for marker_id, coord in enumerate(all_peak_coords, start=1):
        markers[coord] = marker_id

    return markers, len(all_peak_coords), unit_num


def find_markers_per_object(intensity, base_mask, sqrt_mask, config, log_fn=print):
    sqrt_labels, sqrt_num = ndi_cpu.label(sqrt_mask)
    markers, marker_count, _ = find_markers_per_unit(
        intensity, base_mask, sqrt_mask, sqrt_labels, config, log_fn=log_fn
    )
    return markers, marker_count, int(sqrt_num)


def find_markers_per_region(intensity, region_mask, sqrt_mask, config, log_fn=print):
    region_labels, region_num = ndi_cpu.label(region_mask)
    seed_mask = sqrt_mask & region_mask if config.get("USE_SQRT_SEED", True) else region_mask
    markers, marker_count, _ = find_markers_per_unit(
        intensity, region_mask, seed_mask, region_labels, config, log_fn=log_fn
    )
    return markers, marker_count, int(region_num)


def run_segmentation(img_cpu, config=None, log_fn=print):
    cfg = merge_config(config)
    if cfg.get("SEGMENTATION_MODE") == "multi_mask_ladder":
        return run_multi_mask_ladder_segmentation(img_cpu, cfg, log_fn=log_fn)

    timing = {}
    t_total = time.time()

    log_fn(f"[{time.strftime('%H:%M:%S')}] Stack shape (Z, Y, X): {img_cpu.shape}")
    img = cp.asarray(img_cpu, dtype=cp.float32)

    t0 = time.time()
    bg_mask = ndi_cp.gaussian_filter(img, sigma=cfg["MASK_BG_SUBTRACTION_SIGMA"], axes=[1, 2])

    base_mask_otsu = None
    base_masks_ladder = None
    adaptive_base_stats = {"adaptive_base": False}

    if cfg.get("ADAPTIVE_BASE_THRESHOLD"):
        base_mask, base_mask_otsu, base_masks_ladder, img_mask_base, base_thr, adaptive_base_stats = (
            build_adaptive_base_mask(img, bg_mask, cfg)
        )
    else:
        img_mask_base = cp.where(img > bg_mask, img - bg_mask, 0).astype(cp.float32)
        if cfg["APPLY_GAUSSIAN_BLUR"]:
            img_mask_base = ndi_cp.gaussian_filter(img_mask_base, sigma=cfg["GAUSSIAN_BLUR_SIGMA"], axes=[1, 2])
        if cfg["APPLY_MEDIAN_FILTER"]:
            img_mask_base = ndi_cp.median_filter(img_mask_base, size=cfg["MEDIAN_FILTER_SIZE"])
        if cfg["APPLY_LOG_TRANSFORM"]:
            img_mask_base = cp.log1p(img_mask_base)
        if cfg["APPLY_SQRT_TRANSFORM"]:
            img_mask_base = cp.sqrt(img_mask_base)
        base_thr = otsu_threshold_gpu(img_mask_base)
        base_mask = cp.asnumpy(img_mask_base > base_thr)

    timing["base_preprocess"] = time.time() - t0

    t0 = time.time()
    sqrt_img = cp.sqrt(img)
    blur_sqrt = ndi_cp.gaussian_filter(sqrt_img, sigma=cfg["BG_SUBTRACTION_SIGMA"], axes=[1, 2])
    sqrt_unsharp = cp.maximum(sqrt_img - cfg["UNSHARP_WEIGHT"] * blur_sqrt, 0)
    img_nobg = cp.square(sqrt_unsharp)
    sqrt_thr = otsu_threshold_gpu(img_nobg)
    timing["sqrt_preprocess"] = time.time() - t0

    img_nobg_cpu = cp.asnumpy(img_nobg)
    sqrt_thr = float(sqrt_thr)

    sqrt_mask_otsu = None
    sqrt_masks_ladder = None
    if cfg.get("ADAPTIVE_SQRT_THRESHOLD"):
        sqrt_mask, sqrt_mask_otsu, sqrt_masks_ladder, adaptive_sqrt_stats = build_adaptive_sqrt_mask(
            img_nobg_cpu, sqrt_thr, cfg
        )
    else:
        sqrt_mask = img_nobg_cpu > sqrt_thr
        adaptive_sqrt_stats = {"adaptive_sqrt": False}

    sqrt_mask = _binary_close(sqrt_mask, cfg.get("SQRT_MASK_CLOSE_RADIUS"))
    region_mask = build_region_mask(base_mask, cfg)
    img_mask_base_cpu = img_mask_base if cfg.get("ADAPTIVE_BASE_THRESHOLD") else cp.asnumpy(img_mask_base)

    watershed_mask = region_mask if cfg.get("WATERSHED_MASK") == "region" else base_mask
    seed_mask = sqrt_mask & watershed_mask if cfg.get("USE_SQRT_SEED", True) else watershed_mask

    t0 = time.time()
    _, base_cc = ndi_cpu.label(base_mask)
    _, region_cc = ndi_cpu.label(region_mask)
    timing["base_label"] = time.time() - t0

    markers = None
    marker_count = 0
    unit_objects = int(ndi_cpu.label(sqrt_mask)[1])
    merge_count = 0

    if cfg["APPLY_WATERSHED"]:
        t0 = time.time()
        marker_unit = cfg.get("MARKER_UNIT", "sqrt")
        if cfg["MARKER_MODE"] == "global":
            markers, marker_count = find_markers_global(
                img_mask_base_cpu, watershed_mask, seed_mask, cfg
            )
            unit_objects = int(region_cc) if marker_unit == "region" else unit_objects
        elif marker_unit == "region":
            markers, marker_count, unit_objects = find_markers_per_region(
                img_mask_base_cpu, region_mask, sqrt_mask, cfg, log_fn=log_fn
            )
        else:
            markers, marker_count, unit_objects = find_markers_per_object(
                img_mask_base_cpu, base_mask, sqrt_mask, cfg, log_fn=log_fn
            )
        timing["markers"] = time.time() - t0

        t0 = time.time()
        if cfg.get("WATERSHED_TOPOGRAPHY") == "distance":
            topography = -ndi_cpu.distance_transform_edt(watershed_mask)
        else:
            topography = -img_mask_base_cpu
        labels = watershed(topography, markers, mask=watershed_mask)
        timing["watershed"] = time.time() - t0

        t0 = time.time()
        labels, merge_count = merge_weak_boundary_labels(labels, cfg)
        timing["merge"] = time.time() - t0
    else:
        labels, _ = ndi_cpu.label(watershed_mask)
        merge_count = 0

    t0 = time.time()
    labels, fragment_merge_count = merge_small_fragments_to_nearest(labels, cfg, log_fn=log_fn)
    timing["merge_small_fragments"] = time.time() - t0
    merge_count += fragment_merge_count

    t0 = time.time()
    labels = apply_post_filter(labels, cfg)
    timing["post_filter"] = time.time() - t0
    timing["total"] = time.time() - t_total

    diagnostic = {
        "base_cc": int(base_cc),
        "region_cc": int(region_cc),
        "sqrt_objects": int(ndi_cpu.label(sqrt_mask)[1]),
        "unit_objects": int(unit_objects),
        "marker_count": marker_count,
        "merge_count": int(merge_count),
        "fragment_merge_count": int(fragment_merge_count),
        "marker_unit": cfg.get("MARKER_UNIT", "sqrt"),
        "watershed_mask": cfg.get("WATERSHED_MASK", "base"),
        "base_otsu_thr": float(base_thr),
        "sqrt_otsu_thr": sqrt_thr,
        **adaptive_base_stats,
        **adaptive_sqrt_stats,
    }

    return SegmentationResult(
        labels=labels,
        diagnostic=diagnostic,
        timing=timing,
    )
  
