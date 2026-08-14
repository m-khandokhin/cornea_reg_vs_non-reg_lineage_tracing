#!/usr/bin/env python3
"""Confetti correction, Otsu masks, and nuclei colour assignment for fused TIFF stacks.

Pipeline:

  1. Load channels 2–5 (GFP, YFP, Tomato, mCer) — no reslice, no downsample
  2. Confetti bleed-through correction (rolling-ball background subtraction)
  3. Save 4‑channel stack: GFP, YFP, Tomato, mCer
  4. Otsu thresholding per channel → binary masks
  5. Load nuclei_table.csv for each sample, check centroids against colour masks
  6. Save nuclei_table_confetti.csv with colour columns (color_GFP, color_YFP,
     color_Tomato, color_mCer)

Dependencies: numpy, tifffile, scikit-image
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile
from skimage.filters import threshold_otsu

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

log: logging.Logger = logging.getLogger("confetti")


def setup_logger(log_path: str | Path | None) -> logging.Logger:
    """Configure logger: always console, optionally file."""
    logger = logging.getLogger("confetti")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Console handler — INFO level
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler — DEBUG level (captures everything)
    if log_path is not None:
        fh = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_DIRECTORY = Path(r"path\to\images")
CHANNEL_PATTERN = re.compile(r"^(?:(rot)_)?(.+?)_fused_tp_0_ch_(\d+)\.tif$")
CONFETTI_CHANNELS = (2, 3, 4, 5)
CHANNEL_LABELS = ("GFP", "YFP", "Tomato", "mCer")
DEFAULT_WORKERS = max(1, (os.cpu_count() or 4) - 1)

NUCLEI_TABLES_ROOT = Path(
    r"path\to\centroids\csv"
)
NUCLEI_GROUPS = ("Prrx1",)

LOG_DIR = Path(__file__).resolve().parent / "logs"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetConfig:
    root: Path
    input_dir: Path
    output_dir: Path
    layout: str
    sample_prefix: str | None


# ---------------------------------------------------------------------------
# Sample discovery
# ---------------------------------------------------------------------------

def discover_samples_flat(input_dir: Path, sample_prefix: str | None) -> list[str]:
    """Discover samples from flat TIFF directory."""
    channels_by_sample: dict[str, set[int]] = {}
    for path in input_dir.iterdir():
        if not path.is_file() or path.name.startswith("rot_"):
            continue
        match = CHANNEL_PATTERN.match(path.name)
        if not match:
            continue
        _, sample, channel = match.groups()
        if sample_prefix and not sample.startswith(sample_prefix):
            continue
        channels_by_sample.setdefault(sample, set()).add(int(channel))

    return sorted(
        sample
        for sample, channels in channels_by_sample.items()
        if set(CONFETTI_CHANNELS).issubset(channels)
    )


def discover_samples_full(root: Path, sample_prefix: str | None) -> list[str]:
    """Discover samples from nested '_full' subdirectory layout."""
    samples: list[str] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not entry.name.endswith("_full"):
            continue
        sample = entry.name.removesuffix("_full")
        if sample_prefix and not sample.startswith(sample_prefix):
            continue
        # Check that all confetti channels exist
        nested = entry / entry.name
        if not nested.is_dir():
            continue
        missing = [
            ch for ch in CONFETTI_CHANNELS
            if not (nested / f"{sample}_fused_tp_0_ch_{ch}.tif").is_file()
        ]
        if missing:
            continue
        samples.append(sample)
    return samples


def discover_samples(config: DatasetConfig) -> list[str]:
    if config.layout == "full":
        return discover_samples_full(config.root, config.sample_prefix)
    return discover_samples_flat(config.input_dir, config.sample_prefix)


def input_channel_path(config: DatasetConfig, sample: str, channel: int) -> Path:
    """Return path to a single channel TIFF for *sample*."""
    if config.layout == "full":
        return (
            config.root
            / f"{sample}_full"
            / f"{sample}_full"
            / f"{sample}_fused_tp_0_ch_{channel}.tif"
        )
    return config.input_dir / f"{sample}_fused_tp_0_ch_{channel}.tif"


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_and_prepare_channel(path: Path) -> np.ndarray:
    """Load a single‑channel TIFF stack; no reslice, no downsample."""
    with tifffile.TiffFile(path) as tif:
        volume = tif.series[0].asarray()
    return np.asarray(volume)


def save_confetti_stack(path: Path, stack: np.ndarray) -> None:
    """Save 4‑channel confetti stack as ImageJ composite TIFF."""
    tifffile.imwrite(
        path,
        stack,
        imagej=True,
        metadata={
            "axes": "ZCYX",
            "Labels": list(CHANNEL_LABELS),
            "mode": "composite",
        },
        compression=None,
    )


# ---------------------------------------------------------------------------
# Background subtraction (GPU-accelerated 3D via CuPy with CPU fallback)
# ---------------------------------------------------------------------------

def subtract_background_gpu(stack: np.ndarray, radius: int, log: logging.Logger) -> np.ndarray:
    """GPU‑accelerated 3D Gaussian blur background subtraction.

    Processes in Z-chunks if the stack is too large for GPU memory.
    Falls back to CPU slice-by-slice if CuPy is not available.
    Sigma = radius / 2 approximates the smoothing of a rolling ball.
    """
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import gaussian_filter as cp_gaussian_filter
    except ImportError:
        log.warning("CuPy not available, falling back to CPU subtract_background")
        return subtract_background_cpu(stack, radius, log)

    sigma = max(1.0, radius / 2.0)
    z_size = stack.shape[0]

    # Estimate memory per chunk: ~4 bytes per voxel (float32) × 2 (input + output)
    # Aim for ~4 GB per chunk to stay well within 49 GB VRAM
    bytes_per_voxel = 4  # float32
    voxels_per_slice = stack.shape[1] * stack.shape[2]
    slices_per_chunk = max(1, min(z_size, int(4e9 / (bytes_per_voxel * 2 * voxels_per_slice))))

    log.info("    GPU bg subtraction (σ=%.1f, %d Z-slices, %d per chunk)...",
             sigma, z_size, slices_per_chunk)

    result = np.empty_like(stack, dtype=np.uint8)
    t_start = time.perf_counter()
    gpu_time = 0.0

    for chunk_start in range(0, z_size, slices_per_chunk):
        chunk_end = min(chunk_start + slices_per_chunk, z_size)
        chunk = stack[chunk_start:chunk_end]

        t0 = time.perf_counter()
        chunk_gpu = cp.asarray(chunk, dtype=cp.float32)
        background_gpu = cp_gaussian_filter(chunk_gpu, sigma=sigma, mode='constant')
        result_gpu = cp.clip(chunk_gpu - background_gpu, 0, 255).astype(cp.uint8)
        result[chunk_start:chunk_end] = cp.asnumpy(result_gpu)

        del chunk_gpu, background_gpu, result_gpu
        cp.get_default_memory_pool().free_all_blocks()
        gpu_time += time.perf_counter() - t0

    log.info("    GPU bg subtraction done in %.1fs (GPU: %.1fs)",
             time.perf_counter() - t_start, gpu_time)
    return result


def subtract_background_cpu(stack: np.ndarray, radius: int, log: logging.Logger) -> np.ndarray:
    """CPU fallback: slice-by-slice cv2.GaussianBlur with ThreadPool."""
    from concurrent.futures import ThreadPoolExecutor

    sigma = max(1.0, radius / 2.0)
    log.info("    CPU bg subtraction (σ=%.1f, %d Z-slices)...", sigma, stack.shape[0])
    output = np.empty_like(stack, dtype=np.uint8)
    z_size = stack.shape[0]

    def _process_slice(z_index: int) -> tuple[int, np.ndarray]:
        plane = stack[z_index]
        bg = cv2.GaussianBlur(plane, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return z_index, np.clip(
            plane.astype(np.float64) - bg.astype(np.float64), 0, 255
        ).astype(np.uint8)

    with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        futures = [executor.submit(_process_slice, z) for z in range(z_size)]
        for future in futures:
            z_idx, result_plane = future.result()
            output[z_idx] = result_plane

    return output


# ---------------------------------------------------------------------------
# GPU Confetti correction (all bleed‑through + bg sub on GPU, Z‑chunked)
# ---------------------------------------------------------------------------

def process_confetti(
    gfp: np.ndarray,
    mcer: np.ndarray,
    tomato: np.ndarray,
    yfp: np.ndarray,
    log: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full confetti bleed‑through + background subtraction on GPU with Z‑chunking.

    Loads all 4 channels by chunks, does ALL operations on GPU, downloads result.
    Rolling‑ball radii scaled 4.5× (3→14, 8→36).
    """
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import gaussian_filter as cp_gaussian
    except ImportError:
        log.warning("CuPy not available for confetti, falling back to CPU")
        return _process_confetti_cpu(gfp, mcer, tomato, yfp, log)

    z_size = gfp.shape[0]
    voxels_per_slice = gfp.shape[1] * gfp.shape[2]
    # ~10 GB VRAM limit per chunk (of 49 GB on RTX 6000)
    slices_per_chunk = max(1, min(z_size, int(10e9 // (4 * 2 * voxels_per_slice))))

    log.info("  GPU confetti (%d Z-slices, %d per chunk)...", z_size, slices_per_chunk)
    t0 = time.perf_counter()

    out_gfp = np.empty_like(gfp)
    out_yfp = np.empty_like(yfp)
    out_tomato = np.empty_like(tomato)
    out_mcer = np.empty_like(mcer)

    for chunk_start in range(0, z_size, slices_per_chunk):
        chunk_end = min(chunk_start + slices_per_chunk, z_size)

        # Load chunk of all 4 channels to GPU
        g_gpu = cp.asarray(gfp[chunk_start:chunk_end], dtype=cp.float32)
        m_gpu = cp.asarray(mcer[chunk_start:chunk_end], dtype=cp.float32)
        t_gpu = cp.asarray(tomato[chunk_start:chunk_end], dtype=cp.float32)
        y_gpu = cp.asarray(yfp[chunk_start:chunk_end], dtype=cp.float32)
        y_orig_gpu = y_gpu.copy()  # save original YFP for GFP bleed correction

        # 1) Tomato: bg subtraction only (sigma = 14/2 = 7)
        bg_t = cp_gaussian(t_gpu, sigma=7.0, mode='constant')
        t_gpu = cp.clip(t_gpu - bg_t, 0, 255).astype(cp.uint8)
        del bg_t

        # 2) mCer: subtract GFP*0.36, then bg subtraction (sigma = 36/2 = 18)
        m_gpu = cp.clip(m_gpu - g_gpu * 0.36, 0, 255).astype(cp.uint8)
        bg_m = cp_gaussian(m_gpu.astype(cp.float32), sigma=18.0, mode='constant')
        m_gpu = cp.clip(m_gpu.astype(cp.float32) - bg_m, 0, 255).astype(cp.uint8)
        del bg_m

        # 3) YFP: subtract GFP*0.16, then bg subtraction (sigma = 14/2 = 7)
        y_gpu = cp.clip(y_gpu - g_gpu * 0.16, 0, 255).astype(cp.uint8)
        bg_y = cp_gaussian(y_gpu.astype(cp.float32), sigma=7.0, mode='constant')
        y_gpu = cp.clip(y_gpu.astype(cp.float32) - bg_y, 0, 255).astype(cp.uint8)
        del bg_y

        # 4) GFP: subtract YFP_orig*0.8, constant 25, then bg (sigma = 14/2 = 7)
        g_gpu = cp.clip(g_gpu - y_orig_gpu * 0.8, 0, 255).astype(cp.uint8)
        g_gpu = cp.clip(g_gpu.astype(cp.float32) - 25.0, 0, 255).astype(cp.uint8)
        bg_g = cp_gaussian(g_gpu.astype(cp.float32), sigma=7.0, mode='constant')
        g_gpu = cp.clip(g_gpu.astype(cp.float32) - bg_g, 0, 255).astype(cp.uint8)
        del bg_g, y_orig_gpu

        # Download results
        out_tomato[chunk_start:chunk_end] = cp.asnumpy(t_gpu)
        out_mcer[chunk_start:chunk_end] = cp.asnumpy(m_gpu)
        out_yfp[chunk_start:chunk_end] = cp.asnumpy(y_gpu)
        out_gfp[chunk_start:chunk_end] = cp.asnumpy(g_gpu)

        del g_gpu, m_gpu, t_gpu, y_gpu
        cp.get_default_memory_pool().free_all_blocks()

    log.info("  GPU confetti done in %.1fs", time.perf_counter() - t0)
    return out_gfp, out_yfp, out_tomato, out_mcer


def _process_confetti_cpu(
    gfp: np.ndarray, mcer: np.ndarray, tomato: np.ndarray,
    yfp: np.ndarray, log: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CPU fallback for confetti correction."""
    def _sub(a, b): return np.clip(a.astype(np.int16) - b.astype(np.int16), 0, 255).astype(np.uint8)
    def _scale(s, f): return np.clip(s.astype(np.float32) * f, 0, 255).astype(np.uint8)

    yfp_original = yfp.copy()
    tomato = subtract_background_cpu(tomato, 14, log)
    mcer = _sub(mcer, _scale(gfp, 0.36))
    mcer = subtract_background_cpu(mcer, 36, log)
    yfp_corr = _sub(yfp, _scale(gfp, 0.16))
    yfp_corr = subtract_background_cpu(yfp_corr, 14, log)
    gfp = _sub(gfp, _scale(yfp_original, 0.8))
    gfp = _sub(gfp, np.uint8(25))
    gfp = subtract_background_cpu(gfp, 14, log)
    return gfp, yfp_corr, tomato, mcer


def merge_channels(
    gfp: np.ndarray,
    yfp: np.ndarray,
    tomato: np.ndarray,
    mcer: np.ndarray,
) -> np.ndarray:
    """Stack 4 channels → (Z, 4, Y, X)."""
    return np.stack([gfp, yfp, tomato, mcer], axis=1)


# ---------------------------------------------------------------------------
# Otsu thresholding (GPU‑accelerated with Z‑chunking)
# ---------------------------------------------------------------------------

def otsu_mask_3d(stack: np.ndarray) -> np.ndarray:
    """Binary mask of a 3‑D stack via global Otsu threshold.

    Uses GPU (CuPy) with Z‑chunking for large stacks.
    Falls back to CPU skimage Otsu if CuPy is unavailable.
    """
    try:
        import cupy as cp
        _has_cupy = True
    except ImportError:
        _has_cupy = False

    if not _has_cupy:
        thresh = threshold_otsu(stack)
        return (stack > thresh).astype(np.uint8)

    # GPU‑accelerated Otsu with Z‑chunking
    z_size = stack.shape[0]
    voxels_per_slice = stack.shape[1] * stack.shape[2]
    # Aim for ~2 GB per chunk
    slices_per_chunk = max(1, min(z_size, int(2e9 // voxels_per_slice)))

    # Compute global histogram via chunked GPU histogram
    total_hist = np.zeros(256, dtype=np.int64)
    for chunk_start in range(0, z_size, slices_per_chunk):
        chunk_end = min(chunk_start + slices_per_chunk, z_size)
        chunk = stack[chunk_start:chunk_end]

        chunk_gpu = cp.asarray(chunk, dtype=cp.uint8)
        # CuPy histogram
        hist_gpu = cp.histogram(chunk_gpu, bins=256, range=(0, 255))[0]
        total_hist += cp.asnumpy(hist_gpu).astype(np.int64)

        del chunk_gpu, hist_gpu
        cp.get_default_memory_pool().free_all_blocks()

    # Apply Otsu on the cumulative histogram (CPU, tiny data)
    thresh = _otsu_from_histogram(total_hist)

    # Apply threshold via GPU with Z‑chunking
    result = np.empty_like(stack, dtype=np.uint8)
    for chunk_start in range(0, z_size, slices_per_chunk):
        chunk_end = min(chunk_start + slices_per_chunk, z_size)
        chunk = stack[chunk_start:chunk_end]

        chunk_gpu = cp.asarray(chunk, dtype=cp.uint8)
        mask_gpu = (chunk_gpu > thresh).astype(cp.uint8)
        result[chunk_start:chunk_end] = cp.asnumpy(mask_gpu)

        del chunk_gpu, mask_gpu
        cp.get_default_memory_pool().free_all_blocks()

    return result


def _otsu_from_histogram(hist: np.ndarray) -> int:
    """Compute Otsu threshold from a pre‑computed histogram (256 bins)."""
    total = hist.sum()
    if total == 0:
        return 0

    sum_total = np.dot(np.arange(256, dtype=np.float64), hist.astype(np.float64))
    sum_b = 0.0
    w_b = 0
    w_f = 0
    var_max = 0.0
    threshold = 0

    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break

        sum_b += t * hist[t]
        mu_b = sum_b / w_b
        mu_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (mu_b - mu_f) ** 2

        if var_between > var_max:
            var_max = var_between
            threshold = t

    return int(threshold)


# ---------------------------------------------------------------------------
# Nuclei colour assignment
# ---------------------------------------------------------------------------

def process_nuclei_table(
    nuclei_csv_path: Path,
    masks: list[np.ndarray],
    channel_names: list[str],
    log: logging.Logger,
) -> bool:
    """
   Load nuclei_table.csv, check centroids by extracting
     7×7×7 cube aroundа.

    For each centroid the threshold is >=10% voxels in 7×7×7 cube should be the signal
    """
    import pandas as pd

    if not nuclei_csv_path.is_file():
        log.warning("  nuclei_table.csv not found: %s", nuclei_csv_path)
        return False

    output_path = nuclei_csv_path.parent / "nuclei_table_confetti.csv"
    if output_path.is_file():
        log.info("  nuclei_table_confetti.csv exists, skipping")
        return True

    log.info("  Loading %s", nuclei_csv_path.name)
    df = pd.read_csv(nuclei_csv_path)
    n_rows = len(df)
    log.info("  Loaded %d rows", n_rows)

    centroid_z = df["centroid_z"].values.astype(np.intp)
    centroid_y = df["centroid_y"].values.astype(np.intp)
    centroid_x = df["centroid_x"].values.astype(np.intp)

    # Use CPU vectorized cube extraction for density maps.
    # GPU uniform_filter is too large for full stacks (90 GB → 361 GB float32).
    # CPU has 2048 GB RAM — ample for the fancy indexing approach.
    log.info("  Using CPU vectorized cube extraction for density maps")

    r = 3
    offsets = np.array([(dz, dy, dx)
        for dz in range(-r, r+1)
        for dy in range(-r, r+1)
        for dx in range(-r, r+1)], dtype=np.intp)

    color_data: dict[str, np.ndarray] = {}
    for ch_name, mask in zip(channel_names, masks):
        t0 = time.perf_counter()
        log.info("    Computing density map for %s (shape=%s)...", ch_name, mask.shape)

        cz_all = centroid_z[:, np.newaxis] + offsets[np.newaxis, :, 0]
        cy_all = centroid_y[:, np.newaxis] + offsets[np.newaxis, :, 1]
        cx_all = centroid_x[:, np.newaxis] + offsets[np.newaxis, :, 2]

        np.clip(cz_all, 0, mask.shape[0] - 1, out=cz_all)
        np.clip(cy_all, 0, mask.shape[1] - 1, out=cy_all)
        np.clip(cx_all, 0, mask.shape[2] - 1, out=cx_all)

        cube_values = mask[cz_all, cy_all, cx_all]
        signal_density = np.mean(cube_values.astype(np.float32), axis=1)

        del cz_all, cy_all, cx_all, cube_values

        is_positive = signal_density >= 0.10

        col_name = f"color_{ch_name}"
        color_data[col_name] = is_positive.astype(np.uint8)

        n_pos = np.count_nonzero(is_positive)
        log.info("    %s: %d/%d positive (%.1f%%) in %.1fs",
                 col_name, n_pos, n_rows, 100 * n_pos / n_rows,
                 time.perf_counter() - t0)

        del signal_density, is_positive

    for col_name, values in color_data.items():
        df[col_name] = values

    log.info("  Saving %s ...", output_path.name)
    df.to_csv(output_path, index=False)
    log.info("  Written %s (%d rows, %.0f MB)", output_path.name, n_rows,
             output_path.stat().st_size / 1e6)

    return True


def find_and_process_nuclei_tables(
    sample: str,
    masks: list[np.ndarray],
    channel_names: list[str],
) -> None:
    """Search for *nuclei_table.csv* in both groups and process if found."""
    found = False
    for group in NUCLEI_GROUPS:
        csv_path = NUCLEI_TABLES_ROOT / group / f"{sample}_full" / "nuclei_table.csv"
        if csv_path.is_file():
            found = True
            log.info("    Found nuclei table: %s", csv_path)
            process_nuclei_table(csv_path, masks, channel_names, log)
    if not found:
        log.warning(
            "    No nuclei_table.csv found for sample '%s' in groups %s",
            sample, NUCLEI_GROUPS,
        )


# ---------------------------------------------------------------------------
# Per‑sample pipeline
# ---------------------------------------------------------------------------

def process_sample(
    config: DatasetConfig,
    sample: str,
    workers: int,
    skip_existing: bool,
    sample_idx: int = 0,
    total_samples: int = 0,
) -> bool:
    """Run the full confetti pipeline for one sample (no TIFF output, only CSV)."""
    progress = f"[{sample_idx}/{total_samples}]" if total_samples else ""
    log.info("%s === %s ===", progress, sample)

    channel_paths = {
        channel: input_channel_path(config, sample, channel)
        for channel in CONFETTI_CHANNELS
    }
    missing = [ch for ch, path in channel_paths.items() if not path.is_file()]
    if missing:
        log.warning("  Missing input channels: %s", missing)
        return False

    # Check if CSV was already written (skip silently)
    all_done = True
    for group in NUCLEI_GROUPS:
        csv_path = NUCLEI_TABLES_ROOT / group / f"{sample}_full" / "nuclei_table_confetti.csv"
        if csv_path.is_file():
            log.info("  CSV already exists: %s (skipping)", csv_path)
        else:
            all_done = False
    if skip_existing and all_done:
        log.info("  All CSVs exist for %s, skipping", sample)
        return True

    t0 = time.perf_counter()

    # 1. Load channels
    channel_keys = {2: "gfp", 3: "mcer", 5: "yfp", 4: "tomato"}
    stacks: dict[str, np.ndarray] = {}
    for channel, key in channel_keys.items():
        log.info("  Loading ch%d '%s'...", channel, key)
        stacks[key] = load_and_prepare_channel(channel_paths[channel])
    log.info("  Channels loaded in %.1fs", time.perf_counter() - t0)

    # 2. Confetti correction (in-memory only, no TIFF output)
    t1 = time.perf_counter()
    gfp, yfp_corr, tomato, mcer = process_confetti(
        stacks["gfp"], stacks["mcer"], stacks["tomato"], stacks["yfp"], log
    )
    # free raw stacks
    del stacks
    log.info("  Confetti correction in %.1fs", time.perf_counter() - t1)

    # 3. Otsu masks per channel
    t2 = time.perf_counter()
    log.info("  Computing Otsu masks...")
    gfp_mask = otsu_mask_3d(gfp)
    yfp_mask = otsu_mask_3d(yfp_corr)
    tomato_mask = otsu_mask_3d(tomato)
    mcer_mask = otsu_mask_3d(mcer)
    # free corrected stacks (masks are smaller uint8 binary)
    del gfp, yfp_corr, tomato, mcer
    log.info("  Otsu masks done in %.1fs", time.perf_counter() - t2)

    # 4. Nuclei tables (only CSV output)
    t3 = time.perf_counter()
    channel_names = ["GFP", "YFP", "Tomato", "mCer"]
    masks_list = [gfp_mask, yfp_mask, tomato_mask, mcer_mask]
    find_and_process_nuclei_tables(sample, masks_list, channel_names)
    del gfp_mask, yfp_mask, tomato_mask, mcer_mask, masks_list
    log.info(
        "  Nuclei tables in %.1fs; total %.1fs",
        time.perf_counter() - t3,
        time.perf_counter() - t0,
    )

    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_config(args: argparse.Namespace) -> DatasetConfig:
    """Build DatasetConfig from parsed CLI arguments."""
    input_dir = args.directory.resolve()
    root = args.root.resolve() if args.root is not None else input_dir.parent
    return DatasetConfig(
        root=root,
        input_dir=input_dir,
        output_dir=(args.output_dir or input_dir).resolve(),
        layout=args.layout,
        sample_prefix=args.sample_prefix,
    )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Confetti correction → Otsu masks → nuclei colour assignment. "
            "Processes channels 2–5 (GFP, YFP, Tomato, mCer) from fused TIFF stacks, "
            "applies bleed‑through correction and rolling‑ball background subtraction, "
            "then assigns colours to nuclei from matching nuclei_table.csv files."
        )
    )
    parser.add_argument(
        "--layout",
        choices=("flat", "full"),
        default="flat",
        help="flat: TIFFs in --directory (default). full: kept for compatibility.",
    )
    parser.add_argument(
        "--directory",
        type=Path,
        default=DEFAULT_DIRECTORY,
        help="Input directory containing fused TIFF files (default: Downsampled folder).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Dataset root for full layout (kept for compatibility).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: same as --directory).",
    )
    parser.add_argument(
        "--sample-prefix",
        type=str,
        default=None,
        help="Process only samples whose names start with this prefix (e.g. Tmx_pos).",
    )
    parser.add_argument(
        "--sample",
        action="append",
        default=[],
        help="Process only this sample (repeatable). Default: auto-discover.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Parallel workers for background subtraction (default: CPU count − 1).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip samples whose confetti stack already exists.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    config = build_config(args)

    # Setup logger
    log_dir = LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "confetti_pipeline.log"
    setup_logger(log_path)

    log.info("=" * 60)
    log.info("Confetti Mask Colors — START")
    log.info("=" * 60)
    log.info("Layout: %s", config.layout)
    log.info("Input:  %s", config.input_dir)
    log.info("Output: %s", config.output_dir)
    log.info("Prefix: %s", config.sample_prefix or "(any)")
    log.info("Log:    %s", log_path)

    if not config.input_dir.is_dir():
        log.error("Input directory not found: %s", config.input_dir)
        return 1

    samples = args.sample or discover_samples(config)
    if not samples:
        log.warning("No matching samples found.")
        return 1

    log.info("Samples: %d", len(samples))
    log.info("Workers: %d", args.workers)
    log.info("-" * 60)

    started = time.perf_counter()
    ok = 0
    n = len(samples)
    for i, sample in enumerate(samples, start=1):
        if process_sample(
            config,
            sample,
            workers=args.workers,
            skip_existing=args.skip_existing,
            sample_idx=i,
            total_samples=n,
        ):
            ok += 1

    elapsed = time.perf_counter() - started
    log.info("-" * 60)
    log.info(
        "Done: %d/%d samples in %.1f min (%.1f s)",
        ok, n, elapsed / 60, elapsed,
    )
    log.info("=" * 60)
    return 0 if ok == len(samples) else 2


if __name__ == "__main__":
    raise SystemExit(main())
