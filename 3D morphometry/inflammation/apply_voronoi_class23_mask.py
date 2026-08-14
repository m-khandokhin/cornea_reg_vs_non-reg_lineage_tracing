#!/usr/bin/env python3
"""
Voronoi-mask downsampled channel 1 by centroids of classes 2 and 3
with latitude_deg < 30 (apical cornea region).

For each _3d_ sample:
  1. Load nuclei_table.csv → centroids (Z,Y,X) + class labels + latitude_deg
  2. Scale centroids to downsampled space: scaled = centroid / 4.5
  3. Build scipy.spatial.cKDTree (all centroids)
  4. Load downsampled ch_1 TIFF (memmap via tifffile)
  5. Per Z-slice: KDTree query → keep pixel if nearest centroid
     has class ∈ {2,3} AND latitude_deg < 30
  6. Write result as *_class23.tif

Usage:
  python apply_voronoi_class23_mask.py --dataset Pthrp
  python apply_voronoi_class23_mask.py --dataset Prrx1
  python apply_voronoi_class23_mask.py --dataset all
  python apply_voronoi_class23_mask.py --dataset all --skip-existing
"""

import argparse
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import cKDTree

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("voronoi_class23")

SCALE = 4.5  # downsampling factor

# ── dataset definitions ──────────────────────────────────────────────────

PTHRP_SAMPLES = [
    "05M_3d_381_L", "05M_3d_381_R", "05M_3d_385_L", "05M_3d_385_R",
    "05M_3d_425_L", "05M_3d_430_L", "05M_3d_430_R",
    "15M_3d_383_L", "15M_3d_383_R", "15M_3d_384_L", "15M_3d_384_R",
    "15M_3d_416_L", "15M_3d_416_R", "15M_3d_420_L", "15M_3d_420_R",
    "15M_3d_878_L",
]

PRRX1_SAMPLES = [
    "05M_3d_L_426", "05M_3d_L_433", "05M_3d_L_724", "05M_3d_L_725",
    "05M_3d_R_426", "05M_3d_R_433", "05M_3d_R_724", "05M_3d_R_725",
    "15M_3d_L_726", "15M_3d_L_727",
    "15M_3d_R_512", "15M_3d_R_514", "15M_3d_R_726", "15M_3d_R_727",
]

# ── path helpers ─────────────────────────────────────────────────────────

BASE_CLEAN = Path(
    r"path\to\centroids\csv"
)

PTHRP_DOWNSAMPLED_DIR = Path(
    r"path\to\pthrp"
)
PRRX1_DOWNSAMPLED_DIR = Path(
    r"path\to\prrx1"
)

# Pthrp: some files have "rot_" prefix
PTHRP_ROT_PREFIX = "rot_"


def _resolve_tiff_path(sample: str, dataset: str) -> Path | None:
    """Return the path to the downsampled ch_1 TIFF, or None."""
    if dataset == "Pthrp":
        base_dir = PTHRP_DOWNSAMPLED_DIR
        candidates = [
            base_dir / f"{sample}_fused_tp_0_ch_1.tif",
            base_dir / f"{PTHRP_ROT_PREFIX}{sample}_fused_tp_0_ch_1.tif",
        ]
    else:  # Prrx1
        base_dir = PRRX1_DOWNSAMPLED_DIR
        candidates = [
            base_dir / f"{sample}_fused_tp_0_ch_1.tif",
        ]

    for p in candidates:
        if p.is_file():
            return p
    return None


def _nuclei_csv_path(sample: str, dataset: str) -> Path:
    return (
        BASE_CLEAN
        / dataset
        / f"{sample}_full"
        / "nuclei_table.csv"
    )


def _output_path(tiff_path: Path) -> Path:
    """Replace '_ch_1' with '_ch_1_class23' in the filename."""
    name = tiff_path.name
    new_name = name.replace("_ch_1", "_ch_1_class23")
    # Avoid double replacement if already present
    if new_name == name:
        stem = tiff_path.stem
        new_name = f"{stem}_class23.tif"
    return tiff_path.parent / new_name


# ── per-slice worker ────────────────────────────────────────────────────

def _process_slice(
    z_idx: int,
    slice_data: np.ndarray,
    coords_yx: np.ndarray,  # (H*W, 2) – y, x grid for this slice
    tree: cKDTree,
    is_keep: np.ndarray,  # (N,) – bool mask: centroid kept if True (class∈{2,3} AND latitude_deg<30)
    z_float: float,
) -> np.ndarray:
    """Process one Z-slice: return masked slice.

    KD-tree contains ALL centroids (all classes).
    Only pixels whose NEAREST centroid has is_keep=True are kept.
    """
    H, W = slice_data.shape
    n_pixels = H * W

    # Build (Z, Y, X) coordinate array for every pixel in this slice
    z_coords = np.full(n_pixels, z_float, dtype=np.float32)
    pixel_coords = np.column_stack([z_coords, coords_yx])  # (N, 3)

    # Nearest centroid among ALL centroids (all classes)
    distances, indices = tree.query(pixel_coords, k=1, workers=-1)

    # Mask: keep pixels whose nearest centroid is_keep=True
    mask = is_keep[indices]

    out = np.zeros(n_pixels, dtype=slice_data.dtype)
    out[mask] = slice_data.ravel()[mask]
    return out.reshape(H, W)


# ── main processing function ────────────────────────────────────────────

def process_sample(sample: str, dataset: str, skip_existing: bool) -> dict:
    """Run Voronoi masking for one sample. Returns stats dict."""
    result = {
        "sample": sample,
        "dataset": dataset,
        "status": "ok",
        "n_centroids": 0,
        "class_counts": {},
        "shape": None,
        "time_s": 0.0,
        "output_path": None,
        "error": None,
    }
    t_start = time.perf_counter()

    # ── 1. Load nuclei_table.csv ────────────────────────────────────────
    csv_path = _nuclei_csv_path(sample, dataset)
    if not csv_path.is_file():
        result["status"] = "skipped"
        result["error"] = f"nuclei_table.csv not found: {csv_path}"
        return result

    df = pd.read_csv(csv_path)
    required_cols = {"centroid_z", "centroid_y", "centroid_x", "class", "latitude_deg"}
    missing = required_cols - set(df.columns)
    if missing:
        result["status"] = "error"
        result["error"] = f"Missing columns: {missing}"
        return result

    centroids = df[["centroid_z", "centroid_y", "centroid_x"]].values.astype(np.float32)
    classes = df["class"].values.astype(np.int32)
    latitude_deg = df["latitude_deg"].values.astype(np.float32)

    result["n_centroids"] = len(centroids)
    # Count classes
    unique, counts = np.unique(classes, return_counts=True)
    result["class_counts"] = dict(zip(unique.tolist(), counts.tolist()))

    # Build keep mask: class ∈ {2,3} AND latitude_deg < 30
    is_keep = np.isin(classes, [2, 3]) & (latitude_deg < 30.0)

    n_kept = int(is_keep.sum())
    log.info(f"  Centroids total={len(centroids)}, keep (class 2|3 & lat<30°)={n_kept}")
    result["n_kept"] = n_kept

    # ── 2. Scale ALL centroids ──────────────────────────────────────────
    # KD-tree must contain ALL centroids (all classes), so query can find
    # the true nearest centroid regardless of class.
    centroids_scaled = centroids / SCALE  # float32 – all centroids

    # ── 3. Build KD-tree from ALL centroids ─────────────────────────────
    tree = cKDTree(centroids_scaled)

    # ── 4. Locate / load TIFF ───────────────────────────────────────────
    tiff_path = _resolve_tiff_path(sample, dataset)
    if tiff_path is None:
        result["status"] = "skipped"
        result["error"] = "Downsampled ch_1 TIFF not found"
        return result

    # Output path
    out_path = _output_path(tiff_path)
    result["output_path"] = str(out_path)

    if skip_existing and out_path.is_file():
        result["status"] = "skipped"
        result["error"] = f"Output exists: {out_path.name}"
        return result

    # Memory-map the input TIFF
    log.info(f"  Loading TIFF: {tiff_path.name} …")
    with tifffile.TiffFile(tiff_path) as tif:
        # Check if it's a multi-page TIFF (3D stack)
        series = tif.series[0]
        shape = series.shape  # expected (Z, Y, X) or (Y, X)
        result["shape"] = shape
        log.info(f"  Shape: {shape}")

        if len(shape) == 2:
            # Single slice – treat as (1, Y, X)
            volume = series.asarray()
            volume = volume[np.newaxis, ...]
            Z, H, W = volume.shape
        elif len(shape) == 3:
            volume = series.asarray()
            Z, H, W = shape
        else:
            result["status"] = "error"
            result["error"] = f"Unexpected shape: {shape}"
            return result

    log.info(f"  Volume shape: ({Z}, {H}, {W}), dtype={volume.dtype}")

    # ── 5. Create output array ──────────────────────────────────────────
    out_volume = np.zeros_like(volume)

    # Pre-compute Y,X grid coordinates for all pixels in one slice
    y_grid, x_grid = np.meshgrid(
        np.arange(H, dtype=np.float32),
        np.arange(W, dtype=np.float32),
        indexing="ij",
    )
    coords_yx = np.column_stack([y_grid.ravel(), x_grid.ravel()])  # (H*W, 2)

    # ── 6. Process slices in parallel ───────────────────────────────────
    n_workers = max(1, os.cpu_count() - 1)
    log.info(f"  Processing {Z} slices with {n_workers} workers …")

    futures = {}
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        for z_idx in range(Z):
            # Z coordinate in scaled space (centroid Z is continuous)
            z_float = float(z_idx)  # slice index = scaled Z
            future = executor.submit(
                _process_slice,
                z_idx,
                volume[z_idx],
                coords_yx,
                tree,
                is_keep,
                z_float,
            )
            futures[future] = z_idx

        # Collect results
        done_count = 0
        for future in as_completed(futures):
            z_idx = futures[future]
            try:
                out_volume[z_idx] = future.result()
            except Exception as exc:
                log.error(f"  Error at slice {z_idx}: {exc}")
                out_volume[z_idx] = 0

            done_count += 1
            if done_count % 100 == 0 or done_count == Z:
                pct = done_count / Z * 100
                log.info(f"  Progress: {done_count}/{Z} slices ({pct:.0f}%)")

    # ── 7. Save result ──────────────────────────────────────────────────
    log.info(f"  Saving: {out_path.name} …")
    tifffile.imwrite(
        out_path,
        out_volume,
        imagej=True,
        metadata={"axes": "ZYX"},
    )

    elapsed = time.perf_counter() - t_start
    result["time_s"] = round(elapsed, 1)

    # Quick stats on output
    nz_count = np.count_nonzero(out_volume)
    total_vox = out_volume.size
    frac = nz_count / total_vox * 100
    log.info(
        f"  Done in {elapsed:.1f}s | "
        f"non-zero: {nz_count}/{total_vox} ({frac:.1f}%)"
    )

    return result


# ── CLI ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Voronoi mask downsampled ch_1 by class 2 & 3 centroids"
    )
    parser.add_argument(
        "--dataset",
        choices=["Pthrp", "Prrx1", "all"],
        default="all",
        help="Dataset to process",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip samples whose output file already exists",
    )
    args = parser.parse_args()

    datasets = []
    if args.dataset in ("Pthrp", "all"):
        datasets.append(("Pthrp", PTHRP_SAMPLES))
    if args.dataset in ("Prrx1", "all"):
        datasets.append(("Prrx1", PRRX1_SAMPLES))

    all_results = []
    for ds_name, samples in datasets:
        log.info(f"\n{'='*60}")
        log.info(f"Dataset: {ds_name}  ({len(samples)} samples)")
        log.info(f"{'='*60}")

        for sidx, sample in enumerate(samples, 1):
            log.info(f"\n[{sidx}/{len(samples)}] {sample}")
            res = process_sample(sample, ds_name, args.skip_existing)
            all_results.append(res)

            status_icon = {
                "ok": "✓",
                "skipped": "–",
                "error": "✗",
            }.get(res["status"], "?")
            if res["status"] == "ok":
                log.info(
                    f"  {status_icon} {sample} | "
                    f"centroids={res['n_centroids']} "
                    f"classes={res['class_counts']} "
                    f"shape={res['shape']} "
                    f"time={res['time_s']}s "
                    f"→ {Path(res['output_path']).name}"
                )
            else:
                log.info(f"  {status_icon} {sample} | {res['error']}")

    # ── Summary ──────────────────────────────────────────────────────────
    log.info(f"\n{'='*60}")
    log.info("SUMMARY")
    log.info(f"{'='*60}")
    ok_count = sum(1 for r in all_results if r["status"] == "ok")
    skip_count = sum(1 for r in all_results if r["status"] == "skipped")
    err_count = sum(1 for r in all_results if r["status"] == "error")
    log.info(f"  Completed: {ok_count}")
    log.info(f"  Skipped:   {skip_count}")
    log.info(f"  Errors:    {err_count}")
    if ok_count > 0:
        total_time = sum(r["time_s"] for r in all_results if r["status"] == "ok")
        log.info(f"  Total time: {total_time:.1f}s")
    log.info(f"{'='*60}\n")


if __name__ == "__main__":
    main()
