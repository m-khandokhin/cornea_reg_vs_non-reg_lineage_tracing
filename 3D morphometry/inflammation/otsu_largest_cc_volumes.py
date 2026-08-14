#!/usr/bin/env python3
"""
Otsu threshold → largest 3D connected component → volume in µm³ → CSV.

For each *_class23.tif:
  1. Load 3D volume
  2. Otsu threshold (global, on all voxels)
  3. Label connected components (6-connectivity)
  4. Keep largest component only
  5. Save mask as *_keep_largest.tif
  6. Read original full-res TIFF metadata → voxel spacing (µm)
  7. Compute downsampled spacing = original_spacing * (original_dim / downsampled_dim)
  8. Volume = voxel_count * dz * dy * dx  (µm³)
  9. Append to CSV

Usage:
  python otsu_largest_cc_volumes.py --dataset Pthrp
  python otsu_largest_cc_volumes.py --dataset Prrx1
  python otsu_largest_cc_volumes.py --dataset all
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("otsu_largest_cc")

# ── Dataset definitions ─────────────────────────────────────────────────
# We search for *class23.tif files in the Downsampled directories.
# The pattern to strip: "_fused_tp_0_ch_1_class23.tif" → sample name

PTHRP_DOWNSAMPLED = Path(
    r"path\to\downsampled\pthrp"
)
PRRX1_DOWNSAMPLED = Path(
    r"path\to\downsampled\prrx1"
)

PTHRP_FULL_BASE = Path(
    r"path\to\pthrp"
)
PRRX1_FULL_BASE = Path(
    r"path\to\prrx1"
)

SUFFIX_CLASS23 = "_fused_tp_0_ch_1_class23.tif"
SUFFIX_KEEP_LARGEST = "_fused_tp_0_ch_1_class23_keep_largest.tif"
SUFFIX_ORIGINAL = "_fused_tp_0_ch_1.tif"

OUTPUT_DIR = Path(
    r"path\out"
)


def find_class23_files(dataset: str) -> list[tuple[str, Path]]:
    """Return list of (sample_name, class23_path)."""
    if dataset == "Pthrp":
        down_dir = PTHRP_DOWNSAMPLED
    else:
        down_dir = PRRX1_DOWNSAMPLED

    results = []
    if not down_dir.is_dir():
        log.warning(f"Directory not found: {down_dir}")
        return results

    for f in sorted(down_dir.iterdir()):
        if not f.is_file():
            continue
        name = f.name
        if not name.endswith(SUFFIX_CLASS23):
            continue
        sample = name[: -len(SUFFIX_CLASS23)]
        results.append((sample, f))
    return results


def find_original_tiff(sample: str, dataset: str) -> Path | None:
    """Find the original full-res TIFF to read spacing metadata."""
    if dataset == "Pthrp":
        base = PTHRP_FULL_BASE
    else:
        base = PRRX1_FULL_BASE
    candidates = [
        base / f"{sample}_full" / f"{sample}_full" / f"{sample}{SUFFIX_ORIGINAL}",
        base / f"{sample}_full" / f"{sample}{SUFFIX_ORIGINAL}",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def get_spacing_from_original(orig_path: Path) -> float:
    """Read spacing (µm) from ImageJ metadata of the original TIFF.

    The spacing is assumed isotropic (same Z,Y,X) in the original.
    """
    with tifffile.TiffFile(orig_path) as tif:
        meta = tif.imagej_metadata
        if meta and "spacing" in meta:
            return float(meta["spacing"])
        # Fallback: try resolution tags
        p0 = tif.pages[0]
        xres_tag = p0.tags.get(282)
        if xres_tag is not None:
            # XResolution = pixels per unit
            xres = xres_tag.value
            if isinstance(xres, tuple) and xres[1] != 0:
                return xres[1] / xres[0]  # unit per pixel
    log.warning(f"  Cannot determine spacing from {orig_path.name}, using default 0.469")
    return 0.469


def process_one(sample: str, class23_path: Path, dataset: str,
                skip_existing: bool) -> dict:
    """Process one class23 TIFF. Returns result dict."""
    result = {
        "sample": sample,
        "dataset": dataset,
        "status": "error",
        "voxel_count": 0,
        "spacing_um": 0.0,
        "volume_um3": 0.0,
        "notes": "",
    }

    # Output path for keep_largest mask
    keep_largest_path = class23_path.parent / f"{sample}{SUFFIX_KEEP_LARGEST}"

    if skip_existing and keep_largest_path.is_file():
        # Still need to compute volume from existing mask
        log.info(f"  Skipping (output exists): {keep_largest_path.name}")
        result["status"] = "skipped"
        # Try to load existing mask for volume
        try:
            with tifffile.TiffFile(keep_largest_path) as tif:
                mask = tif.series[0].asarray()
            result["voxel_count"] = int(np.count_nonzero(mask))
            result["notes"] = "from existing mask"
        except Exception:
            result["notes"] = "skipped, cannot read existing mask"
            return result
    else:
        # ── Load class23 TIFF ───────────────────────────────────────────
        log.info(f"  Loading: {class23_path.name} …")
        with tifffile.TiffFile(class23_path) as tif:
            volume = tif.series[0].asarray()
        log.info(f"  Shape: {volume.shape}, dtype={volume.dtype}")

        # ── Otsu threshold ──────────────────────────────────────────────
        log.info("  Computing Otsu threshold …")
        # Use skimage if available, otherwise manual Otsu
        try:
            from skimage.filters import threshold_otsu
            thresh = threshold_otsu(volume)
        except ImportError:
            # Manual Otsu implementation
            log.info("  skimage not available, using manual Otsu")
            hist, bin_edges = np.histogram(volume, bins=256, range=(0, 255))
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            weight1 = np.cumsum(hist)
            weight2 = np.sum(hist) - weight1
            mean1 = np.cumsum(hist * bin_centers) / (weight1 + 1e-10)
            mean2 = (np.cumsum(hist * bin_centers)[-1] - np.cumsum(hist * bin_centers)) / (weight2 + 1e-10)
            variance = weight1[:-1] * weight2[:-1] * (mean1[:-1] - mean2[:-1]) ** 2
            thresh = bin_centers[np.argmax(variance)]

        log.info(f"  Otsu threshold: {thresh:.1f}")
        binary = volume > thresh
        nz_after_otsu = np.count_nonzero(binary)
        log.info(f"  Foreground voxels after Otsu: {nz_after_otsu} / {binary.size} ({nz_after_otsu/binary.size*100:.1f}%)")

        # ── Connected components ────────────────────────────────────────
        log.info("  Labeling connected components (6-connectivity) …")
        # Use 6-connectivity (face-touching) for 3D
        structure = ndi.generate_binary_structure(3, 1)  # 6-connectivity
        labels, num_labels = ndi.label(binary, structure=structure)
        log.info(f"  Found {num_labels} components")

        if num_labels == 0:
            result["notes"] = "no foreground after Otsu"
            return result

        # ── Keep largest ────────────────────────────────────────────────
        sizes = ndi.sum_labels(binary, labels, index=range(1, num_labels + 1))
        largest_idx = int(np.argmax(sizes)) + 1
        largest_size = int(sizes[largest_idx - 1])
        largest_mask = (labels == largest_idx).astype(np.uint8)

        log.info(f"  Largest component: label={largest_idx}, voxels={largest_size}")
        if num_labels > 1:
            second_size = int(sorted(sizes, reverse=True)[1]) if num_labels > 1 else 0
            log.info(f"  Second largest: {second_size} voxels")

        # Save mask
        log.info(f"  Saving mask: {keep_largest_path.name} …")
        tifffile.imwrite(
            keep_largest_path,
            largest_mask,
            imagej=True,
            metadata={"axes": "ZYX"},
        )

        result["voxel_count"] = largest_size
        result["status"] = "ok"

    # ── Get spacing from original TIFF ──────────────────────────────────
    orig_path = find_original_tiff(sample, dataset)
    if orig_path is None:
        log.warning(f"  Original TIFF not found for {sample}, using fallback spacing")
        orig_spacing = 0.469
        result["notes"] += "; fallback spacing 0.469"
    else:
        orig_spacing = get_spacing_from_original(orig_path)
        log.info(f"  Original TIFF: {orig_path.name}, spacing={orig_spacing:.6f} µm")

    # Compute actual downsample factor from shape ratio
    class23_shape = None
    if keep_largest_path.is_file() and result["voxel_count"] > 0:
        try:
            with tifffile.TiffFile(class23_path) as tif:
                class23_shape = tif.series[0].shape
        except Exception:
            pass

    if class23_shape is not None and orig_path is not None:
        try:
            with tifffile.TiffFile(orig_path) as tif:
                orig_shape = tif.series[0].shape
            # Compute per-dimension factors
            factor_z = orig_shape[0] / class23_shape[0]
            factor_y = orig_shape[1] / class23_shape[1]
            factor_x = orig_shape[2] / class23_shape[2]
            dz = orig_spacing * factor_z
            dy = orig_spacing * factor_y
            dx = orig_spacing * factor_x
            log.info(f"  Factors: Z={factor_z:.2f}, Y={factor_y:.2f}, X={factor_x:.2f}")
            log.info(f"  Downsampled spacing: dz={dz:.5f}, dy={dy:.5f}, dx={dx:.5f} µm")
            volume_um3 = result["voxel_count"] * dz * dy * dx
            result["spacing_um"] = dz  # store Z spacing (representative)
            result["volume_um3"] = volume_um3
            result["notes"] += f"dz={dz:.3f} dy={dy:.3f} dx={dx:.3f} µm"
        except Exception as e:
            log.warning(f"  Error computing volume: {e}")
            result["notes"] += "; volume computation failed"
    else:
        # Fallback: use 4.5 factor
        dz = dy = dx = orig_spacing * 4.5
        volume_um3 = result["voxel_count"] * dz * dy * dx
        result["spacing_um"] = dz
        result["volume_um3"] = volume_um3
        result["notes"] += f"; fallback factor 4.5"

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Otsu → largest CC → volume CSV for class23 images"
    )
    parser.add_argument(
        "--dataset", choices=["Pthrp", "Prrx1", "all"], default="all",
        help="Dataset(s) to process"
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip samples whose keep_largest mask already exists"
    )
    args = parser.parse_args()

    datasets = []
    if args.dataset in ("Pthrp", "all"):
        datasets.append("Pthrp")
    if args.dataset in ("Prrx1", "all"):
        datasets.append("Prrx1")

    all_rows = []

    for ds_name in datasets:
        samples = find_class23_files(ds_name)
        log.info(f"\n{'='*60}")
        log.info(f"Dataset: {ds_name}  ({len(samples)} files)")
        log.info(f"{'='*60}")

        for sidx, (sample, path) in enumerate(samples, 1):
            log.info(f"\n[{sidx}/{len(samples)}] {sample}")
            res = process_one(sample, path, ds_name, args.skip_existing)

            # Add to CSV rows
            all_rows.append({
                "dataset": ds_name,
                "sample": sample,
                "status": res["status"],
                "voxel_count": res["voxel_count"],
                "spacing_z_um": round(res["spacing_um"], 5),
                "volume_um3": round(res["volume_um3"], 1),
                "notes": res["notes"],
            })

            icon = {"ok": "✓", "skipped": "–", "error": "✗"}.get(res["status"], "?")
            log.info(
                f"  {icon} {sample} | "
                f"voxels={res['voxel_count']} "
                f"volume={res['volume_um3']:.0f} µm³"
            )

    # ── Save CSV tables ─────────────────────────────────────────────────
    if all_rows:
        df = pd.DataFrame(all_rows)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        for ds_name in ["Pthrp", "Prrx1"]:
            ds_df = df[df["dataset"] == ds_name]
            csv_path = OUTPUT_DIR / f"{ds_name}_volumes.csv"
            ds_df.to_csv(csv_path, index=False)
            log.info(f"\nSaved: {csv_path} ({len(ds_df)} rows)")
            # Print table
            print(f"\n{'='*60}")
            print(f"{ds_name} volumes:")
            print(f"{'='*60}")
            for _, row in ds_df.iterrows():
                print(f"  {row['sample']:25s}  "
                      f"{int(row['voxel_count']):>10d} voxels  "
                      f"{row['volume_um3']:>12.1f} µm³  "
                      f"[{row['status']}]")

    # Summary
    ok_count = sum(1 for r in all_rows if r["status"] == "ok")
    skip_count = sum(1 for r in all_rows if r["status"] == "skipped")
    err_count = sum(1 for r in all_rows if r["status"] == "error")
    log.info(f"\nSummary: {ok_count} ok, {skip_count} skipped, {err_count} errors" if all_rows else "No results")


def _main_safe():
    """Wrapper to run main() without encoding errors on Windows cp1251."""
    import sys
    import io
    # Force UTF-8 for stdout
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    main()


if __name__ == "__main__":
    _main_safe()
