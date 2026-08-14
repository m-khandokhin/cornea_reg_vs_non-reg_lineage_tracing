#!/usr/bin/env python3
"""
Scatter plots: latitude_deg vs distance_to_right_surface (um), colored by class.

For each sample in Prrx1, reads nuclei_table.csv, converts distance to um,
and saves a scatter plot (latitude vs distance, color = class).
"""
import os
import sys
import struct
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# --- Config ----------------------------------------------------------------

PRRX1_DIR = (
    r"path\to\csv"
)

OUTPUT_DIR = os.path.join(PRRX1_DIR, "thickness_visualization")

PREFIXES = {
    "05M": "0.5M NaOH",
    "15M": "1.5M NaOH",
    "Tmx_pos": "Control (Tmx_pos)",
}

ARCHIVE_BASE_LINEAGE = r"path\to\experimental\prrx1\samples"
ARCHIVE_BASE_METHOD  = r"path\to\control\prrx1\samples"

COL_CLASS = "class"
COL_LAT   = "latitude_deg"
COL_DIST  = "distance_to_right_surface"

CLASS_COLORS = {
    0: "#999999",
    1: "#e41a1c",
    2: "#377eb8",
    3: "#4daf4a",
    4: "#984ea3",
    5: "#ff7f00",
}


# --- Helpers ---------------------------------------------------------------

def read_voxel_size(dirname):
    """Read isotropic voxel spacing (um) from TIFF metadata."""
    if dirname.startswith("Tmx_pos"):
        archive = ARCHIVE_BASE_METHOD
    else:
        archive = ARCHIVE_BASE_LINEAGE
    basename = dirname.replace("_full", "", 1) if dirname.endswith("_full") else dirname
    tiff_path = os.path.join(archive, dirname, dirname,
                             f"{basename}_fused_tp_0_ch_1.tif")
    if not os.path.isfile(tiff_path):
        return 0.470
    try:
        with open(tiff_path, 'rb') as f:
            h = f.read(8)
            endian = '>' if h[:2] == b'MM' else '<'
            ifd_off = struct.unpack(f'{endian}I', h[4:8])[0]
            f.seek(ifd_off)
            nt = struct.unpack(f'{endian}H', f.read(2))[0]
            for _ in range(nt):
                d = f.read(12)
                tid = struct.unpack(f'{endian}H', d[0:2])[0]
                if tid == 270:
                    off = struct.unpack(f'{endian}I', d[8:12])[0]
                    cur = f.tell()
                    f.seek(off)
                    desc = f.read(min(struct.unpack(f'{endian}I', d[4:8])[0], 2000))
                    desc = desc.decode('utf-8', errors='replace')
                    f.seek(cur)
                    for line in desc.split('\n'):
                        if line.startswith('spacing='):
                            return float(line.split('=')[1])
    except Exception:
        pass
    return 0.470


def label_from_dirname(dirname):
    for prefix, label in PREFIXES.items():
        if dirname.startswith(prefix):
            return label
    return dirname


def process_sample(subdir_path, dirname, global_x_max=None):
    csv_path = os.path.join(subdir_path, "nuclei_table.csv")
    if not os.path.isfile(csv_path):
        print(f"  [ERR] CSV not found: {csv_path}")
        return

    sample_label = label_from_dirname(dirname)
    print(f"\nSample: {sample_label}  ({dirname})")

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"  [ERR] CSV read error: {e}")
        return

    required = [COL_CLASS, COL_LAT, COL_DIST]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"  [ERR] Missing columns: {missing}")
        return

    voxel_um = read_voxel_size(dirname)
    print(f"  Voxel: {voxel_um:.4f} um")

    # Convert to um
    df = df.dropna(subset=required)
    df["dist_um"] = df[COL_DIST] * voxel_um

    classes = sorted(df[COL_CLASS].unique())
    print(f"  Classes: {classes}, total points: {len(df)}")

    # Narrow figure: width=1/3 of height
    fig, ax = plt.subplots(figsize=(5, 15))

    # Convert latitude to (1 - cos(lat)) for equal-area spacing on sphere
    # Area of spherical cap = 2*pi*R^2*(1-cos(lat))
    # Equal steps in (1-cos) = equal areas
    one_minus_cos = 1.0 - np.cos(np.radians(df[COL_LAT].values))

    for cls in classes:
        mask = df[COL_CLASS] == cls
        color = CLASS_COLORS.get(cls, "#333333")
        ax.scatter(
            df.loc[mask, "dist_um"].values,
            one_minus_cos[mask],
            s=0.2, alpha=0.2, color=color,
            rasterized=True,
        )

    ax.set_xlabel("Depth (\u00b5m)", fontsize=32)
    ax.set_ylabel("1 \u2212 cos(latitude)", fontsize=32)
    ax.tick_params(axis='both', labelsize=24)
    ax.set_title("")

    # 1-cos(lat): 0 (apex) at top, 1-cos(max_lat) at bottom
    lat_max = df[COL_LAT].max()
    ax.set_ylim(0.7, 0)  # 1-cos(lat)=0.7 corresponds to lat≈57°
    x_lim = 400.0  # fixed axis for all plots
    ax.set_xlim(0, x_lim)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    safe_name = dirname.replace(" ", "_").replace("/", "_")
    png_path = os.path.join(OUTPUT_DIR, f"{safe_name}_lat_vs_distance.png")
    plt.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Saved: {png_path}")


def main():
    print("=" * 60)
    print("Scatter: latitude vs distance_to_right_surface (um)")
    print("=" * 60)
    print(f"Directory: {PRRX1_DIR}")
    print(f"Output: {OUTPUT_DIR}")

    if not os.path.isdir(PRRX1_DIR):
        print(f"\n[ERR] Directory not found: {PRRX1_DIR}")
        sys.exit(1)

    all_dirs = sorted(os.listdir(PRRX1_DIR))
    target_dirs = []
    for d in all_dirs:
        sub = os.path.join(PRRX1_DIR, d)
        if os.path.isdir(sub):
            for prefix in PREFIXES:
                if d.startswith(prefix):
                    target_dirs.append((sub, d))
                    break

    if not target_dirs:
        print("\n[ERR] No subfolders found")
        sys.exit(1)

    print(f"\nFound: {len(target_dirs)} samples")

    # First pass: find global x_max (99.5th percentile distance across all samples)
    global_x_max = 0
    for subdir, dirname in target_dirs:
        csv_path = os.path.join(subdir, "nuclei_table.csv")
        if not os.path.isfile(csv_path):
            continue
        try:
            df = pd.read_csv(csv_path, usecols=[COL_DIST, COL_LAT])
            voxel_um = read_voxel_size(dirname)
            dist_um = df[COL_DIST].dropna().values * voxel_um
            q995 = np.quantile(dist_um, 0.995)
            if q995 > global_x_max:
                global_x_max = q995
        except Exception:
            pass
    print(f"  Global x_max (99.5%): {global_x_max:.1f} um")

    # Second pass: plot all with uniform axis
    for subdir, dirname in target_dirs:
        process_sample(subdir, dirname, global_x_max=global_x_max)

    print(f"\nDone! Results in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
