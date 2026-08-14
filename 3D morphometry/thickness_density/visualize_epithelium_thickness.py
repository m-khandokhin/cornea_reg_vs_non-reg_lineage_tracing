#!/usr/bin/env python3
"""
Visualize epithelium thickness (class=1) on a 3D hemisphere.

Scans Prrx1 folder, finds subfolders with prefixes 05M, 15M, Tmx_pos,
reads nuclei_table.csv, filters class=1, bins into latitude/azimuth grid,
computes thickness as max-min distance_to_right_surface per bin,
then applies Gaussian smoothing on the hemisphere for a continuous map,
plots a 3D hemisphere colored by thickness, saves PNG.
"""

import os
import sys
import struct
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.ndimage import gaussian_filter
from matplotlib.colors import LightSource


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

# Archive paths for reading TIFF metadata (voxel spacing)
ARCHIVE_BASE_PRRX1 = r"path\to\experimental\prrx1\samples"
ARCHIVE_BASE_METHOD  = r"path\to\control\prrx1\samples"

N_LAT_BINS = 50    # latitude bins (0-90 deg)
N_AZ_BINS  = 50    # azimuth bins (0-2pi)

# Gaussian smoothing on hemisphere (in bins) — controls continuity
SMOOTH_SIGMA_BINS = 1.5

# CSV column names (determined empirically)
COL_CLASS  = "class"
COL_LAT    = "latitude_deg"
COL_AZ     = "azimuth_rad"
COL_DIST   = "distance_to_right_surface"

CLASS_EPITHELIUM = 1

MIN_NUCLEI_PER_BIN = 1

# Isotropic voxel size in µm (from TIFF ImageDescription)
# 05M/15M (Linage_tracing): spacing=0.470 µm
# Tmx_pos (Methodological): spacing=0.551 µm
VOXEL_SIZE_UM = {
    "05M": 0.470,
    "15M": 0.470,
    "Tmx_pos": 0.551,
}


# --- Helpers ---------------------------------------------------------------

def read_voxel_size_from_tiff(dirname: str) -> float:
    """Read isotropic voxel spacing (µm) from the sample's original TIFF.

    TIFF path pattern:
      {archive_base}/{dirname}/{dirname}/{basename}_fused_tp_0_ch_1.tif
    where basename = dirname without trailing '_full'.
    ImageDescription contains 'spacing=0.47...' in ImageJ format.
    """
    if dirname.startswith("Tmx_pos"):
        archive = ARCHIVE_BASE_METHOD
    else:
        archive = ARCHIVE_BASE_PRRX1

    # TIFF basename strips '_full' suffix, e.g.
    # dirname='05M_21d_L_404_full' → basename='05M_21d_L_404'
    basename = dirname.replace("_full", "", 1) if dirname.endswith("_full") else dirname
    tiff_path = os.path.join(archive, dirname, dirname,
                             f"{basename}_fused_tp_0_ch_1.tif")
    if not os.path.isfile(tiff_path):
        print(f"  [WARN] TIFF not found: {tiff_path}")
        return 0.470  # fallback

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
                dtype = struct.unpack(f'{endian}H', d[2:4])[0]
                cnt = struct.unpack(f'{endian}I', d[4:8])[0]
                val = d[8:12]
                if tid == 270:  # ImageDescription
                    off = struct.unpack(f'{endian}I', val)[0]
                    cur = f.tell()
                    f.seek(off)
                    desc = f.read(min(cnt, 2000)).decode('utf-8', errors='replace')
                    f.seek(cur)
                    for line in desc.split('\n'):
                        if line.startswith('spacing='):
                            spacing = float(line.split('=')[1])
                            return spacing
        print(f"  [WARN] No spacing found in {tiff_path}")
    except Exception as e:
        print(f"  [WARN] Error reading {tiff_path}: {e}")
    return 0.470  # fallback


def label_from_dirname(dirname: str) -> str:
    for prefix, label in PREFIXES.items():
        if dirname.startswith(prefix):
            return label
    return dirname


def fill_nan_bins(thickness):
    """Fill NaN bins by iterative averaging of 4-connected neighbors.

    For bins with no nuclei (NaN), replaces with the mean of adjacent
    non-NaN bins. Handles ALL rows including i=0 (apex) and i=n_lat-1 (equator).
    Any remaining NaN after convergence filled with global median.
    """
    filled = thickness.copy()
    n_lat, n_az = filled.shape
    while True:
        mask = np.isnan(filled)
        if not mask.any():
            break
        n_before = mask.sum()
        for i in range(n_lat):
            for j in range(n_az):
                if np.isnan(filled[i, j]):
                    neighbors = []
                    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ni = i + di
                        nj = (j + dj) % n_az  # azimuth is cyclic
                        # Skip out-of-range latitude neighbors
                        if ni < 0 or ni >= n_lat:
                            continue
                        if not np.isnan(filled[ni, nj]):
                            neighbors.append(filled[ni, nj])
                    if neighbors:
                        filled[i, j] = np.mean(neighbors)
        n_after = np.isnan(filled).sum()
        if n_after == n_before:
            # Convergence: fill remaining with global median
            filled[np.isnan(filled)] = np.nanmedian(thickness)
            break
    return filled


def thickness_on_hemisphere_smooth(df, n_lat=N_LAT_BINS, n_az=N_AZ_BINS,
                                    sigma_bins=SMOOTH_SIGMA_BINS):
    """Compute epithelium thickness map, clipped to data lat range.

    Auto-detect lat range from class-1 data, add 2% padding.
    Build cos(lat)-spaced bins within that range (equal area per bin).
    Raw thickness = max-min distance per bin (50×50), no smoothing.

    Returns lat_edges, az_edges, thickness map, bin count, lat range.
    """
    # --- Step 1: auto-detect lat range from data
    lat_min = df[COL_LAT].min()
    lat_max = df[COL_LAT].max()
    pad = (lat_max - lat_min) * 0.02
    lat_min = max(0.0, lat_min - pad)
    lat_max = min(90.0, lat_max + pad)

    # --- Step 2: cos(lat)-spaced bins within data range
    cos_max = np.cos(np.radians(lat_min))
    cos_min = np.cos(np.radians(lat_max))
    cos_vals = np.linspace(cos_max, cos_min, n_lat + 1)
    lat_edges = np.degrees(np.arccos(cos_vals))
    az_edges  = np.linspace(0, 2 * np.pi, n_az + 1)

    lat_idx = np.digitize(df[COL_LAT].values, lat_edges) - 1
    az_idx  = np.digitize(df[COL_AZ].values, az_edges) - 1

    lat_idx = np.clip(lat_idx, 0, n_lat - 1)
    az_idx  = np.clip(az_idx, 0, n_az - 1)

    dist = df[COL_DIST].values

    thickness = np.full((n_lat, n_az), np.nan, dtype=np.float64)
    count     = np.zeros((n_lat, n_az), dtype=np.int32)

    for i in range(n_lat):
        for j in range(n_az):
            mask = (lat_idx == i) & (az_idx == j)
            n = mask.sum()
            count[i, j] = n
            if n >= MIN_NUCLEI_PER_BIN:
                thickness[i, j] = dist[mask].max() - dist[mask].min()

    return lat_edges, az_edges, thickness, count, (lat_min, lat_max)


def build_hemisphere_mesh(lat_edges, az_edges):
    """Build hemisphere mesh from bin EDGES as vertices.

    With (n_lat+1, n_az+1) vertices, plot_surface creates (n_lat, n_az)
    faces — exactly one face per thickness bin.  No data is lost.
    """
    AZ, LAT = np.meshgrid(az_edges, lat_edges)
    lat_rad = np.radians(LAT)
    R = 1.0
    X = R * np.sin(lat_rad) * np.cos(AZ)
    Y = R * np.sin(lat_rad) * np.sin(AZ)
    Z = R * np.cos(lat_rad)

    return X, Y, Z, AZ, lat_edges, az_edges


def plot_hemisphere_thickness(thickness, X, Y, Z, sample_label, dirname, save_path,
                               lat_range=None, vmax=35.0):
    """Plot 3D hemisphere colored by thickness (0–vmax µm).

    Uses bin EDGES as mesh vertices: (n_lat+1, n_az+1) vertices →
    (n_lat, n_az) faces.  Auto-zooms axes to data region if lat_range given.
    """
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    valid = ~np.isnan(thickness)
    if not valid.any():
        print(f"  [WARN] No valid bins for visualization")
        plt.close(fig)
        return False

    # Fixed color scale 0–vmax µm for all images
    vmin = 0.0
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.cm.plasma

    # thickness shape (n_lat, n_az) → facecolors shape (n_lat, n_az)
    # plot_surface with (n_lat+1, n_az+1) vertices creates (n_lat, n_az) faces
    colors = cmap(norm(thickness))
    colors[~valid] = (0, 0, 0, 0)

    ax.plot_surface(
        X, Y, Z,
        facecolors=colors,
        rstride=1, cstride=1,
        antialiased=True,
        alpha=0.95,
        linewidth=0,
        shade=True,
    )

    # Colorbar only (no label, no axis text)
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.12)
    cbar.set_label("")

    # Remove all axis text, ticks, and labels
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.set_title("")
    # Hide the tick lines
    ax.tick_params(axis='x', which='both', length=0)
    ax.tick_params(axis='y', which='both', length=0)
    ax.tick_params(axis='z', which='both', length=0)

    # Auto-zoom axes to data range
    if lat_range is not None:
        lat_min, lat_max = lat_range
        r_max = np.sin(np.radians(lat_max))
        z_min = np.cos(np.radians(lat_max))
        margin = 0.08
        x_ext = r_max + margin
        z_ext = 1.0 + margin - (z_min - margin)
        ax.set_xlim([-x_ext, x_ext])
        ax.set_ylim([-x_ext, x_ext])
        ax.set_zlim([z_min - margin, 1.0 + margin])
        ax.set_box_aspect([1, 1, z_ext / (2 * x_ext)])
    else:
        ax.set_xlim([-1.1, 1.1])
        ax.set_ylim([-1.1, 1.1])
        ax.set_zlim([0, 1.1])
        ax.set_box_aspect([1, 1, 0.5])

    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Saved: {save_path}")
    return True


def process_sample(subdir_path, dirname):
    """Process one sample subfolder (epithelium class=1)."""
    csv_path = os.path.join(subdir_path, "nuclei_table.csv")
    if not os.path.isfile(csv_path):
        print(f"  [ERR] CSV not found: {csv_path}")
        return

    sample_label = label_from_dirname(dirname)
    print(f"\n{'='*60}")
    print(f"Sample: {sample_label}  ({dirname})")
    print(f"CSV: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"  [ERR] CSV read error: {e}")
        return

    print(f"  Rows: {len(df)}, Columns: {len(df.columns)}")

    required_cols = [COL_CLASS, COL_LAT, COL_AZ, COL_DIST]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"  [ERR] Missing columns: {missing}")
        print(f"  Available columns: {list(df.columns)}")
        return

    df_epi = df[df[COL_CLASS] == CLASS_EPITHELIUM].copy()
    print(f"  Epithelium nuclei (class=1): {len(df_epi)}")

    if len(df_epi) < MIN_NUCLEI_PER_BIN:
        print(f"  [ERR] Too few epithelium nuclei for analysis")
        return

    df_epi = df_epi.dropna(subset=[COL_LAT, COL_AZ, COL_DIST])

    voxel_um = read_voxel_size_from_tiff(dirname)
    df_epi[COL_DIST] = df_epi[COL_DIST] * voxel_um
    print(f"  Voxel size: {voxel_um:.4f} µm  (isotropic)")

    lat_range = (df_epi[COL_LAT].min(), df_epi[COL_LAT].max())
    print(f"  Latitude range: {lat_range[0]:.2f}° — {lat_range[1]:.2f}°")

    lat_edges, az_edges, thickness, count, clipped_range = \
        thickness_on_hemisphere_smooth(df_epi)

    X, Y, Z, AZ, lat_edges_r, az_edges_r = build_hemisphere_mesh(lat_edges, az_edges)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    safe_name = dirname.replace(" ", "_").replace("/", "_")
    png_path = os.path.join(OUTPUT_DIR, f"{safe_name}_epithelium_thickness.png")

    ok = plot_hemisphere_thickness(
        thickness, X, Y, Z, sample_label, dirname, png_path,
        lat_range=clipped_range,
    )

    if ok:
        csv_out = os.path.join(OUTPUT_DIR, f"{safe_name}_thickness_data.csv")
        lat_c = (lat_edges[:-1] + lat_edges[1:]) / 2
        az_c  = (az_edges[:-1] + az_edges[1:]) / 2
        thick_df = pd.DataFrame({
            "lat_center": np.repeat(lat_c, len(az_c)),
            "az_center": np.tile(az_c, len(lat_c)),
            "thickness": thickness.ravel(),
        })
        thick_df.to_csv(csv_out, index=False)
        print(f"  [OK] Thickness data: {csv_out}")


def main():
    print("=" * 60)
    print("Epithelium Thickness Visualization (class=1) on 3D Hemisphere")
    print("=" * 60)
    print(f"Directory: {PRRX1_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Bins: {N_LAT_BINS}x{N_AZ_BINS} (latitude x azimuth)")
    print(f"Min nuclei per bin: {MIN_NUCLEI_PER_BIN}")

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
        print("\n[ERR] No subfolders with prefixes 05M, 15M, Tmx_pos found")
        sys.exit(1)

    print(f"\nFound subfolders: {len(target_dirs)}")
    for _, d in target_dirs:
        print(f"  - {d}")

    for subdir, dirname in target_dirs:
        process_sample(subdir, dirname)

    print(f"\n{'='*60}")
    print(f"Done! Results saved to: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
