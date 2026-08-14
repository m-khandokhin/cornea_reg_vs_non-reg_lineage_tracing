#!/usr/bin/env python3
"""
Visualize stroma thickness (class=2+3) on a 3D hemisphere.

Scans Prrx1 folder, finds subfolders with prefixes 05M, 15M, Tmx_pos,
reads nuclei_table.csv, filters class in [2,3], bins into latitude/azimuth grid,
computes thickness as max-min distance_to_right_surface per bin,
plots a 3D hemisphere colored by thickness (0-115 um), saves PNG.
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
ARCHIVE_BASE_METHOD  = r"path\to\control\prrx1\sample"

N_LAT_BINS = 50
N_AZ_BINS  = 50

COL_CLASS  = "class"
COL_LAT    = "latitude_deg"
COL_AZ     = "azimuth_rad"
COL_DIST   = "distance_to_right_surface"

STROMA_CLASSES = [2, 3]
VMAX_UM = 200.0

MIN_NUCLEI_PER_BIN = 1


# --- Helpers ---------------------------------------------------------------

def read_voxel_size_from_tiff(dirname):
    """Read isotropic voxel spacing (um) from the sample's original TIFF."""
    if dirname.startswith("Tmx_pos"):
        archive = ARCHIVE_BASE_METHOD
    else:
        archive = ARCHIVE_BASE_LINEAGE
    basename = dirname.replace("_full", "", 1) if dirname.endswith("_full") else dirname
    tiff_path = os.path.join(archive, dirname, dirname,
                             f"{basename}_fused_tp_0_ch_1.tif")
    if not os.path.isfile(tiff_path):
        print(f"  [WARN] TIFF not found: {tiff_path}")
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
                dtype = struct.unpack(f'{endian}H', d[2:4])[0]
                cnt = struct.unpack(f'{endian}I', d[4:8])[0]
                val = d[8:12]
                if tid == 270:
                    off = struct.unpack(f'{endian}I', val)[0]
                    cur = f.tell()
                    f.seek(off)
                    desc = f.read(min(cnt, 2000)).decode('utf-8', errors='replace')
                    f.seek(cur)
                    for line in desc.split('\n'):
                        if line.startswith('spacing='):
                            return float(line.split('=')[1])
    except Exception as e:
        print(f"  [WARN] Error reading {tiff_path}: {e}")
    return 0.470


def label_from_dirname(dirname):
    for prefix, label in PREFIXES.items():
        if dirname.startswith(prefix):
            return label
    return dirname


def build_hemisphere_mesh(lat_edges, az_edges):
    """Build hemisphere mesh from bin EDGES as vertices (51x51 -> 50x50 faces)."""
    AZ, LAT = np.meshgrid(az_edges, lat_edges)
    lat_rad = np.radians(LAT)
    R = 1.0
    X = R * np.sin(lat_rad) * np.cos(AZ)
    Y = R * np.sin(lat_rad) * np.sin(AZ)
    Z = R * np.cos(lat_rad)
    return X, Y, Z, AZ, lat_edges, az_edges


def plot_hemisphere_thickness(thickness, X, Y, Z, save_path, lat_range=None):
    """Plot 3D hemisphere colored by thickness (0-115 um)."""
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    valid = ~np.isnan(thickness)
    if not valid.any():
        print(f"  [WARN] No valid bins")
        plt.close(fig)
        return False

    vmin, vmax = 0.0, VMAX_UM
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.cm.plasma

    colors = cmap(norm(thickness))
    colors[~valid] = (0, 0, 0, 0)

    ax.plot_surface(X, Y, Z, facecolors=colors,
                    rstride=1, cstride=1, antialiased=True,
                    alpha=0.95, linewidth=0, shade=True)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.12)
    cbar.set_label("")

    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel(""); ax.set_title("")
    ax.tick_params(axis='x', which='both', length=0)
    ax.tick_params(axis='y', which='both', length=0)
    ax.tick_params(axis='z', which='both', length=0)

    if lat_range is not None:
        _, lat_max = lat_range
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
    """Process one sample subfolder for stroma (classes 2+3)."""
    csv_path = os.path.join(subdir_path, "nuclei_table.csv")
    if not os.path.isfile(csv_path):
        print(f"  [ERR] CSV not found: {csv_path}")
        return

    sample_label = label_from_dirname(dirname)
    print(f"\n{'='*60}")
    print(f"Sample: {sample_label}  ({dirname})  stroma")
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

    df_layer = df[df[COL_CLASS].isin(STROMA_CLASSES)].copy()
    print(f"  Stroma nuclei (class=2+3): {len(df_layer)}")

    if len(df_layer) < MIN_NUCLEI_PER_BIN:
        print(f"  [ERR] Too few stroma nuclei for analysis")
        return

    df_layer = df_layer.dropna(subset=[COL_LAT, COL_AZ, COL_DIST])

    voxel_um = read_voxel_size_from_tiff(dirname)
    df_layer[COL_DIST] = df_layer[COL_DIST] * voxel_um
    print(f"  Voxel size: {voxel_um:.4f} um  (isotropic)")

    lat_min = df_layer[COL_LAT].min()
    lat_max = df_layer[COL_LAT].max()
    pad = (lat_max - lat_min) * 0.02
    lat_min = max(0.0, lat_min - pad)
    lat_max = min(90.0, lat_max + pad)
    print(f"  Latitude range: {lat_min:.2f} - {lat_max:.2f} deg")

    cos_max = np.cos(np.radians(lat_min))
    cos_min = np.cos(np.radians(lat_max))
    cos_vals = np.linspace(cos_max, cos_min, N_LAT_BINS + 1)
    lat_edges = np.degrees(np.arccos(cos_vals))
    az_edges = np.linspace(0, 2 * np.pi, N_AZ_BINS + 1)

    lat_idx = np.clip(np.digitize(df_layer[COL_LAT].values, lat_edges) - 1, 0, N_LAT_BINS - 1)
    az_idx = np.clip(np.digitize(df_layer[COL_AZ].values, az_edges) - 1, 0, N_AZ_BINS - 1)
    dist = df_layer[COL_DIST].values

    thickness = np.full((N_LAT_BINS, N_AZ_BINS), np.nan, dtype=np.float64)

    for i in range(N_LAT_BINS):
        for j in range(N_AZ_BINS):
            mask = (lat_idx == i) & (az_idx == j)
            n = mask.sum()
            if n >= MIN_NUCLEI_PER_BIN:
                thickness[i, j] = dist[mask].max() - dist[mask].min()

    X, Y, Z, _, _, _ = build_hemisphere_mesh(lat_edges, az_edges)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    safe_name = dirname.replace(" ", "_").replace("/", "_")
    png_path = os.path.join(OUTPUT_DIR, f"{safe_name}_stroma_thickness.png")

    ok = plot_hemisphere_thickness(thickness, X, Y, Z, png_path,
                                   lat_range=(lat_min, lat_max))

    if ok:
        csv_out = os.path.join(OUTPUT_DIR, f"{safe_name}_stroma_thickness_data.csv")
        lat_c = (lat_edges[:-1] + lat_edges[1:]) / 2
        az_c = (az_edges[:-1] + az_edges[1:]) / 2
        pd.DataFrame({
            "lat_center": np.repeat(lat_c, len(az_c)),
            "az_center": np.tile(az_c, len(lat_c)),
            "thickness": thickness.ravel(),
        }).to_csv(csv_out, index=False)
        print(f"  [OK] Thickness data: {csv_out}")


def main():
    print("=" * 60)
    print("Stroma Thickness Visualization (class=2+3, vmax=200 um)")
    print("=" * 60)
    print(f"Directory: {PRRX1_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Bins: {N_LAT_BINS}x{N_AZ_BINS}")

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
