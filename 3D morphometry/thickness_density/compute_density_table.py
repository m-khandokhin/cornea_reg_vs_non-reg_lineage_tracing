#!/usr/bin/env python3
"""
Compute nuclear density (nuclei per mm^3) at latitude < 20 deg
for epithelium (class 1) and stroma (class 2+3).

Volume = spherical cap area × mean thickness
Cap area uses outer_spheroid_fine_c (polar radius) from nuclei_table.
"""
import os, struct, numpy as np, pandas as pd

PRRX1 = r"path/to/csv/with/centroids"
MEAN_CSV = os.path.join(PRRX1, "thickness_visualization", "mean_thickness_lat_lt_20.csv")
OUT_CSV = os.path.join(PRRX1, "thickness_visualization", "density_lat_lt_20.csv")

ARCHIVE_PRRX1 = r"path/to/original/image/dir"

COL_RADIUS = "outer_spheroid_fine_c"
LAT_THRESH = 20.0
PREFIXES = {"05M": "0.5M", "15M": "1.5M", "Tmx_pos": "Control"}
TP_MAP = {"3d": "3d", "7d": "7d", "21d": "21d"}


def read_voxel_size(dirname):
    if dirname.startswith("Tmx_pos"):
        archive = ARCHIVE_METHOD
    else:
        archive = ARCHIVE_LINEAGE
    basename = dirname.replace("_full", "", 1) if dirname.endswith("_full") else dirname
    tiff_path = os.path.join(archive, dirname, dirname, f"{basename}_fused_tp_0_ch_1.tif")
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
                    cnt = struct.unpack(f'{endian}I', d[4:8])[0]
                    desc = f.read(min(cnt, 2000)).decode('utf-8', errors='replace')
                    f.seek(cur)
                    for line in desc.split('\n'):
                        if line.startswith('spacing='):
                            return float(line.split('=')[1])
    except:
        pass
    return 0.470


def parse_name(name):
    n = name.replace("_full", "")
    if n.startswith("Tmx_pos_"):
        parts = n.split("_")
        return parts[0] + "_" + parts[1], "", parts[2], parts[3]
    parts = n.split("_")
    return parts[0], parts[1], parts[2], parts[3]


def main():
    mean_df = pd.read_csv(MEAN_CSV)
    rows = []

    for _, mr in mean_df.iterrows():
        sample = mr["sample"]
        group = mr["group"]
        timepoint = mr["timepoint"]
        side = mr["side"]
        number = mr["number"]
        epi_T = mr["epithelium_mean_um"]
        stroma_T = mr["stroma_mean_um"]

        csv_path = os.path.join(PRRX1, sample, "nuclei_table.csv")
        if not os.path.isfile(csv_path):
            print(f"  [ERR] {sample}: nuclei_table not found")
            continue

        df = pd.read_csv(csv_path)
        if COL_RADIUS not in df.columns:
            print(f"  [ERR] {sample}: no {COL_RADIUS} column")
            continue

        # Get sphere radius (in voxels) from first valid row
        R_vox = df[COL_RADIUS].dropna().iloc[0]
        voxel_um = read_voxel_size(sample)
        R_um = R_vox * voxel_um  # polar radius in µm

        # Spherical cap area at lat < 20 deg
        theta = np.radians(LAT_THRESH)
        cap_area_um2 = 2 * np.pi * R_um**2 * (1 - np.cos(theta))
        cap_area_mm2 = cap_area_um2 / 1e6  # µm² → mm²

        # --- Epithelium (class=1) ---
        epi_mask = (df["class"] == 1) & (df["latitude_deg"] < LAT_THRESH)
        epi_N = epi_mask.sum()
        epi_vol_mm3 = cap_area_mm2 * (epi_T / 1000) if not np.isnan(epi_T) else 0  # T in µm → mm
        epi_density = epi_N / epi_vol_mm3 if epi_vol_mm3 > 0 else np.nan

        # --- Stroma (class=2,3) ---
        stroma_mask = (df["class"].isin([2, 3])) & (df["latitude_deg"] < LAT_THRESH)
        stroma_N = stroma_mask.sum()
        stroma_vol_mm3 = cap_area_mm2 * (stroma_T / 1000) if not np.isnan(stroma_T) else 0
        stroma_density = stroma_N / stroma_vol_mm3 if stroma_vol_mm3 > 0 else np.nan

        rows.append({
            "sample": sample, "group": group, "timepoint": timepoint,
            "side": side, "number": number,
            "R_um": R_um, "cap_area_mm2": cap_area_mm2,
            "epi_N": epi_N, "epi_T_um": epi_T,
            "epi_density_per_mm3": epi_density,
            "stroma_N": stroma_N, "stroma_T_um": stroma_T,
            "stroma_density_per_mm3": stroma_density,
        })

        print(f"  {sample}: R={R_um:.0f}µm  epi={epi_N:.0f}cells, {epi_density:.0f}/mm3  "
              f"stroma={stroma_N:.0f}cells, {stroma_density:.0f}/mm3")

    result = pd.DataFrame(rows)
    result = result.sort_values(["group", "timepoint", "side", "number"])
    result.to_csv(OUT_CSV, index=False, float_format="%.1f")
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
