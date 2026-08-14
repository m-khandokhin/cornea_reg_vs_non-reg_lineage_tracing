#!/usr/bin/env python3
"""
Compute mean epithelium & stroma thickness at latitude < 20 degrees
from existing bin thickness CSVs, and save summary table.

Uses *_{epithelium,stroma}_thickness_data.csv files in thickness_visualization/
which already contain thickness in um per bin (lat_center, thickness).
"""
import os
import pandas as pd
import re

PRRX1_VIS = (
    r"path\to\csv"
)

OUT_CSV = os.path.join(PRRX1_VIS, "mean_thickness_lat_lt_20.csv")


def parse_sample_name(dirname):
    """Parse dirname like '05M_21d_L_404_full' into components."""
    name = dirname.replace("_full", "")
    if name.startswith("Tmx_pos_"):
        parts = name.split("_")
        # Tmx_pos_385_L → group=Tmx_pos, number=385, side=L
        return parts[0] + "_" + parts[1], parts[2], parts[3]
    else:
        # 05M_21d_L_404 → group=05M, timepoint=21d, side=L, number=404
        parts = name.split("_")
        return parts[0], parts[1], parts[2], parts[3]


def main():
    rows = []
    files = sorted(os.listdir(PRRX1_VIS))

    # Find all base names
    epi_files = {}
    stroma_files = {}
    for f in files:
        if f.endswith("_stroma_thickness_data.csv"):
            base = f.replace("_stroma_thickness_data.csv", "")
            stroma_files[base] = f
        elif f.endswith("_thickness_data.csv") and not f.endswith("_stroma_thickness_data.csv"):
            base = f.replace("_thickness_data.csv", "")
            epi_files[base] = f

    all_bases = sorted(set(epi_files.keys()) | set(stroma_files.keys()))
    print(f"Found {len(all_bases)} samples")

    for base in all_bases:
        # Parse sample name
        try:
            parsed = parse_sample_name(base)
            if base.startswith("Tmx_pos"):
                group, number, side = parsed
                timepoint = ""
            else:
                group, timepoint, side, number = parsed
        except Exception as e:
            print(f"  [WARN] Cannot parse {base}: {e}")
            continue

        epi_mean = None
        epi_count = 0
        stroma_mean = None
        stroma_count = 0

        # Epithelium
        if base in epi_files:
            epi_path = os.path.join(PRRX1_VIS, epi_files[base])
            epi_df = pd.read_csv(epi_path)
            epi_df = epi_df.dropna(subset=["thickness"])
            # Filter lat_center < 20
            epi_center = epi_df["lat_center"].values
            mask = epi_center < 20.0
            epi_sub = epi_df[mask]
            if len(epi_sub) > 0:
                epi_mean = epi_sub["thickness"].mean()
                epi_count = len(epi_sub)

        # Stroma
        if base in stroma_files:
            stroma_path = os.path.join(PRRX1_VIS, stroma_files[base])
            stroma_df = pd.read_csv(stroma_path)
            stroma_df = stroma_df.dropna(subset=["thickness"])
            stroma_center = stroma_df["lat_center"].values
            mask = stroma_center < 20.0
            stroma_sub = stroma_df[mask]
            if len(stroma_sub) > 0:
                stroma_mean = stroma_sub["thickness"].mean()
                stroma_count = len(stroma_sub)

        rows.append({
            "sample": base,
            "group": group,
            "timepoint": timepoint,
            "side": side,
            "number": number,
            "epithelium_mean_um": epi_mean,
            "epithelium_bins": epi_count,
            "stroma_mean_um": stroma_mean,
            "stroma_bins": stroma_count,
        })

    result = pd.DataFrame(rows)
    result = result.sort_values(["group", "timepoint", "side", "number"])
    result.to_csv(OUT_CSV, index=False, float_format="%.2f")
    print(f"\nSaved: {OUT_CSV}")
    print(f"\nPreview:")
    print(result.to_string())


if __name__ == "__main__":
    main()
