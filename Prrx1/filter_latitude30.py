"""Filter confetti CSVs by latitude_deg < 30 into confetti_results_lat30."""
import sys
from pathlib import Path

import pandas as pd

SRC = Path(r'path\to\csv')
DST = Path(r'path\out')

TISSUES = ['stroma', 'endothelium']
LAT_THRESHOLD = 30.0

total_files = 0
total_rows_before = 0
total_rows_after = 0

for tissue in TISSUES:
    src_dir = SRC / tissue
    dst_dir = DST / tissue
    dst_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(src_dir.glob('*_nuclei_table_confetti.csv'))
    print(f'=== {tissue}: {len(files)} files ===')
    for f in files:
        df = pd.read_csv(f)
        n_before = len(df)
        if 'latitude_deg' not in df.columns:
            print(f'  WARN: {f.name} has no latitude_deg, copying unchanged')
            df.to_csv(dst_dir / f.name, index=False)
            continue
        df_f = df[df['latitude_deg'] < LAT_THRESHOLD]
        df_f.to_csv(dst_dir / f.name, index=False)
        n_after = len(df_f)
        total_files += 1
        total_rows_before += n_before
        total_rows_after += n_after
        if n_after < n_before:
            print(f'  {f.name}: {n_before} -> {n_after} (kept {100*n_after/n_before:.1f}%)')

print(f'\n=== Summary ===')
print(f'Files: {total_files}')
print(f'Rows before: {total_rows_before}')
print(f'Rows after : {total_rows_after}')
print(f'Kept: {100*total_rows_after/total_rows_before:.1f}%')
print(f'Output: {DST}')
