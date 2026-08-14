"""Collapse 4 color columns into a single color_code column in stroma/endothelium."""
from pathlib import Path
import pandas as pd

base = Path(r'path\to\csv')
subfolders = ['stroma', 'endothelium']

for sub in subfolders:
    folder = base / sub
    files = sorted(folder.glob('*_nuclei_table_confetti.csv'))
    print(f'=== {sub}: {len(files)} files ===')
    for f in files:
        df = pd.read_csv(f)
        # Compute color_code
        df['color_code'] = (
            df['color_GFP'].fillna(0).astype(int) * 1 +
            df['color_YFP'].fillna(0).astype(int) * 2 +
            df['color_mCer'].fillna(0).astype(int) * 4 +
            df['color_Tomato'].fillna(0).astype(int) * 8
        )
        # Drop old color columns
        df = df.drop(columns=['color_GFP', 'color_YFP', 'color_Tomato', 'color_mCer'])
        # Save back
        df.to_csv(f, index=False)
        print(f'  {f.name}: {len(df)} rows, color_code range {df["color_code"].min()}-{df["color_code"].max()}')
    print()

print('Done.')
