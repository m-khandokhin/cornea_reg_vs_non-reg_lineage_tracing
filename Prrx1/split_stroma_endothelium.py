"""Split confetti results into stroma (class 2) and endothelium (class 3) subfolders."""
from pathlib import Path
import pandas as pd

results_dir = Path(r'path\to\csv')
stroma_dir = results_dir / 'stroma'
endothelium_dir = results_dir / 'endothelium'
stroma_dir.mkdir(exist_ok=True)
endothelium_dir.mkdir(exist_ok=True)

files = sorted(results_dir.glob('*_nuclei_table_confetti.csv'))
print(f'Files: {len(files)}')

for f in files:
    sample = f.name.replace('_nuclei_table_confetti.csv', '')

    # Load once
    df = pd.read_csv(f)

    # 1. Stroma: class 2, all samples
    stroma_df = df[df['class'] == 2]
    stroma_path = stroma_dir / f.name
    stroma_df.to_csv(stroma_path, index=False)
    print(f'STROMA     : {sample}: {len(stroma_df)} rows (class 2)')

    # 2. Endothelium: class 3, only 05M and Tmx_pos
    if sample.startswith('05M') or sample.startswith('Tmx_pos'):
        endo_df = df[df['class'] == 3]
        endo_path = endothelium_dir / f.name
        endo_df.to_csv(endo_path, index=False)
        print(f'ENDOTHELIUM: {sample}: {len(endo_df)} rows (class 3)')
    else:
        print(f'ENDOTHELIUM: {sample}: SKIPPED (15M has no class 3)')

print('\nDone.')
