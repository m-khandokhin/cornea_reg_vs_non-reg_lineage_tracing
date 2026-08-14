"""Run confetti pipeline on all samples: Tmx_pos first, then 05M/15M."""
import subprocess, sys, time

script = r"path\to\script"

# Tmx_pos from Methodological
tmx_samples = [
    "sample1", "sample2"
]
tmx_args = " ".join(f"--sample {s}" for s in tmx_samples)
tmx_cmd = f'python "{script}" --root "root\path" --layout full --workers 60 --skip-existing {tmx_args}'

# 05M/15M from Linage_tracing
lin_cmd = f'python "{script}" --layout full --workers 60 --skip-existing'

print("=== Phase 1: Tmx_pos ===")
t0 = time.time()
subprocess.run(tmx_cmd, shell=True, check=True)
t1 = time.time()
print(f"Tmx_pos done in {(t1-t0)/60:.1f} min")

print("\n=== Phase 2: 05M/15M ===")
t2 = time.time()
subprocess.run(lin_cmd, shell=True, check=True)
t3 = time.time()
print(f"05M/15M done in {(t3-t2)/60:.1f} min")

print(f"\n=== ALL DONE in {(t3-t0)/3600:.1f} hours ===")
