"""Full-stack pipeline: segment → centroids → features → cluster → table.
No labels saved. Resume-safe: each stage skipped if output exists.
Logs saved to {OUT_DIR}/{stack_label}/pipeline.log for each stack."""
import json, os, sys, time, glob, gc
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scripts"))
sys.path.insert(0, str(HERE / "analysis"))

from pipeline_core import run_segmentation
from extract_centroids import extract_centroids

MAIN_ARCHIVE = r"dir\with\experimental\Prrx1\samples"
METHOD_ARCHIVE = r"dir\with\control\Prrx1\samples"
PTHRP_ARCHIVE = r"dir\with\Pthrp\samples"
OUT_DIR = "run_batch_full_stacks"
os.makedirs(OUT_DIR, exist_ok=True)

with open("configs/production.json") as f:
    base_cfg = json.load(f)
base_cfg["SEGMENTATION_MODE"] = "multi_mask_ladder"
base_cfg["EXPORT_RGB_LABELS"] = False
base_cfg["EXPORT_BOUNDARY_CYAN"] = False
base_cfg["EXPORT_DIR"] = None
base_cfg["SAVE_LABELS"] = False
base_cfg["SAVE_PNG_PREVIEWS"] = False
base_cfg["PRODUCTION_USE_MEMMAP"] = True
base_cfg["PRODUCTION_NUMBA_THREADS"] = 56
base_cfg["PRODUCTION_CC3D_THREADS"] = 56
base_cfg["MAX_WORKERS"] = 56

# Only sample1
SELECTIONS = [
    (METHOD_ARCHIVE, "sample1", None),
]

results = []


def _find_tif(folder_name, archive=MAIN_ARCHIVE):
    """Find the correct TIFF file for folder_name under archive path.

    Some stack folders contain several ``*fused_tp_0_ch_1*`` files (numbered
    channels ``1_fused_...``, ``_endo``/``_shell`` variants, preview crops).
    Resolution order:
      1. Exact ``{base}_fused_tp_0_ch_1.tif`` (drop trailing ``_full``).
      2. Any file whose basename starts with ``base``.
      3. First match (fallback).
    """
    folder_path = os.path.join(archive, folder_name)
    subfolder = os.path.join(folder_path, folder_name)
    if not os.path.isdir(subfolder):
        return None
    matches = sorted(glob.glob(os.path.join(subfolder, "*fused_tp_0_ch_1*")))
    if not matches:
        return None
    base = folder_name[:-len("_full")] if folder_name.endswith("_full") else folder_name
    # 1. Exact canonical name
    exact = os.path.join(subfolder, f"{base}_fused_tp_0_ch_1.tif")
    if os.path.isfile(exact):
        return exact
    # 2. Any file starting with the stack base name
    for m in matches:
        if os.path.basename(m).startswith(base):
            return m
    # 3. Fallback
    return matches[0]


def _load_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has(out_sub, fname):
    return os.path.exists(os.path.join(out_sub, fname))


def _setup_log(out_sub):
    """Set up tee: print to both terminal and log file."""
    log_path = os.path.join(out_sub, "pipeline.log")
    log_file = open(log_path, "a", encoding="utf-8")
    def tee(*args, sep=" ", end="\n", flush=False):
        msg = sep.join(str(a) for a in args) + end
        try:
            print(*args, sep=sep, end=end, flush=flush)
        except Exception:
            try:
                sys.stdout.buffer.write(msg.encode('utf-8', errors='replace'))
            except Exception:
                pass
        try:
            log_file.write(msg)
            log_file.flush()
        except Exception:
            pass
    return tee, log_file


def process_full_stack(folder_name, stack_label, archive=MAIN_ARCHIVE):
    out_sub = os.path.join(OUT_DIR, stack_label)
    os.makedirs(out_sub, exist_ok=True)
    log_fn, log_file = _setup_log(out_sub)
    try:
        # Stage 1: Segmentation + Centroids
        if not _has(out_sub, "centroids.csv"):
            log_fn(f"\n{'='*70}")
            log_fn(f"[{time.strftime('%H:%M:%S')}] {stack_label}: {folder_name}")
            tif_path = _find_tif(folder_name, archive)
            if tif_path is None:
                log_fn(f"  [SKIP] File not found"); return
            file_size_gb = os.path.getsize(tif_path) / 1e9
            log_fn(f"  File: {tif_path}, Size: {file_size_gb:.1f} GB")
            with tifffile.TiffFile(tif_path) as tf:
                shape = tf.series[0].shape
            log_fn(f"  Shape: {shape}")
            log_fn(f"  Loading via memmap...", flush=True)
            t0 = time.time()
            img = tifffile.memmap(tif_path)
            log_fn(f"  Loaded in {time.time()-t0:.1f}s")
            log_fn(f"  Segmentation...", flush=True)
            t0 = time.time()
            result = run_segmentation(img, base_cfg, log_fn=log_fn)
            seg_time = time.time() - t0
            n_obj = int(result.diagnostic.get("objects_kept", 0))
            log_fn(f"  Segmentation: {n_obj} objects in {seg_time:.1f}s")
            log_fn(f"  Centroids...", flush=True)
            try:
                t0 = time.time()
                df_cent = extract_centroids(result.labels)
                cent_time = time.time() - t0
                log_fn(f"  {len(df_cent)} in {cent_time:.1f}s")
            except Exception as e:
                log_fn(f"  CENTROIDS ERROR: {e}")
                import traceback
                traceback.print_exc()
                log_fn(f"  Retrying with Python centroids...")
                t0 = time.time()
                from extract_centroids import _extract_centroids_py
                df_cent = _extract_centroids_py(result.labels, n_obj)
                cent_time = time.time() - t0
                log_fn(f"  {len(df_cent)} in {cent_time:.1f}s (Python fallback)")
            df_cent.to_csv(os.path.join(out_sub, "centroids.csv"), index=False)
        else:
            log_fn(f"[{time.strftime('%H:%M:%S')}] {stack_label}: centroids OK")
            df_cent = pd.read_csv(os.path.join(out_sub, "centroids.csv"))
            n_obj = len(df_cent); seg_time = 0; cent_time = 0

        # Stage 2: Features
        if not _has(out_sub, "features.csv"):
            log_fn(f"[{time.strftime('%H:%M:%S')}] Features ({n_obj} objects)...", flush=True)
            t0 = time.time()
            feat_mod = _load_module("features_module", HERE / "analysis" / "2-Features.py")
            df_feat = feat_mod.extract_features_from_centroids(df_cent, workers=56)
            feat_time = time.time() - t0
            log_fn(f"  {len(df_feat.columns)} cols in {feat_time:.1f}s")
            df_feat.to_csv(os.path.join(out_sub, "features.csv"), index=False)
        else:
            log_fn(f"[{time.strftime('%H:%M:%S')}] {stack_label}: features OK")
            df_feat = pd.read_csv(os.path.join(out_sub, "features.csv"))
            feat_time = 0

        # Stage 3: Clustering
        clust_time = 0
        if not _has(out_sub, "clusters.csv"):
            log_fn(f"[{time.strftime('%H:%M:%S')}] Clustering...", flush=True)
            t0 = time.time()
            clust_mod = _load_module("cluster_module", HERE / "analysis" / "3-Clusterization.py")
            # 15M stacks: merge endothelium (class 3) into stroma (class 2)
            merge_stroma = bool(stack_label.startswith("15M_"))
            df_clust = clust_mod.run_hemisphere_sector_clustering(df_feat, merge_stroma=merge_stroma)
            clust_time = time.time() - t0
            log_fn(f"  {len(df_clust)} in {clust_time:.1f}s")
            df_clust.to_csv(os.path.join(out_sub, "clusters.csv"), index=False)
        else:
            log_fn(f"[{time.strftime('%H:%M:%S')}] {stack_label}: clusters OK")
            df_clust = pd.read_csv(os.path.join(out_sub, "clusters.csv"))
            clust_time = 0

        # Stage 4: Table (nuclei_table.csv)
        if not _has(out_sub, "nuclei_table.csv"):
            log_fn(f"[{time.strftime('%H:%M:%S')}] Building table...", flush=True)
            t0 = time.time()
            keep = ["id", "class"] + [c for c in df_clust.columns
                                      if c not in {"id", "class", "slice_id",
                                                   "centroid_z", "centroid_y", "centroid_x"}]
            clust_keep = df_clust[[c for c in keep if c in df_clust.columns]]
            if "id" in df_cent.columns and "id" in clust_keep.columns:
                table = df_cent.merge(clust_keep, on="id", how="left")
            else:
                table = pd.concat([df_cent.reset_index(drop=True), clust_keep.reset_index(drop=True)], axis=1)
            table.to_csv(os.path.join(out_sub, "nuclei_table.csv"), index=False)
            log_fn(f"  Table OK in {time.time()-t0:.1f}s")
        else:
            log_fn(f"[{time.strftime('%H:%M:%S')}] {stack_label}: table OK")

        total_time = seg_time + cent_time + feat_time + clust_time
        results.append({"folder": stack_label, "n_objects": n_obj, "time_s": round(total_time, 1)})
        log_fn(f"[{time.strftime('%H:%M:%S')}] Done: {n_obj} objects, {total_time:.0f}s total")
        log_fn(f"\n  --- Timing Summary ---")
        log_fn(f"  Segmentation: {seg_time:.1f}s")
        log_fn(f"  Centroids:    {cent_time:.1f}s")
        log_fn(f"  Features:     {feat_time:.1f}s")
        log_fn(f"  Clustering:   {clust_time:.1f}s")
        log_fn(f"  Total:        {total_time:.0f}s")
        log_fn(f"{'='*70}\n")
    finally:
        log_file.close()


for sel_idx, (archive, folder_05m, folder_15m) in enumerate(SELECTIONS):
    if folder_05m is not None:
        process_full_stack(folder_05m, folder_05m, archive)
    if folder_15m is not None:
        process_full_stack(folder_15m, folder_15m, archive)

print(f"\n{'='*60}")
for r in results:
    print(f"{r['folder']:<45} | {r['n_objects']:>8} | {r['time_s']:>6.0f}s")

with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nAll outputs in: {OUT_DIR}/")
