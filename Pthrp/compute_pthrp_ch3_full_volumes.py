# -*- coding: utf-8 -*-
"""
compute_pthrp_ch3_full_volumes.py
"""
import os, sys, time, argparse, csv, gc
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
from skimage.filters import threshold_otsu

ARCHIVE   = r'path\to\image\dir'
CENTROIDS = r'path\to\centroids'
OUT_DIR   = r'path\out'
OUT_CSV   = os.path.join(OUT_DIR, 'Pthrp_ch3_full_class_volumes.csv')
LOG_FILE  = os.path.join(OUT_DIR, 'Pthrp_ch3_full_volumes_run.log')

BG_SIGMA     = 14.0       # radius for background estimation = 14
WORKERS      = 64         # CPU threads 
OTSU_BINS    = 256        # bins image hist
OTSU_Z_STEP  = 8          # step for slices for fast Otsu
OTSU_PIXEL_STEP = 2       # step pixels for fast Otsu
ANOMALY_THRESH = 2.0      # anomaly detected (Otsu threshold value) due to no signal, SKIP
LAT_FILTER   = 30.0       # latitude_deg < 30
IQR_K        = 1.5        # IQR factor for outliers (Q1-1.5*IQR .. Q3+1.5*IQR)

# ── Binning by latitude/azimuth (8x12) ──
N_LAT_BINS = 8
N_AZ_BINS = 12
LAT_MIN, LAT_MAX = 0.0, 90.0       
AZ_MIN, AZ_MAX = 0.0, 2.0 * np.pi  
MIN_BIN_CENTROIDS = 10             # min centroids in a bin
FRAC_NEAR15 = 0.15   # near 15% stroma -> treat as epithelium
FRAC_NEAR50 = 0.50   # boundary near50/far50 in new class 1 - epithelium
FRAC_NEAR95 = 0.95   # boundary near95/far5 in new class 2 - stroma

CLASS1  = {1}
CLASS23 = {2, 3}


class SampleExcluded(Exception):
    """SKIPPED (Otsu threshold < ANOMALY_THRESH)."""


def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S') + ' | ' + msg
    print(line, flush=True)
    try:
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except Exception:
        pass


def discover_samples():
    samples = []
    for d in sorted(os.listdir(CENTROIDS)):
        if d.endswith('_full') and os.path.isdir(os.path.join(CENTROIDS, d)):
            samples.append(d[:-len('_full')])
    return samples


def write_csv(rows):
    fields = ['sample',
              'vol_class1_total', 'vol_class1_near50', 'vol_class1_far50',
              'vol_stroma_total', 'vol_stroma_near95', 'vol_stroma_far5',
              'n_class1', 'n_class1_near50', 'n_class1_far50',
              'n_stroma', 'n_stroma_near95', 'n_stroma_far5',
              'total_signal_voxels', 'spacing_um', 'error']
    with open(OUT_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_existing():
    rows = []
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                rows.append(row)
    return rows


def iqr_range(rd):
    """IQR-outlier-free min/max right_distance. Returns (rd_min, rd_max, n_out)."""
    if len(rd) == 0:
        return np.nan, np.nan, 0
    q1, q3 = np.percentile(rd, [25, 75])
    iqr = q3 - q1
    lo = q1 - IQR_K * iqr
    hi = q3 + IQR_K * iqr
    keep = (rd >= lo) & (rd <= hi)
    r_ok = rd[keep]
    rd_min = float(r_ok.min()) if len(r_ok) else float(rd.min())
    rd_max = float(r_ok.max()) if len(r_ok) else float(rd.max())
    return rd_min, rd_max, int((~keep).sum())


def bin_boundary_mask(rdist, lat, az, group, frac):
    """Per-bin near-mask for `group`: near = rd <= rd_min + frac*(rd_max-rd_min),
    where rd_min/rd_max come from the IQR-outlier-free range within each
    (lat, az) bin. Bins with fewer than MIN_BIN_CENTROIDS group members use the
    global boundary (computed over all `group`)."""
    n = len(rdist)
    near = np.zeros(n, dtype=bool)
    n_group = int(group.sum())
    if n_group == 0:
        return near
    g_min, g_max, _ = iqr_range(rdist[group])
    g_boundary = g_min + frac * (g_max - g_min)

    lat_edges = np.linspace(LAT_MIN, LAT_MAX, N_LAT_BINS + 1)
    az_edges = np.linspace(AZ_MIN, AZ_MAX, N_AZ_BINS + 1)

    for li in range(N_LAT_BINS):
        lm = (lat >= lat_edges[li]) & (lat < lat_edges[li + 1])
        if li == N_LAT_BINS - 1:
            lm |= (lat == lat_edges[li + 1])
        for ai in range(N_AZ_BINS):
            am = (az >= az_edges[ai]) & (az < az_edges[ai + 1])
            if ai == N_AZ_BINS - 1:
                am |= (az == az_edges[ai + 1])
            bm = group & lm & am
            nb = int(bm.sum())
            if nb == 0:
                continue
            if nb >= MIN_BIN_CENTROIDS:
                rd_min, rd_max, _ = iqr_range(rdist[bm])
                boundary = rd_min + frac * (rd_max - rd_min)
            else:
                boundary = g_boundary
            near[bm] = rdist[bm] <= boundary
    return near


def run_sample(sample, workers):
    t0 = time.time()
    csv_path = os.path.join(CENTROIDS, sample + '_full', 'nuclei_table.csv')
    tiff_path = os.path.join(ARCHIVE, sample + '_full', sample + '_full',
                             sample + '_fused_tp_0_ch_3.tif')
    if not os.path.exists(csv_path):
        raise FileNotFoundError('no nuclei_table.csv: ' + csv_path)
    if not os.path.exists(tiff_path):
        raise FileNotFoundError('no tiff: ' + tiff_path)

    # --- centroids ---------------------------------------------------------
    df = pd.read_csv(csv_path)
    need = ['centroid_z', 'centroid_y', 'centroid_x', 'class',
            'latitude_deg', 'azimuth_rad', 'distance_to_right_surface']
    if len(df) == 0 or not all(c in df.columns for c in need):
        raise ValueError('bad nuclei_table.csv (no centroids/class/lat/az/rd): ' + csv_path)

    lat = df['latitude_deg'].values.astype(np.float32)
    keep = lat < LAT_FILTER
    pts = df[['centroid_z', 'centroid_y', 'centroid_x']].values.astype(np.float32)[keep]
    cl  = df['class'].values.astype(np.int32)[keep]
    latk = lat[keep]
    azk = df['azimuth_rad'].values.astype(np.float32)[keep]
    rdk = df['distance_to_right_surface'].values.astype(np.float32)[keep]
    n_keep = len(pts)
    if n_keep == 0:
        raise ValueError('no centroids with latitude<30: ' + csv_path)
    tree = cKDTree(pts)
    log(f'    {sample}: centroids_total={len(df)}, lat<{LAT_FILTER}={n_keep}, classes=' +
        str({int(k): int(v) for k, v in zip(*np.unique(cl, return_counts=True))}))

    # --- BINNING (8x12) -----------------------------
    in1 = (cl == 1)
    in23 = np.isin(cl, list(CLASS23))

    near15_23 = bin_boundary_mask(rdk, latk, azk, in23, FRAC_NEAR15)
    new_class1 = in1 | near15_23
    stroma = in23 & ~near15_23

    near50_c1 = bin_boundary_mask(rdk, latk, azk, new_class1, FRAC_NEAR50)
    near95_st = bin_boundary_mask(rdk, latk, azk, stroma, FRAC_NEAR95)

    lab = np.full(n_keep, -1, np.int8)
    lab[new_class1 & near50_c1] = 0
    lab[new_class1 & ~near50_c1] = 1
    lab[stroma & near95_st] = 2
    lab[stroma & ~near95_st] = 3

    n_c1_near = int((lab == 0).sum()); n_c1_far = int((lab == 1).sum())
    n_st_near = int((lab == 2).sum()); n_st_far = int((lab == 3).sum())
    log(f'    {sample}: new_class1 (orig1 + near15 стромы) n={n_c1_near + n_c1_far} '
        f'(near50={n_c1_near}, far50={n_c1_far}), '
        f'stroma(far85) n={n_st_near + n_st_far} '
        f'(near95={n_st_near}, far5={n_st_far})')

    # --- load + spacing -----------------------------------------------------
    with tifffile.TiffFile(tiff_path) as tif:
        meta = tif.imagej_metadata or {}
        spacing = meta.get('spacing')
        if spacing is None:
            raise ValueError('no spacing in ImageJ metadata: ' + tiff_path)
        spacing = float(spacing)
        vol = tif.asarray()          # (Z, Y, X) uint8
    vol = np.asarray(vol)
    Z, Y, X = vol.shape
    log(f'    {sample}: tiff shape=({Z},{Y},{X}), spacing={spacing:.6f} um, '
        f'read+centroids {time.time()-t0:.0f}s')

    # --- Background subtraction ---
    sub = np.empty((Z, Y, X), np.float32)
    def sub_of(i):
        s = vol[i]
        bg = ndimage.gaussian_filter(s, sigma=BG_SIGMA)
        sub_i = s.astype(np.float32) - bg
        np.clip(sub_i, 0, 255, out=sub_i)
        return sub_i
    def fill_slice(i):
        sub[i] = sub_of(i)
    t0s = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(fill_slice, range(Z)))
    del vol; gc.collect()
    log(f'    bg_sub one pass: {time.time()-t0s:.0f}s')

    # --- Otsu threshold ---
    def hist_slice(i):
        return np.histogram(sub[i][::OTSU_PIXEL_STEP, ::OTSU_PIXEL_STEP],
                            bins=OTSU_BINS, range=(0, 255))[0].astype(np.int64)

    H = np.zeros(OTSU_BINS, np.int64)
    z_idx = range(0, Z, OTSU_Z_STEP)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for hh in ex.map(hist_slice, z_idx):
            H += hh
    thr = float(threshold_otsu(hist=H, nbins=OTSU_BINS))
    n_vox = int(H.sum())
    log(f'    {sample}: otsu threshold (sampled z={len(z_idx)}/{Z}, '
        f'px_step={OTSU_PIXEL_STEP}, n_sampled={n_vox}) = {thr:.4f}')
    if thr < ANOMALY_THRESH:
        del sub; gc.collect()
        raise SampleExcluded(
            f'otsu={thr:.4f} < {ANOMALY_THRESH} -> volume is all-signal/autofluorescence, EXCLUDED')
    del H; gc.collect()

    # --- signal voxels collecting ---
    def collect_slice(i):
        mask = sub[i] > thr
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return None
        return np.stack([np.full(len(ys), i, np.float32),
                         ys.astype(np.float32), xs.astype(np.float32)], axis=1)

    parts = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for arr in ex.map(collect_slice, range(Z)):
            if arr is not None:
                parts.append(arr)
    del sub; gc.collect()

    n1n = 0; n1f = 0; n23n = 0; n23f = 0
    if parts:
        q = np.concatenate(parts, axis=0)
        del parts
        nsig = len(q)
        _, idx = tree.query(q, k=1, workers=workers)   # OpenMP parallel
        labs = lab[idx]
        n1n = int(np.sum(labs == 0)); n1f = int(np.sum(labs == 1))
        n23n = int(np.sum(labs == 2)); n23f = int(np.sum(labs == 3))
        del q, idx, labs; gc.collect()
    else:
        nsig = 0

    n1 = n1n + n1f
    n23 = n23n + n23f
    v = spacing ** 3
    vol1 = n1 * v; vol1n = n1n * v; vol1f = n1f * v
    vol23 = n23 * v; vol23n = n23n * v; vol23f = n23f * v
    log(f'    {sample}: n_class1={n1} (near50={n1n} far50={n1f}) '
        f'n_stroma={n23} (near95={n23n} far5={n23f}) '
        f'total_signal={nsig} -> vol_class1={vol1:.1f}/{vol1n:.1f}/{vol1f:.1f} um3, '
        f'vol_stroma={vol23:.1f}/{vol23n:.1f}/{vol23f:.1f} um3  ({time.time()-t0:.0f}s)')
    return {'sample': sample,
            'vol_class1_total': float(vol1), 'vol_class1_near50': float(vol1n),
            'vol_class1_far50': float(vol1f),
            'vol_stroma_total': float(vol23), 'vol_stroma_near95': float(vol23n),
            'vol_stroma_far5': float(vol23f),
            'n_class1': n1, 'n_class1_near50': n1n, 'n_class1_far50': n1f,
            'n_stroma': n23, 'n_stroma_near95': n23n, 'n_stroma_far5': n23f,
            'total_signal_voxels': nsig, 'spacing_um': spacing, 'error': ''}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None,
                    help='precess first N samples for test')
    ap.add_argument('--workers', type=int, default=WORKERS)
    ap.add_argument('--samples', type=str, default=None,
                    help='only given samples (comma-separated)')
    ap.add_argument('--resume', action='store_true',
                    help='do not overwrite csv rows')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    samples = discover_samples()
    if args.samples:
        sel = [s.strip() for s in args.samples.split(',') if s.strip()]
        samples = [s for s in samples if s in sel] or sel

    if args.resume:
        existing = load_existing()
        done = {r['sample'] for r in existing}
        to_process = [s for s in samples if s not in done]
        rows = existing
        log(f'=== RESUME START: existing={len(existing)}, to_process={len(to_process)} '
            f'workers={args.workers} ===')
    else:
        to_process = samples
        rows = []
        if os.path.exists(OUT_CSV):
            os.remove(OUT_CSV)
        log(f'=== START: {len(to_process)} samples, workers={args.workers}, '
            f'bg_sigma={BG_SIGMA}, otsu_only=True (z_step={OTSU_Z_STEP}, '
            f'px_step={OTSU_PIXEL_STEP}), lat<{LAT_FILTER}, '
            f'BINNED 8x{N_AZ_BINS} (lat/az), anomaly_otsu<{ANOMALY_THRESH}, '
            f'min_bin={MIN_BIN_CENTROIDS} (fallback global), '
            f'new_class1=class1+near15 stroma -> total/near50/far50, '
            f'stroma=far85 -> total/near95/far5 ===')

    if args.limit:
        to_process = to_process[:args.limit]

    t_all = time.time()
    for i, sample in enumerate(to_process, 1):
        log(f'[{i}/{len(to_process)}] {sample}: begin')
        t0 = time.time()
        try:
            res = run_sample(sample, args.workers)
        except SampleExcluded as e:
            log(f'[{i}/{len(to_process)}] {sample}: EXCLUDED ({e})')
            continue  # do not add to CSV
        except Exception as e:
            log(f'[{i}/{len(to_process)}] {sample}: ERROR {type(e).__name__}: {e}')
            res = {'sample': sample,
                   'vol_class1_total': None, 'vol_class1_near50': None,
                   'vol_class1_far50': None,
                   'vol_stroma_total': None, 'vol_stroma_near95': None,
                   'vol_stroma_far5': None,
                   'n_class1': 0, 'n_class1_near50': 0, 'n_class1_far50': 0,
                   'n_stroma': 0, 'n_stroma_near95': 0, 'n_stroma_far5': 0,
                   'total_signal_voxels': 0, 'spacing_um': None,
                   'error': f'{type(e).__name__}: {e}'}
        rows.append(res)
        write_csv(rows)   # incremental save
        log(f'[{i}/{len(to_process)}] {sample}: finished in {time.time()-t0:.0f}s')

    write_csv(rows)
    log(f'=== ALL DONE: processed={len(to_process)}, total_rows={len(rows)}, '
        f'in {time.time()-t_all:.0f}s. CSV -> {OUT_CSV} ===')
    return 0


if __name__ == '__main__':
    sys.exit(main())
