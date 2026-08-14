#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clonal_expansion_cone.py
========================
Modified clonal expansion script Confetti.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

# tan(45°) = 1.0 — half-angle 45° (full angle 90°)
TAN_HALF_30 = 1.0

DEFAULT_STROMA = (r"path\to\stromal\csv")
DEFAULT_ENDO = (r"path\to\endothelial\csv")
DEFAULT_OUT = (r"path\out")

COORD_COLS = ["centroid_z", "centroid_y", "centroid_x"]


# ----------------------------------------------------------------------------
# Visibility graph
# ----------------------------------------------------------------------------
def _point_cone_blocked(anchor, ja, block_idx, pts, tan_half=TAN_HALF_30):
    m = len(ja)
    if m == 0:
        return np.zeros(0, dtype=bool)
    n = len(block_idx)
    if n == 0:
        return np.zeros(m, dtype=bool)

    a = pts[anchor]
    d = pts[ja] - a                       # (m,3) vectors to neighbours
    L2 = np.einsum("ij,ij->i", d, d)      # |AB|^2
    L = np.sqrt(L2)
    ok = L > 0
    Ls = np.where(ok, L, 1.0)
    u = d / Ls[:, None]                   # (m,3) directions

    C = pts[block_idx] - a                # (n,3) blockers anchor
    Cn2 = np.einsum("ij,ij->i", C, C)     # (n,)  |C|^2
    t = C @ u.T                           # (n,m) projections C to axis (t = C·u)
    half = Ls * 0.5                       # (m,) half edge length D/2
    r2 = Cn2[:, None] - t * t             
    # cone radius at length t from the vertice: r_max = t*tan(30°)
    rmax2 = (t * tan_half) ** 2
    in_cone = (t >= 0) & (t <= half[None, :]) & (r2 <= rmax2)
    res = in_cone.any(axis=0)
    if not ok.all():
        res = res & ok     
    return res


def build_visibility_edges(pts, radius, k_ref=None, radius_mult=2.0):
    n = len(pts)
    if n < 2:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)

    tree = cKDTree(pts)

    if radius is None or radius <= 0:
        kq = min(k_ref + 1, n)
        dist_k, _ = tree.query(pts, k=kq)
        dk = dist_k[:, kq - 1] if dist_k.ndim == 2 else np.full(n, dist_k)
        radius = float(radius_mult * np.median(dk))
        print(f"      R (candidate criteria) = {radius:.2f} "
              f"(= {radius_mult}x median d_{k_ref})")

    # --- Candidate pairs ---
    ball = tree.query_ball_point(pts, radius, return_sorted=False)
    ball = [np.asarray(x, dtype=np.int32)[np.asarray(x, dtype=np.int32) != i]
            for i, x in enumerate(ball)]
    counts = np.array([len(x) for x in ball], dtype=np.int64)
    total_ord = int(counts.sum())
    if total_ord == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    a_rep = np.repeat(np.arange(n, dtype=np.int32), counts)
    b_all = np.concatenate(ball)

    # --- Blockers ---
    block_radius = radius * TAN_HALF_30
    block = tree.query_ball_point(pts, block_radius, return_sorted=False)
    block = [np.asarray(x, dtype=np.int32)[np.asarray(x, dtype=np.int32) != i]
             for i, x in enumerate(block)]

    # --- Cone check ---
    f_ord = np.zeros(total_ord, dtype=bool)
    for a in range(n):
        m_a = counts[a]
        if m_a == 0:
            continue
        seg = slice(int(offsets[a]), int(offsets[a + 1]))
        f_ord[seg] = _point_cone_blocked(a, b_all[seg], block[a], pts)

    # --- Merge directions: blocked = f(a,b) | f(b,a) ---
    lo = np.minimum(a_rep, b_all)
    hi = np.maximum(a_rep, b_all)
    keep = lo != hi
    lo = lo[keep]
    hi = hi[keep]
    f = f_ord[keep]

    key = lo.astype(np.int64) * n + hi
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    f_s = f[order]
    uniq, start = np.unique(key_s, return_index=True)
    group_sum = np.add.reduceat(f_s.astype(np.int8), start)
    visible = group_sum == 0
    lo_u = uniq // n
    hi_u = uniq % n
    v_src = lo_u[visible].astype(np.int32)
    v_dst = hi_u[visible].astype(np.int32)
    return v_src, v_dst


# ----------------------------------------------------------------------------
# Clusters, metric
# ----------------------------------------------------------------------------
def _color_edges(cc, v_src, v_dst):
    return (cc[v_src] == cc[v_dst]) & (cc[v_src] != 0)


def build_clusters(cc, v_src, v_dst, n_nodes):
    sel = _color_edges(cc, v_src, v_dst)
    nodes = np.flatnonzero(cc != 0)
    if not sel.any() or len(nodes) == 0:
        if len(nodes) == 0:
            return pd.DataFrame(columns=["cluster_id", "color_code", "size"])
        col = cc[nodes]
        cluster_ids = np.arange(len(nodes), dtype=np.int32)
        return pd.DataFrame({"cluster_id": cluster_ids,
                             "color_code": col,
                             "size": np.ones(len(nodes), dtype=np.int64)})

    graph = csr_array((np.ones(int(sel.sum()), dtype=bool),
                       (v_src[sel], v_dst[sel])), shape=(n_nodes, n_nodes))
    _, comp_labels = connected_components(graph, directed=False, return_labels=True)

    cl = comp_labels[nodes]
    col = cc[nodes]
    uniq_cl, first_idx, counts = np.unique(cl, return_index=True, return_counts=True)
    return pd.DataFrame({"cluster_id": uniq_cl.astype(np.int32),
                         "color_code": col[first_idx],
                         "size": counts.astype(np.int64)})


def compute_measure(cc, v_src, v_dst, n_nodes):
    sel = _color_edges(cc, v_src, v_dst)
    if not sel.any():
        return 1.0
    graph = csr_array((np.ones(int(sel.sum()), dtype=bool),
                       (v_src[sel], v_dst[sel])), shape=(n_nodes, n_nodes))
    _, comp_labels = connected_components(graph, directed=False, return_labels=True)

    cols = np.unique(cc[cc != 0])
    mean_sizes = []
    for c in cols:
        idx = np.flatnonzero(cc == c)
        total_c = len(idx)
        n_comp_c = len(np.unique(comp_labels[idx]))
        mean_sizes.append(total_c / n_comp_c)
    return float(np.mean(mean_sizes))


# ----------------------------------------------------------------------------
# File processing
# ----------------------------------------------------------------------------
def process_file(csv_path, out_dir, n_perm=1000, radius=None,
                 k_ref=50, radius_mult=2.0, seed=42, print_radius=True):
    t0 = time.time()
    name = Path(csv_path).stem
    if name.endswith("_nuclei_table_confetti"):
        sample = name[: -len("_nuclei_table_confetti")]
    else:
        sample = name

    df = pd.read_csv(csv_path)
    pts = df[COORD_COLS].to_numpy(dtype=np.float64)
    cc = df["color_code"].astype(np.int32).to_numpy()
    n_nodes = len(df)

    v_src, v_dst = build_visibility_edges(pts, radius, k_ref=k_ref,
                                          radius_mult=radius_mult)
    n_edges = len(v_src)

    # --- observed clusters and metric ---
    clusters = build_clusters(cc, v_src, v_dst, n_nodes)
    observed_res = compute_measure(cc, v_src, v_dst, n_nodes)

    # --- permutation test ---
    rng = np.random.default_rng(seed)
    shuffle_vals = np.empty(n_perm, dtype=np.float64)
    perm = cc.copy()
    for k in range(n_perm):
        rng.shuffle(perm)
        shuffle_vals[k] = compute_measure(perm, v_src, v_dst, n_nodes)

    # --- median permutation ---
    median_val = float(np.median(shuffle_vals))
    k_med = int(np.argmin(np.abs(shuffle_vals - median_val)))
    rng2 = np.random.default_rng(seed)
    perm_med = cc.copy()
    for k in range(n_perm):
        rng2.shuffle(perm_med)
        if k == k_med:
            break
    clusters_median = build_clusters(perm_med, v_src, v_dst, n_nodes)

    # --- saving ---
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clusters.to_csv(out_dir / f"{sample}_clusters.csv", index=False)
    clusters_median.to_csv(out_dir / f"{sample}_clusters_median_permutation.csv", index=False)
    np.save(out_dir / f"{sample}_res.npy", np.array([observed_res]))
    np.save(out_dir / f"{sample}_shuffle.npy", shuffle_vals)
    np.save(out_dir / f"{sample}_median_idx.npy", np.array([k_med]))
    np.save(out_dir / f"{sample}_median_val.npy", np.array([median_val]))

    n_clusters = len(clusters)
    mean_size = float(clusters["size"].mean()) if n_clusters else np.nan
    max_size = int(clusters["size"].max()) if n_clusters else 0

    elapsed = time.time() - t0
    print(f"  [{elapsed:7.1f}s] {sample}: N={n_nodes}, colored={(cc != 0).sum()}, "
          f"vis_edges={n_edges}, clusters={n_clusters}, "
          f"mean_size={mean_size if np.isfinite(mean_size) else float('nan'):.2f}, "
          f"max_size={max_size}, res={observed_res:.4f}")
    return {
        "sample": sample, "n_clusters": n_clusters,
        "mean_size": mean_size, "max_size": max_size,
        "res": observed_res, "shuffle": shuffle_vals, "elapsed": elapsed,
    }


def process_tissue(input_dir, tissue_tag, out_root, n_perm, radius, k_ref,
                   radius_mult, seed, sample_file=None):
    out_dir = Path(out_root) / tissue_tag
    files = sorted(Path(input_dir).glob("*_nuclei_table_confetti.csv"))
    if sample_file:
        files = [Path(sample_file)]
    res_list = []
    shuffle_rows = []
    summary_rows = []
    total_t = 0.0
    for k, f in enumerate(files, 1):
        print(f"[{k}/{len(files)}] {f.name}")
        r = process_file(str(f), out_dir, n_perm=n_perm, radius=radius,
                         k_ref=k_ref, radius_mult=radius_mult, seed=seed)
        res_list.append(r["res"])
        shuffle_rows.append(r["shuffle"])
        summary_rows.append({"sample": r["sample"],
                             "n_clusters": r["n_clusters"],
                             "mean_size": r["mean_size"],
                             "max_size": r["max_size"]})
        total_t += r["elapsed"]

    res_arr = np.array(res_list)
    shuffle_arr = np.stack(shuffle_rows, axis=0) if shuffle_rows else np.empty((0, n_perm))
    np.save(Path(out_root) / f"{tissue_tag}_res.npy", res_arr)
    np.save(Path(out_root) / f"{tissue_tag}_shuffle.npy", shuffle_arr)
    print(f"  {tissue_tag}: {len(files)} files, total {total_t:.1f}s, "
          f"mean {total_t / max(len(files), 1):.1f}s/file")
    return summary_rows


def main():
    ap = argparse.ArgumentParser(description="Clonal expansion (Visibility graph, cone 90°)")
    ap.add_argument("--stroma-dir", default=DEFAULT_STROMA)
    ap.add_argument("--endo-dir", default=DEFAULT_ENDO)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--tissue", choices=["stroma", "endothelium", "both"], default="both")
    ap.add_argument("--sample-file", default=None,
                    help="Process 1 file to test")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--radius", type=float, default=None,
                    help="Global radius for a candidate")
    ap.add_argument("--k-ref", type=int, default=50,
                    help="Order of neighbour for radius estimation (R = mult*median(d_k))")
    ap.add_argument("--radius-mult", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    all_summary = []
    if args.sample_file:
        # 1 file test
        p = str(args.sample_file).lower()
        if "endothelium" in p:
            tag, input_dir = "endothelium", args.endo_dir
        else:
            tag, input_dir = "stroma", args.stroma_dir
        rows = process_tissue(input_dir, tag, out_root, args.n_perm, args.radius,
                              args.k_ref, args.radius_mult, args.seed,
                              sample_file=args.sample_file)
        all_summary.extend(rows)
    else:
        if args.tissue in ("stroma", "both"):
            all_summary.extend(process_tissue(args.stroma_dir, "stroma", out_root,
                                              args.n_perm, args.radius, args.k_ref,
                                              args.radius_mult, args.seed))
        if args.tissue in ("endothelium", "both"):
            all_summary.extend(process_tissue(args.endo_dir, "endothelium", out_root,
                                              args.n_perm, args.radius, args.k_ref,
                                              args.radius_mult, args.seed))

    summary_df = pd.DataFrame(all_summary)
    summary_df.to_csv(out_root / "all_clusters_summary.csv", index=False)
    print(f"\ncsv saved: {out_root / 'all_clusters_summary.csv'}")
    print(f"Total rows processed: {len(summary_df)}")


if __name__ == "__main__":
    sys.exit(main())
