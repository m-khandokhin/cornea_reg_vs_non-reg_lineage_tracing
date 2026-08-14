"""Numba-accelerated analysis kernels (bit-exact vs numpy bincount paths)."""

import numpy as np
from concurrent.futures import ThreadPoolExecutor
from numba import njit, prange


def _ensure_contiguous(arr, dtype):
    """Return C-contiguous array without copying memmap/RAM views that are already contiguous."""
    view = np.asarray(arr, dtype=dtype)
    if view.flags["C_CONTIGUOUS"]:
        return view
    return np.ascontiguousarray(view, dtype=dtype)

@njit(cache=True)
def _accumulate_fused_overlaps_chunk(
    seed_labels, wide_bm, sqrt_bm, z0, z1, n_wide, n_sqrt, max_label, wide_out, sqrt_out
):
    for zi in range(z0, z1):
        for y in range(seed_labels.shape[1]):
            for x in range(seed_labels.shape[2]):
                lab = seed_labels[zi, y, x]
                if lab == 0 or lab > max_label:
                    continue
                w = wide_bm[zi, y, x]
                s = sqrt_bm[zi, y, x]
                for level in range(n_wide):
                    if (w >> level) & 1:
                        wide_out[level, lab] += 1
                for level in range(n_sqrt):
                    if (s >> level) & 1:
                        sqrt_out[level, lab] += 1


@njit(parallel=True, cache=True)
def _fused_ladder_hits_partials(
    seed_labels, wide_bm, sqrt_bm, z_starts, chunk_z, n_wide, n_sqrt, max_label, z_total
):
    n_chunks = z_starts.shape[0]
    wide_p = np.zeros((n_chunks, n_wide, max_label + 1), dtype=np.int32)
    sqrt_p = np.zeros((n_chunks, n_sqrt, max_label + 1), dtype=np.int32)
    for ci in prange(n_chunks):
        z0 = z_starts[ci]
        z1 = z_total if z0 + chunk_z > z_total else z0 + chunk_z
        _accumulate_fused_overlaps_chunk(
            seed_labels,
            wide_bm,
            sqrt_bm,
            z0,
            z1,
            n_wide,
            n_sqrt,
            max_label,
            wide_p[ci],
            sqrt_p[ci],
        )
    return wide_p, sqrt_p


@njit(cache=True)
def _merge_hit_partials(partials, n_levels, max_label):
    out = np.zeros((n_levels, max_label + 1), dtype=np.float64)
    for ci in range(partials.shape[0]):
        for level in range(n_levels):
            for lab in range(max_label + 1):
                out[level, lab] += partials[ci, level, lab]
    return out


@njit(cache=True)
def _voxel_seed_one_cube(wide_bm, sqrt_bm, z0, z1, y0, y1, x0, x1, n_wide, n_sqrt, min_wide, min_sqrt, out):
    for zi in range(z0, z1):
        for y in range(y0, y1):
            for x in range(x0, x1):
                w = wide_bm[zi, y, x]
                s = sqrt_bm[zi, y, x]
                wc = 0
                sc = 0
                for level in range(n_wide):
                    wc += (w >> level) & 1
                for level in range(n_sqrt):
                    sc += (s >> level) & 1
                out[zi, y, x] = (wc >= min_wide) and (sc >= min_sqrt)


@njit(parallel=True, cache=True)
def _voxel_seed_cubes(wide_bm, sqrt_bm, bounds, n_wide, n_sqrt, min_wide, min_sqrt, out):
    for ci in prange(bounds.shape[0]):
        z0 = bounds[ci, 0]
        z1 = bounds[ci, 1]
        y0 = bounds[ci, 2]
        y1 = bounds[ci, 3]
        x0 = bounds[ci, 4]
        x1 = bounds[ci, 5]
        _voxel_seed_one_cube(
            wide_bm, sqrt_bm, z0, z1, y0, y1, x0, x1, n_wide, n_sqrt, min_wide, min_sqrt, out
        )


@njit(cache=True)
def _fused_hits_one_cube(
    seed_labels,
    wide_bm,
    sqrt_bm,
    z0,
    z1,
    y0,
    y1,
    x0,
    x1,
    n_wide,
    n_sqrt,
    max_label,
    wide_out,
    sqrt_out,
    oz,
    oy,
    ox,
):
    for zi in range(z0, z1):
        lzi = zi - oz
        if lzi < 0 or lzi >= seed_labels.shape[0]:
            continue
        for y in range(y0, y1):
            ly = y - oy
            if ly < 0 or ly >= seed_labels.shape[1]:
                continue
            for x in range(x0, x1):
                lx = x - ox
                if lx < 0 or lx >= seed_labels.shape[2]:
                    continue
                lab = seed_labels[lzi, ly, lx]
                if lab == 0 or lab > max_label:
                    continue
                w = wide_bm[zi, y, x]
                s = sqrt_bm[zi, y, x]
                for level in range(n_wide):
                    if (w >> level) & 1:
                        wide_out[level, lab] += 1
                for level in range(n_sqrt):
                    if (s >> level) & 1:
                        sqrt_out[level, lab] += 1


@njit(parallel=True, cache=True)
def _fused_hits_cubes_partials(
    seed_labels, wide_bm, sqrt_bm, bounds, n_wide, n_sqrt, max_label, oz, oy, ox
):
    n_cubes = bounds.shape[0]
    wide_p = np.zeros((n_cubes, n_wide, max_label + 1), dtype=np.int32)
    sqrt_p = np.zeros((n_cubes, n_sqrt, max_label + 1), dtype=np.int32)
    for ci in prange(n_cubes):
        _fused_hits_one_cube(
            seed_labels,
            wide_bm,
            sqrt_bm,
            bounds[ci, 0],
            bounds[ci, 1],
            bounds[ci, 2],
            bounds[ci, 3],
            bounds[ci, 4],
            bounds[ci, 5],
            n_wide,
            n_sqrt,
            max_label,
            wide_p[ci],
            sqrt_p[ci],
            oz,
            oy,
            ox,
        )
    return wide_p, sqrt_p


@njit(cache=True)
def _accumulate_fused_overlaps(labs, wide_bm, sqrt_bm, n_wide, n_sqrt, wide_out, sqrt_out):
    for i in range(labs.shape[0]):
        lab = labs[i]
        wbm = wide_bm[i]
        sbm = sqrt_bm[i]
        for level in range(n_wide):
            if (wbm >> level) & 1:
                wide_out[level, lab] += 1
        for level in range(n_sqrt):
            if (sbm >> level) & 1:
                sqrt_out[level, lab] += 1


@njit(cache=True)
def _accumulate_bitmask_overlaps(labs, bm, n_levels, out):
    for i in range(labs.shape[0]):
        lab = labs[i]
        b = bm[i]
        for level in range(n_levels):
            if (b >> level) & 1:
                out[level, lab] += 1


@njit(cache=True)
def _scan_bbox_chunk(labels, z0, z1, use_mask, label_mask, z_lo, z_hi, y_lo, y_hi, x_lo, x_hi):
    for zi in range(z0, z1):
        for y in range(labels.shape[1]):
            for x in range(labels.shape[2]):
                lab = labels[zi, y, x]
                if lab == 0:
                    continue
                if use_mask and not label_mask[lab]:
                    continue
                if zi < z_lo[lab]:
                    z_lo[lab] = zi
                if zi > z_hi[lab]:
                    z_hi[lab] = zi
                if y < y_lo[lab]:
                    y_lo[lab] = y
                if y > y_hi[lab]:
                    y_hi[lab] = y
                if x < x_lo[lab]:
                    x_lo[lab] = x
                if x > x_hi[lab]:
                    x_hi[lab] = x


@njit(parallel=True, cache=True)
def _scan_label_bboxes_partials(
    labels, z_starts, chunk_z, max_id, use_mask, label_mask, z_total, y_max, x_max
):
    n_chunks = z_starts.shape[0]
    cp_z_lo = np.full((n_chunks, max_id + 1), z_total, dtype=np.int32)
    cp_z_hi = np.full((n_chunks, max_id + 1), -1, dtype=np.int32)
    cp_y_lo = np.full((n_chunks, max_id + 1), y_max, dtype=np.int32)
    cp_y_hi = np.full((n_chunks, max_id + 1), -1, dtype=np.int32)
    cp_x_lo = np.full((n_chunks, max_id + 1), x_max, dtype=np.int32)
    cp_x_hi = np.full((n_chunks, max_id + 1), -1, dtype=np.int32)
    for ci in prange(n_chunks):
        z0 = z_starts[ci]
        z1 = z_total if z0 + chunk_z > z_total else z0 + chunk_z
        _scan_bbox_chunk(
            labels,
            z0,
            z1,
            use_mask,
            label_mask,
            cp_z_lo[ci],
            cp_z_hi[ci],
            cp_y_lo[ci],
            cp_y_hi[ci],
            cp_x_lo[ci],
            cp_x_hi[ci],
        )
    return cp_z_lo, cp_z_hi, cp_y_lo, cp_y_hi, cp_x_lo, cp_x_hi


@njit(cache=True)
def _bincount_flat_chunk(flat, minlength, out):
    for i in range(flat.shape[0]):
        out[flat[i]] += 1


@njit(parallel=True, cache=True)
def _bincount_z_chunks(labels, z_starts, chunk_z, minlength, z_total):
    n_chunks = z_starts.shape[0]
    partials = np.zeros((n_chunks, minlength), dtype=np.int64)
    for ci in prange(n_chunks):
        z0 = z_starts[ci]
        z1 = z_total if z0 + chunk_z > z_total else z0 + chunk_z
        _bincount_flat_chunk(labels[z0:z1].ravel(), minlength, partials[ci])
    out = np.zeros(minlength, dtype=np.int64)
    for ci in range(n_chunks):
        for j in range(minlength):
            out[j] += partials[ci, j]
    return out


@njit(parallel=True, cache=True)
def _build_voxel_seed_bitmasks(wide_bm, sqrt_bm, n_wide, n_sqrt, min_wide, min_sqrt, out):
    for z in prange(wide_bm.shape[0]):
        for y in range(wide_bm.shape[1]):
            for x in range(wide_bm.shape[2]):
                w = wide_bm[z, y, x]
                s = sqrt_bm[z, y, x]
                wc = 0
                sc = 0
                for level in range(n_wide):
                    wc += (w >> level) & 1
                for level in range(n_sqrt):
                    sc += (s >> level) & 1
                out[z, y, x] = (wc >= min_wide) and (sc >= min_sqrt)


@njit(parallel=True, cache=True)
def _remap_labels_volume(labels, remap):
    for z in prange(labels.shape[0]):
        for y in range(labels.shape[1]):
            for x in range(labels.shape[2]):
                labels[z, y, x] = remap[labels[z, y, x]]


@njit(parallel=True, cache=True)
def _remap_src_to_dst_in_bboxes(labels, src_ids, dst_ids, z0, z1, y0, y1, x0, x1):
    for k in prange(src_ids.shape[0]):
        src = src_ids[k]
        dst = dst_ids[k]
        for z in range(z0[k], z1[k] + 1):
            for y in range(y0[k], y1[k] + 1):
                for x in range(x0[k], x1[k] + 1):
                    if labels[z, y, x] == src:
                        labels[z, y, x] = dst


def _overlap_tuples_from_int32(wide_out, sqrt_out, n_wide, n_sqrt):
    return tuple(wide_out[level].astype(np.float64, copy=False) for level in range(n_wide)), tuple(
        sqrt_out[level].astype(np.float64, copy=False) for level in range(n_sqrt)
    )


def bitmasks_levels_overlap_chunk(
    seed_labels,
    wide_bitmask,
    sqrt_bitmask,
    n_wide,
    n_sqrt,
    z0,
    z1,
    max_label,
):
    sl = seed_labels[z0:z1]
    empty = np.zeros(max_label + 1, dtype=np.float64)
    if not sl.any():
        return (
            tuple(empty for _ in range(n_wide)),
            tuple(empty for _ in range(n_sqrt)),
        )
    flat_sl = sl.ravel()
    idx = np.flatnonzero(flat_sl)
    labs = flat_sl[idx]
    wide_bm = wide_bitmask[z0:z1].ravel()[idx]
    sqrt_bm = sqrt_bitmask[z0:z1].ravel()[idx]
    wide_out = np.zeros((n_wide, max_label + 1), dtype=np.int32)
    sqrt_out = np.zeros((n_sqrt, max_label + 1), dtype=np.int32)
    _accumulate_fused_overlaps(labs, wide_bm, sqrt_bm, n_wide, n_sqrt, wide_out, sqrt_out)
    return _overlap_tuples_from_int32(wide_out, sqrt_out, n_wide, n_sqrt)


def bitmask_levels_overlap_chunk(seed_labels, bitmask, n_levels, z0, z1, max_label):
    sl = seed_labels[z0:z1]
    empty = np.zeros(max_label + 1, dtype=np.float64)
    if not sl.any():
        return tuple(empty for _ in range(n_levels))
    flat_sl = sl.ravel()
    idx = np.flatnonzero(flat_sl)
    labs = flat_sl[idx]
    bm = bitmask[z0:z1].ravel()[idx]
    out = np.zeros((n_levels, max_label + 1), dtype=np.int32)
    _accumulate_bitmask_overlaps(labs, bm, n_levels, out)
    return tuple(out[level].astype(np.float64, copy=False) for level in range(n_levels))


def build_voxel_seed_from_bitmasks(wide_bitmask, sqrt_bitmask, n_wide, n_sqrt, min_wide, min_sqrt):
    out = np.empty(wide_bitmask.shape, dtype=np.bool_)
    _build_voxel_seed_bitmasks(
        wide_bitmask, sqrt_bitmask, n_wide, n_sqrt, min_wide, min_sqrt, out
    )
    return out


def build_voxel_seed_cubes(wide_bitmask, sqrt_bitmask, n_wide, n_sqrt, min_wide, min_sqrt, bounds):
    out = np.zeros(wide_bitmask.shape, dtype=np.bool_)
    if bounds.shape[0] == 0:
        return out
    wide_bitmask = _ensure_contiguous(wide_bitmask, np.uint8)
    sqrt_bitmask = _ensure_contiguous(sqrt_bitmask, np.uint8)
    bounds = _ensure_contiguous(bounds, np.int64)
    _voxel_seed_cubes(
        wide_bitmask, sqrt_bitmask, bounds, n_wide, n_sqrt, min_wide, min_sqrt, out
    )
    return out


def fused_ladder_hits_cubes(
    seed_labels, wide_bitmask, sqrt_bitmask, n_wide, n_sqrt, max_label, bounds, crop_origin=None
):
    seed_labels = _ensure_contiguous(seed_labels, np.int32)
    wide_bitmask = _ensure_contiguous(wide_bitmask, np.uint8)
    sqrt_bitmask = _ensure_contiguous(sqrt_bitmask, np.uint8)
    bounds = _ensure_contiguous(bounds, np.int64)
    max_label = int(max_label)
    if crop_origin is None:
        oz, oy, ox = 0, 0, 0
    else:
        oz, oy, ox = int(crop_origin[0]), int(crop_origin[1]), int(crop_origin[2])
    empty = np.zeros(max_label + 1, dtype=np.float64)
    if bounds.shape[0] == 0:
        return tuple(empty for _ in range(n_wide)), tuple(empty for _ in range(n_sqrt))
    wide_p, sqrt_p = _fused_hits_cubes_partials(
        seed_labels,
        wide_bitmask,
        sqrt_bitmask,
        bounds,
        int(n_wide),
        int(n_sqrt),
        max_label,
        oz,
        oy,
        ox,
    )
    wide_merged = _merge_hit_partials(wide_p, int(n_wide), max_label)
    sqrt_merged = _merge_hit_partials(sqrt_p, int(n_sqrt), max_label)
    wide_out = tuple(wide_merged[level] for level in range(n_wide))
    sqrt_out = tuple(sqrt_merged[level] for level in range(n_sqrt))
    return wide_out, sqrt_out


@njit(cache=True)
def _accumulate_label_stats_chunk(labels, z0, z1, counts, sum_z, sum_y, sum_x):
    for z in range(z0, z1):
        for y in range(labels.shape[1]):
            for x in range(labels.shape[2]):
                lab = labels[z, y, x]
                if lab > 0:
                    counts[lab] += 1
                    sum_z[lab] += z
                    sum_y[lab] += y
                    sum_x[lab] += x


@njit(parallel=True, cache=True)
def _accumulate_label_stats_volume(labels, counts, sum_z, sum_y, sum_x):
    chunk_z = max(1, labels.shape[0] // 56)
    n_chunks = (labels.shape[0] + chunk_z - 1) // chunk_z
    partial_counts = np.zeros((n_chunks, counts.shape[0]), dtype=np.int64)
    partial_z = np.zeros((n_chunks, sum_z.shape[0]), dtype=np.float64)
    partial_y = np.zeros((n_chunks, sum_y.shape[0]), dtype=np.float64)
    partial_x = np.zeros((n_chunks, sum_x.shape[0]), dtype=np.float64)
    for ci in prange(n_chunks):
        z0 = ci * chunk_z
        z1 = labels.shape[0] if z0 + chunk_z > labels.shape[0] else z0 + chunk_z
        _accumulate_label_stats_chunk(
            labels, z0, z1, partial_counts[ci], partial_z[ci], partial_y[ci], partial_x[ci]
        )
    for j in prange(counts.shape[0]):
        c = 0
        sz = 0.0
        sy = 0.0
        sx = 0.0
        for ci in range(n_chunks):
            c += partial_counts[ci, j]
            sz += partial_z[ci, j]
            sy += partial_y[ci, j]
            sx += partial_x[ci, j]
        counts[j] = c
        sum_z[j] = sz
        sum_y[j] = sy
        sum_x[j] = sx


@njit(cache=True)
def _fg_stats_chunk_fill(labels, z0, z1, pc, pz, py, px):
    for z in range(z0, z1):
        for y in range(labels.shape[1]):
            for x in range(labels.shape[2]):
                lab = labels[z, y, x]
                if lab > 0:
                    pc[lab] += 1
                    pz[lab] += float(z)
                    py[lab] += float(y)
                    px[lab] += float(x)


@njit(parallel=True, cache=True)
def _merge_stats_partials(pc, pz, py, px, counts, sum_z, sum_y, sum_x):
    n_chunks, minlength = pc.shape
    for j in prange(minlength):
        c = 0
        sz = 0.0
        sy = 0.0
        sx = 0.0
        for ci in range(n_chunks):
            c += pc[ci, j]
            sz += pz[ci, j]
            sy += py[ci, j]
            sx += px[ci, j]
        counts[j] = float(c)
        sum_z[j] = sz
        sum_y[j] = sy
        sum_x[j] = sx


@njit(parallel=True, cache=True)
def _accumulate_label_stats_fg_partials(labels, max_id, chunk_z, pc, pz, py, px):
    z_total = labels.shape[0]
    chunk_z = max(1, chunk_z)
    n_chunks = pc.shape[0]
    for ci in prange(n_chunks):
        z0 = ci * chunk_z
        z1 = z_total if z0 + chunk_z > z_total else z0 + chunk_z
        _fg_stats_chunk_fill(labels, z0, z1, pc[ci], pz[ci], py[ci], px[ci])


def accumulate_label_stats_fg_parallel(labels, max_id, chunk_z):
    """Foreground stats: Numba prange over Z-chunks + parallel column merge."""
    labels = _ensure_contiguous(labels, np.int32)
    max_id = int(max_id)
    chunk_z = max(1, int(chunk_z))
    z_total = labels.shape[0]
    n_chunks = (z_total + chunk_z - 1) // chunk_z
    minlength = max_id + 1
    pc = np.zeros((n_chunks, minlength), dtype=np.int64)
    pz = np.zeros((n_chunks, minlength), dtype=np.float64)
    py = np.zeros((n_chunks, minlength), dtype=np.float64)
    px = np.zeros((n_chunks, minlength), dtype=np.float64)
    _accumulate_label_stats_fg_partials(labels, max_id, chunk_z, pc, pz, py, px)
    counts = np.zeros(minlength, dtype=np.float64)
    sum_z = np.zeros(minlength, dtype=np.float64)
    sum_y = np.zeros(minlength, dtype=np.float64)
    sum_x = np.zeros(minlength, dtype=np.float64)
    _merge_stats_partials(pc, pz, py, px, counts, sum_z, sum_y, sum_x)
    return counts, sum_z, sum_y, sum_x


@njit(cache=True)
def _apply_fragment_merge_stats_delta_njit(remap, counts, sum_z, sum_y, sum_x):
    for i in range(1, remap.shape[0]):
        j = remap[i]
        if j == i or counts[i] <= 0:
            continue
        counts[j] += counts[i]
        sum_z[j] += sum_z[i]
        sum_y[j] += sum_y[i]
        sum_x[j] += sum_x[i]
        counts[i] = 0
        sum_z[i] = 0
        sum_y[i] = 0
        sum_x[i] = 0


def apply_fragment_merge_stats_delta(remap, counts, sum_z, sum_y, sum_x):
    remap = _ensure_contiguous(remap, np.int32)
    counts = _ensure_contiguous(counts, np.float64)
    sum_z = _ensure_contiguous(sum_z, np.float64)
    sum_y = _ensure_contiguous(sum_y, np.float64)
    sum_x = _ensure_contiguous(sum_x, np.float64)
    _apply_fragment_merge_stats_delta_njit(remap, counts, sum_z, sum_y, sum_x)


def count_fragment_merges(sizes, max_small, best_target):
    sizes = _ensure_contiguous(sizes, np.int64)
    best_target = _ensure_contiguous(best_target, np.int32)
    return int(_count_fragment_merges_njit(sizes, int(max_small), best_target))


@njit(cache=True)
def _count_fragment_merges_njit(sizes, max_small, best_target):
    """Count merge pairs that would apply (same rules as merge round)."""
    max_id = sizes.shape[0] - 1
    remap = np.arange(max_id + 1, dtype=np.int32)
    merged = 0
    small_order = np.argsort(sizes)
    for oi in range(small_order.shape[0]):
        sid = int(small_order[oi])
        if sid <= 0 or sizes[sid] <= 0 or sizes[sid] > max_small:
            continue
        target = int(best_target[sid])
        if target <= 0 or target == sid:
            continue
        root = sid
        while remap[root] != root:
            root = int(remap[root])
        root_target = target
        while remap[root_target] != root_target:
            root_target = int(remap[root_target])
        if root == root_target:
            continue
        if (
            sizes[root_target] <= max_small
            and int(best_target[root_target]) == root
            and sizes[root] >= sizes[root_target]
        ):
            continue
        remap[root] = root_target
        merged += 1
    return merged


@njit(cache=True)
def _compress_remap_inplace(remap):
    n = remap.shape[0]
    for i in range(1, n):
        if remap[i] == i:
            continue
        j = int(remap[i])
        steps = 0
        while remap[j] != j:
            j = int(remap[j])
            steps += 1
            if steps >= n:
                j = i
                break
        remap[i] = j


@njit(cache=True)
def _try_update_nearest_neighbor(
    small, neigh, sum_z, sum_y, sum_x, counts, best_target, best_dist2
):
    cs = counts[small]
    cn = counts[neigh]
    if cs <= 0 or cn <= 0:
        return
    cz = sum_z[small] / cs
    cy = sum_y[small] / cs
    cx = sum_x[small] / cs
    nz = sum_z[neigh] / cn
    ny = sum_y[neigh] / cn
    nx = sum_x[neigh] / cn
    d2 = (cz - nz) * (cz - nz) + (cy - ny) * (cy - ny) + (cx - nx) * (cx - nx)
    if d2 < best_dist2[small]:
        best_dist2[small] = d2
        best_target[small] = neigh


@njit(cache=True)
def _dilate_flat_indices_6(core, shape):
    ny = shape[1]
    nx = shape[2]
    nxy = ny * nx
    nz = shape[0]
    max_out = core.size * 7
    buf = np.empty(max_out, dtype=np.int64)
    n = 0
    for i in range(core.size):
        fi = core[i]
        z = fi // nxy
        rem = fi - z * nxy
        y = rem // nx
        x = rem - y * nx
        for dz, dy, dx in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            zz = z + dz
            yy = y + dy
            xx = x + dx
            if zz < 0 or zz >= nz or yy < 0 or yy >= ny or xx < 0 or xx >= nx:
                continue
            buf[n] = zz * nxy + yy * nx + xx
            n += 1
    return np.unique(buf[:n])


@njit(cache=True)
def _collect_small_core_indices(labels, is_small_label):
    ny = labels.shape[1]
    nx = labels.shape[2]
    nxy = ny * nx
    max_out = labels.size // 8 + 1024
    buf = np.empty(max_out, dtype=np.int64)
    n = 0
    for z in range(labels.shape[0]):
        for y in range(ny):
            for x in range(nx):
                lab = labels[z, y, x]
                if lab > 0 and is_small_label[lab]:
                    if n >= max_out:
                        return buf[:0]
                    buf[n] = z * nxy + y * nx + x
                    n += 1
    return buf[:n]


@njit(cache=True)
def _scan_small_fragment_neighbors_indices(
    labels, scan_indices, is_small_label, sum_z, sum_y, sum_x, counts, best_target, best_dist2
):
    ny = labels.shape[1]
    nx = labels.shape[2]
    nxy = ny * nx
    for ii in range(scan_indices.shape[0]):
        flat = scan_indices[ii]
        z = flat // nxy
        rem = flat - z * nxy
        y = rem // nx
        x = rem - y * nx
        la = labels[z, y, x]
        if la <= 0:
            continue
        if x + 1 < nx:
            lb = labels[z, y, x + 1]
            if lb > 0 and la != lb:
                if is_small_label[la]:
                    _try_update_nearest_neighbor(
                        la, lb, sum_z, sum_y, sum_x, counts, best_target, best_dist2
                    )
                if is_small_label[lb]:
                    _try_update_nearest_neighbor(
                        lb, la, sum_z, sum_y, sum_x, counts, best_target, best_dist2
                    )
        if y + 1 < ny:
            lb = labels[z, y + 1, x]
            if lb > 0 and la != lb:
                if is_small_label[la]:
                    _try_update_nearest_neighbor(
                        la, lb, sum_z, sum_y, sum_x, counts, best_target, best_dist2
                    )
                if is_small_label[lb]:
                    _try_update_nearest_neighbor(
                        lb, la, sum_z, sum_y, sum_x, counts, best_target, best_dist2
                    )
        if z + 1 < labels.shape[0]:
            lb = labels[z + 1, y, x]
            if lb > 0 and la != lb:
                if is_small_label[la]:
                    _try_update_nearest_neighbor(
                        la, lb, sum_z, sum_y, sum_x, counts, best_target, best_dist2
                    )
                if is_small_label[lb]:
                    _try_update_nearest_neighbor(
                        lb, la, sum_z, sum_y, sum_x, counts, best_target, best_dist2
                    )


@njit(cache=True)
def _scan_small_fragment_neighbors_masked(
    labels, scan_mask, is_small_label, sum_z, sum_y, sum_x, counts, best_target, best_dist2
):
    nz = labels.shape[0]
    ny = labels.shape[1]
    nx = labels.shape[2]
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                if not scan_mask[z, y, x]:
                    continue
                la = labels[z, y, x]
                if la <= 0:
                    continue
                if x + 1 < nx:
                    lb = labels[z, y, x + 1]
                    if lb > 0 and la != lb:
                        if is_small_label[la]:
                            _try_update_nearest_neighbor(
                                la, lb, sum_z, sum_y, sum_x, counts, best_target, best_dist2
                            )
                        if is_small_label[lb]:
                            _try_update_nearest_neighbor(
                                lb, la, sum_z, sum_y, sum_x, counts, best_target, best_dist2
                            )
                if y + 1 < ny:
                    lb = labels[z, y + 1, x]
                    if lb > 0 and la != lb:
                        if is_small_label[la]:
                            _try_update_nearest_neighbor(
                                la, lb, sum_z, sum_y, sum_x, counts, best_target, best_dist2
                            )
                        if is_small_label[lb]:
                            _try_update_nearest_neighbor(
                                lb, la, sum_z, sum_y, sum_x, counts, best_target, best_dist2
                            )
                if z + 1 < nz:
                    lb = labels[z + 1, y, x]
                    if lb > 0 and la != lb:
                        if is_small_label[la]:
                            _try_update_nearest_neighbor(
                                la, lb, sum_z, sum_y, sum_x, counts, best_target, best_dist2
                            )
                        if is_small_label[lb]:
                            _try_update_nearest_neighbor(
                                lb, la, sum_z, sum_y, sum_x, counts, best_target, best_dist2
                            )


@njit(parallel=True, cache=True)
def _scan_neighbors_parallel_partials(
    labels, core_indices, is_small_label, sum_z, sum_y, sum_x, counts, n_splits
):
    max_id = counts.shape[0] - 1
    n = core_indices.shape[0]
    n_splits = max(1, n_splits)
    split_size = max(1, (n + n_splits - 1) // n_splits)
    actual_splits = (n + split_size - 1) // split_size
    bt_part = np.zeros((actual_splits, max_id + 1), dtype=np.int32)
    bd_part = np.full((actual_splits, max_id + 1), np.inf, dtype=np.float64)
    for si in prange(actual_splits):
        i0 = si * split_size
        if i0 >= n:
            continue
        i1 = n if i0 + split_size > n else i0 + split_size
        _scan_small_fragment_neighbors_indices(
            labels,
            core_indices[i0:i1],
            is_small_label,
            sum_z,
            sum_y,
            sum_x,
            counts,
            bt_part[si],
            bd_part[si],
        )
    best_target = np.zeros(max_id + 1, dtype=np.int32)
    best_dist2 = np.full(max_id + 1, np.inf, dtype=np.float64)
    for j in prange(1, max_id + 1):
        bd = np.inf
        bt = np.int32(0)
        for si in range(actual_splits):
            if bd_part[si, j] < bd:
                bd = bd_part[si, j]
                bt = bt_part[si, j]
        if bd < np.inf:
            best_dist2[j] = bd
            best_target[j] = bt
    return best_target, best_dist2


@njit(cache=True)
def _count_small_voxels_chunk(labels, z0, z1, is_small_label):
    cnt = 0
    for z in range(z0, z1):
        for y in range(labels.shape[1]):
            for x in range(labels.shape[2]):
                lab = labels[z, y, x]
                if lab > 0 and is_small_label[lab]:
                    cnt += 1
    return cnt


@njit(cache=True)
def _write_small_voxels_chunk(labels, z0, z1, is_small_label, core_out, lab_out, start):
    ny = labels.shape[1]
    nx = labels.shape[2]
    nxy = ny * nx
    k = start
    for z in range(z0, z1):
        for y in range(ny):
            for x in range(nx):
                lab = labels[z, y, x]
                if lab > 0 and is_small_label[lab]:
                    core_out[k] = z * nxy + y * nx + x
                    lab_out[k] = lab
                    k += 1
    return k


@njit(parallel=True, cache=True)
def _count_small_cores_partials(labels, is_small_label, chunk_z, chunk_counts):
    z_total = labels.shape[0]
    chunk_z = max(1, chunk_z)
    n_chunks = chunk_counts.shape[0]
    for ci in prange(n_chunks):
        z0 = ci * chunk_z
        z1 = z_total if z0 + chunk_z > z_total else z0 + chunk_z
        chunk_counts[ci] = _count_small_voxels_chunk(labels, z0, z1, is_small_label)


@njit(parallel=True, cache=True)
def _write_small_cores_partials(labels, is_small_label, chunk_z, offsets, core_out, lab_out):
    z_total = labels.shape[0]
    chunk_z = max(1, chunk_z)
    n_chunks = offsets.shape[0] - 1
    for ci in prange(n_chunks):
        z0 = ci * chunk_z
        z1 = z_total if z0 + chunk_z > z_total else z0 + chunk_z
        _write_small_voxels_chunk(labels, z0, z1, is_small_label, core_out, lab_out, int(offsets[ci]))


def _label_core_flat_from_arrays(core, all_labs, max_id):
    label_core_flat = [None] * (max_id + 1)
    if all_labs.size == 0:
        return label_core_flat
    order = np.argsort(all_labs, kind="mergesort")
    sl = all_labs[order]
    sc = core[order]
    bounds = np.concatenate(([0], np.flatnonzero(sl[1:] != sl[:-1]) + 1, [sl.size]))
    for bi in range(bounds.size - 1):
        s, e = int(bounds[bi]), int(bounds[bi + 1])
        label_core_flat[int(sl[s])] = sc[s:e]
    return label_core_flat


def build_fragment_scan_indices_numba(labels, is_small_label, chunk_z, n_workers):
    labels = _ensure_contiguous(labels, np.int32)
    is_small_label = _ensure_contiguous(is_small_label, np.bool_)
    if not np.any(is_small_label):
        return None, None
    max_id = is_small_label.shape[0] - 1
    chunk_z = max(1, int(chunk_z))
    z_total = labels.shape[0]
    n_chunks = (z_total + chunk_z - 1) // chunk_z
    chunk_counts = np.zeros(n_chunks, dtype=np.int64)
    _count_small_cores_partials(labels, is_small_label, chunk_z, chunk_counts)
    offsets = np.zeros(n_chunks + 1, dtype=np.int64)
    for ci in range(n_chunks):
        offsets[ci + 1] = offsets[ci] + chunk_counts[ci]
    total = int(offsets[n_chunks])
    if total == 0:
        return None, None
    core = np.empty(total, dtype=np.int64)
    labs = np.empty(total, dtype=np.int32)
    _write_small_cores_partials(labels, is_small_label, chunk_z, offsets, core, labs)
    return core, _label_core_flat_from_arrays(core, labs, max_id)


def _scan_neighbors_index_chunks(
    labels,
    scan_indices,
    is_small_label,
    sum_z,
    sum_y,
    sum_x,
    counts,
    best_target,
    best_dist2,
    n_workers,
):
    n_labels = len(counts) - 1
    if scan_indices.size < 4096 or n_workers <= 1:
        _scan_small_fragment_neighbors_indices(
            labels,
            scan_indices,
            is_small_label,
            sum_z,
            sum_y,
            sum_x,
            counts,
            best_target,
            best_dist2,
        )
        return

    splits = np.array_split(scan_indices, min(n_workers, max(1, scan_indices.size // 512)))

    def _scan_part(chunk):
        bt = np.zeros(n_labels + 1, dtype=np.int32)
        bd = np.full(n_labels + 1, np.inf, dtype=np.float64)
        if chunk.size == 0:
            return bt, bd
        _scan_small_fragment_neighbors_indices(
            labels,
            chunk,
            is_small_label,
            sum_z,
            sum_y,
            sum_x,
            counts,
            bt,
            bd,
        )
        return bt, bd

    with ThreadPoolExecutor(max_workers=min(n_workers, len(splits))) as executor:
        partials = list(executor.map(_scan_part, splits))
    for bt, bd in partials:
        better = bd < best_dist2
        if better.any():
            best_dist2[better] = bd[better]
            best_target[better] = bt[better]


def nearest_touching_neighbors(
    labels, scan_mask, is_small_label, sum_z, sum_y, sum_x, counts, scan_indices=None, n_workers=1
):
    max_id = len(counts) - 1
    best_target = np.zeros(max_id + 1, dtype=np.int32)
    best_dist2 = np.full(max_id + 1, np.inf, dtype=np.float64)
    labels = _ensure_contiguous(labels, np.int32)
    counts_f = counts.astype(np.float64, copy=False)
    n_workers = max(1, int(n_workers))
    if scan_indices is not None:
        scan_indices = _ensure_contiguous(scan_indices, np.int64)
    elif scan_mask is not None:
        scan_mask = _ensure_contiguous(scan_mask, np.bool_)
        volume = labels.size
        scan_n = int(scan_mask.sum())
        if volume > 64**3 and scan_n > 0 and scan_n < volume // 8:
            scan_indices = np.flatnonzero(scan_mask.ravel()).astype(np.int64)
        else:
            _scan_small_fragment_neighbors_masked(
                labels,
                scan_mask,
                is_small_label,
                sum_z,
                sum_y,
                sum_x,
                counts_f,
                best_target,
                best_dist2,
            )
            return best_target
    else:
        core = _collect_small_core_indices(labels, is_small_label)
        if core.size == 0:
            return best_target
        scan_indices = core

    if scan_indices is not None and scan_indices.size > 0:
        best_target, best_dist2 = _scan_neighbors_parallel_partials(
            labels,
            scan_indices,
            is_small_label,
            sum_z,
            sum_y,
            sum_x,
            counts_f,
            n_workers,
        )
    return best_target


def build_fragment_scan_indices(labels, is_small_label, chunk_z=512, n_workers=1):
    """Collect small-label core voxels (Numba prange over Z-chunks)."""
    return build_fragment_scan_indices_numba(labels, is_small_label, chunk_z, n_workers)


def _build_fragment_scan_indices_threaded(labels, is_small_label, chunk_z=512, n_workers=1):
    """Flat indices around small labels + bbox slices for small ids (single fg pass)."""
    labels = _ensure_contiguous(labels, np.int32)
    is_small_label = _ensure_contiguous(is_small_label, np.bool_)
    small_ids = np.flatnonzero(is_small_label)
    if small_ids.size == 0:
        return None, None
    shape = labels.shape
    max_id = is_small_label.shape[0] - 1
    nx = shape[2]
    nxy = shape[1] * nx
    chunk_z = max(1, int(chunk_z))
    z_total = shape[0]
    z_starts = list(range(0, z_total, chunk_z))
    workers = max(1, int(n_workers))
    if workers <= 1 or len(z_starts) < 2:
        workers = 1

    def _chunk_core(z0):
        z1 = min(z_total, z0 + chunk_z)
        chunk = labels[z0:z1]
        flat = chunk.ravel()
        idx = np.flatnonzero(flat)
        if idx.size == 0:
            return None
        labs = flat[idx]
        keep = is_small_label[labs]
        if not keep.any():
            return None
        idx = idx[keep]
        labs = labs[keep]
        lz, ly, lx = np.unravel_index(idx, chunk.shape)
        ly_i = ly.astype(np.int32, copy=False)
        lx_i = lx.astype(np.int32, copy=False)
        return (
            ((lz + z0) * nxy + ly_i * nx + lx_i).astype(np.int64, copy=False),
            labs,
        )

    if workers <= 1:
        parts = [p for p in (_chunk_core(z0) for z0 in z_starts) if p is not None]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            parts = [p for p in executor.map(_chunk_core, z_starts) if p is not None]
    if not parts:
        return None, None

    core_parts = []
    lab_parts = []
    for core, labs in parts:
        core_parts.append(core)
        lab_parts.append(labs)

    core = np.concatenate(core_parts)
    # Core voxels are enough: neighbor scan checks +X/+Y/+Z from each small voxel.

    all_labs = np.concatenate(lab_parts)
    label_core_flat = [None] * (max_id + 1)
    if all_labs.size > 0:
        order = np.argsort(all_labs, kind="mergesort")
        sl = all_labs[order]
        sc = core[order]
        bounds = np.concatenate(([0], np.flatnonzero(sl[1:] != sl[:-1]) + 1, [sl.size]))
        for bi in range(bounds.size - 1):
            s, e = int(bounds[bi]), int(bounds[bi + 1])
            label_core_flat[int(sl[s])] = sc[s:e]

    return core, label_core_flat


def accumulate_label_stats(labels, max_id):
    """Per-label voxel counts and centroid sums (single pass, parallel over Z)."""
    labels = _ensure_contiguous(labels, np.int32)
    minlength = int(max_id) + 1
    counts = np.zeros(minlength, dtype=np.int64)
    sum_z = np.zeros(minlength, dtype=np.float64)
    sum_y = np.zeros(minlength, dtype=np.float64)
    sum_x = np.zeros(minlength, dtype=np.float64)
    _accumulate_label_stats_volume(labels, counts, sum_z, sum_y, sum_x)
    return counts, sum_z, sum_y, sum_x


def compress_remap_inplace(remap):
    remap = _ensure_contiguous(remap, np.int32)
    _compress_remap_inplace(remap)


def remap_labels_inplace(labels, remap):
    labels = _ensure_contiguous(labels, np.int32)
    remap = _ensure_contiguous(remap, np.int32)
    _remap_labels_volume(labels, remap)


def remap_merged_labels_by_core(labels, remap, label_core_flat, n_workers=1):
    """Remap merged-away labels via precomputed flat core indices (O(small voxels))."""
    labels = _ensure_contiguous(labels, np.int32)
    remap = _ensure_contiguous(remap, np.int32)
    max_id = remap.shape[0] - 1
    src_ids = np.flatnonzero(remap[1:] != np.arange(1, max_id + 1, dtype=np.int32)) + 1
    if src_ids.size == 0:
        return 0
    flat = labels.ravel()
    dst_ids = remap[src_ids]
    n_workers = max(1, int(n_workers))
    applied = 0

    def _remap_one(k):
        src = int(src_ids[k])
        idx = label_core_flat[src]
        if idx is None or idx.size == 0:
            return 0
        flat[idx] = int(dst_ids[k])
        return 1

    if n_workers <= 1 or src_ids.size < 64:
        applied = sum(_remap_one(k) for k in range(src_ids.size))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            applied = sum(executor.map(_remap_one, range(src_ids.size)))
    return int(applied)


def remap_merged_labels_local(labels, remap, label_slices, max_bbox_voxels=50000):
    """Remap only merged-away labels inside their bounding boxes (not full volume)."""
    labels = _ensure_contiguous(labels, np.int32)
    remap = _ensure_contiguous(remap, np.int32)
    max_id = remap.shape[0] - 1
    src_list = []
    dst_list = []
    z0_list = []
    z1_list = []
    y0_list = []
    y1_list = []
    x0_list = []
    x1_list = []
    for src in range(1, max_id + 1):
        dst = int(remap[src])
        if dst == src:
            continue
        sl = label_slices[src]
        if sl is None:
            continue
        z0, z1 = sl[0].start, sl[0].stop - 1
        y0, y1 = sl[1].start, sl[1].stop - 1
        x0, x1 = sl[2].start, sl[2].stop - 1
        bbox_vox = (z1 - z0 + 1) * (y1 - y0 + 1) * (x1 - x0 + 1)
        if bbox_vox <= 0 or bbox_vox > max_bbox_voxels:
            sub = labels[sl]
            idx = np.flatnonzero(sub == src)
            if idx.size == 0:
                continue
            sub.ravel()[idx] = dst
            continue
        src_list.append(src)
        dst_list.append(dst)
        z0_list.append(z0)
        z1_list.append(z1)
        y0_list.append(y0)
        y1_list.append(y1)
        x0_list.append(x0)
        x1_list.append(x1)
    if not src_list:
        return 0
    src_ids = np.asarray(src_list, dtype=np.int32)
    dst_ids = np.asarray(dst_list, dtype=np.int32)
    z0 = np.asarray(z0_list, dtype=np.int32)
    z1 = np.asarray(z1_list, dtype=np.int32)
    y0 = np.asarray(y0_list, dtype=np.int32)
    y1 = np.asarray(y1_list, dtype=np.int32)
    x0 = np.asarray(x0_list, dtype=np.int32)
    x1 = np.asarray(x1_list, dtype=np.int32)
    _remap_src_to_dst_in_bboxes(labels, src_ids, dst_ids, z0, z1, y0, y1, x0, x1)
    return int(src_ids.shape[0])


def find_label_slices(labels, max_id, label_mask, chunk_z):
    """Bounding-box slices compatible with scipy ndi.find_objects."""
    labels = _ensure_contiguous(labels, np.int32)
    shape = labels.shape
    use_mask = label_mask is not None
    if use_mask:
        label_mask = _ensure_contiguous(label_mask, np.bool_)
    else:
        label_mask = np.empty(1, dtype=np.bool_)

    z_starts = np.arange(0, shape[0], chunk_z, dtype=np.int64)
    cp_z_lo, cp_z_hi, cp_y_lo, cp_y_hi, cp_x_lo, cp_x_hi = _scan_label_bboxes_partials(
        labels,
        z_starts,
        int(chunk_z),
        int(max_id),
        use_mask,
        label_mask,
        shape[0],
        shape[1],
        shape[2],
    )
    z_lo = cp_z_lo.min(axis=0)
    z_hi = cp_z_hi.max(axis=0)
    y_lo = cp_y_lo.min(axis=0)
    y_hi = cp_y_hi.max(axis=0)
    x_lo = cp_x_lo.min(axis=0)
    x_hi = cp_x_hi.max(axis=0)

    out = [None] * (max_id + 1)
    if label_mask is None or not use_mask:
        obj_ids = range(1, max_id + 1)
    else:
        obj_ids = np.flatnonzero(label_mask)
        obj_ids = obj_ids[obj_ids > 0]
    for obj_id in obj_ids:
        if z_hi[obj_id] >= 0:
            out[obj_id] = (
                slice(int(z_lo[obj_id]), int(z_hi[obj_id]) + 1),
                slice(int(y_lo[obj_id]), int(y_hi[obj_id]) + 1),
                slice(int(x_lo[obj_id]), int(x_hi[obj_id]) + 1),
            )
    return out


def bincount_labels(labels, z_starts, chunk_z, minlength):
    labels = _ensure_contiguous(labels, np.int32)
    z_starts = _ensure_contiguous(z_starts, np.int64)
    return _bincount_z_chunks(labels, z_starts, int(chunk_z), int(minlength), labels.shape[0])


def fused_ladder_hits(seed_labels, wide_bitmask, sqrt_bitmask, n_wide, n_sqrt, chunk_z, max_label):
    seed_labels = _ensure_contiguous(seed_labels, np.int32)
    wide_bitmask = _ensure_contiguous(wide_bitmask, np.uint8)
    sqrt_bitmask = _ensure_contiguous(sqrt_bitmask, np.uint8)
    z_total = seed_labels.shape[0]
    chunk_z = int(chunk_z)
    max_label = int(max_label)
    z_starts = []
    z0 = 0
    while z0 < z_total:
        z1 = min(z_total, z0 + chunk_z)
        if seed_labels[z0:z1].any():
            z_starts.append(z0)
        z0 = z1
    if not z_starts:
        empty = np.zeros(max_label + 1, dtype=np.float64)
        return (
            tuple(empty for _ in range(n_wide)),
            tuple(empty for _ in range(n_sqrt)),
        )
    z_starts_arr = np.asarray(z_starts, dtype=np.int64)
    wide_p, sqrt_p = _fused_ladder_hits_partials(
        seed_labels,
        wide_bitmask,
        sqrt_bitmask,
        z_starts_arr,
        chunk_z,
        int(n_wide),
        int(n_sqrt),
        max_label,
        z_total,
    )
    wide_merged = _merge_hit_partials(wide_p, int(n_wide), max_label)
    sqrt_merged = _merge_hit_partials(sqrt_p, int(n_sqrt), max_label)
    wide_out = tuple(wide_merged[level] for level in range(n_wide))
    sqrt_out = tuple(sqrt_merged[level] for level in range(n_sqrt))
    return wide_out, sqrt_out


@njit(cache=True)
def _count_masked_above_njit(intensity, obj_mask, h):
    count = 0
    for z in range(intensity.shape[0]):
        for y in range(intensity.shape[1]):
            for x in range(intensity.shape[2]):
                if obj_mask[z, y, x] and intensity[z, y, x] >= h:
                    count += 1
    return count


def count_masked_above(intensity, obj_mask, h):
    intensity = _ensure_contiguous(intensity, np.float32)
    obj_mask = _ensure_contiguous(obj_mask, np.bool_)
    return int(_count_masked_above_njit(intensity, obj_mask, float(h)))


@njit(cache=True)
def _rag_count_small_chunk(labels, z0, z1, is_small):
    cnt = 0
    for z in range(z0, z1):
        for y in range(labels.shape[1]):
            for x in range(labels.shape[2]):
                lab = labels[z, y, x]
                if lab > 0 and is_small[lab]:
                    cnt += 1
    return cnt


@njit(parallel=True, cache=True)
def _rag_count_small_partials(labels, is_small, chunk_z, chunk_counts):
    z_total = labels.shape[0]
    chunk_z = max(1, chunk_z)
    n_chunks = chunk_counts.shape[0]
    for ci in prange(n_chunks):
        z0 = ci * chunk_z
        z1 = z_total if z0 + chunk_z > z_total else z0 + chunk_z
        chunk_counts[ci] = _rag_count_small_chunk(labels, z0, z1, is_small)


@njit(parallel=True, cache=True)
def _rag_scan_partials(
    labels,
    is_small,
    counts,
    chunk_z,
    small_ids,
    label_to_compact,
    core_out,
    core_offsets,
    large_touch_hits,
    max_small_for_touch,
):
    z_total = labels.shape[0]
    chunk_z = max(1, chunk_z)
    n_chunks = core_offsets.shape[0] - 1
    n_small = small_ids.shape[0]
    max_id = is_small.shape[0] - 1
    track_touch = max_small_for_touch >= 0 and large_touch_hits.shape[0] == max_id + 1
    bt_part = np.zeros((n_chunks, n_small), dtype=np.int32)
    bv_part = np.zeros((n_chunks, n_small), dtype=np.int64)
    touch_part = np.zeros((n_chunks, n_small), dtype=np.int32)
    for ci in prange(n_chunks):
        z0 = ci * chunk_z
        z1 = z_total if z0 + chunk_z > z_total else z0 + chunk_z
        bt_local = bt_part[ci]
        bv_local = bv_part[ci]
        k = int(core_offsets[ci])
        ny = labels.shape[1]
        nx = labels.shape[2]
        nxy = ny * nx
        for z in range(z0, z1):
            for y in range(ny):
                for x in range(nx):
                    la = labels[z, y, x]
                    if la <= 0:
                        continue
                    c_la = label_to_compact[la]
                    if c_la >= 0:
                        core_out[k] = z * nxy + y * nx + x
                        k += 1
                    if x + 1 < nx:
                        lb = labels[z, y, x + 1]
                        if lb > 0 and la != lb:
                            if c_la >= 0:
                                cv = int(counts[lb])
                                if cv > 0 and (bt_local[c_la] <= 0 or cv > bv_local[c_la]):
                                    bt_local[c_la] = lb
                                    bv_local[c_la] = cv
                                if track_touch and cv > max_small_for_touch:
                                    touch_part[ci, c_la] += 1
                            c_lb = label_to_compact[lb]
                            if c_lb >= 0:
                                cv = int(counts[la])
                                if cv > 0 and (bt_local[c_lb] <= 0 or cv > bv_local[c_lb]):
                                    bt_local[c_lb] = la
                                    bv_local[c_lb] = cv
                                if track_touch and cv > max_small_for_touch:
                                    touch_part[ci, c_lb] += 1
                    if y + 1 < ny:
                        lb = labels[z, y + 1, x]
                        if lb > 0 and la != lb:
                            if c_la >= 0:
                                cv = int(counts[lb])
                                if cv > 0 and (bt_local[c_la] <= 0 or cv > bv_local[c_la]):
                                    bt_local[c_la] = lb
                                    bv_local[c_la] = cv
                                if track_touch and cv > max_small_for_touch:
                                    touch_part[ci, c_la] += 1
                            c_lb = label_to_compact[lb]
                            if c_lb >= 0:
                                cv = int(counts[la])
                                if cv > 0 and (bt_local[c_lb] <= 0 or cv > bv_local[c_lb]):
                                    bt_local[c_lb] = la
                                    bv_local[c_lb] = cv
                                if track_touch and cv > max_small_for_touch:
                                    touch_part[ci, c_lb] += 1
                    if z + 1 < labels.shape[0]:
                        lb = labels[z + 1, y, x]
                        if lb > 0 and la != lb:
                            if c_la >= 0:
                                cv = int(counts[lb])
                                if cv > 0 and (bt_local[c_la] <= 0 or cv > bv_local[c_la]):
                                    bt_local[c_la] = lb
                                    bv_local[c_la] = cv
                                if track_touch and cv > max_small_for_touch:
                                    touch_part[ci, c_la] += 1
                            c_lb = label_to_compact[lb]
                            if c_lb >= 0:
                                cv = int(counts[la])
                                if cv > 0 and (bt_local[c_lb] <= 0 or cv > bv_local[c_lb]):
                                    bt_local[c_lb] = la
                                    bv_local[c_lb] = cv
                                if track_touch and cv > max_small_for_touch:
                                    touch_part[ci, c_lb] += 1
    best_target = np.zeros(max_id + 1, dtype=np.int32)
    for si in range(n_small):
        sid = int(small_ids[si])
        bd = np.int64(0)
        bt = np.int32(0)
        touch_sum = np.int32(0)
        for ci in range(n_chunks):
            if bv_part[ci, si] > bd:
                bd = bv_part[ci, si]
                bt = bt_part[ci, si]
            if track_touch:
                touch_sum += touch_part[ci, si]
        if bt > 0:
            best_target[sid] = bt
        if track_touch:
            large_touch_hits[sid] = touch_sum
    return best_target


@njit(cache=True)
def _resolve_rag_remap_njit(is_small, counts, best_target, max_small, merge_skip, min_large_touch_hits, large_touch_hits):
    max_id = counts.shape[0] - 1
    remap = np.arange(max_id + 1, dtype=np.int32)
    merged = 0
    use_skip = merge_skip.shape[0] == max_id + 1
    use_touch = min_large_touch_hits > 0 and large_touch_hits.shape[0] == max_id + 1
    order = np.argsort(counts)
    for oi in range(order.shape[0]):
        sid = int(order[oi])
        if sid <= 0 or not is_small[sid] or counts[sid] <= 0:
            continue
        if remap[sid] != sid:
            continue
        if use_skip and merge_skip[sid]:
            continue
        if use_touch and large_touch_hits[sid] >= min_large_touch_hits:
            continue
        nb = int(best_target[sid])
        if nb <= 0 or nb == sid:
            continue
        root = nb
        while remap[root] != root:
            root = int(remap[root])
        if root == sid:
            continue
        cv_sid = counts[sid]
        cv_nb = counts[root]
        if cv_nb <= max_small and cv_sid <= max_small:
            if cv_sid < cv_nb:
                remap[sid] = root
                merged += 1
            elif cv_sid == cv_nb and sid > root:
                remap[sid] = root
                merged += 1
        else:
            remap[sid] = root
            merged += 1
    return remap, merged


@njit(parallel=True, cache=True)
def _apply_remap_to_indices(flat_labels, small_indices, remap):
    for i in prange(small_indices.shape[0]):
        idx = small_indices[i]
        lab = flat_labels[idx]
        dst = remap[lab]
        if dst != lab:
            flat_labels[idx] = dst


def merge_small_fragments_rag(labels, counts, max_small, chunk_z, merge_skip=None, min_large_touch_hits=0):
    """One-pass RAG merge: scan touching neighbors, relabel small voxels only."""
    labels = _ensure_contiguous(labels, np.int32)
    counts = _ensure_contiguous(counts, np.float64)
    max_id = int(counts.shape[0]) - 1
    max_small = int(max_small)
    chunk_z = max(16, int(chunk_z))
    min_large_touch_hits = max(0, int(min_large_touch_hits or 0))
    is_small = np.zeros(max_id + 1, dtype=np.bool_)
    is_small[1:] = (counts[1:] > 0) & (counts[1:] <= float(max_small))
    if not np.any(is_small):
        return 0

    skip_arr = np.zeros(max_id + 1, dtype=np.bool_)
    if merge_skip is not None and len(merge_skip) == max_id + 1:
        skip_arr = np.asarray(merge_skip, dtype=np.bool_)

    small_ids = np.flatnonzero(is_small).astype(np.int32, copy=False)
    label_to_compact = np.full(max_id + 1, -1, dtype=np.int32)
    label_to_compact[small_ids] = np.arange(small_ids.shape[0], dtype=np.int32)

    z_total = labels.shape[0]
    n_chunks = (z_total + chunk_z - 1) // chunk_z
    chunk_counts = np.zeros(n_chunks, dtype=np.int64)
    _rag_count_small_partials(labels, is_small, chunk_z, chunk_counts)
    core_offsets = np.zeros(n_chunks + 1, dtype=np.int64)
    for ci in range(n_chunks):
        core_offsets[ci + 1] = core_offsets[ci] + chunk_counts[ci]
    n_small_vox = int(core_offsets[n_chunks])
    if n_small_vox == 0:
        return 0
    core_out = np.empty(n_small_vox, dtype=np.int64)
    label_to_compact = _ensure_contiguous(label_to_compact, np.int32)
    small_ids = _ensure_contiguous(small_ids, np.int32)
    if min_large_touch_hits > 0:
        large_touch_hits = np.zeros(max_id + 1, dtype=np.int32)
        touch_max_small = max_small
    else:
        large_touch_hits = np.zeros(1, dtype=np.int32)
        touch_max_small = -1
    best_target = _rag_scan_partials(
        labels,
        is_small,
        counts,
        chunk_z,
        small_ids,
        label_to_compact,
        core_out,
        core_offsets,
        large_touch_hits,
        touch_max_small,
    )
    if min_large_touch_hits <= 0:
        large_touch_hits = np.zeros(max_id + 1, dtype=np.int32)
    remap, merged = _resolve_rag_remap_njit(
        is_small,
        counts,
        best_target,
        max_small,
        skip_arr,
        min_large_touch_hits,
        large_touch_hits,
    )
    if merged <= 0:
        return 0
    flat = labels.reshape(-1)
    _apply_remap_to_indices(flat, core_out, remap)
    return int(merged)


def warmup():
    """JIT-compile kernels on a tiny array (~1s on first production run otherwise)."""
    shape = (4, 8, 8)
    wide = np.random.randint(0, 8, size=shape, dtype=np.uint8)
    sqrt = np.random.randint(0, 4, size=shape, dtype=np.uint8)
    seed = np.random.randint(0, 3, size=shape, dtype=np.int32)
    build_voxel_seed_from_bitmasks(wide, sqrt, 3, 2, 2, 1)
    bounds = np.array([[0, 4, 0, 8, 0, 8]], dtype=np.int64)
    build_voxel_seed_cubes(wide, sqrt, 3, 2, 2, 1, bounds)
    fused_ladder_hits_cubes(seed, wide, sqrt, 3, 2, 2, bounds, np.array([0, 0, 0], dtype=np.int64))
    bitmasks_levels_overlap_chunk(seed, wide, sqrt, 3, 2, 0, 4, 2)
    bitmask_levels_overlap_chunk(seed, wide, 3, 0, 4, 2)
    labels = seed.copy()
    remap = np.arange(3, dtype=np.int32)
    remap[1] = 2
    sl = find_label_slices(labels, 2, None, 2)
    remap_merged_labels_by_core(labels, remap, [None, np.array([1], dtype=np.int64), np.array([2], dtype=np.int64)])
    accumulate_label_stats(labels, 2)
    accumulate_label_stats_fg_parallel(labels, 2, 2)
    nearest_touching_neighbors(
        labels,
        None,
        np.array([False, True, True], dtype=np.bool_),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 1.0], dtype=np.float64),
        np.array([0, 1, 2, 3], dtype=np.int64),
        2,
    )
    build_fragment_scan_indices(labels, np.array([False, True, True], dtype=np.bool_), 2, 2)
    count_fragment_merges(np.array([0, 1, 1], dtype=np.int64), 50, remap)
    compress_remap_inplace(np.arange(3, dtype=np.int32))
    apply_fragment_merge_stats_delta(
        np.array([0, 1, 0], dtype=np.int32),
        np.array([0.0, 1.0, 1.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )
    find_label_slices(labels, 2, None, 2)
    bincount_labels(labels, np.array([0], dtype=np.int64), 4, 3)
    fused_ladder_hits(seed, wide, sqrt, 3, 2, 2, 2)
    count_masked_above(seed.astype(np.float32), seed > 0, 0.5)
    rag_labels = np.array([[[0, 1], [1, 2]], [[0, 2], [2, 3]]], dtype=np.int32)
    rag_counts = np.array([0.0, 2.0, 2.0, 1.0, 0.0], dtype=np.float64)
    rag_skip = np.zeros(5, dtype=np.bool_)
    merge_small_fragments_rag(rag_labels, rag_counts, 2, 2, rag_skip, 0)
