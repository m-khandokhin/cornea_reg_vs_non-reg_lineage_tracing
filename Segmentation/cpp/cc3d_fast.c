#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

// 2D CC (4-conn) + 3D merge via pre-collected FG indices
// v5.2: FG positions collected DURING per-slice CC (zero-cost), merge only FG voxels
EXPORT const char* version() {
    return "cc3d_fast v5.2 (zero-cost fg)";
}

// Per-slice 2D CC with optional FG index collection
// fg_out: if non-null, collect flat indices of FG voxels (local to slice)
// fg_cap: max entries in fg_out; returns actual count via *fg_count
// fg_count: set to number of FG voxels found (may exceed fg_cap)
static int process_slice(const uint8_t* mask, int32_t* labels, int32_t z,
                         int32_t Y, int32_t X, int64_t slice_size,
                         int32_t* comp, int32_t* eq, int32_t eq_cap,
                         int32_t* fg_out, int32_t fg_cap, int32_t* fg_count) {
    int64_t z_off = (int64_t)z * slice_size;
    int64_t plane = (int64_t)Y * X;

    memset(comp, 0, (size_t)plane * sizeof(int32_t));
    memset(eq, 0, (size_t)eq_cap * sizeof(int32_t));
    int32_t next = 1;
    int32_t fg_idx = 0;

    for (int32_t y = 0; y < Y; y++) {
        for (int32_t x = 0; x < X; x++) {
            int64_t idx = z_off + (int64_t)y * X + x;
            if (!mask[idx]) continue;

            // Record FG position (0-cost since we're already iterating)
            int32_t flat = (int32_t)((int64_t)y * X + x);
            if (fg_out && fg_idx < fg_cap) fg_out[fg_idx] = flat;
            fg_idx++;

            int32_t l = (x > 0 && mask[idx - 1]) ? comp[y * X + x - 1] : 0;
            int32_t u = (y > 0 && mask[idx - X]) ? comp[(y - 1) * X + x] : 0;
            int32_t min_l = l ? l : u;
            if (u && (!min_l || u < min_l)) min_l = u;

            if (!min_l) {
                comp[y * X + x] = next;
                if (next >= eq_cap) return -1;
                eq[next] = next;
                next++;
            } else {
                comp[y * X + x] = min_l;
                if (l && l != min_l) eq[l] = min_l;
                if (u && u != min_l) eq[u] = min_l;
            }
        }
    }

    if (fg_count) *fg_count = fg_idx;
    if (next <= 1) return 0;

    for (int32_t i = 1; i < next; i++) {
        int32_t r = i;
        while (eq[r] != r) { eq[r] = eq[eq[r]]; r = eq[r]; }
        eq[i] = r;
    }

    int32_t* lut = (int32_t*)calloc((size_t)next, sizeof(int32_t));
    if (!lut) return -1;
    int32_t n = 0;
    for (int32_t i = 1; i < next; i++)
        if (!lut[eq[i]]) lut[eq[i]] = ++n;

    int64_t row_off = z_off;
    for (int32_t y = 0; y < Y; y++) {
        int32_t* row = labels + row_off;
        for (int32_t x = 0; x < X; x++) {
            int32_t c = comp[y * X + x];
            if (c > 0) row[x] = lut[eq[c]];
        }
        row_off += X;
    }
    free(lut);
    return n;
}

EXPORT int32_t* label_2d_merge(const uint8_t* mask, int32_t Z, int32_t Y, int32_t X) {
    int64_t total_voxels = (int64_t)Z * Y * X;
    int64_t slice_size = (int64_t)Y * X;
    int64_t plane = (int64_t)Y * X;

    int32_t* labels = (int32_t*)calloc((size_t)total_voxels, sizeof(int32_t));
    if (!labels) return NULL;

    int32_t* slice_counts = (int32_t*)calloc((size_t)Z, sizeof(int32_t));
    if (!slice_counts) { free(labels); return NULL; }

    // Per-slice FG index arrays (pre-allocated, worst case = whole slice is FG)
    int32_t** fg_lists = (int32_t**)calloc((size_t)Z, sizeof(int32_t*));
    int32_t* fg_counts = (int32_t*)calloc((size_t)Z, sizeof(int32_t));
    if (!fg_lists || !fg_counts) {
        free(labels); free(slice_counts); free(fg_lists); free(fg_counts);
        return NULL;
    }

    int32_t eq_cap = (int32_t)(plane / 2 + 2);
    int32_t fg_cap = (int32_t)slice_size;  // worst case: full slice is FG

    // Step 1: 2D CC per slice with FG collection — OpenMP parallel
    #pragma omp parallel
    {
        int32_t* comp = (int32_t*)malloc((size_t)plane * sizeof(int32_t));
        int32_t* eq = (int32_t*)malloc((size_t)eq_cap * sizeof(int32_t));

        #pragma omp for schedule(dynamic)
        for (int32_t z = 0; z < Z; z++) {
            if (!comp || !eq) { slice_counts[z] = 0; continue; }

            // Allocate FG buffer for this slice (worst case)
            int32_t* fg_buf = (int32_t*)malloc((size_t)fg_cap * sizeof(int32_t));
            if (!fg_buf) { slice_counts[z] = 0; continue; }

            int32_t fg_n = 0;
            int32_t n = process_slice(mask, labels, z, Y, X, slice_size,
                                      comp, eq, eq_cap,
                                      fg_buf, fg_cap, &fg_n);
            slice_counts[z] = n > 0 ? n : 0;
            fg_lists[z] = fg_buf;
            fg_counts[z] = fg_n;
        }
        free(comp);
        free(eq);
    }

    // Apply per-slice offset (local → global IDs)
    int32_t total_max = 0;
    for (int32_t z = 0; z < Z; z++) {
        int32_t n = slice_counts[z];
        if (n > 0) {
            int64_t z_off = (int64_t)z * slice_size;
            for (int64_t i = 0; i < slice_size; i++)
                if (labels[z_off + i] > 0) labels[z_off + i] += total_max;
            total_max += n;
        }
    }
    free(slice_counts);
    if (total_max == 0) {
        for (int32_t z = 0; z < Z; z++) free(fg_lists[z]);
        free(fg_lists); free(fg_counts);
        return labels;
    }

    // Step 2: Merge using pre-collected FG lists (no full-slice scans)
    int32_t* parent = (int32_t*)malloc(((size_t)total_max + 1) * sizeof(int32_t));
    if (!parent) {
        for (int32_t z = 0; z < Z; z++) free(fg_lists[z]);
        free(fg_lists); free(fg_counts);
        return labels;
    }
    for (int32_t i = 0; i <= total_max; i++) parent[i] = i;

    for (int32_t z = 0; z < Z - 1; z++) {
        if (fg_counts[z] == 0) continue;  // no FG in current slice

        int64_t z1_off = (int64_t)(z + 1) * slice_size;
        int32_t* fg = fg_lists[z];
        int32_t fg_n = fg_counts[z];

        for (int32_t j = 0; j < fg_n; j++) {
            int64_t pos = fg[j];
            if (mask[z1_off + pos]) {
                int32_t a = labels[(int64_t)z * slice_size + pos];
                int32_t b = labels[z1_off + pos];
                if (a > 0 && b > 0) {
                    int32_t pa = a;
                    while (parent[pa] != pa) { parent[pa] = parent[parent[pa]]; pa = parent[pa]; }
                    int32_t pb = b;
                    while (parent[pb] != pb) { parent[pb] = parent[parent[pb]]; pb = parent[pb]; }
                    if (pa != pb) {
                        if (pa < pb) parent[pb] = pa;
                        else parent[pa] = pb;
                    }
                }
            }
        }
    }

    // Cleanup
    for (int32_t z = 0; z < Z; z++) free(fg_lists[z]);
    free(fg_lists); free(fg_counts);

    // Step 3: Relabel
    int32_t* mapping = (int32_t*)calloc(((size_t)total_max + 1), sizeof(int32_t));
    if (!mapping) { free(parent); return labels; }
    int32_t new_id = 1;
    for (int32_t i = 1; i <= total_max; i++) {
        int32_t r = i;
        while (parent[r] != r) { parent[r] = parent[parent[r]]; r = parent[r]; }
        parent[i] = r;
        if (!mapping[r]) mapping[r] = new_id++;
    }
    for (int64_t i = 0; i < total_voxels; i++) {
        int32_t l = labels[i];
        if (l > 0) labels[i] = mapping[parent[l]];
    }
    free(mapping);
    free(parent);
    return labels;
}

EXPORT void free_labels(int32_t* ptr) { free(ptr); }
