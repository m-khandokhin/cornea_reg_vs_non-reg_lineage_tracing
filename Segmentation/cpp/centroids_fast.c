#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

// Batched centroid computation using integer accumulation for precision.
// v1.1 — int64 accumulation + double division for sub-pixel accuracy
EXPORT const char* cent_version() {
    return "centroids_fast v1.1";
}

EXPORT int compute_centroids(
    const int32_t* labels,
    int32_t Z, int32_t Y, int32_t X,
    int32_t max_label,
    float* out_z,
    float* out_y,
    float* out_x,
    int64_t* out_count
) {
    int64_t plane = (int64_t)Y * X;
    
    // Integer accumulators for exact sums
    int64_t* sum_z = (int64_t*)calloc((size_t)(max_label + 1), sizeof(int64_t));
    int64_t* sum_y = (int64_t*)calloc((size_t)(max_label + 1), sizeof(int64_t));
    int64_t* sum_x = (int64_t*)calloc((size_t)(max_label + 1), sizeof(int64_t));
    if (!sum_z || !sum_y || !sum_x) {
        free(sum_z); free(sum_y); free(sum_x);
        return 0;
    }
    memset(out_count, 0, (size_t)(max_label + 1) * sizeof(int64_t));
    
    volatile int alloc_ok = 1;
    
    #pragma omp parallel
    {
        int64_t* lz = (int64_t*)calloc((size_t)(max_label + 1), sizeof(int64_t));
        int64_t* ly = (int64_t*)calloc((size_t)(max_label + 1), sizeof(int64_t));
        int64_t* lx = (int64_t*)calloc((size_t)(max_label + 1), sizeof(int64_t));
        int64_t* lc = (int64_t*)calloc((size_t)(max_label + 1), sizeof(int64_t));
        
        if (!lz || !ly || !lx || !lc) {
            #pragma omp atomic write
            alloc_ok = 0;
        }
        
        #pragma omp barrier
        
        #pragma omp for schedule(dynamic)
        for (int32_t z = 0; z < Z; z++) {
            if (!alloc_ok) continue;
            int64_t z_off = (int64_t)z * plane;
            for (int32_t y = 0; y < Y; y++) {
                int64_t row_off = z_off + (int64_t)y * X;
                for (int32_t x = 0; x < X; x++) {
                    int32_t l = labels[row_off + x];
                    if (l > 0 && l <= max_label) {
                        lz[l] += z;
                        ly[l] += y;
                        lx[l] += x;
                        lc[l]++;
                    }
                }
            }
        }
        
        if (alloc_ok) {
            #pragma omp critical
            {
                for (int32_t i = 1; i <= max_label; i++) {
                    sum_z[i] += lz[i];
                    sum_y[i] += ly[i];
                    sum_x[i] += lx[i];
                    out_count[i] += lc[i];
                }
            }
        }
        
        free(lz); free(ly); free(lx); free(lc);
    }
    
    if (!alloc_ok) { free(sum_z); free(sum_y); free(sum_x); return 0; }
    
    // Double-precision division for sub-pixel accuracy
    for (int32_t i = 1; i <= max_label; i++) {
        if (out_count[i] > 0) {
            double inv = 1.0 / (double)out_count[i];
            out_z[i] = (float)((double)sum_z[i] * inv);
            out_y[i] = (float)((double)sum_y[i] * inv);
            out_x[i] = (float)((double)sum_x[i] * inv);
        }
    }
    
    free(sum_z); free(sum_y); free(sum_x);
    return max_label;
}
