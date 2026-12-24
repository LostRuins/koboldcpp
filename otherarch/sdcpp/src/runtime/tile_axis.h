#ifndef __SD_RUNTIME_TILE_AXIS_H__
#define __SD_RUNTIME_TILE_AXIS_H__

#include <vector>

struct TileSpan {
    int offset;
    int overlap_before;
    int overlap_after;
};

std::vector<TileSpan> sd_tiling_plan_axis(int dimension, int tile_size, float target_overlap, bool circular);

#if defined(__CUDACC__) || defined(SD_CUDA_VENDOR_HIP) || defined(SD_CUDA_VENDOR_MUSA)
__host__ __device__
#endif
    inline float sd_tile_weight(int i, int size, int before, int after) {
    float t = 1.f;
    if (i < before)
        t = float(i) / before;
    if (i >= size - after)
        t = float(size - i) / after;
    return t * t * t * (t * (6.f * t - 15.f) + 10.f);
}

#endif
