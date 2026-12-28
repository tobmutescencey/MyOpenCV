#pragma once
#include <algorithm>
#include <mycv/imgproc/filter.hpp>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace mycv::detail {
template <class F> inline void parallelRows(const Mat &dst, F run) {
#ifdef _OPENMP
    if (size_t(dst.rows) * dst.cols >= 524288 && omp_get_max_threads() > 1) {
        const int threads = std::min(4, omp_get_max_threads());
#pragma omp parallel for num_threads(threads)
        for (int y = 0; y < dst.rows; ++y)
            run(y);
        return;
    }
#endif
    for (int y = 0; y < dst.rows; ++y)
        run(y);
}
// 共享底层存储时先快照，包括偏移不同的交叠 ROI。
inline Mat readable(const Mat &src, const Mat &dst) {
    return src.data && src.owner == dst.owner ? src.clone() : src;
}

inline void gradientRow(const Mat &src, int y, int16_t *ox, int16_t *oy, BorderType border) {
    const int W = src.cols;
    auto rm = src.ptr(borderInterpolate(y - 1, src.rows, border));
    auto r0 = src.ptr(y);
    auto rp = src.ptr(borderInterpolate(y + 1, src.rows, border));
    auto pixel = [&](int x, int xm, int xp) {
        ox[x] = -rm[xm] + rm[xp] - 2 * r0[xm] + 2 * r0[xp] - rp[xm] + rp[xp];
        oy[x] = -rm[xm] - 2 * rm[x] - rm[xp] + rp[xm] + 2 * rp[x] + rp[xp];
    };
    pixel(0, borderInterpolate(-1, W, border), borderInterpolate(1, W, border));
#ifdef _OPENMP
#pragma omp simd
#endif
    for (int x = 1; x < W - 1; ++x)
        pixel(x, x - 1, x + 1);
    if (W > 1) pixel(W - 1, W - 2, borderInterpolate(W, W, border));
}
} // namespace mycv::detail
