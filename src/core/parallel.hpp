#pragma once
#include <algorithm>
#include <mycv/core/mat.hpp>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace mycv::detail {
template <class Image, class F> inline void parallelRows(const Image &dst, F run) {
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
} // namespace mycv::detail
