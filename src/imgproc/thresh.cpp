#include "detail.hpp"
#include "mycv/core/check.hpp"
#include "mycv/core/types.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mycv/core/mat.hpp>
#include <mycv/imgproc/thresh.hpp>

#include <stdexcept>
namespace mycv {
Mat threshold(const Mat &src, double thresh, double maxval, int type) {
    Mat dst;
    threshold(src, dst, thresh, maxval, type);
    return dst;
}

void threshold(const Mat &input, Mat &dst, double thresh, double maxval, int type) {
    const Mat src = detail::readable(input, dst);

    MYCV_ASSERT(!src.empty());
    MYCV_ASSERT(depthOf(src.type) == DEPTH_8U);

    if (type < THRESH_BINARY || type > THRESH_TOZERO_INV) {
        throw std::runtime_error("threshold: 未知或未实现的type");
    }

    MYCV_ASSERT(std::isfinite(thresh) && std::isfinite(maxval));
    const int t = saturate_cast<int>(std::floor(thresh));
    const uint8_t mv = saturate_cast<uint8_t>(maxval);
    dst.create(src.rows, src.cols, src.type);
    const size_t n = size_t(src.cols) * channels(src.type);
    auto apply = [&](auto op) {
        detail::parallelRows(dst, [&, op, n](int y) {
            auto in = src.ptr(y);
            auto out = dst.ptr(y);
#ifdef _OPENMP
#pragma omp simd
#endif
            for (size_t x = 0; x < n; ++x)
                out[x] = op(in[x]);
        });
    };
    const uint8_t cap = saturate_cast<uint8_t>(t);
    if (t < 0) {
        if (type == THRESH_TOZERO)
            apply([](uint8_t v) -> uint8_t { return v; });
        else
            apply([=](uint8_t) { return type == THRESH_BINARY ? mv : 0; });
        return;
    }
    switch (type) {
    case THRESH_BINARY:
        apply([=](uint8_t v) -> uint8_t { return v > cap ? mv : 0; });
        break;
    case THRESH_BINARY_INV:
        apply([=](uint8_t v) -> uint8_t { return v > cap ? 0 : mv; });
        break;
    case THRESH_TRUNC:
        apply([=](uint8_t v) -> uint8_t { return v > cap ? cap : v; });
        break;
    case THRESH_TOZERO:
        apply([=](uint8_t v) -> uint8_t { return v > cap ? v : 0; });
        break;
    case THRESH_TOZERO_INV:
        apply([=](uint8_t v) -> uint8_t { return v > cap ? 0 : v; });
        break;
    }
}
} // namespace mycv