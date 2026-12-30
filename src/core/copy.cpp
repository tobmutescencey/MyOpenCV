#include "overlap.hpp"
#include "depth.hpp"
#include <algorithm>
#include <cstring>
#include <mycv/core/check.hpp>
#include <mycv/core/mat.hpp>

namespace mycv {
namespace {
// 单通道掩膜选择像素，同通道掩膜逐通道选择。
Mat checkedMask(const Mat &src, const Mat &mask, const Mat &dst) {
    if (mask.empty()) return {};
    MYCV_ASSERT(mask.rows == src.rows && mask.cols == src.cols);
    MYCV_ASSERT(depthOf(mask.type) == DEPTH_8U);
    MYCV_ASSERT(channels(mask.type) == 1 || channels(mask.type) == channels(src.type));
    return detail::readable(mask, dst);
}
} // namespace

Mat &Mat::setTo(Scalar value, const Mat &mask) {
    if (empty()) return *this;
    const Mat m = checkedMask(*this, mask, *this);
    const int cn = channels(type);
    MYCV_ASSERT(cn <= 4 || (value[0] == value[1] && value[0] == value[2] && value[0] == value[3]));
    detail::dispatch(depthOf(type), [&](auto sample) {
        using T = decltype(sample);
        T pixel[4];
        for (int k = 0; k < 4; ++k)
            pixel[k] = saturate_cast<T>(value[k]);
        const size_t width = size_t(cols) * cn;
        for (int y = 0; y < rows; ++y) {
            T *out = ptr<T>(y);
            const auto *sel = m.empty() ? nullptr : m.ptr(y);
            if (cn == 1 && !sel) {
                std::fill_n(out, width, pixel[0]);
                continue;
            }
            for (size_t i = 0; i < width; ++i) {
                if (!sel || sel[channels(m.type) == 1 ? i / cn : i])
                    out[i] = pixel[cn > 4 ? 0 : i % cn];
            }
        }
    });
    return *this;
}

void Mat::copyTo(Mat &dst, const Mat &mask) const {
    if (empty()) return dst.release();
    const Mat m = checkedMask(*this, mask, dst);
    if (this == &dst) return;
    if (detail::overlaps(*this, dst)) return clone().copyTo(dst, m);
    const bool reuse = dst.data && dst.rows == rows && dst.cols == cols && dst.type == type;
    dst.create(rows, cols, type);
    const size_t bytes = size_t(cols) * elemSize(type);
    const size_t units = size_t(cols) * channels(m.type);
    const size_t unit = bytes / units;
    for (int y = 0; y < rows; ++y) {
        auto *out = dst.ptr(y);
        auto *in = ptr(y);
        if (m.empty()) {
            std::memcpy(out, in, bytes);
            continue;
        }
        if (!reuse) std::memset(out, 0, bytes);
        auto *sel = m.ptr(y);
        for (size_t i = 0; i < units; ++i)
            if (sel[i]) std::memcpy(out + i * unit, in + i * unit, unit);
    }
}

Mat Mat::eye(int r, int c, int t) {
    Mat out = zeros(r, c, t);
    out.diag().setTo(1);
    return out;
}
} // namespace mycv
