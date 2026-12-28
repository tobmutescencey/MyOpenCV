#include <mycv/core/arithm.hpp>
#include <mycv/core/check.hpp>

#include "depth.hpp"
#include <type_traits>

namespace mycv {
namespace {
template <class T> void addImpl(const Mat &a, const Mat &b, Mat &dst) {
    const size_t width = size_t(a.cols) * channels(a.type); // 每行参与加法的标量数
    // 每行重新取指针，兼容带步长的 ROI。
    for (int y = 0; y < a.rows; ++y) {
        const auto *pa = a.ptr<T>(y);
        const auto *pb = b.ptr<T>(y);
        auto *out = dst.ptr<T>(y);
        for (size_t x = 0; x < width; ++x) {
            if constexpr (std::is_floating_point_v<T>) {
                out[x] = pa[x] + pb[x];
            } else if constexpr (std::is_same_v<T, int32_t>) {
                // 32S 加法回绕。先用 64 位求和，避免有符号溢出。
                int64_t sum = int64_t(pa[x]) + pb[x];
                constexpr int64_t range = int64_t{1} << 32;
                if (sum > INT32_MAX) sum -= range;
                if (sum < INT32_MIN) sum += range;
                out[x] = static_cast<T>(sum);
            } else {
                out[x] = saturate_cast<T>(int32_t(pa[x]) + pb[x]);
            }
        }
    }
}
} // namespace

void add(const Mat &src1, const Mat &src2, Mat &dst) {
    MYCV_ASSERT(!src1.empty() && !src2.empty());
    MYCV_ASSERT(src1.rows == src2.rows && src1.cols == src2.cols);
    MYCV_ASSERT(src1.type == src2.type);

    // 不同视图可能部分重叠，先保存输入，避免覆盖尚未读取的像素。
    const Mat a = src1.owner == dst.owner && &src1 != &dst ? src1.clone() : src1;
    const Mat b = src2.owner == dst.owner && &src2 != &dst ? src2.clone() : src2;
    dst.create(a.rows, a.cols, a.type);

    detail::dispatch(depthOf(a.type), [&](auto sample) { addImpl<decltype(sample)>(a, b, dst); });
}

Mat add(const Mat &src1, const Mat &src2) {
    Mat dst;
    add(src1, src2, dst);
    return dst;
}

} // namespace mycv
