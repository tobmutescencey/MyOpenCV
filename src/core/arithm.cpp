#include <mycv/core/arithm.hpp>
#include <mycv/core/check.hpp>

#include "depth.hpp"
#include <algorithm>
#include <functional>
#include <limits>
#include <type_traits>

namespace mycv {
namespace {
template <class T, class Op> T applyScalar(T a, T b, Op op) {
    if constexpr (std::is_floating_point_v<T>) {
        return op(a, b);
    } else if constexpr (std::is_same_v<T, int32_t>) {
        // 无符号运算按 2^32 回绕，再将高半区映射到有符号负数。
        const uint32_t bits = op(uint32_t(a), uint32_t(b));
        const int64_t value = bits > INT32_MAX ? int64_t(bits) - (int64_t{1} << 32) : bits;
        return static_cast<T>(value);
    } else {
        // 16U 的乘积可能超过 INT32_MAX，先扩宽两个操作数再计算。
        const int64_t value = op(int64_t(a), int64_t(b));
        using Limits = std::numeric_limits<T>;
        return static_cast<T>(std::clamp<int64_t>(value, Limits::lowest(), Limits::max()));
    }
}

template <class T, class Op> void binaryImpl(const Mat &a, const Mat &b, Mat &dst, Op op) {
    const size_t width = size_t(a.cols) * channels(a.type);
    // 每行重新取指针，兼容带步长的 ROI。
    for (int y = 0; y < a.rows; ++y) {
        const auto *pa = a.ptr<T>(y);
        const auto *pb = b.ptr<T>(y);
        auto *out = dst.ptr<T>(y);
        for (size_t x = 0; x < width; ++x)
            out[x] = applyScalar(pa[x], pb[x], op);
    }
}

template <class Op> void binaryOp(const Mat &src1, const Mat &src2, Mat &dst, Op op) {
    MYCV_ASSERT(!src1.empty() && !src2.empty());
    MYCV_ASSERT(src1.rows == src2.rows && src1.cols == src2.cols);
    MYCV_ASSERT(src1.type == src2.type);

    // 不同视图可能部分重叠，先保存输入，避免覆盖尚未读取的像素。
    const Mat a = src1.owner == dst.owner && &src1 != &dst ? src1.clone() : src1;
    const Mat b = src2.owner == dst.owner && &src2 != &dst ? src2.clone() : src2;
    dst.create(a.rows, a.cols, a.type);

    detail::dispatch(depthOf(a.type), [&](auto sample) {
        binaryImpl<decltype(sample)>(a, b, dst, op);
    });
}
} // namespace

void add(const Mat &src1, const Mat &src2, Mat &dst) {
    binaryOp(src1, src2, dst, std::plus<>{});
}

Mat add(const Mat &src1, const Mat &src2) {
    Mat dst;
    add(src1, src2, dst);
    return dst;
}

void subtract(const Mat &src1, const Mat &src2, Mat &dst) {
    binaryOp(src1, src2, dst, std::minus<>{});
}

Mat subtract(const Mat &src1, const Mat &src2) {
    Mat dst;
    subtract(src1, src2, dst);
    return dst;
}

void multiply(const Mat &src1, const Mat &src2, Mat &dst) {
    binaryOp(src1, src2, dst, std::multiplies<>{});
}

Mat multiply(const Mat &src1, const Mat &src2) {
    Mat dst;
    multiply(src1, src2, dst);
    return dst;
}

} // namespace mycv
