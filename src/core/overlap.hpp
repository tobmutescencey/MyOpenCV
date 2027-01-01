#pragma once
#include <functional>
#include <mycv/core/mat.hpp>

namespace mycv::detail {
// 同一分配中的行区间按地址递增。逐次跳过先结束的行，兼容不同步长和对角线。
template <class A, class B> inline bool pixelOverlap(const A &a, const B &b) {
    const std::less_equal<const uint8_t *> before;
    const size_t wa = size_t(a.cols) * elemSize(a.type);
    const size_t wb = size_t(b.cols) * elemSize(b.type);
    if (before(a.ptr(a.rows - 1) + wa, b.data) || before(b.ptr(b.rows - 1) + wb, a.data))
        return false;
    int i = 0, j = 0;
    while (i < a.rows && j < b.rows) {
        auto x = a.ptr(i);
        auto y = b.ptr(j);
        if (before(x + wa, y))
            ++i;
        else if (before(y + wb, x))
            ++j;
        else
            return true;
    }
    return false;
}

inline bool overlaps(const Mat &a, const Mat &b) {
    if (a.empty() || b.empty()) return false;
    // 借用视图可能指向另一个 Mat 的像素，不能只比较 owner。
    if (a.owner && b.owner && a.owner != b.owner) return false;
    return pixelOverlap(a, b);
}

// 交叠时快照，否则保留浅拷贝以延长输入存储的生命周期。
inline Mat readable(const Mat &src, const Mat &dst) {
    return overlaps(src, dst) ? src.clone() : src;
}
} // namespace mycv::detail
