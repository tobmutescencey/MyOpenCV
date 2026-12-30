#pragma once
#include <mycv/core/mat.hpp>

namespace mycv::detail {
// 同一分配中的行区间按地址递增。逐次跳过先结束的行，兼容不同步长和对角线。
inline bool overlaps(const Mat &a, const Mat &b) {
    if (a.empty() || b.empty() || a.owner != b.owner) return false;
    const size_t wa = size_t(a.cols) * elemSize(a.type);
    const size_t wb = size_t(b.cols) * elemSize(b.type);
    int i = 0, j = 0;
    while (i < a.rows && j < b.rows) {
        auto x = a.ptr(i), y = b.ptr(j);
        if (x + wa <= y)
            ++i;
        else if (y + wb <= x)
            ++j;
        else
            return true;
    }
    return false;
}

// 交叠时快照，否则保留浅拷贝以延长输入存储的生命周期。
inline Mat readable(const Mat &src, const Mat &dst) {
    return overlaps(src, dst) ? src.clone() : src;
}
} // namespace mycv::detail
