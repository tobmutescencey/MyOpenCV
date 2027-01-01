#pragma once
#include <cstddef>
#include <cstdint>
#include <mycv/core/check.hpp>

namespace mycv::detail {
// 非持有视图。width 以 T 的元素数计。调用方保证覆盖前旧行已完成最后一次读取。
// 零行视图用于只借用当前输入的情形，此时不得访问槽位。
template <class T> class RowRing {
  public:
    RowRing(T *data, std::size_t elements, std::size_t width, int rows)
        : data_(data), width_(width), rows_(rows) {
        MYCV_ASSERT(width && rows >= 0 && (!rows || data) && std::size_t(rows) <= elements / width);
    }

    T *slot(std::int64_t logicalRow) const {
        MYCV_ASSERT(logicalRow >= 0 && rows_ > 0);
        return data_ + std::size_t(logicalRow % rows_) * width_;
    }

  private:
    T *data_;
    std::size_t width_;
    int rows_;
};
} // namespace mycv::detail
