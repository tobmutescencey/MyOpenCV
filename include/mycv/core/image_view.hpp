#pragma once
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/core/mat.hpp>
#include <type_traits>

namespace mycv {
// 非持有、固定布局的像素视图。调用方须保持底层存储有效，包括所有派生 ROI。
template <class Byte> class BasicImageView {
    static_assert(std::is_same_v<Byte, uint8_t> || std::is_same_v<Byte, const uint8_t>);
    using Matrix = std::conditional_t<std::is_const_v<Byte>, const Mat, Mat>;
    using Buffer = std::conditional_t<std::is_const_v<Byte>, const void, void>;

    BasicImageView(int r, int c, int t, Byte *pixels, size_t stride)
        : rows(r), cols(c), type(t), step(stride), data(pixels) {}

  public:
    const int rows, cols, type;
    const size_t step;
    Byte *const data;

    static BasicImageView wrap(int r, int c, int t, Buffer *buffer, size_t capacity,
                               size_t stride = 0) {
        MYCV_ASSERT(buffer && r > 0 && c > 0 && t >= 0 && elemSize1(t));
        const size_t unit = elemSize1(t);
        MYCV_ASSERT(capacity / unit / channels(t) >= size_t(c));
        const size_t width = size_t(c) * elemSize(t);
        if (!stride) stride = width;
        // 最后一行无需尾部填充。用除法检查跨度，避免乘法溢出。
        MYCV_ASSERT(stride >= width && (capacity - width) / stride >= size_t(r - 1));
        MYCV_ASSERT(reinterpret_cast<std::uintptr_t>(buffer) % unit == 0 && stride % unit == 0);
        return {r, c, t, static_cast<Byte *>(buffer), stride};
    }

    // 仅借用已有 Mat 的有效像素，不复制 owner。拒绝直接借用临时矩阵。
    explicit BasicImageView(Matrix &m)
        : BasicImageView(
              wrap(m.rows, m.cols, m.type, m.data, std::numeric_limits<size_t>::max(), m.step)) {
        MYCV_ASSERT(m.step == step);
    }
    BasicImageView(Matrix &&) = delete;

    template <class Other, std::enable_if_t<std::is_convertible_v<Other *, Byte *>, int> = 0>
    BasicImageView(const BasicImageView<Other> &v)
        : BasicImageView(v.rows, v.cols, v.type, v.data, v.step) {}

    size_t rowBytes() const noexcept { return size_t(cols) * elemSize(type); }
    size_t spanBytes() const noexcept { return size_t(rows - 1) * step + rowBytes(); }
    bool isContinuous() const noexcept { return rows == 1 || step == rowBytes(); }

    Byte *ptr(int y) const {
        MYCV_ASSERT(y >= 0 && y < rows);
        return data + size_t(y) * step;
    }

    BasicImageView roi(Rect r) const {
        MYCV_ASSERT(r.x >= 0 && r.y >= 0 && r.width > 0 && r.height > 0);
        MYCV_ASSERT(r.width <= cols - r.x && r.height <= rows - r.y);
        return {r.height, r.width, type, ptr(r.y) + size_t(r.x) * elemSize(type), step};
    }
};

using ImageView = BasicImageView<uint8_t>;
using ConstImageView = BasicImageView<const uint8_t>;
} // namespace mycv
