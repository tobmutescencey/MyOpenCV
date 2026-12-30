#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstring>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/core/mat.hpp>
#include <mycv/core/memory.hpp>
#include <mycv/core/types.hpp>
#include <utility>

namespace mycv {
Mat::Mat(Mat &&other) noexcept { *this = std::move(other); }

Mat &Mat::operator=(Mat &&other) noexcept {
    if (this != &other) {
        rows = other.rows;
        cols = other.cols;
        type = other.type;
        step = other.step;
        data = other.data;
        owner = std::move(other.owner);
        other.release();
    }
    return *this;
}

Mat Mat::wrap(int r, int c, int t, void *buffer, size_t capacity, size_t stride) {
    MYCV_ASSERT(buffer && r > 0 && c > 0 && t >= 0 && elemSize1(t));
    const size_t unit = elemSize1(t);
    MYCV_ASSERT(capacity / unit / channels(t) >= size_t(c));
    const size_t width = size_t(c) * elemSize(t);
    if (!stride) stride = width;
    // 最后一行无需尾部填充。用除法检查跨度，避免乘法溢出。
    MYCV_ASSERT(stride >= width && (capacity - width) / stride >= size_t(r - 1));
    MYCV_ASSERT(reinterpret_cast<std::uintptr_t>(buffer) % unit == 0 && stride % unit == 0);
    Mat view;
    view.rows = r;
    view.cols = c;
    view.type = t;
    view.step = stride;
    view.data = static_cast<uint8_t *>(buffer);
    return view;
}

void Mat::create(int r, int c, int t) {
    MYCV_ASSERT(r > 0 && c > 0);
    MYCV_ASSERT(t >= 0 && elemSize(t) > 0);

    if (data && rows == r && cols == c && type == t) return;

    const size_t es = elemSize(t);
    MYCV_ASSERT(es <= std::numeric_limits<size_t>::max() / r / c);
    const size_t bytes = static_cast<size_t>(r) * static_cast<size_t>(c) * es;

    owner = makeBuffer(bytes);
    data = owner.get();
    rows = r;
    cols = c;
    type = t;
    step = static_cast<size_t>(c) * es;
}
uint8_t *Mat::ptr(int r) {
    MYCV_ASSERT(data != nullptr);
    MYCV_ASSERT(r >= 0 && r < rows);
    return data + static_cast<std::size_t>(r) * step;
}

const uint8_t *Mat::ptr(int r) const {
    MYCV_ASSERT(data != nullptr);
    MYCV_ASSERT(r >= 0 && r < rows);
    return data + static_cast<std::size_t>(r) * step;
}

Mat Mat::clone() const {
    MYCV_ASSERT(!empty());
    Mat out;
    out.create(rows, cols, type);

    const size_t rowBytes = static_cast<size_t>(cols) * elemSize(type);
    for (int i = 0; i < rows; ++i) {
        memcpy(out.ptr(i), ptr(i), rowBytes);
    }

    return out;
}

Mat Mat::roi(const Rect &r) const {
    MYCV_ASSERT(!empty());
    MYCV_ASSERT(r.x >= 0 && r.y >= 0 && r.width > 0 && r.height > 0);
    MYCV_ASSERT(r.width <= cols - r.x && r.height <= rows - r.y);

    Mat out;
    out.rows = r.height;
    out.cols = r.width;
    out.type = type;
    out.step = step;
    out.owner = owner;
    out.data = data + static_cast<size_t>(r.y) * step + static_cast<size_t>(r.x) * elemSize(type);
    return out;
}

Mat Mat::rowRange(int begin, int end) const {
    MYCV_ASSERT(begin >= 0 && begin < end && end <= rows);
    return roi({0, begin, cols, end - begin});
}

Mat Mat::colRange(int begin, int end) const {
    MYCV_ASSERT(begin >= 0 && begin < end && end <= cols);
    return roi({begin, 0, end - begin, rows});
}

Mat Mat::diag(int offset) const {
    MYCV_ASSERT(!empty() && offset > -rows && offset < cols);
    const int x = std::max(0, offset), y = std::max(0, -offset);
    Mat out = roi({x, y, 1, std::min(rows - y, cols - x)});
    if (out.rows > 1) out.step += elemSize(type);
    return out;
}

Mat Mat::reshape(int cn, int newRows) const {
    MYCV_ASSERT(!empty());
    if (!cn) cn = channels(type);
    if (!newRows) newRows = rows;
    MYCV_ASSERT(cn > 0 && cn <= (INT_MAX >> 3) + 1 && newRows > 0);
    const size_t total = size_t(rows) * cols * channels(type);
    MYCV_ASSERT(total % newRows == 0);
    const size_t width = total / newRows;
    MYCV_ASSERT(width % cn == 0 && width / cn <= INT_MAX);
    Mat out = *this;
    if (newRows != rows) {
        MYCV_ASSERT(isContinuous());
        out.step = width * elemSize1(type);
    }
    out.rows = newRows;
    out.cols = int(width / cn);
    out.type = makeType(depthOf(type), cn);
    return out;
}

void Mat::release() {
    owner.reset();
    data = nullptr;
    rows = 0;
    cols = 0;
    type = 0;
    step = 0;
}

} // namespace mycv