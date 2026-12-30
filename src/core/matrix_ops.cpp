#include "overlap.hpp"
#include <climits>
#include <cstring>
#include <mycv/core/check.hpp>
#include <mycv/core/matrix_ops.hpp>

namespace mycv {
void transpose(const Mat &src, Mat &dst) {
    MYCV_ASSERT(!src.empty());
    if (detail::overlaps(src, dst)) return transpose(src.clone(), dst);
    dst.create(src.cols, src.rows, src.type);
    const size_t es = elemSize(src.type);
    for (int y = 0; y < src.rows; ++y) {
        const auto *row = src.ptr(y);
        for (int x = 0; x < src.cols; ++x)
            std::memcpy(dst.ptr(x) + y * es, row + x * es, es);
    }
}

Mat transpose(const Mat &src) {
    Mat dst;
    transpose(src, dst);
    return dst;
}
Mat Mat::t() const { return transpose(*this); }

namespace {
void concat(std::vector<Mat> inputs, Mat &dst, bool horizontal) {
    MYCV_ASSERT(!inputs.empty());
    const Mat &first = inputs.front();
    int length = 0;
    for (Mat &m : inputs) {
        MYCV_ASSERT(!m.empty() && m.type == first.type);
        MYCV_ASSERT(horizontal ? m.rows == first.rows : m.cols == first.cols);
        const int n = horizontal ? m.cols : m.rows;
        MYCV_ASSERT(n <= INT_MAX - length);
        length += n;
        if (detail::overlaps(m, dst)) m = m.clone();
    }
    dst.create(horizontal ? first.rows : length, horizontal ? length : first.cols, first.type);
    int x = 0, y = 0;
    for (const Mat &m : inputs) {
        Mat tile = dst.roi({x, y, m.cols, m.rows});
        m.copyTo(tile);
        if (horizontal)
            x += m.cols;
        else
            y += m.rows;
    }
}
} // namespace

void hconcat(const std::vector<Mat> &src, Mat &dst) { concat(src, dst, true); }
void vconcat(const std::vector<Mat> &src, Mat &dst) { concat(src, dst, false); }
void hconcat(const Mat &a, const Mat &b, Mat &dst) { concat({a, b}, dst, true); }
void vconcat(const Mat &a, const Mat &b, Mat &dst) { concat({a, b}, dst, false); }

Mat hconcat(const Mat &a, const Mat &b) {
    Mat dst;
    hconcat(a, b, dst);
    return dst;
}
Mat vconcat(const Mat &a, const Mat &b) {
    Mat dst;
    vconcat(a, b, dst);
    return dst;
}

void repeat(const Mat &src, int ny, int nx, Mat &dst) {
    MYCV_ASSERT(!src.empty() && ny > 0 && nx > 0);
    MYCV_ASSERT(ny <= INT_MAX / src.rows && nx <= INT_MAX / src.cols);
    if (detail::overlaps(src, dst)) return repeat(src.clone(), ny, nx, dst);
    dst.create(src.rows * ny, src.cols * nx, src.type);
    const size_t bytes = size_t(src.cols) * elemSize(src.type);
    for (int y = 0; y < dst.rows; ++y) {
        auto *out = dst.ptr(y);
        const auto *in = src.ptr(y % src.rows);
        for (int x = 0; x < nx; ++x)
            std::memcpy(out + x * bytes, in, bytes);
    }
}

Mat repeat(const Mat &src, int ny, int nx) {
    Mat dst;
    repeat(src, ny, nx, dst);
    return dst;
}
} // namespace mycv
