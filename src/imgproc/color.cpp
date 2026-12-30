#include "gray.hpp"
#include "detail.hpp"
#include "mycv/core/mat.hpp"
#include <mycv/imgproc/color.hpp>

#include <cstdint>
#include <stdexcept>

#include <mycv/core/check.hpp>
#include <mycv/core/types.hpp>

namespace mycv {
Mat cvtColor(const Mat &src, int code) {
    Mat dst;
    cvtColor(src, dst, code);
    return dst;
}

void cvtColor(const Mat &input, Mat &dst, int code) {
    const Mat src = detail::readable(input, dst);
    if (code != COLOR_BGR2GRAY)
        throw std::runtime_error("cvtColor: 未实现的 code " + std::to_string(code));

    MYCV_ASSERT(!src.empty());
    MYCV_ASSERT(src.type == U8C3); // 目前只吃 8 位三通道

    dst.create(src.rows, src.cols, U8C1);

    detail::parallelRows(dst, [&](int r) { detail::grayRow(src.ptr(r), dst.ptr(r), src.cols); });
}
} // namespace mycv
