#include "overlap.hpp"
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/core/mathfuncs.hpp>

namespace mycv {
namespace {
// 按行处理带步长的 ROI。每行展开所有通道，数学函数用 double 计算后写回 T。
template <class T, class Op> void transformRows(const Mat &src, Mat &dst, Op op) {
    const size_t width = size_t(src.cols) * channels(src.type);
    for (int y = 0; y < src.rows; ++y) {
        const auto *input = src.ptr<T>(y);
        auto *output = dst.ptr<T>(y);
        for (size_t x = 0; x < width; ++x)
            output[x] = static_cast<T>(op(input[x]));
    }
}
template <class Op> void transform(const Mat &input, Mat &dst, Op op) {
    const int depth = depthOf(input.type);
    MYCV_ASSERT(!input.empty() && (depth == DEPTH_32F || depth == DEPTH_64F));
    // 同一对象可以逐标量覆盖。不同视图共享存储时，先保存尚未读取的输入。
    const Mat src = detail::overlaps(input, dst) && &input != &dst ? input.clone() : input;
    dst.create(src.rows, src.cols, src.type);
    if (depth == DEPTH_32F)
        transformRows<float>(src, dst, op);
    else
        transformRows<double>(src, dst, op);
}
} // namespace

void sqrt(const Mat &src, Mat &dst) {
    transform(src, dst, [](double x) { return std::sqrt(x); });
}
Mat sqrt(const Mat &src) {
    Mat dst;
    sqrt(src, dst);
    return dst;
}
void exp(const Mat &src, Mat &dst) {
    transform(src, dst, [](double x) { return std::exp(x); });
}
Mat exp(const Mat &src) {
    Mat dst;
    exp(src, dst);
    return dst;
}
void log(const Mat &src, Mat &dst) {
    transform(src, dst, [](double x) { return std::log(std::abs(x)); });
}
Mat log(const Mat &src) {
    Mat dst;
    log(src, dst);
    return dst;
}
void pow(const Mat &src, double power, Mat &dst) {
    // 仅非整数指数对底数取绝对值，保留负数的奇次幂符号。
    const bool integer = std::trunc(power) == power;
    transform(src, dst, [=](double x) { return std::pow(integer ? x : std::abs(x), power); });
}
Mat pow(const Mat &src, double power) {
    Mat dst;
    pow(src, power, dst);
    return dst;
}
} // namespace mycv
