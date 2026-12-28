#include <mycv/core/check.hpp>
#include <mycv/core/mat.hpp>

namespace mycv {
namespace {
template <class F> void dispatch(int depth, F run) {
    switch (depth) {
    case DEPTH_8U:
        return run(uint8_t{});
    case DEPTH_8S:
        return run(int8_t{});
    case DEPTH_16U:
        return run(uint16_t{});
    case DEPTH_16S:
        return run(int16_t{});
    case DEPTH_32S:
        return run(int32_t{});
    case DEPTH_32F:
        return run(float{});
    case DEPTH_64F:
        return run(double{});
    default:
        throw std::invalid_argument("convertTo: invalid depth");
    }
}
} // namespace

void Mat::convertTo(Mat &dst, int ddepth, double alpha, double beta) const {
    MYCV_ASSERT(!empty());
    if (ddepth == -1) ddepth = depthOf(type);
    if (owner == dst.owner) return clone().convertTo(dst, ddepth, alpha, beta);
    const size_t width = size_t(cols) * channels(type);
    dispatch(depthOf(type), [&](auto from) {
        dispatch(ddepth, [&](auto to) {
            dst.create(rows, cols, makeType(ddepth, channels(type)));
            for (int y = 0; y < rows; ++y) {
                auto s = ptr<decltype(from)>(y);
                auto d = dst.ptr<decltype(to)>(y);
                for (size_t i = 0; i < width; ++i)
                    d[i] = saturate_cast<decltype(to)>(s[i] * alpha + beta);
            }
        });
    });
}

Mat Mat::convertTo(int depth, double alpha, double beta) const {
    Mat dst;
    convertTo(dst, depth, alpha, beta);
    return dst;
}
} // namespace mycv
