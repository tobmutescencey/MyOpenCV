#include "hamming.hpp"
#include "depth.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/core/stat.hpp>

namespace mycv {
Scalar sum(const Mat &src) {
    const int cn = channels(src.type);
    MYCV_ASSERT(!src.empty() && cn >= 1 && cn <= 4);
    Scalar total;
    detail::dispatch(depthOf(src.type), [&](auto sample) {
        for (int y = 0; y < src.rows; ++y) {
            auto row = src.ptr<decltype(sample)>(y);
            for (int x = 0; x < src.cols; ++x)
                for (int k = 0; k < cn; ++k)
                    total[k] += *row++;
        }
    });
    return total;
}

Scalar mean(const Mat &src) {
    Scalar result = sum(src);
    for (double &value : result.v)
        value /= double(src.rows) * src.cols;
    return result;
}

void minMaxLoc(const Mat &src, double *minVal, double *maxVal, Point *minLoc, Point *maxLoc) {
    MYCV_ASSERT(!src.empty() && channels(src.type) == 1);
    double low = 0, high = 0;
    Point firstLow{-1, -1}, firstHigh{-1, -1};
    detail::dispatch(depthOf(src.type), [&](auto sample) {
        for (int y = 0; y < src.rows; ++y) {
            auto row = src.ptr<decltype(sample)>(y);
            for (int x = 0; x < src.cols; ++x) {
                const double value = row[x];
                if (std::isnan(value)) continue;
                if (firstLow.x < 0 || value < low) {
                    low = value;
                    firstLow = {x, y};
                }
                if (firstHigh.x < 0 || value > high) {
                    high = value;
                    firstHigh = {x, y};
                }
            }
        }
    });
    if (minVal) *minVal = low;
    if (maxVal) *maxVal = high;
    if (minLoc) *minLoc = firstLow;
    if (maxLoc) *maxLoc = firstHigh;
}

namespace {
double reduceNorm(const Mat &a, const Mat *b, int kind) {
    MYCV_ASSERT(!a.empty());
    if (kind == NORM_HAMMING) {
        MYCV_ASSERT(a.type == U8C1);
        double total = 0;
        for (int y = 0; y < a.rows; ++y)
            total += detail::hamming(a.ptr(y), b ? b->ptr(y) : nullptr, a.cols);
        return total;
    }
    MYCV_ASSERT(kind == NORM_INF || kind == NORM_L1 || kind == NORM_L2);
    double result = 0;
    const size_t width = size_t(a.cols) * channels(a.type);
    detail::dispatch(depthOf(a.type), [&](auto sample) {
        using T = decltype(sample);
        for (int y = 0; y < a.rows; ++y) {
            auto left = a.ptr<T>(y);
            auto right = b ? b->ptr<T>(y) : nullptr;
            for (size_t i = 0; i < width; ++i) {
                const double d = std::abs(double(left[i]) - (right ? double(right[i]) : 0.0));
                if (kind == NORM_INF) {
                    if (std::isnan(d) || d > result) result = d;
                } else if (kind == NORM_L1)
                    result += d;
                else
                    result = std::hypot(result, d);
            }
        }
    });
    return result;
}
} // namespace
double norm(const Mat &src, int kind) { return reduceNorm(src, nullptr, kind); }
double norm(const Mat &a, const Mat &b, int kind) {
    MYCV_ASSERT(!b.empty() && a.type == b.type && a.rows == b.rows && a.cols == b.cols);
    return reduceNorm(a, &b, kind);
}
} // namespace mycv
