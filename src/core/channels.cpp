#include "overlap.hpp"
#include <climits>
#include <cstring>
#include <mycv/core/channels.hpp>
#include <mycv/core/check.hpp>

namespace mycv {
void extractChannel(const Mat &src, Mat &dst, int channel) {
    MYCV_ASSERT(!src.empty() && channel >= 0 && channel < channels(src.type));
    if (detail::overlaps(src, dst)) return extractChannel(src.clone(), dst, channel);
    const size_t bytes = elemSize1(src.type), stride = elemSize(src.type);
    dst.create(src.rows, src.cols, depthOf(src.type));
    for (int y = 0; y < src.rows; ++y) {
        auto input = src.ptr(y) + channel * bytes;
        auto output = dst.ptr(y);
        for (int x = 0; x < src.cols; ++x)
            std::memcpy(output + x * bytes, input + x * stride, bytes);
    }
}

Mat extractChannel(const Mat &src, int channel) {
    Mat dst;
    extractChannel(src, dst, channel);
    return dst;
}

std::vector<Mat> split(const Mat &src) {
    MYCV_ASSERT(!src.empty());
    std::vector<Mat> planes(channels(src.type));
    for (int k = 0; k < channels(src.type); ++k)
        extractChannel(src, planes[k], k);
    return planes;
}

void split(const Mat &src, std::vector<Mat> &planes) {
    // 先完成所有读取，允许 src 引用原输出向量中的元素。
    planes = split(src);
}

void merge(const std::vector<Mat> &planes, Mat &dst) {
    MYCV_ASSERT(!planes.empty());
    const Mat &first = planes.front();
    const int depth = depthOf(first.type);
    int count = 0;
    bool overlap = false;
    for (const Mat &plane : planes) {
        MYCV_ASSERT(!plane.empty() && plane.rows == first.rows && plane.cols == first.cols);
        MYCV_ASSERT(depthOf(plane.type) == depth);
        MYCV_ASSERT(channels(plane.type) <= (INT_MAX >> 3) + 1 - count);
        count += channels(plane.type);
        overlap |= detail::overlaps(plane, dst);
    }
    Mat temp;
    Mat &out = overlap ? temp : dst;
    out.create(first.rows, first.cols, makeType(depth, count));
    const size_t stride = elemSize(out.type);
    size_t offset = 0;
    for (const Mat &plane : planes) {
        const size_t bytes = elemSize(plane.type);
        for (int y = 0; y < plane.rows; ++y) {
            auto input = plane.ptr(y);
            auto output = out.ptr(y) + offset;
            for (int x = 0; x < plane.cols; ++x)
                std::memcpy(output + x * stride, input + x * bytes, bytes);
        }
        offset += bytes;
    }
    if (overlap) temp.copyTo(dst);
}

Mat merge(const std::vector<Mat> &planes) {
    Mat dst;
    merge(planes, dst);
    return dst;
}
} // namespace mycv
