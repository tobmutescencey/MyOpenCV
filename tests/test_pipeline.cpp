#include <cmath>
#include <cstring>
#include <mycv/core/check.hpp>
#include <mycv/mycv.hpp>
#include <random>

using namespace mycv;

static void same(const Mat &a, const Mat &b) {
    MYCV_ASSERT(a.type == b.type && a.rows == b.rows && a.cols == b.cols);
    for (int y = 0; y < a.rows; ++y)
        MYCV_ASSERT(!std::memcmp(a.ptr(y), b.ptr(y), a.cols * elemSize(a.type)));
}

int main() {
    std::mt19937 gen(42);
    Mat parent;
    parent.create(21, 41, U8C3);
    for (size_t i = 0; i < parent.step * parent.rows; ++i)
        parent.data[i] = gen();
    Mat src = parent.roi({1, 1, 37, 17});
    Mat gray = cvtColor(src, COLOR_BGR2GRAY);
    Mat dst = gray.clone();
    auto original = dst.data;
    cvtColor(src, dst, COLOR_BGR2GRAY);
    MYCV_ASSERT(original == dst.data);
    same(gray, dst);
    auto converted = src.convertTo(DEPTH_32F, 2, -255);
    MYCV_ASSERT(converted.type == makeType(DEPTH_32F, 3));
    converted.convertTo(converted, DEPTH_8U, 0.5, 127.5);
    same(src, converted);
    MYCV_ASSERT(saturate_cast<uint8_t>(-2) == 0 && saturate_cast<int16_t>(1e10) == 32767);

    Mat x, y, k;
    x.create(1, 3, F32C1);
    y.create(3, 1, F32C1);
    k.create(3, 3, F32C1);
    for (int i = 0; i < 3; ++i) {
        x.at<float>(0, i) = i - 1;
        y.at<float>(i, 0) = i == 1 ? 2 : 1;
        for (int j = 0; j < 3; ++j)
            k.at<float>(i, j) = (j - 1) * y.at<float>(i, 0);
    }
    for (auto border : {BORDER_REFLECT_101, BORDER_REPLICATE}) {
        for (int depth : {DEPTH_8U, DEPTH_16S, DEPTH_32F, DEPTH_64F}) {
            auto ref = filter2D(src, depth, k, {-1, -1}, 0, border);
            same(ref, sepFilter2D(src, depth, x, y, {-1, -1}, 0, border));
            same(ref, sobel(src, 1, 0, 3, depth, border));
            same(filter2D(gray, depth, k, {-1, -1}, 0, border),
                 sobel(gray, 1, 0, 3, depth, border));
            same(filter2D(gray, depth, k, {0, 2}, 4, border),
                 sepFilter2D(gray, depth, x, y, {0, 2}, 4, border));
        }
        auto pad = copyMakeBorder(src, 2, 2, 2, 2, border);
        same(src, pad.roi({2, 2, src.cols, src.rows}));
        same(blur(src, {5, 5}, border), blur(pad, {5, 5}).roi({2, 2, src.cols, src.rows}));
        same(gaussianBlur(src, {5, 5}, 0, 0, border),
             gaussianBlur(pad, {5, 5}).roi({2, 2, src.cols, src.rows}));
    }

    Mat packed;
    packed.create(gray.rows, 2 * gray.cols, S16C1);
    auto gx = packed.roi({0, 0, gray.cols, gray.rows});
    auto gy = packed.roi({gray.cols, 0, gray.cols, gray.rows});
    spatialGradient(gray, gx, gy);
    MYCV_ASSERT(gy.owner == packed.owner);
    same(gx, sobel(gray, 1, 0, 3, DEPTH_16S));
    same(gy, sobel(gray, 0, 1, 3, DEPTH_16S));
    for (const auto &image : {src, gray}) {
        auto region = image.roi({1, 1, 34, 16});
        auto half = resize(region, {17, 8});
        int cn = channels(image.type);
        for (int y = 0; y < 8; ++y)
            for (int x = 0; x < 17; ++x)
                for (int c = 0; c < cn; ++c) {
                    int sum = 0;
                    for (int j = 0; j < 2; ++j)
                        for (int i = 0; i < 2; ++i)
                            sum += region.ptr(y * 2 + j)[(x * 2 + i) * cn + c];
                    MYCV_ASSERT(half.ptr(y)[x * cn + c] == (sum + 2) / 4);
                }
    }
    Mat overlap = parent.roi({2, 2, 37, 17});
    auto expected = blur(src, {3, 3});
    blur(src, overlap, {3, 3});
    same(expected, overlap);
    same(expected, parent.roi({2, 2, 37, 17}));
    auto kernel = getStructuringElement(MORPH_RECT, {3, 3});
    erode(gray, dst, kernel);
    same(dst, erode(gray, kernel));
    auto inverted = canny(gray, 120, 35, true);
    canny(gray, gray, 35, 120, true);
    same(gray, inverted);

    Mat big;
    big.create(600, 901, U8C3);
    std::memset(big.data, 120, big.rows * big.step);
    cvtColor(big, dst, COLOR_BGR2GRAY);
    resize(dst, dst, {903, 601});
    threshold(dst, dst, 119, 255, THRESH_BINARY);
    for (size_t i = 0; i < dst.step * dst.rows; ++i)
        MYCV_ASSERT(dst.data[i] == 255);
}
