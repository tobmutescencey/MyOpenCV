#include "../src/imgproc/row_pipeline.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <mycv/core/check.hpp>
#include <mycv/mycv.hpp>
#include <random>

using namespace mycv;

static void same(const Mat &a, const Mat &b) {
    MYCV_ASSERT(a.type == b.type && a.rows == b.rows && a.cols == b.cols);
    for (int y = 0; y < a.rows; ++y)
        MYCV_ASSERT(!std::memcmp(a.ptr(y), b.ptr(y), a.cols * elemSize(a.type)));
}

// 5 行输入，窗口高 3、步长 2。三次输出应只生产 7 行，覆盖 4 次。
static void testRowSchedule() {
    Mat src(5, 1, U8C1);
    for (int i = 0; i < 5; ++i) src.ptr(i)[0] = uint8_t(i);
    const int reflected[] = {1, 0, 1, 2, 3, 4, 3};
    int produced = 0, consumed = 0;
    auto produce = [&](const uint8_t *input, int *row, bool replacing) {
        MYCV_ASSERT(produced < 7 && input[0] == reflected[produced]);
        MYCV_ASSERT(replacing == (produced >= 3));
        if (replacing) MYCV_ASSERT(*row == produced - 3);
        *row = produced++;
    };
    auto consume = [&](int y, auto window) {
        MYCV_ASSERT(y == consumed && produced == 2 * y + 3);
        for (int j = 0; j < 3; ++j) MYCV_ASSERT(*window(j) == 2 * y + j);
        ++consumed;
    };
    detail::streamRows<int>(src, 1, 3, 1, 2, BORDER_REFLECT_101,
                            std::pmr::new_delete_resource(), produce, consume);
    MYCV_ASSERT(produced == 7 && consumed == 3);
}

static void testMedian() {
    // 穷举 3×3 的全部二值排列，第五个数由多数决定。
    Mat bits(3, 3, U8C1);
    for (int mask = 0; mask < 512; ++mask) {
        int ones = 0;
        for (int i = 0; i < 9; ++i) {
            int bit = (mask >> i) & 1;
            bits.ptr(i / 3)[i % 3] = 255 * bit;
            ones += bit;
        }
        MYCV_ASSERT(medianBlur(bits, 3).ptr(1)[1] == (ones >= 5 ? 255 : 0));
    }

    std::mt19937 rng(317);
    for (int cn : {1, 3, 4})
        for (int w : {1, 2, 7, 18, 35})
            for (int k : {1, 3, 5, 15}) {
                Mat parent(5, w + 3, makeType(DEPTH_8U, cn));
                auto src = parent.colRange(1, w + 1);
                auto dst = parent.colRange(2, w + 2);
                for (int y = 0; y < src.rows; ++y)
                    for (int i = 0; i < w * cn; ++i)
                        src.ptr(y)[i] = uint8_t(rng());
                Mat ref(src.rows, w, src.type);
                std::vector<uint8_t> values;
                for (int y = 0; y < src.rows; ++y)
                    for (int x = 0; x < w; ++x)
                        for (int c = 0; c < cn; ++c) {
                            values.clear();
                            for (int j = -k / 2; j <= k / 2; ++j) {
                                auto row = src.ptr(std::clamp(y + j, 0, src.rows - 1));
                                for (int i = -k / 2; i <= k / 2; ++i)
                                    values.push_back(row[std::clamp(x + i, 0, w - 1) * cn + c]);
                            }
                            std::sort(values.begin(), values.end());
                            ref.ptr(y)[x * cn + c] = values[values.size() / 2];
                        }
                auto copy = src.clone();
                medianBlur(copy, copy, k);
                same(copy, ref);
                medianBlur(src, dst, k);
                MYCV_ASSERT(dst.owner == parent.owner);
                same(dst, ref);
            }
}

// 两次相等阈值分别得到候选和强边。用独立队列做八邻域广度优先搜索。
static void checkHysteresis(const Mat &src, double low, double high, bool l2) {
    auto candidates = canny(src, low, low, l2);
    auto ref = canny(src, high, high, l2);
    std::vector<Point> queue;
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < src.cols; ++x)
            if (ref.ptr(y)[x]) queue.push_back({x, y});
    for (size_t i = 0; i < queue.size(); ++i) {
        auto p = queue[i];
        for (int y = std::max(0, p.y - 1); y <= std::min(src.rows - 1, p.y + 1); ++y)
            for (int x = std::max(0, p.x - 1); x <= std::min(src.cols - 1, p.x + 1); ++x)
                if (candidates.ptr(y)[x] && !ref.ptr(y)[x]) {
                    ref.ptr(y)[x] = 255;
                    queue.push_back({x, y});
                }
    }
    same(canny(src, low, high, l2), ref);
    auto inplace = src.clone();
    canny(inplace, inplace, high, low, l2);
    same(inplace, ref);
}

static void testHysteresis() {
    std::mt19937 rng(317);
    for (int w : {1, 2, 3, 17, 18, 33, 67, 129})
        for (int h : {1, 2, 9, 83}) {
            auto src = Mat(h, w + 3, U8C1).colRange(1, w + 1);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    src.ptr(y)[x] = uint8_t(rng());
            for (bool l2 : {false, true})
                for (double high : {180.5, 480., 750., 3000.})
                    checkHysteresis(src, 35.5, high, l2);
        }

    // 弱边跨越整幅图，唯一的强端在扫描末尾。另一条弱边与它隔开。
    Mat strip(20000, 8, U8C1, 0);
    for (int y = 0; y < strip.rows; ++y) {
        strip.ptr(y)[0] = uint8_t(40 + std::max(0, y - (strip.rows - 100)));
        strip.ptr(y)[7] = 40;
    }
    auto edges = canny(strip, 80, 300);
    MYCV_ASSERT(edges.ptr(0)[0] == 255 && edges.ptr(0)[6] == 0);
    checkHysteresis(strip, 80, 300, false);

    auto left = strip.colRange(0, 7), right = strip.colRange(1, 8);
    auto expected = canny(left, 80, 300);
    canny(left, right, 80, 300);
    MYCV_ASSERT(right.owner == strip.owner);
    same(right, expected);
}

int main() {
    testHysteresis();
    testMedian();
    testRowSchedule();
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
        // 核比图宽、恰好等宽、左右端锚点，以及只有一列内部区的情况。
        for (int width : {1, 2, 3, 4, 11}) {
            auto narrow = src.colRange(0, width);
            for (int ax : {0, 1, 2}) {
                Point anchor{ax, 1};
                same(filter2D(narrow, DEPTH_64F, k, anchor, 0, border),
                     sepFilter2D(narrow, DEPTH_64F, x, y, anchor, 0, border));
            }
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
