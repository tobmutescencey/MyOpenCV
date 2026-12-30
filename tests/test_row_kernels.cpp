#include "../src/imgproc/gray.hpp"
#include "test_utils.hpp"
#include <cstring>
#include <mycv/mycv.hpp>
#include <vector>

using namespace mycv;

namespace {
// 一次只存一个 256×256 色面，穷举 24 位输入。定点数除法作为独立舍入参照。
void allColors() {
    Mat bgr(256, 256, U8C3), gray;
    for (int r = 0; r < 256; ++r) {
        for (int g = 0; g < 256; ++g) {
            auto p = bgr.ptr(g);
            for (int b = 0; b < 256; ++b) {
                *p++ = b;
                *p++ = g;
                *p++ = r;
            }
        }
        cvtColor(bgr, gray, COLOR_BGR2GRAY);
        for (int g = 0; g < 256; ++g) {
            auto row = gray.ptr(g);
            for (int b = 0; b < 256; ++b) {
                int expected = (3735 * b + 19235 * g + 9798 * r + 16384) / 32768;
                if (row[b] != expected) {
                    std::fprintf(stderr, "BGR(%d,%d,%d) = %d, expected %d\n", b, g, r, row[b],
                                 expected);
                    CHECK(row[b] == expected);
                    return;
                }
            }
        }
    }
}

void gradientLimits() {
    Mat image = Mat::zeros(3, 34, U8C1), dx, dy;
    image.colRange(2, 32).setTo(255);
    spatialGradient(image, dx, dy);
    CHECK(dx.at<int16_t>(1, 1) == 1020 && dx.at<int16_t>(1, 32) == -1020);
    auto clipped = sobel(image, 1, 0);
    CHECK(clipped.ptr(1)[1] == 255 && clipped.ptr(1)[32] == 0);
    image.row(0).setTo(0);
    image.row(2).setTo(255);
    spatialGradient(image, dx, dy);
    CHECK(dy.at<int16_t>(1, 16) == 1020);
    sobel(image, image, 0, 1);
    CHECK(image.ptr(1)[16] == 255);
    CHECK(norm(image, dy.convertTo(DEPTH_8U), NORM_INF) == 0);

    Mat dst;
    CHECK(throwsAs<std::invalid_argument>([&] { sobel(image, dst, 1, 0, 3, DEPTH_32S); }));
    CHECK_THROWS(sobel(image, dst, 0, 1, 3, DEPTH_16S, BORDER_CONSTANT));
    CHECK(dst.empty());
}

void sobelOverlap() {
    auto storage = cvtColor(makeRandomBGR(7, 36, 42), COLOR_BGR2GRAY);
    auto src = storage.colRange(0, 35), dst = storage.colRange(1, 36);
    auto expected = sobel(src, 0, 1);
    sobel(src, dst, 0, 1);
    CHECK(dst.owner == storage.owner && norm(dst, expected, NORM_INF) == 0);
}

void checkRows(int w, int h) {
    // 输入最后一行紧贴分配末端，输出两侧保留哨兵。
    auto bgr = makeRandomBGR(h, w + 1, w).colRange(1, w + 1);
    Mat storage(h, w + 2, U8C1, 173);
    auto gray = storage.colRange(1, w + 1);
    cvtColor(bgr, gray, COLOR_BGR2GRAY);
    CHECK(gray.owner == storage.owner);
    std::vector<uint8_t> expected(w);
    for (int y = 0; y < h; ++y) {
        detail::grayRowScalar(bgr.ptr(y), expected.data(), w);
        CHECK(std::memcmp(gray.ptr(y), expected.data(), w) == 0);
        CHECK(storage.ptr(y)[0] == 173 && storage.ptr(y)[w + 1] == 173);
    }
    CHECK(norm(pyrDownGray(bgr), pyrDown(gray), NORM_INF) == 0);

    // 复用同一段底层存储，灰度输出与 BGR 输入交叠。
    auto overlap = bgr.reshape(1).colRange(1, w + 1);
    cvtColor(bgr, overlap, COLOR_BGR2GRAY);
    CHECK(norm(overlap, gray, NORM_INF) == 0);

    Mat kx(3, 3, F32C1);
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x)
            kx.at<float>(y, x) = (x - 1) * (y == 1 ? 2 : 1);
    Mat packed(h, 2 * w + 3, S16C1, -1234);
    auto dx = packed.colRange(1, w + 1), dy = packed.colRange(w + 2, 2 * w + 2);
    spatialGradient(gray, dx, dy);
    CHECK(dx.owner == packed.owner && dy.owner == packed.owner);
    for (int y = 0; y < h; ++y)
        for (int x : {0, w + 1, 2 * w + 2})
            CHECK(packed.at<int16_t>(y, x) == -1234);
    for (auto border : {BORDER_REFLECT_101, BORDER_REPLICATE}) {
        auto gx = filter2D(gray, DEPTH_16S, kx, {-1, -1}, 0, border);
        auto gy = filter2D(gray, DEPTH_16S, kx.t(), {-1, -1}, 0, border);
        if (border == BORDER_REFLECT_101) {
            CHECK(norm(dx, gx, NORM_INF) == 0);
            CHECK(norm(dy, gy, NORM_INF) == 0);
        }
        for (int depth : {DEPTH_8U, DEPTH_16S, DEPTH_32F, DEPTH_64F}) {
            for (int horizontal : {0, 1}) {
                Mat buffer(h, w + 2, depth, 111);
                auto expectedBuffer = buffer.clone();
                auto dst = buffer.colRange(1, w + 1);
                auto ref = expectedBuffer.colRange(1, w + 1);
                (horizontal ? gx : gy).convertTo(ref, depth);
                sobel(gray, dst, horizontal, 1 - horizontal, 3, depth, border);
                CHECK(dst.owner == buffer.owner);
                CHECK(norm(buffer, expectedBuffer, NORM_INF) == 0);
            }
        }
    }
}
} // namespace

int main() {
    allColors();
    gradientLimits();
    sobelOverlap();
    for (int w = 1; w <= 66; ++w)
        for (int h : {1, 2, 7})
            checkRows(w, h);
    return testResult("row_kernels");
}
