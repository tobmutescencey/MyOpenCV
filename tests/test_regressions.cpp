#include <mycv/core/check.hpp>
#include <mycv/imgproc/filter.hpp>
#include <mycv/io/image.hpp>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <utility>

using namespace mycv;

template <typename F> void expectError(F run) {
    try {
        run();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("Expected runtime_error");
}

int main() {
    Mat image;
    image.create(5, 5, U8C1);
    std::memset(image.data, 42, image.rows * image.step);
    for (Rect r : {Rect{0, 0, 1, 1}, Rect{0, 1, 5, 1}, Rect{1, 0, 1, 5}}) {
        Mat src = image.roi(r);
        Mat out = blur(src, {9, 9});
        Mat dx, dy;
        spatialGradient(src, dx, dy);
        Mat sx = sobel(src, 1, 0);
        for (int y = 0; y < r.height; ++y)
            for (int x = 0; x < r.width; ++x) {
                MYCV_ASSERT(out.at<uint8_t>(y, x) == 42);
                MYCV_ASSERT(dx.at<int16_t>(y, x) == 0 && dy.at<int16_t>(y, x) == 0);
                MYCV_ASSERT(sx.at<uint8_t>(y, x) == 0);
            }
    }

    Mat roi = image.roi({1, 1, 2, 2});
    Mat moved(std::move(roi));
    MYCV_ASSERT(roi.empty() && !roi.owner && roi.step == 0);
    image = std::move(moved);
    MYCV_ASSERT(moved.empty() && !moved.owner && moved.rows == 0);
    MYCV_ASSERT(image.step == 5 && image.at<uint8_t>(1, 1) == 42);

    for (int type : {F32C1, S16C1}) {
        Mat src;
        src.create(3, 3, type);
        expectError([&] { blur(src, {3, 3}); });
        expectError([&] { gaussianBlur(src, {3, 3}); });
        expectError([&] { medianBlur(src, 1); });
    }

#ifdef MYCV_HAVE_JPEG
    const char *path = "test_regressions_invalid.jpg";
    std::ofstream(path, std::ios::binary).write("\xff\xd8\xff\xd8", 4);
    expectError([&] { imread(path); });
    Mat wide;
    wide.create(1, 70000, U8C1);
    expectError([&] { imwrite(path, wide); });
    imwrite(path, image);
    MYCV_ASSERT(imread(path).rows == 2);
    std::remove(path);
#endif
}
