#include "test_utils.hpp"
#include <mycv/imgproc/filter.hpp>
#include <mycv/io/image.hpp>

#include <cstdio>
#include <cstring>
#include <fstream>

using namespace mycv;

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
                CHECK(out.at<uint8_t>(y, x) == 42);
                CHECK(dx.at<int16_t>(y, x) == 0 && dy.at<int16_t>(y, x) == 0);
                CHECK(sx.at<uint8_t>(y, x) == 0);
            }
    }

    for (int type : {F32C1, S16C1}) {
        Mat src;
        src.create(3, 3, type);
        CHECK_THROWS(blur(src, {3, 3}));
        CHECK_THROWS(gaussianBlur(src, {3, 3}));
        CHECK_THROWS(medianBlur(src, 1));
    }

#ifdef MYCV_HAVE_JPEG
    const char *path = "test_regressions_invalid.jpg";
    std::ofstream(path, std::ios::binary).write("\xff\xd8\xff\xd8", 4);
    CHECK_THROWS(imread(path));
    Mat wide;
    wide.create(1, 70000, U8C1);
    CHECK_THROWS(imwrite(path, wide));
    imwrite(path, image);
    CHECK(imread(path).rows == image.rows);
    std::remove(path);
#endif
    return testResult("test_regressions");
}
