#include "test_utils.hpp"
#include <mycv/imgproc/contours.hpp>
#include <mycv/imgproc/draw.hpp>
#include <mycv/imgproc/filter.hpp>
#include <mycv/io/image.hpp>

#include <climits>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

using namespace mycv;

static void testDrawingChannels() {
    const Scalar color(1, 2, 3, 4);
    for (int cn = 1; cn <= 4; ++cn) {
        Mat m = Mat::zeros(1, 1, makeType(DEPTH_8U, cn));
        line(m, {0, 0}, {0, 0}, color);
        for (int k = 0; k < cn; ++k)
            CHECK(m.data[k] == k + 1);
    }
    Mat m = Mat::zeros(5, 5, makeType(DEPTH_8U, 5));
    CHECK_THROWS(line(m, {0, 0}, {4, 4}, color));
    CHECK_THROWS(rectangle(m, {0, 0}, {4, 4}, color, -1));
    CHECK_THROWS(circle(m, {2, 2}, 1, color));
    CHECK_THROWS(ellipse(m, {2, 2}, {2, 1}, color, -1));
    for (size_t i = 0; i < m.rows * m.step; ++i)
        CHECK(m.data[i] == 0);
}

static void testDrawingCoordinates() {
    Mat m = Mat::zeros(5, 5, U8C1);
    line(m, {INT_MIN, INT_MIN}, {INT_MAX, INT_MAX}, {1});
    line(m, {2, INT_MAX}, {2, INT_MIN}, {2}, 3);
    for (int y = 0; y < m.rows; ++y)
        for (int x = 0; x < m.cols; ++x)
            CHECK(m.ptr(y)[x] == (x >= 1 && x <= 3 ? 2 : int(x == y)));

    line(m, {0, 0}, {0, 0}, {3}, INT_MAX);
    rectangle(m, {INT_MIN, INT_MIN}, {INT_MAX, INT_MAX}, {4});
    rectangle(m, {INT_MAX, INT_MAX}, {INT_MIN, 2}, {5}, -1);
    circle(m, {INT_MIN, 0}, 10, {6});
    ellipse(m, {0, INT_MAX}, {1, 10}, {7}, -1);
    for (int y = 0; y < m.rows; ++y)
        for (int x = 0; x < m.cols; ++x)
            CHECK(m.ptr(y)[x] == (y < 2 ? 3 : 5));

    ellipse(m, {0, 0}, {INT_MAX, INT_MAX}, {8}, -1);
    circle(m, {INT_MAX, 0}, INT_MAX, {9});
    ellipse(m, {0, INT_MAX}, {INT_MAX, INT_MAX}, {10});
    for (int y = 0; y < m.rows; ++y)
        for (int x = 0; x < m.cols; ++x)
            CHECK(m.ptr(y)[x] == (y == 0 ? 10 : x == 0 ? 9 : 8));
}

static void testContourCoordinates() {
    const Rect r = boundingRect({{INT_MIN, 0}, {-2, 0}});
    CHECK(r.x == INT_MIN && r.width == INT_MAX && r.height == 1);
    CHECK_THROWS(boundingRect({{INT_MIN, 0}, {-1, 0}}));
    CHECK_THROWS(boundingRect({{0, INT_MIN}, {0, INT_MAX}}));
    CHECK_THROWS(minAreaRect({{INT_MIN, 0}, {INT_MAX, 0}}));

    const std::vector<Point> square = {
        {INT_MIN, INT_MIN}, {INT_MAX, INT_MIN}, {INT_MAX, INT_MAX}, {INT_MIN, INT_MAX}};
    const double side = double(INT_MAX) - INT_MIN;
    CHECK(contourArea(square) == side * side);
    auto points = square;
    points.push_back({0, 0});
    points.push_back({INT_MIN, 0});
    const auto hull = convexHull(points);
    CHECK(hull.size() == 4 && contourArea(hull) == side * side);
    const auto box = minAreaRect(points);
    CHECK(box.size.width == float(side) && box.size.height == float(side));
    // 大坐标下接近共线的三点仍要保留方向和面积。
    const std::vector<Point> thin = {
        {INT_MIN, INT_MAX}, {INT_MAX - 1, INT_MIN + 2}, {INT_MAX, INT_MIN + 1}};
    CHECK(convexHull(thin).size() == 3);
    CHECK(contourArea(thin) == 0.5);
}

static void testPnmHeader() {
    const char *path = "test_regressions_header.pnm";
    auto writeFile = [&](const std::string &bytes) {
        std::ofstream out(path, std::ios::binary);
        out << bytes;
        out.close();
        CHECK(out.good());
    };
    for (const char *bytes :
         {"P51 1 255\nX", "P5 1 1 255:X", "P5 1 1 255", "P5 1 1 255\n", "P5 4294967297 1 255\nX",
          "P6 1 4294967297 255\nRGB", "P5 1 1 4294967551\nX", "P5 2147483648 1 255\nX",
          "P6 2147483647 2147483647 255\nRGB", "P5 2147483647 1 255\nX", "P5 0 1 255\nX",
          "P5 1 1 256\nX", "P6 1 1 255\nRG", "P6 # comment"}) {
        writeFile(bytes);
        CHECK_THROWS(imread(path));
    }
    writeFile("P5\n# gray\n3\t1\n255\n #\n");
    const Mat gray = imread(path);
    CHECK(gray.type == U8C1 && gray.rows == 1 && gray.cols == 3 &&
          std::memcmp(gray.data, " #\n", 3) == 0);
    writeFile("P6\r\n1 1 # rgb\r\n255\r\n# R");
    const Mat color = imread(path);
    CHECK(color.type == U8C3 && color.rows == 1 && color.cols == 1 &&
          std::memcmp(color.data, "R #", 3) == 0);
    std::remove(path);
}

int main() {
    testDrawingChannels();
    testDrawingCoordinates();
    testContourCoordinates();
    testPnmHeader();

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
