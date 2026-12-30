#include "test_utils.hpp"
#include <cmath>
#include <mycv/imgproc/shape_match.hpp>

using namespace mycv;

// 独立解析图形，4×4 子像素覆盖率生成带圆孔的不对称 L 形工件。
static void render(Mat &image, double cx, double cy, double angle, double scale) {
    double a = angle * std::acos(-1.) / 180, c = std::cos(a), s = std::sin(a);
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x) {
            int count = 0;
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) {
                    double dx = x - cx + (i - 1.5) / 4, dy = y - cy + (j - 1.5) / 4;
                    double u = (dx * c - dy * s) / scale, v = (dy * c + dx * s) / scale;
                    bool body = std::abs(u) < 13 && std::abs(v) < 11 && (u < -3 || v > 3);
                    count += body && (u + 8) * (u + 8) + (v + 5) * (v + 5) > 6.25;
                }
            image.ptr(y)[x] = 20 + count * 12;
        }
}

int main() {
    Mat pattern(33, 37, U8C1);
    render(pattern, 18, 16, 0, 1);
    ShapeTemplate shape(pattern);
    pattern.setTo(0);
    auto image = Mat(68, 89, U8C1).roi({3, 2, 81, 63});
    ShapeMatch result{};
    for (auto truth : {ShapeMatch{{32, 27}, 0, 1, 0}, ShapeMatch{{42.35f, 29.7f}, 20, 1.2, 0},
                       ShapeMatch{{30.6f, 34.3f}, -30, .8, 0}, ShapeMatch{{53.4f, 32.4f}, 90, 1, 0}}) {
        auto p = truth.center;
        render(image, p.x, p.y, truth.angle, truth.scale);
        CHECK(shape.match(image, {-30, -20, 0, 10, 20, 30, 90}, {.8, 1, 1.2}, result));
        double error = std::hypot(result.center.x - p.x, result.center.y - p.y);
        std::printf("angle=%g scale=%g center=(%.3f,%.3f) error=%.4f px score=%.4f\n",
                    result.angle, result.scale, result.center.x, result.center.y, error, result.score);
        CHECK(result.angle == truth.angle && result.scale == truth.scale);
        CHECK(error < .25 && result.score > .4);
    }
    // 真值落在候选之间时只细化平移，不把离散角度、尺度当成连续估计。
    render(image, 39.2, 28.6, 18, 1.17);
    CHECK(shape.match(image, {10, 20, 30}, {1, 1.2, 1.4}, result));
    double error = std::hypot(result.center.x - 39.2, result.center.y - 28.6);
    std::printf("off-grid angle=%g scale=%g error=%.4f px\n", result.angle, result.scale, error);
    CHECK(result.angle == 20 && result.scale == 1.2 && error < .75);
    auto previous = result;
    CHECK(!shape.match(image, {0}, {100}, result));
    image.setTo(110);
    CHECK(!shape.match(image, {0}, {1}, result));
    CHECK(result.score == previous.score && result.center.x == previous.center.x);
    CHECK_THROWS(shape.match(image, {}, {1}, result));
    CHECK_THROWS(shape.match(image, {0}, {0}, result));
    CHECK_THROWS(ShapeTemplate bad(pattern));
    CHECK_THROWS(ShapeTemplate bad(image, -1));
    return testResult("test_shape_match");
}
