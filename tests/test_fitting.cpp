#include "test_utils.hpp"
#include <cmath>
#include <limits>
#include <mycv/mycv.hpp>

using namespace mycv;
using Pixels = std::vector<Point>;
using Points = std::vector<Point2f>;

static void checkEllipse(double angle, int count, double noise) {
    const double rad = std::acos(-1.) / 180;
    double c = std::cos(angle * rad), s = std::sin(angle * rad);
    Points points;
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> jitter(-noise, noise);
    for (int i = 0; i < count; ++i) {
        double t = 360 * rad * i / count;
        double x = 35 * std::cos(t), y = 8 * std::sin(t);
        points.push_back({float(2048.25 + c * x - s * y + jitter(rng)),
                          float(-200.5 + s * x + c * y + jitter(rng))});
    }
    RotatedRect e;
    CHECK(fitEllipse(points, e));
    double tolerance = .002 + noise;
    CHECK(std::abs(e.center.x - 2048.25) < tolerance);
    CHECK(std::abs(e.center.y + 200.5) < tolerance);
    CHECK(std::abs(e.size.width - 70) < tolerance);
    CHECK(std::abs(e.size.height - 16) < tolerance);
    CHECK(e.angle >= 0 && e.angle < 180);
    CHECK(std::abs(std::remainder(e.angle - angle, 180.)) < tolerance);
}

int main() {
    Line2d line;
    CHECK(fitLine(Pixels{{4, 5}, {4, -3}}, line));
    CHECK(line.x == 4 && line.y == 1 && line.vx == 0 && line.vy == 1);
    CHECK(fitLine(Points{{1.5f, 2}, {2.5f, 0}, {3.5f, -2}}, line));
    CHECK(std::abs(line.vx - 1 / std::sqrt(5.)) < 1e-12);
    CHECK(std::abs(line.vy + 2 / std::sqrt(5.)) < 1e-12);
    CHECK(!fitLine(Pixels(4, {7, 7}), line));
    CHECK(!fitLine(Pixels{{1, 0}, {0, 1}, {-1, 0}, {0, -1}}, line));
    CHECK(line.x == 2.5 && line.y == 0);
    Points invalid{{std::numeric_limits<float>::quiet_NaN(), 0}};
    CHECK_THROWS(fitLine(invalid, line));

    for (int i = 0; i < 180; i += 3) {
        checkEllipse(i, 5, 0);
        checkEllipse(i, 200, .25);
    }
    RotatedRect e;
    CHECK(fitEllipse(Pixels{{5, 0}, {3, 4}, {0, 5}, {-5, 0}, {0, -5}}, e));
    CHECK(e.size.width == 10 && e.size.height == 10 && e.angle == 0);
    CHECK(!fitEllipse(Pixels(4), e));
    CHECK(!fitEllipse(Pixels{{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}}, e));
    CHECK(!fitEllipse(Pixels{{-2, 4}, {-1, 1}, {0, 0}, {1, 1}, {2, 4}}, e));
    CHECK_THROWS(fitEllipse(invalid, e));
    CHECK(e.size.width == 10);

    auto image = Mat::zeros(100, 160, U8C1);
    for (int y = -20; y <= 20; ++y)
        for (int x = -50; x <= 50; ++x)
            if (4 * x * x + 25 * y * y <= 10000) image.ptr<unsigned char>(50 + y)[80 + x] = 255;
    auto contours = findContours(image);
    CHECK(contours.size() == 1);
    if (!contours.empty()) {
        CHECK(fitEllipse(contours.front(), e));
        CHECK(std::abs(e.center.x - 80) < .1 && std::abs(e.center.y - 50) < .1);
        CHECK(std::abs(e.size.width - 100) < 2 && std::abs(e.size.height - 40) < 2);
    }
    return testResult("test_fitting");
}
