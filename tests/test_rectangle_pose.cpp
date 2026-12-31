#include "test_utils.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/perception/rectangle_pose.hpp>

using namespace mycv;
static double norm(Vec3d p) { return std::hypot(p[0], p[1], p[2]); }

int main() {
    CameraModel camera{800, 800, 320, 240};
    std::array<Point2f, 4> square{{{240, 200}, {400, 200}, {400, 280}, {240, 280}}};
    auto result = locateRectangle(camera, square, 100, 50);
    CHECK(result && norm(result->objectToCamera.translation()) > 0);
    if (result) {
        CHECK(std::abs(result->objectToCamera.translation()[2] - 500) < 1e-6);
        CHECK(result->reprojection.count == 4 && result->reprojection.maxError < 1e-6);
    }
    CHECK_THROWS(locateRectangle(camera, square, -1, 50));
    CHECK_THROWS(locateRectangle(camera, square, 100, 50, 0));
    auto invalid = square;
    std::swap(invalid[0], invalid[1]);
    CHECK(!locateRectangle(camera, invalid, 100, 50));
    std::reverse(square.begin(), square.end());
    CHECK(!locateRectangle(camera, square, 100, 50));
    invalid[0] = invalid[1];
    CHECK(!locateRectangle(camera, invalid, 100, 50));
    invalid[0].x = NAN;
    CHECK(!locateRectangle(camera, invalid, 100, 50));

    camera = {820, 810, 320, 240, -.15, .025, -.002, .001, .003};
    Vec3d rotation{.32, -.21, .14}, offset{35, -20, 650};
    auto pixels = projectPoints({{-60,-40,0},{60,-40,0},{60,40,0},{-60,40,0}},
                                rotation, offset, camera);
    std::array<Point2f, 4> corners;
    std::copy(pixels.begin(), pixels.end(), corners.begin());
    for (double scale : {1., .001}) {
        auto located = locateRectangle(camera, corners, 120 * scale, 80 * scale);
        CHECK(located);
        if (!located) continue;
        auto expected = RigidTransform::fromRodrigues(rotation, {35*scale,-20*scale,650*scale});
        auto delta = expected.inverse() * located->objectToCamera;
        CHECK(norm(delta.translation()) < .001 * scale);
        CHECK(norm(delta.rotationVector()) < 1e-5);
    }
    corners[1].x += 12;
    CHECK(!locateRectangle(camera, corners, 120, 80, .5));
    return testResult("test_rectangle_pose");
}
