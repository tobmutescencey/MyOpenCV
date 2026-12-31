#include "test_utils.hpp"
#include <cmath>
#include <mycv/mycv.hpp>

using namespace mycv;
using Objects = std::vector<Point3f>;
using Pixels = std::vector<Point2f>;

static void checkPose(const Objects &objects, Vec3d rotation) {
    CameraModel camera{615, 620, 320, 240, -.13, .04, .001, -.002, .01};
    Vec3d translation{.3, -.2, 7};
    auto image = projectPoints(objects, rotation, translation, camera);
    Vec3d r, t;
    bool ok = solvePnP(objects, image, camera, r, t);
    CHECK(ok);
    if (!ok) return;
    auto expected = rodrigues(rotation), actual = rodrigues(r);
    for (int i = 0; i < 9; ++i)
        CHECK(std::abs(expected[i] - actual[i]) < 1e-5);
    for (int i = 0; i < 3; ++i)
        CHECK(std::abs(translation[i] - t[i]) < 1e-5);
}

int main() {
    CameraModel camera{500, 600, 320, 240};
    auto p = projectPoints({{1, 2, 4}}, {}, {}, camera);
    CHECK(p.size() == 1 && p[0].x == 445 && p[0].y == 540);
    camera.k1 = -.15;
    camera.p2 = .002;
    auto normalized = undistortPoints(projectPoints({{1, 2, 4}}, {}, {}, camera), camera);
    CHECK(std::abs(normalized[0].x - .25) < 1e-6 && std::abs(normalized[0].y - .5) < 1e-6);
    Objects plane{{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}};
    checkPose(plane, {});
    checkPose(plane, {0, 0, 3.1415925});
    checkPose(plane, {.2, -.3, .1});
    checkPose(plane, {0, 0, std::acos(-1.0)});
    checkPose({{1, 0, 0}, {1, 1, 0}, {1, 1, 2}, {1, 0, 2}, {1, 2, 1}}, {.1, .5, .2});
    Objects space = plane;
    space.push_back({0, 0, 1});
    space.push_back({1, 2, -1});
    checkPose(space, {.25, .1, -.35});
    Vec3d r{1, 2, 3}, t{4, 5, 6};
    CHECK(!solvePnP(Objects(4), Pixels(4), camera, r, t));
    CHECK(!solvePnP({{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0}}, Pixels(4), camera, r, t));
    CHECK(!solvePnP(plane, Pixels(4), camera, r, t));
    CHECK(!solvePnP({}, {}, camera, r, t));
    CHECK(r[0] == 1 && t[2] == 6);
    CHECK_THROWS(solvePnP(plane, Pixels(3), camera, r, t));
    CHECK_THROWS(projectPoints({{1, 1, 0}}, {}, {}, camera));
    CHECK_THROWS(undistortPoints(p, {0, 1, 2, 3}));
    auto src = makeRandomBGR(42, 63, 82).roi({2, 1, 50, 39});
    auto original = src.clone();
    undistort(src, src, {80, 90, 25, 20});
    CHECK(norm(src, original, NORM_INF) == 0);
    Mat x, y;
    initUndistortMap(camera, {src.cols, src.rows}, x, y);
    CHECK(norm(undistort(src, camera), remap(src, x, y), NORM_INF) == 0);
    CHECK_THROWS(initUndistortMap(camera, {1, 1}, x, x));
    CameraModel input{80, 90, 25, 20}, output{40, 30, 8, 5};
    initUndistortMap(input, output, {16, 10}, x, y);
    auto corrected = remap(original, x, y);
    CHECK(corrected.rows == 10 && corrected.cols == 16);
    for (int row = 0; row < 10; ++row)
        for (int col = 0; col < 16; ++col)
            for (int c = 0; c < 3; ++c)
                CHECK(corrected.ptr<unsigned char>(row)[3 * col + c] ==
                      original.ptr<unsigned char>(5 + 3 * row)[3 * (9 + 2 * col) + c]);

    input = {80, 90, 25, 20, -.15, .04, .002, -.003, .01};
    initUndistortMap(input, output, {16, 10}, x, y);
    Pixels raw;
    for (int row = 0; row < 10; ++row)
        for (int col = 0; col < 16; ++col)
            raw.push_back({x.ptr<float>(row)[col], y.ptr<float>(row)[col]});
    auto pixels = undistortPoints(raw, input, output);
    CHECK(pixels.size() == raw.size());
    for (int i = 0; i < static_cast<int>(pixels.size()); ++i) {
        CHECK(std::abs(pixels[i].x - i % 16) < 1e-4);
        CHECK(std::abs(pixels[i].y - i / 16) < 1e-4);
    }
    CHECK_THROWS(undistortPoints(raw, input, input));
    CHECK_THROWS(initUndistortMap(input, {40, 0, 8, 5}, {16, 10}, x, y));
    return testResult("test_camera");
}
