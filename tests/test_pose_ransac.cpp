#include "test_utils.hpp"
#include <cmath>
#include <mycv/mycv.hpp>

using namespace mycv;

static void checkPose(bool planar) {
    CameraModel camera{600, 620, 320, 240, -.12, .02, .001, -.001, .006};
    std::vector<Point3f> objects;
    for (int i = 0; i < 80; ++i)
        objects.push_back({float(i % 10 - 5), float(i / 10 - 4),
                           planar ? .5f : float((i * i + i * 3) % 13) * .25f});
    Vec3d rotation{.31, -.23, .19}, translation{.2, -.3, 16};
    auto pixels = projectPoints(objects, rotation, translation, camera);
    std::vector<int> expected, inliers;
    for (int i = 0; i < 80; ++i) {
        pixels[i].x += .15f * std::sin(float(i));
        pixels[i].y += .15f * std::cos(float(i));
        if (i % 7 < 2) {
            pixels[i].x += 60;
            pixels[i].y -= 90;
        } else
            expected.push_back(i);
    }
    Vec3d r, t;
    CHECK(solvePnPRansac(objects, pixels, camera, r, t, inliers, 500, 1));
    CHECK(inliers == expected);
    for (int j = 0; j < 3; ++j) {
        CHECK(std::abs(r[j] - rotation[j]) < .003);
        CHECK(std::abs(t[j] - translation[j]) < .01);
    }
    auto estimate = projectPoints(objects, r, t, camera);
    double error = 0;
    for (auto i : inliers) {
        double e = std::hypot(estimate[i].x - pixels[i].x, estimate[i].y - pixels[i].y);
        CHECK(e <= 1);
        error += e * e;
    }
    std::printf("%s: %zu/80, RMS %.5f px\n", planar ? "plane" : "3D", inliers.size(),
                std::sqrt(error / inliers.size()));
    std::vector<int> repeated;
    CHECK(solvePnPRansac(objects, pixels, camera, r, t, repeated, 500, 1));
    CHECK(repeated == expected);
}

int main() {
    checkPose(true);
    checkPose(false);
    CameraModel c{100, 100, 50, 50};
    std::vector<Point3f> points{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
    auto pixels = projectPoints(points, {}, {0, 0, 4}, c);
    Vec3d r, t;
    std::vector<int> inliers;
    CHECK(solvePnPRansac(points, pixels, c, r, t, inliers));
    CHECK(inliers.size() == 4);
    r = {1, 2, 3};
    t = {4, 5, 6};
    inliers = {42};
    CHECK(!solvePnPRansac(std::vector<Point3f>(4), pixels, c, r, t, inliers));
    CHECK(!solvePnPRansac({}, {}, c, r, t, inliers));
    points[0].z = 1;
    CHECK(!solvePnPRansac(points, pixels, c, r, t, inliers));
    CHECK(inliers.size() == 1 && inliers[0] == 42 && r[0] == 1 && t[2] == 6);
    CHECK_THROWS(solvePnPRansac(points, pixels, c, r, t, inliers, 0));
    CHECK_THROWS(solvePnPRansac(points, pixels, c, r, t, inliers, 10, -1));
    CHECK_THROWS(solvePnPRansac(points, pixels, c, r, t, inliers, 10, 1, 1));
    CHECK_THROWS(solvePnPRansac(points, {}, c, r, t, inliers));
    auto frame = Mat::zeros(100, 100, U8C3);
    drawFrameAxes(frame, c, {}, {0, 0, -5}, 1);
    CHECK(norm(frame) == 0);
    drawFrameAxes(frame, c, {0, -.5, 0}, {0, 0, 5}, 1, 1);
    CHECK(frame.ptr(50)[60 * 3 + 2] == 255);
    CHECK(frame.ptr(60)[50 * 3 + 1] == 255);
    CHECK(frame.ptr(50)[45 * 3] == 255);
    CHECK_THROWS(drawFrameAxes(frame, c, {}, {}, 0));
    return testResult("test_pose_ransac");
}
