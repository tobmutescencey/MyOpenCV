#include "compare_utils.hpp"
#include <opencv2/calib3d.hpp>

int main() {
    const mycv::CameraModel c{175, 181, 80, 60, -.11, .035, .002, -.001, .006};
    cv::Matx33d k(c.fx, 0, c.cx, 0, c.fy, c.cy, 0, 0, 1);
    cv::Vec<double, 5> d(c.k1, c.k2, c.p1, c.p2, c.k3);
    auto src = makeRandomBGR(120, 160, 1);
    cv::Mat ref, mx, my;
    cv::initUndistortRectifyMap(k, d, cv::noArray(), k, {160,120}, CV_32FC1, mx, my);
    mycv::Mat x, y;
    mycv::initUndistortMap(c, {160,120}, x, y);
    CHECK(maxDiff(x, mx) < 2e-5 && maxDiff(y, my) < 2e-5);
    cv::undistort(cvView(src), ref, k, d, k);
    CHECK(maxDiff(mycv::undistort(src, c), ref) <= 8);
    for (bool planar : {true, false}) {
        std::vector<cv::Point3f> object;
        std::vector<mycv::Point3f> points;
        for (int i = 0; i < 30; ++i) {
            float a = i % 6 - 2.5f, b = i / 6 - 2.f, z = planar ? 0.f : float(i % 4) / 2;
            points.push_back({a,b,z});
            object.emplace_back(a,b,z);
        }
        std::vector<cv::Point2f> image, normalized;
        cv::projectPoints(object, cv::Vec3d(.1, -.4, .3), cv::Vec3d(.2, .5, 10), k, d, image);
        auto pixels = mycv::projectPoints(points, {.1,-.4,.3}, {.2,.5,10}, c);
        cv::undistortPoints(image, normalized, k, d);
        auto rays = mycv::undistortPoints(pixels, c);
        for (size_t i = 0; i < points.size(); ++i) {
            CHECK(std::hypot(image[i].x - pixels[i].x, image[i].y - pixels[i].y) < 2e-5);
            CHECK(std::hypot(normalized[i].x - rays[i].x, normalized[i].y - rays[i].y) < 1e-6);
            image[i].x += .15f * std::sin(float(i));
            image[i].y += .15f * std::cos(float(i));
            pixels[i] = {image[i].x, image[i].y};
        }
        cv::Vec3d expectedR, expectedT;
        mycv::Vec3d r, t;
        CHECK(cv::solvePnP(object, image, k, d, expectedR, expectedT));
        CHECK(mycv::solvePnP(points, pixels, c, r, t));
        for (int j = 0; j < 3; ++j) {
            CHECK(std::abs(r[j] - expectedR[j]) < 1e-5);
            CHECK(std::abs(t[j] - expectedT[j]) < 1e-5);
        }
    }
    return testResult("test_compare_opencv_camera");
}
