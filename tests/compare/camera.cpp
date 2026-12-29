#include "compare_utils.hpp"
#include <opencv2/calib3d.hpp>

static void compareCalibration() {
    std::vector<std::vector<cv::Point3f>> objects;
    std::vector<std::vector<cv::Point2f>> pixels;
    std::vector<std::vector<mycv::Point2f>> views;
    cv::Matx33d k(640, 0, 312, 0, 654, 245, 0, 0, 1);
    cv::Vec<double, 5> dist(-.09, .03, -.001, .001, .004);
    for (int i = 0; i < 12; ++i) {
        objects.emplace_back();
        for (int y = 0; y < 6; ++y)
            for (int x = 0; x < 9; ++x)
                objects.back().emplace_back(x, y, 0);
        pixels.emplace_back();
        cv::projectPoints(objects.back(), cv::Vec3d(.45 * std::cos(i), .4 * std::sin(i), .1),
                          cv::Vec3d(-4 + std::sin(i), -2.5, 15 + std::cos(i)), k, dist,
                          pixels.back());
        views.emplace_back();
        for (auto &p : pixels.back()) {
            p.x += .12f * std::sin(p.y);
            p.y += .12f * std::cos(p.x);
            views.back().push_back({p.x, p.y});
        }
    }
    cv::Mat intrinsic, coeffs;
    std::vector<cv::Mat> rotations, translations;
    double rms = cv::calibrateCamera(objects, pixels, {640, 480}, intrinsic, coeffs, rotations,
                                     translations);
    mycv::CalibrationResult result;
    CHECK(mycv::calibrateCamera(views, {640, 480}, {9, 6}, 1, result));
    auto c = result.camera;
    CHECK(std::abs(result.rms - rms) < 1e-5);
    CHECK(std::abs(c.fx - intrinsic.at<double>(0, 0)) < .01);
    CHECK(std::abs(c.fy - intrinsic.at<double>(1, 1)) < .01);
    CHECK(std::abs(c.cx - intrinsic.at<double>(0, 2)) < .01);
    CHECK(std::abs(c.cy - intrinsic.at<double>(1, 2)) < .01);
    double d[] = {c.k1, c.k2, c.p1, c.p2, c.k3};
    for (int i = 0; i < 5; ++i)
        CHECK(std::abs(d[i] - coeffs.at<double>(i)) < .001);

    auto gray = mycv::cvtColor(makeRandomBGR(100, 140, 21), mycv::COLOR_BGR2GRAY);
    std::vector<mycv::Point2f> mine{{35, 40}, {75, 48}, {60, 30}};
    std::vector<cv::Point2f> ref{{35, 40}, {75, 48}, {60, 30}};
    mycv::cornerSubPix(gray, mine);
    cv::cornerSubPix(cvView(gray), ref, {5, 5}, {-1, -1}, {3, 30, .001});
    for (int i = 0; i < 3; ++i)
        CHECK(std::hypot(mine[i].x - ref[i].x, mine[i].y - ref[i].y) < .01);
}

static void compareRobustPose() {
    mycv::CameraModel camera{580, 595, 320, 240, -.08, .03, .001, -.002};
    cv::Matx33d k(580, 0, 320, 0, 595, 240, 0, 0, 1);
    cv::Vec<double, 5> d(-.08, .03, .001, -.002, 0);
    for (bool plane : {true, false}) {
        std::vector<cv::Point3f> obj;
        std::vector<mycv::Point3f> points;
        for (int i = 0; i < 72; ++i) {
            float x = i % 9 - 4.f, y = i / 9 - 3.f, z = plane ? 0.f : .3f * (i % 7);
            obj.emplace_back(x, y, z);
            points.push_back({x, y, z});
        }
        std::vector<cv::Point2f> img;
        cv::projectPoints(obj, cv::Vec3d(.33, -.24, .12), cv::Vec3d(.5, -.4, 15), k, d, img);
        std::vector<mycv::Point2f> pixels;
        for (int i = 0; i < 72; ++i) {
            img[i].x += .2f * std::sin(float(i));
            img[i].y += i % 4 ? .2f * std::cos(float(i)) : 75.f;
            pixels.push_back({img[i].x, img[i].y});
        }
        cv::Vec3d expectedR, expectedT;
        mycv::Vec3d r, t;
        std::vector<int> expected, inliers;
        CHECK(
            cv::solvePnPRansac(obj, img, k, d, expectedR, expectedT, false, 500, 2, .99, expected));
        CHECK(mycv::solvePnPRansac(points, pixels, camera, r, t, inliers, 500, 2));
        // 不同采样器可能返回不同的初始内点。用最终位姿重新投影并按统一阈值分类。
        std::vector<cv::Point2f> projected;
        cv::projectPoints(obj, expectedR, expectedT, k, d, projected);
        std::vector<cv::Point3f> cleanObjects;
        std::vector<cv::Point2f> cleanPixels;
        std::vector<int> truth;
        for (int i = 0; i < 72; ++i) {
            CHECK((cv::norm(projected[i] - img[i]) <= 2) == (i % 4 != 0));
            if (i % 4 == 0) continue;
            truth.push_back(i);
            cleanObjects.push_back(obj[i]);
            cleanPixels.push_back(img[i]);
        }
        CHECK(inliers == truth);
        // 在已知真实内点上独立求位姿，逐分量对拍最终精化结果。
        CHECK(cv::solvePnP(cleanObjects, cleanPixels, k, d, expectedR, expectedT));
        for (int j = 0; j < 3; ++j) {
            CHECK(std::abs(r[j] - expectedR[j]) < 1e-5);
            CHECK(std::abs(t[j] - expectedT[j]) < 1e-5);
        }
    }
}

int main() {
    compareRobustPose();
    compareCalibration();
    const mycv::CameraModel c{175, 181, 80, 60, -.11, .035, .002, -.001, .006};
    cv::Matx33d k(c.fx, 0, c.cx, 0, c.fy, c.cy, 0, 0, 1);
    cv::Vec<double, 5> d(c.k1, c.k2, c.p1, c.p2, c.k3);
    auto src = makeRandomBGR(120, 160, 1);
    cv::Mat ref, mx, my;
    cv::initUndistortRectifyMap(k, d, cv::noArray(), k, {160, 120}, CV_32FC1, mx, my);
    mycv::Mat x, y;
    mycv::initUndistortMap(c, {160, 120}, x, y);
    CHECK(maxDiff(x, mx) < 2e-5 && maxDiff(y, my) < 2e-5);
    cv::undistort(cvView(src), ref, k, d, k);
    CHECK(maxDiff(mycv::undistort(src, c), ref) <= 8);
    for (bool planar : {true, false}) {
        std::vector<cv::Point3f> object;
        std::vector<mycv::Point3f> points;
        for (int i = 0; i < 30; ++i) {
            float a = i % 6 - 2.5f, b = i / 6 - 2.f, z = planar ? 0.f : float(i % 4) / 2;
            points.push_back({a, b, z});
            object.emplace_back(a, b, z);
        }
        std::vector<cv::Point2f> image, normalized;
        cv::projectPoints(object, cv::Vec3d(.1, -.4, .3), cv::Vec3d(.2, .5, 10), k, d, image);
        auto pixels = mycv::projectPoints(points, {.1, -.4, .3}, {.2, .5, 10}, c);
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
