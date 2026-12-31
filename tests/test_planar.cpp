#include "../src/features2d/pairs.hpp"
#include "test_utils.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/features2d/planar.hpp>
#include <mycv/imgproc/filter.hpp>
#include <mycv/imgproc/geom.hpp>
#include <mycv/perception/rectangle_pose.hpp>

using namespace mycv;

static Mat texture(int w, int h, int seed) {
    std::mt19937 rng(seed);
    Mat m(h, w, U8C1);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) m.ptr(y)[x] = uint8_t(rng());
    return m;
}

static void paste(const Mat &src, Mat &dst, int x, int y) {
    auto roi = dst.roi({x, y, src.cols, src.rows});
    src.copyTo(roi);
}

static Mat background(int seed) {
    auto tile = texture(32, 32, seed);
    auto m = Mat(300, 420, U8C1).roi({7, 5, 400, 288});
    for (int y = 0; y < m.rows; ++y)
        for (int x = 0; x < m.cols; ++x) m.ptr(y)[x] = tile.ptr(y % 32)[x % 32];
    return m;
}

static void verify(const PlanarTemplate &model, const Mat &scene, bool perspective,
                   const char *name, bool expectOutliers = false) {
    PlanarMatch result;
    if (!model.match(scene, result)) {
        std::printf("%s rejected\n", name);
        CHECK(false);
        return;
    }
    double worst = 0;
    for (int i = 0; i < 4; ++i) {
        double x = i == 1 || i == 2 ? 239 : 0, y = i >= 2 ? 191 : 0;
        double w = perspective ? 1 + .00015 * x : 1;
        double u = (x + 53 + (perspective ? .04 * y : 0)) / w;
        double v = (y + 47) / w;
        worst = std::max(worst, std::hypot(result.corners[i].x - u, result.corners[i].y - v));
    }
    std::printf("%s inliers=%d/%d coverage=%.3f worst=%.3f px\n", name, result.inliers,
                result.matches, result.coverage, worst);
    CHECK(result.homography.type == F64C1 && result.homography.rows == 3);
    CHECK(result.inliers >= 8 && result.coverage >= .08);
    CHECK(worst < (perspective ? 4 : 2));
    if (!perspective) {
        // 模板四个像素中心跨度为 239×191 mm。f=500 px，深度 500 mm。
        auto pose = locateRectangle({500, 500, 172.5, 142.5}, result.corners, 239, 191);
        CHECK(pose);
        if (pose) {
            auto t = pose->objectToCamera.translation();
            CHECK(std::hypot(t[0], t[1], t[2] - 500) < 6);
        }
    }
    if (expectOutliers) CHECK(result.inliers < result.matches);
}

// 与原有双向 BFMatcher 路径对照，短描述子故意制造大量同距匹配。
static void checkPairs() {
    std::mt19937 rng(444);
    for (int width : {1, 32}) {
        BinaryFeatures a, b;
        for (auto p : {&a, &b}) {
            p->descriptors = Mat(80, width, U8C1);
            for (int i = 0; i < 80; ++i) {
                p->points.push_back({float(i), 0});
                for (int j = 0; j < width; ++j) p->descriptors.ptr(i)[j] = uint8_t(rng());
            }
        }
        for (int i = 0; i < 40; ++i)
            std::copy_n(a.descriptors.ptr(i), width, b.descriptors.ptr(79 - i));
        std::vector<Point2f> src, dst;
        detail::mutualPairs(a, b, src, dst);
        BFMatcher matcher;
        auto reverse = matcher.match(b.descriptors, a.descriptors);
        size_t n = 0;
        for (auto &pair : matcher.knnMatch(a.descriptors, b.descriptors, 2)) {
            auto m = pair[0];
            if (m.distance >= .8f * pair[1].distance || reverse[m.trainIdx].trainIdx != m.queryIdx)
                continue;
            CHECK(n < src.size() && src[n].x == m.queryIdx && dst[n].x == m.trainIdx);
            ++n;
        }
        CHECK(n > 0 && n == src.size() && n == dst.size());
    }
}

int main() {
    checkPairs();
    auto pattern = texture(240, 192, 441);
    PlanarTemplate model(pattern);
    auto scene = background(19);
    paste(pattern, scene, 53, 47);
    verify(model, scene, false, "repeated");
    // 右侧 1/3 被遮挡，其中部分原始纹理在错误位置重新出现。
    scene.roi({213, 47, 80, 192}).setTo(110);
    verify(model, scene, false, "occluded");
    paste(pattern.roi({160, 0, 80, 192}), scene, 310, 10);
    verify(model, scene, false, "displaced", true);

    auto smooth = blur(pattern, {3, 3});
    Mat h = Mat::eye(3, 3, F64C1);
    h.at<double>(0, 2) = 53;
    h.at<double>(1, 2) = 47;
    h.at<double>(0, 1) = .04;
    h.at<double>(2, 0) = .00015;
    verify(PlanarTemplate(smooth), warpPerspective(smooth, h, {400, 288}), true, "perspective");

    PlanarMatch saved;
    saved.matches = 12345;
    int accepted = 0;
    for (int i = 0; i < 8; ++i) {
        auto negative = background(500 + i);
        accepted += model.match(negative, saved);
        accepted += model.match(texture(400, 288, 600 + i), saved);
        // 负样本仅含从原图拷贝的局部贴片。
        paste(pattern.roi({80, 50, 60, 60}), negative, 120, 100);
        accepted += model.match(negative, saved);
    }
    std::printf("false accepts=%d/24\n", accepted);
    CHECK(accepted == 0 && saved.matches == 12345);
    Mat blank = Mat::zeros(100, 100, U8C1);
    CHECK(!model.match(blank, saved));
    CHECK(!PlanarTemplate(blank).match(scene, saved));
    CHECK_THROWS(model.match(scene, saved, 0));
    CHECK_THROWS(model.match({}, saved));
    CHECK_THROWS(PlanarTemplate bad(pattern, 3));
    return testResult("test_planar");
}
