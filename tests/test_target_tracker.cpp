#include "test_utils.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/imgproc/filter.hpp>
#include <mycv/imgproc/geom.hpp>
#include <mycv/video/target_tracker.hpp>

using namespace mycv;

static Mat texture(int rows, int cols, int seed) {
    Mat m(rows, cols, U8C1);
    std::mt19937 rng(seed);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x)
            m.ptr(y)[x] = uint8_t(rng());
    return blur(m, {3, 3});
}

// 像素中心范围扩展半像素得到轴对齐包围框。
static double iou(const TargetTrack &track, Rect box) {
    double l = 1e9, t = 1e9, r = -1e9, b = -1e9;
    for (auto p : track.corners) {
        l = std::min(l, double(p.x));
        r = std::max(r, double(p.x) + 1);
        t = std::min(t, double(p.y));
        b = std::max(b, double(p.y) + 1);
    }
    double w = std::min(r, double(box.x + box.width)) - std::max(l, double(box.x));
    double h = std::min(b, double(box.y + box.height)) - std::max(t, double(box.y));
    double intersection = std::max(w, 0.) * std::max(h, 0.);
    return intersection / ((r - l) * (b - t) + box.width * box.height - intersection);
}

static void smallTarget() {
    // 两次降采样时，此序列从遮挡开始曾连续丢失 15 帧。
    std::mt19937 rng(450);
    Mat frame(180, 320, U8C1), background(180, 320, U8C1), patch(64, 80, U8C1);
    for (auto m : {&background, &patch}) {
        for (int y = 0; y < m->rows; ++y)
            for (int x = 0; x < m->cols; ++x)
                m->ptr(y)[x] = uint8_t(rng());
        *m = blur(*m, {3, 3});
    }
    TargetTracker tracker;
    for (int i = 0; i <= 40; ++i) {
        int k = std::min(i, 40 - i);
        Rect box{48 + 4 * k, 34 + 2 * k, patch.cols, patch.rows};
        background.copyTo(frame);
        auto region = frame.roi(box);
        patch.copyTo(region);
        if (i >= 12 && i <= 16) region.roi({0, 0, 16, patch.rows}).setTo(40);
        if (!i) {
            CHECK(tracker.initialize(frame, box));
            continue;
        }
        TargetTrack result{};
        CHECK(tracker.update(frame, result));
        CHECK(iou(result, box) > .97);
    }
}

static void translation() {
    auto background = texture(157, 231, 451);
    auto patch = texture(68, 84, 452);
    auto frame = Mat(162, 243, U8C1).roi({4, 3, 231, 157});
    TargetTracker tracker;
    TargetTrack result{};
    CHECK(!tracker.update(frame, result));
    double worst = 0, minIoU = 1, drift = 0;
    for (int i = 0; i <= 40; ++i) {
        int k = std::min(i, 40 - i);
        Rect box{34 + 4 * k, 28 + 2 * k, patch.cols, patch.rows};
        background.copyTo(frame);
        auto region = frame.roi(box);
        patch.copyTo(region);
        if (i >= 12 && i <= 16) region.roi({0, 0, 17, patch.rows}).setTo(40);
        if (!i) {
            CHECK(tracker.initialize(frame, box));
            continue;
        }
        if (!tracker.update(frame, result)) {
            std::printf("lost frame %d\n", i);
            CHECK(false);
            return;
        }
        drift = std::hypot(result.center.x - (box.x + 41.5), result.center.y - (box.y + 33.5));
        worst = std::max(worst, drift);
        minIoU = std::min(minIoU, iou(result, box));
        if (i == 21) {
            auto saved = result;
            frame.setTo(0);
            CHECK(!tracker.update(frame, result));
            CHECK(!tracker.initialize(frame, box));
            CHECK(result.inliers == saved.inliers && result.center.x == saved.center.x);
            CHECK_THROWS(tracker.update(patch, result));
        }
    }
    std::printf("translation max=%.4f px minIoU=%.5f drift=%.4f px remaining=%d\n", worst, minIoU,
                drift, result.inliers);
    CHECK(worst < .5 && minIoU > .97 && drift < .3);
    CHECK_THROWS(tracker.initialize(frame, {-1, 0, 10, 10}));
    CHECK(!tracker.initialize(patch, {1, 1, 8, 8}));
    CHECK(tracker.initialize(patch, {0, 0, patch.cols, patch.rows}));
    CHECK(tracker.update(patch, result));
}

static void rotation() {
    auto frame = texture(172, 224, 453);
    TargetTracker tracker;
    CHECK(tracker.initialize(frame, {62, 46, 101, 81}));
    double worst = 0;
    for (int i = 1; i <= 12; ++i) {
        double angle = i * 1.2, scale = 1 + .008 * i;
        auto h = getRotationMatrix2D({112, 86}, angle, scale);
        h.at<double>(0, 2) += .7 * i;
        auto view = warpAffine(frame, h, {224, 172});
        TargetTrack result{};
        if (!tracker.update(view, result)) {
            CHECK(false);
            return;
        }
        for (int j = 0; j < 4; ++j) {
            double x = j == 1 || j == 2 ? 50 : -50, y = j >= 2 ? 40 : -40;
            double a = angle * std::acos(-1.) / 180;
            double u = 112 + .7 * i + scale * (x * std::cos(a) + y * std::sin(a));
            double v = 86 + scale * (y * std::cos(a) - x * std::sin(a));
            worst = std::max(worst, std::hypot(result.corners[j].x - u, result.corners[j].y - v));
        }
    }
    std::printf("rotation + scale max corner error=%.4f px\n", worst);
    CHECK(worst < 1);
}

static void preparedTracker() {
    TargetTracker tracker;
    CHECK_THROWS(tracker.prepare());
    CHECK_THROWS(TargetTracker::workspaceBytes({0, 1}));
    for (Size size : {Size{151, 111}, Size{641, 135}, Size{153, 127}}) {
        auto frame = texture(size.height, size.width, 451);
        Rect box{15, 12, 96, 88};
        CHECK(tracker.initialize(frame, box));
        tracker.prepare();
        TargetTracker moved = std::move(tracker);
        TargetTrack result{};
        CHECK(moved.update(frame, result));
        CHECK(iou(result, box) > .99);
        CHECK(!moved.initialize(Mat::zeros(size.height, size.width, U8C1), box));
        CHECK(moved.update(frame, result));
        tracker = std::move(moved);
    }
}

int main() {
    preparedTracker();
    smallTarget();
    translation();
    rotation();
    return testResult("test_target_tracker");
}
