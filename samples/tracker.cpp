#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mycv/imgproc/filter.hpp>
#include <mycv/video/target_tracker.hpp>
#include <random>
#ifdef MYCV_MEMORY_STATS
#include "../src/core/memory_stats.hpp"
#endif
#ifdef MYCV_TRACKER_COMPARE
#include <opencv2/imgproc.hpp>
#include <opencv2/tracking.hpp>
#include <opencv2/tracking/tracking_legacy.hpp>
#endif

using namespace mycv;

struct Stats {
    int hits = 0;
    double error = 0, overlap = 0, last = -1;
    std::vector<double> times;

    void record(Rect truth, double x, double y, double w, double h) {
        ++hits;
        last = std::hypot(x + w / 2 - truth.x - truth.width * .5,
                          y + h / 2 - truth.y - truth.height * .5);
        error += last;
        double iw = std::min(x + w, double(truth.x + truth.width)) - std::max(x, double(truth.x));
        double ih = std::min(y + h, double(truth.y + truth.height)) - std::max(y, double(truth.y));
        double area = std::max(0., iw) * std::max(0., ih);
        overlap += area / (w * h + truth.width * truth.height - area);
    }
    void report(const char *name) {
        std::sort(times.begin(), times.end());
        std::printf(
            "%s hits=%d/40 meanCenter=%.4f px meanIoU=%.5f last=%.4f px P50=%.3f P95=%.3f ms\n",
            name, hits, hits ? error / hits : -1., overlap / 40, last, times[19], times[37]);
    }
};

template <class F> bool measure(Stats &stats, F run) {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    bool ok = run();
    stats.times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    return ok;
}

int main() {
    std::mt19937 rng(450);
    Mat frame(180, 320, U8C1), background(180, 320, U8C1), patch(64, 80, U8C1);
    for (auto m : {&background, &patch}) {
        for (int y = 0; y < m->rows; ++y)
            for (int x = 0; x < m->cols; ++x)
                m->ptr(y)[x] = uint8_t(rng());
        *m = blur(*m, {3, 3});
    }
    TargetTracker tracker;
    Stats lk;
#ifdef MYCV_TRACKER_COMPARE
    auto mosse = cv::legacy::TrackerMOSSE::create();
    auto kcf = cv::TrackerKCF::create();
    Stats ms, kc, prediction;
    cv::KalmanFilter filter(4, 2);
    filter.transitionMatrix =
        (cv::Mat_<float>(4, 4) << 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1);
    cv::setIdentity(filter.measurementMatrix);
    cv::setIdentity(filter.processNoiseCov, cv::Scalar::all(.01));
    cv::setIdentity(filter.measurementNoiseCov, cv::Scalar::all(.25));
    cv::setIdentity(filter.errorCovPost);
#endif
    for (int i = 0; i <= 40; ++i) {
        int k = std::min(i, 40 - i);
        Rect box{48 + 4 * k, 34 + 2 * k, patch.cols, patch.rows};
        background.copyTo(frame);
        auto region = frame.roi(box);
        patch.copyTo(region);
        if (i >= 12 && i <= 16) region.roi({0, 0, 16, patch.rows}).setTo(40);
#ifdef MYCV_TRACKER_COMPARE
        cv::Mat gray(frame.rows, frame.cols, CV_8UC1, frame.data, frame.step), bgr;
        cv::cvtColor(gray, bgr, cv::COLOR_GRAY2BGR);
        cv::Rect rect(box.x, box.y, box.width, box.height);
#endif
        if (!i) {
            if (!tracker.initialize(frame, box)) return 1;
#ifdef MYCV_TRACKER_COMPARE
            if (!mosse->init(gray, rect)) return 1;
            kcf->init(bgr, rect);
            kcf->update(bgr, rect); // 在首帧训练初始模型
            filter.statePost = (cv::Mat_<float>(4, 1) << box.x + 39.5, box.y + 31.5, 0, 0);
#endif
            continue;
        }
#ifdef MYCV_MEMORY_STATS
        detail::resetBufferPeak();
        auto before = detail::bufferStats();
#endif
        TargetTrack hit{};
        bool ok = measure(lk, [&] { return tracker.update(frame, hit); });
        if (ok) {
            double w = hit.corners[1].x - hit.corners[0].x + 1;
            double h = hit.corners[3].y - hit.corners[0].y + 1;
            lk.record(box, hit.center.x - (w - 1) / 2, hit.center.y - (h - 1) / 2, w, h);
        }
#ifdef MYCV_MEMORY_STATS
        if (i == 10) {
            auto after = detail::bufferStats();
            std::printf("frame 10 Mat allocations=%zu peak delta=%zu B\n",
                        after.allocations - before.allocations, after.peakBytes - before.liveBytes);
        }
#endif
#ifdef MYCV_TRACKER_COMPARE
        cv::Rect2d r;
        if (measure(ms, [&] { return mosse->update(gray, r); }))
            ms.record(box, r.x, r.y, r.width, r.height);
        rect = {};
        if (measure(kc, [&] { return kcf->update(bgr, rect); }))
            kc.record(box, rect.x, rect.y, rect.width, rect.height);
        // 先记录一步预测，再用本帧 LK 观测校正，避免使用未来信息。
        cv::Point2f p;
        measure(prediction, [&] {
            auto state = filter.predict();
            p = {state.at<float>(0), state.at<float>(1)};
            if (ok) filter.correct((cv::Mat_<float>(2, 1) << hit.center.x, hit.center.y));
            return true;
        });
        prediction.record(box, p.x - 39.5, p.y - 31.5, 80, 64);
#endif
    }
    lk.report("LK");
#ifdef MYCV_TRACKER_COMPARE
    ms.report("MOSSE");
    kc.report("KCF");
    prediction.report("Kalman prediction");
#endif
    return lk.hits == 40 ? 0 : 1;
}
