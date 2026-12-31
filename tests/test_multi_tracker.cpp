#include "test_utils.hpp"
#include <cmath>
#include <mycv/imgproc/filter.hpp>
#include <mycv/video/multi_tracker.hpp>

using namespace mycv;

static Mat texture(int seed) {
    Mat m(48, 56, U8C1);
    std::mt19937 rng(seed);
    for (int y = 0; y < m.rows; ++y)
        for (int x = 0; x < m.cols; ++x)
            m.ptr(y)[x] = uint8_t(rng());
    return blur(m, {3, 3});
}

static Rect draw(Mat &frame, const Mat &pattern, int x, int y) {
    Rect box{x, y, pattern.cols, pattern.rows};
    auto roi = frame.roi(box);
    pattern.copyTo(roi);
    return box;
}

static bool correct(const TargetObservation &obs, Rect box) {
    return obs.track && std::hypot(obs.track->center.x - box.x - (box.width - 1) * .5,
                                   obs.track->center.y - box.y - (box.height - 1) * .5) < 1;
}

static void recovery() {
    MultiTargetTracker targets;
    Mat frame(124, 264, U8C1, 100);
    auto patch = texture(460);
    auto start = draw(frame, patch, 12, 18);
    CHECK(targets.add(17, frame, start));
    CHECK(!targets.add(17, frame, start));
    CHECK(!targets.add(18, frame, {150, 10, 56, 48}));
    frame.setTo(100);
    auto jump = draw(frame, patch, 54, 27);
    auto local = targets.update(frame);
    CHECK(local.size() == 1 && local[0].state == TrackState::Reacquired && correct(local[0], jump));
    for (int i = 0; i < 5; ++i) {
        frame.setTo(100);
        draw(frame, texture(200 + i), 54, 27);
        auto lost = targets.update(frame);
        CHECK(lost[0].state == TrackState::Lost && !lost[0].track);
    }
    frame.setTo(100);
    auto far = draw(frame, patch, 207, 75);
    auto global = targets.update(frame);
    CHECK(global[0].state == TrackState::Reacquired && correct(global[0], far));
    CHECK(targets.update(frame)[0].state == TrackState::Tracking);
    CHECK_THROWS(targets.update(patch));
    CHECK(targets.remove(17) && !targets.remove(17));
    CHECK(targets.update(frame).empty());
}

static void crossing() {
    Mat frame(128, 232, U8C1, 80);
    auto a = texture(461), b = texture(462);
    // 两个目标共享左侧纹理。交叉时 B 在前，A 完全被遮挡一帧。
    auto shared = b.roi({0, 0, 20, 48});
    a.roi({0, 0, 20, 48}).copyTo(shared);
    MultiTargetTracker targets;
    int wrong = 0, absent = 0, firstBack = -1, visible = 0;
    for (int i = 0; i <= 36; ++i) {
        frame.setTo(80);
        auto left = draw(frame, a, 16 + 4 * i, 40);
        auto right = draw(frame, b, 160 - 4 * i, 40);
        if (!i) {
            CHECK(targets.add(42, frame, right));
            CHECK(targets.add(7, frame, left));
            continue;
        }
        auto observations = targets.update(frame);
        CHECK(observations.size() == 2 && observations[0].id == 7 && observations[1].id == 42);
        auto &rear = observations[0], &front = observations[1];
        if (i == 18) CHECK(!rear.track);
        if (rear.track) {
            ++visible;
            wrong += !correct(rear, left);
            if (i > 18 && firstBack < 0) firstBack = i;
        } else
            ++absent;
        if (front.track) {
            ++visible;
            wrong += !correct(front, right);
        }
        if (i == 36) CHECK(correct(rear, left) && correct(front, right));
    }
    std::printf("crossing outputs=%d/72 wrong=%d rearLost=%d firstBack=%d\n", visible, wrong,
                absent, firstBack);
    CHECK(wrong == 0 && visible >= 55 && firstBack > 18 && firstBack <= 26);
}

static void ambiguous() {
    Mat frame(120, 250, U8C1, 80);
    auto patch = texture(463);
    MultiTargetTracker targets;
    CHECK(targets.add(1, frame, draw(frame, patch, 10, 25)));
    CHECK(targets.add(2, frame, draw(frame, patch, 180, 25)));
    frame.setTo(80);
    targets.update(frame);
    draw(frame, patch, 90, 25);
    auto obs = targets.update(frame);
    CHECK(!obs[0].track && !obs[1].track);
}

int main() {
    recovery();
    crossing();
    ambiguous();
    return testResult("test_multi_tracker");
}
