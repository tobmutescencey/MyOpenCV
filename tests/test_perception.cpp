#include "test_utils.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mycv/imgproc/color.hpp>
#include <mycv/imgproc/draw.hpp>
#include <mycv/imgproc/filter.hpp>
#include <mycv/perception.hpp>
#include <mycv/video/multi_tracker.hpp>

using namespace mycv;

static void checkPointSelection() {
    ObjectTracker tracker;
    Mat image = Mat::zeros(134, 270, U8C3).roi({3, 5, 250, 120});
    Scalar red(0, 0, 235);
    auto draw = [&](int x) {
        image.setTo(Scalar::all(70));
        circle(image, {x, 50}, 14, red, -1);
        circle(image, {185, 60}, 14, red, -1);
    };
    draw(40);
    CHECK(tracker.selectAt(image, {46, 55}, 0));
    auto model = tracker.model();
    auto color = model.color();
    CHECK(color && color->range.hMin > color->range.hMax && color->shape == MarkerShape::Circle);
    CHECK(model.size().width == 29 && model.size().height == 29);
    CHECK(!tracker.selectAt(image, {100, 8}, 0));
    CHECK_THROWS(tracker.selectAt(image, {-1, 3}));
    CHECK_THROWS(tracker.selectAt(image, {1, 1}, -1));
    CHECK_THROWS(tracker.update(Mat(120, 250, U8C1)));
    draw(44);
    auto result = tracker.update(image, .02);
    CHECK(tracker.report() && tracker.report()->path == ObjectPath::Color &&
          !tracker.report()->late && !tracker.report()->elapsed.count());
    CHECK(result.valid() && result.timestamp == .02 && result.track->center.x == 44);
    CHECK(result.track && result.track->corners[0].x == 30 && result.track->corners[2].y == 64);
    image.setTo(Scalar::all(70));
    rectangle(image, {36, 36}, {64, 64}, red, -1);
    CHECK(!tracker.update(image).valid());
    draw(52);
    circle(image, {52, 50}, 14, Scalar(6, 0, 130), -1);
    result = tracker.update(image);
    CHECK(result.valid() && result.track->center.x == 52 && result.state == TrackState::Reacquired);

    const char *path = "perception-color-test.mycv";
    CHECK(!std::filesystem::exists(path));
    if (std::filesystem::exists(path)) return;
    CHECK_THROWS(model.save("wrong.pgm"));
    model.save(path);
    auto loaded = TargetModel::load(path);
    CHECK(color && loaded.color() && loaded.color()->pixels == color->pixels);
    tracker.setModel(loaded);
    CHECK(!tracker.update(image).valid()); // 两个同色圆，不猜测身份
    CHECK(tracker.colorDecision() == MarkerDecision::Ambiguous);
    CHECK(tracker.colorReport() && tracker.colorReport()->candidates == 2);
    image.setTo(Scalar::all(70));
    circle(image, {110, 55}, 14, red, -1);
    result = tracker.update(image);
    CHECK(result.valid() && result.track->center.x == 110 &&
          result.state == TrackState::Reacquired);
    for (auto text :
         {"MYCV_COLOR 2 0 29 29 600 170 10 100 50", "MYCV_COLOR 1 0 29 29 900 170 10 100 50",
          "MYCV_COLOR 1 0 29 29 600 170 180 100 50", "MYCV_COLOR 1 0 29 29 600 170 10 100 50 extra",
          "MYCV_COLOR"}) {
        std::ofstream(path) << text;
        CHECK_THROWS(TargetModel::load(path));
    }
    std::filesystem::remove(path);
    image.setTo(Scalar::all(70));
    rectangle(image, {10, 10}, {43, 43}, Scalar(0, 230, 0), -1);
    CHECK(tracker.selectAt(image, {20, 20}));
    CHECK(tracker.model().color() && tracker.model().color()->shape == MarkerShape::Square);
    CHECK(tracker.update(image).valid());
    Mat blank(120, 250, U8C3, Scalar::all(70));
    for (int i = 0; i < 5; ++i)
        CHECK(!tracker.update(blank).valid());
    CHECK(!tracker.expired());
    CHECK(!tracker.update(blank).valid() && tracker.expired());
    CHECK(!tracker.update(image).valid());
    CHECK(tracker.selectAt(image, {20, 20}, 0) && !tracker.expired());
    CHECK(tracker.update(image).valid());
    auto gray = cvtColor(makeRandomBGR(100, 110, 72), COLOR_BGR2GRAY);
    CHECK(tracker.selectAt(gray, {55, 50}));
    CHECK(!tracker.model().color() && tracker.model().size().width == 64);
    CHECK(tracker.update(gray).valid());
}

static void checkPipeline() {
    constexpr Size size{120, 80};
    auto plan = MarkerDetector<>::plan(size, {}, {1});
    CHECK(plan.candidateBytes == sizeof(GeometricMarker));
    CHECK_THROWS(MarkerDetector<>(size, {}, {1, plan.bytes() - 1}));
    CHECK_THROWS(MarkerDetector<>(size, {}, {0}));
    MarkerPipeline pipeline(MarkerDetector<>(size, {}, {1, plan.bytes()}),
                            MarkerTracker(MarkerShape::Square, {20, 20}));
    Mat image = Mat::zeros(80, 120, U8C1);
    rectangle(image, {10, 10}, {30, 30}, Scalar::all(255), -1);
    int calls = 0;
    auto r = pipeline.run(
        image,
        [&](const MarkerObservation &o) {
            CHECK(o.marker && calls == 0);
            ++calls;
        },
        [&](const MarkerObservation &) {
            CHECK(calls == 1);
            ++calls;
        });
    CHECK(calls == 2 && r.candidates == 1 && !r.overflow);
    CHECK(r.elapsed().count() == 0 && !r.late);
    CHECK(r.workspacePeak > 0 && r.workspacePeak <= plan.workspaceBytes);
    auto ptr = pipeline.detector().lastMarkers().data();
    rectangle(image, {70, 10}, {90, 30}, Scalar::all(255), -1);
    r = pipeline.run(image);
    CHECK(r.overflow && r.candidates == 2 && !r.observation.marker);
    CHECK(pipeline.detector().lastMarkers().data() == ptr);
    CHECK(pipeline.detector().reservedBytes() == plan.bytes());
    CHECK_THROWS(pipeline.run(image.roi({0, 0, 80, 80})));
    rectangle(image, {70, 10}, {90, 30}, Scalar::all(0), -1);
    CHECK(pipeline.run(image).observation.state == TrackState::Reacquired);

    ColorMarkerOptions red;
    red.range = {170, 10, 100, 255, 80, 255};
    struct First {
        MarkerObservation update(const std::vector<GeometricMarker> &v) {
            if (v.empty()) return {TrackState::Lost, {}};
            return {TrackState::Tracking, v.front()};
        }
    };
    MarkerPipeline color(MarkerDetector(size, red), First{}, {false, std::chrono::nanoseconds(1)});
    Mat bgr = Mat::zeros(80, 120, U8C3);
    circle(bgr, {30, 30}, 14, Scalar(0, 0, 255), -1);
    r = color.run(bgr);
    CHECK(r.observation.marker && r.late && r.detection.count() > 0);
    CHECK_THROWS(color.run(image));
}

static void checkColorBudget() {
    Size size{160, 100};
    auto image = Mat::zeros(size.height, size.width, U8C3);
    auto red = Scalar(0, 0, 230);
    circle(image, {30, 40}, 14, red, -1);
    ObjectTrackerOptions options;
    options.buffers = {1, MarkerDetector<ColorMarkerOptions>::plan(size, {}, {1}).bytes()};
    options.association.maxMisses = 1;
    options.timing.deadline = std::chrono::nanoseconds(1);
    ObjectTracker tracker(options);
    CHECK_THROWS(tracker.prepareColor(size));
    CHECK(tracker.selectAt(image, {30, 40}, 0));
    auto model = tracker.model();
    CHECK(!tracker.colorReport() && tracker.colorDecision() == MarkerDecision::Matched);
    CHECK(tracker.colorBufferBytes() == options.buffers.maxBytes);
    circle(image, {110, 40}, 14, red, -1);
    CHECK(!tracker.update(image).valid());
    CHECK(tracker.colorReport() && tracker.colorReport()->overflow &&
          tracker.colorReport()->candidates == 2 && tracker.colorReport()->late);
    tracker.prepareColor(size);
    CHECK(!tracker.update(image).valid() && tracker.expired());
    CHECK(tracker.colorReport() && tracker.colorReport()->overflow);
    CHECK(!tracker.update(image).valid() && !tracker.colorReport());
    CHECK(tracker.report() && tracker.report()->path == ObjectPath::Expired);

    tracker.reset();
    CHECK(!tracker.ready() && tracker.colorBufferBytes() == 0);
    tracker.setModel(model);
    tracker.prepareColor(size);
    CHECK_THROWS(tracker.prepareColor({100, 100}));
    CHECK(!tracker.update(image).valid() && !tracker.expired());
    CHECK(tracker.colorReport() && tracker.colorReport()->overflow);
    circle(image, {110, 40}, 14, Scalar::all(0), -1);
    CHECK(tracker.update(image).state == TrackState::Reacquired);
    CHECK(tracker.colorDecision() == MarkerDecision::Matched);
    --options.buffers.maxBytes;
    ObjectTracker small(options);
    small.setModel(model);
    CHECK_THROWS(small.prepareColor(size));
    CHECK(small.ready() && small.colorBufferBytes() == 0);
    options.association.radius = 0;
    CHECK_THROWS(ObjectTracker{options});
}

static void checkTextureSearch() {
    ObjectTrackerOptions options;
    options.texture = {0, 2};
    CHECK_THROWS(ObjectTracker{options});
    options.texture = {1, -1};
    CHECK_THROWS(ObjectTracker{options});
    options.texture = {3, 2};
    const auto bytes = TargetTracker::workspaceBytes({264, 124});
    options.texture.maxWorkspaceBytes = bytes;
    options.timing.deadline = std::chrono::nanoseconds(1);
    ObjectTracker tracker(options);
    auto patch = blur(makeRandomBGR(48, 56, 46), {3, 3});
    Mat frame(124, 264, U8C3, Scalar::all(100));
    Rect box{12, 18, 56, 48};
    auto dst = frame.roi(box);
    patch.copyTo(dst);
    CHECK(tracker.select(frame, box));
    auto model = tracker.model();
    tracker.prepareTexture();
    tracker.prepareTexture();
    options.texture.maxWorkspaceBytes = bytes - 1;
    ObjectTracker small(options);
    CHECK_THROWS(small.prepareTexture());
    CHECK_THROWS(small.select(frame, box));
    CHECK(!small.ready());
    small.setModel(model);
    CHECK_THROWS(small.update(frame));
    CHECK(!small.report() && small.ready());
    auto step = [&](ObjectPath path, TrackState state) {
        auto result = tracker.update(frame, .25);
        CHECK(result.state == state && result.timestamp == .25);
        CHECK(result.track.has_value() == (state != TrackState::Lost));
        CHECK(tracker.report() && tracker.report()->path == path &&
              tracker.report()->state == state && !tracker.colorReport());
    };
    step(ObjectPath::OpticalFlow, TrackState::Tracking);
    CHECK(tracker.report()->late);
    frame.setTo(Scalar::all(100));
    step(ObjectPath::LocalSearch, TrackState::Lost);
    CHECK_THROWS(tracker.prepareTexture());
    step(ObjectPath::GlobalSearch, TrackState::Lost);
    patch.copyTo(dst);
    CHECK_THROWS(tracker.update(Mat(frame.rows, frame.cols, F64C1)));
    step(ObjectPath::Deferred, TrackState::Lost);
    step(ObjectPath::Deferred, TrackState::Lost);
    step(ObjectPath::GlobalSearch, TrackState::Reacquired);
    frame.setTo(Scalar::all(100));
    step(ObjectPath::LocalSearch, TrackState::Lost);
    step(ObjectPath::GlobalSearch, TrackState::Lost);
    CHECK(!tracker.expired());
    step(ObjectPath::Deferred, TrackState::Lost);
    step(ObjectPath::Deferred, TrackState::Lost);
    step(ObjectPath::GlobalSearch, TrackState::Lost);
    CHECK(tracker.expired());
    patch.copyTo(dst);
    step(ObjectPath::Expired, TrackState::Lost);
    tracker.setModel(model);
    CHECK(!tracker.expired() && !tracker.report());
    step(ObjectPath::GlobalSearch, TrackState::Reacquired);
    tracker.reset();
    CHECK(!tracker.report() && !tracker.ready());
}

int main() {
    checkTextureSearch();
    checkColorBudget();
    checkPipeline();
    checkPointSelection();
    ObjectTracker tracker;
    Mat frame = Mat::zeros(132, 280, U8C3).roi({3, 4, 264, 124});
    auto patch = blur(makeRandomBGR(48, 56, 46), {3, 3});
    auto draw = [&](int x, int y) {
        frame.setTo(Scalar::all(100));
        auto dst = frame.roi({x, y, patch.cols, patch.rows});
        patch.copyTo(dst);
    };
    Rect box{12, 18, 56, 48};
    CHECK(!tracker.ready());
    CHECK_THROWS(tracker.update(frame));
    CHECK_THROWS(tracker.model());
    CHECK(!tracker.select(frame, box));
    CHECK_THROWS(TargetModel::fromROI(frame, box));
    CHECK_THROWS(tracker.select(frame, {-1, 1, 30, 36}));
    draw(12, 18);
    CHECK(tracker.select(frame, box));
    CHECK(tracker.ready());
    auto saved = tracker.model();
    CHECK(saved.size().width == 56 && saved.size().height == 48);
    CHECK(!tracker.select(frame, {150, 10, 56, 48}));
    CHECK_THROWS(tracker.update(Mat(5, 5, U8C1)));
    CHECK_THROWS(tracker.update(frame, std::numeric_limits<double>::infinity()));
    draw(14, 19);
    auto result = tracker.update(frame, .05);
    CHECK(result.valid() && result.timestamp == .05 && result.state == TrackState::Tracking);
    CHECK(result.track && std::abs(result.track->center.x - 41.5) < 1);
    frame.setTo(Scalar::all(100));
    result = tracker.update(frame, .1);
    CHECK(!result.valid() && !result.track && result.timestamp == .1 &&
          result.state == TrackState::Lost);
    draw(164, 42);
    result = tracker.update(frame);
    CHECK(result.valid() && !result.timestamp && result.state == TrackState::Reacquired);
    CHECK(result.track && std::abs(result.track->center.x - 191.5) < 1);
    tracker.reset();
    CHECK(!tracker.ready());
    tracker.setModel(saved);
    CHECK(tracker.update(frame).valid());
    auto model = TargetModel::fromROI(frame, {164, 42, 56, 48});
    draw(16, 22);
    const char *path = "perception-test.pgm";
    CHECK(!std::filesystem::exists(path));
    if (std::filesystem::exists(path)) return 1;
    model.save(path);
    tracker.setModel(TargetModel::load(path));
    std::filesystem::remove(path);
    CHECK_THROWS(TargetModel::load(path));
    CHECK_THROWS(model.save("lossy.jpg"));
    result = tracker.update(frame);
    CHECK(result.track && std::abs(result.track->center.x - 43.5) < 1);
    // 对同一带步长输入，比对高层单目标和原有多目标接口的状态与坐标。
    draw(12, 18);
    auto gray = cvtColor(frame, COLOR_BGR2GRAY);
    MultiTargetTracker low;
    CHECK(low.add(7, gray, box));
    CHECK(tracker.select(gray, box));
    for (int i = 0; i < 8; ++i) {
        draw((i < 4 ? 12 : 150) + 2 * i, 18);
        if (i == 4) frame.setTo(Scalar::all(100));
        cvtColor(frame, gray, COLOR_BGR2GRAY);
        auto observation = low.update(gray).front();
        auto high = tracker.update(i % 2 == 0 ? gray : frame);
        CHECK(high.state == observation.state && high.valid() == observation.track.has_value());
        if (high.track && observation.track) {
            CHECK(std::abs(high.track->center.x - observation.track->center.x) < .01);
            CHECK(std::abs(high.track->center.y - observation.track->center.y) < .01);
        }
    }
    return testResult("test_perception");
}
