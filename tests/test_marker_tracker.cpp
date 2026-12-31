#include "marker_scene.hpp"
#include "test_utils.hpp"
#include <limits>
#include <mycv/mycv.hpp>

using namespace mycv;

static GeometricMarker marker(float x, MarkerShape shape = MarkerShape::Circle) {
    return {shape, {}, {x, 20}, 300, .8};
}

static void compareMarker(const GeometricMarker &a, const GeometricMarker &b) {
    CHECK(a.shape == b.shape && a.pixels == b.pixels && a.quality == b.quality);
    CHECK(a.center.x == b.center.x && a.center.y == b.center.y);
    CHECK(a.bounds.x == b.bounds.x && a.bounds.y == b.bounds.y &&
          a.bounds.width == b.bounds.width && a.bounds.height == b.bounds.height);
}

static void comparePipeline(bool gray, bool timed, int hidden, int gap) {
    Size size{400, 128};
    marker_scene::Scene scene(size);
    MarkerOptions options;
    options.threshold = 50;
    Mat mono(size.height, size.width, U8C1);
    std::vector<uint8_t> buffer(markerWorkspaceBytes(size.width, options));
    MarkerTiming timing{timed};
    auto replay = [&](auto detector) {
        MarkerPipeline pipeline(std::move(detector), scene.tracker, timing);
        for (int i = 0; i < scene.frames; ++i) {
            scene.draw(i, gap, i < 28 || i >= 28 + hidden);
            if (gray) {
                cvtColor(scene.image, mono, COLOR_BGR2GRAY);
                Workspace workspace(buffer.data(), buffer.size());
                detectGeometricMarkers(mono, scene.markers, workspace, options);
            } else {
                detectColorMarkers(scene.image, scene.markers, scene.workspace, scene.options);
            }
            auto reference = scene.tracker.update(scene.markers);
            int outputs = 0;
            auto check = [&](const MarkerObservation &obs) {
                CHECK(obs.state == reference.state);
                CHECK(obs.marker.has_value() == reference.marker.has_value());
                if (obs.marker && reference.marker) compareMarker(*obs.marker, *reference.marker);
                ++outputs;
            };
            auto report = pipeline.run(gray ? mono : scene.image, check);
            CHECK(outputs == 1);
            check(report.observation);
            CHECK(!report.overflow && report.candidates == scene.markers.size());
            CHECK(pipeline.tracker().decision() == scene.tracker.decision());
            const auto &markers = pipeline.detector().lastMarkers();
            CHECK(markers.size() == scene.markers.size());
            for (size_t j = 0; j < std::min(markers.size(), scene.markers.size()); ++j)
                compareMarker(markers[j], scene.markers[j]);
            if (i == 0) CHECK(report.observation.marker.has_value());
        }
        // 近处同色干扰物可进入预测半径，只有远处干扰场景能断言过期。
        if (gap > 24) CHECK(pipeline.tracker().expired() == (hidden > 5));
    };
    if (gray) replay(MarkerDetector(size, options, {2}));
    else replay(MarkerDetector(size, scene.options, {2}));
}

int main() {
    for (bool gray : {false, true}) {
        comparePipeline(gray, false, 0, 16);
        comparePipeline(gray, false, 7, 16);
        comparePipeline(gray, true, 7, 32);
    }
    MarkerTracker tracker(MarkerShape::Circle, {10, 20}, {7, 2, 2});
    for (int i = 0; i < 4; ++i)
        CHECK(!tracker.update({marker(100), marker(10, MarkerShape::Square)}).marker);
    CHECK(!tracker.expired());
    CHECK(tracker.decision() == MarkerDecision::NoMatch);
    CHECK(tracker.update({marker(10)}).state == TrackState::Tracking);
    CHECK(tracker.update({marker(16)}).state == TrackState::Tracking);
    // 预测 x=22，静止干扰离上一位置更近。
    auto found = tracker.update({marker(16), marker(22)});
    CHECK(found.marker && found.marker->center.x == 22);
    auto lost = tracker.update({marker(27), marker(29)});
    CHECK(lost.state == TrackState::Lost && !lost.marker);
    CHECK(tracker.decision() == MarkerDecision::Ambiguous);
    CHECK(!tracker.update({marker(35), marker(34)}).marker);
    auto again = tracker.update({marker(40)});
    CHECK(again.state == TrackState::Reacquired && again.marker && again.marker->center.x == 40);
    CHECK(tracker.decision() == MarkerDecision::Matched);
    found = tracker.update({marker(46), marker(52)});
    CHECK(found.state == TrackState::Tracking && found.marker && found.marker->center.x == 46);
    for (int i = 0; i < 3; ++i)
        CHECK(!tracker.update({}).marker);
    CHECK(tracker.expired() && !tracker.update({marker(70)}).marker);
    CHECK(tracker.decision() == MarkerDecision::Expired);
    tracker.reset({100, 20});
    CHECK(tracker.decision() == MarkerDecision::Waiting);
    CHECK(!tracker.expired() && tracker.update({marker(100)}).state == TrackState::Tracking);
    CHECK_THROWS(tracker.reset({std::numeric_limits<float>::infinity(), 0}));
    CHECK_THROWS(MarkerTracker(MarkerShape::Circle, {}, {0, 1, 2}));
    CHECK_THROWS(MarkerTracker(MarkerShape::Circle, {}, {1, 1, -1}));

    ColorMarkerOptions options;
    options.range = {170, 10, 100, 255, 80, 255};
    MarkerTracker sequence(MarkerShape::Circle, {25, 30});
    for (int i = 0; i < 12; ++i) {
        Mat frame = Mat::zeros(100, 160, U8C3);
        circle(frame, {130, 75}, 14, Scalar(0, 0, 220), -1);
        bool hidden = i >= 4 && i <= 6;
        if (!hidden) circle(frame, {25 + 6 * i, 30}, 14, Scalar(0, 0, 220), -1);
        auto observation = sequence.update(detectColorMarkers(frame, options));
        CHECK(observation.state == (hidden   ? TrackState::Lost
                                    : i == 7 ? TrackState::Reacquired
                                             : TrackState::Tracking));
        CHECK(hidden ? !observation.marker
                     : observation.marker && observation.marker->center.x == 25 + 6 * i);
    }
    // 两圆粘连时拒绝输出，恰好缺失 5 帧后应沿原方向恢复。
    marker_scene::Scene crossing({640, 480});
    for (int i = 0; i < crossing.frames; ++i) {
        auto target = crossing.draw(i, 16);
        auto result = crossing.process();
        if (i >= 28 && i <= 32) {
            CHECK(result.state == TrackState::Lost && !result.marker);
        } else {
            CHECK(result.marker && result.marker->center.x == target.x &&
                  result.marker->center.y == target.y);
            CHECK(result.state == (i == 33 ? TrackState::Reacquired : TrackState::Tracking));
        }
    }
    return testResult("test_marker_tracker");
}
