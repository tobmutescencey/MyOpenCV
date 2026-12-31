#include "test_utils.hpp"
#include <cmath>
#include <limits>
#include <mycv/calib3d/frames.hpp>
#include <mycv/perception/work_plane.hpp>

using namespace mycv;

static double error(Vec3d a, Vec3d b) {
    return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

static void frames() {
    FrameTree tree("base", LengthUnit::Millimetre);
    CHECK(tree.unit() == LengthUnit::Millimetre);
    tree.add("tool", "base", RigidTransform::fromEuler({0, 0, std::acos(-1.) / 2}, {100, 50, 20}));
    tree.add("camera", "tool", RigidTransform::fromEuler({}, {5, 10, 2}));
    tree.add("work", "base", RigidTransform::fromEuler({}, {30, 30, 2}));
    auto snapshot = tree.transform("camera", "work");
    Vec3d p{1, 2, 3}, expected{58, 26, 23};
    CHECK(error(snapshot.transformPoint(p), expected) < 1e-10);
    CHECK(error(tree.transform("work", "camera").transformPoint(expected), p) < 1e-10);
    CHECK(error(tree.transform("camera", "camera").transformPoint(p), p) == 0);
    CHECK(error(tree.transform("camera", "tool").transformPoint(p), {6, 12, 5}) < 1e-10);
    tree.update("tool", {});
    CHECK(error(tree.transform("camera", "work").transformPoint(p), {-24, -18, 3}) < 1e-10);
    CHECK(error(snapshot.transformPoint(p), expected) < 1e-10);
    CHECK_THROWS(tree.update("base", {}));
    CHECK_THROWS(tree.add("tool", "camera", {}));
    CHECK_THROWS(tree.add("camera2", "missing", {}));
    CHECK_THROWS(tree.add("", "base", {}));
    CHECK_THROWS(tree.transform("missing", "missing"));
}

static void roundTrip(double scale) {
    CameraModel camera{720, 730, 320, 240, -.13, .025, -.002, .001, .003};
    Vec3d angles{.21, -.12, .08}, offset{25 * scale, -30 * scale, 700 * scale};
    double height = 10 * scale;
    auto pose = RigidTransform::fromRodrigues(angles, offset);
    WorkPlaneLocator locator(camera, pose.inverse(), {height});
    double worst = 0;
    for (int i = -5; i <= 5; ++i)
        for (int j = -4; j <= 4; ++j) {
            Point3f point{float(i * 45 * scale), float(j * 40 * scale), float(height)};
            auto pixel = projectPoints({point}, angles, offset, camera).front();
            auto result = locator.locate(pixel);
            CHECK(result.valid());
            if (!result.valid()) continue;
            auto delta = error(*result.point, {point.x, point.y, height}) / scale;
            CHECK(delta < .0001);
            worst = std::max(worst, delta);
        }
    std::printf("scale=%g, 99 points, max error=%.8f mm\n", scale, worst);
}

int main() {
    frames();
    roundTrip(1);
    roundTrip(.001);
    CameraModel camera{500, 500, 320, 240};
    RigidTransform down({1, 0, 0, 0, -1, 0, 0, 0, -1}, {10, 20, 500});
    WorkPlaneLocator locator(camera, down);
    TargetResult target{TrackState::Reacquired, TargetTrack{{420, 190}, {}, 0}, .52};
    auto result = locator.locateTarget(target);
    CHECK(result.valid() && result.timestamp == .52 && error(*result.point, {110, 70, 0}) < 1e-9);
    target.state = TrackState::Lost;
    result = locator.locateTarget(target);
    CHECK(!result.point && result.timestamp == .52 && result.status == PlaneStatus::Lost);
    WorkPlaneLocator limited(camera, down, {0, 1e-6, 500});
    CHECK(limited.locate({320, 240}).valid());
    CHECK(limited.locate({321, 240}).status == PlaneStatus::OutOfRange);
    CHECK(locator.locate({NAN, 10}).status == PlaneStatus::InvalidRay);
    auto side = RigidTransform::fromEuler({0, std::acos(-1.) / 2, 0}, {0, 0, 1});
    CHECK(WorkPlaneLocator(camera, side).locate({320, 240}).status == PlaneStatus::Grazing);
    auto up = RigidTransform::fromEuler({}, {0, 0, 1});
    CHECK(WorkPlaneLocator(camera, up).locate({320, 240}).status == PlaneStatus::BehindCamera);
    CHECK_THROWS(WorkPlaneLocator(camera, down, {0, 0}));
    CHECK_THROWS(WorkPlaneLocator(camera, down, {0, .1, -1}));
    CHECK_THROWS(WorkPlaneLocator(CameraModel{}, down));
    return testResult("test_work_plane");
}
