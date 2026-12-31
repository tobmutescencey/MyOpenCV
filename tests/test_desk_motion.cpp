#include <mycv/perception.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>

int main() {
    using namespace mycv;
    PlanarMotion m;
    std::optional<MotionEstimate> state;
    for (int i = 0; i <= 60; ++i) {
        state = m.update(Point2f{float(2 * i), float(-i)}, i / 30.);
        if (bool(state) != (i >= 4)) return 1;
    }
    if (!state->forecastError || *state->forecastError > .01) return 2;
    auto p = state->predict(.5);
    if (std::hypot(p.x - 150, p.y + 75) > .01) return 3;
    if (m.update({}, 2.03) || !m.history().empty()) return 4;
    for (int i = 0; i < 30; ++i) state = m.update(Point2f{-80, 50}, 3 + .04 * i);
    if (!state || state->velocity.x || state->velocity.y || !state->forecastError ||
        *state->forecastError) return 5;
    for (double t : {5., 5., 4.})
        if (m.update(Point2f{50, 60}, t) || m.history().size() != 1) return 6;
    PlanarMotionOptions options;
    options.capacity = 8;
    PlanarMotion limited(options);
    for (int i = 0; i < 100; ++i) limited.update(Point2f{}, i * .01);
    if (limited.history().size() != 8) return 7;
    auto fails = [](auto call) {
        try { call(); } catch (const std::runtime_error &) { return true; }
        return false;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    options.capacity = 0;
    if (!fails([&] { PlanarMotion invalid(options); }) ||
        !fails([&] { m.update(Point2f{nan, 0}, 6); }) ||
        !fails([&] { m.update(Point2f{}, nan); }) ||
        !fails([&] { state->predict(-1); })) return 8;

    CameraModel camera{500, 500, 320, 240};
    std::vector<Point3f> model;
    for (int y = 0; y < 10; ++y)
        for (int x = 0; x < 12; ++x)
            model.push_back({16.f * x - 88, 16.f * y - 72, 0});
    Vec3d r{.2, -.15, .07}, t{25, -4, 680};
    auto grid = projectPoints(model, r, t, camera);
    auto pose = locateChessboard(camera, {12, 10}, 16, grid);
    if (!pose || pose->reprojection.rms > .001 || pose->reprojection.count != 120) return 9;
    WorkPlaneLocator locator(camera, pose->objectToCamera.inverse());
    auto hit = locator.locate(projectPoints({{32, -16, 0}}, r, t, camera).front());
    if (!hit.valid()) return 10;
    if (std::hypot((*hit.point)[0] - 32, (*hit.point)[1] + 16) > .01) return 11;
    grid.front().x += 25;
    if (locateChessboard(camera, {12, 10}, 16, grid)) return 12;
    grid.front().x = nan;
    if (locateChessboard(camera, {12, 10}, 16, grid)) return 13;
    grid.pop_back();
    if (locateChessboard(camera, {12, 10}, 16, grid) ||
        !fails([&] { locateChessboard(camera, {12, 10}, 0, grid); })) return 14;
}
