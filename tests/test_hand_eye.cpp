#include "test_utils.hpp"
#include <cmath>
#include <mycv/calib3d/hand_eye.hpp>

using namespace mycv;
static double norm(Vec3d v) { return std::hypot(v[0], v[1], v[2]); }

int main() {
    auto x = RigidTransform::fromEuler({.12, -.27, .43}, {80, -15, 36});
    auto board = RigidTransform::fromEuler({.07, .16, .03}, {210, 120, 850});
    std::vector<HandEyeSample> samples;
    auto add = [&](RigidTransform g) { samples.push_back({g, (g * x).inverse() * board}); };
    add({});
    add(RigidTransform::fromEuler({.4, 0, 0}, {10, 20, 30}));
    CHECK(!calibrateHandEye(samples));
    add(RigidTransform::fromEuler({0, -.5, 0}, {20, 80, -40}));
    auto three = calibrateHandEye(samples);
    CHECK(three && norm((three->cameraToTool.inverse() * x).translation()) < 1e-8);
    for (int i = 0; i < 12; ++i)
        add(RigidTransform::fromEuler({.4 * std::sin(i), .3 * std::cos(i), .08 * i},
                                      {40 * std::cos(i), 50 * std::sin(i), i * 5.}));
    auto exact = calibrateHandEye(samples);
    CHECK(exact && exact->translationRms < 1e-9 && exact->rotationRms < 1e-9);
    for (size_t i = 0; i < samples.size(); ++i) {
        double s = std::sin(i), c = std::cos(i);
        auto noise = RigidTransform::fromEuler({.0001 * s, -.0001 * c, 0}, {.02 * c, .02 * s, 0});
        samples[i].boardToCamera = samples[i].boardToCamera * noise;
    }
    auto noisy = calibrateHandEye(samples);
    CHECK(noisy);
    if (noisy) {
        auto delta = x.inverse() * noisy->cameraToTool;
        CHECK(norm(delta.translation()) < .5 && norm(delta.rotationVector()) < .001);
        auto held = RigidTransform::fromEuler({-.2, -.25, .6}, {60, -30, 20});
        auto recovered = held * noisy->cameraToTool * (held * x).inverse() * board;
        double error = norm((board.inverse() * recovered).translation());
        CHECK(error < .5);
        std::printf("translation=%.6f mm, rotation=%.8f rad, held-out=%.6f mm\n",
                    norm(delta.translation()), norm(delta.rotationVector()), error);
    }
    CHECK_THROWS(calibrateHandEyeRansac(samples, 0, 1));
    CHECK_THROWS(calibrateHandEyeRansac(samples, .01, -1));
    auto clean = calibrateHandEyeRansac(samples, .002, .8);
    CHECK(clean && clean->inliers.size() == samples.size());
    samples[1].boardToCamera = samples[1].boardToCamera * RigidTransform::fromEuler({.3, 0, 0});
    samples[6].boardToCamera = samples[6].boardToCamera * RigidTransform::fromEuler({}, {0, 15, 0});
    std::swap(samples[9].boardToCamera, samples[12].boardToCamera);
    auto robust = calibrateHandEyeRansac(samples, .002, .8);
    CHECK(robust);
    if (robust) {
        CHECK(robust->inliers == std::vector<int>({0, 2, 3, 4, 5, 7, 8, 10, 11, 13, 14}));
        auto delta = x.inverse() * robust->calibration.cameraToTool;
        CHECK(norm(delta.translation()) < .5 && norm(delta.rotationVector()) < .001);
        CHECK(norm((board.inverse() * robust->boardToBase).translation()) < .5);
        std::printf("robust inliers=%zu translation=%.6f mm angle=%.8f rad\n",
                    robust->inliers.size(), norm(delta.translation()), norm(delta.rotationVector()));
    }
    CHECK(!calibrateHandEyeRansac(samples, 1e-9, 1e-9));
    samples.clear();
    for (int i = 0; i < 6; ++i) add(RigidTransform::fromEuler({}, {i * 10., 0, 0}));
    CHECK(!calibrateHandEye(samples));
    samples.clear();
    for (int i = 0; i < 6; ++i) add(RigidTransform::fromEuler({0, 0, .2 * i}, {i * 10., 0, 0}));
    CHECK(!calibrateHandEye(samples));
    CHECK(!calibrateHandEyeRansac(samples, .01, 1));
    return testResult("test_hand_eye");
}
