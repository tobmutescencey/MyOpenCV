#include "test_utils.hpp"
#include <cmath>
#include <limits>
#include <mycv/mycv.hpp>

using namespace mycv;

template <int N> static void checkNear(Matx<double, 3, N> actual, Matx<double, 3, N> expected) {
    for (int i = 0; i < 3 * N; ++i)
        CHECK(std::abs(actual[i] - expected[i]) < 1e-10);
}

static void checkConversions(const RigidTransform &pose) {
    auto q = pose.quaternion();
    CHECK(std::abs(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z - 1) < 1e-12);
    checkNear(RigidTransform::fromQuaternion(q).rotation(), pose.rotation());
    checkNear(RigidTransform::fromEuler(pose.euler()).rotation(), pose.rotation());
    checkNear(rodrigues(pose.rotationVector()), pose.rotation());
    auto identity = pose.inverse() * pose;
    checkNear(identity.rotation(), RigidTransform().rotation());
    checkNear(identity.translation(), {});
}

int main() {
    double pi = std::acos(-1.0);
    auto a = RigidTransform::fromEuler({0, 0, pi / 2}, {10, 0, 0});
    auto b = RigidTransform::fromRodrigues({pi / 2, 0, 0}, {1, 2, 3});
    Vec3d p{0, 1, 0};
    checkNear((a * b).transformPoint(p), {8, 1, 4});
    checkNear((a * b).transformDirection(p), {0, 0, 1});
    checkNear((a * b).inverse().transformPoint({8, 1, 4}), p);
    for (double s : {1e-300, -1e300})
        checkNear(RigidTransform::fromQuaternion({s, 0, 0, s}).rotation(), a.rotation());
    checkConversions({});
    for (double sign : {-1., 1.}) {
        auto locked = RigidTransform::fromEuler({.4, sign * pi / 2, -.7});
        CHECK(locked.euler()[0] == 0);
        checkConversions(locked);
        checkConversions(RigidTransform::fromRodrigues({0, sign * (pi - 1e-9), 0}));
    }
    checkConversions(RigidTransform::fromQuaternion({0, 1, -2, 3}));
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> angle(-pi, pi);
    for (int i = 0; i < 1000; ++i) {
        Vec3d v{angle(rng), angle(rng), angle(rng)};
        auto pose = RigidTransform::fromEuler(v, {1, -4, 2});
        auto rx = RigidTransform::fromRodrigues({v[0], 0, 0});
        auto ry = RigidTransform::fromRodrigues({0, v[1], 0});
        auto rz = RigidTransform::fromRodrigues({0, 0, v[2]});
        checkNear(pose.rotation(), (rz * ry * rx).rotation());
        checkConversions(pose);
    }
    CHECK_THROWS(RigidTransform::fromQuaternion({0, 0, 0, 0}));
    CHECK_THROWS(RigidTransform::fromEuler({}, {0, std::numeric_limits<double>::infinity(), 0}));
    CHECK_THROWS(RigidTransform(Matx33d{1, 0, 0, 0, 1, 0, 0, 0, -1}));
    CHECK_THROWS(RigidTransform(Matx33d{1, 0, 0, 0, 1, 1, 0, 0, 1}));
    return testResult("test_rigid");
}
