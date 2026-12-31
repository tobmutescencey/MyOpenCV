#include "camera_internal.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/calib3d/rigid.hpp>
#include <mycv/core/check.hpp>

namespace mycv {
RigidTransform::RigidTransform(const Matx33d &rotation, Vec3d translation)
    : r_(rotation), t_(translation) {
    Vec3d rows[3];
    for (int i = 0; i < 3; ++i) {
        MYCV_ASSERT(std::isfinite(t_[i]));
        for (int j = 0; j < 3; ++j)
            rows[i][j] = r_(i, j);
        for (int j = 0; j <= i; ++j)
            MYCV_ASSERT(std::abs(calib::dot(rows[i], rows[j]) - (i == j)) <= 1e-9);
    }
    MYCV_ASSERT(calib::dot(calib::cross(rows[0], rows[1]), rows[2]) > 0);
}

RigidTransform RigidTransform::fromRodrigues(Vec3d rvec, Vec3d t) {
    return RigidTransform(rodrigues(rvec), t);
}

RigidTransform RigidTransform::fromQuaternion(Quaterniond q, Vec3d t) {
    double scale = std::max({std::abs(q.w), std::abs(q.x), std::abs(q.y), std::abs(q.z)});
    MYCV_ASSERT(scale > 0 && std::isfinite(scale));
    double w = q.w / scale, x = q.x / scale, y = q.y / scale, z = q.z / scale;
    double s = 2 / (w * w + x * x + y * y + z * z);
    return RigidTransform({1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y),
                           s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x),
                           s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)},
                          t);
}

RigidTransform RigidTransform::fromEuler(Vec3d angles, Vec3d t) {
    double a = std::cos(angles[0]), b = std::sin(angles[0]);
    double c = std::cos(angles[1]), d = std::sin(angles[1]);
    double e = std::cos(angles[2]), f = std::sin(angles[2]);
    return RigidTransform({e * c, e * d * b - f * a, e * d * a + f * b, f * c, f * d * b + e * a,
                           f * d * a - e * b, -d, c * b, c * a},
                          t);
}

Vec3d RigidTransform::rotationVector() const { return calib::rotationVector(r_); }

Quaterniond RigidTransform::quaternion() const {
    // 选取绝对值最大的分量作为分母，避免半周旋转时除以接近零的 w。
    double trace = r_[0] + r_[4] + r_[8];
    double q[4]{1 + trace, 1 + 2 * r_[0] - trace, 1 + 2 * r_[4] - trace, 1 + 2 * r_[8] - trace};
    int k = static_cast<int>(std::max_element(q, q + 4) - q);
    q[k] = std::sqrt(q[k]) / 2;
    double s = 0.25 / q[k];
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3, l = (i + 2) % 3;
        double skew = r_(l, j) - r_(j, l);
        if (k == 0)
            q[i + 1] = s * skew;
        else if (k == i + 1)
            q[0] = s * skew;
        else
            q[i + 1] = s * (r_(i, k - 1) + r_(k - 1, i));
    }
    return {q[0], q[1], q[2], q[3]};
}

Vec3d RigidTransform::euler() const {
    double c = std::hypot(r_[0], r_[3]);
    double pitch = std::atan2(-r_[6], c);
    if (c < 1e-12) return {0, pitch, std::atan2(-r_[1], r_[4])};
    return {std::atan2(r_[7], r_[8]), pitch, std::atan2(r_[3], r_[0])};
}

Vec3d RigidTransform::transformDirection(Vec3d v) const { return calib::rotate(r_, v); }

Vec3d RigidTransform::transformPoint(Vec3d p) const {
    auto result = transformDirection(p);
    for (int i = 0; i < 3; ++i)
        result[i] += t_[i];
    return result;
}

RigidTransform RigidTransform::inverse() const {
    Matx33d rt;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            rt(i, j) = r_(j, i);
    return RigidTransform(rt, calib::rotate(rt, {-t_[0], -t_[1], -t_[2]}));
}

RigidTransform RigidTransform::operator*(const RigidTransform &other) const {
    Matx33d r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                r(i, j) += r_(i, k) * other.r_(k, j);
    return RigidTransform(r, transformPoint(other.t_));
}
} // namespace mycv
