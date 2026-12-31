#pragma once
#include <mycv/core/matx.hpp>

namespace mycv {
// 标量在前。输入自动归一化，零四元数无效。
struct Quaterniond {
    double w = 1, x = 0, y = 0, z = 0;
};

// 右手系，列向量。目标坐标 = R * 源坐标 + t。默认单位变换。
class RigidTransform {
  public:
    RigidTransform() = default;
    explicit RigidTransform(const Matx33d &rotation, Vec3d translation = {});
    static RigidTransform fromRodrigues(Vec3d rvec, Vec3d translation = {});
    static RigidTransform fromQuaternion(Quaterniond q, Vec3d translation = {});
    // (roll, pitch, yaw)，弧度，R = Rz(yaw) * Ry(pitch) * Rx(roll)。
    static RigidTransform fromEuler(Vec3d angles, Vec3d translation = {});

    Matx33d rotation() const { return r_; }
    Vec3d translation() const { return t_; }
    Vec3d rotationVector() const;
    Quaterniond quaternion() const;
    // pitch 在 [-π/2, π/2]，万向锁时约定 roll = 0。
    Vec3d euler() const;

    Vec3d transformPoint(Vec3d point) const;
    Vec3d transformDirection(Vec3d direction) const;
    RigidTransform inverse() const;
    // A * B 先应用 B，再应用 A。
    RigidTransform operator*(const RigidTransform &other) const;

  private:
    Matx33d r_{1, 0, 0, 0, 1, 0, 0, 0, 1};
    Vec3d t_{};
};
} // namespace mycv
