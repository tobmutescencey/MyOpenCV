#include <cmath>
#include <mycv/calib3d/hand_eye.hpp>
#include <mycv/core/linalg.hpp>

namespace mycv {
namespace {
double norm(Vec3d p) { return std::hypot(p[0], p[1], p[2]); }

// G_i X C_i = G_j X C_j，所以 A X = X B。
// 重算相对运动，避免保存 O(n²) 组矩阵。
template <class Visit> void pairs(const std::vector<HandEyeSample> &samples, Visit visit) {
    for (size_t i = 1; i < samples.size(); ++i) {
        auto baseToTool = samples[i].toolToBase.inverse();
        for (size_t j = 0; j < i; ++j)
            visit(baseToTool * samples[j].toolToBase,
                  samples[i].boardToCamera * samples[j].boardToCamera.inverse());
    }
}
} // namespace

std::optional<HandEyeResult> calibrateHandEye(const std::vector<HandEyeSample> &samples) {
    if (samples.size() < 3) return {};
    Mat cross = Mat::zeros(3, 3, F64C1);
    const double halfTurn = std::acos(-1.);
    pairs(samples, [&](const RigidTransform &a, const RigidTransform &b) {
        auto p = a.rotationVector(), q = b.rotationVector();
        // 半周旋转的轴符号不唯一，不用于估计旋转。
        if (norm(p) >= halfTurn - 1e-6 || norm(q) >= halfTurn - 1e-6) return;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                cross.at<double>(i, j) += p[i] * q[j];
    });
    Mat w, u, vt;
    svd(cross, w, u, vt);
    if (w.at<double>(0, 0) < 1e-12 || w.at<double>(1, 0) <= 1e-5 * w.at<double>(0, 0)) return {};
    if (determinant(u) * determinant(vt) < 0)
        for (int i = 0; i < 3; ++i)
            u.at<double>(i, 2) *= -1;
    Matx33d r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                r(i, j) += u.at<double>(i, k) * vt.at<double>(k, j);
    RigidTransform rotation(r);
    // (R_A - I) t_X = R_X t_B - t_A
    Mat normal = Mat::zeros(3, 3, F64C1), rhs = Mat::zeros(3, 1, F64C1), t;
    pairs(samples, [&](const RigidTransform &a, const RigidTransform &b) {
        auto m = a.rotation();
        auto d = rotation.transformDirection(b.translation());
        for (int i = 0; i < 3; ++i) {
            m(i, i) -= 1;
            d[i] -= a.translation()[i];
            for (int j = 0; j < 3; ++j) {
                rhs.at<double>(j, 0) += m(i, j) * d[i];
                for (int k = 0; k < 3; ++k)
                    normal.at<double>(j, k) += m(i, j) * m(i, k);
            }
        }
    });
    svd(normal, w, u, vt);
    if (w.at<double>(2, 0) <= 1e-8 * w.at<double>(0, 0) || !solve(normal, rhs, t)) return {};
    RigidTransform x(r, {t.at<double>(0, 0), t.at<double>(1, 0), t.at<double>(2, 0)});
    double angles = 0, distances = 0, count = 0;
    pairs(samples, [&](const RigidTransform &a, const RigidTransform &b) {
        auto delta = (a * x).inverse() * (x * b);
        double angle = norm(delta.rotationVector()), distance = norm(delta.translation());
        angles += angle * angle;
        distances += distance * distance;
        ++count;
    });
    return HandEyeResult{x, std::sqrt(angles / count), std::sqrt(distances / count)};
}
} // namespace mycv
