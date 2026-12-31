#include "../calib3d/camera_internal.hpp"
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/perception/work_plane.hpp>

namespace mycv {
WorkPlaneLocator::WorkPlaneLocator(CameraModel camera, RigidTransform cameraToWork,
                                   WorkPlaneOptions options)
    : camera_(camera), cameraToWork_(cameraToWork), options_(options) {
    calib::validate(camera);
    MYCV_ASSERT(std::isfinite(options.height));
    MYCV_ASSERT(options.minCosine > 0 && options.minCosine <= 1);
    MYCV_ASSERT(std::isfinite(options.maxDistance) && options.maxDistance >= 0);
}

PlaneResult WorkPlaneLocator::locate(Point2f pixel, std::optional<double> timestamp) const {
    MYCV_ASSERT(!timestamp || std::isfinite(*timestamp));
    auto fail = [&](PlaneStatus status) { return PlaneResult{status, {}, timestamp}; };
    calib::XY q;
    if (!std::isfinite(pixel.x) || !std::isfinite(pixel.y) || !calib::unproject(camera_, pixel, q))
        return fail(PlaneStatus::InvalidRay);
    auto ray = cameraToWork_.transformDirection({q.x, q.y, 1});
    double norm = std::hypot(ray[0], ray[1], ray[2]);
    if (!std::isfinite(norm) || norm == 0) return fail(PlaneStatus::InvalidRay);
    if (std::abs(ray[2]) / norm < options_.minCosine) return fail(PlaneStatus::Grazing);
    auto origin = cameraToWork_.translation();
    double depth = (options_.height - origin[2]) / ray[2];
    if (depth <= 0) return fail(PlaneStatus::BehindCamera);
    double distance = depth * norm;
    if (!std::isfinite(distance) || (options_.maxDistance && distance > options_.maxDistance))
        return fail(PlaneStatus::OutOfRange);
    Vec3d point{origin[0] + depth * ray[0], origin[1] + depth * ray[1], options_.height};
    if (!std::isfinite(point[0]) || !std::isfinite(point[1])) return fail(PlaneStatus::OutOfRange);
    return {PlaneStatus::Located, point, timestamp};
}

PlaneResult WorkPlaneLocator::locateTarget(const TargetResult &target) const {
    if (!target.valid()) return {PlaneStatus::Lost, {}, target.timestamp};
    return locate(target.track->center, target.timestamp);
}
} // namespace mycv
