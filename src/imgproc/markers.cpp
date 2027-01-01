#include "../core/workspace.hpp"
#include "component_memory.hpp"
#include "hsv.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/components.hpp>
#include <mycv/imgproc/markers.hpp>

namespace mycv {
namespace {
ComponentOptions componentOptions(const MarkerOptions &o) {
    MYCV_ASSERT(o.minQuality >= 0 && o.minQuality <= 1);
    return {o.threshold, o.dark, o.minPixels, o.localRadius, o.minContrast, 8, true};
}

ComponentOptions colorComponents(const ColorMarkerOptions &o) {
    detail::validateHsvRange(o.range, o.lighting);
    MYCV_ASSERT(o.minPixels > 0 && o.minPixels <= o.maxPixels && o.maxAspect >= 1);
    MYCV_ASSERT(o.minQuality >= 0 && o.minQuality <= 1);
    MYCV_ASSERT(o.circleAnisotropyLimit > 0 && std::isfinite(o.circleAnisotropyLimit));
    MYCV_ASSERT(!o.shape || (*o.shape >= MarkerShape::Circle && *o.shape <= MarkerShape::Triangle));
    ComponentOptions components;
    components.minPixels = o.minPixels;
    components.excludeBorder = true;
    components.requiredPixel = o.requiredPixel;
    return components;
}

struct MarkerCollector {
    std::vector<GeometricMarker> &out;
    double minQuality;
    const ColorMarkerOptions *filter = nullptr;
    size_t limit = std::numeric_limits<size_t>::max();
    size_t used = 0;
};

void classify(const ComponentStats &r, void *context) {
    auto &collector = *static_cast<MarkerCollector *>(context);
    if (auto filter = collector.filter) {
        int w = r.bounds.width, h = r.bounds.height;
        if (r.pixels > filter->maxPixels || std::max(w, h) > filter->maxAspect * std::min(w, h))
            return;
    }
    double n = double(r.pixels), spread = r.spread, anisotropy = r.anisotropy;
    double h3 = r.h3, h4 = r.h4;
    // 小三角形的整行像素取舍对二阶矩影响较大，按线性尺度放宽。
    double limit = spread < .18 ? .012 : .012 + .12 / std::sqrt(n);
    if (spread < .1625 && collector.filter) limit = collector.filter->circleAnisotropyLimit;
    if (anisotropy > limit) return;
    // 三类的径向二阶矩范围互不重叠。以最接近判定边界的一项决定余量。
    MarkerShape shape;
    double deviation;
    if (spread < .1625) {
        shape = MarkerShape::Circle;
        deviation = std::max({std::abs(spread - .159155) / .003, h3 / .007, h4 / .004});
    } else if (spread < .18) {
        shape = MarkerShape::Square;
        deviation =
            std::max({std::abs(spread - 1. / 6) / .005, h3 / .008, std::abs(h4 - 1. / 60) / .005});
    } else {
        shape = MarkerShape::Triangle;
        deviation =
            std::max({std::abs(spread - .19245) / .009, std::abs(h3 - .06754) / .015, h4 / .012});
    }
    if (deviation >= 1) return;
    if (collector.filter && collector.filter->shape && shape != *collector.filter->shape) return;
    double quality = 1 - std::max(deviation, anisotropy / limit);
    if (quality < collector.minQuality) return;
    if (collector.used >= collector.limit) {
        ++collector.used;
        return;
    }
    GeometricMarker marker{shape, r.bounds, {float(r.cx), float(r.cy)}, r.pixels, quality};
    if (collector.used < collector.out.size())
        collector.out[collector.used] = marker;
    else
        collector.out.push_back(marker);
    ++collector.used;
}
} // namespace

MemoryRequirement markerMemory(Size size, const MarkerOptions &options, size_t limit) {
    auto components = componentOptions(options);
    return detail::componentResults<GeometricMarker>(
        size, components, componentWorkspaceBytes(size.width, components), limit);
}

size_t markerWorkspaceBytes(int width) { return markerWorkspaceBytes(width, {}); }

size_t markerWorkspaceBytes(int width, const MarkerOptions &options) {
    return componentWorkspaceBytes(width, componentOptions(options));
}

void detectGeometricMarkers(const Mat &gray, std::vector<GeometricMarker> &out,
                            Workspace &workspace, const MarkerOptions &options) {
    detectGeometricMarkers(gray, out, workspace, options, std::numeric_limits<size_t>::max());
}

size_t detectGeometricMarkers(const Mat &gray, std::vector<GeometricMarker> &out,
                              Workspace &workspace, const MarkerOptions &options, size_t limit) {
    MarkerCollector collector{out, options.minQuality, nullptr, limit};
    scanComponents(gray, workspace, classify, &collector, componentOptions(options));
    out.resize(std::min(limit, collector.used));
    return collector.used;
}

std::vector<GeometricMarker> detectGeometricMarkers(const Mat &gray, const MarkerOptions &options) {
    Workspace workspace;
    std::vector<GeometricMarker> out;
    detectGeometricMarkers(gray, out, workspace, options);
    return out;
}

static size_t colorWorkspace(Size size, const ComponentOptions &components) {
    size_t bytes = componentStreamWorkspaceBytes(size, components);
    MYCV_ASSERT(bytes <= std::numeric_limits<size_t>::max() - size_t(size.width));
    return bytes + size.width;
}

size_t colorMarkerWorkspaceBytes(Size size, const ColorMarkerOptions &options) {
    return colorWorkspace(size, colorComponents(options));
}

MemoryRequirement colorMarkerMemory(Size size, const ColorMarkerOptions &options, size_t limit) {
    auto components = colorComponents(options);
    return detail::componentResults<GeometricMarker>(size, components,
                                                     colorWorkspace(size, components), limit);
}

void detectColorMarkers(const Mat &bgr, std::vector<GeometricMarker> &out, Workspace &workspace,
                        const ColorMarkerOptions &options) {
    detectColorMarkers(bgr, out, workspace, options, std::numeric_limits<size_t>::max());
}

size_t detectColorMarkers(const Mat &bgr, std::vector<GeometricMarker> &out, Workspace &workspace,
                          const ColorMarkerOptions &options, size_t limit) {
    MYCV_ASSERT(!bgr.empty() && bgr.type == U8C3);
    MarkerCollector collector{out, options.minQuality, &options, limit};
    auto components = colorComponents(options);
    std::pmr::vector<uint8_t> row(WorkspaceAccess::get(workspace));
    row.resize(bgr.cols);
    ComponentStream stream({bgr.cols, bgr.rows}, workspace, classify, &collector, components);
    for (int y = 0; y < bgr.rows; ++y) {
        detail::hsvMaskRow(bgr.ptr(y), row.data(), bgr.cols, options.range, options.lighting);
        stream.pushRow(row.data(), row.size());
    }
    stream.finish();
    out.resize(std::min(limit, collector.used));
    return collector.used;
}

std::vector<GeometricMarker> detectColorMarkers(const Mat &bgr, const ColorMarkerOptions &options) {
    Workspace workspace;
    std::vector<GeometricMarker> out;
    detectColorMarkers(bgr, out, workspace, options);
    return out;
}
} // namespace mycv
