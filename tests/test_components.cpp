#include "test_utils.hpp"
#include <algorithm>
#include <complex>
#include <mycv/mycv.hpp>
#include <tuple>

using namespace mycv;

// 独立参考：按像素洪泛，再以质心为原点直接累计复矩。
static std::vector<ComponentStats> reference(Mat mask, int connectivity) {
    std::vector<ComponentStats> result;
    for (int y = 0; y < mask.rows; ++y) {
        for (int x = 0; x < mask.cols; ++x) {
            if (!mask.ptr(y)[x]) continue;
            std::vector<Point> q{{x, y}};
            mask.ptr(y)[x] = 0;
            double cx = 0, cy = 0;
            for (size_t i = 0; i < q.size(); ++i) {
                auto p = q[i];
                cx += p.x;
                cy += p.y;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (connectivity == 4 && dx && dy) continue;
                        int u = p.x + dx, v = p.y + dy;
                        if (u < 0 || v < 0 || u >= mask.cols || v >= mask.rows || !mask.ptr(v)[u])
                            continue;
                        mask.ptr(v)[u] = 0;
                        q.push_back({u, v});
                    }
            }
            double n = double(q.size()), radial = 0;
            cx /= n;
            cy /= n;
            std::complex<double> a{}, b{}, c{};
            for (auto p : q) {
                std::complex<double> z{p.x - cx, p.y - cy};
                radial += std::norm(z) + 1. / 6;
                a += z * z;
                b += z * z * z;
                c += z * z * z * z;
            }
            auto r = boundingRect(q);
            bool border = !r.x || !r.y || r.x + r.width == mask.cols || r.y + r.height == mask.rows;
            result.push_back({r, q.size(), cx, cy, border, radial / (n * n), std::abs(a) / (n * n),
                              std::abs(b) / std::pow(n, 2.5), std::abs(c) / (n * n * n)});
        }
    }
    return result;
}

static auto key(const ComponentStats &s) {
    auto b = s.bounds;
    return std::make_tuple(b.x, b.y, b.width, b.height, s.pixels, s.touchesBorder);
}

static void checkMemoryBounds() {
    constexpr Size size{9, 7};
    ComponentOptions opts;
    for (int connectivity : {4, 8}) {
        opts.connectivity = connectivity;
        auto mask = Mat::zeros(size.height, size.width, U8C1);
        for (int y = 0; y < mask.rows; ++y)
            for (int x = 0; x < mask.cols; ++x)
                mask.ptr(y)[x] = connectivity == 4 ? (x + y) % 2 == 0 : !(x % 2 || y % 2);
        const auto all = analyzeComponents(mask, opts);
        const auto req = componentMemory(size, opts);
        CHECK(req.bound == MemoryBound::UpperBound);
        CHECK(all.size() == (connectivity == 4 ? 32u : 20u));
        CHECK(req.outputBytes == all.size() * sizeof(ComponentStats));
        std::vector<uint8_t> memory(req.workspaceBytes + 1);
        Workspace ws(memory.data() + 1, req.workspaceBytes);
        for (size_t limit : {size_t(0), size_t(3), all.size(), all.size() + 1}) {
            auto capped = componentMemory(size, opts, limit);
            CHECK(capped.bound == MemoryBound::CapacityBound);
            CHECK(capped.workspaceBytes == req.workspaceBytes);
            std::vector<ComponentStats> out;
            out.reserve(capped.outputBytes / sizeof(ComponentStats));
            const auto capacity = out.capacity();
            CHECK(analyzeComponents(mask, out, ws, opts, limit) == all.size());
            CHECK(out.size() == std::min(limit, all.size()) && out.capacity() == capacity);
            CHECK(ws.usedBytes() == 0 && ws.peakBytes() <= req.workspaceBytes);
            for (size_t i = 0; i < out.size(); ++i)
                CHECK(key(out[i]) == key(all[i]));
            CHECK(analyzeComponents(mask, out, ws, opts, 0) == all.size() && out.empty());
        }
    }
    opts.localRadius = 3;
    auto stream = componentStreamMemory(size, opts);
    CHECK(stream.workspaceBytes == componentStreamWorkspaceBytes(size, opts));
    CHECK(stream.outputBytes == 0 && stream.bound == MemoryBound::UpperBound);
    opts.excludeBorder = true;
    opts.minPixels = 4;
    CHECK(componentMemory(size, opts).outputBytes == 8 * sizeof(ComponentStats));
    CHECK(componentMemory({1, 2}, opts).outputBytes == 0);
    opts.requiredPixel = {1, 1};
    CHECK(componentMemory(size, opts).outputBytes == sizeof(ComponentStats));
    opts.requiredPixel = {0, 1};
    CHECK(componentMemory(size, opts).outputBytes == 0);
    opts.requiredPixel = {9, 1};
    CHECK_THROWS(componentMemory(size, opts));
    CHECK_THROWS(componentMemory({9, 0}));
}

int main() {
    checkMemoryBounds();
    std::mt19937 rng(71);
    for (int connectivity : {4, 8}) {
        ComponentOptions options;
        options.connectivity = connectivity;
        for (int i = 0; i < 120; ++i) {
            int w = 1 + i % 39, h = 1 + (i * 13) % 37;
            auto mask = Mat::zeros(h + 2, w + 4, U8C1).roi({1, 1, w, h});
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    mask.ptr(y)[x] = i % 9 ? rng() % 100 < unsigned(i % 101) : (x + y) % 2;
            auto expected = reference(mask.clone(), connectivity);
            std::vector<ComponentStats> actual;
            size_t previous = SIZE_MAX;
            for (auto mode : {ComponentMode::Full, ComponentMode::Geometry, ComponentMode::Centroid,
                              ComponentMode::Basic}) {
                options.mode = mode;
                std::vector<uint8_t> buffer(componentWorkspaceBytes(w, options) + 1);
                Workspace ws(buffer.data() + 1, buffer.size() - 1);
                analyzeComponents(mask, actual, ws, options);
                CHECK(ws.allocations() == 0 && ws.peakBytes() < buffer.size());
                CHECK(actual.size() == expected.size());
                CHECK(actual.size() * sizeof(ComponentStats) <=
                      componentMemory({w, h}, options).outputBytes);
                auto less = [](const auto &a, const auto &b) { return key(a) < key(b); };
                std::sort(actual.begin(), actual.end(), less);
                std::sort(expected.begin(), expected.end(), less);
                for (size_t j = 0; j < std::min(actual.size(), expected.size()); ++j) {
                    auto a = actual[j], b = expected[j];
                    CHECK(key(a) == key(b));
                    if (mode < ComponentMode::Centroid) b.cx = b.cy = 0;
                    if (mode < ComponentMode::Geometry) b.spread = b.anisotropy = 0;
                    if (mode < ComponentMode::Full) b.h3 = b.h4 = 0;
                    CHECK(std::abs(a.cx - b.cx) < 1e-10 && std::abs(a.cy - b.cy) < 1e-10);
                    CHECK(std::abs(a.spread - b.spread) < 1e-10);
                    CHECK(std::abs(a.anisotropy - b.anisotropy) < 1e-10);
                    CHECK(std::abs(a.h3 - b.h3) < 1e-10 && std::abs(a.h4 - b.h4) < 1e-10);
                }
                CHECK(ws.peakBytes() < previous);
                previous = ws.peakBytes();
            }
        }
    }
    auto mask = Mat::zeros(7, 8, U8C1);
    mask.ptr(0)[0] = mask.ptr(1)[1] = mask.ptr(6)[7] = 255;
    mask.roi({3, 3, 2, 2}).setTo(255);
    CHECK(analyzeComponents(mask).size() == 3);
    ComponentOptions opt;
    opt.connectivity = 4;
    CHECK(analyzeComponents(mask, opt).size() == 4);
    opt.excludeBorder = true;
    opt.minPixels = 2;
    Workspace ws;
    size_t pixels = 0;
    scanComponents(
        mask, ws, [](const ComponentStats &s, void *p) { *static_cast<size_t *>(p) += s.pixels; },
        &pixels, opt);
    CHECK(pixels == 4);
    CHECK_THROWS(scanComponents(mask, ws, nullptr));
    opt.connectivity = 6;
    CHECK_THROWS(analyzeComponents(mask, opt));
    CHECK(componentWorkspaceBytes(640) == markerWorkspaceBytes(640));
    opt.connectivity = 8;
    opt.mode = static_cast<ComponentMode>(99);
    CHECK_THROWS(componentWorkspaceBytes(640, opt));
    CHECK_THROWS(analyzeComponents(mask, opt));
    opt.localRadius = 2;
    for (auto mode : {ComponentMode::Basic, ComponentMode::Centroid, ComponentMode::Geometry,
                      ComponentMode::Full}) {
        opt.mode = mode;
        std::vector<uint8_t> buffer(componentWorkspaceBytes(mask.cols, opt));
        Workspace fixed(buffer.data(), buffer.size());
        std::vector<ComponentStats> out;
        analyzeComponents(mask, out, fixed, opt);
        CHECK(out.size() == 1 && out.front().pixels == 4);
        Workspace tiny(buffer.data(), 1);
        CHECK(throwsAs<std::bad_alloc>([&] { analyzeComponents(mask, out, tiny, opt); }));
        CHECK(out.size() == 1 && out.front().pixels == 4);
    }
    return testResult("test_components");
}
