// 单线程内存基准。用同一计数器观察 Mat、容器和工作空间在同一时刻的存活量。
#include "../src/core/memory_stats.hpp"
#include "marker_scene.hpp"
#include "perception_scene.hpp"
#include "test_utils.hpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mycv/mycv.hpp>
#include <new>

namespace {
// 不在分配回调里创建容器。块头保留原地址和请求长度，统计不含块头和对齐填充。
struct Header {
    void *base;
    size_t bytes;
};
std::atomic<size_t> live{0}, peak{0}, calls{0}, requested{0};

void *allocate(size_t n, size_t alignment) {
    alignment = std::max(alignment, alignof(Header));
    if (n > std::numeric_limits<size_t>::max() - sizeof(Header) - alignment) throw std::bad_alloc();
    size_t space = n + alignment;
    void *base = std::malloc(sizeof(Header) + space);
    if (!base) throw std::bad_alloc();
    void *ptr = static_cast<char *>(base) + sizeof(Header);
    std::align(alignment, std::max(n, size_t{1}), ptr, space);
    new (static_cast<char *>(ptr) - sizeof(Header)) Header{base, n};
    ++calls;
    requested += n;
    size_t current = (live += n);
    size_t old = peak.load();
    while (old < current && !peak.compare_exchange_weak(old, current)) {
    }
    return ptr;
}

void release(void *ptr) noexcept {
    if (!ptr) return;
    auto h = reinterpret_cast<Header *>(static_cast<char *>(ptr) - sizeof(Header));
    live -= h->bytes;
    std::free(h->base);
}
} // namespace

void *operator new(size_t n) { return allocate(n, __STDCPP_DEFAULT_NEW_ALIGNMENT__); }
void *operator new(size_t n, std::align_val_t a) { return allocate(n, size_t(a)); }
void *operator new[](size_t n) { return ::operator new(n); }
void *operator new[](size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete[](void *p) noexcept { release(p); }
void operator delete[](void *p, size_t) noexcept { release(p); }
void operator delete[](void *p, std::align_val_t) noexcept { release(p); }
void operator delete[](void *p, size_t, std::align_val_t) noexcept { release(p); }
void operator delete(void *p) noexcept { release(p); }
void operator delete(void *p, size_t) noexcept { release(p); }
void operator delete(void *p, std::align_val_t) noexcept { release(p); }
void operator delete(void *p, size_t, std::align_val_t) noexcept { release(p); }

namespace {
using namespace mycv;

// 每个场景只保留它自己的输入、输出和状态。Mat 计数是总计的子集。
size_t baseline;
template <class F> void measure(const char *name, const Mat &src, F run) {
    const size_t start = live.load();
    auto before = detail::bufferStats();
    detail::resetBufferPeak();
    peak = start;
    calls = requested = 0;
    run();
    auto after = detail::bufferStats();
    const size_t end = live.load(), high = peak.load();
    CHECK(high >= start && high >= end);
    CHECK(high - baseline >= after.peakBytes);
    CHECK(calls >= after.allocations - before.allocations);
    std::printf("%s,%dx%d,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n", name, src.cols, src.rows,
                start - baseline, high - baseline, end - baseline, high - start, calls.load(),
                requested.load(), before.liveBytes, after.peakBytes,
                after.allocations - before.allocations);
}

void images(int w, int h) {
    auto gray = cvtColor(makeRandomBGR(h, w, 317), COLOR_BGR2GRAY);
    // 一张带边界的标记图、两行双向梯度和三行幅值。输入交叠也不需要快照。
    const size_t cannyBytes = size_t(h + 2) * (w + 2) + 8 * w + 12 * (w + 2);
    {
        Mat dst(h, w, U8C1);
        measure("sobel", gray, [&] { sobel(gray, dst, 1, 0); });
        measure("median5", gray, [&] { medianBlur(gray, dst, 5); });
        measure("gaussian5", gray, [&] { gaussianBlur(gray, dst, {5, 5}, 1.2); });
        measure("canny_noise", gray, [&] { canny(gray, dst, 50, 150); });
        CHECK(requested <= cannyBytes);
        measure("canny_mixed_l2", gray, [&] { canny(gray, dst, 40, 400, true); });
        CHECK(requested <= cannyBytes);
        measure("canny_strong_only", gray, [&] { canny(gray, dst, 50, 50); });
        CHECK(requested <= cannyBytes);
        Workspace work;
        measure("blur5_cold", gray, [&] { blur(gray, dst, {5, 5}, work); });
        CHECK(requested >= work.reservedBytes() && work.reservedBytes() > 0);
        measure("blur5_warm", gray, [&] { blur(gray, dst, {5, 5}, work); });
        CHECK(calls == 0);
        measure("blur5_inplace", dst, [&] { blur(dst, dst, {5, 5}, work); });
        work.release();
        gray.copyTo(dst);
        measure("canny_inplace", dst, [&] { canny(dst, dst, 50, 150); });
        CHECK(requested <= cannyBytes);
    }
    measure("fast", gray, [&] { CHECK(!fast(gray, 20).empty()); });
    // 三种基准尺寸下，选点、缩放与描述的额外峰值应低于两张 8U 图。
    const size_t start = live.load(), budget = 2 * size_t(w) * h;
    measure("orb_single", gray, [&] { CHECK(orb(gray, 100, 1.2, 1).points.size() == 100); });
    CHECK(peak - start < budget);
    measure("orb", gray, [&] { CHECK(!orb(gray).points.empty()); });
    CHECK(peak - start < budget);
    {
        auto smooth = gaussianBlur(gray, {5, 5}, 1.2);
        measure("orb_smooth", smooth, [&] { CHECK(!orb(smooth).points.empty()); });
    }
    measure("corners180", gray,
            [&] { CHECK(goodFeaturesToTrack(gray, 180, .01, 10).size() == 180); });
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            gray.ptr(y)[x] = ((x / 2 + y / 2) % 2) * 255;
    measure("dense180", gray,
            [&] { CHECK(goodFeaturesToTrack(gray, 180, .01, 10).size() == 180); });
    {
        // 隔列掩码使每段只含一个点，覆盖无法合并时的分批上界。
        Mat mask(h, w, U8C1);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                mask.ptr(y)[x] = x % 2;
        measure("dense_stripes", gray,
                [&] { CHECK(goodFeaturesToTrack(gray, 180, .01, 10, mask).size() == 180); });
    }
    gray.setTo(0);
    measure("orb_blank", gray, [&] { CHECK(orb(gray).points.empty()); });
    Mat dst(h, w, U8C1);
    measure("canny_blank", gray, [&] { canny(gray, dst, 50, 150); });
    CHECK(requested <= cannyBytes);
}

void reduction(int w, int h) {
    auto src = makeRandomBGR(h, w, 317);
    Mat out(h / 2, w / 2, U8C1);
    measure("gray_then_down", src, [&] { pyrDown(cvtColor(src, COLOR_BGR2GRAY), out); });
    Workspace work;
    measure("fused_cold", src, [&] { pyrDownGray(src, out, work); });
    CHECK(requested >= work.reservedBytes() && work.reservedBytes() > 0);
    measure("fused_warm", src, [&] { pyrDownGray(src, out, work); });
    CHECK(calls == 0);
    CHECK(norm(out, pyrDown(cvtColor(src, COLOR_BGR2GRAY)), NORM_INF) == 0);
}

void fixedBuffers(int w, int h) {
    auto src = makeRandomBGR(h, w, 317);
    auto gray = cvtColor(src, COLOR_BGR2GRAY);
    Mat dst;
    std::vector<std::byte> storage(80 * w);
    Workspace fixed(storage.data(), storage.size());
    auto check = [&](const char *name, Size size, int type, size_t bytes, auto run) {
        dst.create(size.height, size.width, type);
        fixed.release();
        measure(name, src, run);
        CHECK(calls == 0 && fixed.allocations() == 0 && fixed.peakBytes() == bytes);
    };
    check("blur5_fixed", {w, h}, U8C1, 32 * w, [&] { blur(gray, dst, {5, 5}, fixed); });
    check("blur5_bgr_fixed", {w, h}, U8C3, 80 * w, [&] { blur(src, dst, {5, 5}, fixed); });
    Size scaled{w / 2 + 1, h / 2};
    check("resize_fixed", scaled, U8C3, 8 * (scaled.width + scaled.height),
          [&] { resize(src, dst, scaled, fixed); });
    check("fused_fixed", {w / 2, h / 2}, U8C1, 21 * w, [&] { pyrDownGray(src, dst, fixed); });
}

void externalImage(int w, int h) {
    auto src = cvtColor(makeRandomBGR(h, w, 317), COLOR_BGR2GRAY);
    std::vector<uint8_t> pixels(size_t(w + 7) * h, 42);
    std::vector<std::byte> scratch(32 * w);
    Workspace work(scratch.data(), scratch.size());
    Mat dst;
    measure("blur5_external", src, [&] {
        dst = Mat::wrap(h, w, U8C1, pixels.data(), pixels.size(), w + 7);
        blur(src, dst, {5, 5}, work);
    });
    CHECK(calls == 0 && dst.data == pixels.data());
    CHECK(norm(dst, blur(src, {5, 5}), NORM_INF) == 0);
    for (int y = 0; y < h; ++y)
        CHECK(dst.ptr(y)[w] == 42);
}

void flow(int w, int h) {
    auto gray = cvtColor(makeRandomBGR(h, w + 3, 317), COLOR_BGR2GRAY);
    auto src = gaussianBlur(gray, {5, 5}, 1.2);
    gray.release();
    auto a = src.colRange(0, w), b = src.colRange(3, w + 3);
    auto points = goodFeaturesToTrack(a, 180, .01, 10);
    CHECK(points.size() == 180);
    std::vector<Point2f> next;
    std::vector<uint8_t> status;
    std::vector<float> errors;
    Workspace work;
    auto track = [&] { calcOpticalFlowPyrLK(a, b, points, next, status, errors, work); };
    measure("lk_cold", a, track);
    measure("lk_warm", a, track);
    auto warmCalls = calls.load();
    work.release();
    std::vector<std::byte> storage(20 * w);
    Workspace fixed(storage.data(), storage.size());
    measure("lk_fixed", a,
            [&] { calcOpticalFlowPyrLK(a, b, points, next, status, errors, fixed); });
    CHECK(calls == warmCalls && fixed.allocations() == 0 && fixed.peakBytes() == storage.size());
    const size_t pixels = size_t(w) * h * 42 / 64; // 两帧，各三层，宽高均为 8 的倍数。
    LKCache cache(pixels);
    auto cached = [&] { calcOpticalFlowPyrLK(a, b, points, next, status, errors, fixed, cache); };
    measure("lk_cache_init", a, cached);
    CHECK(cache.pixelBytes() == pixels);
    measure("lk_cache_warm", a, cached);
    CHECK(calls == 0 && requested == 0);
    cache.release();
    std::vector<uint8_t> buffer(pixels);
    // 输出只预留容量，外部缓存和固定工作空间均未使用过。
    next.clear();
    status.clear();
    errors.clear();
    Workspace fresh(storage.data(), storage.size());
    LKCache external(buffer.data(), buffer.size());
    auto borrowed = [&] {
        calcOpticalFlowPyrLK(a, b, points, next, status, errors, fresh, external);
    };
    measure("lk_external_init", a, borrowed);
    CHECK(calls == 0 && requested == 0 && external.pixelBytes() == pixels);
    measure("lk_external_warm", a, borrowed);
    CHECK(calls == 0 && requested == 0);
    external.release();
    fresh.release();
    borrowed();
    CHECK(calls == 0 && requested == 0);
    CHECK(std::count(status.begin(), status.end(), 1) > 90);
}

void video(int w, int h, bool external) {
    auto src = gaussianBlur(makeRandomBGR(h, w + 3, 317), {5, 5}, 1.2);
    auto a = src.colRange(0, w), b = src.colRange(3, w + 3);
    if (!external) measure("motion", a, [&] { CHECK(!estimateGlobalMotion(a, b).empty()); });
    std::vector<uint8_t> pixels(external ? VideoStabilizer::requiredPixelBytes({w, h}) : 0);
    std::vector<std::byte> scratch(external ? 20 * w : 0);
    Workspace fixed(scratch.data(), scratch.size());
    auto stab = external ? VideoStabilizer(pixels.data(), pixels.size()) : VideoStabilizer();
    Mat dst;
    auto process = [&](const Mat &frame) {
        if (external)
            stab.process(frame, dst, fixed);
        else
            stab.process(frame, dst);
    };
    measure(external ? "external_first" : "first", a, [&] { process(a); });
    measure(external ? "external_second" : "second", b, [&] { process(b); });
    if (external) CHECK(requested < size_t(w) * h);
    CHECK(!stab.correction().empty());
    process(a);
    const size_t state = live.load();
    measure(external ? "external_tracking" : "tracking", b, [&] { process(b); });
    // 合成平移序列的申请次数回归，给不同标准库的容器增长策略留余量。
    CHECK(calls <= 120);
    CHECK(!stab.correction().empty());
    CHECK(live == state);
    for (int i = 0; i < 10; ++i) {
        process(i % 2 ? b : a);
        CHECK(live == state);
    }
    src.setTo(0);
    measure(external ? "external_cut" : "cut", a, [&] { process(a); });
    CHECK(calls <= 120);
    // 固定平移纹理的原图回退，原 720p 峰值增量为 1,230,880 B。
    if (w == 1280 && h == 720) CHECK(peak.load() - state < 512 * 1024);
    CHECK(stab.correction().empty());
    measure(external ? "external_blank" : "blank", b, [&] { process(b); });
    CHECK(stab.correction().empty());
    if (external) CHECK(stab.workspace().allocations() == 0);
    measure(external ? "external_reset" : "reset", a, [&] { stab.reset(); });
    if (external) CHECK(fixed.allocations() == 0 && fixed.peakBytes() == scratch.size());
    CHECK(stab.workspace().reservedBytes() == 0);
}
void endurance(bool texture) {
    Mat frame(120, 192, U8C3);
    auto patch = blur(makeRandomBGR(48, 56, 46), {3, 3});
    ObjectTracker tracker;
    auto draw = [&](int x) {
        frame.setTo(Scalar::all(100));
        if (x < 0) return;
        if (texture) {
            auto dst = frame.roi({x, 36, 56, 48});
            patch.copyTo(dst);
        } else {
            circle(frame, {x + 28, 60}, 14, Scalar(15, 20, 210), -1);
        }
    };
    draw(40);
    bool selected = texture ? tracker.select(frame, {40, 36, 56, 48})
                            : tracker.selectAt(frame, {68, 60}, 0);
    CHECK(selected);
    if (!selected) return;
    if (texture) tracker.prepareTexture();
    double worst = 0;
    auto check = [&](const TargetResult &r, int x, TrackState state) {
        CHECK(r.state == state && r.valid() == (x >= 0));
        if (r.valid()) {
            auto center = r.track->center;
            double error = std::hypot(center.x - (x + (texture ? 27.5 : 28)),
                                      center.y - (texture ? 59.5 : 60));
            CHECK(error < 1);
            worst = std::max(worst, error);
        }
    };
    constexpr int frames = 2048, cycles = 64;
    measure(texture ? "texture_continuous" : "color_continuous", frame, [&] {
        for (int i = 1; i <= frames; ++i) {
            int x = 40 + std::min(i % 32, 32 - i % 32);
            draw(x);
            check(tracker.update(frame), x, TrackState::Tracking);
        }
    });
    CHECK(calls == 0);
    size_t held = 0;
    measure(texture ? "texture_recovery" : "color_recovery", frame, [&] {
        for (int i = 0; i < cycles; ++i) {
            draw(-1);
            check(tracker.update(frame), -1, TrackState::Lost);
            int x = texture && i % 2 == 0 ? 100 : 40;
            draw(x);
            check(tracker.update(frame), x, TrackState::Reacquired);
            if (texture) tracker.prepareTexture();
            auto before = calls.load();
            check(tracker.update(frame), x, TrackState::Tracking);
            CHECK(calls == before);
            if (!i) held = live.load();
            CHECK(live == held);
        }
    });
    if (!texture) CHECK(calls == 0);
    std::fprintf(stderr, "%s frames=%d recoveries=%d maxError=%.5f px\n",
                 texture ? "texture" : "color", frames + 3 * cycles, cycles, worst);
}
} // namespace

int main(int argc, char **argv) {
    bool markers = argc == 2 && std::strcmp(argv[1], "--markers") == 0;
    bool point = argc == 2 && std::strcmp(argv[1], "--point-tracker") == 0;
    bool phases = argc == 2 && std::strcmp(argv[1], "--perception") == 0;
    bool stress = argc == 2 && std::strcmp(argv[1], "--endurance") == 0;
    if (argc != 1 && !markers && !point && !phases && !stress) return 2;
    std::puts("case,size,start_bytes,peak_bytes,end_bytes,above_start,allocations,requested_bytes,"
              "mat_start,mat_peak,mat_allocations");
    baseline = live.load();
    {
        Mat m(8, 16, U8C1);
        auto held = live.load();
        CHECK(held >= baseline + 128);
        std::vector<uint8_t> bytes(512);
        CHECK(live >= held + 512);
    }
    if (stress) {
        for (bool texture : {false, true}) {
            endurance(texture);
            CHECK(live == baseline);
        }
        return testResult("bench_memory");
    }
    if (phases) {
        for (bool texture : {false, true}) {
            perception_scene::replay(texture, [&](const char *phase, const Mat &frame, auto run) {
                char name[64];
                std::snprintf(name, sizeof(name), "%s_%s", texture ? "texture" : "color", phase);
                measure(name, frame, run);
                if ((!texture && std::strcmp(phase, "select")) || !std::strcmp(phase, "steady"))
                    CHECK(calls == 0);
            });
            CHECK(live == baseline);
        }
        {
            auto frame = makeRandomBGR(240, 320, 83);
            auto gray = cvtColor(frame, COLOR_BGR2GRAY);
            FrameTree frames("base", LengthUnit::Millimetre);
            frames.add("tool", "base", {});
            frames.add("camera", "tool", RigidTransform({1, 0, 0, 0, -1, 0, 0, 0, -1}));
            measure("plane_10000", gray, [&] {
                for (int i = 0; i < 10000; ++i) {
                    frames.update("tool", RigidTransform::fromEuler({}, {i, 0, 600}));
                    WorkPlaneLocator locator({600, 600, 160, 120}, frames.transform("camera", "base"));
                    auto result = locator.locate({170, 120});
                    CHECK(result.valid() && std::abs((*result.point)[0] - i - 10) < 1e-8);
                }
            });
            CHECK(calls == 0);
            ArmLimits limits{{-100, -100, 500}, {100, 100, 700}, 100};
            SimulatedArm arm(limits, {0, 0, 600});
            ServoOptions control{limits};
            control.offset = {0, 0, 600};
            PositionServo servo(control);
            measure("servo_10000", gray, [&] {
                for (int i = 0; i < 10000; ++i) {
                    double now = i / 60.;
                    arm.advance(now);
                    auto p = arm.position();
                    frames.update("tool", RigidTransform::fromEuler({}, p));
                    WorkPlaneLocator locator({600, 600, 160, 120}, frames.transform("camera", "base"));
                    auto point = locator.locate({float(160 + 30 * std::cos(now) - p[0]), 120}, now);
                    if (i % 200 == 0) point = {PlaneStatus::Lost, {}, now};
                    auto report = servo.step(arm, point, now);
                    CHECK(report.status == (i % 200 ? ServoStatus::Following : ServoStatus::Lost));
                }
            });
            CHECK(calls == 0);
            auto pattern = gray.roi({15, 20, 24, 24});
            measure("peak_only", gray, [&] {
                auto peak = matchTemplatePeak(gray, pattern, TemplateMetric::ZNCC);
                CHECK(peak.bounds.x == 15 && peak.bounds.y == 20);
            });
            CHECK(calls == 0);
            ObjectTrackerOptions options;
            options.texture = {3, 2};
            ObjectTracker tracker(options);
            tracker.setModel(TargetModel::fromROI(gray, {15, 20, 56, 48}));
            frame.setTo(Scalar::all(100));
            CHECK(!tracker.update(frame).valid());
            for (int i = 0; i < 2; ++i) {
                measure("texture_deferred", frame, [&] { CHECK(!tracker.update(frame).valid()); });
                CHECK(calls == 0 && tracker.report()->path == ObjectPath::Deferred);
            }
        }
        CHECK(live == baseline);
        return testResult("bench_memory");
    }
    for (Size s : {Size{640, 480}, Size{1280, 720}, Size{1920, 1080}}) {
        if (point) {
            {
                Mat frame(s.height, s.width, U8C3);
                ObjectTracker tracker;
                ObjectTracker loaded;
                for (int i = 0; i <= 60; ++i) {
                    frame.setTo(Scalar::all(70));
                    circle(frame, {50 + 2 * i, 50}, 14, Scalar(15, 20, 210), -1);
                    if (!i) {
                        measure("color_select", frame,
                                [&] { CHECK(tracker.selectAt(frame, {50, 50}, 0)); });
                        loaded.setModel(tracker.model());
                        loaded.prepareColor(s);
                    } else {
                        measure("color_loaded", frame,
                                [&] { CHECK(loaded.update(frame).valid()); });
                        CHECK(calls == 0);
                        measure("color_follow", frame,
                                [&] { CHECK(tracker.update(frame).valid()); });
                        CHECK(calls == 0);
                    }
                }
            }
            CHECK(live == baseline);
            continue;
        }
        if (markers) {
            {
                marker_scene::Scene scene(s);
                MarkerPipeline pipeline(MarkerDetector(s, scene.options, {2}), scene.tracker);
                for (int i = 0; i < scene.frames; ++i) {
                    scene.draw(i, 16);
                    measure("marker_track", scene.image, [&] { scene.process(); });
                    CHECK(calls == 0);
                    measure("marker_pipeline", scene.image, [&] { pipeline.run(scene.image); });
                    CHECK(calls == 0);
                }
            }
            CHECK(live == baseline);
            continue;
        }
        images(s.width, s.height);
        CHECK(live == baseline);
        reduction(s.width, s.height);
        CHECK(live == baseline);
        fixedBuffers(s.width, s.height);
        CHECK(live == baseline);
        externalImage(s.width, s.height);
        CHECK(live == baseline);
        flow(s.width, s.height);
        CHECK(live == baseline);
        video(s.width, s.height, false);
        CHECK(live == baseline);
        video(s.width, s.height, true);
        CHECK(live == baseline);
    }
    return g_failed ? 1 : 0;
}
