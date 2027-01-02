#include <array>
#include <cstdint>
#include <cstdlib>
#include <mycv/graph/image_graph.hpp>

#ifdef MYCV_ROW_PROFILE
#include "profile.hpp"
#include "../../src/imgproc/mask_row.hpp"
#endif
#ifdef PROBE_DMA
#include "dma_rows.hpp"
#ifdef PROBE_PACED
#include "paced.hpp"
#endif
#endif
#ifdef PROBE_DSP_SUM
#include <arm_acle.h>
#include <cstring>
#endif

#ifdef PROBE_TARGET
#include "target.hpp"
#endif
using namespace mycv;

struct Report {
    uint32_t status, budget, peak, stack, cycles[2], graphBytes, streamBytes;
    uint32_t rows[4], sums[4];
#ifdef MYCV_ROW_PROFILE
    uint32_t parts[profile::Count];
#endif
};

#ifdef MYCV_HOST_CHECK
volatile Report report{};
static uint32_t cycles() { return 0; }
#else
volatile Report report __attribute__((section(".report")));
extern "C" uint32_t _stack_bottom, _stack_top;

static volatile uint32_t &reg(uintptr_t address) {
    return *reinterpret_cast<volatile uint32_t *>(address);
}

static uint32_t cycles() { return reg(0xe0001004); }
#endif

#ifdef PROBE_AUDIT
extern "C" volatile uint32_t heapPhase;
static void phase(uint32_t id) { heapPhase = id; }
#else
static void phase(uint32_t) {}
#endif

namespace {
#ifndef PROBE_TARGET
enum Node { Gray, Smooth, Mask, Eroded, Bright, Wide, Count };
#ifndef PROBE_SOURCE
#define PROBE_SOURCE BGR888
#endif
constexpr GraySource source = GraySource::PROBE_SOURCE;
constexpr size_t pixelBytes = source == GraySource::BGR888 ? 3 : source == GraySource::GRAY8 ? 1 : 2;
#ifdef PROBE_QVGA
constexpr Size size{320, 240};
constexpr uint32_t sums[][4] = {
    {9767899, 626025, 1856655, 19567680}, {9792124, 4418130, 4060365, 17778090},
    {9792080, 2447745, 3456525, 19538610}, {9792144, 2450295, 3457545, 19539120},
    {9796146, 4867695, 4590, 19579410}, {9790800, 4346730, 3570, 19576350}};
#else
constexpr Size size{640, 480};
constexpr uint32_t sums[][4] = {
    {39071072, 2324070, 7384800, 78304125}, {39168476, 17557260, 16228965, 71205690},
    {39168656, 9640785, 13799325, 78245730}, {39168704, 9643590, 13799580, 78246750},
    {39184930, 19371585, 10710, 78326820}, {39163306, 17270385, 6120, 78322230}};
#endif
constexpr auto &expected = sums[static_cast<size_t>(source)];
constexpr std::array<size_t, 4> outputs{Smooth, Eroded, Bright, Wide};
struct Stats {
    uint32_t rows = 0, sum = 0;
};

void collect(size_t node, int, const uint8_t *row, size_t width, void *context) {
#ifdef MYCV_ROW_PROFILE
    profile::Timer timer{profile::Callback};
#endif
    auto &out = static_cast<Stats *>(context)[node];
#ifdef PROBE_FAULT_MALLOC
    auto *volatile request = std::malloc(1);
    std::free(request);
#endif
    ++out.rows;
    size_t x = 0;
#ifdef PROBE_DSP_SUM
    uint32_t sum = out.sum;
#pragma GCC unroll 4
    for (; x + 4 <= width; x += 4) {
        uint32_t pixels;
        std::memcpy(&pixels, row + x, sizeof pixels);
        sum = __usada8(pixels, 0, sum);
    }
    out.sum = sum;
#endif
    for (; x < width; ++x)
        out.sum += row[x];
}

#endif

uint32_t runGraph() {
#ifdef PROBE_TARGET
    constexpr Size size{scene::width, scene::height};
    using Step = GraphStep;
    const std::array steps{Step::gray(), Step::gaussian3(0), Step::binary(1, 110),
                           Step::erode3(2), Step::dilate3(3)};
    const ImageGraphPlan graph(size, steps, {4});
    RowPipelineOptions options;
    options.graySource = GraySource::YUYV;
    ComponentOptions config;
    config.mode = ComponentMode::Centroid;
    alignas(64) static std::array<std::byte, 8192 * scene::scale> filter;
    alignas(64) static std::array<std::byte, 16384 * scene::scale> regions;
    const auto a = graph.rowPlan(4, options).workspaceBytes;
    const auto b = componentStreamMemory(size, config).workspaceBytes;
    report.budget = a + b;
    if (a > filter.size() || b > regions.size()) return 2;
    Workspace work(filter.data(), a), pool(regions.data(), b);
    detection::Result stats;
    phase(2);
    ComponentStream components(size, pool, detection::Result::accept, &stats, config);
    auto forward = [](int, const uint8_t *row, size_t bytes, void *ctx) {
#if defined(PROBE_VGA) && defined(MYCV_ROW_PROFILE)
        profile::Timer timer{profile::Callback};
#endif
        static_cast<ComponentStream *>(ctx)->pushRow(row, bytes);
    };
    auto stream = graph.makeStream(work, forward, &components, options);
    report.graphBytes = sizeof graph;
    report.streamBytes = sizeof stream + sizeof components;
    auto validate = [&](unsigned frame) {
        report.peak = work.peakBytes() + pool.peakBytes();
        if (!stats.matches(frame) || report.peak > report.budget) return false;
        const auto &obj = stats.object;
        report.rows[0] = frame;
        report.rows[1] = obj.pixels;
        report.rows[2] = obj.bounds.x;
        report.rows[3] = obj.bounds.y;
        report.sums[0] = obj.bounds.width;
        report.sums[1] = obj.bounds.height;
        report.sums[2] = uint32_t(obj.cx * 2);
        report.sums[3] = uint32_t(obj.cy * 2);
        return true;
    };
#else
    using Step = GraphStep;
    const std::array steps{Step::gray(), Step::gaussian3(Gray), Step::binary(Smooth, 110),
                           Step::erode3(Mask), Step::binary(Smooth, 180), Step::dilate3(Mask)};
    const ImageGraphPlan graph(size, steps, {Smooth, Eroded, Bright, Wide});
    alignas(64) static std::array<std::byte, 8192> storage;
    report.graphBytes = sizeof graph;
    RowPipelineOptions options;
    options.graySource = source;
    report.budget = graph.streamPlan(options).workspaceBytes;
#ifdef PROBE_FAULT_CAPACITY
    constexpr size_t capacity = 1;
#else
    constexpr size_t capacity = storage.size();
#endif
    if (report.budget > capacity) return 2;
    Workspace work(storage.data(), capacity);
    std::array<Stats, Count> stats{};
    phase(2);
    auto stream = graph.makeGraphStream(work, collect, stats.data(), options);
    report.streamBytes = sizeof stream;
    auto validate = [&](unsigned) {
        report.peak = work.peakBytes();
        bool valid = report.peak <= report.budget;
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto &out = stats[outputs[i]];
            report.rows[i] = out.rows;
            report.sums[i] = out.sum;
            valid &= out.rows == size.height && out.sum == expected[i];
        }
        return valid;
    };
#endif
#ifdef PROBE_PACED
    if (!paced::rows.selfTest()) return 8;
#ifdef PROBE_VGA
    // 在不受 TIM2 抢占的情况下测量一帧同步执行的开销。
    // 同步测量与定时输入试验分别计数，行数和帧数也分开统计。
    phase(3);
    for (auto &part : profile::ticks) part = 0;
    for (unsigned y = 0; y < scene::height; ++y) {
        {
            profile::Timer timer{profile::Input};
            if (!paced::rows.copy(y)) return 10;
        }
        stream.pushRow(paced::rows.data(y), scene::bytes);
    }
    stream.finish();
    {
        profile::Timer timer{profile::Callback};
        components.finish();
    }
    if (!validate(0)) return 3;
    for (int i = 0; i < profile::Count; ++i) report.parts[i] = profile::ticks[i];
#endif
    for (unsigned test = 0; test < 5; ++test) {
        paced::start(test);
        auto &trial = *paced::trial;
        bool lost = false;
        for (unsigned frame = 0; frame < trial.frames; ++frame) {
            phase(frame || test ? 4 : 3);
            stats = {};
#ifdef PROBE_TARGET
            components.reset();
#endif
            stream.reset();
            const auto start = cycles();
            const bool intact = paced::feed(stream, frame, test == 4 && frame == 1);
            if (paced::error.load()) {
                paced::stop();
                return paced::error.load();
            }
            if (!intact) {
                lost = true;
                continue; // 帧不完整时跳过排空和提交。
            }
            stream.finish();
#ifdef PROBE_TARGET
            components.finish();
#endif
            const auto elapsed = cycles() - start;
            if (!validate(frame)) {
                paced::stop();
                return 3;
            }
            if (lost) ++trial.recovered;
            lost = false;
            ++trial.valid;
            auto &total = dma::stats;
            if (elapsed < total.minFrame) total.minFrame = elapsed;
            if (elapsed > total.maxFrame) total.maxFrame = elapsed;
            report.cycles[total.frames ? 1 : 0] = elapsed;
            ++total.frames;
        }
        paced::stop();
        if (trial.valid + trial.dropped != trial.frames) return 13;
        if (test == 4 && (trial.dropped != 1 || trial.recovered != 1)) return 14;
    }
#elif defined(PROBE_TARGET)
    scene::Image image;
    image.init();
    for (unsigned frame = 0; frame < 10000; ++frame) {
        stats = {};
        components.reset();
        stream.reset();
        // 在连通域回调后丢弃本帧，下一帧验证复位是否生效。
        if (frame == 1) {
            for (unsigned y = 0; y < 100; ++y)
                stream.pushRow(image.row(y), scene::bytes);
            if (stats.count != 1) return 14;
            stats = {};
            components.reset();
            stream.reset();
        }
        for (unsigned y = 0; y < scene::height; ++y)
            stream.pushRow(image.row(frame * scene::height + y), scene::bytes);
        stream.finish();
        components.finish();
        if (!validate(frame)) return 3;
    }
#else
#ifdef PROBE_DMA
    static dma::Rows<pixelBytes * size.width> rows;
    if (!rows.selfTest()) return 8;
    constexpr int frames = 100;
#else
    std::array<uint8_t, pixelBytes * size.width> line;
    constexpr int frames = 2;
#endif
    for (int frame = 0; frame < frames; ++frame) {
        phase(frame ? 4 : 3);
        stats = {};
#ifdef MYCV_ROW_PROFILE
        for (auto &part : profile::ticks) part = 0;
#endif
        const auto start = cycles();
        if (frame) stream.reset();
#ifdef PROBE_DMA
        if (!rows.feed(stream, size.height)) {
            ++dma::stats.errors;
            return 9;
        }
#else
        for (int y = 0; y < size.height; ++y) {
#ifdef MYCV_ROW_PROFILE
            const auto begin = profile::now();
#endif
            for (size_t x = 0; x < line.size(); ++x)
                line[x] = uint8_t(x * 13 + y * 31);
#ifdef MYCV_ROW_PROFILE
            profile::ticks[profile::Input] += profile::now() - begin;
#endif
            stream.pushRow(line.data(), line.size());
        }
#endif
        stream.finish();
        const auto elapsed = cycles() - start;
        report.cycles[frame ? 1 : 0] = elapsed;
#ifdef MYCV_ROW_PROFILE
        for (int i = 0; i < profile::Count; ++i) report.parts[i] = profile::ticks[i];
#endif
        if (!validate(frame)) return 3;
#ifdef PROBE_DMA
        if (elapsed < dma::stats.minFrame) dma::stats.minFrame = elapsed;
        if (elapsed > dma::stats.maxFrame) dma::stats.maxFrame = elapsed;
        ++dma::stats.frames;
#endif
    }
#endif
    phase(5);
    return 1;
}
} // namespace

extern "C" __attribute__((noinline)) void probeDone(uint32_t status) {
#ifndef MYCV_HOST_CHECK
    auto p = reinterpret_cast<uintptr_t>(&_stack_bottom);
    const auto top = reinterpret_cast<uintptr_t>(&_stack_top);
    while (p < top && reg(p) == 0xa5a5a5a5)
        p += sizeof(uint32_t);
    report.stack = top - p;
    if (p == reinterpret_cast<uintptr_t>(&_stack_bottom)) status = 5;
#endif
    report.status = status;
}

#ifdef MYCV_ROW_PROFILE
// 在计时区间外自测，遍历所有阈值、字节取值和两种极性，
// 并覆盖非对齐起始地址、原地写入和末尾剩余三个字节的情况。
static bool checkThreshold() {
    alignas(4) uint8_t row[261]{};
    for (unsigned t = 0; t < 256; ++t) {
        for (bool inverse : {false, true}) {
            row[0] = row[260] = 42;
            for (unsigned i = 0; i < 259; ++i)
                row[i + 1] = uint8_t(i);
            detail::thresholdRow(row + 1, row + 1, 259, uint8_t(t), inverse);
            for (unsigned i = 0; i < 259; ++i)
                if (row[i + 1] != (((uint8_t(i) > t) != inverse) ? 255 : 0)) return false;
            if (row[0] != 42 || row[260] != 42) return false;
        }
    }
    return true;
}

// STM32F407，供电 3.3 V，复位时使用 HSI。参见 RM0090 的 RCC、PWR 和 FLASH 章节。
static bool enablePll() {
    constexpr uintptr_t rcc = 0x40023800;
    auto waitFor = [](uintptr_t addr, uint32_t mask, uint32_t value) {
        for (unsigned i = 0; i < 1000000; ++i)
            if ((reg(addr) & mask) == value) return true;
        return false;
    };
    reg(rcc + 0x40) |= 1u << 28; // 置位 PWREN，使能电源接口时钟。
    if (!waitFor(rcc + 0x40, 1u << 28, 1u << 28)) return false;
    reg(0x40007000) |= 1u << 14; // 电压调节器设为档位 1。
    reg(0x40023c00) = 0x705; // 启用 ART 预取及指令、数据缓存，设置 5 个等待周期。
    if (!waitFor(0x40023c00, 0x707, 0x705)) return false;
    reg(rcc + 8) = (5u << 10) | (4u << 13); // APB1 四分频，APB2 二分频。
    reg(rcc + 4) = 16u | (336u << 6) | (7u << 24); // HSI 经 16 分频、336 倍频后再二分频。
    reg(rcc) |= 1u << 24;
    if (!waitFor(rcc, 1u << 25, 1u << 25)) return false;
    reg(rcc + 8) |= 2;
    return waitFor(rcc + 8, 12, 8);
}
#endif

#ifdef PROBE_NO_HEAP
extern "C" [[noreturn]] void probeStop(uint32_t status) {
    report.status = status;
    for (;;) asm volatile("wfi");
}

[[noreturn]] void mycv::failStop() noexcept { probeStop(0x90 + heapPhase); }
#endif

int main() {
    phase(1);
#ifdef MYCV_ROW_PROFILE
    if (!enablePll()) {
        probeDone(6);
        return 1;
    }
    if (!checkThreshold()) {
        probeDone(7);
        return 1;
    }
#endif
#ifndef MYCV_HOST_CHECK
    reg(0xe000edfc) |= 1u << 24;
    reg(0xe0001004) = 0;
    reg(0xe0001000) |= 1;
#endif
#ifdef PROBE_NO_HEAP
    probeDone(runGraph());
#else
    try {
        probeDone(runGraph());
    } catch (...) {
        probeDone(4);
    }
#endif
    return report.status == 1 ? 0 : 1;
}
