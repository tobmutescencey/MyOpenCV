#include "../core/workspace.hpp"
#include "detail.hpp"
#include "gray.hpp"
#include "hsv.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/row_pipeline.hpp>
#include <type_traits>

namespace mycv {
namespace {
bool neighborhood(RowOp op) { return op >= RowOp::Gaussian3 && op <= RowOp::Dilate3; }

template <RowOp Op, bool Binary>
void filter(const uint8_t *a, const uint8_t *b, const uint8_t *c, int w, uint8_t *dst,
            uint8_t threshold, bool inverse) {
    auto vertical = [&](int x) {
        if constexpr (Op == RowOp::Gaussian3)
            return a[x] + 2 * b[x] + c[x];
        else if constexpr (Op == RowOp::Erode3)
            return std::min({a[x], b[x], c[x]});
        else
            return std::max({a[x], b[x], c[x]});
    };
    // 先缓存小块纵向结果及左右邻点，再横向写回。跨块保留上一列，
    // 避免依赖已被覆盖的旧行，横向循环的各列可以独立向量化。
    using T = std::conditional_t<Op == RowOp::Gaussian3, uint16_t, uint8_t>;
    constexpr int block = 64;
    T v[block + 2];
    v[0] = vertical(w > 1 ? 1 : 0);
    for (int start = 0; start < w;) {
        int n = std::min(block, w - start);
        for (int i = 0; i < n; ++i)
            v[i + 1] = vertical(start + i);
        v[n + 1] = start + n < w ? vertical(start + n) : v[n - 1];
        for (int i = 0; i < n; ++i) {
            uint8_t value;
            if constexpr (Op == RowOp::Gaussian3)
                value = uint8_t((v[i] + 2 * v[i + 1] + v[i + 2] + 8) >> 4);
            else if constexpr (Op == RowOp::Erode3)
                value = std::min({v[i], v[i + 1], v[i + 2]});
            else
                value = std::max({v[i], v[i + 1], v[i + 2]});
            if constexpr (Binary) value = ((value > threshold) != inverse) ? 255 : 0;
            dst[start + i] = value;
        }
        v[0] = v[n];
        start += n;
    }
}

template <RowOp Op>
void runFilter(const uint8_t *a, const uint8_t *b, const uint8_t *c, int w, uint8_t *dst,
               bool binary, uint8_t threshold, bool inverse) {
    if (binary)
        filter<Op, true>(a, b, c, w, dst, threshold, inverse);
    else
        filter<Op, false>(a, b, c, w, dst, 0, false);
}

struct CallGuard {
    bool &busy;
    uint64_t *elapsed;
    std::chrono::steady_clock::time_point start;
    CallGuard(bool &flag, uint64_t *timer) : busy(flag), elapsed(timer) {
        busy = true;
        if (elapsed) start = std::chrono::steady_clock::now();
    }
    ~CallGuard() {
        if (elapsed) {
            auto dt = std::chrono::steady_clock::now() - start;
            *elapsed += std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();
        }
        busy = false;
    }
};
} // namespace

RowPipelinePlan RowPipeline::compile(Size size, std::initializer_list<RowStep> steps,
                                     std::pmr::vector<Stage> *output) {
    MYCV_ASSERT(size.width > 0 && size.height > 0 && steps.size());
    constexpr auto max = std::numeric_limits<size_t>::max();
    RowPipelinePlan plan;
    plan.inputRowBytes = size.width;
    bool sobel = false;
    auto isBinary = [](RowOp op) { return op == RowOp::Binary || op == RowOp::BinaryInv; };
    for (auto it = steps.begin(); it != steps.end();) {
        Stage stage{};
        stage.op = it->op;
        MYCV_ASSERT(stage.op >= RowOp::BgrToGray && stage.op <= RowOp::HsvMask);
        if (stage.op == RowOp::Custom) {
            MYCV_ASSERT(it->transform);
            stage.custom = {it->transform, it->context};
        }
        if (stage.op == RowOp::HsvMask) detail::validateHsvRange(it->range, it->lighting);
        if (stage.op == RowOp::BgrToGray || stage.op == RowOp::HsvMask) {
            MYCV_ASSERT(it == steps.begin() && size_t(size.width) <= max / 3);
            plan.inputRowBytes *= 3;
        }
        if (neighborhood(stage.op)) ++plan.delayRows;
        sobel |= stage.op == RowOp::SobelX || stage.op == RowOp::SobelY;
        bool fuse =
            stage.op == RowOp::Gaussian3 || stage.op == RowOp::Erode3 || stage.op == RowOp::Dilate3;
        if (!isBinary(stage.op)) ++it;
        if (isBinary(stage.op) || (fuse && it != steps.end() && isBinary(it->op))) {
            stage.binary = true;
            stage.threshold = it->threshold;
            stage.inverse = it->op == RowOp::BinaryInv;
            // 首次二值化后只有 0 和 255。后续阈值为 255 时输出变为常量。
            while (++it != steps.end() && isBinary(it->op)) {
                if (it->threshold == 255) {
                    stage.threshold = 255;
                    stage.inverse = false;
                }
                stage.inverse ^= it->op == RowOp::BinaryInv;
            }
        }
        ++plan.stages;
        if (output) output->push_back(stage);
    }
    MYCV_ASSERT(plan.delayRows <= (max - 2) / 2);
    plan.bufferedRows = 1 + 2 * plan.delayRows + size_t(sobel);
    MYCV_ASSERT(plan.bufferedRows <= max / size_t(size.width));
    size_t bytes = plan.bufferedRows * size.width;
    MYCV_ASSERT(plan.stages <= (max - bytes) / sizeof(Stage));
    bytes += plan.stages * sizeof(Stage);
    MYCV_ASSERT(bytes <= max - (alignof(Stage) - 1));
    plan.workspaceBytes = bytes + alignof(Stage) - 1;
    return plan;
}

bool rowBackendAvailable(RowBackend backend) noexcept {
    return backend == RowBackend::Auto || backend == RowBackend::Scalar ||
           backend == detail::nativeRowBackend();
}

RowPipelinePlan planRowPipeline(Size size, std::initializer_list<RowStep> steps,
                                RowPipelineOptions options) {
    MYCV_ASSERT(rowBackendAvailable(options.backend));
    auto plan = RowPipeline::compile(size, steps, nullptr);
    plan.backend =
        options.backend == RowBackend::Auto ? detail::nativeRowBackend() : options.backend;
    return plan;
}

size_t rowPipelineWorkspaceBytes(Size size, std::initializer_list<RowStep> steps) {
    return planRowPipeline(size, steps).workspaceBytes;
}

RowPipeline::RowPipeline(Size size, std::initializer_list<RowStep> steps, Workspace &workspace,
                         RowVisitor visit, void *context, RowPipelineOptions options)
    : size_(size), plan_(planRowPipeline(size, steps, options)),
      stages_(WorkspaceAccess::get(workspace)), buffer_(WorkspaceAccess::get(workspace)),
      visit_(visit), context_(context), measureTime_(options.measureTime) {
    MYCV_ASSERT(visit);
    range_ = steps.begin()->range;
    lighting_ = steps.begin()->lighting;
    stages_.reserve(plan_.stages);
    compile(size, steps, &stages_);
    buffer_.resize(plan_.bufferedRows * size.width);
    current_ = buffer_.data();
    auto next = current_ + size.width;
    for (auto &stage : stages_) {
        if (!neighborhood(stage.op)) continue;
        stage.history.older = next;
        stage.history.last = next + size.width;
        next += 2 * size_t(size.width);
    }
    if (next != buffer_.data() + buffer_.size()) extra_ = next;
}

void RowPipeline::apply(const Stage &s, const uint8_t *a, const uint8_t *b, const uint8_t *c,
                        uint8_t *out) {
    switch (s.op) {
    case RowOp::Gaussian3:
        return runFilter<RowOp::Gaussian3>(a, b, c, size_.width, out, s.binary, s.threshold,
                                           s.inverse);
    case RowOp::Erode3:
        return runFilter<RowOp::Erode3>(a, b, c, size_.width, out, s.binary, s.threshold,
                                        s.inverse);
    case RowOp::Dilate3:
        return runFilter<RowOp::Dilate3>(a, b, c, size_.width, out, s.binary, s.threshold,
                                         s.inverse);
    default:
        detail::sobelWindow(a, b, c, size_.width, s.op == RowOp::SobelX, out,
                            plan_.backend != RowBackend::Scalar);
    }
}

void RowPipeline::process(int y, size_t first) {
    for (size_t i = first; i < stages_.size(); ++i) {
        auto &s = stages_[i];
        if (s.op == RowOp::Custom) {
            s.custom.fn(y, current_, size_.width, s.custom.context);
            continue;
        }
        if (!neighborhood(s.op)) {
            for (int x = 0; x < size_.width; ++x)
                current_[x] = ((current_[x] > s.threshold) != s.inverse) ? 255 : 0;
            continue;
        }
        // 高斯与最值核先读取下一列，写回最旧行时不会覆盖尚未读取的像素。
        // Sobel 的 SIMD 内核需要独立输出，所有 Sobel 级共享一条备用行。
        if (y) {
            bool separate = s.op == RowOp::SobelX || s.op == RowOp::SobelY;
            apply(s, y == 1 ? current_ : s.history.older, s.history.last, current_,
                  separate ? extra_ : s.history.older);
            if (separate) std::swap(extra_, s.history.older);
        }
        std::swap(current_, s.history.older);
        std::swap(s.history.older, s.history.last);
        if (!y) return;
        --y;
    }
    visit_(y, current_, size_.width, context_);
    ++stats_.outputRows;
}

void RowPipeline::pushRow(const uint8_t *row, size_t bytes) {
    MYCV_ASSERT(!busy_ && !stopped_ && stats_.inputRows < size_t(size_.height) && row &&
                bytes >= plan_.inputRowBytes);
    CallGuard guard(busy_, measureTime_ ? &stats_.elapsedNs : nullptr);
    stopped_ = true;
    auto &s = stages_.front();
    if (s.op == RowOp::HsvMask) {
        detail::hsvMaskRow(row, current_, size_.width, range_, lighting_);
        process(int(stats_.inputRows), 1);
    } else if (s.op == RowOp::BgrToGray) {
        detail::grayRow(row, current_, size_.width, plan_.backend != RowBackend::Scalar);
        process(int(stats_.inputRows), 1);
    } else if (s.binary && !neighborhood(s.op)) {
        for (int x = 0; x < size_.width; ++x)
            current_[x] = ((row[x] > s.threshold) != s.inverse) ? 255 : 0;
        process(int(stats_.inputRows), 1);
    } else {
        std::memcpy(current_, row, size_.width);
        process(int(stats_.inputRows), 0);
    }
    ++stats_.inputRows;
    stopped_ = false;
}

void RowPipeline::finish() {
    MYCV_ASSERT(!busy_ && !stopped_ && stats_.inputRows == size_t(size_.height));
    CallGuard guard(busy_, measureTime_ ? &stats_.elapsedNs : nullptr);
    stopped_ = true;
    for (size_t i = 0; i < stages_.size(); ++i) {
        auto &s = stages_[i];
        if (!neighborhood(s.op)) continue;
        auto edge = size_.height == 1 ? s.history.last : s.history.older;
        apply(s, edge, s.history.last, edge, current_);
        process(size_.height - 1, i + 1);
    }
}

void RowPipeline::reset() {
    MYCV_ASSERT(!busy_);
    stats_ = {};
    stopped_ = false;
}
} // namespace mycv
