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
OperatorTraits rowOperatorTraits(RowOp op) {
    switch (op) {
    case RowOp::BgrToGray:
        return {AccessPattern::Pixelwise, {}, U8C3, false, true};
    case RowOp::HsvMask:
        return {AccessPattern::Pixelwise, {}, U8C3, false, false};
    case RowOp::Binary:
    case RowOp::BinaryInv:
        return {AccessPattern::Pixelwise, {}, U8C1, true, true};
    case RowOp::Gaussian3:
    case RowOp::SobelX:
    case RowOp::SobelY:
    case RowOp::Erode3:
    case RowOp::Dilate3:
        return {AccessPattern::Neighborhood, {1, 1, 1, 1}, U8C1, false, true};
    case RowOp::Custom:
        return {AccessPattern::CustomRow, {}, U8C1, true, false};
    }
    throw std::runtime_error("RowPipeline: invalid operator");
}

namespace {
bool neighborhood(RowOp op) { return rowOperatorTraits(op).access == AccessPattern::Neighborhood; }

bool isBinary(RowOp op) { return op == RowOp::Binary || op == RowOp::BinaryInv; }

void accumulateHalo(Halo &total, Halo add) {
    auto append = [](size_t &value, size_t extra) {
        MYCV_ASSERT(extra <= std::numeric_limits<size_t>::max() - value);
        value += extra;
    };
    append(total.top, add.top);
    append(total.bottom, add.bottom);
    append(total.left, add.left);
    append(total.right, add.right);
}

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

// 输出可覆盖 top。每块向两侧各多读一列，让内核仅在真实图像边界做镜像。
// 下块仍需本块的最后一列，因此等下块读完再提交这一列。
void sobelBlocks(const uint8_t *top, const uint8_t *mid, const uint8_t *bottom, int width,
                 bool horizontal, uint8_t *dst, bool accelerated, bool binary, uint8_t threshold,
                 bool inverse) {
    constexpr int block = 128;
    uint8_t values[block + 2];
    uint8_t pending = 0;
    for (int start = 0; start < width;) {
        const int n = std::min(block, width - start);
        const int left = start > 0;
        const int right = start + n < width;
        const int offset = start - left;
        detail::sobelWindow(top + offset, mid + offset, bottom + offset, n + left + right,
                            horizontal, values, accelerated);
        if (left) dst[start - 1] = pending;
        const auto *src = values + left;
        if (binary) {
            for (int x = 0; x < n - right; ++x)
                dst[start + x] = ((src[x] > threshold) != inverse) ? 255 : 0;
        } else {
            std::memcpy(dst + start, src, n - right);
        }
        if (right) {
            pending = src[n - 1];
            if (binary) pending = ((pending > threshold) != inverse) ? 255 : 0;
        }
        start += n;
    }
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

RowPipelinePlan RowPipeline::compile(Size size, RowStepRange steps,
                                     std::pmr::vector<Stage> *output) {
    MYCV_ASSERT(size.width > 0 && size.height > 0 && steps.data && steps.size());
    constexpr auto max = std::numeric_limits<size_t>::max();
    RowPipelinePlan plan;
    int previousType = 0;
    for (auto it = steps.begin(); it != steps.end();) {
        Stage stage{};
        stage.op = it->op;
        const auto traits = rowOperatorTraits(stage.op);
        MYCV_ASSERT(traits.supportsStreaming && !traits.requiresFullFrame &&
                    !traits.requiresSecondPass);
        if (it == steps.begin()) {
            const size_t pixelBytes = elemSize(traits.inputType);
            MYCV_ASSERT(size_t(size.width) <= max / pixelBytes);
            plan.inputRowBytes = size_t(size.width) * pixelBytes;
        } else {
            MYCV_ASSERT(previousType == traits.inputType);
        }
        previousType = traits.outputType;
        accumulateHalo(plan.halo, traits.halo);
        plan.hasCustom |= traits.access == AccessPattern::CustomRow;
        if (stage.op == RowOp::Custom) {
            MYCV_ASSERT(it->transform);
            stage.custom = {it->transform, it->context};
        }
        if (stage.op == RowOp::HsvMask) detail::validateHsvRange(it->range, it->lighting);
        const bool standalone = isBinary(stage.op);
        if (!standalone) ++it;
        if (standalone || (traits.canFuseThreshold && it != steps.end() && isBinary(it->op))) {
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
    plan.fusedSteps = steps.size() - plan.stages;
    plan.delayRows = plan.halo.bottom;
    MYCV_ASSERT(plan.halo.top < max && plan.halo.bottom <= max - 1 - plan.halo.top);
    plan.bufferedRows = 1 + plan.halo.top + plan.halo.bottom;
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
    return planRowPipeline(size, RowStepRange(steps.begin(), steps.size()), options);
}

RowPipelinePlan planRowPipeline(Size size, RowStepRange steps, RowPipelineOptions options) {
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
    : RowPipeline(size, RowStepRange(steps.begin(), steps.size()), workspace, visit, context,
                  options) {}

RowPipeline::RowPipeline(Size size, RowStepRange steps, Workspace &workspace, RowVisitor visit,
                         void *context, RowPipelineOptions options)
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
        sobelBlocks(a, b, c, size_.width, s.op == RowOp::SobelX, out,
                    plan_.backend != RowBackend::Scalar, s.binary, s.threshold, s.inverse);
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
        // 各邻域核在最后一次读取后复用最旧行，保留最近两行供下一窗口使用。
        if (y)
            apply(s, y == 1 ? current_ : s.history.older, s.history.last, current_,
                  s.history.older);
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
        const bool accelerated = plan_.backend != RowBackend::Scalar;
        if (s.binary)
            detail::grayThresholdRow(row, current_, size_.width, accelerated, s.threshold,
                                     s.inverse);
        else
            detail::grayRow(row, current_, size_.width, accelerated);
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

void RowPipeline::pushRows(ConstImageView rows) {
    MYCV_ASSERT(!busy_ && !stopped_ && rows.cols == size_.width);
    MYCV_ASSERT(rows.type == rowOperatorTraits(stages_.front().op).inputType);
    MYCV_ASSERT(size_t(rows.rows) <= size_t(size_.height) - stats_.inputRows);
    for (int y = 0; y < rows.rows; ++y)
        pushRow(rows.ptr(y), rows.rowBytes());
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
