#include "../core/workspace.hpp"
#include "detail.hpp"
#include "filter3.hpp"
#include "gray.hpp"
#include "hsv.hpp"
#include "mask_row.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/row_pipeline.hpp>

#ifdef MYCV_ROW_PROFILE
#include "profile.hpp"
#endif

namespace mycv {
int graySourceType(GraySource source) {
    switch (source) {
    case GraySource::BGR888:
        return U8C3;
    case GraySource::GRAY8:
        return U8C1;
    case GraySource::YUYV:
    case GraySource::UYVY:
    case GraySource::RGB565_LE:
    case GraySource::RGB565_BE:
        return U8C2;
    }
    MYCV_THROW(std::runtime_error("Invalid gray source"));
}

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
    MYCV_THROW(std::runtime_error("RowPipeline: invalid operator"));
}

namespace {
// 直接解码到流水线的当前行，允许输入的字节对从非对齐地址开始。
void unpackGray(GraySource source, const uint8_t *src, uint8_t *dst, int width) {
    if (source == GraySource::GRAY8) {
        std::memcpy(dst, src, width);
    } else if (source == GraySource::YUYV || source == GraySource::UYVY) {
        const size_t offset = source == GraySource::UYVY;
        int x = 0;
#if (defined(__ARM_FEATURE_SIMD32) && defined(__thumb2__) && defined(__ARMEL__)) ||                \
    (defined(MYCV_PACKED_ROWS) && defined(__BYTE_ORDER__) &&                                       \
     __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        // 每个字提取两个亮度字节。用 memcpy 读取以支持非对齐视图。
        auto unpack = [&](unsigned shift) {
#pragma GCC unroll 4
            for (; x <= width - 4; x += 4) {
                uint32_t a, b;
                std::memcpy(&a, src + 2 * size_t(x), 4);
                std::memcpy(&b, src + 2 * size_t(x) + 4, 4);
                a = (a >> shift) & 0x00ff00ffu;
                b = (b >> shift) & 0x00ff00ffu;
                const uint32_t packed = uint16_t(a | (a >> 8)) | ((b | (b >> 8)) << 16);
                std::memcpy(dst + x, &packed, 4);
            }
        };
        if (offset)
            unpack(8);
        else
            unpack(0);
#endif
        for (; x < width; ++x)
            dst[x] = src[2 * size_t(x) + offset];
    } else {
        const int high = source == GraySource::RGB565_LE;
        for (int x = 0; x < width; ++x, src += 2) {
            const unsigned pixel = (unsigned(src[high]) << 8) | src[1 - high];
            const unsigned r = pixel >> 11, g = (pixel >> 5) & 63, b = pixel & 31;
            const uint8_t bgr[]{uint8_t((b << 3) | (b >> 2)), uint8_t((g << 2) | (g >> 4)),
                                uint8_t((r << 3) | (r >> 2))};
            dst[x] = detail::grayPixel(bgr);
        }
    }
}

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

template <RowOp Op>
void runFilter(const uint8_t *a, const uint8_t *b, const uint8_t *c, int w, uint8_t *dst,
               bool binary, uint8_t threshold, bool inverse) {
    if (binary)
        detail::filter3Row<Op, true>(a, b, c, w, dst, threshold, inverse);
    else
        detail::filter3Row<Op, false>(a, b, c, w, dst, 0, false);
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
    if (steps.begin()->op == RowOp::BgrToGray) {
        const auto source = options.graySource;
        if (source == GraySource::YUYV || source == GraySource::UYVY)
            MYCV_ASSERT(size.width % 2 == 0);
        plan.inputRowBytes = size_t(size.width) * elemSize(graySourceType(source));
    }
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
    : RowPipeline(size, steps, workspace, visit, context, options, SharedRows()) {}

RowPipeline::RowPipeline(Size size, RowStepRange steps, Workspace &workspace, RowVisitor visit,
                         void *context, RowPipelineOptions options, SharedRows shared)
    : size_(size), plan_(planRowPipeline(size, steps, options)),
      stages_(WorkspaceAccess::get(workspace)), buffer_(WorkspaceAccess::get(workspace)),
      visit_(visit), context_(context), source_(options.graySource),
      measureTime_(options.measureTime) {
    MYCV_ASSERT(visit);
    range_ = steps.begin()->range;
    lighting_ = steps.begin()->lighting;
    stages_.reserve(plan_.stages);
    compile(size, steps, &stages_);
    bool mask = shared.maskInput;
    for (auto &stage : stages_) {
        stage.maskInput = mask;
        mask = stage.binary || (mask && (stage.op == RowOp::Erode3 || stage.op == RowOp::Dilate3));
    }
    if (shared.current) {
        MYCV_ASSERT(plan_.bufferedRows == 1 && !shared.history);
        current_ = shared.current;
        return;
    }
    auto rows = plan_.bufferedRows;
    if (shared.history) {
        auto &first = stages_.front();
        const auto &owner = shared.history->stages_.front();
        MYCV_ASSERT(neighborhood(first.op) && neighborhood(owner.op) && !owner.readsSharedHistory);
        first.readsSharedHistory = true;
        first.source = &owner.history;
        rows -= 2;
    }
    buffer_.resize(rows * size.width);
    current_ = buffer_.data();
    auto next = current_ + size.width;
    for (auto &stage : stages_) {
        if (!neighborhood(stage.op) || stage.readsSharedHistory) continue;
        stage.history.older = next;
        stage.history.last = next + size.width;
        next += 2 * size_t(size.width);
    }
}

void RowPipeline::apply(const Stage &s, const uint8_t *a, const uint8_t *b, const uint8_t *c,
                        uint8_t *out) {
#ifdef MYCV_ROW_PROFILE
    profile::Timer timer{s.op == RowOp::Gaussian3 ? profile::Gaussian
                         : s.op == RowOp::Erode3  ? profile::Erode
                                                  : profile::Dilate};
#endif
    switch (s.op) {
    case RowOp::Gaussian3:
#if defined(MYCV_PACKED_ROWS) || (defined(__ARM_FEATURE_SIMD32) && defined(__thumb2__))
        if (s.binary)
            return detail::gaussianMaskRow(a, b, c, size_.width, out, s.threshold, s.inverse);
#endif
        return runFilter<RowOp::Gaussian3>(a, b, c, size_.width, out, s.binary, s.threshold,
                                           s.inverse);
    case RowOp::Erode3:
        if (s.maskInput && !s.binary) return detail::maskMorphRow<true>(a, b, c, size_.width, out);
        return runFilter<RowOp::Erode3>(a, b, c, size_.width, out, s.binary, s.threshold,
                                        s.inverse);
    case RowOp::Dilate3:
        if (s.maskInput && !s.binary) return detail::maskMorphRow<false>(a, b, c, size_.width, out);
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
            detail::thresholdRow(current_, current_, size_.width, s.threshold, s.inverse);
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
    if (s.readsSharedHistory) {
        // 同源分支依次执行，最后一个分支才覆盖最旧行并轮换历史。
        const int y = int(stats_.inputRows);
        if (y) {
            apply(s, y == 1 ? row : s.source->older, s.source->last, row, current_);
            process(y - 1, 1);
        }
    } else if (s.op == RowOp::HsvMask) {
        detail::hsvMaskRow(row, current_, size_.width, range_, lighting_);
        process(int(stats_.inputRows), 1);
    } else if (s.op == RowOp::BgrToGray) {
#ifdef MYCV_ROW_PROFILE
        const auto begin = profile::now();
#endif
        const bool accelerated = plan_.backend != RowBackend::Scalar;
        if (source_ != GraySource::BGR888) {
            unpackGray(source_, row, current_, size_.width);
            if (s.binary)
                detail::thresholdRow(current_, current_, size_.width, s.threshold, s.inverse);
        } else if (s.binary)
            detail::grayThresholdRow(row, current_, size_.width, accelerated, s.threshold,
                                     s.inverse);
        else
            detail::grayRow(row, current_, size_.width, accelerated);
#ifdef MYCV_ROW_PROFILE
        profile::ticks[profile::Gray] += profile::now() - begin;
#endif
        process(int(stats_.inputRows), 1);
    } else if (s.binary && !neighborhood(s.op)) {
#ifdef MYCV_ROW_PROFILE
        const auto begin = profile::now();
#endif
        detail::thresholdRow(row, current_, size_.width, s.threshold, s.inverse);
#ifdef MYCV_ROW_PROFILE
        profile::ticks[profile::Threshold] += profile::now() - begin;
#endif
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
    const auto op = stages_.front().op;
    const int type =
        op == RowOp::BgrToGray ? graySourceType(source_) : rowOperatorTraits(op).inputType;
    MYCV_ASSERT(rows.type == type);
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
        const auto &history = s.readsSharedHistory ? *s.source : s.history;
        auto edge = size_.height == 1 ? history.last : history.older;
        apply(s, edge, history.last, edge, current_);
        process(size_.height - 1, i + 1);
    }
}

void RowPipeline::reset() {
    MYCV_ASSERT(!busy_);
    stats_ = {};
    stopped_ = false;
}
} // namespace mycv
