#include "../core/workspace.hpp"
#include "../imgproc/detail.hpp"
#include "../imgproc/gray.hpp"
#include <mycv/graph/image_graph.hpp>

namespace mycv::detail {
SubtractRows::SubtractRows(Workspace &work, size_t width, size_t slots)
    : ring_(WorkspaceAccess::get(work)), width_(width), slots_(slots) {
    MYCV_ASSERT(width && slots && slots <= ring_.max_size() / width);
    ring_.resize(width * slots);
}

uint8_t *SubtractRows::push(size_t side, int y, const uint8_t *row) {
    MYCV_ASSERT(side < 2 && received_[side] == y);
    const int other = received_[1 - side];
    auto *slot = ring_.data() + size_t(y) % slots_ * width_;
    ++received_[side];
    if (other <= y) {
        MYCV_ASSERT(size_t(y - other) < slots_);
        std::memcpy(slot, row, width_);
        return nullptr;
    }
    // 另一侧已到达同一行。结果写回等待槽，同步下游读完后才能覆盖。
    const auto *left = side == 0 ? row : slot;
    const auto *right = side == 0 ? slot : row;
    for (size_t x = 0; x < width_; ++x)
        slot[x] = uint8_t(std::max(0, int(left[x]) - right[x]));
    return slot;
}

void graphGrayThreshold(const Mat &src, Mat &dst, uint8_t threshold) {
    const bool accelerated = nativeRowBackend() != RowBackend::Scalar;
    for (int y = 0; y < src.rows; ++y)
        grayThresholdRow(src.ptr(y), dst.ptr(y), src.cols, accelerated, threshold, false);
}
} // namespace mycv::detail

namespace mycv {
bool GraphCostModel::valid() const noexcept {
    for (double w : {bgr, gray, yuv422, rgb565, down, blur, blurEdge, gaussian, gaussianBinary,
                     binary, subtract, erode, dilate, maskErode, maskDilate, transferByte,
                     dispatchRow, tileSetup, spillByte})
        if (!std::isfinite(w) || w < 0) return false;
    return true;
}

GraphCostModel GraphCostModel::f407Vga() {
    // 取自 platforms/stm32f407/vga-endurance-results.txt 中 prefix-long15 的字 17 至 21。
    constexpr double pixels = 640 * 480;
    GraphCostModel m;
    m.yuv422 = 993079 / pixels;
    m.gaussianBinary = 3682080 / pixels;
    m.maskErode = 704745 / pixels;
    m.maskDilate = 1508637 / pixels;
    return m;
}
} // namespace mycv
