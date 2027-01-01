#include "../core/workspace.hpp"
#include "../core/workspace_layout.hpp"
#include "detail.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mycv/core/check.hpp>
#include <mycv/core/mat.hpp>
#include <mycv/core/types.hpp>
#include <mycv/imgproc/geom.hpp>
#include <stdexcept>
#include <type_traits>
#include <vector>
namespace mycv {
namespace {
// 每个方向的两个权重之和为 2^11。双线性插值先横向、再纵向加权，
// 最后统一除以 2^22 并舍入，避免在中间步骤丢失精度。
constexpr int COEF_BITS = 11;
constexpr int COEF_SCALE = 1 << COEF_BITS; // 2048
constexpr int ACC_SHIFT = COEF_BITS * 2; // 22

// 一维的起点索引&2个权重：
// 规定半像素中心：(d+0.5)*scale-0.5
// 预先算出缩放所需的映射表,
// 一次性算好：每个输出位置对应源图哪两个像素、各占多少权重，从而避免在逐像素循环里反复做浮点运算。
void buildTable(int dstN, int srcN, double scale, std::pmr::vector<int> &ofs,
                std::pmr::vector<uint16_t> &w) {
    ofs.resize(dstN);
    w.resize(static_cast<size_t>(dstN) * 2);

    for (int d = 0; d < dstN; ++d) {
        double f = (d + 0.5) * scale - 0.5;
        int s = static_cast<int>(std::floor(f));
        f -= s;

        if (s < 0) {
            // 左/上边界情况，舍掉
            s = 0;
            f = 0.0;
        }
        if (s >= srcN - 1) {
            s = srcN - 1;
            f = 0.0;
        }

        ofs[d] = s;
        const int w1 = static_cast<int>(std::lround(f * COEF_SCALE));

        // 构造权重和为2048
        w[size_t(d) * 2 + 1] = static_cast<uint16_t>(w1);
        w[size_t(d) * 2 + 0] = static_cast<uint16_t>(COEF_SCALE - w1);
    }
}

} // namespace

static bool halfScale(Size src, Size dst) {
    return 2LL * dst.width == src.width && 2LL * dst.height == src.height;
}

MemoryRequirement resizeMemory(Size srcSize, int type, Size dstSize, int interpolation) {
    if (interpolation != INTER_LINEAR) throw std::runtime_error("resize: 目前只支持INTER_LINEAR");
    MYCV_ASSERT(srcSize.width > 0 && srcSize.height > 0);
    MYCV_ASSERT(dstSize.width > 0 && dstSize.height > 0);
    MYCV_ASSERT(type == U8C1 || type == U8C3);
    detail::WorkspaceLayout layout;
    if (!halfScale(srcSize, dstSize)) {
        for (int n : {dstSize.width, dstSize.height}) {
            layout.add<int>(n);
            layout.add<uint16_t>(n, 2);
        }
    }
    return layout.finish(dstSize.width, dstSize.height, channels(type));
}

Mat resize(const Mat &src, Size dstSize, int interpolation) {
    Mat dst;
    resize(src, dst, dstSize, interpolation);
    return dst;
}

void resize(const Mat &input, Mat &dst, Size dstSize, int interpolation) {
    Workspace workspace;
    resize(input, dst, dstSize, workspace, interpolation);
}

void resize(const Mat &input, Mat &dst, Size dstSize, Workspace &workspace, int interpolation) {
    MYCV_ASSERT(!input.empty());
    const Size srcSize{input.cols, input.rows};
    resizeMemory(srcSize, input.type, dstSize, interpolation);
    auto pool = WorkspaceAccess::get(workspace);
    const Mat src = detail::readable(input, dst);
    const int cn = channels(src.type);
    const int dn = dstSize.width;
    const int dm = dstSize.height;

    // 精确缩小一半时，半像素映射让四个权重都等于 1/4。只在最后舍入。
    if (halfScale(srcSize, dstSize)) {
        dst.create(dm, dn, src.type);
        auto half = [&](auto channelsTag) {
            constexpr size_t C = decltype(channelsTag)::value;
            detail::parallelRows(dst, [&](int y) {
                const auto a = src.ptr(2 * y);
                const auto b = src.ptr(2 * y + 1);
                auto out = dst.ptr(y);
                for (size_t x = 0; x < size_t(dn); ++x) {
                    for (size_t c = 0; c < C; ++c) {
                        const auto i = 2 * x * C + c;
                        out[x * C + c] = (a[i] + a[i + C] + b[i] + b[i + C] + 2) >> 2;
                    }
                }
            });
        };
        if (cn == 1)
            half(std::integral_constant<int, 1>{});
        else
            half(std::integral_constant<int, 3>{});
        return;
    }

    const double scaleX = static_cast<double>(src.cols) / dn;
    const double scaleY = static_cast<double>(src.rows) / dm;

    std::pmr::vector<int> xofs(pool), yofs(pool);
    std::pmr::vector<uint16_t> xw(pool), yw(pool);
    buildTable(dn, src.cols, scaleX, xofs, xw);
    buildTable(dm, src.rows, scaleY, yofs, yw);

    dst.create(dm, dn, src.type);

    detail::parallelRows(dst, [&, cn, dn](int dy) {
        const uint8_t *r0 = src.ptr(yofs[dy]);
        const uint8_t *r1 = src.ptr(std::min(yofs[dy] + 1, src.rows - 1));
        uint8_t *d = dst.ptr(dy);
        const int b0 = yw[size_t(dy) * 2 + 0];
        const int b1 = yw[size_t(dy) * 2 + 1];

        for (int dx = 0; dx < dn; ++dx) {
            const size_t x0 = size_t(xofs[dx]) * cn;
            const size_t x1 = size_t(std::min(xofs[dx] + 1, src.cols - 1)) * cn;
            const int a0 = xw[size_t(dx) * 2 + 0];
            const int a1 = xw[size_t(dx) * 2 + 1];

            for (int k = 0; k < cn; ++k) {
                // 权重和 = 2048*2048，最大累加 255*2048*2048 < INT_MAX，不会溢出。太棒了👍
                const int acc = r0[x0 + k] * a0 * b0 + r0[x1 + k] * a1 * b0 + r1[x0 + k] * a0 * b1 +
                                r1[x1 + k] * a1 * b1;
                d[size_t(dx) * cn + k] =
                    static_cast<uint8_t>((acc + (1 << (ACC_SHIFT - 1))) >> ACC_SHIFT);
            }
        }
    });
}
} // namespace mycv