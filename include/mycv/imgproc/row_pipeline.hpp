#pragma once
#include <cstdint>
#include <initializer_list>
#include <mycv/core/types.hpp>
#include <mycv/core/workspace.hpp>
#include <mycv/imgproc/color.hpp>
#include <vector>

namespace mycv {
enum class RowBackend { Auto, Scalar, AVX2, NEON };
bool rowBackendAvailable(RowBackend backend) noexcept;

struct RowPipelineOptions {
    RowBackend backend = RowBackend::Auto;
    bool measureTime = false; // 统计 pushRow 和 finish 的耗时，含回调，不含等待输入的时间
};

struct RowPipelineStats {
    std::size_t inputRows = 0, outputRows = 0;
    std::uint64_t elapsedNs = 0;
};

enum class RowOp {
    BgrToGray,
    Binary,
    BinaryInv,
    Gaussian3,
    SobelX,
    SobelY,
    Erode3,
    Dilate3,
    Custom,
    HsvMask
};
using RowTransform = void (*)(int y, uint8_t *row, std::size_t width, void *context);

struct RowStep {
    RowOp op;
    uint8_t threshold = 127; // 仅 Binary 和 BinaryInv 使用
    RowTransform transform = nullptr; // Custom 原地处理 U8C1 行
    void *context = nullptr;

    HsvRange range{};
    HsvLighting lighting{};

    static RowStep hsvMask(HsvRange bounds, HsvLighting options = {}) {
        RowStep step{RowOp::HsvMask};
        step.range = bounds;
        step.lighting = options;
        return step;
    }

    static RowStep custom(RowTransform fn, void *user = nullptr) {
        return {RowOp::Custom, 0, fn, user};
    }
};

// 每行同步输出 U8C1，y 从 0 开始。回调返回后行指针失效。
using RowVisitor = void (*)(int y, const uint8_t *row, std::size_t width, void *context);
struct RowPipelinePlan {
    RowBackend backend = RowBackend::Scalar; // 灰度及 Sobel 可用的后端，短行和尾部使用标量
    std::size_t inputRowBytes = 0;
    std::size_t stages = 0; // 合并后的执行级数
    std::size_t delayRows = 0; // 邻域算子的累计延迟
    std::size_t bufferedRows = 0; // 内部单通道像素行数
    std::size_t workspaceBytes = 0; // 含执行表和最坏对齐填充
};

RowPipelinePlan planRowPipeline(Size size, std::initializer_list<RowStep> steps,
                                RowPipelineOptions options = {});
std::size_t rowPipelineWorkspaceBytes(Size size, std::initializer_list<RowStep> steps);

// 首步为 BgrToGray 或 HsvMask 时输入 U8C3，否则输入 U8C1。工作区在对象生存期内独占。
// 所有邻域算子均为 3×3。Sobel 输出饱和到 [0,255] 的单向梯度。
class RowPipeline {
  public:
    RowPipeline(Size size, std::initializer_list<RowStep> steps, Workspace &workspace,
                RowVisitor visit, void *context = nullptr, RowPipelineOptions options = {});
    RowPipeline(const RowPipeline &) = delete;
    RowPipeline &operator=(const RowPipeline &) = delete;
    const RowPipelinePlan &plan() const noexcept { return plan_; }
    const RowPipelineStats &stats() const noexcept { return stats_; }
    void pushRow(const uint8_t *row, std::size_t bytes);
    void finish();
    void reset();

  private:
    struct Stage {
        struct History {
            uint8_t *older, *last;
        };
        struct Transform {
            RowTransform fn;
            void *context;
        };
        union {
            History history{};
            Transform custom;
        };
        RowOp op;
        uint8_t threshold = 0;
        bool binary = false, inverse = false;
    };
    friend RowPipelinePlan planRowPipeline(Size, std::initializer_list<RowStep>,
                                           RowPipelineOptions);
    static RowPipelinePlan compile(Size size, std::initializer_list<RowStep> steps,
                                   std::pmr::vector<Stage> *output);
    Size size_;
    RowPipelinePlan plan_;
    std::pmr::vector<Stage> stages_;
    std::pmr::vector<uint8_t> buffer_;
    uint8_t *current_ = nullptr, *extra_ = nullptr;
    RowVisitor visit_;
    void *context_;
    RowPipelineStats stats_;
    HsvRange range_;
    HsvLighting lighting_;
    bool measureTime_;
    bool busy_ = false, stopped_ = false;

    void process(int y, std::size_t first);
    void apply(const Stage &stage, const uint8_t *top, const uint8_t *mid, const uint8_t *bottom,
               uint8_t *out);
};
} // namespace mycv
