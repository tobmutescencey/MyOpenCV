#pragma once
#include <cstdint>
#include <initializer_list>
#include <mycv/core/image_view.hpp>
#include <mycv/core/types.hpp>
#include <mycv/core/workspace.hpp>
#include <mycv/imgproc/color.hpp>
#include <vector>

namespace mycv {
enum class RowBackend { Auto, Scalar, AVX2, NEON };
bool rowBackendAvailable(RowBackend backend) noexcept;

// 仅选择流式 gray() / 首步 BgrToGray 的来源。YUV422 取原始 Y，不拉伸量程。
enum class GraySource : uint8_t { BGR888, GRAY8, YUYV, UYVY, RGB565_LE, RGB565_BE };
int graySourceType(GraySource source);

struct RowPipelineOptions {
    RowBackend backend = RowBackend::Auto;
    bool measureTime = false; // 统计 pushRow 和 finish 的耗时，含回调，不含等待输入的时间
    GraySource graySource = GraySource::BGR888;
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

enum class AccessPattern { Pixelwise, Neighborhood, CustomRow };
struct Halo {
    std::size_t top = 0, bottom = 0, left = 0, right = 0;
};

// 仅描述 RowOp 的行接口。原地能力指可直接改写当前工作行，不授权改写外部输入。
struct OperatorTraits {
    AccessPattern access;
    Halo halo;
    int inputType;
    bool supportsInplace;
    bool canFuseThreshold;
    int outputType = U8C1;
    bool supportsStreaming = true;
    bool requiresFullFrame = false;
    bool requiresSecondPass = false;

    std::size_t delayRows() const noexcept { return halo.bottom; }
    std::size_t historyRows() const noexcept { return halo.top + halo.bottom; }
};
OperatorTraits rowOperatorTraits(RowOp op);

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

// 借用一段连续步骤，仅需在查询或构造期间有效。
struct RowStepRange {
    RowStepRange(const RowStep *data, std::size_t count) : data(data), count(count) {}
    const RowStep *data;
    std::size_t count;
    const RowStep *begin() const { return data; }
    const RowStep *end() const { return data + count; }
    std::size_t size() const { return count; }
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
    Halo halo{}; // 同分辨率内置步骤累计的邻域范围
    bool hasCustom = false; // 自定义步骤可读取整行，不能据 halo 推断其水平范围
    std::size_t fusedSteps = 0; // 被合并的步骤数
    // 输出行借用内部存储，回调自行保留的结果另计。
    MemoryRequirement memoryRequirement() const noexcept {
        return {workspaceBytes, 0, 0, 1, MemoryBound::UpperBound};
    }
};

RowPipelinePlan planRowPipeline(Size size, std::initializer_list<RowStep> steps,
                                RowPipelineOptions options = {});
RowPipelinePlan planRowPipeline(Size size, RowStepRange steps, RowPipelineOptions options = {});
std::size_t rowPipelineWorkspaceBytes(Size size, std::initializer_list<RowStep> steps);

// BgrToGray 由 graySource 指定输入，HsvMask 固定 U8C3，其他首步固定 U8C1。
// 工作区在对象生存期内独占。
// 所有邻域算子均为 3×3。Sobel 输出饱和到 [0,255] 的单向梯度。
class RowPipeline {
    template <std::size_t> friend class ImageGraphStream;
    // 同步图调度器可借用同深度的当前行或同源首级的历史行。
    struct SharedRows {
        explicit SharedRows() = default;
        uint8_t *current = nullptr;
        const RowPipeline *history = nullptr;
        bool maskInput = false;
    };

  public:
    RowPipeline(Size size, std::initializer_list<RowStep> steps, Workspace &workspace,
                RowVisitor visit, void *context = nullptr, RowPipelineOptions options = {});
    RowPipeline(Size size, RowStepRange steps, Workspace &workspace, RowVisitor visit,
                void *context = nullptr, RowPipelineOptions options = {});
    RowPipeline(Size size, RowStepRange steps, Workspace &workspace, RowVisitor visit,
                void *context, RowPipelineOptions options, SharedRows shared);
    RowPipeline(const RowPipeline &) = delete;
    RowPipeline &operator=(const RowPipeline &) = delete;
    static constexpr std::size_t stageBytes() noexcept { return sizeof(Stage); }
    const RowPipelinePlan &plan() const noexcept { return plan_; }
    const RowPipelineStats &stats() const noexcept { return stats_; }
    void pushRow(const uint8_t *row, std::size_t bytes);
    // 同步提交连续若干行，可带填充。总行数到齐后仍需显式 finish()。
    void pushRows(ConstImageView rows);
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
            const History *source;
        };
        RowOp op;
        uint8_t threshold = 0;
        bool binary = false, inverse = false;
        bool readsSharedHistory : 1;
        bool maskInput : 1;
    };
    friend RowPipelinePlan planRowPipeline(Size, RowStepRange, RowPipelineOptions);
    static RowPipelinePlan compile(Size size, RowStepRange steps, std::pmr::vector<Stage> *output);
    Size size_;
    RowPipelinePlan plan_;
    std::pmr::vector<Stage> stages_;
    std::pmr::vector<uint8_t> buffer_;
    uint8_t *current_ = nullptr;
    RowVisitor visit_;
    void *context_;
    RowPipelineStats stats_;
    HsvRange range_;
    HsvLighting lighting_;
    GraySource source_;
    bool measureTime_;
    bool busy_ = false, stopped_ = false;

    void process(int y, std::size_t first);
    void apply(const Stage &stage, const uint8_t *top, const uint8_t *mid, const uint8_t *bottom,
               uint8_t *out);
};
} // namespace mycv
