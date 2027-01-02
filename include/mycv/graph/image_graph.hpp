#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mycv/core/arithm.hpp>
#include <mycv/core/buffer_schedule.hpp>
#include <mycv/core/check.hpp>
#include <mycv/graph/cost_model.hpp>
#include <mycv/imgproc/color.hpp>
#include <mycv/imgproc/filter.hpp>
#include <mycv/imgproc/row_pipeline.hpp>
#include <mycv/imgproc/thresh.hpp>
#include <mycv/video/tracking.hpp>
#include <variant>

namespace mycv {
// 整帧使用单个 U8C3 输入，流式 gray() 可通过 graySource
// 指定格式。灰度和降采样直接读输入，其余节点引用此前的 U8C1 结果。
class GraphStep {
  public:
    static GraphStep gray() { return GraphStep(Op::Gray); }
    static GraphStep pyrDownGray() { return GraphStep(Op::Down); }
    static GraphStep blur(size_t input, Size kernel) { return GraphStep(Op::Blur, input, kernel); }
    static GraphStep gaussian3(size_t input) { return GraphStep(Op::Gaussian3, input); }
    static GraphStep erode3(size_t input) { return GraphStep(Op::Erode3, input); }
    static GraphStep dilate3(size_t input) { return GraphStep(Op::Dilate3, input); }
    static GraphStep subtract(size_t left, size_t right) {
        GraphStep step(Op::Subtract, left);
        step.right_ = right;
        return step;
    }
    static GraphStep binary(size_t input, uint8_t threshold) {
        return GraphStep(Op::Binary, input, {}, threshold);
    }

  private:
    enum class Op { Gray, Down, Blur, Binary, Gaussian3, Erode3, Dilate3, Subtract };
    GraphStep(Op op, size_t input = 0, Size kernel = {}, uint8_t threshold = 0)
        : op_(op), input_(input), kernel_(kernel), threshold_(threshold) {}
    bool root() const { return op_ == Op::Gray || op_ == Op::Down; }
    Op op_;
    size_t input_, right_ = 0;
    Size kernel_;
    uint8_t threshold_;
    template <size_t> friend class ImageGraphPlan;
    template <size_t> friend class ImageGraphStream;
};

namespace detail {
// 两路各自按行号递增。任一时刻只有领先的一侧需要排队。
class SubtractRows {
  public:
    SubtractRows(Workspace &work, size_t width, size_t slots);
    uint8_t *push(size_t side, int y, const uint8_t *row);
    void reset() { received_ = {}; }
    bool complete(int height) const { return received_[0] == height && received_[1] == height; }

  private:
    std::pmr::vector<uint8_t> ring_;
    size_t width_, slots_;
    std::array<int, 2> received_{};
};

void graphGrayThreshold(const Mat &src, Mat &dst, uint8_t threshold);
} // namespace detail

// 每个指定输出按各自的行号顺序交付。回调返回后不可保留 row。
using GraphRowVisitor = void (*)(size_t node, int y, const uint8_t *row, size_t width,
                                 void *context);

template <size_t N> struct GraphStreamPlan {
    size_t segments = 0;
    size_t reusedBytes = 0; // 相对逐段独占节省的行字节数
    std::array<size_t, N> rowOwner{}; // 段末节点索引，非流水线段为 N
    std::array<size_t, N> historyOwner{}; // 首级邻域的历史行拥有者，其他段为 N
    std::array<size_t, N> dispatchDepth{};
    std::array<size_t, N> waitingRows{}; // 汇合节点独占的等待槽数，其余为零
    size_t workspaceBytes = 0; // 复用后上界，包含每段的最坏对齐开销
    std::array<size_t, N> delayRows{}; // 从外部输入到各节点的累计延迟
};

struct GraphResources {
    // 外部输入、计划和执行器对象不占用 arena。未计栈、外部行填充或回调存储。
    size_t inputBytes = 0, planObjectBytes = 0, executorObjectBytes = 0;
    size_t arenaBytes = 0, alignment = 1;
    // 整帧各类独立峰值可能出现在不同时刻，不能直接相加。
    size_t materializedOutputBytes = 0, intermediatePeakBytes = 0, workspaceBytes = 0;
    // 多段流式 workspaceBytes 的五项组成。
    size_t historyBytes = 0, currentRowBytes = 0, waitingBytes = 0;
    size_t executionTableBytes = 0, alignmentPaddingBytes = 0;
    size_t maxDispatchDepth = 0;

    bool fitsArena(size_t capacity) const noexcept { return arenaBytes <= capacity; }
};

enum class GraphRowMode { UNSUPPORTED, FRAME, LINEAR_STREAM, GRAPH_STREAM, TILED };
enum class GraphRowPolicy { MIN_ARENA, PREFER_FRAME, STREAM_ONLY, MIN_COST };

struct GraphRowPlan {
    GraphRowMode mode = GraphRowMode::UNSUPPORTED;
    GraphResources resources{};
    bool fits = false;
    size_t tileRows = 0, haloRows = 0; // 条带输入高度和单侧重叠半径，单位为行。
    GraphCost cost{};
};

// MIN_COST 依次报告当前图的执行候选，包括超出预算的方案。
// 计划引用仅在同步回调期间有效，如需保留请复制。
using GraphCandidateVisitor = void (*)(const GraphRowPlan &, void *);

template <size_t N> class ImageGraphStream;

// 前 N 个计划条目为节点输出，后 N 个为各自的工作区。节点按数组顺序同步执行。
template <size_t N> class ImageGraphPlan {
    static_assert(N > 0 && N <= std::numeric_limits<size_t>::max() / 2);
    using Op = GraphStep::Op;

  public:
    ImageGraphPlan(Size input, const std::array<GraphStep, N> &steps,
                   std::initializer_list<size_t> outputs,
                   size_t budget = std::numeric_limits<size_t>::max(),
                   PlanningStrategy strategy = PlanningStrategy::FirstFit)
        : input_(input), steps_(steps), layout_(compile(outputs, strategy, {})) {
        if (layout_.bytes() > budget) MYCV_THROW(std::bad_alloc());
    }

    // 将相同纯算子的消费者重定向到首个等价节点。保留原始编号和所有指定输出，
    // 避免两个保留结果共用可写存储。
    static std::array<GraphStep, N>
    eliminateCommonSubexpressions(std::array<GraphStep, N> steps,
                                  std::initializer_list<size_t> outputs) {
        std::array<bool, N> live{};
        for (auto id : outputs)
            live.at(id) = true;
        for (size_t i = N; i-- > 0;) {
            const auto &s = steps[i];
            if (s.root()) continue;
            MYCV_ASSERT(s.input_ < i && (s.op_ != Op::Subtract || s.right_ < i));
            if (!live[i]) continue;
            live[s.input_] = true;
            if (s.op_ == Op::Subtract) live[s.right_] = true;
        }
        std::array<size_t, N> representative{};
        for (size_t i = 0; i < N; ++i) {
            if (!live[i]) continue;
            auto &s = steps[i];
            if (!s.root()) s.input_ = representative[s.input_];
            if (s.op_ == Op::Subtract) s.right_ = representative[s.right_];
            representative[i] = i;
            for (size_t j = 0; j < i; ++j) {
                const auto &t = steps[j];
                if (live[j] && s.op_ == t.op_ && s.input_ == t.input_ && s.right_ == t.right_ &&
                    s.kernel_.width == t.kernel_.width && s.kernel_.height == t.kernel_.height &&
                    s.threshold_ == t.threshold_) {
                    representative[i] = j;
                    break;
                }
            }
        }
        return steps;
    }

    // 初始化时搜索融合边界，随后用相同参数和 MIN_COST 调用 planRows 或 runRows。
    // 容量约束所选执行方式，整帧布局可能需要更多内存。
    // 每张图最多 12 个可选切点时穷举组合，超过时只比较原切分与各单切点方案。
    static ImageGraphPlan optimizeFusion(Size input, const std::array<GraphStep, N> &steps,
                                         std::initializer_list<size_t> outputs, size_t capacity,
                                         GraySource source = GraySource::BGR888,
                                         const GraphCostModel &model = {},
                                         PlanningStrategy strategy = PlanningStrategy::FirstFit,
                                         bool enableCse = true) {
        ImageGraphPlan best(input, steps, outputs, std::numeric_limits<size_t>::max(), strategy);
        auto score = best.planRows(capacity, source, GraphRowPolicy::MIN_COST, model);
        if (score.mode == GraphRowMode::UNSUPPORTED)
            MYCV_THROW(std::invalid_argument("optimizeFusion: incompatible graph or input format"));

        auto search = [&](const ImageGraphPlan &base, size_t firstTrial) {
            std::array<size_t, N> edges{};
            size_t count = 0;
            for (size_t end = 0; end < N; ++end)
                for (size_t j = base.segmentFirst_[end]; j < end; ++j)
                    edges[count++] = j;

            const bool exhaustive = count <= 12;
            const size_t trials = exhaustive ? (size_t{1} << count) - 1 : count;
            for (size_t trial = firstTrial; trial <= trials; ++trial) {
                std::array<bool, N> cutAfter{};
                if (exhaustive) {
                    for (size_t j = 0; j < count; ++j)
                        cutAfter[edges[j]] = (trial >> j) & 1;
                } else if (trial) {
                    cutAfter[edges[trial - 1]] = true;
                }
                ImageGraphPlan candidate(input, base.steps_, outputs, strategy, cutAfter);
                const auto plan =
                    candidate.planRows(capacity, source, GraphRowPolicy::MIN_COST, model);
                if (!plan.fits) continue;
                if (!score.fits || plan.cost.total() < score.cost.total() ||
                    (plan.cost.total() == score.cost.total() &&
                     plan.resources.arenaBytes < score.resources.arenaBytes)) {
                    best = candidate;
                    score = plan;
                }
            }
        };
        search(best, 1);
        if (enableCse) {
            const auto shared = eliminateCommonSubexpressions(steps, outputs);
            for (size_t i = 0; i < N; ++i) {
                if (shared[i].input_ != steps[i].input_ || shared[i].right_ != steps[i].right_) {
                    const ImageGraphPlan base(input, shared, outputs,
                                              std::numeric_limits<size_t>::max(), strategy);
                    search(base, 0);
                    break;
                }
            }
        }
        if (!score.fits) MYCV_THROW(std::bad_alloc());
        return best;
    }

    const MemoryPlan<2 * N> &layout() const noexcept { return layout_; }
    bool pruned(size_t i) const { return !needed_.at(i); }

    GraphResources frameRequirements() const {
        GraphResources r;
        r.inputBytes = size_t(input_.width) * 3 * input_.height;
        r.planObjectBytes = sizeof(*this);
        r.arenaBytes = layout_.bytes();
        r.alignment = layout_.alignment();
        for (size_t i = 0; i < N; ++i) {
            if (keep_[i]) r.materializedOutputBytes += layout_.lifetime(i).bytes;
            r.workspaceBytes = std::max(r.workspaceBytes, layout_.lifetime(N + i).bytes);
            size_t live = 0;
            for (size_t j = 0; j <= i; ++j) {
                const auto b = layout_.lifetime(j);
                if (!keep_[j] && i < b.end) live += b.bytes;
            }
            r.intermediatePeakBytes = std::max(r.intermediatePeakBytes, live);
        }
        return r;
    }

    GraphResources streamRequirements(RowPipelineOptions options = {}) const {
        const auto plan = streamPlan(options);
        GraphResources r;
        r.inputBytes = size_t(input_.width) * elemSize(graySourceType(options.graySource));
        r.planObjectBytes = sizeof(*this);
        r.executorObjectBytes = sizeof(ImageGraphStream<N>);
        r.arenaBytes = r.workspaceBytes = plan.workspaceBytes;
        for (size_t i = 0; i < N; ++i) {
            if (plan.waitingRows[i]) {
                r.waitingBytes += plan.waitingRows[i] * input_.width;
            } else if (segmentFirst_[i] != N) {
                const auto part = planRowPipeline(input_, segment(i), options);
                if (plan.rowOwner[i] == i) r.currentRowBytes += input_.width;
                const auto shared = plan.historyOwner[i] != N && plan.historyOwner[i] != i;
                r.historyBytes += (part.bufferedRows - 1 - (shared ? 2 : 0)) * input_.width;
                r.executionTableBytes += part.stages * RowPipeline::stageBytes();
            }
            r.maxDispatchDepth = std::max(r.maxDispatchDepth, plan.dispatchDepth[i]);
        }
        r.alignmentPaddingBytes = r.workspaceBytes - r.waitingBytes - r.historyBytes -
                                  r.currentRowBytes - r.executionTableBytes;
        return r;
    }

    Size outputSize(size_t i) const { return sizes_.at(i); }
    bool fused(size_t i) const { return fused_.at(i); }

    // 流式段按末节点索引。仅一段覆盖全图时才可直接接收和交付行。
    bool streamsAt(size_t i) const { return starts_.at(i) != N; }
    RowPipelinePlan rowPlan(size_t i, RowPipelineOptions options = {}) const {
        MYCV_ASSERT(streamsAt(i));
        return planRowPipeline(sizes_[i], range(i), options);
    }
    bool canStream() const { return starts_[N - 1] == 0; }
    RowPipeline makeStream(Workspace &work, RowVisitor visit, void *context = nullptr,
                           RowPipelineOptions options = {}) const {
        MYCV_ASSERT(canStream());
        return RowPipeline(input_, range(N - 1), work, visit, context, options);
    }

    // 多路同步流允许分支和中间输出。保留原有单段 makeStream 的语义。
    bool canStreamGraph() const noexcept { return streamable_; }
    GraphStreamPlan<N> streamPlan(RowPipelineOptions options = {}) const {
        MYCV_ASSERT(streamable_);
        GraphStreamPlan<N> plan;
        plan.rowOwner.fill(N);
        plan.historyOwner.fill(N);
        auto &depth = plan.dispatchDepth;
        bool hasJoin = false;
        for (size_t i = 0; i < N; ++i) {
            const auto &s = steps_[i];
            if (!needed_[i]) continue;
            const auto prior = s.root() ? 0 : plan.delayRows[s.input_];
            if (s.op_ == Op::Subtract) {
                depth[i] = 1 + std::max(depth[s.input_], depth[s.right_]);
                plan.delayRows[i] = std::max(prior, plan.delayRows[s.right_]);
                hasJoin = true;
                continue;
            }
            plan.delayRows[i] = prior + rowOperatorTraits(rows_[i].op).delayRows();
            if (segmentFirst_[i] == N) continue;
            const auto part = planRowPipeline(input_, segment(i), options);
            const auto &first = steps_[segmentFirst_[i]];
            depth[i] = first.root() ? 1 : 1 + depth[first.input_];
            // 邻域段会把当前行轮换进历史，必须独占。其余段暂记为 N，逆序分配。
            if (part.bufferedRows > 1) plan.rowOwner[i] = i;
            MYCV_ASSERT(part.workspaceBytes <=
                        std::numeric_limits<size_t>::max() - plan.workspaceBytes);
            plan.workspaceBytes += part.workspaceBytes;
            ++plan.segments;
        }
        // 每条转发边严格增加深度。同步递归和逐段 finish 都在返回后才进入
        // 下一个同深度段。逆序构造时先分配拥有者，借用段仅在 pushRow 内使用。
        std::array<size_t, N + 1> owner;
        owner.fill(N);
        for (size_t i = N; i-- > 0;) {
            if (segmentFirst_[i] == N || plan.rowOwner[i] == i) continue;
            auto &slot = owner[depth[i]];
            if (slot == N) {
                slot = i;
            } else {
                plan.workspaceBytes -= input_.width;
                plan.reusedBytes += input_.width;
            }
            plan.rowOwner[i] = slot;
        }
        // 同一父节点按声明顺序分发行。最后一个直接邻域消费者负责轮换，
        // 其余消费者只读两行历史。仅共享首级，后续级的输入可能不同。
        owner.fill(N);
        for (size_t i = N; i-- > 0;) {
            const auto first = segmentFirst_[i];
            if (first == N ||
                rowOperatorTraits(rows_[first].op).access != AccessPattern::Neighborhood)
                continue;
            auto &slot = owner[steps_[first].input_];
            if (slot == N) {
                slot = i;
            } else {
                const auto bytes = 2 * size_t(input_.width);
                plan.workspaceBytes -= bytes;
                plan.reusedBytes += bytes;
            }
            plan.historyOwner[i] = slot;
        }
        if (hasJoin) planWaitingRows(plan);
        return plan;
    }

    ImageGraphStream<N> makeGraphStream(Workspace &work, GraphRowVisitor visit,
                                        void *context = nullptr,
                                        RowPipelineOptions options = {}) const {
        return ImageGraphStream<N>(*this, work, visit, context, options);
    }

    // 预算只约束 arena。选择按各节点行号递增交付的执行方式，跨节点顺序未指定。
    // 容量不足时返回最小候选及其需求，格式或算子不兼容时返回 UNSUPPORTED。
    GraphRowPlan planRows(size_t capacity, GraySource source = GraySource::BGR888,
                          GraphRowPolicy policy = GraphRowPolicy::MIN_ARENA,
                          const GraphCostModel &model = {}, GraphCandidateVisitor inspect = nullptr,
                          void *context = nullptr) const {
        const auto type = graySourceType(source);
        GraphRowPlan best;
        if ((source == GraySource::YUYV || source == GraySource::UYVY) && input_.width % 2)
            return best;
        const bool byCost = policy == GraphRowPolicy::MIN_COST;
        if (byCost && !model.valid())
            MYCV_THROW(std::invalid_argument("expected finite nonnegative graph costs"));
        auto consider = [&](GraphRowPlan candidate) {
            if (byCost) {
                candidate.cost = estimate(candidate, source, model);
                if (inspect) inspect(candidate, context);
            }
            // 全部超预算时保留内存需求最小的方案。可行方案同分时优先选较小的 arena，
            // 若仍相同则保留先出现的候选，确保结果可复现。
            bool replace = candidate.resources.arenaBytes < best.resources.arenaBytes;
            if (best.mode == GraphRowMode::UNSUPPORTED || candidate.fits != best.fits)
                replace = best.mode == GraphRowMode::UNSUPPORTED || candidate.fits;
            else if (byCost && candidate.fits && candidate.cost.total() != best.cost.total())
                replace = candidate.cost.total() < best.cost.total();
            else if (candidate.fits && policy == GraphRowPolicy::PREFER_FRAME)
                replace = true;
            if (replace) best = candidate;
        };
        if (source == GraySource::BGR888 && policy != GraphRowPolicy::STREAM_ONLY) {
            const auto frame = frameRequirements();
            consider({GraphRowMode::FRAME, frame, frame.fitsArena(capacity)});
            if (best.fits && policy == GraphRowPolicy::PREFER_FRAME) return best;
        }
        if (!canStreamGraph()) {
            if (best.mode != GraphRowMode::UNSUPPORTED) planTiles(capacity, policy, consider);
            return best;
        }

        RowPipelineOptions options;
        options.graySource = source;
        auto stream = streamRequirements(options);
        // runRows 接收完整的借用输入。单链与单段图流使用相同的行工作区。
        stream.inputBytes = size_t(input_.width) * elemSize(type) * input_.height;
        const bool linear = canStream();
        if (linear) stream.executorObjectBytes = sizeof(RowPipeline);
        consider({linear ? GraphRowMode::LINEAR_STREAM : GraphRowMode::GRAPH_STREAM, stream,
                  stream.fitsArena(capacity)});
        return best;
    }

    // 同步借用完整输入和独占 arena，二者不得重叠。行指针仅在回调期间有效。
    // 回调抛错立即停止，已交付行不回滚。下次调用重新创建执行器。
    GraphRowPlan runRows(const Mat &input, void *arena, size_t capacity, GraphRowVisitor visit,
                         void *context = nullptr, GraySource source = GraySource::BGR888,
                         GraphRowPolicy policy = GraphRowPolicy::MIN_ARENA,
                         const GraphCostModel &model = {}) const {
        MYCV_ASSERT(visit && !input.empty() && input.type == graySourceType(source) &&
                    input.cols == input_.width && input.rows == input_.height);
        const auto plan = planRows(capacity, source, policy, model);
        if (plan.mode == GraphRowMode::UNSUPPORTED)
            MYCV_THROW(std::invalid_argument("runRows: incompatible graph or input format"));
        if (!plan.fits) MYCV_THROW(std::bad_alloc());
        if (plan.mode == GraphRowMode::FRAME) {
            const auto images = run(input, arena, capacity);
            for (size_t i = 0; i < N; ++i)
                if (keep_[i])
                    for (int y = 0; y < images[i].rows; ++y)
                        visit(i, y, images[i].ptr(y), images[i].cols, context);
            return plan;
        }

        MYCV_ASSERT(arena);
        const auto *base = static_cast<const uint8_t *>(arena);
        const std::less_equal<const uint8_t *> before;
        MYCV_ASSERT(
            before(base + plan.resources.arenaBytes, input.data) ||
            before(input.ptr(input.rows - 1) + size_t(input.cols) * elemSize(input.type), base));
        if (plan.mode == GraphRowMode::TILED) {
            runTiles(input, arena, plan, visit, context);
            return plan;
        }
        Workspace work(arena, plan.resources.arenaBytes);
        RowPipelineOptions options;
        options.graySource = source;
        if (plan.mode == GraphRowMode::LINEAR_STREAM) {
            struct Sink {
                GraphRowVisitor visit;
                void *context;
            } sink{visit, context};
            auto forward = [](int y, const uint8_t *row, size_t width, void *ctx) {
                auto &out = *static_cast<Sink *>(ctx);
                out.visit(N - 1, y, row, width, out.context);
            };
            auto stream = makeStream(work, forward, &sink, options);
            stream.pushRows(ConstImageView(input));
            stream.finish();
        } else {
            auto stream = makeGraphStream(work, visit, context, options);
            stream.pushRows(ConstImageView(input));
            stream.finish();
        }
        return plan;
    }

    // 仅保留指定输出，返回的 Mat 借用 arena，复用或释放前须读完。
    std::array<Mat, N> run(const Mat &bgr, void *arena, size_t capacity) const {
        MYCV_ASSERT(!bgr.empty() && bgr.type == U8C3 && bgr.cols == input_.width &&
                    bgr.rows == input_.height);
        layout_.address(0, arena, capacity); // 首次写入前核对整个布局
        const auto *base = static_cast<const uint8_t *>(arena);
        const std::less_equal<const uint8_t *> before;
        MYCV_ASSERT(before(base + layout_.bytes(), bgr.data) ||
                    before(bgr.ptr(bgr.rows - 1) + size_t(bgr.cols) * 3, base));
        std::array<Mat, N> images;
        for (size_t i = 0; i < N; ++i) {
            if (!needed_[i] || fused_[i]) continue;
            const auto &step = steps_[i];
            auto &dst = images[i];
            dst = Mat::wrap(sizes_[i].height, sizes_[i].width, U8C1,
                            layout_.address(i, arena, capacity), layout_.lifetime(i).bytes);
            auto work = layout_.workspace(N + i, arena, capacity);
            if (streamsAt(i)) {
                const auto &first = steps_[starts_[i]];
                const Mat &src = first.root() ? bgr : images[first.input_];
                auto store = [](int y, const uint8_t *row, size_t bytes, void *ctx) {
                    std::memcpy(static_cast<Mat *>(ctx)->ptr(y), row, bytes);
                };
                RowPipeline pipe(sizes_[i], range(i), work, store, &dst);
                pipe.pushRows(ConstImageView(src));
                pipe.finish();
                continue;
            }
            switch (step.op_) {
            case Op::Subtract:
                subtract(images[step.input_], images[step.right_], dst);
                break;
            case Op::Gaussian3:
            case Op::Erode3:
            case Op::Dilate3:
                MYCV_THROW(std::logic_error("ImageGraphPlan: missing row segment"));
            case Op::Gray:
                cvtColor(bgr, dst, COLOR_BGR2GRAY);
                break;
            case Op::Down:
                pyrDownGray(bgr, dst, work);
                break;
            case Op::Blur:
                blur(images[step.input_], dst, step.kernel_, work);
                break;
            case Op::Binary:
                if (fused_[step.input_])
                    detail::graphGrayThreshold(bgr, dst, step.threshold_);
                else
                    threshold(images[step.input_], dst, step.threshold_, 255, THRESH_BINARY);
                break;
            }
        }
        for (size_t i = 0; i < N; ++i)
            if (!keep_[i]) images[i].release();
        return images;
    }

  private:
    friend class ImageGraphStream<N>;

    GraphCost estimate(const GraphRowPlan &plan, GraySource source, const GraphCostModel &m) const {
        const bool tiled = plan.mode == GraphRowMode::TILED;
        const bool streaming =
            plan.mode == GraphRowMode::GRAPH_STREAM || plan.mode == GraphRowMode::LINEAR_STREAM;
        const size_t height = input_.height;
        const size_t rows = tiled ? plan.tileRows : height;
        GraphCost cost;
        cost.tiles = 1;
        if (tiled) {
            // runTiles 将尾块连同重叠区域贴齐图像底部。
            const size_t advance = rows - 2 * plan.haloRows - height % 2;
            cost.tiles += (height - rows + advance - 1) / advance;
            cost.dispatch = m.tileSetup * cost.tiles;
        }
        const double count = double(cost.tiles);
        const double gray = source == GraySource::BGR888                               ? m.bgr
                            : source == GraySource::GRAY8                              ? m.gray
                            : source == GraySource::YUYV || source == GraySource::UYVY ? m.yuv422
                                                                                       : m.rgb565;
        // 同一行段可融合连续阈值。保留输出和分支会截断行段。
        // 整帧模式也可直接融合灰度转换与二值化。
        std::array<bool, N> merged{}, maskInput{};
        for (size_t i = 0; i < N; ++i) {
            if (!needed_[i]) continue;
            const size_t first = streaming ? segmentFirst_[i] : starts_[i];
            if (first == N) {
                if (!streaming && steps_[i].op_ == Op::Binary && fused_[steps_[i].input_])
                    merged[i] = true;
                continue;
            }
            const auto &start = steps_[first];
            bool mask = streaming && !start.root() && steps_[start.input_].op_ == Op::Binary;
            for (size_t j = first; j <= i; ++j) {
                const auto op = steps_[j].op_;
                merged[j] = j != first && op == Op::Binary;
                maskInput[j] = mask;
                mask = op == Op::Binary || (mask && (op == Op::Erode3 || op == Op::Dilate3));
            }
        }
        for (size_t i = 0; i < N; ++i) {
            if (!needed_[i]) continue;
            const auto &s = steps_[i];
            const auto size = sizes_[i];
            const double width = size.width;
            const double h = size.height == input_.height ? rows : (rows + 1) / 2;
            const double pixels = width * h * count;
            const double original = width * size.height;
            const bool threshold = i + 1 < N && merged[i + 1] && steps_[i + 1].input_ == i;
            double weight = 0;
            switch (s.op_) {
            case Op::Gray:
                // 处理打包格式时，unpackGray 需要单独执行阈值操作。
                weight = gray + (threshold && source != GraySource::BGR888 ? m.binary : 0);
                break;
            case Op::Down:
                weight = m.down;
                break;
            case Op::Blur:
                weight = m.blur + m.blurEdge * (s.kernel_.width / width);
                cost.compute += m.blurEdge * s.kernel_.height * width;
                cost.repeated += m.blurEdge * s.kernel_.height * width * (count - 1);
                break;
            case Op::Gaussian3:
                weight = threshold ? m.gaussianBinary : m.gaussian;
                break;
            case Op::Erode3:
                weight = maskInput[i] && !threshold ? m.maskErode : m.erode;
                break;
            case Op::Dilate3:
                weight = maskInput[i] && !threshold ? m.maskDilate : m.dilate;
                break;
            case Op::Binary:
                weight = merged[i] ? 0 : m.binary;
                break;
            case Op::Subtract:
                weight = m.subtract;
                break;
            }
            cost.compute += original * weight;
            cost.repeated += (pixels - original) * weight;

            // 只统计计算图边界的逻辑读写量，实际总线流量可能不同。
            if (s.root())
                cost.transferBytes +=
                    count * rows * input_.width * elemSize(graySourceType(source));
            if (keep_[i]) cost.transferBytes += original;
            if (streaming) {
                if (segmentFirst_[i] != N) cost.dispatch += h * m.dispatchRow;
                if (s.op_ == Op::Subtract) {
                    cost.dispatch += 2 * h * m.dispatchRow;
                    cost.transferBytes += 2 * pixels; // 等待队列各写入、读取一次。
                }
            } else {
                if (layout_.lifetime(i).bytes) cost.transferBytes += pixels;
                if (!s.root() && layout_.lifetime(s.input_).bytes) cost.transferBytes += pixels;
                if (s.op_ == Op::Subtract) cost.transferBytes += pixels;
                if (streamsAt(i)) cost.dispatch += count * h * m.dispatchRow;
            }
        }
        cost.transfer = cost.transferBytes * m.transferByte;
        if (m.cacheBytes && plan.resources.arenaBytes > m.cacheBytes)
            cost.cache = cost.transferBytes * m.spillByte;
        if (!std::isfinite(cost.total())) MYCV_THROW(std::overflow_error("graph cost overflow"));
        return cost;
    }

    // 只有 Down 改变分辨率，并且总是直接读取外部图像。
    // 将依赖半径统一换算成输入行数，汇合时取较大值。
    size_t tileHalo() const {
        std::array<size_t, N> radius{};
        const size_t height = input_.height;
        size_t halo = 0;
        for (size_t i = 0; i < N; ++i) {
            if (!needed_[i]) continue;
            const auto &s = steps_[i];
            size_t r = s.root() ? 0 : radius[s.input_];
            const size_t scale = sizes_[i].height == input_.height ? 1 : 2;
            switch (s.op_) {
            case Op::Down:
                r = 2;
                break;
            case Op::Blur:
                r += scale * (s.kernel_.height / 2);
                break;
            case Op::Gaussian3:
            case Op::Erode3:
            case Op::Dilate3:
                r += scale;
                break;
            case Op::Subtract:
                r = std::max(r, radius[s.right_]);
                break;
            case Op::Gray:
            case Op::Binary:
                break;
            }
            radius[i] = std::min(r, height);
            halo = std::max(halo, radius[i]);
        }
        return halo + halo % 2;
    }

    // 保留融合、裁剪和生命周期。全宽条带沿用整帧临时工作区上界，
    // 只缩小实际存储的图像缓冲区。
    ImageGraphPlan stripPlan(int height) const {
        auto strip = *this;
        strip.input_.height = height;
        std::array<BufferLifetime, 2 * N> ranges{};
        for (size_t i = 0; i < N; ++i) {
            auto &size = strip.sizes_[i];
            size.height = sizes_[i].height == input_.height ? height : height / 2 + height % 2;
            ranges[i] = layout_.lifetime(i);
            if (ranges[i].bytes) ranges[i].bytes = size_t(size.width) * size.height;
            ranges[N + i] = layout_.lifetime(N + i);
        }
        strip.layout_ = MemoryPlan<2 * N>(ranges, PlanningStrategy::BestOfHeuristics);
        return strip;
    }

    template <class Consider>
    void planTiles(size_t capacity, GraphRowPolicy policy, Consider consider) const {
        const size_t height = input_.height;
        const size_t halo = tileHalo();
        if (halo >= height / 2) return;
        // 保持条带高度与图高奇偶性一致，使贴底的尾块也对齐降采样相位。
        const size_t overlap = 2 * halo + height % 2;
        for (size_t advance = 2; advance < height - overlap;) {
            const size_t rows = advance + overlap;
            auto r = stripPlan(int(rows)).frameRequirements();
            r.inputBytes = size_t(input_.width) * height * 3;
            r.executorObjectBytes = sizeof(ImageGraphPlan);
            const bool fits = r.fitsArena(capacity);
            consider({GraphRowMode::TILED, r, fits, rows, halo});
            if (policy == GraphRowPolicy::MIN_ARENA ||
                (!fits && policy == GraphRowPolicy::PREFER_FRAME))
                break;
            if (policy == GraphRowPolicy::MIN_COST) {
                // 块数为 1 + floor((height - overlap - 1) / advance)。
                // 每种块数只尝试最小偶数推进量。利用整数除法的商直接跳过
                // 块数相同的整个区间，避免逐个扫描。
                const size_t span = height - overlap - 1;
                const size_t last = span / (span / advance);
                advance = 2 * (last / 2 + 1);
            } else {
                advance *= 2;
            }
        }
    }

    void runTiles(const Mat &input, void *arena, const GraphRowPlan &plan, GraphRowVisitor visit,
                  void *context) const {
        const auto strip = stripPlan(int(plan.tileRows));
        const size_t height = input_.height;
        const size_t advance = plan.tileRows - 2 * plan.haloRows - height % 2;
        for (size_t begin = 0; begin < height;) {
            const size_t top =
                std::min(begin > plan.haloRows ? begin - plan.haloRows : 0, height - plan.tileRows);
            const size_t end =
                top + plan.tileRows == height ? height : top + plan.haloRows + advance;
            const auto view = input.roi({0, int(top), input_.width, int(plan.tileRows)});
            const auto images = strip.run(view, arena, plan.resources.arenaBytes);
            for (size_t i = 0; i < N; ++i) {
                if (!keep_[i]) continue;
                const size_t scale = sizes_[i].height == input_.height ? 1 : 2;
                const size_t stop = (end + scale - 1) / scale;
                for (size_t y = begin / scale; y < stop; ++y)
                    visit(i, int(y), images[i].ptr(int(y - top / scale)), images[i].cols, context);
            }
            begin = end;
        }
    }

    // 规划与执行必须使用相同的深度优先分发顺序。
    void connectEdges(std::array<size_t, N + 1> &firstChild,
                      std::array<size_t, 2 * N> &sibling) const {
        firstChild.fill(2 * N);
        // 边号 2*i 和 2*i+1 分别表示节点 i 的左右输入。逆序头插保证声明顺序。
        auto connect = [&](size_t parent, size_t edge) {
            sibling[edge] = firstChild[parent];
            firstChild[parent] = edge;
        };
        for (size_t i = N; i-- > 0;) {
            if (needed_[i] && steps_[i].op_ == Op::Subtract) {
                connect(steps_[i].right_, 2 * i + 1);
                connect(steps_[i].input_, 2 * i);
            } else if (segmentFirst_[i] != N) {
                const auto &step = steps_[segmentFirst_[i]];
                connect(step.root() ? N : step.input_, 2 * i);
            }
        }
    }

    void planWaitingRows(GraphStreamPlan<N> &plan) const {
        std::array<size_t, N + 1> firstChild;
        std::array<size_t, 2 * N> sibling;
        connectEdges(firstChild, sibling);
        std::array<int, N> balance{}; // 左路到达数减右路到达数
        const auto &delay = plan.delayRows;
        // 最长路径首次产出后，后续每次输入在每条边上都产生一次相同顺序的
        // 事件。省略稳态重复，不改变两侧差值或排空时各段剩余的行数。
        const auto height =
            std::min(size_t(input_.height), 1 + *std::max_element(delay.begin(), delay.end()));
        auto forward = [&](auto &&self, size_t parent, size_t y) -> void {
            for (auto edge = firstChild[parent]; edge != 2 * N; edge = sibling[edge]) {
                const auto i = edge / 2;
                if (steps_[i].op_ == Op::Subtract) {
                    const int delta = edge % 2 ? -1 : 1;
                    balance[i] += delta;
                    const auto pending = size_t(std::abs(balance[i]));
                    plan.waitingRows[i] = std::max(plan.waitingRows[i], pending);
                    // 当前侧仍领先时仅入队，否则配对并交付当前行。
                    if (balance[i] * delta <= 0) self(self, i, y);
                } else {
                    const auto local = delay[i] - (parent == N ? 0 : delay[parent]);
                    if (y >= local) self(self, i, y - local);
                }
            }
        };
        for (size_t y = 0; y < height; ++y)
            forward(forward, N, y);
        // 与 finish 一致，按声明顺序补齐每段尚未交付的末行。
        for (size_t i = 0; i < N; ++i) {
            if (segmentFirst_[i] == N) continue;
            const auto &step = steps_[segmentFirst_[i]];
            const auto local = delay[i] - (step.root() ? 0 : delay[step.input_]);
            for (size_t y = height - std::min(height, local); y < height; ++y)
                forward(forward, i, y);
        }
        constexpr auto max = std::numeric_limits<size_t>::max();
        for (size_t i = 0; i < N; ++i) {
            if (!needed_[i] || steps_[i].op_ != Op::Subtract) continue;
            const auto slots = plan.waitingRows[i];
            MYCV_ASSERT(balance[i] == 0 && slots > 0);
            MYCV_ASSERT(slots <= (max - plan.workspaceBytes) / size_t(input_.width));
            plan.workspaceBytes += slots * size_t(input_.width);
        }
    }

    RowStepRange segment(size_t last) const {
        const auto first = segmentFirst_[last];
        return {rows_.data() + first, last - first + 1};
    }
    RowStepRange range(size_t last) const {
        return {rows_.data() + starts_[last], last - starts_[last] + 1};
    }

    // 只合并连续且同分辨率的单消费者链。分支点和需保留的结果结束当前段。
    void groupRows(const std::array<size_t, N> &readers, const std::array<bool, N> &cutAfter) {
        starts_.fill(N);
        segmentFirst_.fill(N);
        for (size_t first = 0; first < N;) {
            size_t end = first;
            bool neighborhood = false;
            for (; end < N; ++end) {
                const auto &s = steps_[end];
                if (!needed_[end] || s.op_ == Op::Down || s.op_ == Op::Blur ||
                    s.op_ == Op::Subtract)
                    break;
                if (end > first && (cutAfter[end - 1] || s.root() || s.input_ != end - 1 ||
                                    keep_[end - 1] || readers[end - 1] != 1))
                    break;
                RowOp op;
                switch (s.op_) {
                case Op::Gray:
                    op = RowOp::BgrToGray;
                    break;
                case Op::Binary:
                    op = RowOp::Binary;
                    break;
                case Op::Gaussian3:
                    op = RowOp::Gaussian3;
                    break;
                case Op::Erode3:
                    op = RowOp::Erode3;
                    break;
                case Op::Dilate3:
                    op = RowOp::Dilate3;
                    break;
                default:
                    MYCV_THROW(std::logic_error("ImageGraphPlan: invalid row step"));
                }
                rows_[end] = {op, s.threshold_};
                neighborhood |= rowOperatorTraits(op).access == AccessPattern::Neighborhood;
            }
            if (first == end) {
                if (needed_[first] && steps_[first].op_ != Op::Subtract) streamable_ = false;
            } else
                segmentFirst_[end - 1] = first;
            if (neighborhood) {
                starts_[end - 1] = first;
                for (size_t i = first; i + 1 < end; ++i)
                    fused_[i] = true;
            }
            first = end == first ? first + 1 : end;
        }
    }

    ImageGraphPlan(Size input, const std::array<GraphStep, N> &steps,
                   std::initializer_list<size_t> outputs, PlanningStrategy strategy,
                   const std::array<bool, N> &cutAfter)
        : input_(input), steps_(steps), layout_(compile(outputs, strategy, cutAfter)) {}

    MemoryPlan<2 * N> compile(std::initializer_list<size_t> outputs, PlanningStrategy strategy,
                              const std::array<bool, N> &cutAfter) {
        MYCV_ASSERT(input_.width > 0 && input_.height > 0 && outputs.size());
        MYCV_ASSERT(size_t(input_.width) <= std::numeric_limits<size_t>::max() / 3 / input_.height);
        for (auto id : outputs)
            keep_.at(id) = true;
        std::array<size_t, N> readers{};
        needed_ = keep_;
        for (size_t i = N; i-- > 0;) {
            const auto &step = steps_[i];
            if (!step.root()) {
                MYCV_ASSERT(step.input_ < i);
                if (needed_[i]) {
                    needed_[step.input_] = true;
                    ++readers[step.input_];
                }
                if (step.op_ == Op::Subtract) {
                    MYCV_ASSERT(step.right_ < i);
                    if (needed_[i]) {
                        needed_[step.right_] = true;
                        ++readers[step.right_];
                    }
                }
            }
        }
        groupRows(readers, cutAfter);
        const bool fuseGray = rowOperatorTraits(RowOp::BgrToGray).canFuseThreshold;
        for (size_t i = 0; i < N; ++i) {
            const auto &step = steps_[i];
            if (!needed_[i] || fused_[i] || streamsAt(i)) continue;
            const auto j = step.input_;
            if (fuseGray && step.op_ == Op::Binary && steps_[j].op_ == Op::Gray &&
                readers[j] == 1 && !keep_[j] && !cutAfter[j])
                fused_[j] = true;
        }

        BufferSchedule<2 * N> schedule;
        for (size_t i = 0; i < N; ++i) {
            const auto &s = steps_[i];
            auto &size = sizes_[i];
            size = s.root() ? input_ : sizes_[s.input_];
            MemoryRequirement req{0, size_t(size.width) * size.height, 0, 1, MemoryBound::Exact};
            if (s.op_ == Op::Down) {
                req = pyrDownGrayMemory(size);
                size = {size.width / 2 + size.width % 2, size.height / 2 + size.height % 2};
            } else if (s.op_ == Op::Blur) {
                req = blurMemory(size, U8C1, s.kernel_);
            }
            if (streamsAt(i)) {
                const auto row = rowPlan(i);
                req.workspaceBytes = row.workspaceBytes;
                req.alignment = 1;
            }
            if (s.op_ == Op::Subtract) {
                const auto rhs = sizes_[s.right_];
                MYCV_ASSERT(size.width == rhs.width && size.height == rhs.height);
            }
            if (!needed_[i]) {
                schedule.step({}, {{i, 0}, {N + i, 0}});
                continue;
            }
            const BufferWrite image{i, fused_[i] ? 0 : req.outputBytes};
            const auto scratch = BufferWrite::scratch(N + i, req);
            const auto &first = streamsAt(i) ? steps_[starts_[i]] : s;
            if (s.op_ == Op::Subtract) {
                schedule.step({s.input_, s.right_}, {image, scratch});
            } else if (fused_[i] || first.root() || fused_[first.input_])
                schedule.step({}, {image, scratch});
            else
                schedule.step({first.input_}, {image, scratch});
        }
        return schedule.compile(outputs, strategy);
    }

    Size input_;
    std::array<GraphStep, N> steps_;
    std::array<Size, N> sizes_{};
    std::array<bool, N> keep_{}, needed_{}, fused_{};
    std::array<RowStep, N> rows_{};
    std::array<size_t, N> starts_{};
    std::array<size_t, N> segmentFirst_{};
    bool streamable_ = true;
    MemoryPlan<2 * N> layout_;
};
// 每个段末节点持有一条流水线。同步转发完成后，上游才可覆盖该行。
template <size_t N> class ImageGraphStream {
  public:
    ImageGraphStream(const ImageGraphStream &) = delete;
    ImageGraphStream &operator=(const ImageGraphStream &) = delete;

    void pushRow(const uint8_t *row, size_t bytes) {
        MYCV_ASSERT(!stopped_ && row && bytes >= size_t(size_.width) * elemSize(inputType_) &&
                    received_ < size_.height);
        stopped_ = true;
        forward(N, received_, row, bytes);
        ++received_;
        stopped_ = false;
    }

    void pushRows(ConstImageView rows) {
        MYCV_ASSERT(rows.type == inputType_ && rows.cols == size_.width &&
                    rows.rows <= size_.height - received_);
        for (int y = 0; y < rows.rows; ++y)
            pushRow(rows.ptr(y), rows.rowBytes());
    }

    void finish() {
        MYCV_ASSERT(!stopped_ && received_ == size_.height);
        stopped_ = true;
        // 声明顺序即拓扑顺序。上游的帧尾仍可能触发下游 pushRow。
        for (auto &stage : stages_) {
            if (auto *pipe = std::get_if<RowPipeline>(&stage)) pipe->finish();
            if (auto *join = std::get_if<detail::SubtractRows>(&stage))
                MYCV_ASSERT(join->complete(size_.height));
        }
    }

    void reset() {
        MYCV_ASSERT(!inCallback_);
        for (auto &stage : stages_) {
            if (auto *pipe = std::get_if<RowPipeline>(&stage)) pipe->reset();
            if (auto *join = std::get_if<detail::SubtractRows>(&stage)) join->reset();
        }
        received_ = 0;
        stopped_ = false;
    }

  private:
    friend class ImageGraphPlan<N>;
    struct Link {
        ImageGraphStream *stream;
        size_t node;
        bool output;
    };

    ImageGraphStream(const ImageGraphPlan<N> &graph, Workspace &work, GraphRowVisitor visit,
                     void *context, RowPipelineOptions options)
        : size_(graph.input_), inputType_(graySourceType(options.graySource)), visit_(visit),
          context_(context) {
        MYCV_ASSERT(graph.canStreamGraph() && visit);
        const auto plan = graph.streamPlan(options);
        graph.connectEdges(firstChild_, sibling_);
        for (size_t i = N; i-- > 0;) {
            links_[i] = {this, i, graph.keep_[i]};
            if (plan.waitingRows[i]) {
                stages_[i].template emplace<detail::SubtractRows>(work, size_.width,
                                                                  plan.waitingRows[i]);
                continue;
            }
            const auto first = graph.segmentFirst_[i];
            if (first == N) continue;
            const auto owner = plan.rowOwner[i];
            RowPipeline::SharedRows shared;
            const auto &start = graph.steps_[first];
            shared.maskInput =
                !start.root() && graph.steps_[start.input_].op_ == GraphStep::Op::Binary;
            if (owner != i) shared.current = std::get<RowPipeline>(stages_[owner]).current_;
            const auto history = plan.historyOwner[i];
            if (history != N && history != i)
                shared.history = &std::get<RowPipeline>(stages_[history]);
            stages_[i].template emplace<RowPipeline>(size_, graph.segment(i), work, deliver,
                                                     &links_[i], options, shared);
        }
    }

    static void deliver(int y, const uint8_t *row, size_t bytes, void *context) {
        auto &link = *static_cast<Link *>(context);
        auto &stream = *link.stream;
        if (link.output) {
            struct CallbackGuard {
                bool &active;
                ~CallbackGuard() { active = false; }
            } guard{stream.inCallback_};
            stream.inCallback_ = true;
            stream.visit_(link.node, y, row, bytes, stream.context_);
        }
        stream.forward(link.node, y, row, bytes);
    }

    void forward(size_t parent, int y, const uint8_t *row, size_t bytes) {
        for (auto edge = firstChild_[parent]; edge != 2 * N; edge = sibling_[edge]) {
            const auto i = edge / 2;
            if (auto *pipe = std::get_if<RowPipeline>(&stages_[i])) {
                pipe->pushRow(row, bytes);
            } else {
                auto &join = std::get<detail::SubtractRows>(stages_[i]);
                if (auto *out = join.push(edge % 2, y, row)) deliver(y, out, bytes, &links_[i]);
            }
        }
    }

    Size size_;
    int inputType_;
    GraphRowVisitor visit_;
    void *context_;
    std::array<size_t, N + 1> firstChild_{};
    std::array<size_t, 2 * N> sibling_{};
    std::array<Link, N> links_{};
    using Stage = std::variant<std::monostate, RowPipeline, detail::SubtractRows>;
    std::array<Stage, N> stages_{};
    int received_ = 0;
    bool stopped_ = false, inCallback_ = false;
};
} // namespace mycv
