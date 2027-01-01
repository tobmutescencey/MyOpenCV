#pragma once
#include <cstring>
#include <functional>
#include <mycv/core/arithm.hpp>
#include <mycv/core/buffer_schedule.hpp>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/color.hpp>
#include <mycv/imgproc/filter.hpp>
#include <mycv/imgproc/row_pipeline.hpp>
#include <mycv/imgproc/thresh.hpp>
#include <mycv/video/tracking.hpp>
#include <variant>

namespace mycv {
// 单个 U8C3 输入。灰度和降采样直接读输入，其余节点引用此前的 U8C1 结果。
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
    std::array<size_t, N> waitingRows{}; // 汇合节点独占的等待槽数，其余为零
    size_t workspaceBytes = 0; // 各段同时存活，包含每段的最坏对齐开销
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
        : input_(input), steps_(steps), layout_(compile(outputs, strategy)) {
        if (layout_.bytes() > budget) throw std::bad_alloc();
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
        r.inputBytes = size_t(input_.width) * 3;
        r.planObjectBytes = sizeof(*this);
        r.executorObjectBytes = sizeof(ImageGraphStream<N>);
        r.arenaBytes = r.workspaceBytes = plan.workspaceBytes;
        std::array<size_t, N> depth{};
        for (size_t i = 0; i < N; ++i) {
            if (plan.waitingRows[i]) {
                const auto &s = steps_[i];
                depth[i] = 1 + std::max(depth[s.input_], depth[s.right_]);
                r.waitingBytes += plan.waitingRows[i] * input_.width;
            } else if (segmentFirst_[i] != N) {
                const auto &first = steps_[segmentFirst_[i]];
                depth[i] = first.root() ? 1 : 1 + depth[first.input_];
                const auto part = planRowPipeline(input_, segment(i), options);
                r.currentRowBytes += input_.width;
                r.historyBytes += (part.bufferedRows - 1) * input_.width;
                r.executionTableBytes += part.stages * RowPipeline::stageBytes();
            }
            r.maxDispatchDepth = std::max(r.maxDispatchDepth, depth[i]);
        }
        r.alignmentPaddingBytes = r.workspaceBytes - r.waitingBytes - r.historyBytes -
                                  r.currentRowBytes - r.executionTableBytes;
        return r;
    }

    Size outputSize(size_t i) const { return sizes_.at(i); }
    bool fused(size_t i) const { return fused_.at(i); }

    // 流式段按末节点索引。仅一段覆盖全图时才可直接接收和交付行。
    bool streamsAt(size_t i) const { return starts_.at(i) != N; }
    RowPipelinePlan rowPlan(size_t i) const {
        MYCV_ASSERT(streamsAt(i));
        return planRowPipeline(sizes_[i], range(i));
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
        for (size_t i = 0; i < N; ++i) {
            const auto &s = steps_[i];
            if (!needed_[i]) continue;
            const auto prior = s.root() ? 0 : plan.delayRows[s.input_];
            if (s.op_ == Op::Subtract) {
                const auto other = plan.delayRows[s.right_];
                const auto delay = std::max(prior, other);
                plan.delayRows[i] = delay;
                // 正常推送时两路最多相差 |d1-d2|+1 行，排空时最多还剩 max(d1,d2) 行。
                size_t slots = std::max(delay, delay - std::min(prior, other) + 1);
                // 同源直连时，子段先处理该行，随后才向汇合节点提交原行。
                const auto direct = [&](size_t parent, size_t child) {
                    const auto first = segmentFirst_[child];
                    return first != N && !steps_[first].root() && steps_[first].input_ == parent;
                };
                if (s.input_ == s.right_ || direct(s.input_, s.right_) ||
                    direct(s.right_, s.input_))
                    slots = std::max(size_t(1), delay - std::min(prior, other));
                slots = std::min(slots, size_t(input_.height));
                plan.waitingRows[i] = slots;
                MYCV_ASSERT(slots <= std::numeric_limits<size_t>::max() / size_t(input_.width));
                const auto bytes = slots * size_t(input_.width);
                MYCV_ASSERT(bytes <= std::numeric_limits<size_t>::max() - plan.workspaceBytes);
                plan.workspaceBytes += bytes;
                continue;
            }
            plan.delayRows[i] = prior + rowOperatorTraits(rows_[i].op).delayRows();
            if (segmentFirst_[i] == N) continue;
            const auto part = planRowPipeline(input_, segment(i), options);
            MYCV_ASSERT(part.workspaceBytes <=
                        std::numeric_limits<size_t>::max() - plan.workspaceBytes);
            plan.workspaceBytes += part.workspaceBytes;
            ++plan.segments;
        }
        return plan;
    }

    ImageGraphStream<N> makeGraphStream(Workspace &work, GraphRowVisitor visit,
                                        void *context = nullptr,
                                        RowPipelineOptions options = {}) const {
        return ImageGraphStream<N>(*this, work, visit, context, options);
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
                throw std::logic_error("ImageGraphPlan: missing row segment");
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
    RowStepRange segment(size_t last) const {
        const auto first = segmentFirst_[last];
        return {rows_.data() + first, last - first + 1};
    }
    RowStepRange range(size_t last) const {
        return {rows_.data() + starts_[last], last - starts_[last] + 1};
    }

    // 只合并连续且同分辨率的单消费者链。分支点和需保留的结果结束当前段。
    void groupRows(const std::array<size_t, N> &readers) {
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
                if (end > first &&
                    (s.root() || s.input_ != end - 1 || keep_[end - 1] || readers[end - 1] != 1))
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
                    throw std::logic_error("ImageGraphPlan: invalid row step");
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

    MemoryPlan<2 * N> compile(std::initializer_list<size_t> outputs,
                              PlanningStrategy strategy) {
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
        groupRows(readers);
        const bool fuseGray = rowOperatorTraits(RowOp::BgrToGray).canFuseThreshold;
        for (size_t i = 0; i < N; ++i) {
            const auto &step = steps_[i];
            if (!needed_[i] || fused_[i] || streamsAt(i)) continue;
            const auto j = step.input_;
            if (fuseGray && step.op_ == Op::Binary && steps_[j].op_ == Op::Gray &&
                readers[j] == 1 && !keep_[j])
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
        MYCV_ASSERT(!stopped_ && row && bytes >= size_t(size_.width) * 3 &&
                    received_ < size_.height);
        stopped_ = true;
        forward(N, received_, row, bytes);
        ++received_;
        stopped_ = false;
    }

    void pushRows(ConstImageView rows) {
        MYCV_ASSERT(rows.type == U8C3 && rows.cols == size_.width &&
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
        : size_(graph.input_), visit_(visit), context_(context) {
        MYCV_ASSERT(graph.canStreamGraph() && visit);
        const auto plan = graph.streamPlan(options);
        firstChild_.fill(2 * N);
        // 边号 2*i 和 2*i+1 分别表示节点 i 的左右输入。逆序头插保证声明顺序。
        auto connect = [&](size_t parent, size_t edge) {
            sibling_[edge] = firstChild_[parent];
            firstChild_[parent] = edge;
        };
        for (size_t i = N; i-- > 0;) {
            links_[i] = {this, i, graph.keep_[i]};
            if (plan.waitingRows[i]) {
                const auto &s = graph.steps_[i];
                connect(s.right_, 2 * i + 1);
                connect(s.input_, 2 * i);
                stages_[i].template emplace<detail::SubtractRows>(work, size_.width,
                                                                  plan.waitingRows[i]);
                continue;
            }
            const auto first = graph.segmentFirst_[i];
            if (first == N) continue;
            const auto &step = graph.steps_[first];
            connect(step.root() ? N : step.input_, 2 * i);
            stages_[i].template emplace<RowPipeline>(size_, graph.segment(i), work, deliver,
                                                     &links_[i], options);
        }
    }

    static void deliver(int y, const uint8_t *row, size_t bytes, void *context) {
        auto &link = *static_cast<Link *>(context);
        auto &stream = *link.stream;
        if (link.output) {
            stream.inCallback_ = true;
            try {
                stream.visit_(link.node, y, row, bytes, stream.context_);
            } catch (...) {
                stream.inCallback_ = false;
                throw;
            }
            stream.inCallback_ = false;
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
