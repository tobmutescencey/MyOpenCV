# 计算图与执行方式

[文档索引](guide.md) · [架构设计](architecture.md) · [内存管理](core.md) · [流式处理](streaming.md)

先确定下游需要保留多久的结果，再选择执行接口。同一张图可以有多种执行方式，工作区预算需按实际接口查询。

| 下游需求 | 执行接口 | 示例 |
|---|---|---|
| 保留完整输出图，或包含降采样 | `run` | [检查缓冲区布局](#固定节点计算图) |
| 只消费一条线性链的输出行 | `makeStream` | [生成逐行流水线](#从计算图生成逐行流水线) |
| 同时读取多个分支或中间节点 | `makeGraphStream` | [四路输出](#多消费者逐行调度) |
| 两条同尺寸灰度分支按行相减 | `makeGraphStream` | [双输入行同步](#双输入行同步) |

## 摄像头逐行输入

`GraphStep::gray()` 默认读取 BGR888。流式接口通过 `RowPipelineOptions::graySource` 选择输入。使用同一选项查询预算和创建执行器。整帧 `run()` 仍要求 BGR888。

| GraySource | 视图类型 | 每行有效字节 | 转换 |
|---|---|---:|---|
| BGR888 | U8C3 | 3W | 默认定点灰度 |
| GRAY8 | U8C1 | W | 复制到可写工作行 |
| YUYV / UYVY | U8C2 | 2W | 分别取偶数、奇数字节的 Y，不做量程拉伸 |
| RGB565_LE / RGB565_BE | U8C2 | 2W | 低字节或高字节在前，R5 G6 B5 高位复制扩展至 8 位，再按 BGR 权重计算 |

下面把两行带填充的 YUYV 数据送入同一张图。每行有 2 个像素和 2 字节填充。阈值取 127，四个亮度值 16、128、127、235 中有两个超过阈值。示例使用固定工作区，并在创建执行器之前检查容量。

```cpp
#include <array>
#include <mycv/graph/image_graph.hpp>

int main() {
    using namespace mycv;
    const uint8_t pixels[] = {16, 90, 128, 160, 0, 0, 127, 80, 235, 150, 0, 0};
    const auto view = ConstImageView::wrap(2, 2, U8C2, pixels, sizeof pixels, 6);
    const std::array steps{GraphStep::gray(), GraphStep::binary(0, 127)};
    const ImageGraphPlan graph(Size{2, 2}, steps, {1});
    RowPipelineOptions options;
    options.graySource = GraySource::YUYV;
    const auto req = graph.streamRequirements(options);
    alignas(64) std::byte storage[512];
    if (req.inputBytes != 4 || !req.fitsArena(sizeof storage)) return 1;

    Workspace work(storage, sizeof storage);
    int bright = 0;
    auto count = [](size_t, int, const uint8_t *row, size_t width, void *ctx) {
        for (size_t x = 0; x < width; ++x)
            *static_cast<int *>(ctx) += row[x] != 0;
    };
    auto stream = graph.makeGraphStream(work, count, &bright, options);
    stream.pushRows(view);
    stream.finish();
    return bright == 2 ? 0 : 2;
}
```

`req.inputBytes` 只计算一行的有效字节，排除填充。这里输入步长为 6 B，有效长度为 4 B。

YUV422 要求偶数宽度。宽度按像素计，步长和容量按字节计。调用方负责声明实际字节序，同为 U8C2 的布局无法自动区分。单行可直接传入 `pushRow(row, bytes)`，长度至少为 `req.inputBytes`。输入由调用方持有，在同步提交返回前必须保持可读且不被覆盖，输出行仅在回调内有效。奇数宽度的 YUV422 在规划时拒绝，类型不匹配的视图和过短的行在消费前拒绝。下游段仍接收单通道行，工作区不包含外部采集缓冲。

[格式回归](../tests/test_gray_source.cpp)逐像素核对两种字节序的全部 65,536 个 RGB565 取值，并覆盖带填充、非对齐、短行拒绝、跨帧重置与融合阈值。若输入提前中断，丢弃当前帧的临时结果，下一帧前调用 `reset()`。已经触发的回调不会回滚。应用可参考 [F407 实现](../platforms/stm32f407/main.cpp)，在完整帧校验成功后再提交统计。

## 查询资源与检查预算

构造函数第 4 个参数仅限制 `run` 使用的整帧 Arena。只运行多路流时省略该参数，构造后独立查询。第 5 个参数可传 `PlanningStrategy::BestOfHeuristics` 优化整帧布局，详见[静态内存规划](core.md#静态内存规划)。

```cpp
const auto frame = graph.frameRequirements();
const bool frameFits = frame.fitsArena(128 * 1024);
const bool streamFits = graph.canStreamGraph() &&
                        graph.streamRequirements().fitsArena(128 * 1024);
```

- `fitsArena` 只比较容量，整帧首地址还需满足 `alignment`。整帧 `arenaBytes` 已包含保留的输出、临时图和工作区，各类峰值可能出现在不同步骤。用 `graph.layout().stats()` 查询规划效率。
- `streamRequirements(options)` 对应 `makeGraphStream`。工作区上界含历史行、当前行、汇合等待槽、执行表和最坏对齐填充。固定工作区小于上界时可能因实际填充较少而成功。回调保留输出的存储另计。
- `inputBytes` 按有效像素计整帧或一行。`planObjectBytes`、`executorObjectBytes` 单列计划和独立执行器大小。`run` 没有独立执行器对象。多路流的 `maxDispatchDepth` 按融合后的最长路径统计段与汇合节点数，首段算一级。部署前还须测量栈、输入填充、设备缓冲、Workspace 对象与其他运行时开销。

[五段示例](../samples/graph_stream.cpp)在 x86-64 Release 的工作区预算为历史行 2,560 B、当前行 2,560 B、等待槽 0 B、执行表 144 B 和对齐填充上界 35 B，合计 5,299 B，调度深度为 3。

### 回归验证

```bash
ctest --test-dir build -R '^test_(memory_plan|workspace|graph_random|image_graph|graph_stream|gray_source)$' --output-on-failure
```

[随机图测试](../tests/test_graph_random.cpp)逐个使用种子 0 至 9,999，生成十节点同尺寸图、两个保留输出和带步长的 BGR 输入。以分步调用为参考，检查整帧与多路流的像素、回调行序、工作区边界及执行期间可替换的 C++ 全局分配调用。该计数不覆盖直接 C 分配。降采样与方框滤波另由整帧用例验证。流式专项测试在同一首地址逐字节缩减实际容量，并验证回调异常、拒绝重入和重置恢复。

## 固定节点计算图

[ImageGraphPlan](../include/mycv/graph/image_graph.hpp) 在构造时完成形状检查、消费者计数、融合判断和缓冲区布局。支持一路输入、多个灰度输出，可将符合条件的连续步骤编译为逐行流水线。节点数在编译期确定，尺寸与预算在构造时指定。以下示例同时保留平滑前后的二值掩膜。

```cpp
#include <mycv/graph/image_graph.hpp>

using namespace mycv;
using Step = GraphStep;
const std::array steps{Step::pyrDownGray(), Step::blur(0, {5, 5}),
                       Step::binary(1, 127), Step::binary(0, 127)};
alignas(64) std::byte arena[8192];
const ImageGraphPlan graph(Size{128, 72}, steps, {2, 3}, sizeof arena);
// 逐帧调用 graph.run(bgr, arena, sizeof arena)，读取结果数组的第 2、3 项。
```

- 整帧 `run()` 的 `gray()` 和 `pyrDownGray()` 直接读取外部 U8C3。流式 `gray()` 另支持[多种灰度来源](#摄像头逐行输入)，`pyrDownGray()` 仍需整帧入口。`blur(i, kernel)` 为方框滤波，`binary(i, t)` 为严格大于阈值时输出 255 的二值化。另有 `gaussian3(i)`、`erode3(i)` 和 `dilate3(i)`，分别对应 3×3 高斯和矩形核腐蚀、膨胀。非输入节点只能引用编号更小的节点，输出均为 U8C1。
- `gray()` 只供一个二值化节点读取且没有被列入输出时，复用灰度阈值行内核。此时 `graph.fused(i)` 对被消除的灰度节点返回 true，该节点不再占用整帧存储。要求保留灰度图或增加第二个消费者都会阻止这条融合规则。
- `graph.layout()` 的前 N 项为图像，后 N 项为工作区。构造时可省略预算上限，先查询 `bytes()` 和 `alignment()`。默认启用异常的构建中，构造时给定预算不足或运行时容量不足会抛出 `std::bad_alloc`。运行时还会检查输入规格、首地址对齐和输入跨度与计划存储是否分离。
- `run` 返回按节点编号排列的 Mat 数组，未请求的项为空。输出借用 Arena，下一次复用前须消费完毕。长期保留需要独立复制。计划不包含外部输入、对象、线程栈或运行时开销。按输出反向标记依赖，保留节点按声明顺序执行。可用 `graph.pruned(i)` 查询被裁剪的节点。这些节点仍校验引用和形状，不再参与消费者计数、分配和执行。

[可运行示例](../samples/image_graph.cpp)在桌面 Release 上使用 6,912 B，按 4 B 对齐。第 2 步同时存活的原灰度、平滑图和第一张掩膜各占 2,304 B。本例先为图像分配偏移，再把工作区放到可复用的位置，达到这三张图的同时存活下界。[手填读写关系的示例](core.md#从读写关系推导生命周期)优先安排工作区，同一计算需要 7,296 B。差异来自首次适配的条目顺序，其他图的布局未必达到下界。

```bash
cmake --build build/headless --target sample_image_graph test_image_graph -j4
./build/headless/sample_image_graph
(cd build/headless && ctest -R '^test_image_graph$' --output-on-failure)
```

## 从计算图生成逐行流水线

图按声明顺序查找连续的同尺寸链。灰度、二值化、3×3 高斯、腐蚀和膨胀可以组合。链中含有邻域步骤时，规划器将它交给 [RowPipeline](streaming.md#执行计划与内存预算)。独立的灰度与二值化组合仍使用直接融合内核。

若当前结果被多个节点读取、被列为输出，或下一步没有直接读取它，流式段在此结束。方框滤波和降采样使用独立的整帧接口。后续同尺寸步骤可以形成新段。例如降采样后接高斯与阈值，图保留降采样结果，高斯与阈值只缓存半分辨率的行。

```cpp
using namespace mycv;
using Step = GraphStep;
const std::array steps{Step::gray(), Step::gaussian3(0), Step::binary(1, 100),
                       Step::erode3(2), Step::dilate3(3)};
const ImageGraphPlan graph(Size{640, 480}, steps, {4});
auto rows = graph.rowPlan(4);
```

- `streamsAt(i)` 表示节点 i 是流式段的末节点。`rowPlan(i, options)` 查询该段的输入行字节数、延迟和工作区。段内省去独立整图存储的节点满足 `fused(i)`。行内核实际合并的步骤数另见 `rows.fusedSteps`。
- `graph.run` 保留指定的完整输出。上述五步图在桌面构建中需要 311,783 B，其中最终掩膜 307,200 B，行工作区上界 4,583 B。前四步都无需独立的整帧中间图。
- `graph.canStream()` 为真表示一段覆盖全图。此时可以用 `graph.makeStream(work, visit, context, options)` 取得可跨帧重置的流水线，直接提交输入行、同步消费输出行。仅需按 `rows.workspaceBytes` 准备滤波工作区。构造图时的可选预算限制针对 `run`，只需行回调时省略该参数并单独检查行预算。

[逐行示例](../samples/row_pipeline.cpp)把输出直接送给连通域分析。包含输入行和下游工作区后，计划使用 32,379 B。以上容量均不含图对象、栈和回调额外存储。[计算图测试](../tests/test_image_graph.cpp)对照分步结果，覆盖短图、带填充的输入、跨帧重置、分支和保留输出。

## 多消费者逐行调度

[多路示例](../samples/graph_stream.cpp)在一帧内输出平滑灰度、腐蚀、亮区掩膜和膨胀四路结果。灰度转换和高斯只计算一次。阈值 110 的掩膜也只计算一次，供两个形态学分支同步读取。

```text
BGR → Gray → Smooth ┬─→ Binary(110) ┬─→ Erode3
                    │               └─→ Dilate3
                    └─→ Binary(180)
```

`canStreamGraph()` 适用于所有节点均可逐行执行的图，包括分支、指定中间输出和纯逐像素链。当前支持灰度、固定阈值、3×3 高斯以及 3×3 腐蚀与膨胀。分叉后的两路同尺寸灰度行可通过饱和减法汇合。遇到方框滤波或降采样时，仍可用 `run` 执行整帧与流式段混合的计划。

1. 调用 `graph.streamPlan()` 查询段数、工作区上界和各节点的累计延迟。工作区上界为各段预算与汇合等待缓存之和减去共享行节省的 `reusedBytes`。延迟沿每条输入路径累加，不叠加兄弟分支的延迟。
2. 用 `graph.makeGraphStream(work, visit, context)` 创建执行器。它独占工作区直到析构。回调签名为 `void visit(size_t node, int y, const uint8_t* row, size_t width, void* context)`。只回调构造图时指定的输出节点。
3. 调用 `pushRow` 或 `pushRows`。上游先交付本节点输出，再依次把该行送入直接消费者。所有同步读取完成后才复用上游行。下游可以保存自己的历史行。回调不得保留行指针或重入执行器。
4. 输入到齐后调用 `finish()`。各段按拓扑顺序排空，确保下游能收到上游的最后几行。每个输出独立从行号 0 递增，不保证不同分支的同一行同时交付。下一帧或回调异常后先调用 `reset()`。

**当前行的生命周期**。在段末节点上，`dispatchDepth[i]` 表示从输入到该段的最大调度深度，`rowOwner[i]` 表示分配当前行的段末节点，非流水线段的拥有者为 N。每条转发边都会增加深度。无历史段在 `pushRow()` 中写满当前行，等回调和所有下游递归读取结束后返回。同深度段依次调用，因此可以共用这一行。`finish()` 按顺序排空，期间触发的转发遵守相同规则。此结论依赖同步、不可重入的执行方式。邻域段保留独立的当前行，汇合节点独占等待槽。

**同源历史行**。多个段直接读取同一父节点，且首级都是 3×3 邻域核时，最后接收输入的段持有两行历史。`historyOwner[i]` 记录该段的末节点索引，首级没有邻域核时为 N。输入第 y 行时，前面的分支只读历史和父节点当前行，写入各自的输出。最后一个分支完成读取后再轮换历史。

排空时按声明顺序执行，借用者先读完末行所需的历史，拥有者随后排空。若回调中断，必须先重置整个执行器。新帧从第 0 行重新填充，首个窗口使用镜像边界，不读取旧帧。后续级和不同父节点的历史仍独立保存。

640×480 的桌面 Clang Release 实测中，五段示例的 Mask 与 Bright 共用一行，Eroded 与 Wide 共用两行历史。仅共享当前行时工作区上界为 6,579 B，峰值为 6,544 B。两项合用后，上界从逐段独占的 7,219 B 降至 5,299 B，实际峰值从 7,184 B 降至 5,264 B。Smooth 和亮区掩膜延迟 1 行，两条形态学分支延迟 2 行，每路输出 480 行。示例预留 8,192 B 工作区，当前 x86-64 Clang Release 复测的图对象为 1,304 B、执行器对象为 1,920 B、每条 BGR 输入行占 1,920 B，三者另计。同步调用栈随分支深度增长。若改用 `run` 保留四张完整输出，同图布局需 1,537,951 B。两种模式的输出存储要求不同。

```bash
cmake --build build/headless --target sample_graph_stream test_graph_stream -j4
./build/headless/sample_graph_stream
(cd build/headless && ctest -R '^test_graph_stream$' --output-on-failure)
```

[回归测试](../tests/test_graph_stream.cpp)将四路输出与整帧分步结果逐像素对照，覆盖非连续输入、逐行覆写、短图、帧尾、回调失败、重置和固定区不足。测试用的结果图在计数区间外准备。

## 双输入行同步

[差分示例](../samples/graph_join.cpp)用原灰度减去平滑结果，保留局部亮于周围的部分。整帧和逐行执行均按 `max(0, left - right)` 计算 U8C1 输出。两个输入必须来自已声明的同尺寸节点。

```cpp
using Step = mycv::GraphStep;
const std::array steps{Step::gray(), Step::gaussian3(0), Step::subtract(0, 1)};
const mycv::ImageGraphPlan graph(mycv::Size{640, 480}, steps, {2});
const auto plan = graph.streamPlan();  // delayRows[2] 和 waitingRows[2] 均为 1
```

先到的行复制到工作区环形缓存的 `y % waitingRows[i]` 槽。另一侧同一行到达后，结果直接写回该槽，供下游同步读取。设两路累计延迟为 a、b，汇合延迟为 D = max(a, b)。

- 规划时按执行器的边顺序模拟行到达，不处理像素。左侧到达计数加一，右侧到达减一。每个汇合点的 `waitingRows[i]` 取计数绝对值的峰值。计数向零移动时立即向下游转发配对结果。
- 设全图最大累计延迟为 L。只需推送 min(图高, L + 1) 行，再按声明顺序逐段排空。所有段开始产出后，每次推送都会以相同顺序在每条边上交付一行，汇合点的行数差回到该次推送前的值。省略这些重复推送不改变排空时的剩余行数。
- 每个槽占图宽个字节。两条路径共享的上游延迟不会直接增加等待槽。独立分支即使延迟相同，也可能在排空时积压多行。规划临时数组和递归栈另计，设备栈峰值待测。

构建并运行 `sample_graph_join`。640×480 桌面 Clang Release 的灰度差分示例中，等待行占 640 B，已计入工作区上界 3,262 B，实测峰值 3,248 B。输入行 1,920 B、图对象 672 B、执行器对象 984 B、回调状态和调用栈另计。示例逐行累加像素，未保存输出图。用 `run` 保留整帧结果时，图布局需要 921,600 B。

同一程序还演示了两次高斯平滑后分支做膨胀减腐蚀。两路累计延迟均为 3 行，其中 2 行来自共同的平滑段。固定共享历史行后，单独调整等待槽的规划，槽数从 3 个减到 1 个，工作区上界从 7,821 B 降至 6,541 B，实测峰值从 7,800 B 降至 6,520 B。调整前后梯度图均输出 480 行，像素和为 19,552,098。[P2 对照](benchmarks/graph-p2.md)还包含共享历史行的改动，因此其优化前峰值为 9,080 B。两个示例依次使用同一块 8,192 B 静态缓冲区。
