# 流式处理与标记检测

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

适合逐行采集、受限内存和固定候选容量的应用。整帧交互入口见[目标标记与跟踪](perception.md)。

[流式连通域分析](#流式连通域分析) · [可组合的逐行预处理](#可组合的逐行预处理) · [逐行输入与帧尾处理](#逐行输入与帧尾处理) · [逐行几何标记检测](#逐行几何标记检测) · [颜色与几何联合筛选](#颜色与几何联合筛选) · [颜色标记连续跟踪](#颜色标记连续跟踪) · [标记视频回放与逐帧评分](#标记视频回放与逐帧评分) · [标记质量与遮挡实验](#标记质量与遮挡实验)

## 算子特征与流式边界

能否逐行处理取决于输出依赖哪些数据。下表用于设计调度规则，当前 `RowPipeline` 能直接组合的步骤以[实际支持列表](#可组合的逐行预处理)为准。

| 数据依赖 | 示例 | 何时能交付结果 |
|---|---|---|
| 单像素 | BGR 转灰度、固定阈值 | 当前像素可用后即可计算 |
| 固定邻域 | 高斯、Sobel、腐蚀、膨胀 | 等待所需后续行，边界按指定规则补齐 |
| 坐标映射 | 双线性缩放 | 等对应源行到齐。能否仅向前扫描取决于映射顺序 |
| 跨行状态 | 连通域 | 累计活跃分量，分量闭合时回调，末尾仍活跃的分量在帧尾输出 |
| 全局统计 | 直方图、Otsu 二值化 | 直方图能逐行累计，整帧阈值确定后再生成掩码需要回放或保留输入 |
| 非局部依赖 | Canny 滞后连接、ORB 金字塔、DFT | 分别分析连通性、跨尺度存储或全局变换，局部窗口不能独立描述全部依赖 |

### 查询行算子特征

[行流水线接口](../include/mycv/imgproc/row_pipeline.hpp)提供 `rowOperatorTraits(RowOp)`。它只描述当前可执行的行步骤。所有内置行步骤输出 U8C1，可顺序执行，无需完整帧或二次扫描。外部回调额外维护的状态和分配由调用者负责。

```cpp
using namespace mycv;
auto traits = rowOperatorTraits(RowOp::Gaussian3);
auto plan = planRowPipeline({640, 480}, {{RowOp::BgrToGray}, {RowOp::Binary, 100}});
// traits.halo.bottom == 1，plan.stages == 1，plan.fusedSteps == 1
```

| 行算子 | access | 输入 | 上下左右各需 | 可融合后续阈值 |
|---|---|---|---|---|
| BgrToGray | Pixelwise | U8C3 | 0 | 是 |
| HsvMask | Pixelwise | U8C3 | 0 | 否 |
| Binary、BinaryInv | Pixelwise | U8C1 | 0 | 是 |
| Gaussian3、SobelX/Y、Erode3、Dilate3 | Neighborhood | U8C1 | 1 | 是 |
| Custom | CustomRow | U8C1 | 允许访问整行 | 否 |

`supportsInplace` 指能否直接改写当前工作行。二值化和自定义回调允许这样做，邻域核复用的是最旧历史行。流水线不会改写调用者传入的像素。自定义回调会阻断跨步融合。若 `plan.hasCustom` 为真，`halo.left/right` 仅统计内置步骤，不能据此裁剪回调可读的列。

规划时先核对相邻类型，再沿同尺寸链分别累加四个方向的 Halo。内置阈值不引入邻域，折叠后不影响依赖。首行延迟取累计 bottom，缓存行数为 1 + top + bottom。被合并的步骤不占执行表条目。当前邻域执行器支持固定 3×3 核，暂不支持任意窗口或通用计算图。

以锚点在中央的 3×3 高斯为例，输出 y 依赖 y−1 到 y+1，上下各需一行。相同步长下再接一次腐蚀和一次膨胀，累计需要三行后续输入。固定阈值不增加延迟。遇到缩放时，应先把相邻级的行号映射到同一输入坐标系，再计算依赖范围。

### 融合规则与数值约束

BGR 转灰度、高斯、Sobel 和形态学输出都可以融合紧随的阈值比较。灰度融合在写回前对舍入后的灰度值做比较，直接输出 0 或 255。设 S = 3735B + 19235G + 9798R，按[现有标量公式](../src/imgproc/gray.hpp)，灰度值为 ⌊(S + 16384) / 32768⌋。对于整数阈值 T，灰度值大于 T 等价于 S + 16384 ≥ (T + 1) × 32768。直接与 T × 32768 比较可能改变临界像素的分类。

后续可评估归一化与类型转换、灰度与缩放、高斯与梯度、双向梯度共享取样，以及缩放与数据布局转换。对于每种候选组合，先检查中间结果是否还被读取，再用分步路径核对通道顺序、窄图、饱和、舍入和边界。

## 流式连通域分析

`analyzeComponents` 接受 U8C1 图像，默认把非零像素作为前景，按 8 连通返回所有分量，包括接触边界的分量。4 连通只认上下左右，8 连通还包括对角相邻。输入为 ROI 时，坐标和边界均相对 ROI。结果按分量结束顺序输出，同一行结束的分量不保证左右顺序。

```cpp
mycv::ComponentOptions options;
options.connectivity = 4;
options.mode = mycv::ComponentMode::Centroid;
options.minPixels = 20;
options.excludeBorder = true;
auto components = mycv::analyzeComponents(mask, options);
```

### 候选容量与截断

整图分析可以预留结果向量。以下示例假设 `mask` 是非空 U8C1 图像。传入的 limit 是元素个数。

```cpp
constexpr std::size_t limit = 64;
mycv::ComponentOptions options;
auto req = mycv::componentMemory({mask.cols, mask.rows}, options, limit);
std::vector<std::byte> storage(req.workspaceBytes);
mycv::Workspace ws(storage.data(), storage.size());
std::vector<mycv::ComponentStats> out;
out.reserve(req.outputBytes / sizeof(mycv::ComponentStats));
auto total = mycv::analyzeComponents(mask, out, ws, options, limit);
bool truncated = total > out.size();
```

工作区和输出向量可在循环外准备并重复使用。超限后继续扫描，保留按结束顺序最先输出的分量，未做质量排序。limit 为 0 时仅计数。省略限制或指定 `SIZE_MAX` 时查询完整上界。标记检测的 `markerMemory` 和 `colorMarkerMemory` 沿用同一规则，结果元素类型为 `GeometricMarker`。向量的实际容量可能大于请求值。若无需保存结果，使用 `scanComponents` 或 `ComponentStream` 的同步回调。

每个分量任选一个前景点作为代表。排除触边分量时先去掉一圈边界，记剩余宽高为 W、H（最小为 0）。4 连通下相邻像素不能分别代表两个分量，沿蛇形路径两两配对得到上限 ⌈WH/2⌉。8 连通下每个 2×2 块最多一个代表点，上限为 ⌈W/2⌉ × ⌈H/2⌉。再与 ⌊WH/minPixels⌋ 取最小值。指定 requiredPixel 时最多一个结果。形状筛选还可能继续减少输出。减少 limit 只节省结果存储，扫描器仍须处理所有活跃分量。

### 统计模式

通过 `ComponentOptions::mode` 按需选择统计量。默认 Full，几何标记检测始终使用 Full。各档使用不同尺寸的累加器，每次扫描开始时选择一次。下表为 [sample_components](../samples/components.cpp) 的一次桌面 Release 实测。640×480 固定阈值、8 连通，输入为 1,200 个分离的 8×8 方块，先预热 5 次，再计时 100 次。每次回调累计的像素总数均为 76,800。

| ComponentMode | 可用字段，包含前面各档 | 工作区峰值 | P50 / P95 (ms) |
|---|---|---:|---:|
| Basic | bounds、pixels、touchesBorder | 20 KiB | 0.156 / 0.160 |
| Centroid | cx、cy | 25 KiB | 0.161 / 0.163 |
| Geometry | spread、anisotropy | 37.5 KiB | 0.159 / 0.164 |
| Full | h3、h4 | 47.5 KiB | 0.216 / 0.223 |

未请求的浮点字段会清零，零本身也是有效测量值，请按 mode 判断字段是否可用。切换模式后应重新核对工作区容量。各档的输出结构体大小相同，表中不含输出向量。不同图案的前景段数和分量数会影响耗时，建议按所需字段和设备实测选择。

令 n 为前景像素数，z 为像素相对质心的复坐标，E 表示对这些像素取平均。孔洞中的背景像素不参与统计。

| 字段 | 定义 |
|---|---|
| `spread` | (E[abs(z)²] + 1/6) / n，1/6 为单位方形像素自身的径向二阶矩 |
| `anisotropy` | abs(E[z²]) / n |
| `h3` | abs(E[z³]) / n^(3/2) |
| `h4` | abs(E[z⁴]) / n² |

需要复用输出容量时调用 `analyzeComponents(mask, out, workspace, options)`。只需累计总数、面积或筛选少量分量时，使用 [scanComponents 回调示例](../samples/components.cpp)。每个分量闭合后立即调用一次回调，末行仍活跃的分量在扫描结束时输出。回调中的统计对象只在本次调用期间有效。扫描期间保持输入、选项不变，不要重入同一个工作区。

```bash
cmake --build build --target sample_components
./build/sample_components
```

用 `componentWorkspaceBytes(width, options)` 为当前连通方式和阈值模式预留对齐空间。扫描器保存相邻两行的前景段和活跃分量，不生成整帧标签图。固定阈值下，640×480 桌面样例中的两个矩形仅在对角相邻，第三个矩形接触下边界。Full 模式下，4 连通返回 3 个分量，工作区峰值 87,040 B。8 连通返回 2 个分量，峰值 48,640 B。两种方式均累计 1,800 个前景像素，且各有一个边界分量。4 连通需为相邻两行交错但互不相连的前景段预留空间。局部阈值另需每列 4 B，参数含义见下节。

## 可组合的逐行预处理

`RowPipeline` 可直接声明，也可[从计算图生成](graph.md#从计算图生成逐行流水线)。多个消费者共享上游行时，使用[多路执行器](graph.md#多消费者逐行调度)。两路同尺寸结果可用[双输入减法](graph.md#双输入行同步)按行号汇合。可把结果交给自定义行回调，或直接串联下节的 `ComponentStream`。各级保持图像尺寸，回调按行号从 0 开始输出 U8C1。

| RowOp | 与整帧接口的对应关系 | 延迟 |
|---|---|---|
| BgrToGray | 只允许在首级，等价于 COLOR_BGR2GRAY | 0 行 |
| HsvMask | 只允许在首级，从 BGR 直接生成 HSV 范围掩膜 | 0 行 |
| Binary / BinaryInv | 阈值默认 127，最大值 255，分别取大于或小于等于阈值的像素 | 0 行 |
| Gaussian3 | 3×3 高斯，默认 sigma，REFLECT_101 | 1 行 |
| SobelX / SobelY | 3×3 单方向一阶导数，REFLECT_101，负值截为 0，大于 255 截为 255 | 1 行 |
| Erode3 / Dilate3 | 3×3 矩形核，取有效邻域最小值或最大值 | 1 行 |
| Custom | 用户回调原地处理一行 U8C1，保持宽度 | 0 行 |

以下代码假定已创建同尺寸的 `ComponentStream components`。两个对象各自独占一个工作区。若还需要保留梯度符号，可使用整帧 `sobel` 的 16S 输出。

```cpp
using namespace mycv;
const std::initializer_list<RowStep> steps{
    {RowOp::BgrToGray}, {RowOp::Gaussian3}, {RowOp::Binary, 100},
    {RowOp::Erode3}, {RowOp::Dilate3}};
auto plan = planRowPipeline(size, steps);
std::vector<uint8_t> buffer(plan.workspaceBytes);
Workspace filters(buffer.data(), buffer.size());
RowPipeline pipeline(size, steps, filters,
    [](int, const uint8_t *row, size_t bytes, void *ctx) {
        static_cast<ComponentStream *>(ctx)->pushRow(row, bytes);
    }, &components);
for (int y = 0; y < size.height; ++y)
    pipeline.pushRow(bgr.ptr(y), 3 * size.width);
pipeline.finish();
components.finish();
```

每帧先提交恰好 H 行，再从上游到下游依次调用 `finish()`。末尾各级会补齐边界，可能在一次调用中输出多行。下一帧开始前重置两个对象。回调必须同步消费数据，禁止保留指针或重入同一对象。回调异常或采集丢帧后重置整条链路。输入行在 `pushRow` 返回后可覆写。首级为灰度转换或 HSV 筛选时每行读取 3W 字节，其余情况读取 W 字节。

### 执行计划与内存预算

已有带行填充的 [ConstImageView](core.md#只读与可写图像视图) 时可以调用 `pipeline.pushRows(view)`。每批可包含一行或多行，宽度和像素类型必须匹配首级。若该批超过剩余行数，会在提交第一行前拒绝。调用返回后可复用本批缓冲区。累计收到 H 行后仍需调用 `finish()`，以输出等待下边界的结果。

`planRowPipeline(size, steps)` 可在分配工作区之前查询计划，构造后的 `pipeline.plan()` 返回同一组指标。至少提供一个步骤。构造时生成执行表，`reset()` 和逐行处理复用该表。

| 字段 | 含义 | 上述 640×480 示例 |
|---|---|---:|
| inputRowBytes | 每行读取的字节数 | 1,920 |
| stages | 合并后的执行级数 | 4 |
| fusedSteps | 合并后减少的步骤数 | 1 |
| halo | 上、下、左、右的累计邻域 | 3 / 3 / 3 / 3 |
| hasCustom | 是否含自定义行回调 | false |
| delayRows | 邻域算子累计延迟 | 3 |
| bufferedRows | 单通道像素缓存行数 | 7 |
| workspaceBytes | 含执行表和最坏对齐填充的容量上界，随平台而异 | 4,583 B |

相邻二值化折叠为一次比较，包括反转和阈值为 255 的常量输出。高斯仍先按原规则舍入，再比较阈值。上例的五个步骤因此只需四级执行。输入不足以覆盖延迟时，第一行结果会在 `finish()` 中输出。

每个邻域算子保留两行历史，通过指针轮换传递当前行。若有 K 个邻域算子，像素缓存为 (2K+1)W 字节。Sobel 每次计算至多 128 列，左右各带一列邻点，栈上输出数组占 130 B。最旧输入行可用作输出，块尾像素等下一块读取完左邻点后再写回。阈值比较在梯度饱和为 U8 后执行。高斯和形态学按 64 列分块，纵向结果的局部数组最多占 132 B，另计栈空间。步骤表和对齐开销已计入 `workspaceBytes`。如果更换库版本，应重新查询容量。

[两帧串联示例](../samples/row_pipeline.cpp) 在上述预处理和 Centroid 统计下，首个分量在收到第 74 行时输出。桌面 Release 实测预处理和连通域工作区峰值分别为 4,576 B、25,849 B，另用 1,920 B 输入行。[静态内存计划](core.md#静态内存规划)从 32 KiB 固定 Arena 为两块工作区和输入行划出 32,379 B，含最坏对齐余量。两块工作区均无堆分配。未计对象本身及栈空间。

[预处理基准](../samples/row_pipeline_bench.cpp) 使用种子 100 生成同一幅 BGR 图，预热 10 帧，测量 120 帧的重置、逐行处理、帧尾处理及抽样校验，不含连通域分析。同一次 x86-64 Release 构建中连续运行三轮，标量路径的 P50 为 0.334–0.337 ms，自动选择 AVX2 时为 0.153–0.154 ms。两者的工作区峰值均为 4,576 B，抽样校验和均为 303189900。该五级组合中只有灰度转换使用手写 AVX2。时延随机器负载变化。逐像素正确性由 `test_row_pipeline` 独立验证。

```bash
cmake --build build --target sample_row_pipeline sample_row_pipeline_bench
./build/sample_row_pipeline
./build/sample_row_pipeline_bench
./build/sample_row_pipeline_bench --sobel
```

### Sobel 与二值化融合

`--sobel` 使用同样的输入与计时规则，执行 BGR 转灰度、Sobel X、阈值 100。下表为同机 x86-64 Release 三轮交替测试的范围。工作区峰值按动态 Workspace 的活跃请求统计，不含栈。两条路径抽样校验和均为 89902800。

| 后端与实现 | 工作区峰值 | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|
| 标量，独立输出行 | 2,632 B | 0.312–0.330 | 0.440–0.453 |
| 标量，分块融合 | 1,968 B | 0.318 | 0.334–0.337 |
| AVX2，独立输出行 | 2,632 B | 0.175–0.176 | 0.179–0.184 |
| AVX2，分块融合 | 1,968 B | 0.084–0.086 | 0.086–0.089 |

节省的 664 B 包括一行 640 B 和一个 24 B 的执行级。分块数组占用固定栈空间，窄图应单独核算整体峰值。该对照未覆盖 ARM。

### 后端选择与自定义行算子

`RowPipelineOptions::backend` 默认取 `RowBackend::Auto`。用 `rowBackendAvailable` 查询是否支持 AVX2 或 NEON，显式请求不可用后端会抛出异常。Scalar 绕过手写 SIMD，编译器仍可能自动向量化。通过 `plan().backend` 查询选定后端。选定后端只影响有专用实现的灰度及 Sobel 内核。AVX2 每批处理 16 个像素，NEON 每批 8 个，Sobel 还需左右邻点。NEON 内核已通过[树莓派 5 原生验证](platform.md#树莓派-5-原生验证)。

以下示例在高斯之后按行调整灰度，再二值化。自定义步骤是独立执行级，前后步骤不会跨过它合并。回调可以修改当前行，不得保留指针。上下文由调用者管理，须在使用期间有效。

```cpp
using namespace mycv;
uint8_t offset = 10;
auto subtract = [](int, uint8_t *row, size_t width, void *user) {
    int value = *static_cast<uint8_t *>(user);
    for (size_t x = 0; x < width; ++x)
        row[x] = row[x] > value ? uint8_t(row[x] - value) : 0;
};
const std::initializer_list<RowStep> steps{
    {RowOp::Gaussian3}, RowStep::custom(subtract, &offset), {RowOp::Binary, 100}};
Workspace workspace;
auto output = [](int, const uint8_t *, size_t, void *) {};
RowPipeline pipe({640, 480}, steps, workspace, output, nullptr, {RowBackend::Auto, true});
```

`stats().inputRows` 和 `stats().outputRows` 分别记录已成功提交和输出的行数。上例开启了计时，`stats().elapsedNs` 累计各次 pushRow 和 finish 的处理时间，包含用户回调，排除两次调用之间的采集等待。默认不读时钟，计时字段为零。请在 finish 后、reset 前读取本帧统计。计时本身有开销，基准示例关闭了逐行计时。结构体和构造函数已更新，使用旧版二进制库的程序须重新编译。

## 逐行输入与帧尾处理

采集端只能提供一行或少量行时，使用 `ComponentStream`。它与整帧接口共享连通域合并、四档统计和形状矩计算。输入为 U8 单通道，每帧尺寸固定。已有完整 Mat 时可直接调用 `scanComponents`，局部阈值可从 Mat 回读邻近行，省去下述环形缓冲区。

```cpp
mycv::Size size{640, 480};
mycv::ComponentOptions options;
options.mode = mycv::ComponentMode::Centroid;
options.threshold = 127;
std::vector<uint8_t> buffer(mycv::componentStreamWorkspaceBytes(size, options));
mycv::Workspace workspace(buffer.data(), buffer.size());
std::size_t pixels = 0;
auto count = [](const mycv::ComponentStats &s, void *user) {
    *static_cast<std::size_t *>(user) += s.pixels;
};
mycv::ComponentStream stream(size, workspace, count, &pixels, options);
for (int y = 0; y < size.height; ++y) {
    // 示例从现有图像读取。接入采集端时可换成刚收到的一行。
    stream.pushRow(gray.ptr(y), size.width);
}
stream.finish();
```

- 按从上到下的顺序提交恰好 height 行。每次只读取前 width 字节，调用返回即可覆写该行。工作区、底层缓冲区和回调上下文必须覆盖流的整个生命周期，工作区由该流独占。
- 检测到分量闭合时同步回调，最后一行仍活跃的分量由 `finish()` 输出。局部阈值等待最多 r 行后续数据，最后一次 `pushRow` 会集中处理剩余的截短窗口。回调中不要重入同一流，也不要保存统计对象的引用。
- 下一帧开始前调用 `reset()`，并自行清空回调收集的结果。丢帧时也可直接重置，已经发出的回调无法撤回。回调抛出异常后需重置或销毁流。行数不足时 `finish()` 抛出异常，可继续补交剩余行。
- 固定阈值不保存原始像素行。半径 r 大于零时，额外保存 W 个 32 位列和、min(H−1, 2r) 行历史像素。当前输入行在 `pushRow` 返回前可直接读取。处理第 y 行时，先把它加入列和，输出已就绪的中心行，再从列和中扣掉 y−2r 行（若存在）。这时才能让第 y 行使用同一槽。最后一行会排空剩余窗口，无需保存。单行图像因此不需要历史行。按尺寸和配置调用 `componentStreamWorkspaceBytes`，它包含扫描器状态和对齐余量，整帧接口的容量查询不适用于逐行输入。

[两帧示例](../samples/component_stream.cpp) 只维护一条 640 字节的输入行。桌面 Release，640×480、8 连通、Centroid 模式下的实测如下。工作区峰值不含输入行和回调输出。

| 模式 | 首个分量输出时已收到的行数 | 工作区峰值 | 工作区堆分配 |
|---|---:|---:|---:|
| 固定阈值 | 23 | 25,832 B | 0 |
| 局部半径 16 | 39 | 48,888 B | 0 |

同一桌面构建配置下，半径 16 的旧实现保留 33 行，工作区峰值为 49,528 B。借用当前行后只保留 32 行，峰值减少 640 B。两帧的分量像素数、质心和输出时机均保持一致。

```bash
cmake --build build --target sample_component_stream
./build/sample_component_stream
```

## 逐行几何标记检测

`detectGeometricMarkers` 从 U8C1 灰度图直接识别分离、完整、近正视的实心圆、正方形和等边三角形。返回类别、整数外接框、前景像素数、像素质心和形状质量分。坐标相对传入图像或 ROI 的左上角，结果按分量结束顺序输出，顺序不能作为跨帧 ID。

```cpp
mycv::MarkerOptions options;
options.localRadius = 100; // 设为 0 使用固定阈值
options.minContrast = 24;
std::vector<uint8_t> buffer(mycv::markerWorkspaceBytes(frame.cols, options));
mycv::Workspace scratch(buffer.data(), buffer.size());
std::vector<mycv::GeometricMarker> markers;
markers.reserve(16);
// 每帧复用上述对象。buffer 的地址必须保持不变。
mycv::detectGeometricMarkers(frame, markers, scratch, options);
```

**阈值选择**。默认 `localRadius = 0`，选取灰度大于 `threshold` 的像素，暗前景模式选取小于等于阈值的像素。半径 r 在 1 到 32767 之间时忽略固定阈值，改用边长 2r+1 的正方形窗口，超出图像的部分不参与均值。亮前景要求像素灰度减局部均值严格大于 `minContrast`，暗前景则反向相减。窗口应覆盖标记周围的背景。窗口过小可能让实心标记中心消失，过大则难以跟随局部光照变化。对比度门限过小容易引入噪声。

**检测流程**。检测器通过 `scanComponents` 的 8 连通回调直接分类，跳过触边分量。局部模式用每列一个 32 位整数维护纵向窗口和，横向滑动时用 64 位整数累计，直接生成前景区间。按 8 连通合并相邻行的区间，每段利用整数幂求和公式累计复矩。分量结束后检查面积和边界，再按二阶矩、三阶和四阶中心复矩的模区分形状。沿用像素质心和面积归一化的思路，省去整帧二值图、访问表和轮廓点集。复杂纹理会产生更多短区间，耗时随之增加。

**内存**。宽度为 W 时每行至多有 ceil(W/2) 个前景段。工作区保存相邻两行的区间。旧分量和本行新建分量共享 ceil(W/2) 个槽位，因为两者的代表像素横坐标至少间隔 2。局部模式另需 4W 字节列和。空间 O(W)，与图像高度和窗口半径无关。用 `markerWorkspaceBytes(width, options)` 计算含对齐余量的容量。单参数版本只计算固定模式，切换到局部模式前须核对容量。输出向量单独计费，检出数超过预留容量时会扩容。

**适用范围**。接触任一图像边界的分量被跳过，彼此接触的图形会合并。判定阈值来自合成图，形状相近的其他多边形也可能通过。固定灰度阈值要求前景和背景可分。强透视、局部遮挡、模糊和真实光照变化仍需验证。

[合成样例](../samples/markers.cpp) 可在 Release 构建中运行。

```bash
cmake --build build --target sample_markers
./build/sample_markers
```

桌面 Release 样例每组 120 帧，每帧 640×480，含三类标记各一个、一个长条和一个小方块。标记半径 15–71 px，改变旋转和亚像素位置。渐变组叠加水平与垂直亮度梯度、±7 灰度的均匀噪声，前景比背景亮 85。两种阈值模式使用相同随机种子和相同图像。类别正确且中心误差不超过 1 px 才算命中，每个真值只计一次。

| 场景 | 参数 | 命中 | 额外检出 | P50 / P95 (ms) | 工作区峰值 |
|---|---|---:|---:|---:|---:|
| 均匀背景 | 固定 127 | 360/360 | 0 | 0.102 / 0.111 | 48,640 B |
| 渐变与噪声 | 固定 127 | 124/360 | 0 | 0.304 / 0.337 | 48,640 B |
| 渐变与噪声 | 半径 100、对比度 24 | 360/360 | 0 | 0.417 / 0.435 | 51,200 B |

三组工作区堆分配均为 0 次。仅计检测耗时，图像生成、输出预分配和评价另计。实测为一次桌面运行，未覆盖真实相机曝光、阴影和纹理背景。

**分阶段对照**。同一 [sample_markers](../samples/markers.cpp) 还用预分配的 32 位积分图计算相同的局部阈值，写入整帧掩膜后复用同一分类器。计时包括积分图、二值化和检测。此对照只比较两种阈值处理流程。下表按实际使用的工作区和额外图像数据计算，不含两条路径共用的输入、输出及容器开销。

| 路径 | 命中 | P50 / P95 (ms) | 临时存储 |
|---|---|---|---:|
| 逐行列和 | 360/360 | 0.417 / 0.435 | 51,200 B |
| 积分图、掩膜、检测 | 360/360 | 0.484 / 0.502 | 1,589,124 B |

## 颜色与几何联合筛选

`ComponentOptions` 和 `ColorMarkerOptions` 的 `requiredPixel` 默认值为 `{-1,-1}`。指定图内坐标后，只输出实际包含该像素的连通域，点击外接框内的背景不会命中。

```cpp
mycv::ColorMarkerOptions o;
o.range = {170, 10, 100, 255, 80, 255};
o.lighting = {16, 20, 0};
o.shape = mycv::MarkerShape::Circle;
o.maxPixels = 1200;
o.maxAspect = 1.05;
o.circleAnisotropyLimit = .013;
auto markers = mycv::detectColorMarkers(bgr, o);
```

输入为 U8C3 BGR。默认 HSV 范围覆盖所有颜色，使用时需设置目标范围。每行完成颜色筛选后直接交给 8 连通扫描器。过滤触边分量，按像素数、外接框长短边比、形状矩和质量筛选。未指定 shape 时接受圆、正方形和等边三角形。圆形方向差异上限默认 0.012，调整后也会影响质量评分。

```bash
cmake --build build --target sample_color_markers
./build/sample_color_markers
```

[合成实验](../samples/color_markers.cpp)共 120 帧，320×240，水平亮度增益 15%–100%。96 帧含半径 10–18 像素的移动红圆。每帧另有红方块、长条、大圆、近圆椭圆和蓝圆。12 个目标缺席帧另放同尺寸范围的红圆。中心误差不超过 2 像素计为命中，每帧最多匹配一次。

| 逐步增加筛选条件 | 命中 | 误检 | 漏检 |
|---|---:|---:|---:|
| 颜色、至少 100 像素、排除触边 | 96 | 492 | 0 |
| 圆形、至多 1200 像素、长短边比 ≤ 1.2 | 85 | 132 | 11 |
| 圆形方向差异上限改为 0.013 | 96 | 132 | 0 |
| 长短边比收紧至 1.05 | 96 | 12 | 0 |

半径 10 的栅格圆方向差异约 0.01234。上述参数在这批合成图上调选，斜视或形变时过严的长短边比可能导致漏检。剩余 12 次误检均来自同色同形红圆，单帧筛选缺少目标身份信息。

最后一组桌面 Release 检测 P95 为 0.412 ms。使用 `colorMarkerWorkspaceBytes(size, o)` 预留 24,916 B，固定工作区峰值 24,888 B，含一行 320 B 掩膜，不含输入和输出向量。可用 `detectColorMarkers(bgr, out, workspace, o)` 跨帧复用缓冲。

## 颜色标记连续跟踪

[MarkerTracker](../include/mycv/video/marker_tracker.hpp) 跟踪一个指定形状的目标。沿用上节的检测参数 `o`，启动时提供一次大致中心。跟踪器和检测工作区均在帧循环外创建。

```cpp
mycv::MarkerTracker tracker(mycv::MarkerShape::Circle, {40, 60});
std::vector<mycv::GeometricMarker> candidates;
mycv::Workspace workspace;
// 每帧执行，包括无候选的帧
mycv::detectColorMarkers(bgr, candidates, workspace, o);
auto observation = tracker.update(candidates);
if (observation.marker) {
    auto center = observation.marker->center;
    // 使用本帧实际检测到的中心
}
```

每帧输入同一坐标系、同一颜色范围下的候选集。初始中心只用于首次搜索。第二次命中后，根据最近两次观测的位移和间隔帧数估计速度，匀速外推到当前帧。默认在预测中心 24 像素内选择同形状的最近候选。若前两名距离相差不足 2 像素或完全同分，拒绝关联。关联只扫描候选一次，不保存图像。

- 首次命中及连续命中返回 `Tracking`。等待首次命中、无匹配或有歧义时返回 `Lost`，不输出预测位置。
- 锁定后连续缺失不超过 5 帧，再次匹配的首帧返回 `Reacquired`。第 6 帧仍未匹配时 `expired()` 为真，需调用 `reset(seed)` 重新指定搜索中心。首次命中前不计超时。
- 以上参数可通过构造函数第三个参数 `MarkerTrackerOptions{24, 2, 5}` 调整。假设帧间隔相等。切换视频或坐标系时重新初始化。

运行上节的 `sample_color_markers` 即可复现。首帧只有远处的干扰圆，跟踪器从第 2 帧开始锁定。120 帧中 96 个可见目标全部命中，单帧筛选的 12 次误检降至 0。24 帧无位置输出，含首帧等待和 23 次单帧缺失。23 次均在目标重新可见的首帧恢复。桌面 Release 检测加关联 P95 为 0.369 ms，不含造图和评分。

该序列的干扰圆在搜索半径外。若遮挡期间有唯一的同色同形干扰进入预测位置，仍可能切换身份。[近距离交叉实验](benchmarks/memory.md#同色圆交叉与遮挡)记录了不同搜索半径下的误认与恢复。急转弯和不等帧间隔仍需验证。

## 标记视频回放与逐帧评分

[回放程序](../samples/marker_replay.cpp)需启用 FFmpeg。输入视频和启动中心的像素坐标，标准输出为逐帧 CSV，标准错误输出汇总。只在退出码为 0 时使用整份结果，后续标注或解码错误会留下部分 CSV。

```bash
cmake --build build --target sample_marker_replay
build/sample_marker_replay clip.mkv 30 70 > trace.csv
build/sample_marker_replay clip.mkv 30 70 labels.txt 2 > scored.csv
```

每个解码帧对应一行空格分隔的标注，依次为零起点帧号、中心 x、中心 y。坐标原点在左上角，允许小数，完全遮挡或离场填 `-1 -1`。无表头。示例前三帧如下。

```text
0 30 70
1 33 70
2 -1 -1
```

检测红色实心圆，面积至少 100 像素，无面积上限。使用 16 像素分块补偿、0.013 圆形方向差异上限和默认跟踪参数。启动中心独立提供，标注只参与评分。跟踪超时后保持 expired，直到回放结束。不同镜头请分段回放。

- 未提供标注时仅记录候选数、跟踪状态、输出中心及检测加关联耗时。P95 含首帧，排除解码、评分和 CSV 写入。工作区峰值不含候选向量及耗时记录。
- 目标可见时，误差在容差以内计 hit，超出计 wrong，无输出计 miss。容差默认 2 像素。目标缺席时分别计 false_alarm 和 silent。
- 首次可见之后，每次从缺席转为可见计一次返回。在该可见区间首次命中计恢复，首帧命中延迟为 0。平均延迟只统计成功恢复的区间。该指标按真值计算，与跟踪器自行报告的 reacquired 分开。

本机用 320×240 无损 FFV1 合成视频验证 60 帧，包含一个远处干扰圆，帧 10–12 和 40–41 隐藏目标。55 个可见帧全部命中，5 个隐藏帧均无输出，帧 13 和 42 恢复。另完成 634 帧无标注仿真录屏回放。两组均未验证实拍精度。

采集时建议分别录制渐变光照、强反光、快速转向、短时遮挡和同色交叉，保留原始帧序。将调参片段与验收片段分开，并记录分辨率、帧率、曝光和目标直径，便于解释误差。

## 标记质量与遮挡实验

`GeometricMarker::quality` 范围为 [0, 1]。对径向分布、各向异性和三、四阶复矩分别计算相对理想形状的偏差，除以各自允许偏差后取最大值，用 1 减去它得到质量分。分数越低，形状越接近某项判定边界。它不表示正确识别概率，也无法判断偏差来自遮挡、透视还是像素量化。形状仍然规则的残片也可能得到高分。

默认 `MarkerOptions::minQuality = 0`，保留全部通过分类的分量。设置 `options.minQuality = 0.5` 可只保留分数至少为 0.5 的结果，无需额外扫描图像。二进制使用者需重新编译，两个结构体均增加了字段。

```bash
cmake --build build --target sample_marker_quality test_markers
./build/sample_marker_quality
./build/tests/test_markers
```

[纹理实验](../samples/marker_quality.cpp) 在网格、正弦条纹、渐变和噪声叠加的背景上生成 120 帧。每帧含一个完整正方形、两个右侧被遮去不同宽度的正方形和一对相切圆。表中为各区域保留的检测数，遮挡比例按原边长取整。

| 最低质量 | 完整正方形 | 遮去约 5% | 遮去约 20% | 相切圆区域 | 额外检出 |
|---|---:|---:|---:|---:|---:|
| 0 | 120 | 120 | 0 | 0 | 0 |
| 0.25 | 120 | 64 | 0 | 0 | 0 |
| 0.5 | 120 | 0 | 0 | 0 | 0 |

在另一组半径 12、20、32 px 的旋转测试中，门槛 0.5 保留了 108/108 个圆、108/108 个正方形和 105/108 个三角形。对小标记优先保留默认门槛，再按真实数据选择阈值。这些实验只评估保留和过滤效果，不涉及遮挡补全或粘连分离。
