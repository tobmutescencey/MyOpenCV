# 流式处理与连通域

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

适合逐行采集、受限内存和固定候选容量的应用。

[流式连通域分析](#流式连通域分析) · [可组合的逐行预处理](#可组合的逐行预处理) · [逐行输入与帧尾处理](#逐行输入与帧尾处理)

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
| BgrToGray | Pixelwise | 默认 U8C3 | 0 | 是 |
| HsvMask | Pixelwise | U8C3 | 0 | 否 |
| Binary、BinaryInv | Pixelwise | U8C1 | 0 | 是 |
| Gaussian3、SobelX/Y、Erode3、Dilate3 | Neighborhood | U8C1 | 1 | 是 |
| Custom | CustomRow | U8C1 | 允许访问整行 | 否 |

`rowOperatorTraits` 描述默认输入。选择其他灰度来源时，按 `graySourceType(options.graySource)` 和 `planRowPipeline(size, steps, options).inputRowBytes` 核对首级类型和行长度。后续步骤仍读取 U8C1。

`supportsInplace` 指能否直接改写当前工作行。二值化和自定义回调允许这样做，邻域核复用的是最旧历史行。流水线不会改写调用者传入的像素。自定义回调会阻断跨步融合。若 `plan.hasCustom` 为真，`halo.left/right` 仅统计内置步骤，不能据此裁剪回调可读的列。

规划时先核对相邻类型，再沿同尺寸链分别累加四个方向的 Halo。内置阈值不引入邻域，折叠后不影响依赖。首行延迟取累计 bottom，缓存行数为 1 + top + bottom。被合并的步骤不占执行表条目。当前邻域执行器支持固定 3×3 核，暂不支持任意窗口或通用计算图。

以锚点在中央的 3×3 高斯为例，输出 y 依赖 y−1 到 y+1，上下各需一行。相同步长下再接一次腐蚀和一次膨胀，累计需要三行后续输入。固定阈值不增加延迟。遇到缩放时，应先把相邻级的行号映射到同一输入坐标系，再计算依赖范围。

### 融合规则与数值约束

BGR 转灰度、高斯、Sobel 和形态学输出都可以融合紧随的阈值比较。灰度融合在写回前对舍入后的灰度值做比较，直接输出 0 或 255。设 S = 3735B + 19235G + 9798R，按[现有标量公式](../src/imgproc/gray.hpp)，灰度值为 ⌊(S + 16384) / 32768⌋。对于整数阈值 T，灰度值大于 T 等价于 S + 16384 ≥ (T + 1) × 32768。直接与 T × 32768 比较可能改变临界像素的分类。

流式执行器会追踪阈值输出的二值属性。对已知只含 0 与 255 的行，独立的 3×3 腐蚀和膨胀可用[按位与、或](../src/imgproc/mask_row.hpp)计算。遇到高斯或自定义回调等可能改变取值范围的步骤后，除非重新得到二值输出，否则使用通用灰度路径。板测将[内核优化与校验回调优化](../platforms/stm32f407/README.md#二值掩膜优化复测)分别记录。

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

工作区和输出向量可在循环外准备并重复使用。超限后继续扫描，保留按结束顺序最先输出的分量，未做质量排序。limit 为 0 时仅计数。省略限制或指定 `SIZE_MAX` 时查询完整上界。向量的实际容量可能大于请求值。若无需保存结果，使用 `scanComponents` 或 `ComponentStream` 的同步回调。

每个分量任选一个前景点作为代表。排除触边分量时先去掉一圈边界，记剩余宽高为 W、H（最小为 0）。4 连通下相邻像素不能分别代表两个分量，沿蛇形路径两两配对得到上限 ⌈WH/2⌉。8 连通下每个 2×2 块最多一个代表点，上限为 ⌈W/2⌉ × ⌈H/2⌉。再与 ⌊WH/minPixels⌋ 取最小值。指定 requiredPixel 时最多一个结果。形状筛选还可能继续减少输出。减少 limit 只节省结果存储，扫描器仍须处理所有活跃分量。

### 统计模式

通过 `ComponentOptions::mode` 按需选择统计量。默认 Full。各档使用不同尺寸的累加器，每次扫描开始时选择一次。下表为 [sample_components](../samples/components.cpp) 的一次桌面 Release 实测。640×480 固定阈值、8 连通，输入为 1,200 个分离的 8×8 方块，先预热 5 次，再计时 100 次。每次回调累计的像素总数均为 76,800。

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
| BgrToGray | 只允许在首级，默认等价于 COLOR_BGR2GRAY，其他输入由 `graySource` 指定 | 0 行 |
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

每帧先提交恰好 H 行，再从上游到下游依次调用 `finish()`。末尾各级会补齐边界，可能在一次调用中输出多行。下一帧开始前重置两个对象。回调必须同步消费数据，禁止保留指针或重入同一对象。回调异常或采集丢帧后重置整条链路。输入行在 `pushRow` 返回后可覆写。首级为 `BgrToGray` 时，Gray8、YUV422 或 RGB565、BGR888 分别读取 W、2W、3W 字节，详见[格式与字节顺序](graph.md#摄像头逐行输入)。`HsvMask` 仍需 3W 字节的 BGR，其他首级读取 W 字节。

### 执行计划与内存预算

已有带行填充的 [ConstImageView](core.md#只读与可写图像视图) 时可以调用 `pipeline.pushRows(view)`。每批可包含一行或多行，宽度和像素类型必须匹配首级。若该批超过剩余行数，会在提交第一行前拒绝。调用返回后可复用本批缓冲区。累计收到 H 行后仍需调用 `finish()`，以输出等待下边界的结果。

`planRowPipeline(size, steps, options)` 可在分配工作区之前查询计划，构造后的 `pipeline.plan()` 返回同一组指标。至少提供一个步骤。构造时生成执行表，`reset()` 和逐行处理复用该表。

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

`RowPipelineOptions::backend` 默认取 `RowBackend::Auto`。用 `rowBackendAvailable` 查询是否支持 AVX2 或 NEON，显式请求不可用后端会抛出异常。Scalar 绕过手写 SIMD，编译器仍可能自动向量化。通过 `plan().backend` 查询选定后端。选定后端只影响有专用实现的灰度及 Sobel 内核。AVX2 与 NEON 灰度内核每批处理 16 个像素。NEON 灰度还可处理 8 像素余块，其余走标量。NEON Sobel 仍每批 8 个并需要左右邻点。NEON 内核已通过[树莓派 5 原生验证](platform.md#树莓派-5-原生验证)。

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
