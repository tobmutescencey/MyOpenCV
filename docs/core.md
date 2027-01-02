# 矩阵与内存管理

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

从 Mat 的共享存储、ROI 和步长开始，按需选择动态缓存或固定工作区。

[core — Mat](#core--mat) · [core — types / check / memory](#core--types--check--memory) · [复用临时缓冲区](#复用临时缓冲区) · [矩阵基础操作](#矩阵基础操作)

## core — Mat

一块按行排列的像素内存，六个字段描述。所有算法通过 `ptr(r)` 取行首指针，不直接接触 `data`。

```cpp
struct Mat {
    int rows, cols, type;
    size_t step;                    // 每行字节数
    uint8_t* data;                  // 指向本 Mat 第一个像素
    std::shared_ptr<uint8_t> owner; // buffer 所有权
};
```

- 浅拷贝，两个头共用一块 buffer；`clone()` 才复制像素
- `roi(Rect)` 返回新头，共享 owner，**step 沿用原图**，所以非整宽 ROI 不连续
- `at<T>(r, c)` 的 `c` 是元素序号不是列号：U8C3 上取第 c 列像素的 G 通道写 `at<uint8_t>(r, c*3+1)`
- `makeBuffer` 按 64 字节对齐分配自有像素。外部视图见[借用外部像素](#借用外部像素)


`test_mat.cpp` 覆盖移动语义、 create/step、ptr↔at 地址一致、clone 独立、ROI 共享、refcount（ROI 活过原图）、非法参数抛异常。

## core — types / check / memory

**types.hpp**：像素类型编码 `type = depth + ((cn-1) << 3)`，低 3 位是深度，高位是通道数；常量 `U8C1` / [`U8C2`](graph.md#摄像头逐行输入) / `U8C3` / `S16C1` / `F32C1`。 \
**check.hpp**：`MYCV_ASSERT(cond)` 展开成 `if (!cond) throw std::runtime_error(...)`，消息含表达式原文和文件行号。不用 `assert`，因为 CMake 默认 Release，`NDEBUG` 会把 `assert` 整个编掉。\
**memory.hpp**：`makeBuffer(bytes)` 返回 `shared_ptr<uint8_t>`，用 `operator new(bytes, std::align_val_t{64})` 分配，deleter 必须用同样形式的带对齐的 `operator delete`。不用 `aligned_alloc`，因为它要求 size 是 alignment 的整数倍，而 `create(3,4,U8C1)` 是 12 字节。

## 复用临时缓冲区

在循环外创建一个 [Workspace](../include/mycv/core/workspace.hpp)，按顺序交给多个算子。下面的函数适用于非空 U8C3 输入。

```cpp
void preprocess(const mycv::Mat& frame, mycv::Mat& smooth,
                mycv::Mat& output, mycv::Workspace& work) {
    mycv::blur(frame, smooth, {5, 5}, work);
    mycv::resize(smooth, output, {853, 479}, work);
}
```

- 支持方框滤波、缩放查表、融合降采样和稀疏光流的临时向量。光流调用在 error 参数后传入 work。旧接口仍可使用。防抖器自动持有独立工作空间。
- 同一工作空间限同步串行调用，并发任务各用一个。复制得到空缓存。输出与临时区独立，release() 不影响已有结果。
- 默认动态模式最多缓存四块内存，容量随输入增长。allocations() 统计自上次释放以来向底层申请的次数，reservedBytes() 返回当前缓存字节。切换到小尺寸后可手动 release()。这两项不包括 Mat 或未接入的向量。见[复测报告](benchmarks/README.md#c17-工作空间复测)。

### 借用外部像素

`Mat::wrap` 只构造矩阵头。下面将灰度滤波结果写进调用方提供的缓冲区。

```cpp
void smoothInto(const mycv::Mat& gray, uint8_t* buffer, size_t bytes,
                size_t stride, mycv::Workspace& work) {
    auto dst = mycv::Mat::wrap(gray.rows, gray.cols, mycv::U8C1, buffer, bytes, stride);
    mycv::blur(gray, dst, {5, 5}, work);
}
```

- 容量和步长均以字节计。行宽为 `cols * elemSize(type)`，步长省略或为 0 时取行宽。最小容量为 `(rows - 1) * step + 行宽`，最后一行无需填充。
- 使用有效的可写像素存储。首地址和步长都须为单通道字节数的整数倍。空指针、尺寸或类型非法、对齐不符、步长过短或容量不足均抛出 `std::runtime_error`。
- 视图的 `owner` 为空。浅拷贝和 ROI 都借用同一块存储，调用方须保证在所有使用结束前该地址持续有效。释放视图不会释放外部像素。如需独立保存，用 `clone()`。
- `create()` 同形同类型时复用外部存储，尺寸或类型变化时转为新分配的自有矩阵。需要写回指定地址时，请事先匹配输出规格。输入输出交叠可能需要额外快照。

### 只读与可写图像视图

[image_view.hpp](../include/mycv/core/image_view.hpp) 提供两种不持有像素的固定布局视图。需要复用设备地址时，用视图约束输出规格。需要自动创建输出或共享所有权时，用 `Mat`。

| 类型 | 像素权限与生命周期 |
|---|---|
| `Mat` | 自有存储可以共享所有权。通过 `wrap` 借用时由外部提供者负责 |
| `ImageView` | 借用可写像素。复制视图只复制布局与地址。即使视图对象本身是 const，仍可写像素 |
| `ConstImageView` | 借用只读像素。行访问和 ROI 保持只读，可从可写视图隐式转换 |

```cpp
#include <mycv/imgproc/color.hpp>

void grayInto(const uint8_t* camera, size_t bytes, size_t stride,
              uint8_t* output, size_t capacity) {
    auto src = mycv::ConstImageView::wrap(480, 640, mycv::U8C3, camera, bytes, stride);
    auto dst = mycv::ImageView::wrap(480, 640, mycv::U8C1, output, capacity);
    mycv::cvtColor(src, dst, mycv::COLOR_BGR2GRAY);
}
```

- `wrap` 与 `Mat::wrap` 共用容量和对齐检查。`rowBytes()` 返回每行有效字节数，`spanBytes()` 从首个有效字节计到末行有效数据结束，包含行间空隙。ROI 保留原始步长。
- 对已有矩阵使用 `ConstImageView(src)` 或 `ImageView(dst)`。只读矩阵只能构造只读视图。视图不增加 owner 引用计数，不能直接借用临时矩阵。可先从具名矩阵构造视图，再调用视图的 `roi()`。
- 当前 `cvtColor` 和 `hsvMask` 的视图重载在写入前检查尺寸、类型和逐行像素交叠。不匹配或交叠时抛出 `std::runtime_error`，不重新分配输出或创建快照。同行相邻且有效像素不交叠的 ROI 可以共用同一分配。
- [RowPipeline::pushRows](streaming.md#执行计划与内存预算) 可接收完整视图或分批输入。[回归测试](../tests/test_image_view.cpp)覆盖访问权限、行填充、交叠与分批处理。

以摄像头双缓冲为例，设备完成写入后，应用才能把当前缓冲交给 CPU。直到最后一个消费者读完，应用才能把它归还给采集队列。保留 ROI 也会延长这段时间。DMA 同步与缓存一致性由设备适配层处理，`Mat::wrap` 只描述像素布局。

验收时分别覆盖不连续 ROI、带填充输出、部分重叠、完全原地和输出尺寸变化。只有算子能证明最后一次读取早于覆盖，才能承诺原地执行不需要快照。

### 固定临时内存预算

以下示例适用于 1280×720 的 U8C1 图像，5×5 方框滤波需要 40,960 字节临时空间。

```cpp
alignas(std::max_align_t) std::byte buffer[64 * 1024];
mycv::Workspace work(buffer, sizeof buffer);
mycv::blur(gray, dst, {5, 5}, work);
auto peak = work.peakBytes();
```

- 缓冲区由调用方持有，须在使用期间可写、有效且独占，不能和输入输出重叠。栈空间较小时可用静态存储或预分配的内存。非对齐地址会消耗额外容量。
- 固定模式按请求对齐并顺序分配。容量不足抛出 `std::bad_alloc`，禁止回退到堆。最后一个临时向量析构时整体回收，即使异常退出也可立即复用。失败时输出可能已改变。传入 `nullptr, 0` 可验证无需临时区的路径，空指针配非零容量会抛出 `std::invalid_argument`。
- `isFixed()` 表示是否绑定外部缓冲。固定模式的 `reservedBytes()` 返回总容量，`allocations()` 始终为零。`peakBytes()` 记录自构造或上次释放以来的峰值，固定模式含对齐填充，动态模式只计同时活跃的请求字节。失败请求不计入峰值。
- 在两次调用之间执行 `release()` 可清零统计并释放动态缓存，固定模式保留绑定。复制构造总是创建空动态空间，赋值等同于对目标执行 `release()`。两者均不共享外部内存。
- 预算仅覆盖接入工作空间的临时向量。输出 Mat、重叠输入快照、图像金字塔和普通容器仍可分配。参见[容量计算和堆分配实测](benchmarks/memory.md#固定容量工作空间)。

### 查询内存需求

[MemoryRequirement](../include/mycv/core/workspace.hpp) 描述空固定工作区的 `workspaceBytes`、起始地址对齐 `alignment`、输出像素或结果元素的有效字节数 `outputBytes` 和额外跨帧状态 `persistentBytes`。输入、行填充、对象头、重叠快照、调用方容器与回调内的分配另计。固定区外的堆申请需[单独测量](benchmarks/memory.md)。

| 查询 | 预算性质 | 使用条件 |
|---|---|---|
| `blurMemory({w, h}, type, ksize)` | Exact | 两张宽为 w 的 int 索引表，加上每通道一行列和与核高度行横向和。核面积超过 8,388,607 时累加从 32 位升到 64 位 |
| `resizeMemory(srcSize, type, dstSize)` | Exact | U8C1 或 U8C3 双线性缩放。宽高同时精确减半时为 0 B，否则按目标宽高分别存储索引与两项权重 |
| `pyrDownGrayMemory({w, h})` | Exact | 非空 U8C3，起点按 int 对齐。灰度行向上对齐后，加上两组各 5 × ⌈w/2⌉ 个 int。输出为 ⌈w/2⌉ × ⌈h/2⌉ 字节 |
| `planRowPipeline(size, steps).memoryRequirement()` | UpperBound | 包含最坏起始填充，任意字节地址可用。对象存活期间独占工作区，回调借用输出行 |
| `componentStreamMemory(size, options)` | UpperBound | 含扫描器和局部阈值行缓存。结果经回调交付，输出为 0 B |
| `componentMemory` | UpperBound 或 CapacityBound | 工作区含最坏起始填充。输出按分量数上界与可选 limit 的较小值计算，见[候选容量](streaming.md#候选容量与截断) |

Exact 在指定对齐下少一字节即不足。UpperBound 少一字节也可能成功。CapacityBound 要求查询和执行使用相同的结果数量限制。已有的 `componentStreamWorkspaceBytes` 等查询仍可使用。[完整预算示例](optimizations.md#一段可运行的预算验证)展示了如何在调用前检查容量。

### 作用域分配

固定 Workspace 提供线性分配。进入 Scope 自动记录当前位置，退出时回退，异常展开也适用。使用原始字节时由调用方负责对象构造与析构。

```cpp
alignas(64) std::byte storage[1024];
mycv::Workspace ws(storage, sizeof storage);
{
    mycv::Workspace::Scope frame(ws);
    auto* row = frame.allocate(640, 64);
    {
        mycv::Workspace::Scope stage(ws);
        auto* temp = stage.allocate(256, 64);
        // 在这里使用 row 和 temp
    }
    // temp 已失效，row 仍有效，ws.usedBytes() 为 640
}
// ws.usedBytes() 为 0，ws.peakBytes() 为 896
```

Scope 必须按构造逆序销毁，工作区与底层存储须活得更久。只有最内层能分配。动态模式、与活跃 PMR 容器混用或从外层分配会抛出 `std::logic_error`。字节数须为正，对齐须为非零的二次幂，否则抛出 `std::invalid_argument`。容量不足抛出 `std::bad_alloc`，保留先前分配。需要在作用域内调用使用 Workspace 的算子时，给算子独立的工作区。

### 静态内存规划

[MemoryPlan](../include/mycv/core/memory_plan.hpp) 在运行算子前计算一组缓冲区的偏移。N 在编译期确定，尺寸可以在运行时查询。每个区间用左闭右开形式 [begin, end) 表示。只有在前一块完成最后一次访问后，下一块才能复用它的位置。回调、跨帧状态和仍持有内存的对象都要计入生命周期。

以 128×72 BGR 降采样后接 5×5 方框滤波为例。第 0 步和第 1 步各用一份临时区，中间灰度图贯穿两步。

```cpp
using namespace mycv;
auto down = pyrDownGrayMemory({128, 72});
auto filter = blurMemory({64, 36}, U8C1, {5, 5});
MemoryPlan<3> plan({BufferLifetime::scratch(down, 0, 1),
                    BufferLifetime::scratch(filter, 1, 2),
                    BufferLifetime{down.outputBytes, 1, 0, 2}});
```

| 条目 | 生命周期 | 字节数 | 偏移 |
|---|---|---:|---:|
| 降采样工作区 | [0, 1) | 2,688 | 0 |
| 滤波工作区 | [1, 2) | 2,048 | 0 |
| 中间图 | [0, 2) | 2,304 | 2,688 |

本机 int 占 4 B。三块分别存放需要 7,040 B，复用后为 4,992 B。原始输入和最终输出单独提供。[运行示例与测试](../tests/test_memory_plan.cpp) 用 Scope 按 `plan.alignment()` 分配 `plan.bytes()` 字节，再用 `plan.workspace(i, base, capacity)` 取得固定工作区，或用 `plan.address(i, base, capacity)` 绑定外部图像。零字节条目返回空地址。起始地址须按计划对齐，容量不足抛出 `std::bad_alloc`。

规划器默认按声明顺序选择最低的可用对齐偏移，耗时 O(N²)，元数据 O(N)，正常规划无需堆分配。声明顺序会影响空隙，布局不保证全局最小。规划器不调度执行，也不检查运行时的访问顺序。调用方须保证底层存储有效、按声明的生命周期使用各块。对象、规划元数据、栈和未显式登记的存储另计。

通过 `MemoryPlan(blocks, strategy)` 或 `schedule.compile({outputId}, strategy)` 选择 `PlanningStrategy`。默认 `FirstFit`，另有按字节数降序的 `LargestFirst`、按存活时长降序的 `LongestLifetimeFirst`。同优先级沿用声明顺序。`BestOfHeuristics` 比较三种可表示的布局，取占用最小的一个，同大小优先保留先试的布局。只改变放置顺序，编号和执行顺序不变。

`plan.stats()` 按半开区间计算每个开始时刻的存活字节数，最大值为 `lowerBoundBytes`。下界忽略块间对齐和碎片，已计入块大小的内部填充仍保留。`overheadBytes` 为 `plannedBytes` 减下界，`efficiency` 为下界除以规划大小，空布局约定为 1。最优布局也可能达不到 100%。

运行 `./build/tests/test_memory_plan` 可复测以下合成样本。种子 451，200 组六块布局，每组穷举 720 种物理顺序作为参考，穷举仅用于测试。下界合计 8,234 B，效率按下界总和除以规划总和计算。结果仅适用于该样本。

| 策略 | 合计字节 | 效率 |
|---|---:|---:|
| FirstFit | 9,228 | 89.23% |
| LargestFirst | 8,949 | 92.01% |
| LongestLifetimeFirst | 9,222 | 89.29% |
| BestOfHeuristics | 8,715 | 94.48% |
| 穷举最优 | 8,438 | 97.58% |


### 从读写关系推导生命周期

已知各步的输入和输出时，可以用 [BufferSchedule](../include/mycv/core/buffer_schedule.hpp) 代替手填区间。按执行顺序调用 `step(读取编号, 新建缓冲区)`，每个编号只写一次，所有读取都必须在写入之后。工作区通常只在本步存活。每遇到一个消费者，规划器就把相应区间的结束位置延长至该步结束。

```cpp
using namespace mycv;
auto down = pyrDownGrayMemory({128, 72});
auto filter = blurMemory({64, 36}, U8C1, {5, 5});
enum Buffer { DownWork, BlurWork, Gray, Count };
BufferSchedule<Count> schedule;
schedule.step({}, {BufferWrite::scratch(DownWork, down), {Gray, down.outputBytes}});
schedule.step({Gray}, {BufferWrite::scratch(BlurWork, filter)});
auto plan = schedule.compile();
```

这段代码生成与上一节相同的布局。`plan.lifetime(Gray)` 返回区间 [0, 2)。`scratch` 只登记临时工作区。图像条目应填写实际存储跨度和对齐要求，带填充的图像不能直接用有效像素数代替跨度。

[双分支示例](../samples/buffer_schedule.cpp)进一步将平滑图和两张输出掩膜纳入计划。第 2 步对平滑图做阈值处理，第 3 步还要读取原灰度图。因此原灰度图必须保留到第 3 步结束。调用 `compile({SmoothMask, RawMask})` 把两张掩膜保留到所有步骤完成后，等价于第 4 步同时读取两者。

| 缓冲区 | 自动推导区间 | 字节数 | 字节偏移 |
|---|---|---:|---:|
| 降采样工作区 | [0, 1) | 2,688 | 0 |
| 方框滤波工作区 | [1, 2) | 2,048 | 0 |
| 原灰度图 | [0, 4) | 2,304 | 2,688 |
| 平滑图 | [1, 3) | 2,304 | 4,992 |
| 平滑分支掩膜 | [2, 5) | 2,304 | 0 |
| 原灰度分支掩膜 | [3, 5) | 2,304 | 4,992 |

本机六块分别存放需要 13,952 B。计划占用 7,296 B，示例实际预留 8,192 B。原始输入、校验用参考图、计划对象和栈另计。从仓库根目录复测：

```bash
cmake --build build/headless --target sample_buffer_schedule
./build/headless/sample_buffer_schedule
```

`compile` 生成内存布局，调用方仍须按所登记的顺序同步执行。编号从 0 到 N−1，默认按编号顺序首次适配。重复写入、先读后写、漏登记或越界编号会被拒绝。未列出的回调读取、异步任务和跨帧引用无法自动推断。需要在计划外继续使用的结果必须显式保留，并在复用 Arena 前消费完毕。

### 行流水线

[RowRing](../src/imgproc/row_ring.hpp) 是内部非持有视图，将非负逻辑行 i 映射到槽 i mod K。每行宽度按元素计，调用方管理存储与覆盖时机。零槽视图用于无需历史行的路径，不能读取槽位。滤波存储的是横向计算结果，[流式连通域](streaming.md#逐行输入与帧尾处理)存储的是历史输入像素，两者共用槽位映射。

内部 [streamRows](../src/imgproc/row_pipeline.hpp) 将按行计算拆为两个同步回调。第一个回调读一行输入并写入环形缓存，第二个回调在窗口完整时写一行输出。调度器负责纵向边界映射和行复用，横向边界、累加精度及舍入由算子决定。

| 算子 | 每次输出前新增的行数（首行除外） | 复用方式 |
|---|---:|---|
| 方框滤波 | 1 | 覆盖旧行前从列和中扣除旧值 |
| 分离滤波、高斯滤波 | 1 | 读取整个窗口做纵向加权 |
| pyrDown、pyrDownGray | 2 | 保留 5 行中的 3 行。融合路径在横向计算前转换灰度 |

例如窗口高 5、步长 2 时，前两次输出读取逻辑行 0–4 和 2–6。只需计算 7 行，缓存容量为 5 行。逻辑行先减去锚点再映射到输入，[调度测试](../tests/test_pipeline.cpp)检查边界、覆盖顺序和输出时机。输入与输出重叠时，快照仍由调用方负责。

### 标量与 SIMD 行内核

同一个算子可逐行选择实现，公开接口保持不变。[行内核](../src/imgproc/row_kernels.cpp)只接管完整的 16 像素块，把剩余列交回标量公式。无需对齐 ROI 或补齐行尾。

| 行计算 | 使用者 | AVX2 处理范围 |
|---|---|---|
| [BGR 转灰度](../src/imgproc/gray.hpp) | `cvtColor`、`pyrDownGray` | 从第 0 列开始，每块读 48 字节，保留 15 位权重和一次舍入 |
| 3×3 Sobel | 单通道 `sobel` 只算指定方向。`spatialGradient`、Canny、角点响应同时算两个方向 | 左右边界各留一列，至少 18 列才有完整块。两个方向共用对角差，16 位有符号数足以容纳 ±1020 |

默认在 x86-64 GCC/Clang 上单独编译 AVX2 函数并检查 CPU 支持。启用 NEON 的 AArch64 构建提供 BGR 灰度转换、单向 8 位及 16 位有符号 Sobel、双向 16 位有符号梯度内核。流水线在构造时选择后端，短行和尾部沿用标量公式。用 `-DMYCV_SIMD=OFF` 关闭手写指令，包括原有的 SSE2 灰度形态学。编译器自动向量化和 OpenMP 由各自的选项控制，三种配置的对照见[实测报告](benchmarks/README.md#标量与-simd-行内核)。

## 矩阵基础操作

```cpp
#include <mycv/mycv.hpp>

void example() {
    using namespace mycv;
    Mat a = Mat::eye(3, 4, F32C1);
    a.diag(1).setTo(2);                 // 写回主对角线上方第一条对角线
    Mat flat = a.reshape(1, 1);         // 1 × 12，共享数据
    Mat b = hconcat(a, a.col(0));       // 3 × 5
    Mat c = vconcat(b, b.row(0));       // 4 × 5
    Mat d = repeat(c.t(), 2, 3);        // 10 × 12

    Mat image(3, 4, U8C3, Scalar(20, 40, 60));
    image.at<Vec3b>(0, 0) = Vec3b(0, 128, 255);
    Mat mask = Mat::eye(3, 4, U8C1);
    Mat selected;
    image.copyTo(selected, mask);
}
```

- 三参数构造函数只分配存储。可用第四个参数或 `zeros`、`ones`、`eye` 初始化。多通道的 `ones` 和 `eye` 只在第一通道写 1。所有通道填相同值用 `Scalar::all(x)`。超过四通道时填充仅支持相同值。
- `row`、`col`、`rowRange`、`colRange`、`diag` 和 `reshape` 返回共享视图。区间左闭右开。改变行数需要连续存储，非连续 ROI 可先调用 `clone()`。转置 `t()` 生成独立矩阵。
- `setTo` 和 `copyTo` 接受同尺寸 8U 掩膜，非零表示选中。单通道掩膜选择整个像素，同通道数掩膜逐通道选择。`copyTo` 新分配时将未选中位置清零，复用输出时保留原值。
- `Matx<T, M, N>` 按行存储，用 `m(i, j)` 访问。`Vec<T, N>` 是单列矩阵，用 `v[i]` 访问。提供 `Vec3b`、`Vec3f`、`Vec3d`、`Matx33d` 和 `Matx44d`。

### 矩阵布局与拼接

| 函数 | 用途 | 示例 |
| --- | --- | --- |
| `transpose(A)` 或 `A.t()` | 交换行列，得到独立矩阵 | 2×3 转为 3×2 |
| `hconcat(A,B)` | 将同类型、等高的矩阵左右拼接 | 2×3 和 2×4 拼成 2×7 |
| `vconcat(A,B)` | 将同类型、等宽的矩阵上下拼接 | 2×3 和 4×3 拼成 6×3 |
| `repeat(A,ny,nx)` | 纵向重复 ny 次，横向重复 nx 次 | 对 2×3 矩阵调用 `repeat(A,2,3)` 得到 4×9 |

### 逐元素运算

两个输入矩阵须非空，尺寸、深度和通道数相同。结果保持输入类型。每个函数都可以返回新矩阵，也可以写入指定的 `dst`。

```cpp
mycv::Mat a(2, 3, mycv::F32C1, 2.0);
mycv::Mat b(2, 3, mycv::F32C1, 0.5);
auto sum = mycv::add(a, b);        // 每个元素为 2.5
auto diff = mycv::subtract(a, b);  // 按 a - b 计算，每个元素为 1.5
mycv::multiply(diff, b, diff);     // 对应元素相乘，原地写回 0.75
```

下表用 x、y 表示两个输入在同一位置、同一通道上的值。公式给出写回目标类型前的计算结果。

| 函数 | 计算 | 典型用途 |
| --- | --- | --- |
| `add(a,b)` | x + y | 叠加两幅图像的亮度 |
| `subtract(a,b)` | x − y | 扣除背景，保留变化方向时需选用有符号或浮点类型 |
| `multiply(a,b)` | x × y | 用每个像素自己的权重缩放亮度，矩阵积另用 `a * b` |
| `absdiff(a,b)` | abs(x − y) | 比较相邻帧，亮度增加和降低都计入变化量 |
| `divide(a,b,scale)` | scale × x / y，默认 scale 为 1 | 按参考图归一化，整数除零得到 0，浮点除零遵循 IEEE 754 |
| `addWeighted(a,alpha,b,beta,gamma)` | alpha × x + beta × y + gamma | 混合图像并加上亮度偏移量 gamma |

前四项对 8/16 位整数做饱和处理，32S 回绕，浮点数按原精度计算。后两项使用双精度计算，整数结果舍入并饱和，包括 32S。例如对 8U 的 10 和 30，`subtract` 得到 0，`absdiff` 得到 20。若要得到 −20，可先把两幅图都转为 16S。

### 通道与统计

```cpp
#include <mycv/mycv.hpp>

void inspect(const mycv::Mat &bgr) {
    auto planes = mycv::split(bgr);
    auto restored = mycv::merge(planes);
    auto green = mycv::extractChannel(restored, 1);
    auto average = mycv::mean(green)[0];
    double low, high;
    mycv::Point darkest, brightest;
    mycv::minMaxLoc(green, &low, &high, &darkest, &brightest);
    auto error = mycv::norm(bgr, restored, mycv::NORM_INF);
}
```

| 函数 | 用途与结果 |
| --- | --- |
| `split(src)` | 拆成独立的单通道矩阵，BGR 图像按蓝、绿、红的顺序返回 |
| `merge(planes)` | 按顺序合并同尺寸、同深度的矩阵，输出通道数等于输入通道数之和 |
| `extractChannel(src,k)` | 只复制所需通道，编号从 0 开始 |
| `sum(src)` | 每个通道分别求和。用 0/255 掩膜的总和除以 255 可得到选中像素数 |
| `mean(src)` | 每通道总和除以像素数。和 `sum` 一样，支持 1～4 通道，返回 `Scalar` |
| `minMaxLoc(src,...)` | 查询单通道极值及其 (列, 行) 坐标。并列时返回逐行扫描的第一个位置，不需要的输出可传 `nullptr` |
| `norm(src,kind)` | 将所有通道的数值一起计算范数，用于衡量矩阵整体大小 |
| `norm(a,b,kind)` | 直接计算两矩阵之差的范数，先转为双精度再相减，避免无符号差值被截为 0 |

例如两个位置的误差分别为 −3 和 4。`NORM_INF` 取最大绝对误差，结果为 4。`NORM_L1` 累加绝对值，结果为 7。默认的 `NORM_L2` 对平方和开根号，结果为 5。NORM_INF 遇到 NaN 时返回 NaN。对整数图像或已确认所有元素有限的浮点图像，可检查 `norm(a,b,NORM_INF) == 0`。

### 数学函数

[mathfuncs.hpp](../include/mycv/core/mathfuncs.hpp) 中的四个函数对每个位置的每个通道独立运算。输入须为非空 32F 或 64F 矩阵，输出保持原尺寸、通道数和深度。可直接返回新矩阵，也可传入 `dst` 原地写回。8U 图像可先用 `src.convertTo(mycv::DEPTH_32F, 1.0 / 255)` 转到 [0, 1]。

| 函数 | 对单个值 x 的计算 | 什么时候用 | 数值示例 |
| --- | --- | --- | --- |
| `sqrt(src)` | 算术平方根 √x | 从梯度平方和求幅值 | 9 得到 3，−4 得到 NaN |
| `pow(src,power)` | 整数指数计算 x 的幂，非整数指数先取 x 的绝对值 | 平方、立方，或对归一化图像做幂律变换 | −4 的三次幂为 −64，指数 0.5 时得到 2 |
| `exp(src)` | 自然指数 eˣ | 将自然对数域的值还原到正数尺度，或计算指数衰减权重 | 0 得到 1，1 约为 2.71828 |
| `log(src)` | 绝对值的自然对数 ln(abs(x)) | 压缩跨越多个数量级的幅值 | 1 和 −1 都得到 0，0 得到负无穷 |

**负数输入要特别留意**。`sqrt(src)` 与 `pow(src,0.5)` 对负数的处理不同。`log` 会丢失符号，因此 `exp(log(src))` 对有限非零输入近似还原的是绝对值。要对含零的非负图像做对数压缩，可以先给每个元素加 1。

下面用两个方向的梯度计算幅值。`spatialGradient` 输出 16S，先转为浮点数可避免平方和在整数运算中饱和。

```cpp
#include <mycv/mycv.hpp>

mycv::Mat gradientMagnitude(const mycv::Mat &gray) {
    mycv::Mat dx, dy;
    mycv::spatialGradient(gray, dx, dy);  // 输入为 U8C1
    auto gx = dx.convertTo(mycv::DEPTH_32F);
    auto gy = dy.convertTo(mycv::DEPTH_32F);
    auto squares = mycv::add(mycv::pow(gx, 2), mycv::pow(gy, 2));
    return mycv::sqrt(squares);
}
```

### 方程求解与矩阵分解

| 函数 | 解决的问题 |
| --- | --- |
| `determinant(A)` | 求方阵行列式，绝对值表示线性变换对体积的缩放倍数，符号反映方向是否翻转 |
| `solve(A,B,X)` | 已知系数和右端项，求解 `A*X=B`。只需要 X 时可直接求解 |
| `invert(A)` | 求满足 `A*inverse=I` 的逆矩阵，例如反向应用可逆线性变换 |
| `lu(A,L,U,P)` | 将置换后的方阵分解为下三角和上三角矩阵，便于分步求解或计算行列式 |
| `qr(A,Q,R)` | 提取正交归一的列向量，利用 R 表示原矩阵各列在这些方向上的坐标 |
| `svd(A,w,U,Vt)` | 按奇异值大小排列输入与输出方向，可用来估计数值秩或构造低秩近似 |

```cpp
#include <mycv/mycv.hpp>

void solveExample() {
    mycv::Mat a = mycv::Mat::eye(3, 3, mycv::F64C1);
    a.at<double>(0, 1) = 2;
    mycv::Mat b(3, 1, mycv::F64C1, 1), x;
    if (mycv::solve(a, b, x)) {
        double residual = mycv::norm(a * x, b);
    }
    mycv::Mat q, r, w, u, vt;
    mycv::qr(a, q, r);
    mycv::svd(a, w, u, vt);
}
```

[线性代数实现](../src/core/linalg.cpp) 接受单通道 32F 或 64F 实数矩阵，内部使用双精度。多输出分解要求不同的输出对象，并为各结果分配独立存储。

- `lu(A,L,U,P)` 使用部分选主元，满足 `P*A = L*U`。`determinant`、`solve` 和 `invert` 共用 LU 消元，要求 A 为方阵。`solve` 支持多列右端项。遇到零主元时，行列式为零，`lu`、`solve`、`invert(A,dst)` 返回 false 并保留输出，`invert(A)` 抛出异常。解非有限或超出目标类型范围时，求解和求逆也按失败处理。零主元检查无法判断病态程度。
- `qr` 使用 Householder 反射。设 `A` 为 m×n、`r = min(m,n)`，则 `A = Q*R`，Q 为 m×r，R 为 r×n。
- `svd` 使用单边 Jacobi 旋转，满足 `A = U*diag(w)*Vt`。U 为 m×r，Vt 为 r×n，w 为降序的 r×1 奇异值列。小于等于最大奇异值乘以 `max(m,n) * epsilon(double)` 的值按零处理。最多扫描 100 轮，未收敛时抛出异常。

### 矩阵乘法

对 `Mat` 使用 `A * B` 或 `mycv::gemm(A, B)` 计算矩阵积。左矩阵的列数必须等于右矩阵的行数，`m × k` 乘 `k × n` 得到 `m × n`。结果中每个元素是左矩阵的一行与右矩阵的一列对应相乘后求和的结果。

```cpp
#include <mycv/mycv.hpp>

void exampleGemm() {
    mycv::Mat a(2, 3, mycv::F32C1, 2.0);
    mycv::Mat b(3, 4, mycv::F32C1, 0.5);
    mycv::Mat product = a * b;            // 2 × 4，每个元素为 3
    mycv::Mat dst;
    mycv::gemm(a, b, dst);                // 写入已有的 Mat
    mycv::gemm(a, b, 2, product, 1, dst); // 2 * (a * b) + product
    auto gram = a.t() * a;                // 3 × 3
}
```

- 各输入类型须相同。实数矩阵用 `F32C1` 或 `F64C1`，复数矩阵用 `F32C2` 或 `F64C2`，两个通道依次存放实部、虚部。整数矩阵可先调用 `convertTo(DEPTH_32F)` 或 `convertTo(DEPTH_64F)`。
- `gemm(A, B, alpha, C, beta, dst, flags)` 计算 `alpha * A * B + beta * C`。可用按位或组合 `GEMM_1_T`、`GEMM_2_T`、`GEMM_3_T`，分别对 A、B、C 做普通转置。复数转置保留虚部符号。C 为空或 beta 为零时忽略加数。
- `A * B` 直接返回计算完成的 `Mat`。输出与输入存储交叠时，`gemm` 先计算临时结果再写回，支持原地运算和重叠 ROI。

#### 学习笔记：现代矩阵乘法常用算法与实现

GEMM 定义了要计算的矩阵表达式。同一个 GEMM 接口可以根据矩阵形状、数据类型和硬件选择不同算法。以 `A[m×k] * B[k×n]` 为例，经典算法需要 `mkn` 次标量乘法。调整循环顺序和分块主要减少数据搬运，Strassen 则减少乘法次数。

**MyOpenCV 的基础实现使用经典三重循环**。[gemmImpl](../src/core/gemm.cpp) 按 `i → k → j` 的顺序计算。下面用实数矩阵的第 `i` 行说明，省略加权和写回。

```cpp
// A 和 B 为 F32C1，i 是当前输出行号
std::vector<double> sum(B.cols, 0.0);
for (int k = 0; k < A.cols; ++k) {
    const double a = A.at<float>(i, k);
    const float *b = B.ptr<float>(k);
    for (int j = 0; j < B.cols; ++j)
        sum[j] += a * b[j];
}
```

按 `i → j → k` 逐个计算点积时，内层沿 B 的一列跨行读取。交换后两层循环后，每次取出 A 的一个值，乘以 B 的一整行并累加。这样 B 和 `sum` 都按地址连续访问。基础实现用 `double` 累加一行，时间复杂度为 `O(mkn)`，行缓冲占用 `O(n)` 空间。显式转置和重叠输出还会使用临时矩阵。

| 方法 | 核心做法 | 适用场景与代价 |
| --- | --- | --- |
| CPU 分块与打包（Blocking、Packing） | 沿三个维度分块，把反复使用的子矩阵重排成连续的小块，尽量留在各级缓存中 | 适合中大型稠密矩阵。小矩阵可能花更多时间打包数据。[BLIS 的分块与并行设计](https://www.cs.utexas.edu/~flame/pubs/blis3_ipdps14.pdf) |
| 寄存器微内核（Microkernel） | 在寄存器中同时累加一个小输出块，利用 SIMD 和融合乘加指令（FMA），多个线程可分工计算不同输出块 | 常与 CPU 分块配合。块大小受向量宽度和寄存器数量限制 |
| GPU 分层分块（Tiling） | 线程块协作加载子矩阵，在共享内存和寄存器中复用数据。支持的硬件和精度可用 Tensor Core 完成小块矩阵乘加 | 适合大矩阵或批量运算。若数据在 CPU 上，还要计入传输时间。[NVIDIA CUTLASS 实现说明](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/efficient_gemm.html) |
| Strassen 分治 | 把两个方阵各分成四块，用 7 次子矩阵乘法和额外加减法代替常规的 8 次乘法。递归到底时复杂度为 `O(n^(log₂ 7)) ≈ O(n^2.807)` | 大型稠密方阵可尝试有限层递归，再交给常规 GEMM。需权衡额外访存、加减法和舍入误差。[快速矩阵乘法的实现与评估](https://www.cs.utexas.edu/~flame/BLISRetreat2017/slides/Jianyu_BLIS_Retreat_2017.pdf) |
| 稀疏矩阵乘法 | 按 CSR 等格式记录非零值及其位置。SpMM 计算稀疏矩阵乘稠密矩阵，SpGEMM 处理两个稀疏矩阵相乘 | 适合含大量零的矩阵。性能取决于非零元素分布和结果稀疏度。[NVIDIA cuSPARSE 文档](https://docs.nvidia.com/cuda/pdf/CUSPARSE_Library.pdf) |

**实数矩阵的分块实现** 使用 8×256 的双精度累加块，内层按列计算，启用 OpenMP 时使用 `omp simd`。若 m < 8、k < 32 或 n < 64，直接走基础实现。其余情况在 OpenMP 可用、至少两个行块且 mkn ≥ 2,000,000 时最多使用 4 个线程。串行时若 B 的元素总量不超过 1 MiB，仍使用基础实现。复数矩阵沿用逐行算法。尚未实现打包、GPU、Strassen 或稀疏矩阵路径。

比较性能时应分别测试小方阵、大方阵和长宽差异明显的矩阵，固定线程数与数据类型，并对照 [OpenCV 对拍测试](../tests/compare/gemm.cpp) 检查数值误差。
