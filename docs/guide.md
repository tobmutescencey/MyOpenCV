# MyOpenCV 使用与算法指南

[项目首页](../README.md) · [设计理念与架构实践](architecture.md) · [构建与测试](#编译与测试) · [接口索引](#接口索引) · [兼容性](#和-opencv-的差异)

命令均从仓库根目录运行。历史耗时用于说明实现取舍，具体测量条件见[性能报告](benchmarks/README.md)。

## 选择入口

| 要完成的任务 | 从这里开始 |
|---|---|
| 单击彩色标记或框选纹理工件 | [目标标记与跟踪](perception.md) |
| 已知颜色与形状，按行处理相机数据 | [颜色与几何联合筛选](#颜色与几何联合筛选) |
| 对照模板匹配、光流与重捕获算法 | [匹配与跟踪实验](matching-tracking.md) |
| 选择内存策略、调整内核 | [架构与资源约定](architecture.md) |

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

### 行流水线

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

默认在 x86-64 GCC/Clang 上单独编译 AVX2 函数并检查 CPU 支持。启用 NEON 的 AArch64 构建提供 BGR 灰度转换及单向 8 位 Sobel 内核。流水线在构造时选择后端，短行和尾部沿用标量公式。用 `-DMYCV_SIMD=OFF` 关闭手写指令，包括原有的 SSE2 灰度形态学。编译器自动向量化和 OpenMP 由各自的选项控制，三种配置的对照见[实测报告](benchmarks/README.md#标量与-simd-行内核)。

## 接口索引

| 模块 | 已实现接口 | 当前支持范围 |
| --- | --- | --- |
| 核心类型与内存 | 类型编码、几何类型、`MYCV_ASSERT`、`makeBuffer` | 64 字节对齐分配 |
| 矩阵与转换 | `Mat`、`create`、`clone`、`roi`、`convertTo`、`saturate_cast` | 同尺寸同类型复用内存，ROI 共享存储，七种深度互转 |
| 逐元素运算 | `add`、`subtract`、`multiply`、`divide`、`absdiff`、`addWeighted` | 七种深度，逐通道运算，支持原地写入和重叠 ROI |
| 统计 | `sum`、`mean`、`minMaxLoc`、`norm` | 逐通道统计、极值位置及范数 |
| 通道 | `split`、`merge`、`extractChannel` | 七种深度、非连续 ROI |
| 数学函数 | `sqrt`、`pow`、`exp`、`log` | 32F、64F，逐通道 |
| 线性代数 | `determinant`、`solve`、`invert`、`lu`、`qr`、`svd` | 单通道 32F、64F |
| 矩阵乘法 | `A * B`、`gemm` | 32F、64F 实数和复数矩阵，支持转置、加权和累加 |
| 图像读写 | `imread`、`imwrite` | PGM（P5）、PPM（P6），检测到 libjpeg 时支持 JPEG |
| 图像拼接 | `stitch` | 双图自动配准、手动指定单应矩阵、羽化融合 |
| 单应矩阵 | `findHomography` | 全点拟合、RANSAC 与内点掩码 |
| 几何变换 | `warpAffine`、`warpPerspective`、`remap` | 最近邻、双线性插值 |
| 颜色与缩放 | `cvtColor`、`inRange`、`hsvMask`、`resize` | BGR 转灰度或 HSV、范围筛选、双线性缩放 |
| 阈值处理 | `threshold` | 五种固定阈值模式 |
| 边界处理 | `borderInterpolate`、`copyMakeBorder` | `BORDER_REPLICATE`、`BORDER_REFLECT_101` |
| 通用滤波 | `filter2D`、`convolve2D`、`sepFilter2D` | 二维互相关与分离滤波，8U 输入，支持 8U、16S、32F、64F 输出 |
| 平滑 | `blur`、`gaussianBlur`、`medianBlur` | 滑动求和、定点高斯滤波、固定比较与滑动直方图 |
| 图像求导 | `sobel`、`scharr`、`laplacian`、`spatialGradient` | 前三者可选输出深度，`spatialGradient` 同时输出两个 16S 梯度分量 |
| 形态学 | `getStructuringElement`、`erode`、`dilate` | 矩形、十字形、椭圆形结构元素 |
| 绘图 | `line`、`rectangle`、`circle`、`ellipse` | 直线、矩形、圆、轴对齐椭圆 |
| 轮廓与几何 | `findContours`、`boundingRect`、`contourArea`、`convexHull`、`minAreaRect`、`fitLine`、`fitEllipse` | 外轮廓、面积、凸包、外接矩形、直线与椭圆拟合 |
| 棋盘标定 | `cornerSubPix`、`findChessboardCorners`、`calibrateCamera` | 平面标定及内外参联合优化 |
| 相机几何 | `rodrigues`、`projectPoints`、`undistortPoints`、`initUndistortMap`、`undistort`、`solvePnP` | 已知内参的针孔相机 |
| 视频防抖 | `estimateAffinePartial2D`、`estimateGlobalMotion`、`VideoStabilizer` | 平移、旋转、等比缩放补偿 |
| 稀疏光流 | `pyrDown`、`pyrDownGray`、`buildOpticalFlowPyramid`、`calcOpticalFlowPyrLK` | 金字塔降采样、亚像素跟踪 |
| 特征匹配 | `brief`、`orb`、`BFMatcher`、`NORM_HAMMING` | 256 位描述子、最近邻与交叉验证 |
| 角点检测 | `cornerHarris`、`cornerMinEigenVal`、`goodFeaturesToTrack`、`fast` | U8C1 灰度输入 |
| 边缘检测 | `canny` | 单通道 8U 输入，支持 L1、L2 梯度幅值 |

**视频输入输出**　支持 Linux V4L2 摄像头和可选的 FFmpeg 本地视频文件读写。

下图展示基础头文件到应用的依赖层次。完整接口可从[汇总头](../include/mycv/mycv.hpp)查阅。

```
  types.hpp      check.hpp      memory.hpp
      └──────────────┼──────────────┘
                     ▼
                 mat.hpp
        ┌────────────┼────────────┐
        ▼            ▼            ▼
   io/image.hpp  color.hpp    geom.hpp ...
        └────────────┼────────────┘
                     ▼
               samples / tests
```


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

## 输出复用与滤波深度

```cpp
#include <mycv/mycv.hpp>

void process(const mycv::Mat &bgr, mycv::Mat &gray, mycv::Mat &gx) {
    mycv::cvtColor(bgr, gray, mycv::COLOR_BGR2GRAY);
    mycv::sobel(gray, gx, 1, 0, 3, mycv::DEPTH_16S);
}
```

跨帧保留 `gray` 和 `gx`。尺寸与类型一致时，`create` 保留数据、步长及共享关系。输出为 ROI 时写回父图。需要边读边写的邻域算子在输入输出交叠时先复制输入，同一父图中的不相交视图可跳过快照，临时工作区仍会分配。双输出 `spatialGradient` 要求两个不同的输出对象。若两个输出 ROI 交叠，函数为 `dy` 另行分配。

- `src.convertTo(dst, DEPTH_32F, 1.0 / 255)` 保留通道数，支持七种内置深度。整数输出经 `saturate_cast` 舍入和饱和。
- `filter2D` 和 `sepFilter2D` 接受 8U 图像、F32C1 核。分离核可以用行或列向量。输出深度支持 8U、16S、32F、64F，传 -1 保持输入深度。
- `sobel`、`scharr`、`laplacian` 和 `convolve2D` 在旧参数后追加输出深度与边界模式，默认保持 8U。边界按 ROI 自身计算，支持 `BORDER_REFLECT_101` 和 `BORDER_REPLICATE`。
- 均值、高斯和分离滤波按核高度缓存水平结果。Canny 保留两行梯度、三行幅值，连通标记仍覆盖整图。

## 角点检测

```cpp
auto gray = mycv::cvtColor(frame, mycv::COLOR_BGR2GRAY);
auto points = mycv::goodFeaturesToTrack(gray, 200, 0.01, 10);
for (auto p : points)
    mycv::circle(frame, {int(p.x), int(p.y)}, 3, {0, 255, 0});
```

- `cornerHarris(gray, 3, 3, 0.04)` 和 `cornerMinEigenVal(gray, 3)` 输出 F32C1 响应图。仅支持 3×3 Sobel，统计窗口边长 1–255，边界支持 REFLECT_101 和 REPLICATE。
- `goodFeaturesToTrack` 默认使用 Shi-Tomasi。上例保留超过最强响应 1% 的局部极大值，按响应降序选取最多 200 点，间距至少 10 像素。数量设为 0 表示不限，可传入同尺寸 U8C1 掩码，或将 useHarrisDetector 设为 true。
- 选点时只缓存三行浮点响应。读到第 y 行就检查第 y−1 行的 3×3 邻域。当前最大响应只会升高，最后按整图阈值再筛一次，保留较晚出现的强角点对阈值的影响。
- 最小间距大于 1 时，用网格缩小距离检查范围。每格存一个索引，指向共享点表中该格最近加入的点。沿索引可以找到同格的其他点。点表扩容后索引仍然有效。
- 限制点数时，先根据间距计算安全的候选数量，再分批保留强点。小配额下还会检查强点是否足够分散，满足条件时[提前丢弃弱点](benchmarks/README.md#按空间分布提前筛选角点)。宽度不超过 65,535 时，[相邻同分峰](benchmarks/README.md#同行同分峰的区间上界)按行合并存储，掩码空洞会断开区间。最大堆按分数取出区间，同分时行号大者优先，同行从右到左逐点检查间距。超宽图逐点存储。达到数量上限即停止。`maxCorners=0` 时保留全部合格候选，内存随纹理密度变化。见[上限推导与实测](benchmarks/README.md#角点候选与间距网格)。
- `fast(gray, 30)` 使用半径 3 的 16 点圆周，连续 9 点比中心亮或暗超过 30 即为候选。阈值范围 0–255，默认开启非极大值抑制。
- 两个检测接口返回 `std::vector<Point2f>`，只检测当前帧，不维护跨帧对应关系。

## BRIEF 描述子与匹配

```cpp
// grayA 和 grayB 是两张 U8C1 灰度图。
auto a = mycv::brief(grayA, mycv::goodFeaturesToTrack(grayA, 200, .01, 10));
auto b = mycv::brief(grayB, mycv::goodFeaturesToTrack(grayB, 200, .01, 10));
mycv::BFMatcher matcher(mycv::NORM_HAMMING, true);
for (auto m : matcher.match(a.descriptors, b.descriptors)) {
    auto from = a.points[m.queryIdx];
    auto to = b.points[m.trainIdx];
    // m.distance 表示两个描述子中不同的位数。
}
```

`brief` 将坐标四舍五入后采样，跳过非有限坐标及中心距边缘不足 15 像素的点。
先做 5×5 均值滤波，再比较固定的 256 对像素，按低位优先打包。每行 32 字节，
行号对应返回的 points。没有有效点时返回空矩阵。采样模式由本项目定义，两侧应使用相同实现；
单独调用 `brief` 时没有方向和尺度补偿。

`norm(a, b, NORM_HAMMING)` 统计两个同尺寸 U8C1 矩阵按位异或后的置位数，单输入时直接统计置位数。
`BFMatcher` 仅支持等宽 U8C1 描述子的汉明距离，默认单向匹配。同距优先选择较小行号。
开启交叉验证时仅保留互为最近邻的点。关闭交叉验证后可用 `knnMatch(query, train, 2)`
获取每行最多两个近邻，使用距离比筛选前先检查该行是否有两个结果。

## 棋盘格相机标定

[打印棋盘](../data/chessboard_9x6.svg) 为 A4 横向，10×7 个方格，对应 9×6 个内角点。
以实际大小打印，贴到平整的硬板上。用尺量连续几格的总宽再除以格数，确认实际边长。
示例第三个参数是边长（毫米），打印缩放后应改用实测值。

```bash
cmake --build build --target sample_calibrate
./build/sample_calibrate 9 6 25
```

Linux 实时模式需要 V4L2 和 SDL2。保持棋盘完整可见，绿色圆圈应落在内角点上。
空格采纳当前角点，U 撤销，C 计算并退出，Q 或 Esc 取消。程序只保留角点，不保存摄像头图像。
至少需要三幅不同倾角的棋盘，建议采集 10–20 幅，覆盖画面中心和四周，包含水平、竖直两个方向的倾斜。
一组照片应保持焦距、对焦和分辨率一致。也可以直接读取同尺寸照片。

```bash
./build/sample_calibrate 9 6 25 photos/*.pgm
./build/sample_calibrate 9 6 25 train/*.pgm --validate validation/*.pgm
```

提前留出不同姿态的照片，避免同一照片的副本或相邻帧跨组。样例拒绝两组中完全相同的路径，跳过并列出未检测到完整棋盘的照片。验证组不参与内参和畸变系数拟合。`evaluateCalibration` 用每张验证照片的全部角点求棋盘位姿，再计算同一组角点的重投影误差。这个指标衡量固定相机模型与新视图的吻合程度，不能单独证明三维定位精度。

每个角点的误差为预测与观测像素的欧氏距离。总体 RMS 按全部角点的平方误差求平均后开方。按观测坐标分区，中心为横纵坐标均落在对应尺寸的 [25%, 75%) 内的矩形，其余为边缘。`count == 0` 表示该区无覆盖。方格边长只影响平移尺度，评估使用单位网格。

可运行 `test_calibration` 复现 640×480 合成棋盘实验。10 张用于标定，另 2 张向右偏移用于验证。一次桌面 Release 测得标定 RMS 0.0303 px，验证 RMS 0.0698 px，其中中心 74 点为 0.0453 px，边缘 34 点为 0.1050 px。该实验只覆盖部分边缘。

```cpp
std::vector<std::vector<mycv::Point2f>> views;
for (const auto &image : images) {
    std::vector<mycv::Point2f> corners;
    if (mycv::findChessboardCorners(image, {9, 6}, corners))
        views.push_back(corners);
}
mycv::CalibrationResult result;
if (mycv::calibrateCamera(views, imageSize, {9, 6}, 25, result)) {
    auto corrected = mycv::undistort(images.front(), result.camera);
}
```

- `cornerSubPix` 在灰度图上迭代优化初始点，窗口参数为半宽和半高。棋盘检测接受 U8C1 或 U8C3，按行输出优化后的完整角点。每轴至少 3 个内角点，最多 4096 点。遮挡、强透视、方格过小或背景纹理复杂时可能漏检。
- `calibrateCamera` 采用零倾斜针孔模型，用张正友法初始化内参，逐视图求解位姿，最后通过阻尼最小二乘联合优化内参、五个畸变系数和全部位姿。结果包含 camera、每幅图对应的 rvecs 和 tvecs、像素重投影 RMS。退化或求解失败时返回 false，保留原结果。
- RMS 衡量已采集点的拟合误差。画面边缘覆盖不足时，即使 RMS 很低，高阶径向畸变系数也可能不准。建议用未参与标定的照片检查去畸变后的直线和边缘。

## 相机模型与位姿估计

运行模拟示例，观察三维点投影、带噪声的位姿恢复和重投影均方根误差。

```bash
cmake --build build --target sample_pose
./build/sample_pose
```

`CameraModel` 参数顺序为 `fx, fy, cx, cy, k1, k2, p1, p2, k3`。
焦距和主点以像素为单位，倾斜系数为零。三个径向系数 k1、k2、k3 和两个切向系数 p1、p2 默认均为零。
示例参数为模拟值，实际使用需提供对应设备和分辨率的标定参数。

```cpp
mycv::CameraModel camera{610, 615, 320, 240, -.1, .025, .001, -.002, 0};
mycv::Vec3d r, t;
// object 是 Point3f 列表，image 是同序的原始像素 Point2f 列表。
if (mycv::solvePnP(object, image, camera, r, t)) {
    auto rotation = mycv::rodrigues(r);
    auto projected = mycv::projectPoints(object, r, t, camera);
}
```

- 世界点到相机坐标的变换为 Xc = R Xw + t。旋转向量长度是弧度，平移与三维点使用同一单位。投影时深度不能为零。
- 平面至少 4 对点，以单应矩阵初始化；非平面至少 6 对点，以 DLT 初始化。两者均用阻尼最小二乘优化像素重投影误差。点数不足、退化或求解失败返回 false，保留输出。普通 `solvePnP` 使用全部点，存在误匹配时可用 `solvePnPRansac`。
- `undistortPoints` 用牛顿法返回归一化坐标，不能直接当成原始像素输入上述示例。`undistort` 支持 U8C1、U8C3，保持原尺寸与内参。处理视频时可先调用 `initUndistortMap(camera, size, mapX, mapY)`，然后逐帧复用 `remap`。

### 三维刚体变换

`RigidTransform` 使用右手系和列向量。用目标坐标系在前、源坐标系在后的方式命名变换。例如，`cameraFromBoard` 把标定板上的点变换到相机坐标系，与 `solvePnP` 输出方向一致。所有平移和点必须使用同一长度单位。

```cpp
#include <mycv/calib3d/rigid.hpp>
#include <cmath>

int main() {
    using mycv::RigidTransform;
    auto cameraFromBoard = RigidTransform::fromRodrigues({}, {10, 0, 500});
    auto baseFromCamera = RigidTransform::fromEuler({0, 0, std::acos(-1.0) / 2}, {100, 0, 0});
    auto baseFromBoard = baseFromCamera * cameraFromBoard;
    auto p = baseFromBoard.transformPoint({20, 0, 0}); // (100, 30, 500) mm
    auto back = baseFromBoard.inverse().transformPoint(p);
    return std::abs(back[0] - 20) < 1e-9 ? 0 : 1;
}
```

- `transformDirection` 只旋转方向向量。变换点时用 `transformPoint`。
- `fromEuler` 和 `euler` 按 roll、pitch、yaw 排列，单位为弧度，旋转矩阵为 Rz · Ry · Rx。俯仰角为 ±π/2 时固定 roll 为零。比较姿态时应比较旋转矩阵，因为欧拉角并不唯一。
- `Quaterniond` 按 w、x、y、z 排列。`fromQuaternion` 归一化输入，零四元数无效。`quaternion()` 返回的 q 和 −q 表示同一旋转。
- 可直接传入旋转矩阵和平移向量。矩阵各行的内积与单位阵对应元素之差须在 1e-9 以内，且行列式为正。变换仅存储 12 个 double，组合与求逆使用固定大小的局部变量。

### 让特征点与矫正图像对齐

下例将 640×480 图像矫正到 320×240。焦距减半，主点按像素中心对齐公式 `(c + 0.5) / 2 - 0.5` 换算。若还要裁剪，主点再减去裁剪框左上角的偏移。

```cpp
mycv::CameraModel camera{600, 610, 319.5, 239.5, -0.12, 0.03};
mycv::CameraModel output{300, 305, 159.5, 119.5};
mycv::Mat mapX, mapY;
mycv::initUndistortMap(camera, output, {320, 240}, mapX, mapY);

// 每帧使用同一组输出内参。rawPoints 为原图上的像素坐标。
auto corrected = mycv::remap(frame, mapX, mapY);
auto pixels = mycv::undistortPoints(rawPoints, camera, output);
```

输出相机的畸变系数必须为零。点坐标不会裁剪到图像范围内。用矫正点求位姿时传入 `output`，避免重复去畸变。两张 F32C1 映射表共需 8 字节/输出像素，本例为 600 KiB。内参、畸变系数或输出尺寸改变后需重建映射表。

## 鲁棒位姿估计与三维坐标轴

```bash
cmake --build build --target sample_pose_ransac
./build/sample_pose_ransac
```

示例使用模拟相机，无需标定或接入摄像头。绿色圆点为内点，橙色叉为被剔除的观测，
蓝灰色线框根据估计位姿投影。空格切换误匹配，Q 或 Esc 退出。传入正整数可限制帧数。
无 SDL2 时可运行 `./build/sample_pose_ransac --save pose.ppm` 保存首帧，会覆盖同名文件。

```cpp
std::vector<int> inliers;
mycv::Vec3d r, t;
if (mycv::solvePnPRansac(object, image, camera, r, t, inliers)) {
    mycv::drawFrameAxes(frame, camera, r, t, 50);
}
```

- 平面每轮抽取 4 对点，非平面抽取 6 对。默认最多 500 次，阈值 3 像素，目标置信度 0.99。固定随机种子，按内点数及平方误差选择模型，再用内点重新拟合。返回的下标按原输入顺序排列。求解失败保留输出。
- 仅相机前方且重投影误差不超过阈值的点计为内点。应用中还应根据场景检查内点数量和空间分布，最小点集本身没有排错冗余。
- `drawFrameAxes` 在 U8C3 画面上绘制 X 红、Y 绿、Z 蓝三条轴，轴长与平移单位一致。原点在相机后方时跳过绘制，端点在相机后方时跳过对应轴。

## ORB 多尺度特征

```cpp
auto a = mycv::orb(grayA);
auto b = mycv::orb(grayB);
mycv::BFMatcher matcher(mycv::NORM_HAMMING, true);
auto matches = matcher.match(a.descriptors, b.descriptors);
```

`orb(gray, maxFeatures = 500, scaleFactor = 1.2, levels = 8, fastThreshold = 20)`
接受 U8C1 灰度图。特征上限为 0 时返回空结果，缩放因子须大于 1，层数范围为 1–64，
FAST 阈值范围为 0–255。各层根据实际缩放比例分配点数，跳过距边缘不足 20 像素的点。

1. [FAST-9](../src/imgproc/corners.cpp) 只保留三行分数。第 y 行完成后，用相邻三行判断第 y−1 行的严格局部极大值。单独调用 `fast` 会收集所有通过的点。ORB 在扫描时直接接收每个点。
2. [Harris 排序](../src/features2d/orb.cpp)只在这些点上计算 7×7 窗口。两个梯度分量各保留七行，窗口向下移动时只补齐缺行。水平与垂直梯度的平方和及乘积和用整数累加，因此循环缓存内的物理行顺序不影响分数。
3. 每层用堆保存不超过该层配额的候选。堆顶是其中最弱的点，配额用完后只接受比堆顶更强的点。输出按分数降序，同分按行、列升序。
4. 在半径 15 的圆内计算灰度质心方向，再旋转本项目的 BRIEF 采样点对。描述阶段仍使用当前层的 5×5 均值滤波图。见[峰值与耗时](benchmarks/README.md#orb-逐行选点)。


与 OpenCV 的 ORB 采样模式不同，匹配两侧都应使用本项目的 `orb`。

返回的 `OrbFeatures` 中，`points` 为原图坐标，`angles` 为从向右方向顺时针计量的角度（度），
`octaves` 为实际金字塔层号（原图为 0），与 `descriptors` 每行的 32 字节一一对应。

## 单应矩阵与 RANSAC

```cpp
// a、b 是上面的 ORB 结果。匹配方向决定 H 将图 A 的点投影到图 B。
std::vector<mycv::Point2f> src, dst;
for (auto m : matches) {
    if (m.distance > 48) continue;
    src.push_back(a.points[m.queryIdx]);
    dst.push_back(b.points[m.trainIdx]);
}
mycv::Mat mask;
auto H = mycv::findHomography(src, dst, mycv::RANSAC, 3.0, mask);
if (!H.empty()) {
    auto aligned = mycv::warpPerspective(grayA, H, {grayB.cols, grayB.rows});
}
```

默认方法 0 用全部点做归一化 DLT，通过 SVD 求解。RANSAC 每次抽取四对点，
按目标图上的欧氏重投影误差筛选内点，默认阈值 3 像素，最多 2000 次，目标置信度 0.995。
使用固定随机种子，并尝试用内点重新拟合。输出 H 为 3×3 F64C1，mask 为 N×1 U8C1，
第 i 行为 1 表示接受第 i 对输入点。点数不足四对或无法求解时返回空矩阵，掩码清零。
单应模型适合平面目标或相机绕光心旋转，存在明显视差时无法同时对齐所有深度。

## 双图自动拼接

两张照片需要有纹理清晰的公共区域，适合拍摄平面物体或绕光心旋转相机。第一张图固定，第二张图变换到第一张图的坐标系。

```bash
cmake --build build --target sample_stitch
./build/sample_stitch left.ppm right.ppm panorama.ppm
```

输入须同为 U8C1 灰度图或 U8C3 BGR 图。输出文件会覆盖同名文件，启用 libjpeg 时也可使用 JPEG。

```cpp
auto panorama = mycv::stitch(base, other);
if (!panorama.empty()) mycv::imwrite("panorama.ppm", panorama);
```

- 默认用 ORB 提取特征，通过双向最近邻和 0.8 距离比筛选匹配，再用 RANSAC 估计单应矩阵。至少需要 8 个内点，且内点占比不低于 25%。
- 已知第二张图到第一张图的变换时可用 `stitch(base, other, H)`，H 为 3×3 单通道浮点矩阵。此时跳过自动配准。
- 画布覆盖两图的像素中心，支持负偏移。重叠区按像素到各自图像边缘的距离加权，黑色像素也参与融合。两图均未覆盖的区域填黑。
- 自动配准失败、投影无界或画布超过 6400 万像素时返回空矩阵。重复纹理可能导致误配，明显视差、运动物体或曝光差异可能留下重影或接缝。

## 多尺度 Lucas–Kanade 稀疏光流

```cpp
// prev 和 next 为相邻两帧、同尺寸 U8C1 灰度图。
auto points = mycv::goodFeaturesToTrack(prev, 100, .015, 14);
std::vector<mycv::Point2f> tracked;
std::vector<uint8_t> status;
std::vector<float> error;
mycv::calcOpticalFlowPyrLK(prev, next, points, tracked, status, error);
for (size_t i = 0; i < points.size(); ++i) {
    if (!status[i]) continue;
    auto dx = tracked[i].x - points[i].x;
    auto dy = tracked[i].y - points[i].y;
    // dx 和 dy 是相对上一帧的像素位移。
}
```

- `pyrDown` 使用 5×5 可分离二项式滤波，镜像边界不重复端点，宽高向上取半。支持 U8C1 和 U8C3。
- 只需要下一层灰度图时，使用 `auto small = mycv::pyrDownGray(bgr);` 或在帧循环内调用 `mycv::pyrDownGray(bgr, small, work);`。输入为 U8C3，输出逐像素等价于先 BGR 转灰度再 pyrDown。灰度中间图只保留一行。若后续还需要原尺寸灰度图，继续使用分步调用。
- `buildOpticalFlowPyramid` 的第 0 层共享输入灰度图。默认最高层下标为 3，下一层宽或高不大于窗口时提前停止。
- `calcOpticalFlowPyrLK` 从粗层到细层传递位移，用双线性插值采样，按模板的 Scharr 梯度迭代。默认窗口 21×21，最多迭代 30 次，步长阈值 0.01 像素，最小特征值阈值 0.0001。窗口边长必须为至少 3 的奇数，面积最多 1048576 像素。
- 输出顺序与输入一致，允许原地更新点集。纹理不足或点中心越界时 status 为 0，坐标保留输入值，error 为正无穷。成功时 error 为末帧与模板窗口的灰度平均绝对差。遮挡、重复纹理或大幅光照变化仍可能导致误跟踪。

### 复用光流金字塔

连续处理同尺寸灰度帧时，在循环外创建工作空间和 `LKCache`。以下容量适用于 1280×720、默认窗口和三层降采样。

```cpp
alignas(std::max_align_t) std::byte scratch[25600];
mycv::Workspace work(scratch, sizeof scratch);
mycv::LKCache cache(604800);

// 循环内复用上例的输出向量
mycv::calcOpticalFlowPyrLK(prev, next, points, tracked, status, error, work, cache);
```

每次调用重新计算两帧的降采样结果，可直接改写输入像素或切换帧对。缓存不保留输入引用。每个并发任务各用一套缓存与工作空间，缓存不可复制。未传缓存时，调用结束即释放金字塔。

- `LKCache()` 默认不设额外上限。传入的字节上限只计两帧第 1 层及以上的灰度像素。初次使用或改变尺寸时按需从堆分配。层表、控制块、输出向量和 Workspace 另计。
- 有点待跟踪时先核对预算。超限抛出 `std::bad_alloc` 并保留已有缓存。零预算可用 `maxLevel = 0`。空点集会清空输出并保留缓存。
- `pixelBytes()` 返回当前保留的像素字节数。`release()` 释放像素和层表并保留预算。切换尺寸后按新层级重新使用或分配存储。详见[计算方法和实测](benchmarks/memory.md#双帧金字塔缓存)。

也可将上例的缓存改为 `mycv::LKCache cache(pixels, bytes);`，由调用者提供连续可写的灰度像素区，720p 默认配置需要 604,800 字节。两帧各层紧密排列，超限抛出 `std::bad_alloc`，不会为像素另行申请内存。缓冲区须在缓存使用期间保持有效且独占，与输入帧、输出向量和工作空间分开。输入地址跨度与所用像素区交叠时会拒绝调用。外部模式的 `pixelBytes()` 表示最近一次成功处理非空点集所用的降采样像素字节数。`release()` 清零该数值并保留外部绑定。

### 首次跟踪的存储准备

外部模式的层表由本次调用的局部数组保存。下面的函数适用于两张 1280×720 的 U8C1 图像、默认窗口和层级。示例使用静态存储，限单路串行调用。

```cpp
void track720(const mycv::Mat& prev, const mycv::Mat& next,
              const std::vector<mycv::Point2f>& points,
              std::vector<mycv::Point2f>& tracked,
              std::vector<uint8_t>& status, std::vector<float>& error) {
    static uint8_t pixels[604800];
    alignas(std::max_align_t) static std::byte scratch[25600];
    mycv::Workspace work(scratch, sizeof scratch);
    mycv::LKCache cache(pixels, sizeof pixels);
    mycv::calcOpticalFlowPyrLK(prev, next, points, tracked, status, error, work, cache);
}
```

在初始化阶段对 `tracked`、`status`、`error` 分别调用 `reserve(maxPoints)`，使容量覆盖每帧的点数。预留容量本身可能申请内存。超过点数上限时，普通输出向量仍会扩容。调用者应单独核算输入图像、点集和线程栈。部署前按目标编译器、窗口与实际层数核对[局部层表栈用量](benchmarks/memory.md#光流局部层表)。

## 视频防抖

```bash
cmake --build build --target sample_preview
./build/sample_preview --stabilize
```

模拟夜景包含缓慢横移、快速抖动和旋转，左侧为输入，右侧为防抖结果。末尾加帧数可自动退出。
使用 Linux 摄像头时运行 `./build/sample_preview 0 8`。空格重置轨迹，Q 或 Esc 退出。

```cpp
mycv::VideoStabilizer stabilizer(0.85);
mycv::Mat frame, stable;
while (camera.read(frame)) {
    stabilizer.process(frame, stable);
    mycv::imshow("Before / After", mycv::hconcat(frame, stable));
    if (mycv::waitKey(1) == 27) break;
}
```

- `estimateAffinePartial2D(src, dst, mask)` 通过两点 RANSAC 和内点最小二乘拟合，返回从源到目标的 2×3 F64C1 相似变换及 N×1 U8C1 掩码。默认阈值 3 像素，最多 1000 次，目标置信度 0.99。退化或点数不足时返回空矩阵。
- `estimateGlobalMotion(previous, current)` 接受同尺寸的灰度或 BGR 图。宽至少 640 且高至少 480 时优先在半分辨率层检测 Shi-Tomasi 角点，坐标乘二映回原图。候选少于 8 个或运动拟合失败时回退到原图选点。小图直接在原图选点。双向 LK 仍跟踪到原分辨率，以 2 像素阈值估计主导运动。至少需要 8 个内点，且占筛选后匹配的一半以上（含一半）。
- `process(frame, stable)` 复用同尺寸、同类型的输出，包括 ROI。若要保留旧结果，可用 `stable.clone()` 或返回值接口 `auto result = stabilizer.process(frame)`。原地或交叠写入在重采样时需要输入快照，低内存场景优先使用独立输出。见 [720p 逐帧内存实测](benchmarks/README.md#防抖逐帧内存与三行选点)。
- 双向光流筛选时，按原顺序把有效匹配写回输入点列和正向跟踪点列的前端。相似变换估计在同一次调用内交替使用两份内点表。见[防抖分配次数](benchmarks/README.md#防抖分配次数)。
- 防抖实例复用两帧的灰度与金字塔缓冲区，双向光流共享层数据。输入帧可在调用后改写。重置或分辨率变化会清空旧历史，外部像素绑定继续有效。详见[实测开销](benchmarks/README.md#防抖金字塔复用)。
- `VideoStabilizer` 逐帧处理 U8C1 或 U8C3。每路视频使用独立实例。历史权重范围为 [0,1)，越高抖动抑制越强，平移跟随越慢。默认 0.85。按图像中心平滑位移、旋转角和对数尺度。调用 `correction()` 可获取当前输入到输出的变换。
- 首帧、分辨率变化或运动估计失败时返回原帧副本并清空补偿。切换视频源时调用 `reset()`。画面保持原尺寸，边缘以镜像补齐，较大抖动可能出现重复纹理。大面积运动前景、视差或滚动快门畸变可能降低效果。

### 防抖外部存储

默认实例按需分配像素。需要预先安排存储时，可用 `requiredPixelBytes` 查询两帧灰度图及降采样层的合计容量。与独立 LK 不同，防抖必须跨调用保留原尺寸灰度，调用者可以在返回后改写输入帧。

```cpp
// 适用于 1280×720 的单路串行视频。一次创建，跨帧复用。
struct Stabilize720 {
    std::vector<uint8_t> pixels = std::vector<uint8_t>(
        mycv::VideoStabilizer::requiredPixelBytes({1280, 720}));
    alignas(std::max_align_t) std::byte scratch[25600];
    mycv::VideoStabilizer stabilizer{pixels.data(), pixels.size(), 0.85};

    void process(const mycv::Mat& frame, mycv::Mat& dst) {
        mycv::Workspace work(scratch, sizeof scratch);
        stabilizer.process(frame, dst, work);
    }
};
```

- 初始化时预留 2,448,000 字节像素区和 25,600 字节临时区。可用静态存储或设备专用内存替代示例的向量。像素区须独占、可写、地址稳定，直到实例不再使用它。避免在小线程栈上建立含大数组的对象。
- `process(frame, dst, work)` 只在本次建塔和双向跟踪时使用 work。可在多路串行任务间共享临时区，各路分别保留像素区。两参数版本继续使用实例内部的工作空间，`workspace()` 只报告内部统计。
- 像素区、临时区、输入和输出应分别准备。输入和输出之间可以交叠，但可能产生快照。像素区容量不足抛出 `std::bad_alloc`，在改变历史前失败。固定 Workspace 不足也会抛出该异常，可换用足够的工作空间重试同尺寸帧。
- `reset()` 清除轨迹并保留外部绑定。复制构造和复制赋值产生使用自有存储的独立历史，复制外部像素会申请内存。移动转移绑定。不要在两个同时活动的实例间共用同一像素区。
- 输出、层表、角点候选、跟踪点集、拟合和补偿矩阵仍可分配。设备选型时应计入切镜回退的峰值，详见[外部与默认模式对照](benchmarks/memory.md#防抖外部存储)。

## HighGUI 实时预览

安装 SDL2 开发包后重新配置。Linux 下可运行以下示例，按 Q、Esc 或关闭窗口退出。末尾加帧数（例如 `./build/sample_preview 60`）可自动结束。

```bash
cmake -S . -B build
cmake --build build --target sample_preview
./build/sample_preview
```

按数字键切换模式，0 显示原图，1 为 Shi-Tomasi，2 为 Harris，3 为 FAST-9，4 为 BRIEF 匹配，5 为 ORB 匹配，6 为 ORB + RANSAC，7 为光流轨迹，8 为防抖对比。

- `./build/sample_preview --flow` 使用模拟运动图案，无需摄像头。末尾加帧数可自动退出。
- `./build/sample_preview 0 7` 使用摄像头。黄色点表示当前跟踪位置，蓝色线条显示最近 24 帧的轨迹。空格清空轨迹并重新检测。
- 模式 7 剔除正反向跟踪偏差大于 1 像素或正向灰度误差大于 25 的点。剩余点少于 60 时补充 Shi-Tomasi 角点，最多 100 个。

运行 `./build/sample_preview 0 5` 可直接用 ORB 匹配参考帧和当前帧。空格重设参考帧，橙线连接互为最近邻且汉明距离不超过 48 的点。48 是演示阈值，仍可能误匹配。
运行 `./build/sample_preview 0 6` 只显示通过 RANSAC 的匹配。示例最多采样 250 次，至少有 8 个内点时才绘制匹配和有效的参考帧投影边界（青色）。
也可以用 `./build/sample_preview 0 1` 直接进入 Shi-Tomasi 模式，第一个参数 0 表示不限帧数。

在主线程调用以下接口。显示循环中每帧调用一次 `waitKey` 处理事件。

| 接口 | 行为 |
|---|---|
| `imshow(name, image)` | 显示 U8C1 灰度或 U8C3 BGR，支持 ROI。同名窗口复用，尺寸随图像更新 |
| `waitKey(delay = 0)` | 等待按键并返回 SDL 键码。正值按毫秒超时，非正值持续等待。超时或无窗口返回 -1，关闭最后一个窗口返回 27 |
| `destroyAllWindows()` | 关闭所有 MyOpenCV 窗口，可重复调用 |

未检测到 SDL2 时仍可构建库，此时不构建预览示例，调用 `imshow` 会抛出 `std::runtime_error`。

## 本地视频文件读写

通过 pkg-config 检测 libavformat、libavcodec（主版本至少 59）、libavutil 和 libswscale。
需要开发库，无需安装 ffmpeg 命令行程序。缺少依赖或配置 `-DMYCV_FFMPEG=OFF` 时，
文件读写的 `open` 返回 false，原有 V4L2 摄像头接口仍可使用。

```bash
cmake -S . -B build -DMYCV_FFMPEG=ON
cmake --build build --target sample_video
./build/sample_video input.mp4
./build/sample_video input.mp4 output.avi
./build/sample_video input.mp4 stable.mp4 --stabilize
```

只有播放需要 SDL2。播放时按空格暂停或继续，A/D 后退或前进约一秒，Q 或 Esc 退出。
导出示例拒绝覆盖已有文件。直接调用 `VideoWriter::open` 会覆盖同名文件，请与输入路径分开。

```cpp
mycv::VideoCapture cap("input.mp4");
if (!cap.isOpened() || cap.fps() <= 0) return 1;
mycv::VideoWriter out("result.mkv", cap.fps(), {cap.width(), cap.height()});
if (!out.isOpened()) return 1;
mycv::Mat frame;
while (cap.read(frame)) {
    if (!out.write(frame)) return 1;
}
if (!out.release() || !cap.eof()) return 1;
```

- `read` 按显示顺序输出独立的 U8C3 BGR 帧。失败时清空输出，`eof()` 区分正常读完和解码失败。文件解码格式取决于本机 FFmpeg。
- `width()`、`height()` 返回输出尺寸，`fps()` 返回平均或推测帧率。未知帧率返回 0。`frameCount()` 优先使用容器记录的帧数，未知时返回 0，读到 EOF 后更新为实际帧数。
- `position()` 返回下一帧序号，从 0 开始。`seekFrame(i)` 成功后下次读取第 i 帧，失败时保留原位置。为准确处理变帧率和延迟帧，当前从头解码到目标帧，长视频远距离定位较慢。
- 输出为恒定帧率、单视频轨，不复制音频、字幕或原始时间戳。按平均帧率导出变帧率视频时，局部播放速度可能变化。支持 U8C1 和 U8C3（包括非连续 ROI），每帧须与打开时指定的尺寸相同。显式检查 `release()` 返回值以发现延迟写入错误。

| 输出扩展名 | 编码 | 说明 |
|---|---|---|
| .mp4 | MPEG-4 Part 2 | 有损，YUV 4:2:0，宽高均须为偶数 |
| .avi | MJPEG | 有损，各帧独立压缩 |
| .mkv | FFV1 | 无损，适合保存像素级处理结果 |

## 摄像头采集

Linux 下使用单平面 V4L2 Streaming 设备，优先选择 YUYV（BT.601 有限范围），
启用 libjpeg 时可回退到 MJPEG。其他平台上 `open` 返回 false。

```cpp
mycv::VideoCapture cap(0, 640, 480, 30);
mycv::Mat frame;
while (cap.read(frame)) {
    // frame 是独立的 U8C3 BGR 图像，可在下一次读取后继续使用。
}
```

`open(index, width, height, fps)` 会先关闭旧设备。默认请求 640×480，
fps 默认 0，沿用驱动设置。用 `isOpened()` 检查打开结果，
用 `width()`、`height()`、`fps()` 获取协商值（未知帧率为 0）。
等待约 2 秒超时、坏帧或设备错误时，`read` 清空输出并返回 false。
`release()` 或析构时停止采集。

在已配置的构建目录中编译示例，读取 /dev/video0 的 30 帧并将最后一帧保存到当前目录的 capture.ppm（覆盖同名文件）。

```bash
cmake --build build --target sample_capture
./build/sample_capture
```

## 编译与测试

```bash
cmake -B build -G Ninja
cmake --build build

(cd build && ctest --output-on-failure)
```

- 找不到 OpenCV 时跳过对拍。可用 `-DMYCV_BUILD_COMPARE_TESTS=OFF` 主动关闭。基准仍需要 OpenCV。
- [行内 SIMD](#标量与-simd-行内核) 与行间并行可分别关闭。OpenMP 可用时，灰度转换、缩放和阈值处理在输出达到 524288 像素时最多用四个线程。可用 `-DMYCV_OPENMP=OFF` 关闭。
- `test_pipeline` 检查复用、交叠 ROI、转换、边界与滤波深度。`test_regressions` 覆盖单行单列、非法深度和 JPEG 失败路径。
- `test_mat` 只依赖本库，测 Mat 自身行为
- 安装 OpenCV 后，`test_compare_opencv` 目标构建各模块的独立对拍程序。运行 `ctest --test-dir build -R test_compare_opencv` 执行全部对拍。

[持续集成](../.github/workflows/ci.yml)覆盖完整 Release、关闭手写 SIMD 与 OpenMP 的 Release、最小依赖消毒器三种构建。需要统计 Mat 像素缓冲区时可单独启用以下选项，默认构建不计数。

```bash
cmake -S . -B build/stats -DMYCV_MEMORY_STATS=ON
cmake --build build/stats --target test_memory_stats
ctest --test-dir build/stats -R test_memory_stats -V
```

[统计测试](../tests/test_memory_stats.cpp)检查 ROI 生命周期与输出复用，并报告防抖预热后的分配次数、存活字节和峰值。随后逐帧重置峰值，分列输入、跨帧状态、输出与工作空间。Mat 计数只含 makeBuffer 请求的像素字节，不含临时向量、控制块、分配器开销和外部库。测试末尾单独报告角点候选和网格的向量容量。

启用 `MYCV_MEMORY_STATS` 后，可额外构建 `bench_memory`，测量 Mat、容器和工作空间共同占用的 C++ 动态内存。该程序只在自身进程中替换分配函数，无需 OpenCV。详见[内存报告和复跑命令](benchmarks/memory.md)。

性能基准需要 OpenCV，单独运行。

```bash
cmake -DMYCV_BUILD_BENCH=ON -B build
cmake --build build --target bench
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./build/tests/bench > build/bench.csv
```

可在输出重定向前追加 `--backends`、`--orb`、`--canny`、`--median`、`--fusion`、`--corners` 或 `--stabilizer` 选择专项测试。基准要求显式设置 `OMP_NUM_THREADS=1` 或 `4`。比较不同版本时固定 CPU 亲和性、编译选项和依赖。下文各算子的历史耗时来自早期实验，当前数据以[统一基准报告](benchmarks/README.md)为准。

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

**types.hpp**：像素类型编码 `type = depth + ((cn-1) << 3)`，低 3 位是深度，高位是通道数；常量 `U8C1` / `U8C3` / `S16C1` / `F32C1`。 \
**check.hpp**：`MYCV_ASSERT(cond)` 展开成 `if (!cond) throw std::runtime_error(...)`，消息含表达式原文和文件行号。不用 `assert`，因为 CMake 默认 Release，`NDEBUG` 会把 `assert` 整个编掉。\
**memory.hpp**：`makeBuffer(bytes)` 返回 `shared_ptr<uint8_t>`，用 `operator new(bytes, std::align_val_t{64})` 分配，deleter 必须用同样形式的带对齐的 `operator delete`。不用 `aligned_alloc`，因为它要求 size 是 alignment 的整数倍，而 `create(3,4,U8C1)` 是 12 字节。

## io — PGM/PPM + JPEG 读写

`imread` 按**魔数**分派：`P5`/`P6` 走自己的 Netpbm 解析，`FF D8` 走 libjpeg。
`imwrite` 按**扩展名**分派：`.jpg`/`.jpeg` 走 JPEG，其余写 PGM/PPM。

```cpp
Mat imread(const std::string& path);                        // 失败抛 runtime_error
void imwrite(const std::string& path, const Mat& m, int jpegQuality = 95);
```

- **P6 读进来转成 BGR，写出去转回 RGB**。OpenCV 的颜色约定是 BGR，只有转一下才能和 `cv::cvtColor` 对应上，JPEG 同理
- 格式判断看内容不看扩展名：把 JPEG 改名成 `.pgm` 也能正确读出
- JPEG 编解码链 libjpeg（`find_package(JPEG)`，没装就只支持 PGM/PPM，配置时会打印提示）
- P5/P6 的魔数、宽、高和 `MAXVAL` 之间需要空白分隔。字段间的空白后可写 `#` 行注释。
- 宽、高必须是 `int` 范围内的正十进制数，仅支持 `MAXVAL=255`。`MAXVAL` 后只读取一个空白分隔符（CRLF 算一个），后面的空白或 `#` 按像素读取。
- 读取 P5/P6 时需要可定位的文件。分配图像前检查像素字节数和文件剩余长度。数字溢出、分隔符非法或像素数据不足时抛出 `std::runtime_error`。

测试：往返（写出去再读回来逐像素比）、PIL 交叉验证（`imwrite` 的文件 PIL 能读且像素一致）、cv2 交叉验证、CRLF 头部、ROI 写入（不连续路径）；JPEG 样图解码与 `cv::imread` 逐像素一致。编码测试检查 OpenCV 读回的尺寸和彩色图往返误差。

## imgproc — cvtColor

```cpp
Mat cvtColor(const Mat& src, int code);   // COLOR_BGR2GRAY 或 COLOR_BGR2HSV
```

灰度转换使用 15 位定点系数，和 OpenCV 4.10 的 `color.simd_helpers.hpp` 一致：

```
gray = (b*3735 + g*19235 + r*9798 + 16384) >> 15
```

- 三个系数之和为 `2^15`（32768），因此 B=G=R 时灰度值保持不变。舍入前含偏置的最大值为 8,372,224，32 位整数足够。
- `s[0]` 是 B，配 3735；写成 `s[0]*9798` 红蓝权重对调，出来是张合理但偏色的灰度图

测试：`test_compare_opencv_image` 的文件对拍、640×480 随机图、ROI 输入、五个边界色，**全部零容差**。

### HSV 转换与颜色筛选

输入 BGR 和输出 HSV 均为 U8C3。H 以 2° 为单位，范围 0–179。S 和 V 范围 0–255。灰色像素的 H、S 均为零，若要排除灰色，应设置大于零的饱和度下限。

```cpp
auto hsv = mycv::cvtColor(bgr, mycv::COLOR_BGR2HSV);
auto mask = mycv::inRange(hsv, {35, 90, 50}, {85, 255, 255});

// 只需掩膜时，直接按 H、S、V 各自的最小值和最大值筛选。
mycv::HsvRange range{35, 85, 90, 255, 50, 255};
auto fused = mycv::hsvMask(bgr, range);
auto wrapped = mycv::hsvMask(bgr, {170, 10, 80, 255, 50, 255});
```

- `inRange` 接受 1–4 通道的 8 位无符号图。各通道同时满足闭区间时输出 255，其余为 0。边界须为有限数，非整数下限向上取整，上限向下取整。普通区间下限大于上限时没有匹配。
- `hsvMask` 先检查亮度和饱和度，用整数交叉相乘代替除法。只有 H 允许下限大于上限，示例中对应 [170,179] 与 [0,10] 的并集。S/V 反向或超出范围会抛出异常。
- 可用 `cvtColor(bgr, hsv, code)`、`inRange(hsv, mask, lower, upper)` 和 `hsvMask(bgr, mask, range)` 复用输出。输入输出重叠时会先复制输入。
- `RowStep::hsvMask(range)` 只能作为首级，接收 BGR 行并直接输出单通道掩膜，可以继续串联形态学或连通域分析。它使用通用整数内核。行流水线的后端选择仍只影响灰度和 Sobel 内核。

[颜色筛选示例](../samples/hsv_mask.cpp) 生成种子为 17 的 640×480 随机 BGR 图，预热 5 次后测量 60 次。一次桌面 Release 实测，分步转换和筛选的 P50 为 3.153 ms，直接筛选为 2.188 ms。两者均复用输出。直接筛选省去 921,600 B 的 HSV 图。单级逐行模式单独验证了 480 个输出行，固定工作区峰值为 664 B，不含输入及验证用图像。

```bash
cmake --build build --target sample_hsv_mask
./build/sample_hsv_mask
```

`test_compare_opencv_image` 对 640×480 随机图进行对拍。H 按环形距离比较，H 和 S 的最大差值各为 1，V 一致。量化边界附近直接替换颜色转换实现可能改变掩膜。对同一份 HSV 数据使用样例整数区间时，`inRange` 与 OpenCV 逐像素一致。

### 非均匀光照下的红色分割

[评估程序](../samples/hsv_quality.cpp)默认生成 320×240 的三条水平色带，中间是红色目标，上下分别是低饱和红色干扰和蓝色背景。渐变场景从左到右将各通道乘以 15% 至 100% 的增益，高光场景在渐变上叠加白光并截断至 255。

```bash
cmake --build build --target sample_hsv_quality
./build/sample_hsv_quality
./build/sample_hsv_quality photo.jpg labels.pgm
```

实拍输入配同尺寸 P5 灰度标注，255 为目标，0 为背景，128 不计分。误检率为 FP/(FP+TN)，漏检率为 FN/(FN+TP)，分母为零时省略对应指标。四组均取 H=170 至 10 跨零区间。自适应组从整图宽松范围内分别取 S、V 的第 10 百分位作为下限，不使用标注。

下表每格为像素误检率 / 漏检率，单位为 %。

| 方法（S、V 下限） | 均匀 | 渐变 | 渐变加高光 | 实拍局部 |
|---|---|---|---|---|
| fixed（100、80） | 0 / 0 | 0 / 28.44 | 0 / 42.81 | 2.82 / 0 |
| low-V（100、20） | 0 / 0 | 0 / 0 | 0 / 14.38 | 2.82 / 0 |
| broad（60、20） | 50 / 0 | 50 / 0 | 35.31 / 8.44 | 4.18 / 0 |
| adaptive（从 broad 收紧） | 50 / 0 | 36.56 / 3.75 | 25.31 / 14.06 | 3.97 / 0 |

实拍使用 Matplotlib 样图 `grace_hopper.jpg`（512×600，需 JPEG 支持）。按零起点 (x,y,宽,高) 标注旗帜红条内部 (80,323,40,30)、(100,290,8,33) 为目标，背景取 (380,70,100,180)、(200,154,110,14)、(80,400,100,70)、(40,95,50,50)，其余忽略。仅覆盖 1,464 个目标和 29,040 个背景像素，不能代表整图或设备现场表现。

本组合成暗区只需降低 V 下限。高光还会降低饱和度，放宽 S 虽能减少漏检，也会引入相近背景。整图分位数受干扰色占比影响，不能保证改善两项指标。

### 逐行光照补偿与高光填补

```cpp
mycv::HsvRange red{170, 10, 100, 255, 80, 255};
mycv::HsvLighting light{32, 20, 48};
auto mask = mycv::hsvMask(bgr, red, light);
auto first = mycv::RowStep::hsvMask(red, light);
```

默认关闭补偿。每行从左按 `blockWidth` 划分不重叠的块，尾块按实际长度处理。块内 V 下限取 `max(vFloor, round(vMin × 块内最大V / 255))`，其中 0 ≤ vFloor ≤ vMin。块宽为零时使用原下限。亮点可能抬高同块暗区的阈值。

当 vMax 为 255 时，可填补左右均命中、长度不超过 `maxGlareWidth` 的水平缺口。缺口内每个像素都必须满足 V=255 且 S < sMin。填补可跨块，不改变原图。零长度配置关闭填补。白色间隔也可能被误填，实际使用应按目标尺度限制长度。

上述 320×240 渐变加高光实验的桌面 Release 结果如下。复用输出，预热一次，测量 40 次取第 38 小值。计时只含掩膜计算。单级逐行工作区预算均为 351 B，未计对象、输入和输出，补偿不增加缓存行。

| 方法 | 漏检率 | 误检率 | P95 |
|---|---|---|---|
| 固定范围 | 42.81% | 0% | 0.104 ms |
| 仅分块补偿 | 14.38% | 0% | 0.290 ms |
| 分块补偿并填补高光 | 0% | 0% | 0.371 ms |

高光缺口宽 46 像素，落在示例选用的 48 像素上限内。实拍局部漏检仍为零，误检由 818 增至 819 像素，P95 从 0.799 增至 1.676 ms。

可用 `sample_hsv_quality photo.jpg labels.pgm target.ppm` 提供独立的彩色目标裁剪图。合成实验使用上一场景中间 40 行作为已知目标区域。roi-raw 直接采用 `adaptHsvRange` 输出，roi 将学到的 S、V 下限减半但不低于宽松范围下限，两者均启用分块和填补。渐变场景漏检率从 16.56% 降至 0%，加高光后从 43.44% 降至 16.25%。跨帧分位数仍可能过严，暂保留为实验选项。

## imgproc — 几何变换

```cpp
// 绕图像中心逆时针旋转 20 度，保持原画布大小，超出画布的部分会裁掉。
mycv::Point2f center{(src.cols - 1) * 0.5f, (src.rows - 1) * 0.5f};
auto matrix = mycv::getRotationMatrix2D(center, 20, 1.0);
auto rotated = mycv::warpAffine(src, matrix, {src.cols, src.rows});
```

| 接口 | 输入与结果 |
|---|---|
| `getRotationMatrix2D(center, angle, scale)` | 角度单位为度，返回 2×3 双精度矩阵 |
| `getAffineTransform(src, dst)` | 两组 `Point2f[3]` 对应点，返回 2×3 双精度矩阵 |
| `getPerspectiveTransform(src, dst)` | 两组 `Point2f[4]` 对应点，返回右下角为 1 的 3×3 双精度矩阵 |
| `warpAffine`、`warpPerspective` | 接受单通道浮点矩阵和输出尺寸。默认对正向矩阵求逆，已有逆矩阵时传 `INTER_LINEAR \| WARP_INVERSE_MAP` |
| `remap(src, mapX, mapY)` | 两张等大的 F32C1 坐标表给出每个目标像素对应的源图 x、y，输出尺寸与表相同 |

三个采样接口支持 U8C1 和 U8C3，均可在 src 后传入输出 Mat，支持原地操作和重叠 ROI。
可选最近邻或双线性插值（默认，每轴 32 档），边界可选常量（默认黑色）、复制或 REFLECT_101。
常量边界仅用于这些采样接口。投影分母为零、坐标非有限或绝对值达到 2^52 时使用填充值。
点集求解依赖 LU，遇到零主元抛出异常，近退化点集的结果可能不稳定。

## imgproc — resize

```cpp
Mat resize(const Mat& src, Size dstSize, int interpolation = INTER_LINEAR);
```

双线性插值，权重 11 位定点（`COEF_SCALE = 2048`），累加后 `>> 22`。

- 坐标用半像素中心约定 `(d + 0.5) * scale - 0.5`。写成 `d * scale` 会整体偏移半个像素
- 两个权重必须互补（`w0 = 2048 - w1`）。否则各自独立四舍五入的话和可能是 2047/2049，两个权重之和不是2048了
- 边界 clamp 后要把小数部分清零，否则最后一行会拿最后两个像素重复加权
- 权重和 = `2048*2048`，最大累加 `255*2048*2048 < INT_MAX`，用 `int` 累加不溢出

测试：六种目标尺寸 + 恒等变换 + ROI 输入。恒等和 0.5 倍缩放零差异，其余比例允许差 1。

## imgproc — threshold

```cpp
Mat threshold(const Mat& src, double thresh, double maxval, int type);
```

对 8U 图像的每个通道独立比较。设 x 为输入值，t 为向下取整的阈值，M 为舍入并限制到 0～255 的 `maxval`。等于阈值时走右侧分支。

| 模式 | 用途 | x > t | x ≤ t |
| --- | --- | --- | --- |
| `THRESH_BINARY` | 提取亮区域 | M | 0 |
| `THRESH_BINARY_INV` | 提取暗区域 | 0 | M |
| `THRESH_TRUNC` | 限制最大亮度 | t 饱和到 0～255 | x |
| `THRESH_TOZERO` | 保留亮区域的原始强度 | x | 0 |
| `THRESH_TOZERO_INV` | 保留暗区域的原始强度 | 0 | x |

测试：7 个阈值 × 5 种 type + 6 个 maxval + ROI 输入，**全部零差异**。

## imgproc — 滤波函数选择

| 希望得到的结果 | 函数 | 计算方式 |
| --- | --- | --- |
| 平滑局部波动 | `blur`、`gaussianBlur` | 前者对邻域取均值，后者赋予中心附近更大的权重 |
| 去除孤立亮点和暗点 | `medianBlur` | 逐通道取邻域中值 |
| 观察某一方向的亮度变化 | `sobel`、`scharr` | 使用不同的 3×3 核近似一阶导数，选择 16S 或浮点输出可保留方向符号 |
| 同时获取水平、垂直梯度 | `spatialGradient` | 单次遍历计算两个 16S 梯度分量，见[梯度幅值示例](#数学函数) |
| 观察亮度变化率的变化 | `laplacian` | 计算水平与垂直二阶导数之和 |
| 使用自定义权重 | `filter2D`、`convolve2D`、`sepFilter2D` | 前两者做二维互相关，核不翻转。可分离的核可以用第三个函数沿两个方向依次处理 |

## imgproc — filter：convolve2D

```cpp
Mat convolve2D(const Mat &src, const Mat &kernel, Point anchor = {-1, -1});
```

核用 `Mat(F32C1)` 表达，复用 `create` 的 64 字节对齐。`anchor` 只有 `-1` 表示取核中心。

- 整数舍入用 `std::nearbyint`（银行家舍入）。与OpenCV的处理保持一致
- `sum` 用 `double`：sobel 有负系数，laplace 中心是 -4，结果可能为负，直接转 `uint8_t` 会回绕成亮白
- 边界是 `BORDER_REFLECT_101`（下标 -1 映到 1，`n` 映到 `n-2`）
- 偶数核（2×2）锚点是 `kh/2`，不是 `kh/2-1`。约定错了 2×2 的结果会整体往右下偏一格
- `anchor` 判断必须写 `== -1`。写成 `< 0` 的话 `anchor={-5,0}` 也被当成默认值，后面的范围断言永远不触发（2026.11.20 记录）

测试：九个核（单位/均值/高斯/sobel xy/laplace/1×3/2×2/5×5）在 U8C1 和 U8C3 上全部零差异，加权核比图大（3×5 图 + 5×5 核）。

## imgproc — filter：blur / sobel

```cpp
Mat blur(const Mat &src, Size ksize);
Mat sobel(const Mat &src, int dx, int dy, int ksize = 3, int ddepth = -1,
          BorderType border = BORDER_REFLECT_101);
```

- `blur` 拒绝偶数 ksize。偶数面积时 `sum/area` 会出现精确的 .5，`cv::blur` 利用 `boxFilter`（整数除）和 `filter2D`（浮点乘 + `cvRound`）舍入方向不同
- `sobel` 的核和是 0，**不归一化**。对 8U 输入，正系数之和为 4，梯度范围为 −1020 到 1020。默认 8U 输出把负数截到 0，把超过 255 的值截到 255。用 16S、32F 或 64F 可以保留符号和完整幅值。
- 单通道 3×3 核只计算指定方向，直接写入目标行。输入输出交叠时仍会复制输入。见[单方向 Sobel 实测](benchmarks/README.md#单方向-sobel)。
- `dy=1` 的核是 `[[-1,-2,-1],[0,0,0],[1,2,1]]`（下减上）。取反后梯度角整体偏 180°，画面上看不出来，做 `atan2` 才会错

测试：blur 五种 ksize（含非方形 5×3、3×7）+ sobel 两个方向，U8C1/U8C3 全部零差异；偶数 ksize、零尺寸、`dx+dy!=1`、`ksize!=3` 五种非法输入都抛异常。

### gaussianBlur

```cpp
Mat gaussianBlur(const Mat &src, Size ksize, double sigmaX = 0, double sigmaY = 0);
```

可分离两趟 + 2^8 定点，和 `cv::GaussianBlur` **逐字节一致**。

- 核压成整数（和恒为 256）：水平趟整数累加不舍入（最大 `255*256`），垂直趟后 `(acc + 2^15) >> 16`。`CV_DESCALE` 是 round half up，不是银行家舍入，写成截断会全图偏暗 1
- **定点化不是 `round(k*256)`**，是误差扩散：左半边逐项 `cvRound(k[i]*256 + err)`、误差带到下一项，中心项用 `256 - 2*sum` 补齐。直接 round 在 5×5/7×7/11×11 上差 1~2
- `sigma <= 0` 且 ksize 是 3/5/7/9 时核是**写死的整数比**：3 → 1,2,1 /4；5 → 1,4,6,4,1 /16；7 → 2,7,14,18,14,7,2 /64；9 → 4,13,30,51,60,51,30,13,4 /256。其他尺寸才走 `sigma = 0.15n + 0.35` 的指数公式
- `sigmaY <= 0` 取 `sigmaX`；单行/单列图把那一维的核缩成 1，否则 `reflect101` 在 n=1 上原地打转
- 反射索引按像素算再乘 `cn`，直接按字节反射会让三通道错位

测试：灰度 + 彩色随机图 × ksize{3,5,7,9,11,15} × sigma{0,0.8,1.2,1.5,2.5}、非方形核 5×3 / 7×5、单行/单列、偶数 ksize 与超大 ksize 抛异常，**全部零差异**。速度：640×480 单线程 0.77~9.86 ms，比 OpenCV 慢 9~17 倍（它走 SIMD；方框核的滑动窗口在这里用不上，高斯核不均匀）。

### medianBlur

```cpp
Mat medianBlur(const Mat &src, int ksize);
```

中值是邻域排好序后的中间值。3×3 邻域有八个 10 和一个 200，取中值得到 10，因此适合去除孤立亮点和暗点。逐通道处理，越界时复制最近的端点。核边长 k 必须是 1 到 46339 的奇数，k = 1 直接复制。

- **3×3**　每行三个数排成小、中、大。取三个小数中的最大值、三个中间数的中值、三个大数中的最小值。再取这三个候选的中值。例如三行排好后为 `[1,4,9]`、`[2,3,8]`、`[5,6,7]`，候选是 5、4、7，结果为 5。固定的比较顺序方便编译器同时处理多个字节。
- **5×5 及以上**　滑动直方图只存 256 个计数和 k 个行指针。右移一列时加入 k 个新值、移除 k 个旧值。令 below 为严格小于 med 的个数，调整 med 直到 `below <= k*k/2 < below + hist[med]`。
- [独立排序测试](../tests/test_pipeline.cpp)覆盖窄图、交叠、原地和多通道，另有 [OpenCV 对拍](../tests/compare/filter.cpp)及[耗时和内存实测](benchmarks/README.md#中值滤波)。

### Scharr / Laplacian / spatialGradient

```cpp
Mat scharr(const Mat &src, int dx, int dy);             // 3x3
Mat laplacian(const Mat &src, int ksize = 1);           // ksize 只支持 1 或 3
void spatialGradient(const Mat &src, Mat &dx, Mat &dy); // 输出 S16C1
```

三个小核导数。前两个走 `convolve2D`，`spatialGradient` 单独展开。

- **Scharr 核** `[-3,0,3;-10,0,10;-3,0,3]`（一维 `[3,10,3]` 和 `[-1,0,1]` 的外积），方向精度比 Sobel 高。核和仍是 0、不归一化，8U 输出照样饱和
- **Laplacian 的两个核** 都计算两个方向的二阶导数之和。`ksize=1` 使用上下左右四个邻点，核为 `[0,1,0;1,-4,1;0,1,0]`。`ksize=3` 使用四个对角邻点，核为 `[2,0,2;0,-8,0;2,0,2]`。
- **`spatialGradient` 输出 `S16C1`**：16 位装得下 ±1020，**不饱和**，一次计算两个方向。输出前先 `create(H, W, S16C1)`，不能复用一个 U8 的 dst
- `spatialGradient` 只支持 U8C1（OpenCV 同样如此），多通道抛异常

测试：灰度 + 彩色 × scharr dx/dy、laplacian ksize 1/3 全部零差异；spatialGradient 和 `cv::spatialGradient` 逐元素零差异，另加一条「峰值必须 > 255」的饱和检查；`scharr(1,1)`、`laplacian(5)`、三通道 spatialGradient 都抛异常。速度：640×480 单线程 scharr 2.02 ms、laplacian 2.02 ms、spatialGradient 0.42 ms（核展开省掉了核循环，比走 `convolve2D` 快 5 倍）。

## imgproc — morph：erode / dilate

```cpp
Mat getStructuringElement(int shape, Size ksize);   // MORPH_RECT / MORPH_CROSS
Mat erode(const Mat &src, const Mat &kernel);
Mat dilate(const Mat &src, const Mat &kernel);
```

邻域取最小 / 最大，结果一定是邻域里已经存在的像素值。

- **边界策略**：越界像素直接跳过（`if (sy < 0 || sy >= rows) continue;`），不反射也不填充。等价于 erode 外面填 255、dilate 填 0。沿用 `reflect101` 会让轮廓整体缩一圈
- `erode` 初值 255，`dilate` 初值 0（8 位里的 ±∞）。
- 核里是 0 的位置要跳过，否则十字核退化成矩形核
- `getStructuringElement` 的 `create(ksize.height, ksize.width, U8C1)`：先行后列。
- `MORPH_ELLIPSE` 不是数学椭圆，是整数近似：每行算半宽 `dx = round(c·√((r²-dy²)/r²))`，填中间 `[c-dx, c+dx]`。`round` 要 half-to-even（`nearbyint`），1.732 → 2；用截断会得到瘦一圈的错误结果。`create` 的内存未初始化，椭圆分支要先 `memset` 清零

测试：RECT/CROSS × 3×3/5×5/5×3/4×4 六种核 + ELLIPSE × 3×3/5×5/7×7/5×3/4×4/1×1 六种，erode/dilate 在 U8C1/U8C3 上全部零差异；灰度图验证 erode 不变亮、dilate 不变暗；ROI 输入自洽；未知 shape 抛异常。

## imgproc — draw：line / rectangle / circle / ellipse

```cpp
void line(Mat &img, Point pt1, Point pt2, const Scalar &color, int thickness = 1);
void rectangle(Mat &img, Point pt1, Point pt2, const Scalar &color, int thickness = 1);
void circle(Mat &img, Point center, int radius, const Scalar &color, int thickness = 1);
void ellipse(Mat &img, Point center, Size axes, const Scalar &color, int thickness = 1);
```

绘图支持非空的 **1～4 通道 8U 图像**，超过 4 通道时在修改图像前抛出 `std::runtime_error`。仅绘制图像内的部分。闭合图形用 `thickness = 1` 描边、`-1` 填充。

- `line` 直接计算可见区间内的 Bresenham 像素，粗线使用方形笔刷，`thickness = -1` 按 1 处理。
- `rectangle` ：四条 `line`，四个角画两次无害
- `circle` 内部调 `ellipse`，圆就是 `axes = {r, r}` 的特例，一套光栅化算法
- `ellipse` 的 `axes` 表示正半轴。描边通常使用 Zingl 算法，任一半轴超过 65536 时改为按可见行和列计算边界，边缘像素的取整可能有差异。
- 填充走的是另一条路：浮点扫描线，`dx = rx·√(1-(dy/ry)²)`
- `Scalar` 是 `double`，写进 `U8` 前必须 clamp（`{300,-5,128}` → `255/0/128`）

**circle / ellipse 和 OpenCV 对不上**：OpenCV 用参数化步进，`cv::circle` 在 r=5 时第 2 行是 `###.###`（中间缺一格）。复刻它要读 `drawing.cpp` 的定点算法，投入产出比太低。测试里用弱断言：轴对称、四个轴顶点落在半径上、填充面积在 `π·rx·ry` 的 10% 内。

测试：七条线段 + 矩形描边/填充逐像素对比；圆和椭圆的对称性、顶点、面积、颜色 clamp、越界裁剪。

## imgproc — contours：findContours

```cpp
std::vector<std::vector<Point>> findContours(const Mat &binary);   // 只取外轮廓
Rect boundingRect(const std::vector<Point> &contour);              // 轴对齐外接矩形
double contourArea(const std::vector<Point> &contour);             // 鞋带公式
std::vector<Point> convexHull(std::vector<Point> pts);             // 单调链
RotatedRect minAreaRect(const std::vector<Point> &contour);        // 最小旋转外接矩形
```

- 使用 **Moore 邻域跟踪**：从每个连通域最左上的白像素起步，沿 8 邻域绕一圈
- **起点手动加进轮廓**。`contour` 从第二个点开始推的话，圆的顶点会漏掉一行，外接矩形少 1 像素
- 扫描从"来路"的顺时针下一位开始，不能从来路本身开始，否则原地打转（2026.11.21）
- `boundingRect` 的宽高包含两端，按 `max - min + 1` 计算。宽或高超出 `int` 范围时抛出 `std::runtime_error`。`minAreaRect` 在凸包退化为点或线时也使用这个限制。
- `contourArea` 用鞋带公式，单条边的行列式用 64 位整数计算，使用 `long double` 累加，最终返回 `double` 面积。

测试：实心矩形、两个分离物体、L 形、带孔方环、单像素、三个物体+噪声，共六组。对拍检查轮廓数量和每个外接矩形，并打印最大面积差。

### convexHull / minAreaRect

- `convexHull`  **Andrew 单调链** 算法：按 (x,y) 排序，从左到右扫出下凸包、从右到左扫出上凸包，遇到右转就弹栈。`cross <= 0` 去掉共线点，只用整数叉积、没有浮点误差
- `minAreaRect` 枚举**凸包的每一条边**：最小外接矩形必然有一条边和凸包的某条边共线。用旋转卡壳维护三个支撑点，沿凸包单向推进。已知凸包后耗时 O(h)，h 为凸包顶点数。
- `RotatedRect` 的约定是**自己的**：`width >= height`，`angle` 是长边与 x 轴夹角、落在 `[0,180)`。OpenCV 的 `cv::RotatedRect` 是 `angle ∈ (0,90]` 且宽高方向相反，对比前要先归一化
- **minAreaRect 可能有多解**：三角形沿任一条边扣出的矩形面积相同，正方形和近似圆也一样。所以测试按定义验证（面积一致 + 所有点在框内），不比中心点和角度

测试：轴对齐矩形、旋转 30°、三角形、正方形、16 边形近似圆、随机 200 点。对拍要求面积差小于 1 像素²，输入点最大出界距离小于 0.6 像素。

### 流式连通域分析

`analyzeComponents` 接受 U8C1 图像，默认把非零像素作为前景，按 8 连通返回所有分量，包括接触边界的分量。4 连通只认上下左右，8 连通还包括对角相邻。输入为 ROI 时，坐标和边界均相对 ROI。结果按分量结束顺序输出，同一行结束的分量不保证左右顺序。

```cpp
mycv::ComponentOptions options;
options.connectivity = 4;
options.mode = mycv::ComponentMode::Centroid;
options.minPixels = 20;
options.excludeBorder = true;
auto components = mycv::analyzeComponents(mask, options);
```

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

### 可组合的逐行预处理

`RowPipeline` 以行作为输入和输出单位。可把结果交给自定义行回调，或直接串联下节的 `ComponentStream`。各级保持图像尺寸，回调按行号从 0 开始输出 U8C1。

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

#### 执行计划与内存预算

`planRowPipeline(size, steps)` 可在分配工作区之前查询计划，构造后的 `pipeline.plan()` 返回同一组指标。至少提供一个步骤。构造时生成执行表，`reset()` 和逐行处理复用该表。

| 字段 | 含义 | 上述 640×480 示例 |
|---|---|---:|
| inputRowBytes | 每行读取的字节数 | 1,920 |
| stages | 合并后的执行级数 | 4 |
| delayRows | 邻域算子累计延迟 | 3 |
| bufferedRows | 单通道像素缓存行数 | 7 |
| workspaceBytes | 含执行表和最坏对齐填充的容量上界，随平台而异 | 4,583 B |

相邻二值化折叠为一次比较，包括反转和阈值为 255 的常量输出。高斯、腐蚀或膨胀后紧跟的二值化在写回像素时完成。高斯仍先按原规则舍入，再比较阈值。上例的五个步骤因此只需四级执行。输入不足以覆盖延迟时，第一行结果会在 `finish()` 中输出。

每个邻域算子保留两行历史，通过指针轮换传递当前行。若有 K 个邻域算子，像素缓存为 (2K+1)W 字节。只要含 Sobel，所有 Sobel 级再共享一行 W 字节的独立输出。高斯和形态学按 64 列分块，纵向结果的局部数组最多占 132 B，另计栈空间。步骤表和对齐开销已计入 `workspaceBytes`。如果更换库版本，应重新查询容量。

[两帧串联示例](../samples/row_pipeline.cpp) 在上述预处理和 Centroid 统计下，首个分量在收到第 74 行时输出。桌面 Release 实测预处理和连通域工作区峰值分别为 4,576 B、25,832 B，另用 1,920 B 输入行。两处固定工作区均无堆分配。示例在初始化时用向量预留底层存储。未计对象本身及栈空间。

[预处理基准](../samples/row_pipeline_bench.cpp) 使用种子 100 生成同一幅 BGR 图，预热 10 帧，测量 120 帧的重置、逐行处理、帧尾处理及抽样校验，不含连通域分析。同一次 x86-64 Release 构建中连续运行三轮，标量路径的 P50 为 0.334–0.337 ms，自动选择 AVX2 时为 0.153–0.154 ms。两者的工作区峰值均为 4,576 B，抽样校验和均为 303189900。该五级组合中只有灰度转换使用手写 AVX2。时延随机器负载变化。逐像素正确性由 `test_row_pipeline` 独立验证。

```bash
cmake --build build --target sample_row_pipeline sample_row_pipeline_bench
./build/sample_row_pipeline
./build/sample_row_pipeline_bench
```

#### 后端选择与自定义行算子

`RowPipelineOptions::backend` 默认取 `RowBackend::Auto`。用 `rowBackendAvailable` 查询是否支持 AVX2 或 NEON，显式请求不可用后端会抛出异常。Scalar 绕过手写 SIMD，编译器仍可能自动向量化。通过 `plan().backend` 查询选定后端。选定后端只影响有专用实现的灰度及 Sobel 内核。AVX2 每批处理 16 个像素，NEON 每批 8 个，Sobel 还需左右邻点。NEON 内核已通过[树莓派 5 原生验证](#树莓派-5-原生验证)。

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

### 逐行输入与帧尾处理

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
- 固定阈值不保存原始像素行。半径 r 大于零时，额外保存 W 个 32 位列和、min(H, 2r+1) 行原始像素。窗口覆盖整幅图时可能缓存全部像素。按尺寸和配置调用 `componentStreamWorkspaceBytes`，它包含扫描器状态和对齐余量，整帧接口的容量查询不适用于逐行输入。

[两帧示例](../samples/component_stream.cpp) 只维护一条 640 字节的输入行。桌面 Release，640×480、8 连通、Centroid 模式下的实测如下。工作区峰值不含输入行和回调输出。

| 模式 | 首个分量输出时已收到的行数 | 工作区峰值 | 工作区堆分配 |
|---|---:|---:|---:|
| 固定阈值 | 23 | 25,832 B | 0 |
| 局部半径 16 | 39 | 49,512 B | 0 |

```bash
cmake --build build --target sample_component_stream
./build/sample_component_stream
```

### 逐行几何标记检测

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

### 颜色与几何联合筛选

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

### 颜色标记连续跟踪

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

### 标记视频回放与逐帧评分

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

### 标记质量与遮挡实验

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

### 轮廓筛选与形状描述

[可运行示例](../samples/contour_stats.cpp) 先从二值图提取外轮廓，按面积排除小区域，再简化边界并计算形状描述。

```bash
cmake --build build --target sample_contour_stats
./build/sample_contour_stats
```

1. `analyzeContour(points)` 一次遍历简单闭合轮廓，返回包含端点的整数外接框、连续面积、闭合周长、面积质心与严格凸性。额外空间为 O(1)。零面积时忽略质心。可用 `arcLength(points, false)` 单独计算开放折线长度。
2. `approxPolyDP(points, polygon, epsilon, closed, workspace)` 按点到线段的距离简化，容差与坐标同单位。开放曲线保留两端，闭合曲线保留起点，不重复终点。闭合起点会影响结果，容差过大可能只剩一个点。最坏耗时 O(n²)。`isContourConvex` 对连续共线边返回 false，密集采样的矩形宜先简化再判凸。
3. `pointPolygonTest(points, p)` 按奇偶规则返回内部 +1、边界 0、外部 −1。第三参数为 true 时返回带同样符号的最近边界距离。要求输入非空。
4. `shapeMoments(input, m)` 两遍计算二、三阶归一化中心矩。轮廓按连续多边形积分，U8C1 掩膜按非零像素中心等权累加，空前景或零面积返回 false。两者对小图形的结果存在采样差异。`huMoments(m)` 返回七个 Hu 不变量，镜像时第七项变号。简化可能改变矩，需要原始形状时直接使用原轮廓。

**内存预算**。简化用非递归端点栈。对齐的工作区准备 n 个 `std::size_t`，另为独立输出向量提前 `reserve(n)`。固定工作区不足时抛出 `std::bad_alloc`。统计与形状矩不申请动态临时存储。示例在 64 位桌面上将 260 个轮廓点简化到 4 点，工作区峰值 2080 B，仅统计简化的临时空间。原图、轮廓提取及输出向量另计。

### 直线与椭圆拟合

`fitLine` 和 `fitEllipse` 都接受 `std::vector<Point>` 或 `std::vector<Point2f>`，可直接传入 `findContours` 的单条轮廓或亚像素坐标。以下示例使用两组独立点集。

```cpp
#include <mycv/imgproc/contours.hpp>
#include <iostream>

int main() {
    std::vector<mycv::Point> edge{{2, 1}, {2, 4}, {2, 7}};
    std::vector<mycv::Point2f> ring{{10, 0}, {6, 4}, {0, 5}, {-10, 0}, {0, -5}};
    mycv::Line2d line;
    mycv::RotatedRect ellipse;
    if (!mycv::fitLine(edge, line) || !mycv::fitEllipse(ring, ellipse)) return 1;
    std::cout << line.vx << ' ' << line.vy << '\n'; // 0 1
    std::cout << ellipse.size.width << ' ' << ellipse.size.height << '\n'; // 20 10
}
```

- 直线通过质心 `(x, y)`，单位方向为 `(vx, vy)`。至少需要两个不同点。算法最小化垂直距离平方和，主方向不唯一时失败。
- 椭圆至少需要五个独立约束。算法平移、缩放点集后固定二次项矩阵的迹，用逐行 QR 分解最小化代数残差。宽、高是长短轴的全长，角度沿用 `minAreaRect` 的约定。近圆时长轴角度不稳定。拟合成功不代表轮廓一定是椭圆，短弧和离群点会影响结果。
- 点数不足、退化或非椭圆解返回 `false` 并保留原输出。非有限坐标抛出异常。两种拟合耗时均为 O(n)，额外空间为 O(1)，椭圆消元使用 5×6 个 double 的工作数组。
- `test_fitting` 在 60 个角度下分别验证五点拟合和加入 ±0.25 px 均匀噪声的 200 点拟合，并覆盖二值图轮廓、竖直线和退化输入。

## imgproc — edge：canny

```cpp
Mat canny(const Mat &src, double low, double high, bool L2gradient = false);
```

Sobel → 幅值 → 非极大值抑制 → 双阈值滞后，四步。src 必须是 `U8C1`。
- **边界是 `BORDER_REPLICATE`**，和 `convolve2D` 默认的 `REFLECT_101` 相反。噪声图上两种边界有 994/60000 个像素幅值不同
- 方向分档用定点：`gya = |gy| << 15`、`TG22 = 13573`（tan22.5°·2¹⁵）。`gya < |gx|·TG22` 走水平、`gya > |gx|·(TG22+65536)` 走垂直、其余走对角
- **破平方式不对称**：水平/垂直是 `m > 前一个 && m >= 后一个`，对角是两个严格 `>`。全写成 `>` 边会被劈成两半（200×300 噪声图上错 1913 像素）
- `L2gradient = true` 时幅值用 `gx²+gy²`，阈值先 `min(32767, t)` 再平方
- 多通道抛异常（OpenCV 取各通道最大梯度），`apertureSize` 只支持 3

### 如何连接弱边

非极大值抑制后，标记图中 0 表示背景，1 表示弱候选，2 表示强边。只在两类边同时出现时才做连接。

1. 扫描弱候选，找到紧邻强边的像素。任何连接到强边的弱连通分量都至少有一个这样的入口。
2. 从入口开始做八邻域深度优先搜索。进入弱邻居时，把行进方向 0–7 加 3 存入该点。这样既能找到父节点，又能防止重复进入。
3. 找不到新的弱邻居时，将当前点确认为边，沿原方向退回父节点。回到入口并遍历完所有邻居后继续扫描。最终只将标记为 2 的像素输出为 255。

每个像素最多有八个邻居，时间复杂度为 O(宽 × 高)。路径存储复用标记图，无递归和独立栈。所有输入读取都在写输出前完成，因此原地及交叠视图无需输入快照。见[内存与耗时对照](benchmarks/README.md#canny-八邻域连接)。

## 和 OpenCV 的差异

下表列出 [OpenCV 对拍测试](../tests/compare) 的通过条件。像素误差取所有通道的最大绝对差。零容差仅适用于已测输入和参数组合。

| 功能 | MyOpenCV 支持范围 | 对拍通过条件 |
|---|---|---|
| `cvtColor`、`threshold` | BGR 转灰度、五种固定阈值模式 | 像素误差为 0 |
| `warpAffine`、`warpPerspective`、`remap` | 两种插值、三种边界模式 | 对拍样例最大绝对误差 ≤ 1 |
| `resize` | 仅双线性插值 | 缩放误差 ≤ 1，原尺寸误差为 0 |
| `filter2D`、`convolve2D` | 8U 输入、F32C1 核，按互相关计算。ROI 使用自身边界 | 通过 `convolve2D` 与 `cv::filter2D` 对拍，8U 输出误差为 0 |
| `sepFilter2D` | 两个 F32C1 一维核 | 使用 Sobel 水平求导核与 `cv::Sobel` 对拍，16S、32F、64F 输出误差为 0 |
| `blur`、`gaussianBlur`、`medianBlur` | 8U 输入，核尺寸为正奇数。高斯核另有尺寸上限 | 像素误差为 0 |
| `sobel`、`scharr`、`laplacian` | Sobel 和 Scharr 仅支持 3×3 一阶导，Laplacian 支持核尺寸 1 和 3 | 8U、16S、32F、64F 已测组合误差为 0 |
| `spatialGradient` | 单通道 8U 输入，输出两个 16S 梯度分量 | 两个方向误差均为 0 |
| `canny` | 单通道 8U 输入，固定 3×3 Sobel，支持 L1 和 L2 | 边缘图误差为 0 |
| `erode`、`dilate` | 8U 输入，跳过越界像素 | 像素误差为 0 |
| `line`、`rectangle` | 已测线段和矩形 | 像素误差为 0 |
| `circle`、`ellipse` | 光栅化结果可能不同 | 检查对称性、顶点和填充面积，未逐像素对拍 |
| `findContours`、`boundingRect`、`contourArea` | 只提取外轮廓，点序可能不同 | 轮廓数量和外接矩形须一致。面积差仅打印，不影响测试结果 |
| `convexHull` | 去除共线中间点 | 仅比较凸包点数 |
| `minAreaRect` | 长边为宽，角度范围为 [0°, 180°)。最小矩形可能有多解 | 面积差 < 1 像素²，输入点最大出界距离 < 0.6 像素 |
| PGM / PPM | 仅支持 8 位二进制 P5、P6 | 彩色 PPM 样图解码误差为 0 |
| JPEG 解码 | 需启用 libjpeg | 彩色和灰度样图解码误差为 0 |
| JPEG 编码 | 质量参数为 95 的测试样图 | OpenCV 可读回且尺寸一致，彩色图往返误差 < 40。未比较文件哈希 |

[流水线测试](../tests/test_pipeline.cpp) 另行检查 `convertTo`、`saturate_cast`、`copyMakeBorder`、输出复用与重叠 ROI。这些检查不依赖 OpenCV。

## 约束

- `Mat::convertTo` 支持 8U、8S、16U、16S、32S、32F、64F，转换时保留通道数。各图像算子支持的输入深度见上表。
- 图像读写支持 PGM、PPM 和可选的 JPEG，暂不支持 PNG。
- `MYCV_ASSERT` 检查失败抛出 `std::runtime_error`。不支持的转换或滤波输出深度会抛出 `std::invalid_argument`。
- 尚未验证超过 4K 的图像。

## 双视图对极几何

已知第二台相机相对于第一台的变换 `X2 = R X1 + t` 时，可以用对极线检查匹配点。下面两台相机光轴平行，第二台相机中心在第一台右侧 0.2 个单位，因此平移向量的 x 分量为负。

```cpp
#include <mycv/mycv.hpp>

void checkMatch() {
    using namespace mycv;
    CameraModel k{500, 500, 320, 240};
    auto f = fundamentalFromPose(k, k, rodrigues({}), {-.2, 0, 0});
    Vec3d line;
    if (epipolarLine(f, {320, 240}, EpipolarView::First, line)) {
        double error = pointLineDistance({295, 241}, line); // 1 像素
        (void)error;
    }
}
```

第一幅图的点生成第二幅图的直线 `F x1`，反向使用 `EpipolarView::Second` 计算 `Fᵀ x2`。输入须为无畸变像素坐标。可用三参数 `undistortPoints` 将各自的原始观测转换为矫正像素，并使用对应的矫正内参。纯旋转时没有唯一对极线，函数返回 false。点线距离只衡量垂直于直线的偏差，沿线错配也可能得到零距离。

### 从匹配点估计 F 和 E

两组点须按下标一一对应，长度相同且至少有 8 对。已去畸变的像素点可直接传给 `estimateFundamental`。如果已知内参和畸变系数，可将原始像素分别交给 `undistortPoints`，再用返回的归一化相机坐标估计 E。

```cpp
#include <mycv/mycv.hpp>

bool estimatePair(const std::vector<mycv::Point2f> &p, const std::vector<mycv::Point2f> &q,
                  const mycv::CameraModel &a, const mycv::CameraModel &b, mycv::Matx33d &e) {
    return mycv::estimateEssential(mycv::undistortPoints(p, a), mycv::undistortPoints(q, b), e);
}
```

算法分别平移和缩放两组点，使质心位于原点、平均半径为 √2。求解齐次方程后，F 在该坐标系下约束为秩 2，再还原像素坐标。E 先还原到相机坐标，再将两个非零奇异值设为相等。输出矩阵的 Frobenius 范数为 1，整体符号不影响几何关系。

`sampsonDistance(p, q, f)` 返回平方误差。用 F 和像素点计算时，对所有点对的结果取平均再开方即可得到像素单位的均方根误差。用 E 时须配合归一化相机坐标，结果不能直接套用像素阈值。

点数不足或检测到秩亏时返回 false，输出保持原值。纯旋转、平面场景和小基线可能导致解不唯一或不稳定，噪声可能掩盖退化。八点法使用全部输入，须事先筛除错误匹配。

### 从本质矩阵得到相对位姿候选

将上一步的 E 传给 `decomposeEssential`。返回的四组候选都满足同一组对极约束，数组顺序不代表可信度。

```cpp
std::array<mycv::RelativePose, 4> poses;
if (mycv::decomposeEssential(e, poses)) {
    // poses[0] 和 poses[1] 共用一个旋转，poses[2] 和 poses[3] 共用另一个。
    // 每对的平移方向相反。
}
```

约定为 `X2 = R X1 + t`。每个候选的 `translation` 是单位向量。若已知基线长度 B，使用 `B * t` 与真实深度比较。第二台相机中心在第一台相机坐标系中的位置为 `-B Rᵀ t`。

函数要求前两个奇异值之差和第三个奇异值均不超过最大奇异值的 10⁻⁶。纯旋转时 E 为零，平移方向不可观，函数返回 false 并保留输出。仅凭带噪声的 E 无法可靠识别纯旋转。没有已知深度时，还需三角测量来检验点在两台相机前方的比例。

### 自动选择位姿与三角测量

下面的 u、v 是同序的归一化相机坐标，E 由同一对视图估计。示例仅保留两个相机前方的点。

```cpp
mycv::RelativePose pose;
std::vector<mycv::Vec3d> cloud;
if (mycv::recoverPose(e, u, v, pose)) {
    for (size_t i = 0; i < u.size(); ++i) {
        mycv::TriangulatedPoint p;
        if (mycv::triangulatePoint(u[i], v[i], pose, p) &&
            p.position[2] > 0 && p.secondDepth > 0)
            cloud.push_back(p.position);
    }
}
```

三角测量取两条观测直线上最近点的中点。返回的三维点位于第一相机坐标系，第二相机深度为 `secondDepth`。自动恢复的平移长度为 1，若实际基线为 B 米，三维坐标和深度都乘以 B 即可换算成米。

`parallax` 是观测射线夹角，单位为弧度。两个接口的末尾参数 `minParallax` 默认为 0.0001 弧度，夹角与 0 或 π 的差不超过该值时跳过该点。低视差会放大深度误差，可按观测噪声提高阈值。仅当唯一一组位姿有超过全部输入一半的点在双侧深度为正时，位姿恢复才成功。跳过的点仍计入分母。正深度检查无法排除所有错配，实际数据还应检查双侧重投影误差。

## 双目块匹配

输入两张已水平校正、主点相同、尺寸一致的 U8C1 灰度图。右相机位于左相机右侧。下例使用 160 像素焦距、0.2 米基线、最大视差 16 像素和 5×5 窗口。

```cpp
auto maps = mycv::stereoBlockMatch(left, right, 160, 0.2, 16, 5);
if (maps.status.ptr(y)[x] == uint8_t(mycv::StereoStatus::Valid)) {
    float meters = maps.depth.at<float>(y, x);
    // 深度 Z = fx * baseline / disparity
}
```

窗口边长须为不小于 3 的奇数，最大视差为正且不超过图宽减窗口边长。算法在同一行搜索从 0 到最大视差的整数偏移，最小化窗口内灰度绝对差之和。每个视差保留一行列和，左右方向共用代价。输出与左图同尺寸。

- `Valid` 表示左右唯一最佳匹配一致且视差为正。视差和深度均为 F32C1。
- `PossibleOcclusion` 表示右图同一像素更支持较大视差，左图背景可能被较近的物体遮挡。
- `Invalid` 包含窗口越界、最低代价并列、其余不一致匹配和未通过检查的零视差。两类无效输出的视差与深度均填 0。

[合成测试](../tests/test_stereo.cpp) 使用深度 2 米和 8 米的随机纹理平面。无噪声及右图灰度加入 ±4 扰动时，每组 7,920 个窗口完全可见的像素都得到正确视差，最大深度误差为 0，独立上下搜索一行测得平均绝对垂直残差为 0 像素。每组 720 个遮挡像素中有 710 个未输出深度，其中分别有 421 和 424 个标为疑似遮挡。其余 10 个误匹配通过了一致性检查。该结果仅覆盖合成整数视差，真实图像中还需注意弱纹理、重复纹理、曝光差异及深度边界。

## 相机与陀螺仪姿态融合

[离线回放接口](../include/mycv/video/attitude.hpp)使用秒为单位的严格递增时间戳。陀螺仪给出 IMU 本体系角速度（rad/s）。视觉观测用标量在前的单位四元数表示 IMU 本体系到世界系的旋转。若 PnP 给出世界到相机的旋转，先求逆，再右乘 IMU 到相机的安装旋转。两个传感器使用相同的轴向与旋转约定。

```cpp
// gyro 为 std::vector<mycv::GyroSample>，camera 为 std::vector<mycv::AttitudeSample>
auto offset = mycv::estimateTimeOffset(gyro, camera, .001, 50);
if (offset) {
    auto path = mycv::fuseAttitude(gyro, camera, *offset, .25);
}
```

- IMU 时间等于相机时间加偏移量。示例在 ±50 ms 内按 1 ms 网格搜索，需要陀螺仪覆盖全部候选时间，至少两个视觉观测。对每个相邻视觉区间，从前一观测积分到下一时刻，将旋转残差向量除以区间时长，比较各区间的平均平方误差。最优两项差不超过 1e-14 时返回空。静止或恒定角速度通常无法确定偏移。网格边界命中时应检查搜索范围。
- 融合以首个对齐的视觉姿态初始化，输出该时刻及其后每个 IMU 采样点。用线性插值的中点角速度在本体系积分。视觉观测落在采样点之间时拆分积分区间，按增益应用从预测到观测的相对旋转。增益 0 仅积分，1 完全采用视觉观测。最后一次观测之后继续积分至陀螺仪序列结束。
- 上述简化接口只补偿固定时差。视觉姿态和安装外参由调用方提供。需要估计时钟漂移和零偏时可使用下文的联合标定。

### 合成姿态回放

```bash
cmake --build build --target sample_attitude
build/sample_attitude
```

[样例](../samples/attitude.cpp)生成 10 秒俯仰和偏航组合运动，陀螺仪 200 Hz，z 轴零偏 0.01 rad/s。相机 20 Hz，采样时刻与陀螺仪相差 2 ms，时间戳另设 17 ms 固定偏移。第 4 至 5 秒缺失视觉观测，其余视觉姿态无噪声。搜索得到 17 ms。对三种方法在 0.105 至 10 秒的相同 IMU 采样点上计算相对真值的旋转角误差。

| 方法 | 均方根误差 | 峰值 | 末帧误差 |
|---|---:|---:|---:|
| 真值初始时刻，纯积分 | 3.2025° | 5.5467° | 5.5467° |
| 未对齐，增益 0.25 | 1.3103° | 2.0721° | 1.1188° |
| 估计时差后，增益 0.25 | 0.1770° | 0.6771° | 0.1704° |

### 时钟漂移与陀螺仪零偏联合标定

```cpp
// calibrationFrames 与 subsequentFrames 共用相机时钟，不要在分段后重新归零。
auto c = mycv::calibrateAttitude(gyro, calibrationFrames);
if (c) {
    auto path = mycv::fuseAttitude(gyro, subsequentFrames, *c, 0.25, 0.15);
}
```

对相机时刻 t，`c->imuTime(t)` 返回 `t + offset + (t - reference) * drift`。reference 是标定段首帧时间，offset 单位为秒，drift 乘以一百万得到 ppm。积分前从各轴读数减去 bias（rad/s）。

标定需要至少四个视觉观测、随时间变化的角速度，以及两端留有余量的陀螺仪序列。可用第三个参数传入初始时差，默认零。算法用相邻视觉区间的旋转误差除以时长，按 0.1 rad/s 的 Cauchy 尺度降低异常区间权重，通过数值雅可比迭代估计五个参数。法方程退化、试探时刻超出覆盖范围或 20 次迭代未收敛时返回空。局部拟合可能受初值和周期性运动影响。

融合同样依赖可信的首帧姿态。后续视觉观测偏离预测超过最后一个参数指定的角度（弧度）时，跳过该次修正。阈值过严或长时间缺少视觉观测可能导致正常观测也被拒绝。

`sample_attitude` 的第二组回放持续 60 秒。相机时间戳小于 40 秒的观测用于标定，之后的观测独立初始化融合，统一从 IMU 时间 40.2 秒起评分。视觉旋转向量各轴叠加标准差 0.001 rad 的高斯噪声，每 37 帧安排一次 0.6 rad 的异常扰动，50 至 52 秒无视觉观测。陀螺仪只加入恒定零偏。

| 参数 | 设定值 | 本机估计值 |
|---|---:|---:|
| 首帧时差 | 17 ms | 17.033 ms |
| 时钟漂移 | 300 ppm | 294.81 ppm |
| 三轴零偏 (rad/s) | (0.006, −0.004, 0.010) | (0.005742, −0.004289, 0.009527) |

各组均使用上述估计的首帧时差，视觉增益为 0.25。筛选组的角度阈值为 0.15 rad。

| 逐步加入的修正 | 均方根误差 | 峰值 | 末帧误差 |
|---|---:|---:|---:|
| 仅固定时差 | 2.2785° | 9.1954° | 1.7609° |
| 加入异常观测筛选 | 1.2026° | 1.9500° | 1.7604° |
| 再补偿线性时钟漂移 | 0.3231° | 1.4582° | 0.2312° |
| 再扣除三轴零偏 | 0.0416° | 0.0888° | 0.0376° |

### 时间戳抖动与长时间视觉中断

当中断期间累积的姿态误差超过异常筛选阈值时，正常视觉观测也会被拒绝。可以显式启用多帧确认。

```cpp
mycv::AttitudeRecovery recovery{1.0, 3, 0.03};
auto path = mycv::fuseAttitude(gyro, camera, calibration, 0.25, 0.15, recovery);
```

相邻视觉观测在 IMU 时钟上的间隔达到 1 秒后，若偏差仍在 0.15 rad 内，照常按增益修正。若超限，计算世界系修正旋转 `R观测 × R预测ᵀ`。连续 3 帧相对于该组首帧修正的夹角均不超过 0.03 rad 时，直接采用最后一帧视觉姿态，再恢复正常融合。修正不一致时从当前帧重新计数。再次中断会清除累计次数。增益为 0 时始终只积分。省略 recovery 参数时保留原有筛选行为。

直接对齐会造成姿态跳变。连续多帧一致的错误视觉定位仍可能被采纳，使用前需验证视觉定位的可靠性。该机制不估计中断期间的时变零偏。

运行 `sample_attitude` 的第三组实验。40 秒合成轨迹采用 200 Hz 陀螺仪和 20 Hz 相机。对相机第 i 帧的时间戳叠加 `0.003 sin(1.7 i)` 秒扰动，z 轴陀螺仪零偏随时间增长为 `0.001 t` rad/s。中断组去掉 [10, 30) 秒的视觉观测，并在返回首帧加入 0.6 rad 滚转异常。所有组在相同的 30–40 秒 IMU 采样点上评分，包含恢复前的误差。

| 条件 | 均方根误差 | 峰值 | 末帧误差 |
|---|---:|---:|---:|
| 无扰动 | 0.0003° | 0.0004° | 0.0004° |
| 仅时间戳抖动 | 0.0361° | 0.0691° | 0.0288° |
| 仅时变零偏 | 0.3467° | 0.4542° | 0.4542° |
| 两种扰动 | 0.3526° | 0.5177° | 0.4262° |
| 两种扰动及中断，原有筛选 | 32.3533° | 42.1231° | 42.1231° |
| 两种扰动及中断，多帧确认 | 2.8411° | 22.7798° | 0.4262° |

原有筛选在回放结束时仍未恢复。启用多帧确认后，从返回首帧的时间戳起，0.647 秒后确认连续 100 个 IMU 采样点误差低于 1°，其中包含 0.495 秒的连续采样跨度。该结果来自单一合成轨迹，尚未用实机温漂、时间戳与安装误差验证。

### 在线陀螺仪零偏跟踪

[GyroBiasTracker](../include/mycv/video/attitude.hpp) 用两个相邻视觉姿态之间的相对旋转作为参考。它从本体系角速度中扣除当前零偏并累积旋转，用视觉与积分的旋转差除以区间长度，近似估计剩余零偏。时间常数默认 1 秒，指数平滑权重为 `1 − exp(−dt / timeConstant)`。相对初始零偏的修正模长最多为 0.1 rad/s。

实时接入时，先用 `observe()` 提交可信的初始姿态。每个 IMU 区间调用 `integrate(meanRate, dt)`，传入未扣除零偏的平均角速度和秒数。区间经过相机时刻时先拆分，在对应时刻提交通过筛选的姿态。观测被拒绝时调用 `interrupt()` 丢弃该区间。用 `bias()` 读取当前三轴估计。跟踪器只保存当前状态，不需要未来样本。

批量回放可以直接启用在线跟踪。旧的 `fuseAttitude` 接口继续使用固定零偏。

```cpp
mycv::AttitudeRecovery recovery{1, 3, .03, .4};
mycv::GyroBiasOptions options;
auto result = mycv::fuseAdaptiveAttitude(gyro, camera, calibration, .25, .15, recovery, options);
// result.path 为姿态序列，result.bias 为末帧三轴零偏（rad/s）。
```

回放从标定零偏开始。默认区间超过 0.25 秒、区间角速度残差超过 0.5 rad/s 时跳过更新。视觉中断、异常拒绝及多帧重新对齐期间保留估计，恢复后重新建立参考。视觉增益为零时保持纯积分。短区间内时间戳抖动会放大角速度误差，快速旋转时相对旋转的线性近似精度也会下降。

下表复用上节 40 秒实验，统计最后 10 秒。中断组两种方法均启用相同的多帧恢复设置，未额外限制重置角度。

| 场景 | 固定零偏 RMS | 在线零偏 RMS | 在线末帧姿态误差 | 末帧 z 轴零偏估计 |
|---|---:|---:|---:|---:|
| 时变零偏 | 0.3467° | 0.0102° | 0.0114° | 0.038941 rad/s |
| 加入时间戳抖动 | 0.3526° | 0.0411° | 0.0211° | 0.043849 rad/s |
| 再加入 20 秒视觉中断和首帧异常 | 2.8411° | 1.5553° | 0.0211° | 0.043848 rad/s |

末帧 z 轴零偏真值为 0.040 rad/s。抖动下估计偏高。在线方法在视觉中断期间无法观测新增零偏，中断组恢复前的峰值误差仍达 12.5736°。

### 连续错误视觉定位

`AttitudeRecovery` 第四个参数 `maxRealignment` 限制多帧重新对齐的旋转角度，默认 π rad。超过上限会清除连续确认计数，不影响常规增益修正。

`sample_attitude` 最后一组以 0.5 rad/s 匀速偏航，视觉中断 2 秒后连续 10 帧引入同一个世界系 0.6 rad 滚转错误。默认设置误采纳了一致的错误定位，末帧误差 34.3775°。将上限设为 0.4 rad 后该组末帧误差为 0°。上限内的一致错误仍可能被采纳，过低的上限也会阻止真实大漂移后的恢复。该实验没有验证实机视觉定位的可靠性。

### 相机与 IMU 安装旋转误差

PnP 输出世界到相机的位姿。若已知 IMU 到相机的安装变换，用以下接口生成融合所需的视觉观测。它只取旋转，保留原始相机时间戳。时间对齐由后续标定和融合处理。

```cpp
auto worldToCamera = mycv::RigidTransform::fromRodrigues(rvec, tvec);
auto observation = mycv::imuAttitudeFromCamera(cameraSeconds, worldToCamera, imuToCamera);
```

记 R_AB 为 B 到 A 的旋转，W、C、I 分别代表世界、相机、IMU。观测按 `R_WI = R_CWᵀ R_CI` 计算。若手头是相机到 IMU 的外参，先调用 `inverse()`。接口需要已知安装旋转，不会从输入位姿自动估计外参。

[姿态回放样例](../samples/attitude.cpp)最后一组使用固定安装欧拉角 (0.2, −0.3, 0.4) rad 生成相机位姿。每次仅在所用安装旋转右侧乘以绕 IMU 单轴的正向误差旋转。所有组使用相同的 60 秒轨迹、17 ms 时差、300 ppm 时钟漂移和初始零偏 (0.006, −0.004, 0.010) rad/s。40 秒后 z 轴零偏每秒增加 0.002 rad/s，真实时间 [45, 55) 秒无视觉观测。不加视觉噪声。

相机时间小于 40 秒的观测用于标定，其余用于回放。known 直接使用真实时钟和初始零偏，fitted 使用估计值。两组均用固定零偏融合，增益 0.25，异常阈值 0.15 rad，启用默认多帧恢复。中断前 RMS 统计 IMU 时间 [40.2, 45) 秒。下表时差和漂移误差为估计值减真值，零偏误差为三轴差向量的模长。

| 安装误差 | 时差误差 (ms) | 漂移误差 (ppm) | 零偏误差 (rad/s) | 中断前 RMS，known / fitted | 末帧误差，fitted |
|---|---:|---:|---:|---:|---:|
| 无 | −0.0004 | +0.02 | <0.000001 | 0.0563° / 0.0563° | 0.7126° |
| X 0.5° | +0.0887 | −1.79 | 0.000090 | 0.4913° / 0.4914° | 0.8813° |
| Y 0.5° | +0.0039 | −0.69 | 0.000111 | 0.4922° / 0.4925° | 0.8430° |
| Z 0.5° | +0.0016 | +0.01 | 0.000133 | 0.5479° / 0.5479° | 1.2105° |
| X 2° | +0.3642 | −7.94 | 0.000363 | 1.9528° / 1.9530° | 2.0833° |
| Y 2° | +0.0254 | −2.85 | 0.000412 | 1.9559° / 1.9567° | 2.0278° |
| Z 2° | +0.0081 | −0.04 | 0.000509 | 2.0432° / 2.0432° | 2.7052° |
| X 5° | — | — | — | 4.8801° / 标定失败 | — |
| Y 5° | — | — | — | 4.8877° / 标定失败 | — |
| Z 5° | +0.0200 | −0.01 | 0.001169 | 5.0348° / 5.0348° | 5.6954° |

从视觉重新出现的真实时刻计时，首次连续 100 个 IMU 采样点姿态误差低于 1° 视为达到恢复指标。无安装误差和各轴 0.5° 组均在 0.597 秒达标。2° 和 5° 各组能执行的回放均未达标，输出 stable_s 为 −1。达到该指标不保证后续始终低于 1°。标定失败表示没有可用的拟合参数，未对该组执行 fitted 回放。

本轨迹中安装偏差即使只对时差估计产生微小影响，也可能使姿态长期偏移。轴向差异与运动轨迹有关，不能据此给出通用安装公差。

### 自动估计相机与 IMU 安装旋转

[calibrateMountingRotation](../include/mycv/video/attitude.hpp) 输入陀螺仪样本和按时间递增的相机位姿。每个 `CameraPoseSample` 包含相机时间（秒）和世界到相机的刚体变换，方向与 PnP 一致。所有位姿必须使用同一世界系。只使用旋转，返回的平移为零。

```cpp
// clockAndBias 为已知的 AttitudeCalibration。已同步且已扣除零偏时可省略。
auto fit = mycv::calibrateMountingRotation(gyro, poses, clockAndBias);
if (fit) {
    auto observation = mycv::imuAttitudeFromCamera(
        cameraTime, worldToCamera, fit->imuToCamera);
}
```

已知安装旋转时可以先将视觉姿态转换到 IMU 系，再调用 `calibrateAttitude` 估计时差和零偏。反向使用上面的安装旋转标定时，需要独立给定时钟和零偏参数。两者都未知时，用下文的 `calibrateCameraImu` 直接接收原始 PnP 位姿。

设 X 为 IMU 到相机的旋转。对相邻视觉帧计算 A = R_CW(i) R_CW(i+1)ᵀ，并将对应区间内的陀螺仪积分为 B。由 A = X B Xᵀ 得到旋转向量关系 a = X b。对加权矩阵 Σ w a bᵀ 做 SVD 并校正行列式，得到正旋转。先按两侧转角差加权，再按旋转向量残差更新权重，共求解五次，Cauchy 尺度为 0.01 rad。

- 至少需要三帧，校正后的时间范围必须被陀螺仪覆盖。采样间隔应足够短，避免区间转角达到半周。任一侧转角小于 10⁻⁶ rad 或距 π 不足约 10⁻⁴ rad 的区间跳过。
- 有效区间不足两个，或第二奇异值不超过第一奇异值的 10⁻⁴ 时返回空。此时应补充绕其他轴的旋转。噪声可能掩盖退化，建议用独立轨迹复核。
- `intervals` 为参与求解的区间数。`rmsRadians` 是这些区间上 A 与 X B Xᵀ 的未加权旋转角 RMS，包含被降权的离群区间。它与安装角真值误差是不同指标。

运行 `sample_attitude` 查看 fit 输出。标定采用上节前 40 秒的 798 个相机位姿和已知时钟、初始零偏。另生成 20 秒无噪声滚转和偏航组合运动，保持同一安装旋转，使用同步、无偏的 IMU 数据和估计外参进行融合。下表对比三种标定输入，独立验证轨迹保持不变。

| 标定观测 | 安装角误差 | 区间残差 RMS | 独立轨迹姿态 RMS |
|---|---:|---:|---:|
| 无噪声 | 0.000009° | 0.000090° | 0.000042° |
| 各轴高斯噪声，标准差 0.001 rad | 0.003640° | 0.139373° | 0.003614° |
| 再每 37 帧加入一次 0.6 rad 异常 | 0.017184° | 8.081386° | 0.017084° |

这些结果只覆盖合成数据，没有测量实际安装误差、陀螺仪噪声、滚动快门或时间标定误差的共同影响。

### 相机与 IMU 联合标定

[calibrateCameraImu](../include/mycv/video/attitude.hpp) 使用原始陀螺仪读数和世界到相机的 PnP 位姿，联合估计 IMU 到相机的安装旋转、首帧时差、线性时钟漂移以及三轴恒定零偏。只估计旋转，输出变换的平移置零。

```cpp
// poses 为 std::vector<mycv::CameraPoseSample>，时间单位为秒。
auto fit = mycv::calibrateCameraImu(gyro, poses);
if (fit) {
    std::vector<mycv::AttitudeSample> aligned;
    for (const auto &frame : poses)
        aligned.push_back(mycv::imuAttitudeFromCamera(
            frame.time, frame.worldToCamera, fit->imuToCamera));
    auto path = mycv::fuseAttitude(gyro, aligned, fit->clockAndBias, .25, .15);
}
```

相机时间戳保留原值，融合时应用时钟校正。后续片段沿用原时间轴。若有粗略时差，可通过第三个参数提供，符号为 IMU 时间减相机时间。默认初始时差、漂移和零偏均为零。

用上节的旋转标定得到初值，再以相邻帧旋转误差除以区间时长作为残差，联合优化八个参数。安装旋转采用右乘旋转向量增量，漂移用整段累计时差表示。沿用五参数标定的 Cauchy 权重和数值雅可比。

至少提供四帧，需绕多个轴变速转动，并在两端保留足够的陀螺仪数据。初值或试探时间越界、运动退化、法方程病态、20 次迭代未收敛时返回空。时间戳不递增等非法输入会抛异常。它是局部优化，周期运动和较大的初始时差可能导致错误收敛。

运行 `sample_attitude`，查看 joint 行。沿用上节的 798 个标定姿态和三组噪声条件，不向求解器提供真值参数。独立验证轨迹为 20 秒滚转和偏航组合运动，IMU 时间为 60–80 秒，沿用标定时的真实时差 17 ms、漂移 300 ppm 和恒定零偏 (0.006, −0.004, 0.010) rad/s。用估计结果对齐和融合，在 60.2–80 秒统计旋转角 RMS。时差和漂移误差保留符号，零偏误差为三轴差向量的模长。

| 标定观测 | 安装角误差 | 时差误差 (ms) | 漂移误差 (ppm) | 零偏误差 (rad/s) | 独立轨迹 RMS |
|---|---:|---:|---:|---:|---:|
| 无噪声 | 0.000008° | −0.00041 | +0.020 | 0.0000003 | 0.000085° |
| 视觉高斯噪声 | 0.007750° | −0.03425 | −1.717 | 0.0003143 | 0.008718° |
| 再加入离群观测 | 0.017576° | −0.05851 | −3.838 | 0.0003379 | 0.020693° |

独立验证段没有额外叠加随机噪声。上述数字反映标定误差在该合成轨迹上的影响，实机时间戳抖动、温漂和观测噪声仍需另测。

### 大时差搜索与周期运动歧义

初始时差未知或从零开始的局部求解未收敛时，可调用 [searchCameraImu](../include/mycv/video/attitude.hpp)。输入与 `calibrateCameraImu` 相同，仍需多轴变速运动。

```cpp
mycv::CameraImuSearchOptions options;
options.center = 0;           // IMU 时间减相机时间，秒
options.stepSeconds = 0.02;
options.steps = 75;           // 中心两侧各 75 步
auto result = mycv::searchCameraImu(gyro, poses, options);
if (result.status == mycv::CameraImuSearchStatus::Success) {
    auto calibration = *result.fit;
    // 使用 calibration.imuToCamera 和 calibration.clockAndBias
}
```

默认网格为 ±1.5 秒，共 151 个点。每个点都要求陀螺仪覆盖整段相机观测，缺少覆盖的点跳过。粗搜索比较相邻帧旋转角与陀螺仪积分转角，无需预先知道安装旋转。对得分最好的至多 8 个局部极小值分别执行八参数联合标定，按完整三轴角速度残差的平均 Cauchy 代价排序。

- `Success` 表示在精化成功的候选中未发现相近的竞争解。搜索范围、网格间距和候选数量有限，不能保证全局唯一。
- `Ambiguous` 表示至少有一个候选与最佳时差相隔不小于一个网格步长，代价不超过最佳代价的 1.05 倍加 1e−10。此时不返回标定参数。建议加入不重复的变速运动，或用已知硬件时差缩小范围。
- `NoFit` 表示没有范围内的可用解。检查 IMU 两端余量、时间单位和运动激励。无效参数或乱序时间戳仍抛出异常。

仅当实际曝光等间隔且序列没有丢帧时，才适合设置 `options.uniformCameraRate = true`。它在标定阶段按帧序号对时间戳做线性拟合，不修改原始输入。返回参数的 reference 仍为原始首帧时间。变帧率或存在丢帧时保留默认值 false。此选项不会消除后续融合输入本身的时间戳抖动。

`sample_attitude` 末尾使用 24 秒、200 Hz 的陀螺仪序列和 401 个 20 Hz 相机位姿。实际漂移为 200 ppm。非周期组的滚转相位含二次项，周期组每 2 秒重复运动。抖动为第 i 帧时间戳上叠加的 3 sin(1.7 i) ms。以下为合成结果，时差和漂移误差保留符号。

| 真值时差与输入条件 | 方法 | 时差误差 (ms) | 漂移误差 (ppm) | 安装角误差 |
|---|---|---:|---:|---:|
| +837 ms，无抖动 | 默认搜索 | −0.0006 | +0.045 | 0.00005° |
| −837 ms，有抖动 | 默认搜索 | −0.1547 | +18.351 | 0.00439° |
| −837 ms，有抖动 | 搜索并拟合等间隔时间戳 | −0.0076 | +0.086 | 0.00005° |

这两组非周期序列从零时差直接调用局部求解均未收敛。周期组真实时差为 +837 ms，−1163 ms 与之相差一个完整周期且也在搜索范围内。两种搜索模式均返回 `Ambiguous`。

## 单目视觉里程计

`MonocularOdometry` 接收已匹配的像素轨迹。初始化前筛除错配，准备至少 8 对具有足够视差的非共面点。输入原始像素和相机标定参数，初始化内部执行去畸变、八点法、位姿选择和三角测量。默认最小视差角为 0.005 弧度。

```cpp
mycv::MonocularOdometry vo;
std::vector<mycv::Vec3d> centers;
if (vo.initialize(camera, first, second)) {
    centers.push_back({0, 0, 0});
    centers.push_back(vo.cameraCenter());
    for (const auto &pixels : followingFrames) {
        if (vo.track(pixels)) centers.push_back(vo.cameraCenter());
    }
}
```

各帧点数和顺序须与首帧相同，丢失的点用 NaN 占位。后续帧用 PnP RANSAC 对固定地图定位，默认重投影阈值为 3 像素，要求至少 6 个内点且超过当前可用地图观测数的一半。跟踪或重新初始化返回 false 时保留上次成功的位姿和地图。此版本由调用方跟踪特征，不扩充地图，初始点大面积离开视野时需要重新初始化，新地图会重置坐标系和尺度。

`pose()` 将首帧坐标转换到当前相机坐标，`cameraCenter()` 返回首帧坐标系中的相机中心。初始基线为一个长度单位，后续帧共享此尺度。若前两帧中心距离为 B 米，将中心坐标乘以 B 即得到米制轨迹。

[合成轨迹测试](../tests/test_odometry.cpp) 每条轨迹有 17 帧和 96 个场景点。首帧原点和方向与真值一致，评估时仅拟合一个全局最小二乘尺度。ATE 为中心位置的均方根误差，RPE 使用相邻帧在前一相机坐标系中的位移差和相对旋转角误差。初始化后每帧模拟一个缺失点和八个错配。闭环指相机回到起点，测试不执行回环检测或校正。

| 场景 | ATE（米） | 平移 RPE（米） | 旋转 RPE（弧度） |
|---|---:|---:|---:|
| 变速直线 | 5.32e-7 | 8.14e-8 | 8.48e-8 |
| 闭环 | 2.90e-7 | 1.13e-7 | 7.65e-8 |
| 闭环，每轴 ±0.05 像素噪声 | 0.00529 | 0.000991 | 0.000877 |

## 光束法平差

[接口](../include/mycv/calib3d/bundle.hpp) 接收一组共享内参和畸变系数的相机位姿、双精度三维点及稀疏观测。每条 `BundleObservation{frame, point, pixel}` 使用从 0 开始的下标，像素为原始图像坐标。事先剔除错误匹配，所有观测点在对应相机中应具有正深度。

```cpp
// poses 和 points 已用同一尺度初始化，poses[0] 为单位旋转和零平移。
bool ok = mycv::bundleAdjust(camera, observations, poses, points);
```

位姿将首帧坐标变换到各相机坐标。优化固定首帧，并让前两帧基线保持初始长度。各帧至少需要 3 个观测，每个点至少被两帧观测，同一帧不能重复观测同一点。观测图须连通，且约束数量须覆盖自由度。这些基本检查无法排除所有几何退化。

算法使用阻尼最小二乘，按点消去 3×3 块，再解边长为 6 × (帧数 − 1) 的稠密相机方程，适用于小规模问题。默认最多迭代 30 次。返回 true 表示已接受降低重投影代价的更新或满足停止条件，达到迭代上限时可能尚未收敛。返回 false 时保留原位姿和点。该接口独立调用，里程计不会自动触发优化。

[回归测试](../tests/test_bundle.cpp) 用中心差分核对每条观测的 2×9 雅可比，包含旋转、平移和点坐标。以下为 4 帧、48 个三维点、部分观测缺失时的均方根误差。旋转误差使用旋转矩阵差的 Frobenius 范数，平移和三维点沿用合成场景长度单位。

| 观测噪声 | 重投影（像素） | 旋转 | 平移 | 三维点 |
|---|---:|---:|---:|---:|
| 无 | 11.011 → 0.00000724 | 0.01470 → 0.0000000634 | 0.01559 → 0.000000140 | 0.07140 → 0.000000782 |
| 每轴 ±0.2 像素 | 11.015 → 0.1202 | 0.01470 → 0.00199 | 0.01559 → 0.00462 | 0.07140 → 0.07342 |

带噪声样例中，像素误差和位姿误差下降，地图点误差略有上升。使用重建深度时应单独检验三维误差。

## 灰度模板定位

[匹配接口](../include/mycv/imgproc/template_match.hpp) 接收两张非空 U8C1 图，模板不得大于搜索图。SAD 累加像素绝对差，SSD 累加像素差的平方。两者都取最小值。NCC 与 ZNCC 取最大值。全图搜索同分时取最靠上、再取最靠左的位置。

```cpp
#include <mycv/imgproc/template_match.hpp>

mycv::Rect locate(const mycv::Mat &gray, const mycv::Mat &pattern, mycv::Rect region) {
    auto m = mycv::matchTemplate(gray.roi(region), pattern, mycv::TemplateMetric::SSD);
    auto box = m.bounds;
    box.x += region.x;
    box.y += region.y;
    return box;
}
```

`bounds` 相对搜索区域，`score` 为对应方法的最佳分数，`response.at<double>(y, x)` 对应模板左上角在搜索区域 (x, y) 时的分数。只搜索模板完整落入图内的位置。内部使用 64 位无符号整数累加，若理论最大累加值超出 double 连续精确表示的整数范围则报错。

[示例](../samples/match.cpp) 生成固定种子的合成图，无需图像文件或 OpenCV。以下命令启用 Mat 内存统计。

```sh
cmake -S . -B build/match -DCMAKE_BUILD_TYPE=Release -DMYCV_MEMORY_STATS=ON -DMYCV_BUILD_COMPARE_TESTS=OFF
cmake --build build/match --target sample_match test_template_match
ctest --test-dir build/match -R test_template_match --output-on-failure
./build/match/sample_match
```

即使没有目标也会返回最佳位置。比较不同尺寸的模板时，可用 SAD 除以模板像素数，或对 SSD 除以像素数后开平方。接受阈值需用现场正负样本校准，参见[干扰图实验](matching-tracking.md#桌面基线)。

### 归一化相关与金字塔搜索

NCC 计算窗口与模板的余弦相似度，适用于正比例增益变化。ZNCC 先分别减去均值，再计算余弦相似度，可以同时应对增益和亮度偏移。发生饱和截断时，这些性质可能失效。U8C1 输入的 NCC 范围为 [0, 1]，ZNCC 为 [−1, 1]。

```cpp
auto full = mycv::matchTemplate(gray, pattern, mycv::TemplateMetric::ZNCC);
auto peak = mycv::matchTemplatePyramid(gray, pattern, mycv::TemplateMetric::ZNCC);
if (peak.bounds.width > 0) {
    // peak.bounds 是原图坐标，peak.score 是原分辨率的相关系数。
}
```

NCC 遇到全零模板或全零窗口、ZNCC 遇到常量模板或常量窗口时，响应为 NaN。全部位置无效时，返回空矩形和 NaN 分数。有效候选仍需按场景校准接受阈值。

四种方法均可调用 `matchTemplatePyramid`。它仅返回最佳候选，默认最多降采样 1 次，局部半径为 3 像素。每次降采样后模板两边至少保留 8 像素。粗层坐标乘 2 后限制到合法范围，每个方向最多检查 7 个位置。没有有效候选时回退到整层搜索。需要完整响应图时使用 `matchTemplate`。只需要精确全局最优位置和分数时可用 `matchTemplatePeak`，它按相同顺序比较所有候选，省去 F64C1 响应图。金字塔搜索各层和重捕获子块确认也复用该接口。不同层数的速度和误差见[实验记录](matching-tracking.md#归一化相关实验)。

### 边缘形状匹配

[ShapeTemplate](../include/mycv/imgproc/shape_match.hpp) 从 U8C1 模板提取 Sobel 梯度峰和法向。默认保留强度达到最大梯度 30% 的局部峰。模板周围建议留出背景，避免轮廓与边界重合。构建完成后可释放模板图并在多帧中复用模型。

```cpp
mycv::ShapeTemplate model(pattern);
mycv::ShapeMatch hit{};
if (model.match(gray, {-30, -15, 0, 15, 30}, {0.8, 1.0, 1.2}, hit)) {
    // hit.center 是模板几何中心在搜索图中的坐标，使用 ROI 时加上其原点。
}
```

模板几何中心为 ((宽−1)/2, (高−1)/2)。角度单位为度，逆时针为正。逐个尝试指定角度和正尺度，搜索要求所有边缘的双线性插值邻域都在图内。位置取最佳整数中心，再沿两个轴用相邻分数做三点抛物线插值，缺少邻点的轴保留整数坐标。角度和尺度只从候选表选择。

分数为搜索图梯度沿旋转后模板法向的平均投影，按搜索图最大梯度归一化。分数对应细化前的整数峰。明暗极性反转、局部强边缘或遮挡都会影响分数。没有正响应时返回 false 并保留输出，正响应也需要结合实际负样本设置接受阈值。无可用边缘的模板会在构建时抛出异常。

在已配置的构建目录中运行[示例](../samples/shape.cpp)及[精度测试](matching-tracking.md#形状定位实验)。

```sh
cmake --build build/match --target sample_shape test_shape_match
ctest --test-dir build/match -R test_shape_match --output-on-failure
./build/match/sample_shape
```

### 平面目标定位

[PlanarTemplate](../include/mycv/features2d/planar.hpp) 适用于印刷图案、包装正面等纹理丰富的平面目标。模板与搜索图均使用 U8C1。模型在构造时提取模板 ORB 特征，后续可跨帧复用。默认每幅图最多提取 1,000 个特征。

```cpp
mycv::PlanarTemplate model(pattern);
mycv::PlanarMatch hit;
if (model.match(gray, hit)) {
    double ratio = double(hit.inliers) / hit.matches;
    // hit.homography 将模板像素映射到 gray，hit.corners 依次对应左上、右上、右下、左下。
}
```

搜索图为 ROI 时，四角坐标相对 ROI 原点。返回的四角为模板边角像素中心的投影，可以落在搜索图外。失败时保留上次输出，调用方应先检查返回值，避免把旧结果当成当前观测。

1. 使用汉明距离，要求最近邻距离严格小于次近邻的 0.8 倍，且反向最近邻指回原特征。
2. 用 RANSAC 估计单应矩阵。第三个参数为搜索图像素误差阈值，默认 3。至少需要 8 个内点且内点率不低于 40%。
3. 将模板内点取整后计算凸包，要求面积至少覆盖模板角点矩形的 8%。拒绝跨越无穷远、镜像或退化的投影。

这些门槛用于首版合成验证。弱纹理、局部特征过度集中或多个相同目标都可能使定位失败。输出只包含一个候选。运行[示例](../samples/planar.cpp)与[定位实验](matching-tracking.md#平面目标定位实验)可检查内点数、覆盖率和四角坐标。

```sh
cmake --build build/match --target sample_planar test_planar
ctest --test-dir build/match -R test_planar --output-on-failure
./build/match/sample_planar
```

### 单目标连续跟踪

[TargetTracker](../include/mycv/video/target_tracker.hpp) 接收同尺寸 U8C1 帧。首帧使用目标矩形初始化，后续输出中心和旋转后的四角。调用方可以复用输入 Mat。

```cpp
mycv::TargetTracker tracker;
if (tracker.initialize(firstGray, targetRect)) {
    mycv::TargetTrack hit{};
    for (const auto &gray : followingFrames) {
        if (!tracker.update(gray, hit)) continue;
        // hit.center、hit.corners 和 hit.inliers 只在本次成功时有效。
    }
}
```

初始框需覆盖有纹理且运动一致的目标。选点时向内收缩 7 像素，最多保留 100 点。每帧用 15×15 窗口和最多一次降采样执行双向 LK。过滤窗口平均绝对灰度差超过 25 或往返误差超过 1 像素的点，再从初始点到当前点用 RANSAC 拟合平移、旋转和等比缩放，内点阈值为 2 像素。

至少保留 6 个内点且不少于上一成功帧点数的一半。内点在初始框两个方向上的跨度均须达到对应边长的四分之一。角点顺序为初始框的左上、右上、右下、左下像素中心，投影后可能超出画面。中心离开画面时返回 false。

初始化或更新返回 false 时保留最后一次成功的状态。更新失败时输出不变，当前帧不要使用旧框。下一帧可重试，长时间离场或剩余点过少时需要重新定位并调用 initialize。当前版本不补点、不做全图重捕获。

[示例](../samples/tracker.cpp) 自动生成纹理目标往返运动和局部遮挡。普通示例无需 OpenCV，另有[可选算法对照](matching-tracking.md#连续跟踪实验)。

```sh
cmake --build build/match --target sample_tracker test_target_tracker
ctest --test-dir build/match -R test_target_tracker --output-on-failure
./build/match/sample_tracker
```

### 失锁重捕获与多目标追踪

[MultiTargetTracker](../include/mycv/video/multi_tracker.hpp) 用调用者指定的整数 ID 注册多个目标。首次注册时用矩形初始化 LK 并复制初始外观。图像必须是尺寸一致的 U8C1 帧。每帧先更新已有目标，再注册本帧的新目标。

```cpp
mycv::MultiTargetTracker manager;
if (manager.add(7, firstGray, firstBox) && manager.add(42, firstGray, secondBox)) {
    for (const auto &gray : followingFrames) {
        for (const auto &obs : manager.update(gray)) {
            if (!obs.track) continue;
            // obs.id 保持不变，obs.track->center 和 corners 对应当前帧。
        }
    }
    manager.remove(7);
}
```

重复 ID 或初始特征不足时 add 返回 false。update 按 ID 升序为每个目标返回一项。目标离场不会自动删除，使用 remove 结束该 ID 的跟踪。

| 状态 | 位置输出 | 判定 |
|---|---|---|
| Tracking | 当前中心和四角 | 双向 LK 和 RANSAC 成功，按四角映射采样的 ZNCC 至少为 0.65 |
| Lost | 空 | 当前观测未通过验证或与其他目标发生无法消解的冲突 |
| Reacquired | 当前中心和四角，inliers 为 0 | 重新检测并成功初始化，下一帧恢复 LK |

首次失锁时在最后确认中心附近搜索，窗口约为初始框宽高的三倍。若失败，下一帧开始全图搜索。候选须满足 ZNCC 至少 0.8，且四个子块中至少三个在偏差每轴不超过 1 像素的位置取得至少 0.7 的局部相关分数。

两个候选中心距离小于较小框对角线的 20% 时视为冲突。分数差超过 0.05 才优先确认高分目标，否则双方都不输出位置。当前版本冻结初始外观，重捕获只搜索原始尺度和方向。明显旋转、尺度变化或同一外观的多个实例仍可能导致漏检和身份混淆。每个 ID 独立保存两帧金字塔，内存随目标数增加。

运行[双目标离场示例](../samples/multi_tracker.cpp)与[交叉遮挡测试](matching-tracking.md#失锁与重捕获实验)。

```sh
cmake --build build/match --target sample_multi_tracker test_multi_tracker
ctest --test-dir build/match -R test_multi_tracker --output-on-failure
./build/match/sample_multi_tracker
```

## 树莓派 5 原生验证

在树莓派 5 Model B Rev 1.1（AArch64、Debian 13、GCC 14.2、OpenCV 4.10）上，对版本 `a0b73f0` 执行以下命令。Release 无窗口构建通过 67/67 项测试，包括逐行后端对拍和伺服闭环。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMYCV_GUI=OFF -DMYCV_FFMPEG=OFF
cmake --build build -j4
ctest --test-dir build -j2 --output-on-failure
cmake --build build --target sample_row_pipeline_bench sample_capture sample_servo -j4
build/sample_row_pipeline_bench
build/sample_servo
```

[逐行基准](../samples/row_pipeline_bench.cpp)使用 640×480 合成 BGR 图，执行灰度转换、高斯滤波、二值化、腐蚀和膨胀。预热 10 帧后统计 120 帧，不含采集和解码。

| 后端 | P50 (ms) | P95 (ms) | 工作区峰值 (B) | 抽样校验和 |
|---|---:|---:|---:|---:|
| Scalar | 0.451 | 0.454 | 4576 | 303189900 |
| NEON | 0.446 | 0.449 | 4576 | 303189900 |

两组抽样校验和与 x86-64 上的 Scalar、AVX2 一致。Scalar 允许编译器自动向量化。此次整条流水线的耗时差异很小，单次测量不足以确认稳定加速。

在树莓派 5 上连接 Sonix USB 2.0 Camera 后运行 `build/sample_capture --bench`。该模式请求 /dev/video0 的 640×480、30 FPS 视频，预热 10 帧后测量 300 帧，不保存图像。实测 YUYV 输入为 29.93 FPS，应用收到相邻帧的间隔 P50 为 32.03 ms、P95 为 36.02 ms、最大为 36.06 ms，没有超过 1.5 倍标称帧周期的间隔。BGR 转灰度 P95 为 0.286 ms。帧间隔无法直接反映驱动丢帧数或曝光到应用的端到端延迟。

### USB 摄像头红色圆形标记跟踪

运行 `build/sample_capture --track-red`，在 640×480 实拍画面中筛选红色圆形标记。首次只在存在唯一候选时锁定。锁定后在预测位置附近关联，最多允许连续缺失 5 帧。超过此限后，重新运行程序即可开始一次新的跟踪。程序处理 300 帧并输出检测、跟踪、重捕获和候选溢出统计，不保存画面。

树莓派 5 首次运行测得 29.24 FPS，检测和关联阶段 P95 为 1.54 ms。当次实拍没有检出符合条件的标记。同机运行合成标记示例报告 96 帧正确跟踪和 23 次重捕获，实拍跟踪精度仍待用实体标记验证。
