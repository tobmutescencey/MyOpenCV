# 图像处理与轮廓

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

处理灰度或彩色图像时，先核对输入深度、通道顺序和输出类型。逐行处理见[流式处理](streaming.md)。

[输出复用与滤波深度](#输出复用与滤波深度) · [imgproc — cvtColor](#imgproc--cvtcolor) · [imgproc — 几何变换](#imgproc--几何变换) · [imgproc — resize](#imgproc--resize) · [imgproc — threshold](#imgproc--threshold) · [imgproc — 滤波函数选择](#imgproc--滤波函数选择) · [imgproc — filter：convolve2D](#imgproc--filterconvolve2d) · [imgproc — filter：blur / sobel](#imgproc--filterblur--sobel) · [imgproc — morph：erode / dilate](#imgproc--morpherode--dilate) · [imgproc — draw：line / rectangle / circle / ellipse](#imgproc--drawline--rectangle--circle--ellipse) · [imgproc — contours：findContours](#imgproc--contoursfindcontours) · [imgproc — edge：canny](#imgproc--edgecanny)

## 输出复用与滤波深度

```cpp
#include <mycv/mycv.hpp>

void process(const mycv::Mat &bgr, mycv::Mat &gray, mycv::Mat &gx) {
    mycv::cvtColor(bgr, gray, mycv::COLOR_BGR2GRAY);
    mycv::sobel(gray, gx, 1, 0, 3, mycv::DEPTH_16S);
}
```

跨帧保留 `gray` 和 `gx`。尺寸与类型一致时，`create` 保留数据、步长及共享关系。输出为 ROI 时写回父图。需要边读边写的邻域算子在输入输出交叠时先复制输入，同一父图中的不相交视图可跳过快照，临时工作区依算子而定。双输出 `spatialGradient` 要求两个不同的输出对象。若两个输出 ROI 交叠，函数为 `dy` 另行分配。

- `src.convertTo(dst, DEPTH_32F, 1.0 / 255)` 保留通道数，支持七种内置深度。整数输出经 `saturate_cast` 舍入和饱和。
- `filter2D` 和 `sepFilter2D` 接受 8U 图像、F32C1 核。分离核可以用行或列向量。输出深度支持 8U、16S、32F、64F，传 -1 保持输入深度。
- `sobel`、`scharr`、`laplacian` 和 `convolve2D` 在旧参数后追加输出深度与边界模式，默认保持 8U。边界按 ROI 自身计算，支持 `BORDER_REFLECT_101` 和 `BORDER_REPLICATE`。
- 通用 `sepFilter2D` 与通用高斯路径沿宽度切成整像素条带，复用一个核高度的行环。每行最多存 512 个标量或一个超宽像素，边界表仅覆盖左右边缘。最旧的行原地累加纵向结果。核系数、输出和可能的输入快照另计。[树莓派实测](benchmarks/pi5-filters.md)给出了耗时及额外分配峰值。
- Canny 保留两行梯度、三行幅值，连通标记仍覆盖整图。

## imgproc — cvtColor

外部输入只读或输出地址必须固定时，使用[图像视图](core.md#只读与可写图像视图)重载。它支持 BGR 转灰度、BGR 转 HSV 和 `hsvMask`，拒绝输入输出像素重叠。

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
- 可用 `cvtColor(bgr, hsv, code)`、`inRange(hsv, mask, lower, upper)` 和 `hsvMask(bgr, mask, range)` 复用输出。这些 Mat 重载在输入输出重叠时会先复制输入。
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
| 同时获取水平、垂直梯度 | `spatialGradient` | 单次遍历计算两个 16S 梯度分量，见[梯度幅值示例](core.md#数学函数) |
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

1 至 4 通道 U8、3×3 / 5×5 / 7×7 方核、两个 sigma 均不大于 0 且边界为 `BORDER_REFLECT_101` 时，使用固定权重的分块实现。单通道 3×3 与流式执行共用[行内核](../src/imgproc/filter3.hpp)，其余采用[多通道分块内核](../src/imgproc/fixed_filter.hpp)。两维计算完成后统一舍入。预分配不重叠输出时无需动态分配核或中间图。

其他参数使用可分离两趟和 8 位小数定点核。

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

- 边界按忽略越界点计算，等价于腐蚀在外侧填 255、膨胀填 0。1 至 4 通道 U8 图像和全非零 3×3、5×5、7×7 核使用分块实现。复制或镜像只会重复已有的有效邻点，极值不变。稀疏核仍逐点检查掩码和边界。
- 复用已分配且不重叠的输出可省去分配，原地和重叠 ROI 仍需输入快照。[树莓派分步实测](benchmarks/pi5-runtime.md#普通分步优化复测)给出了各算子的耗时和分配次数。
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
