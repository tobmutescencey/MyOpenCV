# MyOpenCV 第一阶段代码审计

基线为 `65cd498`。本次覆盖七个源码模块、公共头、构建与测试配置、示例和可用提交历史。重点沿 Mat 存储、滤波、特征匹配、几何求解、视频防抖和图像写入路径检查。以下观察结果保留修复前的行为。本文区分实测缺陷、接口策略和静态风险。

**修复进度**　下列五项已修复并纳入常规 CTest。高斯核先按 σ 缩放距离，拒绝非有限 σ。梯度按两个行区间序列判交。PNM 和 JPEG 显式检查关闭状态。NORM_INF 传播 NaN，solve 在写回前拒绝非有限或超出目标类型范围的解。修复后 Release 38/38、最小依赖消毒器构建 22/22 通过。超大尺寸静态风险仍待处理。

**原审计优先顺序**　先消除高斯核未定义行为、输出别名错误和写盘错误漏报，再确定非有限数值策略。性能工作先测角点阶段，架构工作先解除拼接导致的环。详见[原始计时与报告](benchmarks/README.md)及[来源清单](../THIRD_PARTY.md)。

## 1. 修复前基线与复测方法

| 检查 | 实测结果 |
|---|---|
| GCC 15.2，Release，OpenCV 4.10、JPEG、FFmpeg、SDL2、OpenMP | 常规 CTest 37/37 通过，含 15 个 OpenCV 对拍目标 |
| Debug，关闭上述可选依赖，ASan、UBSan 及 float-cast-overflow | 常规 CTest 21/21 通过。环境下 LeakSanitizer 报错，关闭泄漏检测 |
| [audit_probes](../tests/audit.cpp) | 本机四项断言失败，另外一个高斯用例由消毒器捕获。修复后目标已加入 CTest，应返回零 |

```bash
cmake -S . -B build/review -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/review
OMP_NUM_THREADS=4 ctest --test-dir build/review --output-on-failure

cmake -S . -B build/san -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DMYCV_OPENMP=OFF -DMYCV_FFMPEG=OFF -DMYCV_BUILD_COMPARE_TESTS=OFF \
  -DCMAKE_DISABLE_FIND_PACKAGE_JPEG=ON -DCMAKE_DISABLE_FIND_PACKAGE_SDL2=ON \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined,float-cast-overflow -fno-omit-frame-pointer"
cmake --build build/san
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build/san --output-on-failure
cmake --build build/san --target audit_probes
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 ./build/san/tests/audit_probes
```

最后一条命令单独运行审计回归。未验证实际摄像头、嵌入式设备、32 位平台及泄漏。测试通过仅适用于所覆盖输入。

## 2. 已复现的缺陷与数值风险

| 优先级 | 路径与触发条件 | 观察结果 | 修复与验收 |
|---|---|---|---|
| P1 | [gaussianKernelFixed](../src/imgproc/smooth.cpp)，3×3 常量图，sigma=1e-200 | 分母 2σ² 下溢为 0，中心 0/0，归一化后 NaN 转 int，后续系数与卷积累加出现有符号溢出。最终像素可能碰巧正确 | 单独处理中心或先计算距离与 σ 之比，定义非有限参数策略。核对极小值、常规值、单行及常量图，并要求消毒器无报告 |
| P1 | [spatialGradient](../src/imgproc/derivatives.cpp)，6×6 父矩阵中的列 ROI 与对角线前四行 | 两输出起点不同且步长分别为 12 和 14 字节，只看 dx.step 漏判交叠。单列图的水平梯度首项由 0 变成 80 | 按两组有序行区间判交，交叠时为 dy 独立分配。并排不相交的 ROI 仍应复用。用独立 Sobel 输出对照 |
| P1 | [writePnm](../src/io/image.cpp)，1×1 PGM 写到 Linux 满设备，另用文件大小上限 0 复验 | 流在析构前仍有缓冲，函数正常返回，限额实验目标文件为 0 字节 | 显式关闭后检查流状态。正常写、延迟失败和打开失败均需测试。另行核对 JPEG 最终关闭错误 |
| P2 | [reduceNorm](../src/core/stat.cpp)，NaN 与 0 的无穷范数距离 | 结果为 0。最大值比较忽略 NaN，可能使[浮点精度检查](../tests/test_stabilizer.cpp)误通过 | 明确传播或忽略 NaN 的约定。无论选择哪种策略，测试应独立校验两个输入有限。新基准的双库比较已做此检查 |
| P2 | [solve](../src/core/linalg.cpp)，1×1 方程 1e-310·x=1 | 主元非零，函数返回 true，解为 Inf。真实解超出 double 范围。当前头文件仅规定零主元失败 | 区分数学奇异、病态与结果不可表示。建议在写回前检查目标类型范围，失败保持旧输出。补测 32F 转换溢出和尺度变化下的相对残差 |

额外静态风险尚未用超大内存输入复现。

- [filter2D](../src/imgproc/filter.cpp) 和 [resize](../src/imgproc/geom.cpp) 的部分 `x * cn`、`d * 2` 使用有符号 int。Mat 以 size_t 校验总字节数，不能保证内部下标乘法安全。先扩宽再相乘，或在入口约束每行标量数。
- [Canny](../src/imgproc/edge.cpp) 在源图外增加两行两列，并用 ptrdiff_t 定位邻域。面向 32 位设备前检查扩展后乘积、偏移及容器 max_size。避免通过实际耗尽内存来测试。
- [Mat](../include/mycv/core/mat.hpp) 允许直接修改 owner、step、type 和 data，`at<T>` 将列边界与类型交给调用方。建议提供调试期的受检访问，保留热循环按行取指针的方式。

## 3. 哪些兼容细节值得保留

通过 Git 历史中的显式说明及固定版本上游文件核对，详见[逐项依据](../THIRD_PARTY.md)。
| 行为 | 判断与行动 |
|---|---|
| BGR、类型编码、ROI 与阈值取整 | 便于数据交换，成本小。保留，补充半整数、负阈值与饱和边界的手算测试 |
| 灰度 15 位权重、resize 11 位权重 | 可控制误差并避免浮点运算。保留权重和、常量图不变与累加范围证明，精度位数可随新后端重新测量 |
| Canny 平台峰相等时的选择与阈值上限 | 需要确定性，但相等时保留哪侧属于约定。当前注释称两侧严格大于会增加边，固定候选集上收紧条件只会减少或保持候选。补平台边缘和斜边连通性测试 |
| warp 逐项舍入、插值分档 | 对齐参考像素会限制亚像素精度。用慢速 double 参考测几何误差、边界和吞吐量，再决定兼容路径能否与通用采样分离 |
| Gaussian 固定小核、量化误差扩散 | 逐位对拍的维护成本较高。先验证核和、对称性、冲激响应及极端 σ，再用误差预算评估替代方案 |
| ORB、标定、LK、防抖 | 以重复率、重投影误差、端点误差和抖动 RMS 为主。自生成 BRIEF 采样对及防抖策略已有独立设计，不要求与 OpenCV 内部结果相同 |

未发现仓库证据能把某个完整算法的动机限定为“只为对拍”。上表挑出最值得复核的实现约定，修改默认行为前应保留旧输出样例。

## 4. 椭圆结构元素与重复计算

提交 `3ba0a97` 引入了 [morph.cpp](../src/imgproc/morph.cpp) 中的椭圆结构元素。当前实现已将原先整块清零改为逐行清零，适用于 ROI，也已在平方前转为 double。仍有三处整理空间。

1. 对合法行 `0 ≤ i < height`，取 `cy = floor(height/2)`，必有 `|i-cy| ≤ cy`，因此行跳过分支不可达。
2. 先清零再写中段需要两遍访问。可以逐行填前、中、后三段，先测小核是否值得增加代码。
3. `nearbyint` 遵循当前舍入模式，最近偶数是默认模式下的规则。补充 1×N、N×1、偶数核及带哨兵的输出 ROI 测试，明确舍入假设。

以下为基线中的重复计算和职责划分问题。双向 LK 已共享金字塔，RANSAC 公共逻辑也已抽出。

- [防抖](../src/video/stabilizer.cpp) 正反向各调用一次 [LK](../src/video/tracking.cpp)，总共建立四张金字塔。帧对内可共享两张。先保持现有 public API，增加内部接收已建层的入口。
- [单应](../src/imgproc/homography.cpp)、[相似变换](../src/imgproc/similarity.cpp)、[PnP](../src/calib3d/pose_ransac.cpp) 分别实现 RANSAC。先共享无放回抽样概率、迭代上限与平分判据。保留各自的样本量、退化处理、内点重估时机和随机种子。
- [pose.cpp](../src/calib3d/pose.cpp) 以矩阵行数切换 6 或 15 维 Jacobian。具名标注 6 个外参和 9 个相机参数，用有限差分校验列顺序后再拆文件。

## 5. 模块与工程边界

**重构进度**　拼接已迁至 stitching，旧头仅转发。imgproc 实现不再引用 features2d。core/overlap.hpp 统一判断实际交叠，core/parallel.hpp 提供行调度。三种 RANSAC 共用 geometry/ransac.hpp 的评分与迭代上限，保留各自抽样及重估策略。

以下为重构前的依赖，按实现和公共头中的直接 include 统计，省略同模块引用和汇总头。

| 模块 | 依赖的项目模块 | 职责与建议 |
|---|---|---|
| core | 无 | Mat、数值和内存。统一共享存储与交叠判断，区分逐元素原地安全和邻域读写 |
| imgproc | core、features2d | [stitch.cpp](../src/stitching/stitch.cpp) 引入 ORB 和匹配，建议移到上层 stitching，保留旧头转发 |
| features2d | core、imgproc | [orb.cpp](../src/features2d/orb.cpp) 依赖角点和缩放，与上一行形成模块环。[matcher](../src/features2d/matcher.cpp) 跨目录引用 core 私有 Hamming 工具 |
| calib3d | core、imgproc | 将投影与位姿、联合优化、坐标轴绘制按职责拆分 |
| video | core、imgproc | 跟踪和跨帧状态分开，保留场景切换时重置 |
| io | core | 图像、摄像头、文件编解码。JPEG 与视频共享内部声明，文件 seek 从头解码，长视频随机访问成本与帧号线性相关 |
| highgui | core | 保留 SDL2 可选后端和无窗口测试 |

使用 `nm -C` 检查基线静态库，未发现未解析的 `cv::` 符号。[持续集成配置](../.github/workflows/ci.yml)覆盖完整构建、无手写 SIMD 和 OpenMP 的构建以及最小依赖消毒器构建。
