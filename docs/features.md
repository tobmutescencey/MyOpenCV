# 角点、特征匹配与拼接

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

从角点提取与描述子匹配得到候选点对，再根据场景几何选择单应矩阵或[双视图模型](geometry.md)。

[角点检测](#角点检测) · [BRIEF 描述子与匹配](#brief-描述子与匹配) · [ORB 多尺度特征](#orb-多尺度特征) · [单应矩阵与 RANSAC](#单应矩阵与-ransac) · [双图自动拼接](#双图自动拼接)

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
