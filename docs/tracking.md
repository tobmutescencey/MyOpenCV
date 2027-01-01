# 光流、视频防抖与目标跟踪

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

本页说明底层接口。单目标应用见[高层跟踪](perception.md)，算法对照见[匹配与跟踪实验](matching-tracking.md)。

[多尺度 Lucas–Kanade 稀疏光流](#多尺度-lucaskanade-稀疏光流) · [复用光流金字塔](#复用光流金字塔) · [首次跟踪的存储准备](#首次跟踪的存储准备) · [视频防抖](#视频防抖) · [防抖外部存储](#防抖外部存储) · [灰度模板定位](#灰度模板定位) · [归一化相关与金字塔搜索](#归一化相关与金字塔搜索) · [边缘形状匹配](#边缘形状匹配) · [平面目标定位](#平面目标定位) · [单目标连续跟踪](#单目标连续跟踪) · [失锁重捕获与多目标追踪](#失锁重捕获与多目标追踪)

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

## 复用光流金字塔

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

## 首次跟踪的存储准备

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

## 防抖外部存储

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

## 归一化相关与金字塔搜索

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

## 边缘形状匹配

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

## 平面目标定位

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

## 单目标连续跟踪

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

## 失锁重捕获与多目标追踪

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
