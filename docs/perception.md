# 目标标记与跟踪

[项目首页](../README.md) · [应用分层](architecture.md) · [文档索引](guide.md) · [开发计划](roadmap.md)

单击彩色实心标记内部，或拖框选择带印刷图案的工件。两条路径都返回单个目标的二维像素位置。

## 交互式上手

需要 SDL2。相机示例使用 Linux V4L2，视频文件另需 FFmpeg。

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --target sample_object_tracker
build/release/sample_object_tracker
build/release/sample_object_tracker clip.mp4
build/release/sample_object_tracker clip.mp4 workpiece.pgm
```

首帧暂停。单击时优先识别实心圆、正方形或等边三角形。尽量正对完整标记，避开反光、边缘和阴影。识别失败时，在点击处尝试 64×64 纹理窗口，窗口会移入图内并按图像大小裁小。拖框直接使用纹理跟踪，尽量减少背景。终端显示选中的模式。

按 R 重选，Esc 或 Q 退出。按 S 保存原始模型，默认使用 `workpiece.mycv`（颜色与形状）或 `workpiece.pgm`（纹理），不覆盖已有文件。第二个参数指定已有模型时直接加载，指定新文件时按模型类型调整保存扩展名。相机复用颜色模型可运行 `build/release/sample_object_tracker --camera workpiece.mycv`。

自建界面可在主线程调用 `mycv::selectROI("Target", frame, 1)`。取消返回空，1×1 的矩形取左上角传给 `selectAt`，其余矩形传给 `select`。省略第三个参数时选择器本身仍提供 64×64 的单击窗口。

## 纹理目标无窗口回放

用同一批图像比较首帧框选与已存模型重新定位。输入按命令行顺序处理，使用补零的文件名保证排序。首帧矩形依次为左上角 x、y、宽度、高度，单位为像素。

```bash
cmake --build build --target sample_texture_replay
./build/sample_texture_replay --roi 120 90 80 64 --save part.pgm frames/*.ppm > selected.csv
./build/sample_texture_replay --model part.pgm frames/*.ppm > loaded.csv
```

模板文件必须是新路径。每帧输出序号、状态、中心 x 和 y，首帧序号为 0。失锁行保留两个空坐标字段。图像须同尺寸，模板和目标应有足够的局部纹理。使用灰度模板，无需 HSV 阈值。支持 PGM、PPM，启用 JPEG 时也可读取 JPEG。首帧框选的跟踪结果包含初始化帧，统计后续帧精度时应单独排除它。

### 旋转与尺度变化

```bash
./build/sample_texture_replay --similarity --model part.pgm frames/*.ppm > pose.csv
```

也可在 `--roi` 前加 `--similarity`。CSV 追加 `angle_deg,scale`，失锁时留空。以原模板上边两端像素中心的连线为基准，图像中逆时针为正，尺度为当前边长与原边长之比。重捕获后仍按原框四角输出。

C++ 中构造跟踪器前设置 `options.texture.searchSimilarity = true`。默认关闭。连续帧光流本身支持相似变换。开启扩展搜索后，还会用原模板校正中等相关的光流结果，详见[桌面基准](benchmarks/texture.md)。开启后，普通局部或全图模板搜索失败时，额外尝试 −30° 到 30°（步长 10°）、0.8 到 1.2 倍（步长 0.1）的组合。用内接正方形定位，再按完整模板细化中心、角度和尺度，并对齐核验四个子块。搜索网格仅给出初值，无法保证范围内全部命中。模板中心应有足够纹理，内接区域过小或角点不足会导致重捕获失败。额外搜索增加耗时和临时内存，可通过 `interval` 控制全图搜索频率。

桌面合成测试 `test_perception` 覆盖 23° / 1.13 倍、−30° / 0.8 倍和 30° / 1.2 倍的失锁重捕获，以及每次恢复后两帧的连续变化。断言中心误差小于 1 px，四角各自误差小于 2 px。

### 遮挡与身份核验

```bash
./build/sample_texture_replay --robust --roi 120 90 80 64 frames/*.ppm > recovery.csv
```

也可搭配 `--model`。C++ 设置 `options.texture.robustRecovery = true` 即可包含相似变换校正。默认关闭。回放输出列与 `--similarity` 相同。

- 连续跟踪时，光流必须先通过正反向和几何筛选。整体外观未达标时，若原框的四个象限中至少三个与模板对应区域的相关系数达到 0.75，可保持跟踪。只用原始模板核验，遮挡物不会写入模型。
- 搜索时要求四个子块全部通过核验。局部搜索仍用 B2 范围。失锁后按已有调度全图搜索，角度从 −90° 到 90°，步长 10°，尺度从 0.5 到 2 倍，步长 0.1。加载模型也从全图开始。
- 搜索发现空间分离的多个合格候选，或遮住最佳候选的选点区域后仍有高度相关的副本时，返回 `Lost`，坐标留空。搜索采用近似金字塔匹配，可能漏掉副本或错拒相似纹理。完全相同的工件在遮挡后只剩一个可见时，单个模板无法证明其身份。
- 全图最多检查 304 组姿态。根据内接区大小与方向选用一至三层降采样。小目标通过核验后，光流初始化会补回部分窗口边距，角点仍从内接区选择。检查副本还需一份灰度帧副本。建议先看[桌面测量](benchmarks/texture.md#b31-小尺度目标与搜索耗时)，按应用调整 `interval` 和 `maxAttempts`。时间预算只记录超时，无法中途停止搜索。

## 无窗口入口

在应用里包含 `mycv/perception.hpp` 并链接 `mycv`。仅需处理内存中的图像时可用 `-DMYCV_GUI=OFF -DMYCV_FFMPEG=OFF` 构建。

```cpp
#include <mycv/perception.hpp>

mycv::ObjectTracker tracker;
if (tracker.selectAt(firstFrame, {80, 60})) {
    auto result = tracker.update(nextFrame, captureSeconds);
    if (result.valid()) {
        auto center = result.track->center;
        auto corners = result.track->corners;
    }
}
```

- `selectAt(frame, point, 0)` 只尝试彩色标记。`select(frame, roi)` 只尝试纹理。返回 false 时保留原目标。换视频可先 `reset()`。
- 彩色模型需要 U8C3 BGR，纹理模式也接受 U8C1 灰度。同一序列保持宽高不变。函数返回后可复用输入。时间戳以秒为单位透传，跟踪器按帧更新。
- `Tracking` 表示连续跟踪，`Reacquired` 表示重新定位成功，`Lost` 时没有位置。仅当 `valid()` 时读取结果。坐标原点在左上，x 向右、y 向下。像素坐标需要经过标定和空间变换才能用于机械臂。

## 彩色标记的识别与丢失

点击时从 5×5 邻域估计 HSV 范围。中心饱和度至少 70、亮度至少 35，至少半数像素达到这两个门槛且色相与中心相差不超过 10（按 180 循环）。逐行检测只保留实际包含点击像素的连通域。跟踪时按颜色、形状和约 0.5 至 2 倍建模面积筛选，再按运动预测关联。中心为质心，四角为轴对齐外接框的角点，内点数为 0。

默认连续缺失最多 5 帧仍会尝试关联，第 6 帧起 `expired()` 为真并停止搜索。此时重新选取或加载模型。加载颜色模型没有旧位置，首次定位须恰好有一个候选，否则持续返回 `Lost`。相似标记交叉时仍可能发生身份混淆。

```cpp
if (tracker.selectAt(firstFrame, {80, 60}, 0)) {
    tracker.model().save("workpiece.mycv");
}
```

`tracker.model().color()` 返回可选的颜色与形状参数。`.mycv` 保存 HSV 范围、形状、尺寸和面积，加载方式与下方 PGM 相同。

## 保存模板并在另一段序列使用

```cpp
auto model = mycv::TargetModel::fromROI(firstFrame, roi);
model.save("workpiece.pgm");

mycv::ObjectTracker tracker;
tracker.setModel(mycv::TargetModel::load("workpiece.pgm"));
auto result = tracker.update(newFrame);
```

纹理模型持有独立的灰度模板。使用无损 PGM，保存路径需以 `.pgm` 结尾，文件只包含目标像素。`fromROI` 或 `load` 遇到纹理不足的模板会抛出异常，交互重试可使用 `select` 的布尔返回值。加载后从下一帧全图搜索，不保存或恢复旧视频的位置、时间与运动状态。模板尺寸不得超过输入。选择时和模型首次定位时都需要足够的角点。外观、视角或尺度变化较大时可重新框选。同一画面若有多个相同图案，单个模板无法可靠区分身份。

## 查询更新路径与限制重捕获开销

`ObjectTracker::report()` 对彩色和纹理模型都可用。它记录最近一次正常返回的 `update`，包含失锁帧。创建、成功选取、加载模型和重置之后，首次更新前报告为空。默认不读时钟，`elapsed` 为零。开启 `timing.enabled` 或设置正的 `timing.deadline` 后，计时包含更新内部的颜色转换、首次分配、搜索、确认和结果转换。超时只设置 `late`，不会中断处理。彩色路径的 `colorReport()` 另提供流水线内部的分段耗时。

```cpp
mycv::ObjectTrackerOptions options;
options.texture.interval = 3;
options.texture.maxAttempts = 10;
options.timing.deadline = std::chrono::milliseconds(12);
mycv::ObjectTracker tracker(options);
tracker.setModel(mycv::TargetModel::load("workpiece.pgm"));

// 在帧循环中调用
auto result = tracker.update(frame);
auto report = *tracker.report();
if (report.path == mycv::ObjectPath::Deferred) {
    // 本帧未搜索，result.valid() 为 false。
}
```

| report.path | 本帧执行的操作 |
|---|---|
| `Color` | 彩色检测与关联，可用 `colorDecision()` 查看判断 |
| `OpticalFlow` | 光流和外观确认成功 |
| `LocalSearch` | 光流或外观确认失败，尝试局部模板搜索 |
| `GlobalSearch` | 加载纹理模型后首次定位，或失锁后尝试全图搜索 |
| `Deferred` | 按间隔跳过全图搜索，保留输入时间戳 |
| `Expired` | 已过期，跳过检测和搜索，需重新选取或加载模型 |

默认 `interval = 1`、`maxAttempts = 0`，失锁后逐帧尝试全图搜索，次数不限。上例中，首次全图搜索立即执行，若失败则跳过两帧，第三帧再试。成功后失败计数归零。局部搜索不计入次数。第十次全图搜索失败当帧仍报告 `GlobalSearch`，此时 `expired()` 已为真，下一帧报告 `Expired`。跳过的帧不执行灰度转换，不输出预测位置。增大间隔会延后重新发现目标，限制次数也可能错过稍后返回的目标。

## 资源边界

`ObjectTracker` 的颜色路径使用下文的 `MarkerPipeline`。默认最多存储 32 个候选，超过时整帧按缺失处理。密集场景可以增加容量。下例预留 64 个候选，并把缓冲限制在 192 KiB。

```cpp
mycv::ObjectTrackerOptions options;
options.buffers = {64, 192 * 1024};
options.association.maxMisses = 7;
options.timing.deadline = std::chrono::milliseconds(5);
mycv::ObjectTracker tracker(options);
tracker.setModel(mycv::TargetModel::load("workpiece.mycv"));
tracker.prepareColor({frame.cols, frame.rows});
auto result = tracker.update(frame);
const auto &report = tracker.colorReport();
if (report && report->overflow) {
    // report->candidates 包含超出容量的候选。
}
```

点击建模成功时已分配缓冲。加载颜色模型后可用 `prepareColor` 提前分配，否则首次更新时分配。重复准备同一尺寸保留跟踪状态。预算不足抛异常，`colorBufferBytes()` 返回当前检测器保留的字节数。预算按单个检测器计算，重新点击时为保留旧目标，新旧缓冲可能暂时共存。点击采样、纹理回退和解码另计。要禁用纹理回退，传入 `selectAt(frame, point, 0)`。

`colorDecision()` 返回关联判断。优先检查 `colorReport()->overflow`，再区分无匹配与歧义。只有实际执行颜色流水线的更新才有报告，过期后跳过检测的帧没有报告。计时只覆盖检测和关联，不包含首次分配、结果转换或调用者的绘制。重选成功、切换模型和 `reset()` 清空报告，构造时的配置保持不变。

### 预留纹理跟踪缓冲

```cpp
mycv::ObjectTrackerOptions options;
options.texture.maxWorkspaceBytes = 16 * 1024;
auto bytes = mycv::TargetTracker::workspaceBytes({frame.cols, frame.rows});
mycv::ObjectTracker tracker(options);
if (bytes <= options.texture.maxWorkspaceBytes && tracker.select(frame, roi)) {
    tracker.prepareTexture();
    auto result = tracker.update(nextFrame);
}
```

`maxWorkspaceBytes` 为 0 时不设上限。选框或加载纹理模型后的首次更新会检查预算，不足时抛异常。固定临时区在初始化时分配，降采样、正反向光流与相似变换估计依次复用，包含对齐余量。320×240 输入在本次构建中需要 6,403 B。这个上限只约束临时区。两帧灰度金字塔、点集、灰度转换、模板、模型选择、重捕获搜索和栈空间需另计。

选框成功或重新定位成功后可调用 `prepareTexture()`，提前分配下一帧金字塔、点集和 BGR 转灰度缓冲。在失锁期间或颜色模式下调用会抛异常。直接使用 `TargetTracker` 的灰度用户只需在 `initialize` 成功后调用 `prepare()`。省略准备时，首次更新按需分配。稳定跟踪和恢复阶段的开销见[合成长序列](benchmarks/perception.md#合成长序列)。

## 组合检测器、跟踪器和输出

固定机位、已知标记外观时，可直接使用 `MarkerPipeline`。以下示例只需包含 `<mycv/perception.hpp>`。在帧循环外创建流水线，循环内调用 `run`。

```cpp
using namespace mycv;
Size size{640, 480};
ColorMarkerOptions red;
red.range = {170, 10, 100, 255, 80, 255};
MarkerBufferBudget budget{8, 64 * 1024};
auto plan = MarkerDetector<ColorMarkerOptions>::plan(size, red, budget);
MarkerPipeline pipeline(MarkerDetector(size, red, budget),
                        MarkerTracker(MarkerShape::Circle, {80, 60}),
                        {false, std::chrono::milliseconds(5)});

std::optional<Point2f> position;
int lost = 0;
auto locate = [&](const MarkerObservation &obs) {
    position.reset();
    if (obs.marker) position = obs.marker->center;
};
auto count = [&](const MarkerObservation &obs) { lost += !obs.marker; };
// 每帧调用，frame 为同尺寸 BGR 图像
auto report = pipeline.run(frame, locate, count);
```

- 灰度图用 `MarkerDetector(size)`，默认亮前景大于 127，最小面积 100 像素。局部阈值可传入 `MarkerOptions`。彩色图须按场景设置 HSV 范围，默认范围覆盖所有颜色。
- 默认跟踪半径 24 像素，前两名距离差至少 2 像素，锁定后容许连续缺失 5 帧。`pipeline.tracker().decision()` 区分等候首帧、命中、无匹配、候选歧义和过期。过期后可调用 `pipeline.tracker().reset(seed)`。
- 流水线按值持有模块。自定义检测器实现 `detect(const Mat&)`，返回 `MarkerBatch`，候选向量须保持有效至本帧处理结束。跟踪器实现 `update(const std::vector<GeometricMarker>&)`，返回 `MarkerObservation`。输出可省略，也可依次传入多个可调用对象。每帧含失锁均同步调用，勿保存观测引用。输出抛异常时跟踪已推进，后续输出跳过。
- 默认预留 32 个候选。检测器构造前可用 `plan.bytes()` 估算固定工作区和候选存储之和，构造后用 `reservedBytes()` 查询实际容量。字节上限为 0 时不另设限制，预算不足抛异常。此预算不含输入、对象本身、分配器元数据及自定义模块。每帧 `workspacePeak` 只计工作区峰值。
- `report.candidates` 含未写入的候选。`overflow` 为真时，检测器仍扫描完整帧，`lastMarkers()` 仅保留前缀，跟踪器收到空集合。连续溢出可能导致过期，可收紧筛选或增大容量。
- 默认关闭计时，各时长为零。设置 `MarkerTiming{true}` 或正延迟预算即可记录 `detection`、`tracking`、`output` 和 `elapsed()`，单位纳秒。`late` 在同步输出结束后判断，不中断执行。采集、排队及异步输出不计入。实际延迟请在目标设备运行 [彩色标记示例](../samples/color_markers.cpp) 测量。
