# 从跟踪像素到工作平面

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

[无窗口示例](../samples/work_plane.cpp)从十组虚拟棋盘观测估计相机相对于末端的安装位姿，然后把移动圆心的像素坐标还原到基座的 z = 0 平面。示例不连接硬件。

```bash
cmake -S . -B build/composition -DCMAKE_BUILD_TYPE=Release -DMYCV_GUI=OFF -DMYCV_FFMPEG=OFF
cmake --build build/composition --target sample_work_plane
build/composition/sample_work_plane
```

## 坐标系与长度单位

[FrameTree](../include/mycv/calib3d/frames.hpp) 使用右手系、列向量和 [RigidTransform](../include/mycv/calib3d/rigid.hpp)。每条边表示子系到父系的刚体变换。先加入父系，再加入子系，每个名称只出现一次。名称重复、父系不存在、更新根系或查询未知名称会抛异常。长度单位是整棵树的约定，调用方在录入前统一平移和点坐标，接口不自动换算。角度用弧度，像素不参与长度换算。

```cpp
#include <mycv/mycv.hpp>
using namespace mycv;

FrameTree frames("base", LengthUnit::Millimetre);
frames.add("tool", "base", toolToBase);
frames.add("camera", "tool", cameraToTool);
frames.add("work", "base", workToBase);

// 每帧使用曝光时刻对应的末端位姿
frames.update("tool", toolAtExposure);
auto cameraToWork = frames.transform("camera", "work");
WorkPlaneLocator locator(camera, cameraToWork);
auto position = locator.locateTarget(tracker.update(frame, timestamp));
if (position.valid()) {
    Vec3d inBase = frames.transform("work", "base").transformPoint(*position.point);
}
```

`transform(from, to)` 返回从源系到目标系的快照。更新末端后，旧快照和用它创建的定位器保持不变。固定相机可以直接挂到基座，复用定位器。树不保存时间历史，移动相机的位姿同步由调用方负责。

## 眼在手上的标定

[calibrateHandEye](../include/mycv/calib3d/hand_eye.hpp) 假定相机固定于末端，标定板相对基座静止。每组 `HandEyeSample` 包含同一时刻的末端到基座变换 G 和标定板到相机变换 C。后者可直接由 `solvePnP` 的旋转向量和平移构造。板上三维点与机器人平移必须使用同一单位。

```cpp
std::vector<HandEyeSample> samples;
// 在各个标定姿态重复此段，保持板上点的编号一致
Vec3d rvec, tvec;
if (solvePnP(boardPoints, imagePoints, camera, rvec, tvec)) {
    samples.push_back({toolToBase, RigidTransform::fromRodrigues(rvec, tvec)});
}
// 收集完毕后求解
auto result = calibrateHandEye(samples);
```

未知量 X 为相机到末端的变换。所有姿态的 G X C 应相同。由任意两组构造 A = Gᵢ⁻¹ Gⱼ、B = Cᵢ Cⱼ⁻¹，求解 A X = X B。先对齐相对旋转向量，再以最小二乘求平移。为避免轴符号歧义，距离半周不足 10⁻⁶ 弧度的相对旋转不参与旋转拟合。样本对按需计算，耗时随样本数平方增长，适合离线标定。

至少需要三组观测和两个独立的旋转轴。观测不足、旋转约束不足或平移方程退化时返回空。成功时读取 `cameraToTool`、`rotationRms`（弧度）和 `translationRms`（输入长度单位）。两项 RMS 衡量所有相对运动的闭合误差。基础求解器没有自动剔除错配，仍需用留出姿态检查基座下的板位置与朝向。

## 手眼标定中的异常观测

遇到可能错配的观测，可用 [calibrateHandEyeRansac](../include/mycv/calib3d/hand_eye.hpp)。两项门限都要明确指定。下面的示例假设平移单位为毫米，门限来自合成实验。

```cpp
auto fit = mycv::calibrateHandEyeRansac(samples, .002, .8);
if (fit) {
    auto cameraToTool = fit->calibration.cameraToTool;
    auto boardToBase = fit->boardToBase;
    const auto &accepted = fit->inliers;
}
```

每次抽取三组同步姿态求候选安装变换 X，按 G X C 算出每次观测对应的标定板基座位姿。相对于估计板位姿，角度差不超过 0.002 弧度且原点距离不超过 0.8 毫米的观测才保留。默认最多抽样 100 次。用内点重新标定并重新分类，最多八轮。内点至少四组、超过总数一半且分类稳定才返回结果。下标按原始样本顺序从零开始。

`calibration` 中的 RMS 仍为内点之间的相对运动闭合误差，筛选门限针对每个观测的板位姿。两者口径不同。固定标定板发生移动、严重系统误差或多数组错配时，应检查采集流程。合成实验在 15 组带扰动的观测中额外修改一组旋转、一组平移，交换两组板位姿，正确排除第 1、6、9、12 号样本。剩余 11 组估计的安装平移误差为 0.071481 毫米，旋转误差为 0.00013065 弧度。

## 已知尺寸矩形的三维定位

已知平面工件的四个物理角点及边长时，[locateRectangle](../include/mycv/perception/rectangle_pose.hpp) 可直接估计物体相对于相机的位姿，不要求它停留在固定工作平面。相机模型必须对应当前图像。以下使用正视、无边框的纹理模板，四个模板角点中心之间的实测跨度为 120 × 80 毫米。

```cpp
mycv::PlanarMatch match;
if (model.match(gray, match)) {
    auto pose = mycv::locateRectangle(camera, match.corners, 120, 80);
    if (pose) {
        auto objectToBase = frames.transform("camera", "base") * pose->objectToCamera;
        auto center = objectToBase.translation();
        auto worstPixelError = pose->reprojection.maxError;
    }
}
```

`model` 为 `PlanarTemplate`。每次都需检查本帧匹配是否成功，失败时该接口保留旧输出。物体系原点在矩形中心，x 向右，y 向下，四角按物体的左上、右上、右下、左下对应。旋转后仍按物体身份排列，不能按当前画面重新排序。彩色轮廓外接框与近似相似变换的跟踪框不能代替四个实测投影角点。若模板裁剪含背景或像素中心与物体边缘不重合，应先核对实际跨度。

输入尺寸与误差上限必须是有限正值。非凸、反向、非有限角点、位姿求解失败、角点深度非正或任一角点重投影误差超过门限时返回空。默认门限为 3 像素。单帧平面位姿可能有多解，近正视、小目标和远距离时尤其要独立检查方向。PnP 使用动态工作内存。

## 输入误差传播

[合成实验](../samples/spatial_error.cpp)使用 120 × 80 毫米矩形、800 像素焦距、零畸变和固定斜视姿态。每次只扰动一项，测量物体中心的三维欧氏误差。[原始数据](benchmarks/spatial-error.csv)包含旋转和重投影误差。

| 深度 | 角点噪声通过数 | 位置 P50 / P95 | 焦距偏大 1% | 两边长偏大 1% |
|---|---:|---:|---:|---:|
| 400 mm | 199/200 | 0.35 / 1.06 mm | 3.94 mm | 4.01 mm |
| 800 mm | 199/200 | 1.44 / 4.27 mm | 7.97 mm | 8.01 mm |
| 1200 mm | 199/200 | 3.17 / 9.48 mm | 11.98 mm | 12.00 mm |

角点噪声为每个坐标独立的零均值高斯扰动，标准差 0.25 像素。每档深度复用同一随机种子，分位数仅统计成功样本。焦距和尺寸偏差各为单次确定性实验。两边长同时偏大 1% 时，估计平移可以同样增大 1% 而保持相同的像素投影。因而即使重投影 RMS 接近零，也要用独立长度基准核对空间尺度。

```bash
cmake --build build/composition --target sample_spatial_error
build/composition/sample_spatial_error
```

## 工作平面与失效行为

[WorkPlaneLocator](../include/mycv/perception/work_plane.hpp) 先反解镜头畸变，再把相机射线转到工作系，与 z = `height` 的平面求交。倾斜桌面可将工作系的 xy 平面与桌面对齐。有厚度的物体应使用被观测特征所在的高度。单个像素无法确定未知深度。矫正图像需传入矫正后的内参及零畸变。

直接调用 `locate(pixel, timestamp)` 或传入 `TargetResult`。后者只使用有效观测的中心，透传时间戳。无效结果均不含位置。

| 状态 | 含义 |
|---|---|
| Located | 返回工作系三维点 |
| Lost | 没有有效跟踪结果 |
| InvalidRay | 像素无效或逆畸变不收敛 |
| Grazing | 单位射线与法向点积绝对值低于 minCosine，默认 10⁻⁶ |
| BehindCamera | 交点深度非正 |
| OutOfRange | 超出光心到交点的距离限制，或计算溢出 |

`maxDistance` 默认为 0，表示不限制。实际使用时根据工作距离和倾角设置限制。定位器不检查像素是否在视野内，也不判断机械臂是否可达。

## 合成验收

- [坐标与工作平面测试](../tests/test_work_plane.cpp)将 99 个已知点投影到带径向、切向畸变的相机，再反算工作平面坐标。分别以毫米和米运行，最大误差换算后为 0.00003238 和 0.00003067 毫米。另用手算点验证方向、平移和正负号。
- [手眼测试](../tests/test_hand_eye.cpp)覆盖三姿态、纯平移、单轴旋转和 15 个姿态的扰动实验。对板位姿施加幅值 0.0001 弧度和 0.02 毫米的分量扰动后，安装平移误差 0.037970 毫米，旋转误差 0.00005801 弧度，独立姿态的板原点误差 0.024391 毫米。
- [端到端示例](../samples/work_plane.cpp)使用 35 个已知板点和无噪声的投影像素，跟踪 12 帧，遮挡一帧时不输出位置，其余帧最大误差 0.000157 毫米。
- [内存审计](../tests/bench_memory.cpp)运行 `bench_memory --perception`。建树后连续 10,000 次更新末端、查询变换、构造定位器和定位，记录到的新增 C++ 堆分配为零。建树、手眼标定与图像处理未计入此项。

以上误差只描述合成数据。真机标定、时序偏差、独立实测点精度和可重复性留到 [P5](history.md#p5-集中实测清单) 验收。
