# 双视图几何与视觉里程计

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

单目里程计需要已匹配点轨迹。可先看[合成轨迹测试](../tests/test_odometry.cpp)，再查阅初始化、尺度和失效约定。

[双视图对极几何](#双视图对极几何) · [双目块匹配](#双目块匹配) · [单目视觉里程计](#单目视觉里程计) · [光束法平差](#光束法平差)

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
