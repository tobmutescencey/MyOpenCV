# 相机标定与位姿估计

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

标定后可用 [io/calibration.hpp](../include/mycv/io/calibration.hpp) 保存内参与棋盘外参，参见[读写测试](../tests/test_calibration_io.cpp)。

[棋盘格相机标定](#棋盘格相机标定) · [相机模型与位姿估计](#相机模型与位姿估计) · [鲁棒位姿估计与三维坐标轴](#鲁棒位姿估计与三维坐标轴)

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

将 `--save` 放在方格边长之后，可在计算成功后保存内参和畸变参数。目标文件会被覆盖。下例使用每行 12 个、每列 10 个内角点，格长 16 mm。

```bash
./build/sample_calibrate 12 10 16 --save camera.txt train/*.ppm --validate validation/*.ppm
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
