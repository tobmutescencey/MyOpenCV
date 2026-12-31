# MyOpenCV

MyOpenCV 是面向机器人应用的 C++17 轻量机器视觉框架，重点是实时性、低开销、易用性和模块组合。应用开发者可以从标记目标和连续跟踪开始，算法开发者可以直接使用矩阵、图像处理、空间几何与固定工作区接口。核心库独立构建，OpenCV 仅用于可选对照与基准。

[设计理念与架构实践](docs/architecture.md) · [接口与算法指南](docs/guide.md) · [示例程序](samples/) · [性能与内存报告](docs/benchmarks/README.md) · [技术路线](docs/roadmap.md)

## 从标记物体开始

[上手指南](docs/perception.md) 演示如何在首帧单击彩色几何标记或框选有纹理的工件，跟踪它的像素位置，保存模板并在另一段视频中重新定位。无窗口应用可直接提供点击坐标或矩形。失锁时没有有效位置。空间定位和机械臂控制还需标定和独立验证。

```cpp
#include <mycv/perception.hpp>

mycv::ObjectTracker tracker;
if (tracker.selectAt(firstFrame, {80, 60})) {
    auto result = tracker.update(nextFrame);
    if (result.valid()) {
        auto pixel = result.track->center;
    }
}
```

[空间定位示例](docs/spatial.md)演示如何用虚拟标定板求解手眼变换，将跟踪像素映射到机械臂基座下的工作平面。

[机械臂跟随仿真](docs/servo.md)将相机、跟踪、工作平面定位和三轴位置伺服组成闭环，无需硬件即可回放遮挡和恢复。

## 可复用的算法模块

[棋盘定位与平面运动估计](docs/planar-motion.md)提供无窗口示例和失锁处理说明。

| 接口 | 输入 | 输出 |
|---|---|---|
| `locateChessboard` | 相机模型、内角点规格、方格边长、角点 | 棋盘位姿与重投影误差 |
| `PlanarMotion::update` | 可选平面位置（mm）、时间（s） | 滤波位置、速度、加速度及预测误差 |

[组合检测器、跟踪器和输出](docs/perception.md#组合检测器跟踪器和输出) 支持灰度或彩色几何标记、固定候选容量、分阶段计时和超限诊断。

[HSV 颜色筛选](docs/guide.md#hsv-转换与颜色筛选)支持跨零色相和 BGR 直接生成掩膜。行流水线支持[后端选择、自定义行算子与可选计时](docs/guide.md#后端选择与自定义行算子)。通过[执行计划](docs/guide.md#执行计划与内存预算)可预估流水线延迟和工作区容量。采集端可用 [RowPipeline](docs/guide.md#可组合的逐行预处理) 串联灰度转换、滤波、二值化和形态学操作，再通过 [ComponentStream](docs/guide.md#逐行输入与帧尾处理) 逐行提交灰度数据并复用输入行。固定阈值无需整帧像素缓冲，局部阈值按窗口半径缓存像素行。

[流式连通域分析](docs/guide.md#流式连通域分析)和[逐行几何标记检测](docs/guide.md#逐行几何标记检测)，支持四档按需统计、固定阈值、局部自适应阈值和[形状质量筛选](docs/guide.md#标记质量与遮挡实验)，整帧接口的工作区容量只随图像宽度增长。基础算子包括[直线与椭圆拟合](docs/guide.md#直线与椭圆拟合)和[轮廓筛选与形状描述](docs/guide.md#轮廓筛选与形状描述)。

相机标定与三维几何支持[特征点与矫正图像对齐](docs/guide.md#让特征点与矫正图像对齐)。

[模式匹配与视觉追踪](docs/matching-tracking.md)已完成合成基线，涵盖[灰度模板定位](docs/guide.md#灰度模板定位)、[归一化相关与金字塔搜索](docs/guide.md#归一化相关与金字塔搜索)、[边缘形状匹配](docs/guide.md#边缘形状匹配)、[平面目标定位](docs/guide.md#平面目标定位)、[单目标连续跟踪](docs/guide.md#单目标连续跟踪)和[多目标重捕获](docs/guide.md#失锁重捕获与多目标追踪)。

## 快速开始

需要 CMake 3.16 及以上版本和支持 C++17 的编译器。以下命令在 Linux 下从仓库根目录运行。

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel
(cd build/release && ctest --output-on-failure)
```

构建产物为静态库 `libmycv.a`。如果只需要库，可在配置时加上 `-DBUILD_TESTING=OFF`。没有 OpenCV 时仍可运行独立测试。

### 处理第一张图像

下面的程序读取仓库自带的彩色 PPM，转换为灰度并降采样，再用 3×3 中值滤波去除孤立噪声。将代码保存为应用项目中的 `main.cpp`。

```cpp
#include <mycv/mycv.hpp>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    auto frame = mycv::imread(argv[1]);
    if (frame.empty() || frame.type != mycv::U8C3) return 2;

    auto gray = mycv::pyrDownGray(frame);
    auto result = mycv::medianBlur(gray, 3);
    mycv::imwrite(argv[2], result);
}
```

把 MyOpenCV 源码放在应用的 `MyOpenCV/` 子目录，在 `main.cpp` 旁创建 `CMakeLists.txt`。链接 `mycv` 目标即可继承头文件路径和依赖。

```cmake
cmake_minimum_required(VERSION 3.16)
project(GrayDemo LANGUAGES CXX)
add_subdirectory(MyOpenCV EXCLUDE_FROM_ALL)
add_executable(gray main.cpp)
target_compile_features(gray PRIVATE cxx_std_17)
target_link_libraries(gray PRIVATE mycv)
```

在应用目录中运行以下命令，输出为半分辨率的灰度图。

```bash
cmake -S . -B build -DBUILD_TESTING=OFF
cmake --build build --target gray
./build/gray MyOpenCV/data/test_color.ppm build/result.pgm
```

## 可以用它做什么

| 任务 | 主要接口 | 示例与说明 |
|---|---|---|
| 矩阵计算 | `Mat`、ROI、逐元素运算、GEMM、LU、QR、SVD | [矩阵基础操作](docs/guide.md#矩阵基础操作) |
| 图像处理 | 色彩转换、滤波、缩放、形态学、轮廓、Canny | [滤波函数选择](docs/guide.md#imgproc--滤波函数选择) |
| 特征与拼接 | Shi–Tomasi、Harris、BRIEF、ORB、单应矩阵、RANSAC | [双图拼接](docs/guide.md#双图自动拼接) |
| 标定与位姿 | 棋盘格标定、投影、PnP、鲁棒位姿估计 | [相机模型](docs/guide.md#相机模型与位姿估计) |
| 双视图几何 | 对极线、八点法、位姿恢复、三角测量、整数视差与深度 | [对极几何](docs/guide.md#双视图对极几何)、[双目块匹配](docs/guide.md#双目块匹配) |
| 姿态融合 | 相机与 IMU [安装旋转、时钟与零偏联合标定](docs/guide.md#相机与-imu-联合标定)、[大时差搜索](docs/guide.md#大时差搜索与周期运动歧义)、在线零偏跟踪和视觉恢复 | [合成姿态回放](docs/guide.md#合成姿态回放) |
| 单目里程计 | 双帧初始化、稀疏地图跟踪、相机中心轨迹 | [单目视觉里程计](docs/guide.md#单目视觉里程计) |
| 光束法平差 | 固定内参，联合优化多帧位姿与三维点 | [联合优化](docs/guide.md#光束法平差) |
| 视频处理 | 金字塔 LK 光流、全局运动估计、在线防抖 | [防抖示例](docs/guide.md#视频防抖) |
| 输入输出 | PGM、PPM、JPEG、摄像头、视频文件、窗口预览 | [视频文件读写](docs/guide.md#本地视频文件读写) |

示例程序按需构建。例如安装 FFmpeg 开发库后，可以将视频防抖并导出到新文件。当前仅处理视频画面，不保留音轨。

```bash
cmake --build build/release --target sample_video
./build/release/sample_video input.mp4 stable.mp4 --stabilize
```

## 内存与计算后端

MyOpenCV 按数据的使用时间分开管理图像、算子临时区和跨帧缓存。算子共享行调度，各自保留边界处理和舍入规则。[与传统实现的对比](docs/architecture.md#与传统实现的对比)列出了各方案的适用条件。[720p 处理示例](docs/architecture.md#一段可运行的预算验证)展示了融合降采样和方框滤波如何共用 26,880 字节临时区。

- [Mat::wrap](docs/guide.md#借用外部像素) 可直接读写外部图像缓冲区，支持行填充。独立光流使用[外部金字塔、固定工作空间和预留的输出向量](docs/guide.md#首次跟踪的存储准备)时，三种测试尺寸从首次跟踪起均未观测到新增 C++ 堆申请。
- [工作空间](docs/guide.md#复用临时缓冲区)支持动态缓存和外部固定缓冲，可限制方框滤波、缩放、融合降采样及稀疏光流的临时向量用量。每路视频单独使用一个防抖实例，调用 `process(frame, dst)` 可复用输出。[防抖外部存储](docs/guide.md#防抖外部存储)可指定两帧灰度金字塔的像素区，另传固定 Workspace 限制降采样和光流的临时向量。
- [行流水线](docs/guide.md#行流水线)用环形缓存保存滤波需要的行。`pyrDownGray` 融合灰度转换和降采样，省去整幅中间灰度图。
- [角点候选筛选](docs/benchmarks/README.md#按空间分布提前筛选角点)利用强峰之间的距离提前排除弱点。720p 合成切镜时，防抖调用的新增峰值从 1,230,880 降至 198,688 字节。密集同分峰按[同行区间](docs/benchmarks/memory.md#同分角点区间)保存。
- [ORB 逐行选点](docs/benchmarks/README.md#orb-逐行选点)只在 FAST 候选位置计算 Harris 分数，每层按配额保留最强点。
- [Canny 边缘连接](docs/benchmarks/README.md#canny-八邻域连接)借用标记图记录搜索路径。720p 随机纹理的额外分配峰值从 6.91 MiB 降至 0.91 MiB。
- [标量与 SIMD](docs/guide.md#标量与-simd-行内核)共用边界规则。x86-64 上的 GCC 和 Clang 构建可按 CPU 能力和行宽选择 AVX2 灰度、Sobel 和双向梯度内核。短行和尾部使用标量公式。

下表为 Intel Core Ultra 7 356H、GCC 15.2 Release、单线程 1280×720 的 P50。各行对比同一算子的优化前后版本，复用输出。输入、原始样本和 P95 见各项报告。

| 算子 | 优化前 | 优化后 |
|---|---:|---:|
| [BGR 转灰度](docs/benchmarks/README.md#标量与-simd-行内核) | 0.428 ms | 0.081 ms |
| [横向 Sobel，8U 输出](docs/benchmarks/README.md#单方向-sobel) | 0.390 ms | 0.077 ms |
| [灰度 3×3 中值滤波](docs/benchmarks/README.md#中值滤波) | 20.018 ms | 0.208 ms |
| [灰度 5×5 中值滤波](docs/benchmarks/README.md#中值滤波) | 19.066 ms | 16.140 ms |

## 构建选项

通过 `-D选项名=ON` 或 `OFF` 配置。JPEG 和 SDL2 由 CMake 自动检测。Linux 摄像头采集使用 V4L2，窗口预览需要 SDL2。

| 选项 | 默认 | 用途 |
|---|---|---|
| `MYCV_SIMD` | ON | 启用受支持的手写 SIMD 内核。关闭后编译器仍可能自动向量化 |
| `MYCV_OPENMP` | ON | 检测 OpenMP，用于部分循环的并行处理和向量化 |
| `MYCV_GUI` | ON | 检测 SDL2 并启用窗口与交互选框。关闭后仍可使用代码标记和跟踪 |
| `MYCV_FFMPEG` | ON | 通过 pkg-config 检测 FFmpeg，启用本地视频文件读写 |
| `MYCV_BUILD_COMPARE_TESTS` | ON | 找到 OpenCV 时启用结果对照测试 |
| `MYCV_BUILD_BENCH` | OFF | 构建性能测试程序 `bench`，需要 OpenCV |
| `MYCV_MEMORY_STATS` | OFF | 统计 Mat 缓冲区和角点筛选存储，测试目标为 `test_memory_stats` |

[构建与测试指南](docs/guide.md#编译与测试)列出了内存统计和基准命令。[专项内存报告](docs/benchmarks/memory.md)对比 VGA、720p 和 1080p 下的 Mat 缓冲区与 C++ 动态分配峰值，覆盖常用算子、光流和视频防抖。

## 支持范围与许可

当前重点是让开发者用可组合的感知模块完成机器人视觉任务，同时控制延迟与内存。嵌入式设备上的内存上限和长时间运行表现仍待验证。接口支持的类型、边界模式和误差范围见[与 OpenCV 的差异](docs/guide.md#和-opencv-的差异)。

项目采用 [MIT 许可证](LICENSE)。可选依赖和算法参考见[第三方说明](THIRD_PARTY.md)。
