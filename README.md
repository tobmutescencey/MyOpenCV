# MyOpenCV

面向机器人视觉的 C++17 静态库。提供相机几何、特征匹配、目标跟踪、姿态估计和低内存图像处理。可在没有 OpenCV 的环境中构建和运行独立测试。

[文档索引](docs/guide.md) · [构建与接入](docs/build.md) · [示例源码](samples/) · [性能报告](docs/benchmarks/README.md) · [技术路线](docs/roadmap.md)

## 快速开始

需要 CMake 3.16 或更高版本和支持 C++17 的编译器。在 Linux 仓库根目录运行下列命令。示例使用合成数据，无需相机、窗口或视频文件。

```bash
cmake -S . -B build/headless -DCMAKE_BUILD_TYPE=Release \
  -DMYCV_GUI=OFF -DMYCV_FFMPEG=OFF -DMYCV_BUILD_COMPARE_TESTS=OFF
cmake --build build/headless --target sample_planar_motion test_odometry -j4
./build/headless/sample_planar_motion
(cd build/headless && ctest -R '^test_odometry$' --output-on-failure)
```

[平面运动示例](docs/planar-motion.md)模拟固定相机观察移动目标。最后一帧给出目标速度和 300 ms 后的预测位置，单位分别为 mm/s 和 mm。

```text
frame 30  v=(60.00, -30.00) mm/s  +300 ms=(78.00, -39.00) mm
```

[test_odometry](tests/test_odometry.cpp) 单独验证移动相机的合成轨迹。需要完整测试、图像处理示例或链接到自己的程序时，参阅[构建指南](docs/build.md)。

## 视觉导航

| 手里的数据 | 需要的结果 | 入口 |
|---|---|---|
| 标定图像或已知三维点与像素对应关系 | 相机内参、畸变、相对位姿 | [相机标定与 PnP](docs/camera.md) |
| 已标定相机、已知平面和像素 | 平面坐标及目标速度 | [工作平面定位](docs/spatial.md#工作平面与失效行为) · [运动估计](docs/planar-motion.md#运动估计) |
| 连续图像中的已匹配点轨迹 | 相机相对位姿与中心轨迹 | [单目视觉里程计](docs/geometry.md#单目视觉里程计) |
| 相机姿态与陀螺仪读数 | 姿态融合、时差与零偏估计 | [视觉与惯性姿态融合](docs/attitude.md) |

单目里程计使用固定稀疏地图，初始两帧的相机中心距离为一个长度单位。调用方提供点轨迹和实际尺度。场地分区、任务顺序、路径规划与底盘通信由应用工程维护。

## 图像处理与感知

| 任务 | 文档 |
|---|---|
| 管理图像、ROI、外部像素与临时缓冲区 | [矩阵与内存](docs/core.md) · [内存预算](docs/performance.md) |
| 处理颜色、滤波、边缘、轮廓或逐行输入 | [图像处理](docs/imgproc.md) · [流式处理](docs/streaming.md) |
| 提取特征、匹配图像、跟踪运动 | [角点与拼接](docs/features.md) · [光流与视频防抖](docs/tracking.md) |
| 框选纹理目标或识别颜色标记 | [目标标记与跟踪](docs/perception.md) · [无窗口回放](docs/perception.md#纹理目标无窗口回放) |
| 读写图像和视频、接入摄像头 | [输入输出与设备](docs/io.md) · [可选依赖](docs/build.md#构建选项) |

## 开发与许可

公共入口为 [mycv/mycv.hpp](include/mycv/mycv.hpp)，CMake 目标为 `mycv`。支持范围见[接口索引](docs/guide.md#接口索引)和[与 OpenCV 的差异](docs/guide.md#和-opencv-的差异)。开发前可查阅[架构设计](docs/architecture.md)与[测试说明](docs/build.md#编译与测试)。

采用 [MIT 许可证](LICENSE)。可选依赖和算法参考见[第三方说明](THIRD_PARTY.md)。
