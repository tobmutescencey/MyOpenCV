# 棋盘定位与平面运动估计

[无窗口示例](../samples/planar_motion.cpp)用已知位姿投影 12 × 10 个内角点，再从像素恢复棋盘位姿、目标位置和运动速度。它只需 C++17 和 MyOpenCV。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMYCV_BUILD_COMPARE_TESTS=OFF
cmake --build build --target sample_planar_motion test_desk_motion bench_planar_motion
./build/sample_planar_motion
ctest --test-dir build -R '^test_desk_motion$' --output-on-failure
./build/tests/bench_planar_motion
```

第 30 帧的位置为 (60, −30) mm，速度为 (60, −30) mm/s，向前推算 300 ms 得到 (78, −39) mm。示例用合成投影代替摄像头输入。接入实机时只在初始化阶段求一次棋盘位姿，每帧传入跟踪中心和采集时间。

## 从棋盘到毫米坐标

1. 给 [locateChessboard](../include/mycv/perception/rectangle_pose.hpp) 传相机模型、每行和每列内角点数、方格边长及按行排列的像素。每个方向至少 3 个内角点。使用原图时保留畸变参数，使用矫正图时传对应的新内参和零畸变。
2. 棋盘中心为原点，列递增为 +X，行递增为 +Y。第 (i, j) 个点对应 ((i − (列数 − 1)/2) × 边长, (j − (行数 − 1)/2) × 边长, 0)。对称棋盘可能出现 180° 翻转。需要跨次复用坐标系时，先按固定物理标记统一角点顺序。
3. 位姿将棋盘坐标变换到相机坐标。对它调用 `inverse()` 后传给 [WorkPlaneLocator](../include/mycv/perception/work_plane.hpp)。用毫米指定边长，结果即为毫米。物体离开标定平面会产生视差。相机移动后必须重新求平面位姿。
4. 返回值按值持有位姿与重投影统计。角点缺失、非有限、解算失败、角点在相机后方或 RMS 超过阈值时返回空。默认阈值为 0.6 px。尺寸、边长、相机参数和阈值须有效。重投影误差不能代替直尺验证。

## 运动估计

每个目标单独持有一个 [PlanarMotion](../include/mycv/perception/planar_motion.hpp)。使用连续的秒时间戳，丢失时调用 `update(std::nullopt, time)`。换目标、换坐标系时调用 `reset()`。时间重复、倒退或间隔大于 0.2 s 时，当前有效点作为新序列首点。非有限输入抛出异常。

| 项目 | 默认行为 |
|---|---|
| 位置和速度 | 每轴独立匀速卡尔曼滤波，位置测量标准差 1 mm，过程加速度标准差 1200 mm/s² |
| 加速度 | 速度差分后按 0.15 s 时间常数平滑，单位 mm/s² |
| 输出 | 第 5 个连续有效点开始返回估计。匀速预测公式为 `p + v * t` |
| 历史 | 保留最近 3 s，最多 512 点。实例持有队列，更新后需重新获取元素引用 |
| 误差 | 找到最接近 300 ms 前的预测，与当前原始位置比较欧氏距离。时间差须小于 25 ms，无匹配时为空 |

预测只使用速度。急停、急转和长时间外推会放大误差。示例层负责绘图、相机文件与网络传输，滤波轨迹保存在实例内存中，失锁即清空。

## 性能基线

[基准程序](../tests/bench_planar_motion.cpp)单线程运行，模拟 30 Hz 时间戳。下表为 Release 构建连续三次运行的平均每次操作耗时的中位数，单位 ns。每次有效输出包含一次 300 ms 外推。测试范围限于运动估计，未计入采集、图像处理、平面定位、绘制和传输。

| 平台 | 构造、5 帧和析构 | 稳态单帧 | 一次失锁和 5 帧恢复 |
|---|---:|---:|---:|
| Intel Core Ultra 7 356H，Clang 21.1.8 | 589.2 | 128.9 | 447.2 |
| Raspberry Pi 5，AArch64，GCC 14.2 | 378.9 | 110.2 | 325.0 |

构造和恢复各循环 20,000 次。稳态先预热 300 帧，再计时 500,000 帧。两端校验和均为 81234386.460。不同平台的编译器、频率和后台负载会影响结果。
