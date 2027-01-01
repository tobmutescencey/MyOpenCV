# 硬件后端与嵌入式部署

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

以下记录对应文中指定的提交和硬件。当前版本的测试数量随构建选项和可选依赖变化。

## 硬件抽象层的演进方向

当前灰度和梯度运算已有[行内核分发](../src/imgproc/row_kernels.cpp)与[NEON 实现](../src/imgproc/row_neon.hpp)。`RowBackend` 用于选择支持的流水线后端。统一 HAL 仍在规划中。

建议先让上层只声明像素类型、通道顺序、有效宽度、允许的地址重叠和数值规则。由底层选择标量、NEON 或已有的 x86 实现。先核对灰度、阈值、高斯、Sobel、形态学与定点缩放，再根据热点决定是否优化汉明距离、点积和矩阵乘法。每个内核都应测试窄行、非对齐起点、向量长度前后一列及尾部，核对[定点精度与缓存成本](performance.md#定点与缓存优化)。

## 嵌入式验证计划

下列设备是后续验证目标。树莓派 5 的历史结果仅适用于下文记录的构建。

| 目标设备 | 优先验证 | 应保留的证据 |
|---|---|---|
| Raspberry Pi Zero 2 W | ARM Linux 上的相机输入、NEON、缓存与持续处理 | 同机标量对照、P95/P99、温度与频率、掉帧统计 |
| ESP32-S3 | 借用采集缓冲、固定 Arena、最小逐行链路 | 内外部 RAM 分项、缓冲归还时机、初始化与稳态分配记录 |
| STM32H7 | DMA、定点与 DSP 内核，裸机或 RTOS 调用 | 链接映射、任务栈峰值、缓存同步、每帧周期与结果误差 |

MCU 首先验证采集到输出的最小闭环。以[逐行示例](../samples/row_pipeline.cpp)为参考，只选择所需算子，分别核算设备缓冲和算法内存。参见[构建边界](build.md#嵌入式裁剪边界)。

## 树莓派 5 原生验证

在树莓派 5 Model B Rev 1.1（AArch64、Debian 13、GCC 14.2、OpenCV 4.10）上，对版本 `a0b73f0` 执行以下命令。Release 无窗口构建通过 67/67 项测试，包括逐行后端对拍和伺服闭环。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMYCV_GUI=OFF -DMYCV_FFMPEG=OFF
cmake --build build -j4
ctest --test-dir build -j2 --output-on-failure
cmake --build build --target sample_row_pipeline_bench sample_capture sample_servo -j4
build/sample_row_pipeline_bench
build/sample_servo
```

[逐行基准](../samples/row_pipeline_bench.cpp)使用 640×480 合成 BGR 图，执行灰度转换、高斯滤波、二值化、腐蚀和膨胀。预热 10 帧后统计 120 帧，不含采集和解码。

| 后端 | P50 (ms) | P95 (ms) | 工作区峰值 (B) | 抽样校验和 |
|---|---:|---:|---:|---:|
| Scalar | 0.451 | 0.454 | 4576 | 303189900 |
| NEON | 0.446 | 0.449 | 4576 | 303189900 |

两组抽样校验和与 x86-64 上的 Scalar、AVX2 一致。Scalar 允许编译器自动向量化。此次整条流水线的耗时差异很小，单次测量不足以确认稳定加速。

在树莓派 5 上连接 Sonix USB 2.0 Camera 后运行 `build/sample_capture --bench`。该模式请求 /dev/video0 的 640×480、30 FPS 视频，预热 10 帧后测量 300 帧，不保存图像。实测 YUYV 输入为 29.93 FPS，应用收到相邻帧的间隔 P50 为 32.03 ms、P95 为 36.02 ms、最大为 36.06 ms，没有超过 1.5 倍标称帧周期的间隔。BGR 转灰度 P95 为 0.286 ms。帧间隔无法直接反映驱动丢帧数或曝光到应用的端到端延迟。

### USB 摄像头红色圆形标记跟踪

运行 `build/sample_capture --track-red`，在 640×480 实拍画面中筛选红色圆形标记。首次只在存在唯一候选时锁定。锁定后在预测位置附近关联，最多允许连续缺失 5 帧。超过此限后，重新运行程序即可开始一次新的跟踪。程序处理 300 帧并输出检测、跟踪、重捕获和候选溢出统计，不保存画面。

树莓派 5 首次运行测得 29.24 FPS，检测和关联阶段 P95 为 1.54 ms。当次实拍没有检出符合条件的标记。同机运行合成标记示例报告 96 帧正确跟踪和 23 次重捕获，实拍跟踪精度仍待用实体标记验证。
