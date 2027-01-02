# 硬件后端与嵌入式部署

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

以下记录对应文中指定的提交和硬件。当前版本的测试数量随构建选项和可选依赖变化。

## STM32F407ZGT6 裸机验证

在没有相机的条件下，F407 用合成行验证计算图、内存和处理时序。四路输出为平滑灰度、腐蚀结果、亮区掩膜和膨胀结果。固件对每个完整帧核对四路行数与像素和。另有[移动矩形检测固件](../platforms/stm32f407/README.md#移动矩形检测)，在同一块板上对每个完整帧核对连通域数量、面积、包围框和质心。

| 要核对的问题 | 实测范围 | 证据 |
|---|---|---|
| 如何输入相机格式 | Gray8、YUYV、UYVY、RGB565 大小端和 BGR888，逐行输入 | [格式及各项周期](../platforms/stm32f407/README.md#逐行输入格式实测) |
| 启动是否分配 | 审计固件在 main 前观察到一次申请，零堆固件六阶段均为零。已注入分配请求和工作区不足 | [零堆构建](../platforms/stm32f407/README.md#零堆构建) |
| 缓冲区何时可归还 | DMA2 普通模式，软件交替写两个槽。100 帧共 24,000 行，测试了取消、重传和拒绝覆写 | [DMA 双缓冲自检](../platforms/stm32f407/README.md#dma-双缓冲自检) |
| 固定行频下是否丢帧 | TIM2、168 MHz、320×240 YUYV、预生成输入。15、20、25、30 FPS 各 100 帧通过，复位测两轮，另测强制丢帧及恢复 | [定时器测试与原始数据](../platforms/stm32f407/README.md#定时器模拟连续采集) |

复测前先选[固件配置](../platforms/stm32f407/README.md#选择验证配置)，再核对[存储口径](performance.md#f407-定时器固件的内存核算)。默认 16 MHz 合成 BGR 自检、168 MHz 两帧计时、连续 DMA 和固定行频测试的负载不同。最后一项的 FPS 是输入设定值，不能外推真实摄像头的持续处理能力。

## 硬件抽象层的演进方向

当前灰度和梯度运算已有[行内核分发](../src/imgproc/row_kernels.cpp)与[NEON 实现](../src/imgproc/row_neon.hpp)。`RowBackend` 用于选择支持的流水线后端。F407 的[阈值和掩膜内核](../src/imgproc/mask_row.hpp)及 [YUV422 亮度提取](../src/imgproc/row_pipeline.cpp)按编译目标选择路径。板级 `PROBE_DSP_SUM` 仅控制校验回调的求和方式。统一 HAL 仍在规划中。

建议先让上层只声明像素类型、通道顺序、有效宽度、允许的地址重叠和数值规则。由底层选择标量、NEON 或已有的 x86 实现。先核对灰度、阈值、高斯、Sobel、形态学与定点缩放，再根据热点决定是否优化汉明距离、点积和矩阵乘法。每个内核都应测试窄行、非对齐起点、向量长度前后一列及尾部，核对[定点精度与缓存成本](performance.md#定点与缓存优化)。

## 嵌入式验证计划

下列设备是后续验证目标。树莓派 5 的历史结果仅适用于下文记录的构建。

| 目标设备 | 优先验证 | 应保留的证据 |
|---|---|---|
| Raspberry Pi Zero 2 W | ARM Linux 上的相机输入、NEON、缓存与持续处理 | 同机标量对照、P95/P99、温度与频率、掉帧统计 |
| ESP32-S3 | 借用采集缓冲、固定 Arena、最小逐行链路 | 内外部 RAM 分项、缓冲归还时机、初始化与稳态分配记录 |
| STM32F407ZGT6 | 从定时器合成输入扩展到真实 DCMI 摄像头与硬件双缓冲 | 核对帧号、同步、缓冲区归还和覆盖，复测最坏处理时间 |
| STM32H7 | DMA、定点与 DSP 内核，裸机或 RTOS 调用 | 链接映射、任务栈峰值、缓存同步、每帧周期与结果误差 |

MCU 首先验证采集到输出的最小闭环。以[逐行示例](../samples/row_pipeline.cpp)为参考，只选择所需算子，分别核算设备缓冲和算法内存。参见[构建边界](build.md#嵌入式裁剪边界)。

## 树莓派 5 原生验证

[计算图与内存预算实测](benchmarks/pi5-runtime.md)记录了四路径同机对照、128 KiB 受限处理和 3,600 帧 USB 采集。下文保留早期版本的基线。

在树莓派 5 Model B Rev 1.1（AArch64、Debian 13、GCC 14.2、OpenCV 4.10）上，对版本 `a0b73f0` 执行以下命令。Release 无窗口构建通过 67/67 项测试，包括逐行后端对拍和伺服闭环。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMYCV_GUI=OFF -DMYCV_FFMPEG=OFF
cmake --build build -j4
ctest --test-dir build -j2 --output-on-failure
cmake --build build --target sample_row_pipeline_bench sample_capture -j4
build/sample_row_pipeline_bench
```

[逐行基准](../samples/row_pipeline_bench.cpp)使用 640×480 合成 BGR 图，执行灰度转换、高斯滤波、二值化、腐蚀和膨胀。预热 10 帧后统计 120 帧，不含采集和解码。

| 后端 | P50 (ms) | P95 (ms) | 工作区峰值 (B) | 抽样校验和 |
|---|---:|---:|---:|---:|
| Scalar | 0.451 | 0.454 | 4576 | 303189900 |
| NEON | 0.446 | 0.449 | 4576 | 303189900 |

两组抽样校验和与 x86-64 上的 Scalar、AVX2 一致。Scalar 允许编译器自动向量化。此次整条流水线的耗时差异很小，单次测量不足以确认稳定加速。

在树莓派 5 上连接 Sonix USB 2.0 Camera 后运行 `build/sample_capture --bench`。该模式请求 /dev/video0 的 640×480、30 FPS 视频，预热 10 帧后测量 300 帧，不保存图像。实测 YUYV 输入为 29.93 FPS，应用收到相邻帧的间隔 P50 为 32.03 ms、P95 为 36.02 ms、最大为 36.06 ms，没有超过 1.5 倍标称帧周期的间隔。BGR 转灰度 P95 为 0.286 ms。帧间隔无法直接反映驱动丢帧数或曝光到应用的端到端延迟。
