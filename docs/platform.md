# 树莓派验证记录

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

以下记录对应文中指定的提交和硬件。当前版本的测试数量随构建选项和可选依赖变化。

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
