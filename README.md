# MyOpenCV

MyOpenCV 是面向资源受限平台的 C++17 视觉库。它支持借用外部像素、提前查询临时内存需求，并用固定工作区执行逐行处理。开发者可以在接入设备前估算一条处理链需要多少 RAM。

[文档索引](docs/guide.md) · [构建与接入](docs/build.md) · [架构设计](docs/architecture.md) · [验收目标与进度](docs/roadmap.md)

**STM32F407ZGT6 已完成无摄像头实机验证。** 168 MHz 零堆固件用 TIM2 定时送入 320×240 YUYV 合成数据，DMA2 交替写入两条行缓冲。15、20、25、30 FPS 四档各测两轮，每轮 100 帧全部通过。另做的故障注入验证了丢弃残帧和下一帧恢复。真实摄像头采集与长期稳定性仍待验证。

[板级构建与复测](platforms/stm32f407/README.md) · [逐行输入格式](docs/graph.md#摄像头逐行输入) · [内存核算](docs/performance.md#f407-定时器固件的内存核算) · [v0.2 进度](docs/roadmap.md#下一阶段的开发顺序)

[v0.3 预算调度示例](docs/graph.md#按内存预算选择执行方式)展示如何让同一张图根据可用工作区在整帧、逐行和全宽横条分块之间选择。可用 [MIN_COST](docs/graph.md#性能代价模型) 比较预算内的候选方案，查看[实测延迟](docs/benchmarks/graph-cost.md)。用 [optimizeFusion](docs/graph.md#全局融合边界选择) 在初始化时比较原图和共享重复计算后的图，选择融合边界，见[四组对照实测](docs/benchmarks/graph-fusion.md)。

## 快速开始

需要 CMake 3.16 或更高版本和支持 C++17 的编译器。在 Linux 仓库根目录运行下列命令。示例使用合成数据，无需相机、窗口或视频文件。

```bash
cmake -S . -B build/headless -DCMAKE_BUILD_TYPE=Release \
  -DMYCV_GUI=OFF -DMYCV_FFMPEG=OFF -DMYCV_BUILD_COMPARE_TESTS=OFF
cmake --build build/headless --target sample_row_pipeline sample_graph_join test_graph_stream test_gray_source -j4
./build/headless/sample_row_pipeline
./build/headless/sample_graph_join
(cd build/headless && ctest -R '^test_(graph_stream|gray_source)$' --output-on-failure)
```

两个示例都使用 640×480 合成输入。下表是桌面构建结果，可用上面的命令在本机核对。

| 示例 | 处理过程 | 内存读数 |
|---|---|---|
| [逐行提取连通域](samples/row_pipeline.cpp) | 灰度、高斯、阈值、腐蚀、膨胀，再统计质心 | 输入行、滤波和连通域共用 32,379 B Arena |
| [灰度差分与形态学梯度](samples/graph_join.cpp) | 灰度减平滑结果，以及两次平滑后膨胀减腐蚀 | 工作区上界分别为 3,262 B 和 6,541 B，各含一个等待槽 |

两项统计范围不同，均未计入对象、调用栈和回调保留的结果。评估整机 RAM 时请按[设备预算清单](docs/performance.md#如何验证设备预算)逐项核对。

## 选择处理方式

| 需求 | 从这里开始 |
|---|---|
| 接入相机缓冲区，明确像素所有权 | [外部像素与图像视图](docs/core.md#只读与可写图像视图) |
| 单独调用算子，预分配输出与临时空间 | [图像处理](docs/imgproc.md) · [查询内存需求](docs/core.md#查询内存需求) |
| 逐行输入，限制滑动窗口大小 | [行流水线](docs/streaming.md#可组合的逐行预处理) |
| 查询整帧与多路流的独立预算、工作区组成和调度深度 | [资源报告](docs/graph.md#查询资源与检查预算) |
| 分支共享上游结果，按行汇合或保留整帧 | [计算图与执行方式](docs/graph.md) |
| 验证分配次数、数值误差和设备性能 | [性能测试](docs/performance.md) · [平台记录](docs/platform.md) |

算法、光流与相机几何示例见[任务索引](docs/guide.md#选择入口)。开发者可查阅[优化案例](docs/optimizations.md)和[九项阶段性验收目标](docs/roadmap.md#阶段性技术目标)。

## 应用模块迁移

目标跟踪、标记识别、姿态融合、里程计、手眼标定、工作平面和伺服已迁至同级项目 `MyRobotics`。使用这些接口的程序改为链接 `myrobotics` 并包含 `<myrobotics/myrobotics.hpp>`。原模块头路径和 `mycv` 命名空间保留。通用视觉代码仍链接 `mycv`，无需 MyRobotics。

## 开发与许可

公共入口为 [mycv/mycv.hpp](include/mycv/mycv.hpp)，CMake 目标为 `mycv`。支持范围见[接口索引](docs/guide.md#接口索引)和[与 OpenCV 的差异](docs/guide.md#和-opencv-的差异)。开发前可查阅[架构设计](docs/architecture.md)与[测试说明](docs/build.md#编译与测试)。

采用 [MIT 许可证](LICENSE)。可选依赖和算法参考见[第三方说明](THIRD_PARTY.md)。
