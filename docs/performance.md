# 内存预算与性能测量

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

先按图像尺寸和输入生命周期估算存储，再在目标平台测耗时。详细数据见[性能基线](benchmarks/README.md)和[内存报告](benchmarks/memory.md)。

## 内存与计算后端

MyOpenCV 按数据的使用时间分开管理图像、算子临时区和跨帧缓存。算子共享行调度，各自保留边界处理和舍入规则。[与传统实现的对比](architecture.md#与传统实现的对比)列出了各方案的适用条件。[720p 处理示例](architecture.md#一段可运行的预算验证)展示了融合降采样和方框滤波如何共用 26,880 字节临时区。

- [Mat::wrap](core.md#借用外部像素) 可直接读写外部图像缓冲区，支持行填充。独立光流使用[外部金字塔、固定工作空间和预留的输出向量](tracking.md#首次跟踪的存储准备)时，三种测试尺寸从首次跟踪起均未观测到新增 C++ 堆申请。
- [工作空间](core.md#复用临时缓冲区)支持动态缓存和外部固定缓冲，可限制方框滤波、缩放、融合降采样及稀疏光流的临时向量用量。每路视频单独使用一个防抖实例，调用 `process(frame, dst)` 可复用输出。[防抖外部存储](tracking.md#防抖外部存储)可指定两帧灰度金字塔的像素区，另传固定 Workspace 限制降采样和光流的临时向量。
- [行流水线](core.md#行流水线)用环形缓存保存滤波需要的行。`pyrDownGray` 融合灰度转换和降采样，省去整幅中间灰度图。
- [角点候选筛选](benchmarks/README.md#按空间分布提前筛选角点)利用强峰之间的距离提前排除弱点。720p 合成切镜时，防抖调用的新增峰值从 1,230,880 降至 198,688 字节。密集同分峰按[同行区间](benchmarks/memory.md#同分角点区间)保存。
- [ORB 逐行选点](benchmarks/README.md#orb-逐行选点)只在 FAST 候选位置计算 Harris 分数，每层按配额保留最强点。
- [Canny 边缘连接](benchmarks/README.md#canny-八邻域连接)借用标记图记录搜索路径。720p 随机纹理的额外分配峰值从 6.91 MiB 降至 0.91 MiB。
- [标量与 SIMD](core.md#标量与-simd-行内核)共用边界规则。x86-64 上的 GCC 和 Clang 构建可按 CPU 能力和行宽选择 AVX2 灰度、Sobel 和双向梯度内核。短行和尾部使用标量公式。

下表为 Intel Core Ultra 7 356H、GCC 15.2 Release、单线程 1280×720 的 P50。各行对比同一算子的优化前后版本，复用输出。输入、原始样本和 P95 见各项报告。

| 算子 | 优化前 | 优化后 |
|---|---:|---:|
| [BGR 转灰度](benchmarks/README.md#标量与-simd-行内核) | 0.428 ms | 0.081 ms |
| [横向 Sobel，8U 输出](benchmarks/README.md#单方向-sobel) | 0.390 ms | 0.077 ms |
| [灰度 3×3 中值滤波](benchmarks/README.md#中值滤波) | 20.018 ms | 0.208 ms |
| [灰度 5×5 中值滤波](benchmarks/README.md#中值滤波) | 19.066 ms | 16.140 ms |
