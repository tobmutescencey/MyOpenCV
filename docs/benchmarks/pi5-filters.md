# 树莓派 5 灰度与滤波算子对照

在[上一轮单通道 3×3 优化](pi5-runtime.md#普通分步优化复测)基础上，保留同机旧版二进制作为基线。Raspberry Pi 5 Model B Rev 1.1，AArch64，Debian 13，GCC 14.2，OpenCV 4.10，Release。两版均用种子 100 的 640×480 BGR 输入，预先分配输出并固定 CPU 3。每项先调用一次建立输出，预热 5 次，计时 40 次，取三轮 P50 的中位数。分配另用独立可执行文件测一轮。

## 实测数据

| 算子 | 旧 P50 ms | 新 P50 ms | 旧耗时 / 新耗时 | 旧峰值 B | 新峰值 B |
|---|---:|---:|---:|---:|---:|
| gray | 0.1895 | 0.1580 | 1.20× | 0 | 0 |
| erode5-gray | 8.1462 | 0.1426 | 57.13× | 80 | 0 |
| dilate7-gray | 16.7736 | 0.2037 | 82.34× | 112 | 0 |
| erode3-bgr | 11.3096 | 0.2895 | 39.07× | 48 | 0 |
| dilate5-bgr | 28.5299 | 0.4485 | 63.61× | 80 | 0 |
| erode7-bgr | 41.7274 | 0.5761 | 72.43× | 112 | 0 |
| gaussian3-bgr | 1.5327 | 0.4280 | 3.58× | 35,880 | 0 |
| gaussian5-bgr | 2.4403 | 0.6558 | 3.72× | 51,272 | 0 |
| gaussian7-bgr | 3.4085 | 1.3436 | 2.54× | 66,664 | 0 |
| gaussian9-bgr | 4.3298 | 4.4060 | 0.98× | 82,056 | 17,544 |
| sep7-bgr | 7.3143 | 7.2696 | 1.01× | 128,104 | 27,080 |

[原始输出](pi5-filters.txt)中的峰值统计调用期间额外存活的全局 C++ new 请求，排除预分配输入输出、栈、直接 malloc 和运行库开销。固定核使用栈上分块缓冲，最大块数组为 560 B，指针表与其他栈变量另计。原地或重叠存储可能额外产生快照。

- 灰度用 16 像素 NEON 主循环，保留 8 像素余块和标量尾部。与原 NEON 版本相比 P50 下降约 16.6%。行内核测试穷举 24 位 BGR。
- 1 至 4 通道 8U 全非零方形形态学核和默认高斯核支持 3、5、7 三种边长。固定高斯使用 REFLECT_101，按通道累加，最后一次舍入。其他配置走通用实现。
- 通用路径按条带复用行环。sep7-bgr 使用两个七项系数均为 0.125 的核，输出 F32，额外分配峰值下降 78.9%。gaussian9-bgr 使用 sigma 1.5，峰值下降 78.6%，P50 增加约 1.8%。这两项以降低临时内存为目标。

## 复测

按[构建说明](pi5-runtime.md#复测)生成两个基准目标。在基线和优化版本上使用相同的[测试程序](../../tests/bench_graph_compare.cpp)。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in 1 2 3; do taskset -c 3 build/tests/bench_graph_compare --filters; done
taskset -c 3 build/tests/bench_graph_allocations --filters
taskset -c 3 build/tests/bench_graph_compare
```

最后一条命令复测原五步处理链，三条 MyOpenCV 路径与 OpenCV 最终掩膜逐像素一致。单算子的正确性另由 `test_compare_opencv_filter`、`test_compare_opencv_morphology`、`test_row_kernels` 和 `test_row_allocations` 验证，覆盖窄图、带步长 ROI、偏心锚点、条带边界和原地高斯。
