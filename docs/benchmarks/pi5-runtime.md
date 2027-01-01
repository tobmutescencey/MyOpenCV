# 树莓派 5 计算图与内存预算实测

使用 Raspberry Pi 5 Model B Rev 1.1（4 GB）、AArch64、Debian 13、GCC 14.2、OpenCV 4.10。源码为 `31ea9fa` 加本轮工作区改动，板上通过独立目录原生构建。Linux 采集与 128 KiB 受限处理分别验证。

Release 全量 CTest 通过 77/77，耗时 11.05 s，包含 OpenCV 对照、随机 DAG、行内核和内存运行时测试。下述基准独立于 CTest。

## 复测

在树莓派仓库根目录执行。摄像头模式使用 `/dev/video0`，只统计结果，不写图像。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMYCV_GUI=OFF -DMYCV_FFMPEG=OFF -DMYCV_BUILD_BENCH=ON
cmake --build build -j4
cmake --build build -j4 --target bench_graph_compare bench_graph_allocations bench_embedded
OMP_NUM_THREADS=2 ctest --test-dir build -j2 --output-on-failure
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in 1 2 3; do taskset -c 3 build/tests/bench_graph_compare; done
taskset -c 3 build/tests/bench_graph_allocations
taskset -c 3 build/tests/bench_embedded
taskset -c 3 build/tests/bench_embedded --camera
```

## 普通分步优化复测

沿用下节条件，普通分步仍逐个调用公开 API，预分配两张不重叠的灰度图和一个 3×3 矩形核。将默认 3×3 高斯及完整 3×3 极值核接入共用行内核后，单线程五步 P50 从 9.7659 ms 降至 0.4578 ms（约 21.3 倍），每帧 C++ new 从 11 次降至 0 次。显式缓冲仍为 614,400 B。该数据不适用于返回新 Mat、原地调用或其他核配置。

| 单算子 | 优化前 P50 ms | 优化后 P50 ms | 每帧 new 前 → 后 |
|---|---:|---:|---:|
| 灰度 | 0.1899 | 0.1894 | 0 → 0 |
| 高斯 | 0.5293 | 0.1127 | 7 → 0 |
| 二值化 | 0.0251 | 0.0251 | 0 → 0 |
| 腐蚀 | 4.5029 | 0.0632 | 2 → 0 |
| 膨胀 | 4.5055 | 0.0634 | 2 → 0 |

单算子各计时一轮，整链取三轮分位数的中位数。整链最终掩膜与 OpenCV 全部逐像素一致。[原始输出](pi5-step.txt)含单算子和整链数据。按上面的构建命令编译后，额外执行以下两条命令复测各步骤。

```bash
taskset -c 3 build/tests/bench_graph_compare --operators
taskset -c 3 build/tests/bench_graph_allocations --operators
```

| 优化后整链 | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|
| MyOpenCV 分步 | 0.4578 | 0.4678 | 0.4721 |
| MyOpenCV 整帧图 | 0.4714 | 0.4823 | 0.4890 |
| MyOpenCV 多路流接口 | 0.4716 | 0.4825 | 0.4880 |
| OpenCV 分步 | 0.7243 | 0.7406 | 0.7525 |

## 优化前同机对照

[基准程序](../../tests/bench_graph_compare.cpp)用种子 100 生成一张 640×480 BGR 图，依次执行灰度、3×3 高斯、阈值 100、3×3 矩形腐蚀和膨胀。四路均保留完整 U8 掩膜，流式计入回调复制。OpenCV 与普通分步各复用两张灰度图。每轮预热 20 次，测量 400 次，每次轮换起始路径。表中每列为三轮对应分位数的中位数，校验最后一帧全部 307,200 个像素。

| 路径 | P50 ms | P95 ms | P99 ms | 显式缓冲 B | new/帧 | 额外存活峰值 B |
|---|---:|---:|---:|---:|---:|---:|
| MyOpenCV 分步 | 9.7659 | 9.7847 | 9.8322 | 614,400 | 11 | 15,400 |
| MyOpenCV 整帧图 | 0.4806 | 0.4886 | 0.5059 | 311,783 | 0 | 0 |
| MyOpenCV 多路流接口 | 0.4740 | 0.4800 | 0.4909 | 311,783 | 0 | 0 |
| OpenCV 分步 | 0.7228 | 0.7415 | 0.7647 | 614,400 | 26 | 5,710 |

[各轮原始输出](pi5-runtime.txt)中三条 MyOpenCV 路径与 OpenCV 最终掩膜不同像素数、最大绝对误差均为 0。流式 P50 比 OpenCV 分步低 34.4%，比本库整帧图低 1.4%。该对照仅覆盖固定图像和处理链，不能外推至所有算子。

显式缓冲含输出及预留的中间图或工作区，不含共享 BGR 输入（921,600 B）、小型核、对象、栈与库内部存储。分配数及额外存活字节峰值来自独立程序，统计预热后可替换的全局 C++ new 请求，不覆盖直接 malloc、OpenCV 专用分配或驱动内存。不能据此推算进程 RSS。单链整帧图内部已融合为行流水线，因此保留完整输出时两种图模式的显式预算相同。

## 128 KiB 受限执行

[Linux 测试程序](../../tests/bench_embedded.cpp)使用 `ucontext` 将处理调用栈放入 80 KiB 独立区域，另外提供 48 KiB 固定工作区。处理栈中包含计划、执行器、Workspace 对象、两条 1,920 B 输入行及结果。按行合成 1,000 帧移动白矩形，在五步链后执行 8 连通分量质心统计。每帧恰有一个目标，质心与解析值完全一致，执行期间 C++ new 调用为零。

图工作区峰值 4,576 B，上界 4,583 B。连通域工作区峰值 25,849 B，上界 25,876 B。两者上界合计 30,459 B。独立栈预留 81,920 B，填充值扫描观察到约 9,792 B 被触及。

栈填充值扫描只估算触及范围。宿主主栈、切换上下文、Linux 运行库、驱动、相机缓冲和直接 C 分配不在 128 KiB 验收内。该实验不能证明 MCU 整机可部署。

## USB 摄像头

USB 2.0 Camera 请求 640×480、30 FPS，预热 10 帧后连续处理 3,600 帧，耗时 120.277 s，实测 29.931 FPS。输入使用完整 BGR 帧，处理链与质心测试相同。采集期间板上另有短时编译及分配计数任务。测试开始与结束温度 46.1°C、46.6°C，两次 `get_throttled` 均为 `0x0`。

| 指标（ms） | P50 | P95 | P99 | 最大值 |
|---|---:|---:|---:|---:|
| 到帧间隔 | 32.029 | 36.021 | 36.034 | 36.517 |
| 图处理及质心统计 | 1.059 | 1.079 | 1.117 | 1.169 |

处理期间 C++ new 调用为零，统计范围从读取成功后到连通域排空。没有超过 50 ms 的到帧间隔。未核对设备序号、曝光时间或人工标注，因此无法据此确定驱动丢帧率、端到端延迟或真实目标识别精度。两分钟运行只覆盖该观察窗口。
