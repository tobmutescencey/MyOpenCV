# P2 桌面计算图基准

本次对比 `6b2ddd1` 和 `e1d0e10` 的库，两版使用同一份[基准代码](../../tests/bench_graph_compare.cpp)。旧版额外采用新版 `src/core/overlap.hpp`，仅拆开 Clang 无法同时推导的两个指针声明。[原始输出](graph-p2.txt)包含每轮结果、分配记录和独立进程 RSS。

## 主要结果

形态学梯度图的流式工作区峰值从 9,080 B 降至 6,520 B，减少 2,560 B（28.2%）。共享历史行节省 1,280 B，等待槽从 3 个减至 1 个再节省 1,280 B。单链峰值维持 4,576 B。两个场景都没有同深度的无历史兄弟段，当前行共享的收益另见[五段示例](../graph.md#多消费者逐行调度)。

| 流式场景 | 版本 | 工作区上界 B | P50 ms | P95 ms | P99 ms |
|---|---|---:|---:|---:|---:|
| 单链 | 优化前 | 4,583 | 0.2778 | 0.2817 | 0.2848 |
| 单链 | 优化后 | 4,583 | 0.2774 | 0.2821 | 0.2901 |
| 梯度 | 优化前 | 9,101 | 0.3546 | 0.3676 | 0.3808 |
| 梯度 | 优化后 | 6,541 | 0.3443 | 0.3540 | 0.3610 |

梯度流式 P50 三轮分别为 0.3445、0.3782、0.3546 ms 和 0.3443、0.3427、0.3603 ms。第三轮新版耗时较高，尚未确认稳定加速。构图和执行器初始化在计时区间外，未测规划时延和递归栈。

## 新版四路径对照

Intel Core Ultra 7 356H，Linux x86-64，Clang 21.1.8，Release -O3，SIMD 开启，未找到 OpenMP，OpenCV 4.10.0 单线程，绑定逻辑 CPU 3。种子 100 生成一张 640×480 BGR 图，重复使用。各路径预热 20 帧，测量 400 帧，每帧轮换起始路径。每轮先旧版再新版。按最近秩取分位数，下表为三轮各分位数的中位数。

- 单链执行灰度、3×3 高斯、阈值 100、3×3 腐蚀和膨胀。
- 梯度图执行灰度、两次 3×3 高斯，再对同一张平滑图做膨胀和腐蚀，取膨胀减腐蚀。
- 四路都保留完整 U8 输出。流式计入 reset、推送、回调复制和 finish。每轮末帧与 OpenCV 比较 307,200 个像素，两版所有 MyCV 路径差异像素数和最大绝对误差均为 0。

| 图 | 路径 | 显式缓冲 B | 峰值 RSS KiB | 首帧 new | 稳态 new/帧 | P50 ms | P95 ms | P99 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 单链 | 分步 | 614,400 | 138,928 | 0 | 0 | 0.1899 | 0.1936 | 0.1958 |
| 单链 | 整帧图 | 311,783 | 139,008 | 0 | 0 | 0.2770 | 0.2822 | 0.2870 |
| 单链 | 流式图 | 311,783 | 139,072 | 0 | 0 | 0.2774 | 0.2821 | 0.2901 |
| 单链 | OpenCV | 614,400 | 140,680 | 29 | 26 | 0.1506 | 0.1538 | 0.1550 |
| 梯度 | 分步 | 921,600 | 138,992 | 0 | 0 | 0.3161 | 0.3228 | 0.3301 |
| 梯度 | 整帧图 | 923,551 | 138,688 | 0 | 0 | 0.3353 | 0.3432 | 0.3523 |
| 梯度 | 流式图 | 313,741 | 138,880 | 0 | 0 | 0.3443 | 0.3540 | 0.3610 |
| 梯度 | OpenCV | 921,600 | 140,404 | 38 | 34 | 0.1963 | 0.2007 | 0.2046 |

显式缓冲统计预分配图像与工作区容量，排除公共输入 921,600 B、对象、核、栈及库内隐式分配。梯度流式的 313,741 B 包含 307,200 B 输出和 6,541 B 工作区。每条路径用独立进程运行一次 `--only`，GNU time 记录峰值 RSS。RSS 包含运行库、输入、页粒度和初始化开销，波动可超过工作区差异，不能据此推断 MCU 内存。

分配计数使用独立程序，覆盖可替换的全局 C++ new，不含直接 malloc 和设备分配。首帧已计入 warmup_new，measured_new 仅含随后 400 帧。两版 MyCV 三条路径在首帧、全部预热和正式测量区间均为零。OpenCV 每帧峰值额外存活的 C++ 请求为 8,316 B。

## 复跑

在仓库根目录运行。将 3 换成允许使用的逻辑 CPU 编号。脚本依赖 Bash、taskset 和 GNU time。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=clang++ -DMYCV_BUILD_BENCH=ON
cmake --build build --target bench_graph_compare bench_graph_allocations -j4
tests/bench_graph_linux.sh 3 build
```

如需同时测量旧版，在单独的临时目录生成对照构建。

```bash
old=$(mktemp -d)
git archive 6b2ddd1 CMakeLists.txt cmake include src tests samples | tar -x -C "$old"
cp src/core/overlap.hpp "$old/src/core/"
cp tests/bench_graph_compare.cpp "$old/tests/"
cmake -S "$old" -B "$old/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=clang++ -DMYCV_BUILD_BENCH=ON
cmake --build "$old/build" --target bench_graph_compare bench_graph_allocations -j4
tests/bench_graph_linux.sh 3 build "$old/build"
```
