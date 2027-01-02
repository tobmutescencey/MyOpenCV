# 构建、测试与接入应用

[项目首页](../README.md) · [文档索引](guide.md) · [技术路线](roadmap.md)

快速验证可直接运行[首页示例](../README.md#快速开始)。本页的命令从仓库根目录执行，独立应用示例另有说明。

[快速开始](#快速开始) · [处理第一张图像](#处理第一张图像) · [引用外部源码](#引用外部源码) · [构建选项](#构建选项) · [编译与测试](#编译与测试)

## 快速开始

需要 CMake 3.16 及以上版本和支持 C++17 的编译器。以下命令在 Linux 下从仓库根目录运行。

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel 4
(cd build/release && ctest --output-on-failure)
```

构建产物为静态库 `libmycv.a`。如果只需要库，可在配置时加上 `-DBUILD_TESTING=OFF`。没有 OpenCV 时仍可运行独立测试。

## 处理第一张图像

下面的程序读取仓库自带的彩色 PPM，转换为灰度并降采样，再用 3×3 中值滤波去除孤立噪声。将代码保存为应用项目中的 `main.cpp`。

```cpp
#include <mycv/mycv.hpp>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    auto frame = mycv::imread(argv[1]);
    if (frame.empty() || frame.type != mycv::U8C3) return 2;

    auto gray = mycv::pyrDownGray(frame);
    auto result = mycv::medianBlur(gray, 3);
    mycv::imwrite(argv[2], result);
}
```

把 MyOpenCV 源码放在应用的 `MyOpenCV/` 子目录，在 `main.cpp` 旁创建 `CMakeLists.txt`。链接 `mycv` 目标即可继承头文件路径和依赖。

```cmake
cmake_minimum_required(VERSION 3.16)
project(GrayDemo LANGUAGES CXX)
add_subdirectory(MyOpenCV EXCLUDE_FROM_ALL)
add_executable(gray main.cpp)
target_compile_features(gray PRIVATE cxx_std_17)
target_link_libraries(gray PRIVATE mycv)
```

在应用目录中运行以下命令，输出为半分辨率的灰度图。

```bash
cmake -S . -B build -DBUILD_TESTING=OFF
cmake --build build --target gray
./build/gray MyOpenCV/data/test_color.ppm build/result.pgm
```

## 引用外部源码

应用与库放在不同目录时，可将上例的 `add_subdirectory(MyOpenCV EXCLUDE_FROM_ALL)` 替换为以下内容。这里的 `MYCV_SOURCE_DIR` 是应用自己定义的缓存变量。它应指向含 `CMakeLists.txt` 和 `include/mycv/` 的源码根目录。

```cmake
set(MYCV_SOURCE_DIR "" CACHE PATH "Path to MyOpenCV source")
if(NOT MYCV_SOURCE_DIR OR NOT EXISTS "${MYCV_SOURCE_DIR}/include/mycv/mycv.hpp"
   OR NOT EXISTS "${MYCV_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "Set MYCV_SOURCE_DIR to the MyOpenCV source tree")
endif()
add_subdirectory("${MYCV_SOURCE_DIR}" mycv EXCLUDE_FROM_ALL)
```

在应用目录配置。将下方路径改为本地源码路径。

```bash
cmake -S . -B build -DMYCV_SOURCE_DIR=/path/to/MyOpenCV -DBUILD_TESTING=OFF
cmake --build build --target gray
```

遇到 `Maximum recursion depth` 时，先检查应用的 `build/CMakeCache.txt`。空路径或指向应用自身的路径可能导致 CMake 重复加载同一个工程。重新配置时显式传入正确的 `-DMYCV_SOURCE_DIR=...`。若应用本身也依赖 CTest，可在函数内设置 `BUILD_TESTING` 为 `OFF` 并调用 `add_subdirectory`，将该设置限定在依赖范围。

作为子目录接入时只注册 `mycv` 库。开发测试和示例需在 MyOpenCV 根目录单独配置，使用 `cmake --build build --target mycv_samples` 构建当前依赖允许的所有示例。

## 构建选项

通过 `-D选项名=ON` 或 `OFF` 配置。JPEG 由 CMake 自动检测。启用 GUI 时才检测 SDL2。Linux 摄像头采集使用 V4L2，窗口预览需要 SDL2。

| 选项 | 默认 | 用途 |
|---|---|---|
| `BUILD_TESTING` | ON | 构建测试并注册 CTest 项目，关闭后不生成 tests 下的基准目标 |
| `MYCV_SIMD` | ON | 启用受支持的手写 SIMD 内核。关闭后编译器仍可能自动向量化 |
| `MYCV_OPENMP` | ON | 检测 OpenMP，用于部分循环的并行处理和向量化 |
| `MYCV_GUI` | ON | 检测 SDL2 并启用窗口与交互选框。关闭后可使用无窗口接口 |
| `MYCV_FFMPEG` | ON | 通过 pkg-config 检测 FFmpeg，启用本地视频文件读写 |
| `MYCV_BUILD_COMPARE_TESTS` | ON | 找到 OpenCV 时启用结果对照测试 |
| `MYCV_BUILD_BENCH` | OFF | 构建性能测试程序 `bench`，需要 OpenCV |
| `MYCV_MEMORY_STATS` | OFF | 统计 Mat 缓冲区和角点筛选存储，测试目标为 `test_memory_stats` |

[构建与测试指南](#编译与测试)列出了内存统计和基准命令。[专项内存报告](benchmarks/memory.md)对比 VGA、720p 和 1080p 下的 Mat 缓冲区与 C++ 动态分配峰值，覆盖常用算子、光流和视频防抖。

## 嵌入式裁剪边界

当前可关闭 `MYCV_GUI`、`MYCV_FFMPEG`、`MYCV_OPENMP` 和 `MYCV_BUILD_COMPARE_TESTS` 验证无窗口、无 OpenCV 对照的调用路径。用 `MYCV_SIMD` 切换手写 SIMD。实际选项以上表及 [CMake 配置](../CMakeLists.txt)为准。

STM32F407 使用[独立 CMake 工程](../platforms/stm32f407/CMakeLists.txt)。安装 Arm GNU Toolchain、Newlib 和 Ninja 后，在仓库根目录即可离线交叉编译定时器版固件。下列命令只构建，不连接设备。

```bash
cmake -S platforms/stm32f407 -B platforms/stm32f407/build/pattern -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPROBE_OPT=O2 -DPROBE_PROFILE=ON -DPROBE_DSP_SUM=ON \
  -DPROBE_QVGA=ON -DPROBE_SOURCE=YUYV -DPROBE_NO_HEAP=ON -DPROBE_FAULT=NONE \
  -DPROBE_DMA=ON -DPROBE_PACED=ON -DPROBE_PATTERN=ON
cmake --build platforms/stm32f407/build/pattern
```

板级选项 `PROBE_NO_HEAP` 只作用于 `probe` 目标。该配置禁用 C++ 异常和 RTTI，检查堆边界与最终 ELF，遇到意外分配时写入状态码并停机。默认桌面库仍通过异常报告错误。根工程没有统一的 `MYCV_PROFILE_MCU` 或 `MYCV_ENABLE_HEAP` 开关。固定 Workspace 只能约束经由它申请的存储。

其他固件、烧写和报告长度见[板级配置表](../platforms/stm32f407/README.md#选择验证配置)。不同配置使用独立构建目录，以免继承旧的 CMake 缓存。

## 编译与测试

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

(cd build && ctest --output-on-failure)
```

- 找不到 OpenCV 时跳过对拍。可用 `-DMYCV_BUILD_COMPARE_TESTS=OFF` 主动关闭。对照基准 `bench` 需要 OpenCV，独立的内存测量可按各自说明构建。
- [行内 SIMD](core.md#标量与-simd-行内核) 与行间并行可分别关闭。OpenMP 可用时，灰度转换、缩放和阈值处理在输出达到 524288 像素时最多用四个线程。可用 `-DMYCV_OPENMP=OFF` 关闭。
- `test_pipeline` 检查复用、交叠 ROI、转换、边界与滤波深度。`test_regressions` 覆盖单行单列、非法深度和 JPEG 失败路径。
- `test_mat` 只依赖本库，测 Mat 自身行为
- 安装 OpenCV 后，`test_compare_opencv` 目标构建各模块的独立对拍程序。运行 `ctest --test-dir build -R test_compare_opencv` 执行全部对拍。

[持续集成](../.github/workflows/ci.yml)覆盖完整 Release、关闭手写 SIMD 与 OpenMP 的 Release、最小依赖消毒器三种构建。需要统计 Mat 像素缓冲区时可单独启用以下选项，默认构建不计数。

```bash
cmake -S . -B build/stats -DMYCV_MEMORY_STATS=ON
cmake --build build/stats --target test_memory_stats
ctest --test-dir build/stats -R test_memory_stats -V
```

[统计测试](../tests/test_memory_stats.cpp)检查 ROI 生命周期与输出复用，并报告防抖预热后的分配次数、存活字节和峰值。随后逐帧重置峰值，分列输入、跨帧状态、输出与工作空间。Mat 计数只含 makeBuffer 请求的像素字节，不含临时向量、控制块、分配器开销和外部库。测试末尾单独报告角点候选和网格的向量容量。

普通构建可直接运行[逐帧分配测试](performance.md#逐帧分配验收)。启用 `MYCV_MEMORY_STATS` 后，可额外构建 `bench_memory`，测量 Mat、容器和工作空间共同占用的 C++ 动态内存。该程序只在自身进程中替换分配函数，无需 OpenCV。详见[内存报告和复跑命令](benchmarks/memory.md)。

综合对照基准 `bench` 需要 OpenCV，建议使用独立构建目录。

```bash
cmake -S . -B build/bench -DMYCV_BUILD_BENCH=ON
cmake --build build/bench --target bench
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./build/bench/tests/bench > build/bench/results.csv
```

可在输出重定向前追加 `--backends`、`--orb`、`--canny`、`--median`、`--fusion`、`--corners` 或 `--stabilizer` 选择专项测试。基准要求显式设置 `OMP_NUM_THREADS=1` 或 `4`。比较不同版本时固定 CPU 亲和性、编译选项和依赖。各专题页的历史耗时来自早期实验，当前数据以[统一基准报告](benchmarks/README.md)为准。
