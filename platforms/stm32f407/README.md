# STM32F407ZGT6 裸机自检

[项目首页](../../README.md) · [平台进度](../../docs/platform.md) · [内存核算](../../docs/performance.md#f407-定时器固件的内存核算) · [定时器复测](#定时器模拟连续采集)

这套独立工程在正点原子 STM32F407ZGT6 上从片内 Flash 启动。无须 Cube 工程、摄像头、串口或 RTOS。默认固件使用 HSI 标称 16 MHz，启用 FPU 和 DWT。分项计时版使用 PLL，标称 168 MHz。时钟和存储器配置见 [ST RM0090](https://www.st.com/resource/en/reference_manual/rm0090-stm32f4xx-reference-manual-stmicroelectronics.pdf)。

**无摄像头验证连续输入**时，直接选 [TIM2 定时器版](#定时器模拟连续采集)。最终固件在 320×240 YUYV 下按 15、20、25、30 FPS 各运行 100 帧，复位重复两轮。两轮常规测试各通过 400 帧，另有独立的丢帧恢复测试。该程序没有启用 DCMI 或外设 DMA 硬件双缓冲。

## 选择验证配置

以下命令默认在 `platforms/stm32f407/` 下运行。选定一种配置后，构建、烧写、读报告应使用同一个构建目录。OpenOCD 按该目录的 CMake 选项决定读取长度，不会自动识别板上固件。VS Code 中的默认任务使用 `build/`，不会读取 `build/pattern/` 的附加字段。

| 目的 | 构建目录或脚本 | 输入与运行方式 | 报告字数 |
|---|---|---|---:|
| [默认两帧自检](#离线构建) | `build/` | 16 MHz，VGA BGR，2 帧 | 16 |
| [DWT 分项计时](#168-mhz-分项基准) | `bench.py` | 168 MHz，每配置 2 帧 | 23 |
| [堆审计或零堆](#零堆构建) | `build/audit/` 或 `build/strict/` | 168 MHz，QVGA YUYV，2 帧 | 29 |
| [软件双缓冲](#dma-双缓冲自检) | `build/dma/` | 前台发起 DMA，100 帧 | 41 |
| [定时器模拟连续采集](#定时器模拟连续采集) | `build/pattern/` | TIM2 定时发起 DMA，400 帧加 5 帧故障测试 | 81 |

表中 VGA 为 640×480，QVGA 为 320×240。表中配置都运行[同一张四路图](main.cpp)。灰度行经 3×3 高斯后，一路以 110 二值化再分别腐蚀和膨胀，另一路以 180 二值化。程序按行累计平滑灰度、腐蚀、亮区掩膜和膨胀四路的行数与像素和，不保留完整输出图。

## 离线构建

在 VS Code 中直接打开 `platforms/stm32f407`，按 Ctrl+Shift+B 只构建。也可在该目录执行以下命令。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

依赖 Arm GNU Toolchain 的 C++17、Newlib 和 binutils。输出为 `build/probe.elf`、`probe.bin` 和 `probe.map`。保留调试符号和每个编译单元的 .su 文件。裸机使用 nosys，链接器会警告未实现的文件、时钟和进程系统调用。自检通过内存报告结果，用 DWT 计时，不使用标准输入输出。

从仓库根目录可用桌面静态库复核同一套两帧检查（以下对应 Clang、默认静态库配置）。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target mycv sample_graph_stream
./build/sample_graph_stream
clang++ -std=c++17 -Os -DMYCV_HOST_CHECK -Iinclude platforms/stm32f407/main.cpp build/libmycv.a -o build/check_f407
./build/check_f407
```

退出码 0 表示桌面自检通过。主机模式跳过 DWT、启动代码与栈扫描。

## 板上操作

烧写会覆盖从 0x08000000 开始的原有固件。先保存需要保留的程序。以下命令在本目录运行，按连接的探针选一列。读取前结束占用探针的调试会话。

| 操作 | DAPLink，SWD 1 MHz | ST-Link，SWD 8 MHz |
|---|---|---|
| 烧写、校验、复位 | `cmake --build build --target flash` | `cmake --build build --target flash-stlink` |
| 读取报告 | `cmake --build build --target report` | `cmake --build build --target report-stlink` |

在默认 16 MHz 配置下，复位后约等 30 秒再读取。实测进入 WFI 后直接读 SRAM 可能得到全零。[读取脚本](report.cfg)会暂时停住运行中的内核，读取后恢复。已停住的内核保持暂停。计时期间避免暂停或单步。

OpenOCD 在配置时可用才生成这些目标。VS Code 的 F5 使用 stgdbtarget 和 DAPLink，会下载程序并停在 main。继续运行，在 `probeDone` 的状态赋值后查看全局变量 `report`，或等程序进入 WFI 后暂停查看。调试时无需另启 OpenOCD。

## 读取结果

报告从 `0x20000000` 开始，索引从 0 起，每字 32 位，OpenOCD 以十六进制显示。首字为 0 表示仍在执行，稍后重读。若通过调试器暂停计时中的固件，需复位后再测量。定时器版的检查脚本只在固件运行结束后使用，避免暂停内核干扰输入时序。

| 字索引 | 含义 |
|---|---|
| 0 | 状态码，1 表示通过固件内置检查。定时器模式还要检查各档通过帧数 |
| 1、2 | 流式工作区上界、实际峰值，单位 B |
| 3 | 从启动到结束的栈填充扫描估值，单位 B，未写过的栈空间可能漏计 |
| 4、5 | 首个及最后一个完整帧的 DWT 周期数，按 32 位取模。定时器模式包含等待输入的时间 |
| 6、7 | 图对象、执行器大小，单位 B，局部对象已在栈内 |
| 8–11 | 最后一个完整帧的四路行数，VGA 各 480，QVGA 各 240 |
| 12–15 | 同帧四路像素和，按 Smooth、Eroded、Bright、Wide 排列 |

扩展区按启用的功能顺序追加。组合约束见 [CMakeLists.txt](CMakeLists.txt)。

| 选项 | 追加字数 | 内容 |
|---|---:|---|
| `PROBE_PROFILE` | 7 | 末帧分项周期，定时器版保留此区但不填值 |
| `PROBE_AUDIT` 或 `PROBE_NO_HEAP` | 6 | 分阶段堆申请计数。单独启用审计时从字 16 开始，启用分项计时时从字 23 开始 |
| `PROBE_DMA` | 12 | 帧与行计数、缓冲保护、超时和周期数据，从字 29 开始 |
| `PROBE_PACED` | 40 | 5 组输入，每组 8 字，从字 41 开始 |

状态 2–7 依次表示工作区不足、行数或像素和或预算不符、C++ 异常、栈底标记被覆盖、时钟配置超时、阈值自检失败。8–9 见 [DMA 自检](#dma-双缓冲自检)，10–14 见[定时器测试](#定时器模拟连续采集)。严格版停机码见[零堆构建](#零堆构建)。`0xF0000000` 加异常号表示进入硬件异常处理器。

默认 VGA BGR 固件的四路像素和应为 39,071,072、2,324,070、7,384,800、78,304,125，与[桌面样例](../../samples/graph_stream.cpp)一致。其他配置按 [main.cpp 的输入格式与尺寸表](main.cpp)核对。像素和检查不能代替逐像素对拍。

## 内存边界

2027-01-02 使用 Arm GCC 14.2.1 和各节的 Release 选项，在独立目录离线交叉编译。下表只记录本次构建产物。后文保留各阶段原始板测值，历史固件大小和计时可能随源码变动。

| 配置 | Flash B | 普通 SRAM 下部布局 B | 其中堆预留 B | 独立栈预留 B |
|---|---:|---:|---:|---:|
| 默认 16 MHz，-Os | 59,284 | 26,944 | 16,384 | 32,768 |
| QVGA 严格版，-O2 | 42,960 | 9,472 | 0 | 32,768 |
| QVGA 软件双缓冲，-O2 | 44,656 | 11,456 | 0 | 32,768 |
| QVGA 定时器和预生成源，-O2 | 45,124 | 14,632 | 0 | 32,768 |

[链接脚本](flash.ld)将普通 SRAM 分为下部 96 KiB 和上部 32 KiB 栈，未使用 CCM。下部布局含 8 KiB 固定工作区，实际峰值不再另加。链接器的 STACK 使用率代表预留量。各版的链接大小不能用于推断其他配置的运行峰值。定时器版的二进制 SHA-256 与[最终实测固件](#定时器模拟连续采集)一致。

## 板上实测

**历史基线**。2027-01-02，STM32F407ZGT6，HSI 标称 16 MHz，OpenOCD 0.12.0，CMSIS-DAP v2，SWD 1 MHz。库版本 `e1d0e10` 加工作区板级工程，Release，`probe.bin` 的 SHA-256 为 `db7437c576471f72c9195102ab6437b408500d8f3c3e5cde0fc62663463f6841`。

| 复位轮次 | 状态 | 首帧周期 | 第二帧周期 | 工作区峰值 / 上界 B | 栈触及估值 B |
|---|---|---:|---:|---:|---:|
| 烧写校验后 | 通过 | 204,777,060 | 204,777,383 | 5,216 / 5,231 | 5,600 |
| 再次复位 | 通过 | 204,777,057 | 204,777,380 | 5,216 / 5,231 | 5,600 |

两轮各处理两帧，四路行数和像素和均与[默认配置预期](#读取结果)一致。当时的 Flash 占用为 57,984 B。图对象 832 B，执行器 1,184 B，均在栈内。按标称频率折算约 12.80 秒/帧，约 666.6 周期/输入像素，包含合成输入、四路求和及排空。两轮均未接入摄像头或 DMA，无法据此判断持续采集帧率、整机 RAM 峰值或零堆分配。

两轮报告原始值按字索引排列，每行一轮。

```text
0x1 0x146f 0x1460 0x15e0 0xc34a664 0xc34a7a7 0x340 0x4a0 0x1e0 0x1e0 0x1e0 0x1e0 0x2542d60 0x237666 0x70aee0 0x4aad37d
0x1 0x146f 0x1460 0x15e0 0xc34a661 0xc34a7a4 0x340 0x4a0 0x1e0 0x1e0 0x1e0 0x1e0 0x2542d60 0x237666 0x70aee0 0x4aad37d
```

## 168 MHz 分项基准

2027-01-02 在同一块板上使用 Arm GCC 14.2.1、OpenOCD 0.12.0 和 DAPLink 完成[六组对照](benchmark.md)，[原始周期数](benchmark.csv)按配置各记录一次两帧运行。两种分辨率各自核对四路行数和桌面像素和。该组 BGR888 输入的 QVGA 预期依次为 9767899、626025、1856655、19567680。

将 `SERIAL` 替换为 CMSIS-DAP 探针序列号。第一条仅编译，第二条命令会连续烧写六次，覆盖涉及的 Flash 扇区并保留 VGA -O3 固件。先备份原固件。仅用于 3.3 V STM32F407，时钟与等待周期依据 [RM0090](https://www.st.com/resource/en/reference_manual/rm0090-stm32f4xx-reference-manual-stmicroelectronics.pdf)。

```sh
python3 bench.py --serial SERIAL
python3 bench.py --serial SERIAL --flash
```

脚本始终使用当前源码，不能由编译选项还原历史内核。它单独构建各配置，启用 `PROBE_PROFILE`，使用 HSI 经 PLL 倍频，APB1 42 MHz、APB2 84 MHz，Flash 5 等待周期并启用预取及指令和数据缓存。时钟切换超时返回状态 6。每次烧写校验后复位，等待 5 秒，暂停读取再恢复。检查时钟寄存器与自检状态，失败时停止。时钟未用外部仪器校准。

指定 `--flash` 且全部通过后，默认生成 `build/benchmark.csv`、`build/benchmark.md` 和各配置目录中的 `run.log`。前 16 字布局不变，后 7 字记录第二帧输入、灰度、高斯、阈值、腐蚀、膨胀、回调周期。仅针对本图设计。其余周期由总量减去上述分项得到，含 reset、行复制、调度、排空和计时开销。计时不含初始化、最终校验与栈扫描。Flash 为二进制长度，内存单位为字节。单轮数据不代表延迟分布或持续采集性能。

## 二值掩膜优化复测

2027-01-02，沿用上述硬件、时钟与输入。分两步记录结果，每个配置一次复位、两帧，取第二帧。两组的四路行数和像素和均通过。初始 [基线](benchmark.md) 保留不变。

1. [内核优化](mask-kernels.md)（[周期数](mask-kernels.csv)）保留逐字节求和。Cortex-M4 的 USUB8 和 SEL 每次比较四个字节。只有已知为 0/255 的输入才用按位与、或做腐蚀和膨胀。VGA -O2 从 197.61 降到 116.20 周期/像素。工作区峰值仍为 5,216 B，栈触及估值从 5,588 增至 5,796 B。
2. [DSP 求和](dsp-sum.md)（[周期数](dsp-sum.csv)）另用 USADA8 累加四路回调的像素和。该收益属于校验回调。此次加入计时前的板上阈值自检，覆盖所有字节值与阈值、正反两种极性、非对齐原地写、尾部及哨兵。状态 7 表示该自检失败。自检现随 PROBE_PROFILE 启用。

以下命令分别在当前源码上使用逐字节和 DSP 两种回调，都会覆盖板上程序。第二条结果保存为 build/benchmark-sum-O2.csv 和同名 Markdown。单组数据不能推断实际相机帧率。

```sh
python3 -B bench.py --serial SERIAL --flash
python3 -B bench.py --serial SERIAL --opt O2 --dsp-sum --flash
```

## 逐行输入格式实测

2027-01-02，F407，168 MHz，-O2，DSP 求和。此组测量早于定时器实验中的 Y 分量提取与循环展开优化。每组复位后输入两帧，四路行数和像素和均通过。[原始周期数](gray-source.csv)含两帧总量与第二帧各分项。按行生成字节 `uint8_t(13*x + 31*y)`，x 是字节位置。各格式解码后的图像不同，分别对照各自的参考值。下表按第二帧折算，含合成行生成、四路求和与排空，未使用相机或 DMA。

| 格式 | 尺寸 | 输入行 B | 工作区峰值 B | 栈估值 B | 灰度入口周期/像素 | 整帧 ms |
|---|---|---:|---:|---:|---:|---:|
| YUYV | 320×240 | 640 | 2656 | 4516 | 7.23 | 37.48 |
| GRAY8 | 640×480 | 640 | 5216 | 4516 | 1.19 | 119.89 |
| RGB565_BE | 640×480 | 1280 | 5216 | 5156 | 27.12 | 176.49 |
| RGB565_LE | 640×480 | 1280 | 5216 | 5156 | 27.12 | 176.49 |
| UYVY | 640×480 | 1280 | 5216 | 5156 | 7.12 | 139.91 |
| YUYV | 640×480 | 1280 | 5216 | 5156 | 7.12 | 139.91 |
| BGR888 | 640×480 | 1920 | 5216 | 5796 | 15.12 | 165.49 |

复测示例会覆盖板上固件。可用表中格式替换 YUYV，图高可选 240 或 480。输出文件名包含图高，非默认格式另带格式名。

```sh
python3 -B bench.py --serial SERIAL --opt O2 --height 240 --dsp-sum --source YUYV --flash
```

[流式输入接口与缓冲区约定](../../docs/graph.md#摄像头逐行输入)

## 零堆构建

2027-01-02，STM32F407ZGT6、Arm GCC 14.2.1、168 MHz、-O2、320×240 合成 YUYV、四路输出、DSP 求和。每次复位处理两帧。下表是引入 DMA 之前的两帧基准，配置仅针对本裸机程序。默认构建和桌面库保留异常处理。

| 项目 | PROBE_AUDIT | PROBE_NO_HEAP |
|---|---:|---:|
| Flash B | 75,232 | 42,448 |
| SRAM 下部布局 B，含 8 KiB 工作区预留 | 27,040 | 9,472 |
| 其中堆预留 B | 16,384 | 0 |
| 栈预留 B，单独计 | 32,768 | 32,768 |
| 栈触及估值 B | 4,516 | 4,044 |
| 工作区峰值 / 上界 B | 2,656 / 2,671 | 2,656 / 2,671 |
| 进入 main 前分配请求 | 1 | 0 |
| 进入 main 后分配请求 | 0 | 0 |
| 第二帧周期 | 6,297,618 | 6,345,748 |

[板上原始读数](heap-results.txt)最后六个字依次为启动、main 初始化与构图、执行器构造、首帧、第二帧、正常析构阶段的计数。帧内含回调和 finish，第二帧含 reset。审计版在 C 分配入口统计链接器可重定向的 malloc、calloc、realloc、memalign 和 aligned_alloc。new 经 malloc 只计一次。库内部绑定的调用和自定义内存池可能不经过这些入口。反汇编显示 libstdc++ 异常池的启动构造函数调用 malloc。

严格版启用计数、-fno-exceptions 和 -fno-rtti。链接时要求堆起止相等，本次均为 0x20002500。[构建检查](check_heap.cmake)核查最终 ELF 中的分配器符号。C++ new、C 分配入口和指定 Newlib 可重入入口在请求时记录并停机。错误路径不构造异常字符串。标准库拦截使用当前 Arm GNU ABI，升级工具链后应重新核对符号与故障注入。固件 SHA-256 为 `c67ce42848a825a36f7fb07a04296f9288524df207adab92c5a1a0f986187d3d`。

先构建再按需烧写。烧写会覆盖相应扇区。复测审计对照时，将下面的构建目录统一换为 `build/audit`，并将 `PROBE_NO_HEAP` 设为 `OFF`。

```sh
cmake -S . -B build/strict -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPROBE_PROFILE=ON -DPROBE_OPT=O2 -DPROBE_DSP_SUM=ON -DPROBE_QVGA=ON \
  -DPROBE_SOURCE=YUYV -DPROBE_AUDIT=ON -DPROBE_NO_HEAP=ON -DPROBE_FAULT=NONE
cmake --build build/strict
cmake --build build/strict --target flash
sleep 1
cmake --build build/strict --target report
```

故障以 PROBE_FAULT 选择，测试后改回 NONE 并重新烧写。CAPACITY 将有效容量限制到 1 B，实测构造执行器前返回 2，六项计数均为零。MALLOC 在首帧回调中申请 1 B，实测停在 0x83，首帧计数为 1。严格版停机状态高位 0x80 表示分配，0x90 表示库检查失败，0xA0 表示被拦截的标准库错误，0xB0 表示尝试释放非空指针。低位为阶段编号 0 至 5。停机后须复位，不保证清理局部对象。未验证相机、DMA、RTOS 或其他算法路径。

## DMA 双缓冲自检

2027-01-02 在 STM32F407ZGT6、168 MHz、Arm GCC 14.2.1、-O2、零堆固件上验证。根据 [RM0090 的 DMA 章节](https://www.st.com/resource/en/reference_manual/rm0090-stm32f4xx-reference-manual-stmicroelectronics.pdf)，内存到内存搬运使用 DMA2 普通模式及 FIFO。[自检](dma_rows.hpp)独占 DMA2 Stream 0，软件轮换两条目标行，未启用硬件 DBM 或 DCMI。

每帧生成 320×240 YUYV。源行和两条目标行均位于普通 SRAM，各 640 B。轮询传输完成并确认 EN 清零后核对全部字节，再启动下一行到另一个槽的搬运，随后同步执行当前行的 pushRow。返回后才允许复用当前槽。源行生成、搬运等待、内容校验与四路求和均计入总帧周期。每帧排空并核对四路行数和像素和。生产速度由软件控制，不能由本次结果推断摄像头丢帧率。

在本目录执行。`flash` 会覆盖相应扇区，复位后等待至少 5 秒。最后一步只读取并核对报告。

```sh
cmake -S . -B build/dma -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPROBE_OPT=O2 -DPROBE_PROFILE=ON -DPROBE_DSP_SUM=ON -DPROBE_QVGA=ON \
  -DPROBE_SOURCE=YUYV -DPROBE_NO_HEAP=ON -DPROBE_DMA=ON -DPROBE_FAULT=NONE
cmake --build build/dma --target flash
sleep 5
python3 check_dma.py build/dma
```

以下为改用按字比较和循环展开之前的 DMA 板测记录。当前程序逐个 32 位字比较，包含色度字节。

| 实测项 | 结果 |
|---|---|
| 通过帧数 / A、B 各交付 | 100 帧 / 各 12,000 行 |
| 传输错误 / 内容不符 | 0 / 0 |
| 测前注入 | 零等待期限触发 1 次取消，下一次重传成功。尝试覆写被借用的槽被拒绝 1 次 |
| 最短 / 最长帧 | 6,796,017 / 6,796,366 周期，折合 40.452–40.455 ms |
| 最长完成等待及停止 / 最长 pushRow | 818 / 21,776 周期。前者含恢复测试，未计逐字节比较 |
| Flash / SRAM 下部布局 | 43,760 / 11,456 B，另预留 32 KiB 栈 |
| 工作区峰值 / 栈触及估值 | 2,656 / 3,564 B，堆计数全部为零 |

报告字 4、5 记录首帧和末帧，分项为末帧，堆阶段 4 覆盖第二帧至末帧。字 29–40 依次为通过帧数、两槽行数、拒绝次数、注入超时次数、恢复次数、正式处理失败次数、内容不符次数、最大等待、最大推送、最短帧、最长帧。状态 8 表示测前注入检查失败，9 表示正式处理期间交付失败。正式运行若发生超时则停止当前测试，不继续交付残帧。原始报告如下。

```text
0x1 0xa6f 0xa60 0xdec 0x67b2f1 0x67b44e 0x340 0x4a0 0xf0 0xf0 0xf0 0xf0 0x956a50 0x255981 0x34be0d 0x12a22b2 0x17bcc8 0x7b4ef 0x1d4930 0x51ad4 0x81145 0x815f1 0xaf32a 0x0 0x0 0x0 0x0 0x0 0x0 0x64 0x2ee0 0x2ee0 0x1 0x1 0x1 0x0 0x0 0x332 0x5510 0x67b2f1 0x67b44e
```

## 定时器模拟连续采集

2027-01-02，STM32F407ZGT6、168 MHz、Arm GCC 14.2.1、-O2，320×240 YUYV。按 [RM0090](https://www.st.com/resource/en/reference_manual/rm0090-stm32f4xx-reference-manual-stmicroelectronics.pdf) 配置 TIM2，标称计数时钟 84 MHz。每个更新中断对应一个行时隙，周期取最接近 84 MHz / (FPS × 240) 的整数刻度。未模拟行消隐、帧消隐、总线竞争或传感器突发。每个常规档位每轮只覆盖 100 帧，不能推断真实摄像头或长时间采集的丢帧率。

[生产端](paced.hpp)在中断中通过 DMA2 搬运一行并检查全部字节，前台在 pushRow 返回后释放槽。序号使用无锁原子变量发布。槽仍被占用时，跳过本帧剩余行，放弃当帧统计，不调用 finish，下一帧 reset。之前已交付的行无法撤销，因此下游在整帧通过前不提交结果。第五组共 5 帧，在第 2 帧第 11 行额外占用三个行周期，检查恢复。

| 配置 | 15 FPS | 20 FPS | 25 FPS | 30 FPS |
|---|---:|---:|---:|---:|
| 初版逐行生成 | 100/100 | 100/100 | 0/100 | 0/100 |
| 改用预生成源行 | 100/100 | 100/100 | 100/100 | 0/100 |
| 再按字处理 Y 与传输比较 | 100/100 | 100/100 | 100/100 | 0/100 |
| 再展开提取、比较和求和循环，两轮各自结果 | 100/100 | 100/100 | 100/100 | 100/100 |

表中分子为四路行数与像素和均通过的帧数，分母为计划输入帧数。前三行为开发过程中的历史测量，当前源码默认包含最后一轮的内核优化。

最终两轮各通过 400 个常规帧，另在 15 FPS 注入组通过 4/5 帧。每轮主动丢弃 1 帧，跳过剩余 228 行，下一帧恢复。每轮共 405 × 240 = 97,200 个行时隙，其中 A、B 两槽各交付 48,486 行，合计 96,972 行。交付数包括被丢弃帧已送出的 12 行。

最大中断处理段 1,960 周期，最大 pushRow 19,960 周期。中断计时不含入口、退出及末尾统计。工作区峰值 2,656 B，栈触及估值 3,628 B，六阶段堆计数为零。Flash 45,124 B，SRAM 下部布局 14,632 B，另预留 32 KiB 栈。PROBE_PATTERN 用 3,584 B 预生成四种字对齐相位的周期数据，替代 640 B 模拟源行。输入字节与原合成公式一致。

[原始读数](paced-results.txt)依次记录三轮探索及最终两次复位。字 41–80 为五组各 8 字，依次为目标 FPS、计划帧数、通过帧数、丢弃帧数、跳过行数、最长中断段周期、最长 pushRow 周期、丢帧后恢复次数。

此模式不填普通分项计时字 16–22 和字 38。状态 10–14 分别表示 DMA 搬运失败、中断超期、等待超时、帧计数不符、注入恢复失败。[检查脚本](check_dma.py)核对计数、恢复与内存边界，逐档输出通过帧数和跳过行数。**状态 1 和脚本退出码 0 均不保证所有档位零丢帧**。判断四档是否都通过，请另核对前四行均显示 `100/100 complete, 0 skipped rows`，第五行预期为 `4/5 complete, 228 skipped rows`。

固件 SHA-256 为 `804e76d09de7a988f44e6f6baec4ba6f3fc2d454b2c78f73c7eadc0d0db4e27d`。

以下命令使用 DAPLink。在本目录配置、构建，随后按需烧写。`flash` 会覆盖板上相应扇区。如果板上已是同一固件且已完成测试，只需运行最后一行。

```sh
cmake -S . -B build/pattern -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPROBE_OPT=O2 -DPROBE_PROFILE=ON -DPROBE_DSP_SUM=ON -DPROBE_QVGA=ON \
  -DPROBE_SOURCE=YUYV -DPROBE_NO_HEAP=ON -DPROBE_DMA=ON -DPROBE_FAULT=NONE \
  -DPROBE_PACED=ON -DPROBE_PATTERN=ON
cmake --build build/pattern
cmake --build build/pattern --target flash
sleep 22
python3 check_dma.py build/pattern
```


## 移动矩形检测

独立的 `PROBE_TARGET` 配置沿用 TIM2 和 DMA2 软件双缓冲，替换四路校验图。输入为 320×240 YUYV，背景 Y=16，40×32 的矩形 Y=235，色度均为 128。第 f 帧左上角为 (8 + 2 × (f % 132), 8 + f % 192)，每档从 0 开始。逐行执行灰度、3×3 高斯、阈值 110、腐蚀、膨胀，再送到八连通域扫描器。只提交完整帧。每帧应恰有一个分量，面积 1280，质心相对左上角偏移 (19.5, 15.5)。

从仓库根目录运行桌面版。它检查 10,000 帧和一次已有回调结果的残帧重置，退出码 0 表示通过。该路径不模拟 IRQ 时序。

```sh
cmake --build build --target mycv
clang++ -std=c++17 -O2 -DMYCV_HOST_CHECK -DPROBE_TARGET -Iinclude \
  platforms/stm32f407/main.cpp build/libmycv.a -o build/check_target
./build/check_target
```

从板级目录离线构建。长测另用 `build/endurance` 并追加 `-DPROBE_ENDURANCE=ON`，仅将 30 FPS 档从 100 帧改为 10,000 帧。预计短测约 20 秒，长测约 6 分钟。

```sh
cmake -S . -B build/target -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPROBE_OPT=O2 -DPROBE_PROFILE=ON -DPROBE_NO_HEAP=ON -DPROBE_DMA=ON \
  -DPROBE_SOURCE=YUYV -DPROBE_QVGA=ON -DPROBE_PACED=ON -DPROBE_TARGET=ON
cmake --build build/target
```

按[板上操作](#板上操作)使用对应构建目录烧写并等待结束，随后执行 `python3 check_dma.py build/target` 或 `python3 check_dma.py build/endurance`。脚本要求常规档零丢帧，故障档丢一帧并恢复。81 字报告中，字 1、2 为两个工作区预算之和、各自峰值之和，字 7 为两个流对象大小之和。字 8–15 依次为最后通过的帧号、面积、左上角 x/y、宽高、两倍质心 x/y。故障档结束时预期为 `4 1280 16 12 40 32 71 55`。

离线 Arm GCC 14.2.1 构建占 Flash 54,740 B，低区 SRAM 29,360 B（含滤波 8 KiB 和连通域 16 KiB 固定数组），另预留栈 32,768 B，堆预留为零。合计预留 62,128 B。

2027-01-02 短测，15、20、25、30 FPS 各完成 100/100 帧。故障档完成 4/5 帧，主动跳过 228 行并恢复。工作区预算合计 12,707 B，两个工作区各自峰值之和 12,688 B，栈扫描触及 2,272 B，六阶段分配计数均为零。[原始报告和固件 SHA-256](target-results.txt)记录每次运行的 81 个字。测试使用合成行，仅覆盖上述目标和输入时序。

同日长测，15、20、25 FPS 各完成 100/100 帧，30 FPS 完成 10,000/10,000 帧。常规档均未丢帧。故障档完成 4/5 帧，跳过 228 行后恢复。最后一帧面积 1280，包围框 (16, 12, 40, 32)，质心 (35.5, 27.5)。内存和分配统计与短测一致。30 FPS 档按标称 168 MHz 换算，最大 IRQ 耗时 11.73 µs，最大 pushRow 耗时 124.73 µs。后者可能包含中断时间，两个最大值不能直接相加。

## VGA 移动矩形检测

在板级目录执行以下命令。沿用 40×32 矩形，左上角改为 (8 + 2 × (f % 292), 8 + f % 432)。每档从第 0 帧开始。常规档各跑 100 帧，另在 6 FPS 注入一次停顿。默认上限为 8 FPS，四档连续递增。改用其他上限时请区分构建目录，复测时检查脚本会读取对应的 CMake 缓存。

```sh
cmake -S . -B build/vga8 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPROBE_OPT=O2 -DPROBE_PROFILE=ON -DPROBE_NO_HEAP=ON -DPROBE_DMA=ON \
  -DPROBE_SOURCE=YUYV -DPROBE_PACED=ON -DPROBE_TARGET=ON \
  -DPROBE_VGA=ON -DPROBE_VGA_MAX=8
cmake --build build/vga8
```

按[板上操作](#板上操作)烧写，默认配置等约 70 秒再运行 `python3 check_dma.py build/vga8`。桌面复测给移动矩形示例的编译命令追加 `-DPROBE_VGA`。本配置使用 TIM2 定时模拟 YUYV 行输入，每行 1,280 B。它与路线图中 640×480 外部 BGR 输入的验收样例分开记录。

2027-01-02 在 F407 168 MHz 上的[三轮原始报告](vga-results.txt)按测试顺序保存。首轮使用固定档位，后两轮使用可配置上限。

| 固件 | 每档完成数（各 100 帧） | 6 FPS 故障档 |
|---|---|---|
| 首轮 | 6、8 FPS 各 100，10、12 FPS 各 0 | 4/5 |
| 上限 9 | 6、7、8 FPS 各 100，9 FPS 为 0 | 4/5 |
| 上限 8 | 5、6、7、8 FPS 各 100 | 4/5 |

三轮故障档均丢弃残帧的 468 行并在下一帧恢复。前两轮固件状态为 1，但检查脚本因常规丢帧判定失败。8 FPS 三轮共 300/300，尚未长测。末轮最大 IRQ 21.90 µs，最大 pushRow 229.27 µs。9 FPS 每行约 231.48 µs，该档最大 pushRow 为 253.23 µs。

Flash 54,740 B，普通 SRAM 下部 57,136 B（含滤波 16 KiB、连通域 32 KiB 固定数组），栈预留 32,768 B，共预留 89,904 B。两个工作区预算合计 25,187 B，各自峰值之和 25,168 B，栈扫描触及 2,272 B，六阶段堆分配计数为零。栈扫描可能漏计未写入空间。

## VGA 分项计时与优化

启用 `PROBE_VGA` 后，先在 TIM2 启动前用 DMA 同步处理第 0 帧并校验结果，再清空流状态做定时试验。额外一帧不计入定时档帧数。报告字 16–22 依次保存 DMA 搬运及校验、提取亮度、高斯与二值化、独立阈值（已融合，值为 0）、腐蚀、膨胀和连通域回调（含 finish）的 DWT 周期。分项和不含全部调度开销，不能直接换算为连续采集帧率。

沿用上节命令，按需修改构建目录和 `PROBE_VGA_MAX`。上限 15 时测 12、13、14、15 FPS 和 6 FPS 故障注入，烧写后等待约 35 秒。用 `python3 check_dma.py build/目录名` 检查。桌面上可用 `-DCMAKE_CXX_FLAGS=-DMYCV_PACKED_ROWS` 在小端平台覆盖打包路径，建议运行 test_row_pipeline、test_graph_stream、test_components、test_gray_source。

[逐版原始报告](dwt-vga-results.txt)每组三行给出构建名、probe.bin SHA-256 和 81 字报告。使用同一 F407、168 MHz、Arm GCC 14.2.1、-O2、640×480 YUYV 移动矩形。dwt10 是新增计时后的原版。packed10 和 packed15 按四像素计算高斯及阈值。skip15 复用相邻形态学窗口的列结果，连通域跳过连续零字节。loop15 同时展开高斯和形态学循环，高斯周期反而升高。morph15 只展开形态学。gray15 将 YUYV 字节位置移到循环外判断，扩大零背景检查块。

white15 在亮目标游程中按字跳过全白像素。最终对照如下，单位为每个同步帧的周期数。

| 阶段 | dwt10 | white15 |
|---|---:|---:|
| DMA 与校验 | 1,727,497 | 1,727,467 |
| 提取亮度 | 1,226,875 | 993,558 |
| 高斯与阈值 | 9,521,280 | 3,684,000 |
| 腐蚀 | 2,022,726 | 1,617,605 |
| 膨胀 | 2,018,401 | 1,498,565 |
| 连通域 | 2,745,437 | 528,865 |
| 已计时阶段之和 | 19,262,216 | 10,050,060 |

该场景的掩膜大部分为零，连通域的提速与场景有关。两版 Flash 分别为 55,380 B 和 56,788 B。white15 的两个工作区峰值之和为 25,168 B，栈扫描触及 2,232 B，六阶段分配计数均为零。

2027-01-02，white15 复位前后两轮 81 字报告完全一致，12、13、14、15 FPS 每档各通过 200/200 帧。每轮故障档主动丢一帧，跳过 468 行后恢复。15 FPS 下最大 pushRow 为 141.43 µs（可能含中断），超过约 138.89 µs 的单行间隔。两槽能容纳短暂波动，尚无长期零丢帧保证。实测不包含真实相机或 DCMI。

## VGA 万帧与过载复测

`PROBE_ENDURANCE=ON` 将第四档扩展为 10,000 帧。其余常规档各 100 帧，故障注入仍单独运行 5 帧。以下命令只构建固件。

```sh
cmake -S . -B build/prefix-long15 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPROBE_OPT=O2 -DPROBE_PROFILE=ON -DPROBE_NO_HEAP=ON -DPROBE_DMA=ON \
  -DPROBE_SOURCE=YUYV -DPROBE_PACED=ON -DPROBE_TARGET=ON \
  -DPROBE_VGA=ON -DPROBE_VGA_MAX=15 -DPROBE_ENDURANCE=ON
cmake --build build/prefix-long15
```

按[板上操作](#板上操作)烧写，保持供电约 12 分钟，期间不要暂停内核。运行 `python3 check_dma.py build/prefix-long15`，常规档发生丢帧时脚本返回失败。固件状态 1 仅表示内置结果与计数检查通过。

2027-01-02，F407 168 MHz 上的[固件哈希与 81 字原始报告](vga-endurance-results.txt)沿用合成 YUYV 移动矩形。long15 首次长测中，15 FPS 完成 9,992/10,000 帧，跳过 3,824 行，恢复 8 次。sweep16、sweep20 覆盖 16–20 FPS，各档均为 0/100。首轮短测与长测结果表明，仅凭前 100 帧不能确认持续吞吐量。

| 各版短测 | 15 FPS | 16 FPS | 取舍 |
|---|---:|---:|---|
| edge16 | 100/100 | 0/100 | 首尾镜像行高斯特化，分项总周期未降低，撤回 |
| empty16 | 89/100 | 0/100 | 整行判断后再腐蚀，短测退化，撤回 |
| prefix16 | 100/100 | 0/100 | 腐蚀逐块跳过中间行开头的全零区，每块 16 像素，遇到混合块后继续通用路径 |

桌面 `test_components` 额外检查带填充的 VGA YUYV 输入，覆盖 400 个目标、脉冲噪声、随机纹理、全背景和全前景。分步算子与像素洪泛给出独立的连通域参考。比较面积、包围框、触边标志与质心。桌面检查不衡量这些场景在 F407 上的处理速度。

prefix-long15 复测中，12、13、14 FPS 各完成 100/100 帧，15 FPS 完成 10,000/10,000 帧，常规档跳过 0 行。故障档完成 4/5 帧，跳过 468 行，下一帧恢复。两个 DMA 槽共交付 4,945,932 行。两次读回的报告一致。同步帧腐蚀阶段从 1,617,605 降至 704,745 周期。Flash 56,884 B，RAM 含预留栈 89,904 B，工作区峰值合计 25,168 B，栈扫描触及 2,232 B，六阶段堆分配计数为零。

15 FPS 档最大 pushRow 为 141.60 µs，高于约 138.89 µs 的行间隔。该次长测通过仅适用于这组定时输入及移动矩形，未覆盖真实摄像头或复杂背景的最坏时延。
