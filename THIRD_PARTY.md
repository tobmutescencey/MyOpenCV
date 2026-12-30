# 第三方依赖、实现参考与算法出处

涵盖核心库、示例、测试与基准工具。项目根目录的 [MIT 文本](LICENSE)保留原有署名。下表是依赖与参考记录，不能替代目标发行包随附的许可证、版权声明及适用的源码提供安排。未改变任何文件的授权。

## 构建与运行依赖

按 [CMake 配置](CMakeLists.txt) 和[测试配置](tests/CMakeLists.txt)核对。版本为Linux 测试环境的检测结果，其他系统应复核实际链接的库。

| 组件 | 范围与本机版本 | 许可依据及复核动作 |
|---|---|---|
| OpenCV | 4.10.0，只链接对拍和基准目标。关闭 `MYCV_BUILD_COMPARE_TESTS` 与 `MYCV_BUILD_BENCH` 可移除 | [项目许可说明](https://opencv.org/license/)和 [4.10.0 LICENSE](https://github.com/opencv/opencv/blob/4.10.0/LICENSE)为 Apache-2.0。源文件可能另有声明，见下表 |
| JPEG | 本机为 libjpeg-turbo 2.1.5，图像 JPEG 和摄像头 MJPEG。可用 `CMAKE_DISABLE_FIND_PACKAGE_JPEG=ON` 关闭 | [该版本许可清单](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/2.1.5/LICENSE.md)区分 IJG、BSD 风格及 zlib 条款。发布时核对使用的组件和 IJG 致谢 |
| FFmpeg | avformat 62.3.100、avcodec 62.11.100、avutil 60.8.100、swscale 9.1.100，用于本地视频文件 | [FFmpeg 说明](https://ffmpeg.org/legal.html)区分默认 LGPL 和启用 GPL 组件的构建。**本机四个库均自报 GPL version 2 or later**。发布带视频文件支持的程序前核对实际配置和组合分发条件。用 `MYCV_FFMPEG=OFF` 可关闭本库直接接入 |
| SDL2 | 2.32.10，可选窗口和输入事件。可用 `CMAKE_DISABLE_FIND_PACKAGE_SDL2=ON` 关闭 | [SDL2 使用 zlib 许可](https://www.libsdl.org/license.php)，保留相应声明，复核实际打包版本 |
| GNU OpenMP | GCC 15.2 编译，使用 libgomp。可用 `MYCV_OPENMP=OFF` 关闭 | [libgomp 文件声明](https://github.com/gcc-mirror/gcc/blob/releases/gcc-15.2.0/libgomp/libgomp.h)及 [Runtime Library Exception 3.1](https://github.com/gcc-mirror/gcc/blob/releases/gcc-15.2.0/COPYING.RUNTIME)。本机包版权文件列明 GPL-3.0-or-later 加该例外。换编译器需重新识别运行库 |
| V4L2 | Linux 系统 UAPI，使用 `linux/videodev2.h` 与系统调用 | [Linux UAPI 说明](https://www.kernel.org/doc/html/latest/process/license-rules.html)。本机头文件标有 GPL-2.0+ WITH Linux-syscall-note 或 BSD-3-Clause。仓库未内置此头文件 |

检查实际发布的可执行文件，尤其注意测试程序经 OpenCV 引入的间接依赖。以下脚本仅用于检查本机动态库，静态链接或独立打包时以构建清单和实际产物为准。

```bash
pkg-config --modversion libjpeg libavformat libavcodec libavutil libswscale sdl2 opencv4
python3 - <<'PY'
import ctypes
from ctypes.util import find_library
for name in ('avformat', 'avcodec', 'avutil', 'swscale'):
    path = find_library(name)
    if not path:
        continue
    license_fn = getattr(ctypes.CDLL(path), name + '_license')
    license_fn.restype = ctypes.c_char_p
    print(path, license_fn().decode())
PY
```

## OpenCV 4.10 实现参考

历史提交号可通过 `git show <提交号>` 复查。上游链接固定到 4.10.0，供逐段核查。注释能证明作者声明参考了某项实现。仅凭输出相同无法判断复制了多少代码。没有原始开发记录的部分保留为待确认。

| 本地路径与证据 | 可核实的参考范围 | 对应上游文件 |
|---|---|---|
| [gray.hpp](src/imgproc/gray.hpp#L5)，`701921e` | 注释明确提到源文件和 15 位 BGR 权重。另有枚举数值兼容 | [color.simd_helpers.hpp](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/color.simd_helpers.hpp#L7-L23) |
| [geom.cpp](src/imgproc/geom.cpp#L17)，`deef88d` | 早期注释明确指出 11 位权重来源。当前半尺寸快路径单独求四像素均值 | [resize.cpp](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L873) |
| [edge.cpp](src/imgproc/edge.cpp#L16)，`7b3ecb8` | TG22、阈值截断和非极大值抑制的相等处理。重点核查方向分支 | [canny.cpp](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L497-L590) |
| [morph.cpp](src/imgproc/morph.cpp#L47)，`3ba0a97` | AI 辅助的椭圆行宽及整数舍入。注释说明对齐 OpenCV | [morph.dispatch.cpp](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/morph.dispatch.cpp#L126-L187) |
| [thresh.cpp](src/imgproc/thresh.cpp#L28)，`f14de40` 的 README | 记录了阈值和最大值采取不同舍入规则 | [thresh.cpp](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/thresh.cpp#L1473) |
| [warp.cpp](src/imgproc/warp.cpp#L118)，`7b6237b` | 注释标明仿射逐项 10 位舍入，双线性插值每轴 32 档 | [imgwarp.cpp](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L2140-L2250) |
| [smooth.cpp](src/imgproc/smooth.cpp#L18)，`8f35c7c` | 明确提及单行、单列及 sigma 约定。定点核误差扩散也有相似实现，直接来源待确认 | [smooth.dispatch.cpp](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L205-L246) |

[中值滤波](src/imgproc/smooth.cpp)的 3×3 路径由 AI 辅助按行内排序和中位数的秩推导，较大窗口沿用项目的滑动直方图。使用标准 C++ 比较和可选的 OpenMP SIMD 指令。未引入第三方源码或依赖。

[AVX2 行内核](src/imgproc/row_kernels.cpp)由 AI 辅助编写。灰度沿用上表的既有定点系数，按 BGR 存储顺序设计字节重排和乘加。单向与双向梯度由本地 Sobel 核合并对角项推导，按目标深度做饱和或符号扩展。使用编译器提供的 x86 intrinsics，无新增第三方源码或链接库。验证包含[独立公式测试](tests/test_row_kernels.cpp)和可选的 OpenCV 对拍。

**发布前待办。** 上游 canny、morph.dispatch 和 imgwarp 文件头各有独立的版权与许可声明，包括 Intel、Itseez 或 Willow Garage 等署名。逐项确认是否移植代码表达，记录版本、范围和修改，按适用条款随附原声明和许可证。运行时不链接 OpenCV 并不能解决源码来源问题。此处没有对全仓做逐字符查重或法律归属认定。

## 算法阅读索引

以下为核对数学方法的资料。未找到证据证明原作者逐篇使用过这些资料。

| 代码 | 算法与资料 | 本项目的取舍 |
|---|---|---|
| [edge](src/imgproc/edge.cpp) | Canny，[边缘检测](https://pubmed.ncbi.nlm.nih.gov/21869365/) | 3 行幅值，八邻域滞后连接采用独立实现的标记图回溯，平滑交给调用者 |
| [corners](src/imgproc/corners.cpp) | [Shi–Tomasi 与 Harris 的关系](https://docs.opencv.org/4.10.0/d4/d8c/tutorial_py_shi_tomasi.html) | 共享梯度张量，按网格限制最小间距 |
| [brief](src/features2d/brief.cpp)、[orb](src/features2d/orb.cpp) | Calonder 等，[BRIEF](https://infoscience.epfl.ch/entities/publication/6206c1ef-8c33-43ef-ab5a-3221892fd43f)。Rublee 等，[ORB](https://doi.org/10.1109/ICCV.2011.6126544) | 本地 FAST 逐行检测，按候选窗口计算 Harris 响应。固定随机种子生成采样对，不保证与其他 ORB 描述子逐位兼容 |
| [homography](src/imgproc/homography.cpp)、[similarity](src/imgproc/similarity.cpp)、[pose_ransac](src/calib3d/pose_ransac.cpp) | Fischler 与 Bolles，[RANSAC](https://dblp.org/rec/journals/cacm/FischlerB81.html)。Hartley 与 Zisserman，[多视图几何](https://www.robots.ox.ac.uk/~vgg/hzbook/hzbook1.html) | 归一化 DLT、相似变换和 PnP 分开拟合，按无放回抽样更新预算 |
| [calib3d](src/calib3d/calibration.cpp#L17) | Zhang，[平面标定](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/) | 零倾斜，九个共享参数，消去每幅图六个位姿参数 |
| [tracking](src/video/tracking.cpp)、[stabilizer](src/video/stabilizer.cpp) | Lucas 与 Kanade，[迭代图像配准](https://publications.ri.cmu.edu/storage/publications/pub_files/pub3/lucas_bruce_d_1981_1.pdf) | 金字塔、固定模板梯度、双向检查和在线相似变换平滑为不同步骤 |

核心的主元 LU、Householder QR、单边 Jacobi SVD、滤波行缓存和轮廓几何，可从本地算法注释确定方法，未找到可指认的外部源码版本。对新增材料建议随提交记录原始地址、版本、许可证、用途及改动，区分公式推导、接口对齐、源码移植与 AI 辅助。

## 数据文件

`8077693` 引入 PGM/PPM，`8e42cf2` 引入两张 JPEG，`6db9b72` 引入 [SVG 棋盘](data/chessboard_9x6.svg)。提交能追溯入库时间，未发现单独的原始来源或授权记录。对外发布前确认生成方式与权属，或使用带生成脚本的自制夹具替换。记录外部测试数据时还要区分可本地测试与可重新分发的范围。
